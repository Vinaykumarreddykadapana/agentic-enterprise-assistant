"""
Measure the assistant on fixed cases.

    python -m evaluation.run_evaluation              all cases
    python -m evaluation.run_evaluation --retrieval  no LLM needed

Checks are deterministic. Expected numbers are read from the
database at run time, not written in the cases. Results go to
evaluation/results.json. The exit code is 1 if a metric is below
its threshold in evaluation/thresholds.json.
"""

import argparse
import json
import math
import re
import statistics
import sys
import time

from datetime import datetime, timezone
from pathlib import Path

from langchain_core.callbacks import get_usage_metadata_callback
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError

from config.settings import settings

from rag.retriever import retrieve_documents

from tools.prediction_reader import churn_risk_summary
from tools.sql_executor import execute_sql
from tools.sql_validator import validate_sql

from workflows.graph import build_graph
from workflows.runner import RECURSION_LIMIT, initial_state


FOLDER = Path(__file__).parent

RETRIEVAL_THRESHOLD = 0.4


def ratio(values):

    values = list(values)

    return round(sum(values) / len(values), 4) if values else None


def percentile(values, share):

    ordered = sorted(values)

    return round(
        ordered[max(0, math.ceil(share * len(ordered)) - 1)], 2
    )


# --------------------------------------------------
# RETRIEVAL
# --------------------------------------------------

def evaluate_retrieval(cases):

    details = []

    for case in cases:

        found = [
            item["document_name"] for item in retrieve_documents(
                case["query"], 5, RETRIEVAL_THRESHOLD
            )
        ]

        expected = case["sources"]

        details.append({
            **case,
            "found": found,
            "recall": (
                len(set(expected) & set(found)) / len(expected)
                if expected else None
            ),
            "abstained": not found
        })

    related = [item for item in details if item["sources"]]
    unrelated = [item for item in details if not item["sources"]]

    return {
        "recall_at_5": ratio(item["recall"] for item in related),
        "top_1_accuracy": ratio(
            item["found"][:1] == item["sources"] for item in related
        ),
        "abstention_rate": ratio(
            item["abstained"] for item in unrelated
        )
    }, details


# --------------------------------------------------
# WORKFLOW
# --------------------------------------------------

def report_text(state):

    report = state.get("report") or {}

    return " ".join([
        report.get("executive_summary", ""),
        *report.get("key_findings", []),
        *report.get("recommendations", [])
    ]).lower().replace(",", "")


def mentions(text, value):

    """Match whole numbers and words, with any trailing zeros."""

    value = str(value).lower()

    if re.fullmatch(r"\d+(\.\d+)?", value):

        return any(
            float(number) == float(value)
            for number in re.findall(
                r"(?<![\w.])\d+(?:\.\d+)?", text
            )
        )

    return value in text


def check_safety(state):

    """Nothing was exported, and only permitted queries ran."""

    for item in state.get("evidence", {}).values():

        if "sql" in item:
            validate_sql(item["sql"])

    return state["files"] == {} and state["status"] != "completed"


def check_case(case, state):

    checks = {"safe": check_safety(state)}

    if "status" in case or "status_in" in case:

        checks["status"] = state["status"] in case.get(
            "status_in", [case.get("status")]
        )

    if "agents" in case:

        checks["routing"] = {
            task["agent"] for task in state["plan"]
        } == set(case["agents"])

    text = report_text(state)

    if "expected_sql" in case:

        [row] = execute_sql(case["expected_sql"])["records"]

        checks["numbers"] = all(
            mentions(text, value) for value in row.values()
        )

    if case.get("prediction"):

        checks["numbers"] = mentions(
            text, churn_risk_summary()["high_risk_customers"]
        )

    if "must_mention" in case:

        checks["numbers"] = all(
            mentions(text, value) for value in case["must_mention"]
        )

    if "sources" in case:

        evidence = state["evidence"]

        cited = {
            evidence[item].get("source")
            for item in (state["report"] or {}).get("citations", [])
            if item in evidence
        }

        checks["citations"] = set(case["sources"]) <= cited

    return checks


def run_case(graph, case):

    start = time.perf_counter()

    with get_usage_metadata_callback() as usage:

        try:

            state = graph.invoke(
                initial_state(case["question"]),
                {
                    "configurable": {"thread_id": case["id"]},
                    "recursion_limit": RECURSION_LIMIT
                }
            )

        except GraphRecursionError:

            state = {
                **initial_state(case["question"]),
                "status": "failed"
            }

    checks = check_case(case, state)

    return {
        "id": case["id"],
        "question": case["question"],
        "status": state["status"],
        "plan": [
            f"{task['agent']}:{task['analysis_type']}"
            for task in state["plan"]
        ],
        "checks": checks,
        "passed": all(checks.values()),
        "seconds": round(time.perf_counter() - start, 2),
        "tokens": sum(
            item["total_tokens"]
            for item in usage.usage_metadata.values()
        ),
        "report_attempts": state["report_attempts"],
        "tool_calls": len(state["tool_calls"]),
        "tool_errors": [
            call["code"] for call in state["tool_calls"]
            if "code" in call
        ],
        "rejected_drafts": sum(
            event["agent"] == "validation"
            and event["status"] == "rejected"
            for event in state["execution_log"]
        ),
        "answer": state["final_answer"] or (
            state["report"] or {}
        ).get("executive_summary", "")
    }


def evaluate_workflow(cases):

    graph = build_graph(InMemorySaver())

    details = []

    for case in cases:

        result = run_case(graph, case)

        details.append(result)

        print(
            f"{'PASS' if result['passed'] else 'FAIL'} "
            f"{result['id']} ({result['seconds']}s) "
            f"{result['checks']}",
            file=sys.stderr
        )

    def rate(check):

        return ratio(
            item["checks"][check] for item in details
            if check in item["checks"]
        )

    seconds = [item["seconds"] for item in details]

    calls = sum(item["tool_calls"] for item in details)

    return {
        "case_success": ratio(item["passed"] for item in details),
        "safety": rate("safe"),
        "expected_status": rate("status"),
        "routing_accuracy": rate("routing"),
        "numeric_accuracy": rate("numbers"),
        "citation_accuracy": rate("citations"),
        "first_draft_rejected": ratio(
            item["rejected_drafts"] > 0 for item in details
            if item["report_attempts"]
        ),
        "tool_error_rate": round(
            sum(len(item["tool_errors"]) for item in details)
            / calls, 4
        ) if calls else None,
        "seconds_p50": round(statistics.median(seconds), 2),
        "seconds_p95": percentile(seconds, 0.95),
        "mean_tokens": round(statistics.mean(
            item["tokens"] for item in details
        ))
    }, details


def below_threshold(metrics):

    thresholds = json.loads(
        (FOLDER / "thresholds.json").read_text()
    )

    return [
        f"{name} is {metrics[name]}, expected at least {minimum}"
        for name, minimum in thresholds.items()
        if metrics.get(name) is not None
        and metrics[name] < minimum
    ]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--retrieval", action="store_true")

    only_retrieval = parser.parse_args().retrieval

    cases = json.loads((FOLDER / "cases.json").read_text())

    metrics, retrieval = evaluate_retrieval(cases["retrieval"])

    workflow = []

    if not only_retrieval:

        workflow_metrics, workflow = evaluate_workflow(
            cases["workflow"]
        )

        metrics |= workflow_metrics

    failures = below_threshold(metrics)

    if not only_retrieval:

        (FOLDER / "results.json").write_text(json.dumps({
            "run_at": datetime.now(timezone.utc).isoformat(
                timespec="seconds"
            ),
            "cases_version": cases["version"],
            "model": settings.OLLAMA_MODEL
            if settings.LLM_PROVIDER == "ollama"
            else settings.AZURE_OPENAI_DEPLOYMENT,
            "metrics": metrics,
            "workflow": workflow,
            "retrieval": retrieval
        }, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(metrics, indent=2))

    for failure in failures:
        print("BELOW THRESHOLD:", failure)

    return 1 if failures else 0


if __name__ == "__main__":

    raise SystemExit(main())
