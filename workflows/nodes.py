from datetime import datetime, timezone
from functools import wraps
from uuid import uuid4

from agents.supervisor import SupervisorAgent
from agents.sql_agent import SQLAgent
from agents.analytics_agent import AnalyticsAgent
from agents.reporting_agent import ReportingAgent
from agents.validation_agent import ValidationAgent

from langgraph.types import interrupt

from tools.chart_generator import generate_chart
from tools.mcp_client import (
    MCPToolError,
    record_calls,
    search_documents
)
from tools.report_generator import generate_report_files

from workflows.approval import keep_chart, report_digest
from workflows.state import EnterpriseState


MAX_TASK_ATTEMPTS = 3

MAX_REPORT_ATTEMPTS = 3

MAX_VALIDATION_ATTEMPTS = 3


def log_event(state, agent, status, message):

    event = {

        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "agent": agent,

        "status": status,

        "message": message

    }

    print(f"[{agent}] {status}: {message}")

    return state.get("execution_log", []) + [event]


def records_tool_calls(node):

    """Add metadata about the node's MCP calls to the state."""

    @wraps(node)
    def wrapper(state):

        with record_calls() as calls:

            update = node(state)

        return {

            **update,

            "tool_calls": state.get("tool_calls", []) + calls

        }

    return wrapper


def supervisor_node(state: EnterpriseState):

    try:

        result = SupervisorAgent().run(
            state["question"]
        )

        if not result["supported"]:

            return {

                "status": "unsupported",

                "final_answer": result["reason"],

                "execution_log": log_event(
                    state,
                    "supervisor",
                    "unsupported",
                    result["reason"]
                )

            }

        return {

            "plan": result["plan"],

            "status": "planned",

            "execution_log": log_event(
                state,
                "supervisor",
                "completed",
                f"Created {len(result['plan'])} tasks"
            )

        }

    except Exception as error:

        return {

            "status": "failed",

            "errors": state.get("errors", []) + [

                {
                    "agent": "supervisor",
                    "error": str(error)
                }

            ],

            "execution_log": log_event(
                state,
                "supervisor",
                "failed",
                str(error)
            )

        }


def dispatcher_node(state: EnterpriseState):

    plan = [

        dict(task)

        for task in state["plan"]

    ]

    if any(
        task["status"] == "failed"
        for task in plan
    ):

        return {

            "status": "failed",

            "current_task": None

        }

    for task in plan:

        if task["status"] == "pending":

            task["status"] = "running"

            task["attempts"] += 1

            return {

                "plan": plan,

                "current_task": task,

                "status": "executing",

                "execution_log": log_event(
                    state,
                    "dispatcher",
                    "running",
                    task["task_id"]
                    + ": "
                    + task["instruction"]
                )

            }

    if all(
        task["status"] == "completed"
        for task in plan
    ) and plan:

        return {

            "current_task": None,

            "status": "tasks_completed"

        }

    return {

        "status": "failed",

        "current_task": None

    }


def complete_task(
    state,
    evidence_updates,
    charts=None
):

    current = state["current_task"]

    plan = [

        {
            **task,

            "status": "completed"

        }

        if task["task_id"] == current["task_id"]

        else dict(task)

        for task in state["plan"]

    ]

    evidence = {

        **state.get("evidence", {}),

        **evidence_updates

    }

    return {

        "plan": plan,

        "current_task": None,

        "evidence": evidence,

        "charts": (
            state.get("charts", [])
            + (charts or [])
        ),

        "execution_log": log_event(
            state,
            current["agent"],
            "completed",
            current["task_id"]
        )

    }


def fail_task(state, error):

    current = state["current_task"]

    # The SQL agent can correct a rejected query. The other
    # agents would only repeat a call that cannot succeed.

    worth_retrying = (
        current["agent"] == "sql"
        or not isinstance(error, MCPToolError)
        or error.retryable
    )

    can_retry = (
        worth_retrying
        and current["attempts"] < MAX_TASK_ATTEMPTS
    )

    details = {}

    if isinstance(error, MCPToolError):

        details = {
            "code": error.code,
            "correlation_id": error.correlation_id
        }

    next_status = (

        "pending"

        if can_retry

        else "failed"

    )

    plan = [

        {
            **task,

            "status": next_status

        }

        if task["task_id"] == current["task_id"]

        else dict(task)

        for task in state["plan"]

    ]

    return {

        "plan": plan,

        "current_task": None,

        "errors": state.get("errors", []) + [

            {

                "task_id": current["task_id"],

                "agent": current["agent"],

                "attempt": current["attempts"],

                "error": str(error),

                **details

            }

        ],

        "execution_log": log_event(

            state,

            current["agent"],

            "retrying" if can_retry else "failed",

            str(error)

        )

    }

@records_tool_calls
def sql_node(state: EnterpriseState):

    task = state["current_task"]

    try:

        previous_errors = [
            item["error"]
            for item in state.get("errors", [])
            if item.get("task_id") == task["task_id"]
        ]

        result = SQLAgent().run(
            task["instruction"],
            previous_error=(
                previous_errors[-1]
                if previous_errors
                else None
            )
        )

        task_number = task["task_id"][1:]

        return complete_task(

            state,

            {
                f"Q{task_number}": result
            }

        )

    except Exception as error:

        return fail_task(state, error)




@records_tool_calls
def research_node(state: EnterpriseState):

    task = state["current_task"]

    try:

        documents = search_documents(
            task["instruction"],
            # Unrelated questions score up to 0.31 against the
            # current policies, and typical related ones above 0.44.
            min_similarity=0.4
        )

        if not documents:

            # Searching again would give the same result.

            raise MCPToolError(
                "NO_EVIDENCE",
                "No company policy document matches this question"
            )

        evidence = {}

        existing_sources = [

            int(key[1:])

            for key in state.get("evidence", {})

            if key.startswith("S")
            and key[1:].isdigit()

        ]

        start = max(
            existing_sources,
            default=0
        ) + 1

        for index, document in enumerate(
            documents,
            start=start
        ):

            evidence[f"S{index}"] = {

                "source": document["document_name"],

                "document_id": document["document_id"],

                "content": document["content"],

                "chunk_index": document.get(
                    "chunk_index"
                ),

                "task_id": task["task_id"]

            }

        return complete_task(
            state,
            evidence
        )

    except Exception as error:

        return fail_task(state, error)

@records_tool_calls
def analytics_node(state: EnterpriseState):

    task = state["current_task"]

    try:

        analysis_type = task["analysis_type"]

        result = (
            AnalyticsAgent().run(
                analysis_type, question=state["question"]
            )
            if analysis_type == "sentiment"
            else AnalyticsAgent().run(analysis_type)
        )

        charts = []

        if analysis_type in [

            "churn",

            "revenue",

            "support"

        ]:

            chart_path = generate_chart(result)

            charts.append(keep_chart(chart_path))

        task_number = task["task_id"][1:]

        return complete_task(

            state,

            {
                f"A{task_number}": result
            },

            charts=charts

        )

    except Exception as error:

        return fail_task(state, error)

def reporting_node(state: EnterpriseState):

    attempts = state.get(
        "report_attempts", 0
    ) + 1

    try:

        feedback = state.get(
            "validation_feedback", []
        )

        report = ReportingAgent().run(

            question=state["question"],

            evidence=state["evidence"],

            previous_report=state.get("report"),

            validation_feedback=feedback,

            preferences=state.get("preferences", [])

        )

        return {

            "report": report,

            "report_attempts": attempts,

            "report_generation_failures": 0,

            "status": "report_generated",

            "execution_log": log_event(
                state,
                "reporting",
                "completed",
                f"Report attempt {attempts}"
            )

        }

    except Exception as error:

        return {

            "report_attempts": attempts,

            "report_generation_failures": (
                state.get("report_generation_failures", 0) + 1
            ),

            "validation_feedback": (
                state.get("validation_feedback", [])
                + [f"Report generation failed: {error}"]
            ),

            "status": "report_error",

            "errors": state.get("errors", []) + [

                {

                    "agent": "reporting",

                    "error": str(error)

                }

            ],

            "execution_log": log_event(
                state,
                "reporting",
                "failed",
                str(error)
            )

        }

def validation_node(state: EnterpriseState):

    attempts = state.get(
        "validation_attempts", 0
    ) + 1

    try:

        validation = ValidationAgent().run(

            state["report"],

            state["evidence"]

        )

        feedback = (

            validation.get(
                "deterministic_issues", []
            )

            +

            validation.get(
                "unsupported_claims", []
            )

            +

            validation.get(
                "llm_issues", []
            )

        )

        approved = validation["approved"]

        return {

            "validation": validation,

            "validation_attempts": attempts,

            "validation_feedback": feedback,

            "status": (

                "validated"

                if approved

                else "validation_failed"

            ),

            "execution_log": log_event(

                state,

                "validation",

                "passed" if approved else "rejected",

                "Report approved by automated checks"

                if approved

                else "; ".join(feedback)

            )

        }

    except Exception as error:

        return {

            "status": "validation_failed",

            "validation": {
                "approved": False
            },

            "validation_attempts": attempts,

            "validation_feedback": [

                f"Validation error: {error}"

            ],

            "errors": state.get("errors", []) + [

                {

                    "agent": "validation",

                    "error": str(error)

                }

            ]

        }


def prepare_approval_node(state: EnterpriseState):

    """Fix the draft's identity before anyone reviews it."""

    return {

        "approval": {
            "request_id": str(uuid4()),
            "digest": report_digest(state)
        },

        "status": "awaiting_approval",

        "execution_log": log_event(
            state,
            "approval",
            "waiting",
            "Draft is ready for human review"
        )

    }


def approval_node(state: EnterpriseState):

    """
    Wait for a reviewer.

    This node runs again from the start when it resumes, so it
    must not change anything before interrupt().
    """

    approval = state["approval"]

    decision = interrupt(dict(approval))

    reviewed = {
        "request_id": decision.get("request_id"),
        "digest": decision.get("digest")
    }

    if (
        reviewed != approval
        or not decision.get("reviewer")
        or decision.get("decision") not in {
            "approved", "rejected"
        }
    ):

        return {

            "status": "failed",

            "errors": state.get("errors", []) + [
                {
                    "agent": "approval",
                    "error": "The decision does not match the draft"
                }
            ]

        }

    return {

        "approval": {
            **approval,
            "reviewer": decision["reviewer"]
        },

        "status": decision["decision"],

        "execution_log": log_event(
            state,
            "approval",
            decision["decision"],
            f"Decision by {decision['reviewer']}"
        )

    }


def rejected_node(state: EnterpriseState):

    return {

        "status": "rejected",

        "files": {},

        "final_answer":
            "The reviewer rejected the draft. "
            "No report was exported."

    }


def finalise_node(state: EnterpriseState):

    try:

        if state["status"] != "approved":

            raise ValueError(
                "Report has not been approved"
            )

        # The draft, evidence and charts must be exactly what
        # the reviewer saw.

        if report_digest(state) != state["approval"]["digest"]:

            raise ValueError(
                "Report changed after it was reviewed"
            )

        if not state["validation"]["approved"]:

            raise ValueError(
                "Report has not passed validation"
            )

        files = generate_report_files(

            report=state["report"],

            validation=state["validation"],

            evidence=state["evidence"],

            approval=state["approval"],

            charts=state.get("charts", [])

        )

        return {

            "files": files,

            "status": "completed",

            "final_answer": state["report"][
                "executive_summary"
            ],

            "execution_log": log_event(
                state,
                "finalise",
                "completed",
                "Approved report exported"
            )

        }

    except Exception as error:

        return {

            "status": "failed",

            "files": {},

            "final_answer": "Report export failed.",

            "errors": state.get("errors", []) + [

                {

                    "agent": "finalise",

                    "error": str(error)

                }

            ]

        }


def failure_node(state: EnterpriseState):

    errors = state.get("errors", [])

    reason = ""

    if errors and errors[-1].get("code"):

        # Tool errors are written to be safe to show.

        reason = f"Reason: {errors[-1]['error']}. "

    return {

        "status": "failed",

        "final_answer": (

            "The workflow could not complete safely. "

            + reason +

            "Review the execution logs and errors."

        ),

        "files": {},

        "execution_log": log_event(
            state,
            "workflow",
            "failed",
            "Workflow terminated safely"
        )

    }

