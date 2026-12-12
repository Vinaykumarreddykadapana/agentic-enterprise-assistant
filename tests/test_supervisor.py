import pytest

from langchain_core.runnables import RunnableLambda

from agents import supervisor

from workflows.routing import (

    route_supervisor,

    route_dispatcher,

    route_validation

)


def test_supervisor_supported():

    state = {
        "status": "planned"
    }

    assert route_supervisor(state) == "dispatcher"


def test_supervisor_unsupported():

    state = {
        "status": "unsupported"
    }

    assert route_supervisor(state) == "end"


def test_sql_routing():

    state = {

        "status": "executing",

        "current_task": {

            "agent": "sql"

        }

    }

    assert route_dispatcher(state) == "sql"


def test_research_routing():

    state = {

        "status": "executing",

        "current_task": {

            "agent": "research"

        }

    }

    assert route_dispatcher(state) == "research"


def test_analytics_routing():

    state = {

        "status": "executing",

        "current_task": {

            "agent": "analytics"

        }

    }

    assert route_dispatcher(state) == "analytics"


def test_reporting_routing():

    state = {

        "status": "tasks_completed"

    }

    assert route_dispatcher(state) == "reporting"


def test_validation_retry():

    state = {

        "status": "validation_failed",

        "validation_attempts": 1

    }

    assert route_validation(state) == "reporting"


def test_validation_max_retries():

    state = {

        "status": "validation_failed",

        "validation_attempts": 3

    }

    assert route_validation(state) == "failure"


def test_validation_success():

    state = {

        "status": "validated",

        "report_attempts": 1

    }

    # A validated draft goes to a reviewer, not to export.

    assert route_validation(state) == "prepare_approval"


def planner(monkeypatch, plans):

    """Replace the model with a list of answers."""

    requests = []

    remaining = iter(plans)

    def answer(prompt):

        requests.append(prompt.to_string())

        return supervisor.TaskPlan(
            supported=True, reason="", tasks=next(remaining)
        )

    class LLM:

        def with_structured_output(self, _):
            return RunnableLambda(answer)

    monkeypatch.setattr(supervisor, "get_llm", LLM)

    return requests


INVALID = [{"agent": "analytics", "instruction": "Analyse"}]

VALID = [{
    "agent": "analytics",
    "instruction": "Analyse churn",
    "analysis_type": "churn"
}]


def test_invalid_plan_is_corrected(monkeypatch):

    requests = planner(monkeypatch, [INVALID, VALID])

    result = supervisor.SupervisorAgent().run("Analyse churn")

    assert result["plan"][0]["analysis_type"] == "churn"

    assert "Invalid analytics type: none" in requests[1]


def test_planning_attempts_are_bounded(monkeypatch):

    requests = planner(monkeypatch, [INVALID] * 5)

    with pytest.raises(ValueError, match="Invalid analytics"):
        supervisor.SupervisorAgent().run("Analyse churn")

    assert len(requests) == supervisor.MAX_PLAN_ATTEMPTS


def test_same_analysis_is_planned_once(monkeypatch):

    planner(monkeypatch, [[
        *VALID, {**VALID[0], "instruction": "Find highest churn"}
    ]])

    result = supervisor.SupervisorAgent().run("Analyse churn")

    assert len(result["plan"]) == 1


def test_planned_writes_are_sent_back(monkeypatch):

    write = [*VALID, {
        "agent": "sql",
        "instruction": "Update the status of these customers"
    }]

    requests = planner(monkeypatch, [write, VALID])

    result = supervisor.SupervisorAgent().run("What should we do?")

    assert [task["agent"] for task in result["plan"]] == [
        "analytics"
    ]

    assert "changes data" in requests[1]
