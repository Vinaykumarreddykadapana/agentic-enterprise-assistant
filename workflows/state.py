from typing import TypedDict, Literal


class AgentTask(TypedDict):

    task_id: str

    agent: Literal[
        "sql",
        "research",
        "analytics"
    ]

    instruction: str

    analysis_type: str

    status: Literal[
        "pending",
        "running",
        "completed",
        "failed"
    ]

    attempts: int


class EnterpriseState(TypedDict, total=False):

    run_id: str

    question: str

    preferences: list[str]

    plan: list[AgentTask]

    current_task: AgentTask | None

    evidence: dict

    report: dict

    validation: dict

    validation_feedback: list[str]

    errors: list[dict]

    execution_log: list[dict]

    tool_calls: list[dict]

    report_attempts: int

    report_generation_failures: int

    validation_attempts: int

    charts: list[str]

    approval: dict

    files: dict

    status: str

    final_answer: str