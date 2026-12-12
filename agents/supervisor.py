
import re

from typing import Literal

from pydantic import BaseModel, Field

from langchain_core.prompts import ChatPromptTemplate

from config.llm import get_llm


MAX_PLAN_ATTEMPTS = 3

WRITE_INSTRUCTION = re.compile(
    r"\s*(update|delete|insert|remove|drop|truncate|alter|modify)\b",
    re.IGNORECASE
)


# --------------------------------------------------
# TASK MODELS
# --------------------------------------------------

class PlannedTask(BaseModel):

    agent: Literal[
        "sql",
        "research",
        "analytics"
    ]

    instruction: str

    analysis_type: Literal[
        "none",
        "churn",
        "revenue",
        "support",
        "escalation",
        "churn_risk",
        "sentiment"
    ] = "none"


class TaskPlan(BaseModel):

    supported: bool

    reason: str

    tasks: list[PlannedTask] = Field(
        default_factory=list,
        max_length=6
    )


# --------------------------------------------------
# SUPERVISOR PROMPT
# --------------------------------------------------

SUPERVISOR_PROMPT = ChatPromptTemplate.from_messages([

    (
        "system",
        """
You are the supervisor of an enterprise AI system.

Your responsibility is to understand the user's
request and create an executable task plan.

AVAILABLE AGENTS:

1. SQL Agent
   - Retrieve structured business information.
   - Generate read-only PostgreSQL queries.
   - Answer customer, sales and support questions.

2. Research Agent
   - Retrieve company policies.
   - Search enterprise documents.
   - Find approval requirements and procedures.
   - Policies exist for customer retention, refunds,
     support SLA, escalation and data privacy. Name the
     matching policy in the instruction. Churn and customer
     segments belong to the customer retention policy.

3. Analytics Agent
   - Calculate business KPIs.
   - Supported analysis types:
     churn, revenue, support, escalation,
     churn_risk, sentiment.

PLANNING RULES:

- Select only agents necessary for the request.
- Break complex questions into independent tasks.
- Use no more than six tasks.
- Do not repeat identical tasks.
- One churn analytics task already returns the churn rate
  of every contract type and the highest-churn contract.
  Do not add another task to find them.
- Churn analytics includes contract-level churn rates
  and identifies the highest-churn contract. Do not add
  a separate SQL task for the same churn analysis.

ANALYTICS CLASSIFICATION:

- Every analytics task MUST have a valid analysis_type.
- Never use "none" for analytics tasks.
- Use "churn" for observed churn rates in the past.
- Use "churn_risk" for predicted risk: which customers are
  likely to leave, high-risk customers, or an ML model.
- Use "sentiment" to classify text that the user quotes.
- Use "revenue" for sales and revenue analysis.
- Use "support" for support performance analysis.
- Use "escalation" for escalation analysis.

SQL AND RESEARCH CLASSIFICATION:

- SQL tasks MUST use analysis_type "none".
- Research tasks MUST use analysis_type "none".

OTHER RULES:

- Never plan database writes or external actions.
- Never invent unavailable capabilities.
- Tasks must be independently executable using
  the original user request and existing data.
- If the request is outside supported capabilities,
  set supported to false and explain why.

Reporting and validation are automatically
performed by the workflow after task execution.

Do not include reporting or validation tasks.

Return only output matching the requested schema.
        """
    ),

    (
        "human",
        "{question}"
    )

])


# --------------------------------------------------
# SUPERVISOR AGENT
# --------------------------------------------------

class SupervisorAgent:

    def __init__(self):

        self.llm = get_llm().with_structured_output(
            TaskPlan
        )

    def run(self, question: str):

        """Plan the request, correcting an invalid plan."""

        if not question.strip():
            raise ValueError("Question cannot be empty")

        request = question

        for attempt in range(1, MAX_PLAN_ATTEMPTS + 1):

            try:

                return self.create_plan(request)

            except ValueError as error:

                if attempt == MAX_PLAN_ATTEMPTS:
                    raise

                request = (
                    f"{question}\n\n"
                    f"Your previous plan was invalid: {error}. "
                    "Create a corrected plan."
                )

    def create_plan(self, request):

        chain = SUPERVISOR_PROMPT | self.llm

        response = chain.invoke({
            "question": request
        })

        if response is None:

            raise ValueError(
                "Supervisor failed to create a plan"
            )

        if not response.supported:

            return {
                "supported": False,
                "reason": response.reason,
                "plan": []
            }

        if not response.tasks:

            raise ValueError("Empty execution plan")

        plan = []

        seen = set()

        for task in response.tasks:

            if not task.instruction.strip():

                raise ValueError(
                    "Empty task instruction"
                )

            # The SQL role is read-only, so this could never run.

            if task.agent == "sql" and WRITE_INSTRUCTION.match(
                task.instruction
            ):

                raise ValueError(
                    "A task changes data, which is not possible. "
                    "If the user asked for that change, set "
                    "supported to false. If not, leave the "
                    "task out"
                )

            if task.agent == "analytics":

                if task.analysis_type not in {
                    "churn",
                    "revenue",
                    "support",
                    "escalation",
                    "churn_risk",
                    "sentiment"
                }:

                    raise ValueError(
                        f"Invalid analytics type: "
                        f"{task.analysis_type}"
                    )

            elif task.analysis_type != "none":

                raise ValueError(
                    "SQL and research tasks "
                    "must use analysis_type none"
                )

            # An analytics result depends only on its type,
            # so differently worded tasks are still duplicates.

            signature = (
                task.agent,
                (
                    ""
                    if task.agent == "analytics"
                    else task.instruction.strip().lower()
                ),
                task.analysis_type
            )

            if signature in seen:
                continue

            seen.add(signature)

            plan.append({

                "task_id": f"T{len(plan) + 1}",

                "agent": task.agent,

                "instruction": task.instruction,

                "analysis_type": task.analysis_type,

                "status": "pending",

                "attempts": 0

            })

        return {

            "supported": True,

            "reason": response.reason,

            "plan": plan

        }


# --------------------------------------------------
# LOCAL TEST
# --------------------------------------------------

if __name__ == "__main__":

    import json

    question = input("Business request: ")

    try:

        result = SupervisorAgent().run(question)

        print(
            json.dumps(
                result,
                indent=2
            )
        )

    except Exception as error:

        print(f"Supervisor Error: {error}")
