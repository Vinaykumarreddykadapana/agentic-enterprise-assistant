from pydantic import BaseModel, Field

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool

from config.llm import get_llm

from database.schema_context import BUSINESS_DEFINITIONS

from tools.mcp_client import (
    describe_table,
    execute_sql,
    list_tables
)


class SQLResponse(BaseModel):

    sql: str = Field(
        description="A single PostgreSQL SELECT query"
    )


SQL_PROMPT = ChatPromptTemplate.from_messages([

    (
        "system",
        """
You are an enterprise PostgreSQL analytics agent.

Generate one read-only SELECT query.

Rules:

- Use only the provided database schema.
- Fully qualify all physical table names.
- Prefer approved analytics views.
- Never generate INSERT, UPDATE, DELETE or DDL.
- Never access system tables.
- Never invent columns or data.
- Use NULLIF to prevent division by zero.
- Avoid SELECT * unless necessary.
- Use aggregate queries for population-level KPIs.
- Limit detailed customer records to 100 rows.
- Use only common analytical SQL functions.
- Return the requested structured SQL output.

Database schema:

{schema}
        """
    ),

    (
        "human",
        "{question}"
    )

])


def load_schema():

    """Describe the approved tables using MCP metadata."""

    sections = []

    for table in list_tables():

        details = describe_table(table["name"])

        lines = [
            f"{details['name']} ({table['type']}) - "
            f"{details['description']}"
        ]

        for column in details["columns"]:

            note = f", {column['note']}" if column["note"] else ""

            lines.append(
                f"- {column['name']}: "
                f"{column['data_type']}{note}"
            )

        sections.append("\n".join(lines))

    return "\n\n".join([*sections, BUSINESS_DEFINITIONS])


class SQLAgent:

    def __init__(self):

        self.llm = get_llm().with_structured_output(
            SQLResponse
        )

    def run(self, question: str, previous_error=None):

        chain = SQL_PROMPT | self.llm

        request = question

        if previous_error:

            request += (
                "\n\nThe previous query failed: "
                f"{previous_error}. Write a different query."
            )

        response = chain.invoke({

            "schema": load_schema(),

            "question": request

        })

        if response is None:
            raise ValueError(
                "The LLM did not generate valid SQL"
            )

        result = execute_sql(response.sql)

        result["question"] = question

        return result


@tool
def query_enterprise_database(question: str) -> dict:
    """
    Answer structured business questions by
    generating and executing validated read-only SQL.
    """

    return SQLAgent().run(question)


if __name__ == "__main__":

    question = input("Business question: ")

    result = SQLAgent().run(question)

    print("\nGenerated SQL:\n", result["sql"])

    print("\nRecords:\n", result["records"])

    print("\nRows:", result["row_count"])