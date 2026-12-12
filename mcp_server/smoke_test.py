"""
Start the MCP server and call every tool once.

Run with: python -m mcp_server.smoke_test
"""

import asyncio

from tools.mcp_client import MCPToolError, open_client


async def main():

    async with open_client() as client:

        print("Tools:", ", ".join(await client.list_tools()))

        tables = (await client.call("list_tables"))["tables"]

        print("Approved tables:", len(tables))

        table = await client.call(
            "describe_table",
            {"table_name": "enterprise.v_churn_summary"}
        )

        print(
            "v_churn_summary columns:",
            ", ".join(
                column["name"] for column in table["columns"]
            )
        )

        result = await client.call(
            "execute_readonly_sql",
            {
                "query":
                    "SELECT contract, churn_rate "
                    "FROM enterprise.v_churn_summary "
                    "ORDER BY churn_rate DESC"
            }
        )

        print("SQL rows:", result["records"])

        matches = (await client.call(
            "search_documents",
            {"query": "retention discount approval", "top_k": 2}
        ))["documents"]

        for match in matches:

            print(
                f"Document {match['document_id']}: "
                f"{match['document_name']} "
                f"(similarity {match['similarity']:.2f})"
            )

        document = await client.call(
            "get_document",
            {"document_id": matches[0]["document_id"]}
        )

        print("Fetched:", document["document_name"])

        try:

            await client.call(
                "execute_readonly_sql",
                {"query": "DELETE FROM enterprise.customers"}
            )

        except MCPToolError as error:

            print(f"Write blocked: {error.code}")

        else:

            raise SystemExit("FAIL: a write was accepted")


if __name__ == "__main__":

    asyncio.run(main())
