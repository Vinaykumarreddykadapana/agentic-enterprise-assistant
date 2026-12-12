import re

import pandas as pd

from langchain_core.tools import tool

from tools.mcp_client import (
    MCPToolError,
    execute_sql,
    predict_sentiment,
    summarize_churn_risk
)


class AnalyticsAgent:

    def churn_analysis(self):

        result = execute_sql(
            """
            SELECT
                contract,
                total_customers,
                churned_customers,
                churn_rate
            FROM enterprise.v_churn_summary
            ORDER BY churn_rate DESC
            """
        )

        df = pd.DataFrame(result["records"])

        if df.empty:
            raise ValueError("No churn data available")

        df["churn_rate"] = pd.to_numeric(
            df["churn_rate"]
        )

        total_customers = int(
            df["total_customers"].sum()
        )

        churned_customers = int(
            df["churned_customers"].sum()
        )

        churn_rate = round(
            churned_customers / total_customers * 100,
            2
        )

        highest_risk = df.loc[
            df["churn_rate"].idxmax()
        ]

        return {

            "analysis_type": "churn",

            "total_customers": total_customers,

            "churned_customers": churned_customers,

            "retained_customers":
                total_customers - churned_customers,

            "overall_churn_rate": churn_rate,

            "highest_churn_contract":
                highest_risk["contract"],

            "highest_contract_churn_rate":
                float(highest_risk["churn_rate"]),

            "contract_breakdown":
                df.to_dict(orient="records"),

            "source_sql": result["sql"]

        }


    def revenue_analysis(self):

        result = execute_sql(
            """
            SELECT
                revenue_month,
                total_revenue,
                total_transactions
            FROM enterprise.v_monthly_revenue
            ORDER BY revenue_month
            """
        )

        df = pd.DataFrame(result["records"])

        if df.empty:
            raise ValueError("No revenue data available")

        df["total_revenue"] = pd.to_numeric(
            df["total_revenue"]
        )

        # Synthetic data ends on December 1, 2026.
        # Exclude the partial December month and
        # the potentially partial first month.

        df = df[
            (df["revenue_month"] >= "2025-01-01")
            &
            (df["revenue_month"] < "2026-12-01")
        ].copy()

        if df.empty:
            raise ValueError("No complete months available")

        df["growth_percentage"] = (
            df["total_revenue"]
            .pct_change()
            .mul(100)
            .round(2)
        )

        latest = df.iloc[-1]

        growth = latest["growth_percentage"]

        return {

            "analysis_type": "revenue",

            "total_revenue": round(
                float(df["total_revenue"].sum()), 2
            ),

            "latest_month": latest["revenue_month"],

            "latest_month_revenue": round(
                float(latest["total_revenue"]), 2
            ),

            "monthly_growth_percentage":
                None if pd.isna(growth)
                else float(growth),

            "best_revenue_month":
                df.loc[
                    df["total_revenue"].idxmax(),
                    "revenue_month"
                ],

            "monthly_breakdown":
                df.astype(object)
                .where(pd.notna(df), None)
                .to_dict(orient="records"),

            "data_type": "synthetic",

            "source_sql": result["sql"]

        }


    def support_analysis(self):

        result = execute_sql(
            """
            SELECT *
            FROM enterprise.v_support_summary
            ORDER BY total_tickets DESC
            """
        )

        df = pd.DataFrame(result["records"])

        if df.empty:
            raise ValueError("No support data available")

        total = int(df["total_tickets"].sum())

        resolved = int(
            df["resolved_tickets"].sum()
        )

        unresolved = int(
            df["unresolved_tickets"].sum()
        )

        # Reports may only use numbers that appear in the evidence,
        # so calculate each category's share here.

        df["share_of_unresolved"] = (
            df["unresolved_tickets"] / max(unresolved, 1) * 100
        ).round(2)

        # Rows are sorted by total tickets, so the first row is
        # not necessarily the one with the most unresolved.

        most_unresolved = df.loc[
            df["unresolved_tickets"].idxmax()
        ]

        return {

            "analysis_type": "support",

            "total_tickets": total,

            "resolved_tickets": resolved,

            "unresolved_tickets": unresolved,

            "resolution_rate": round(
                resolved / total * 100, 2
            ),

            "most_common_category":
                df.iloc[0]["category"],

            "most_unresolved_category":
                most_unresolved["category"],

            "most_unresolved_category_tickets":
                int(most_unresolved["unresolved_tickets"]),

            "most_unresolved_category_share_of_unresolved":
                float(most_unresolved["share_of_unresolved"]),

            "category_breakdown":
                df.to_dict(orient="records"),

            "data_type": "synthetic",

            "source_sql": result["sql"]

        }


    def escalation_analysis(self):

        result = execute_sql(
            """
            SELECT
                customer_id,
                contract,
                unresolved_tickets
            FROM enterprise.v_customer_360
            WHERE unresolved_tickets >= 3
            ORDER BY unresolved_tickets DESC
            LIMIT 100
            """
        )

        count_result = execute_sql(
            """
            SELECT COUNT(*) AS total
            FROM enterprise.v_customer_360
            WHERE unresolved_tickets >= 3
            """
        )

        return {

            "analysis_type": "escalation",

            "customers_requiring_review":
                count_result["records"][0]["total"],

            "customer_preview": result["records"],

            "data_type": "synthetic",

            "source_sql": [
                result["sql"],
                count_result["sql"]
            ]

        }


    def churn_risk_analysis(self):

        return {

            "analysis_type": "churn_risk",

            "data_type": "model predictions, not outcomes",

            **summarize_churn_risk()

        }


    def sentiment_analysis(self, question):

        # Classify the user's own words, not the planner's
        # description of them.

        quoted = re.search(
            r'["\u201c]([^"\u201c\u201d]+)["\u201d]', question or ""
        )

        if not quoted:

            raise MCPToolError(
                "INVALID_ARGUMENT",
                "Put the text to classify in double quotes"
            )

        return {

            "analysis_type": "sentiment",

            "data_type": "model prediction",

            "text": quoted.group(1),

            **predict_sentiment(quoted.group(1))

        }


    def run(self, analysis_type: str, question=None):

        if analysis_type == "sentiment":

            return self.sentiment_analysis(question)

        handlers = {

            "churn": self.churn_analysis,

            "revenue": self.revenue_analysis,

            "support": self.support_analysis,

            "escalation": self.escalation_analysis,

            "churn_risk": self.churn_risk_analysis

        }

        if analysis_type not in handlers:
            raise ValueError(
                f"Unsupported analysis: {analysis_type}"
            )

        return handlers[analysis_type]()


@tool
def analyse_business_data(analysis_type: str) -> dict:
    """
    Perform business analytics.

    Supported types:
    churn, revenue, support, escalation, churn_risk.
    """

    return AnalyticsAgent().run(analysis_type)


if __name__ == "__main__":

    import json

    analysis_type = input(
        "Analysis type: "
    ).strip().lower()

    result = AnalyticsAgent().run(analysis_type)

    print(json.dumps(result, indent=2, default=str))