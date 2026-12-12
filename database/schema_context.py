SCHEMA_NAME = "enterprise"


BUSINESS_DEFINITIONS = """
Business definitions:

1. Churn rate is churned customers divided by
   total customers multiplied by 100.

2. Revenue is SUM(sales.amount).

3. Unresolved tickets have status other
   than 'Resolved'.

4. Prefer existing analytics views.

5. Sales and support records are synthetic.

6. The churn_predictions table may be empty
   until ML integration is completed.

7. Sales data uses a synthetic reference date
   of December 1, 2026.
"""


ALLOWED_TABLES = {

    "customers",
    "sales",
    "support_tickets",
    "churn_predictions",
    "v_churn_summary",
    "v_monthly_revenue",
    "v_support_summary",
    "v_customer_360"

}


TABLE_DESCRIPTIONS = {

    "customers": "Customer profiles and churn outcome.",
    "sales": "Synthetic sales transactions.",
    "support_tickets": "Synthetic support tickets.",
    "churn_predictions":
        "Churn model output. May be empty.",
    "v_churn_summary": "Churn rate by contract type.",
    "v_monthly_revenue": "Synthetic revenue by month.",
    "v_support_summary":
        "Synthetic ticket totals by category.",
    "v_customer_360":
        "One row per customer with sales and ticket totals."

}


COLUMN_NOTES = {

    ("customers", "customer_id"): "primary key",
    ("customers", "tenure"): "months",
    ("v_customer_360", "tenure"): "months",
    ("v_churn_summary", "churn_rate"): "percentage"

}
