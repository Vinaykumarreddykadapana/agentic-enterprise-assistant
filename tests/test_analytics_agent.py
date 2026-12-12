from agents.analytics_agent import AnalyticsAgent


def test_churn_analysis():

    result = AnalyticsAgent().churn_analysis()

    assert result["total_customers"] > 0

    assert (
        result["churned_customers"]
        + result["retained_customers"]
        == result["total_customers"]
    )

    assert 0 <= result["overall_churn_rate"] <= 100


def test_revenue_analysis():

    result = AnalyticsAgent().revenue_analysis()

    assert result["total_revenue"] >= 0

    assert result["monthly_breakdown"]


def test_support_analysis():

    result = AnalyticsAgent().support_analysis()

    assert (
        result["resolved_tickets"]
        + result["unresolved_tickets"]
        == result["total_tickets"]
    )

    assert 0 <= result["resolution_rate"] <= 100

    most_unresolved = max(
        result["category_breakdown"],
        key=lambda row: row["unresolved_tickets"]
    )

    assert result["most_unresolved_category"] == (
        most_unresolved["category"]
    )

    assert result["most_unresolved_category_tickets"] == (
        most_unresolved["unresolved_tickets"]
    )

    assert abs(sum(
        row["share_of_unresolved"]
        for row in result["category_breakdown"]
    ) - 100) < 0.1


def test_escalation_analysis():

    result = AnalyticsAgent().escalation_analysis()

    assert result["customers_requiring_review"] >= 0

    for customer in result["customer_preview"]:

        assert customer["unresolved_tickets"] >= 3
