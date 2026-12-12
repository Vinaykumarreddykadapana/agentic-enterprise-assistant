from langchain_core.runnables import RunnableLambda

from agents import validation_agent
from agents.validation_agent import ValidationAgent


def get_evidence():

    return {

        "A1": {

            "analysis_type": "churn",

            "total_customers": 1000,

            "churned_customers": 250,

            "retained_customers": 750,

            "overall_churn_rate": 25.0

        }

    }


def test_correct_metrics():

    evidence = get_evidence()

    issues = ValidationAgent().validate_metrics(
        evidence
    )

    assert issues == []


def test_incorrect_metrics():

    evidence = get_evidence()

    evidence["A1"]["overall_churn_rate"] = 50

    issues = ValidationAgent().validate_metrics(
        evidence
    )

    assert issues


def test_valid_citations():

    report = {

        "executive_summary":
            "Customer churn rate is 25% [A1].",

        "citations": ["A1"]

    }

    issues = ValidationAgent().validate_citations(
        report,
        get_evidence()
    )

    assert issues == []


def test_invalid_citations():

    report = {

        "executive_summary":
            "Customer churn rate is 25% [S99].",

        "citations": ["S99"]

    }

    issues = ValidationAgent().validate_citations(
        report,
        get_evidence()
    )

    assert issues


def test_missing_citations():

    report = {

        "executive_summary":
            "Customer churn rate is 25%.",

        "citations": []

    }

    issues = ValidationAgent().validate_citations(
        report,
        get_evidence()
    )

    assert issues


def test_numbers_must_appear_in_evidence():

    evidence = {
        **get_evidence(),
        "S1": {
            "content": "Probability of 0.70 or higher. "
                       "Three or more tickets. Up to 15 percent.",
            "chunk_index": 9
        }
    }

    validate = ValidationAgent().validate_numbers

    assert validate({
        "executive_summary": "1,000 customers, 25% churn [A1].",
        "recommendations": [
            "1. Review customers above 70% with 3 tickets.",
            "2. Offer up to 15%."
        ]
    }, evidence) == []

    assert len(validate({
        "executive_summary": "Churn is 31.5% [A1].",
        "key_findings": ["Discounts reach 9% [S1]."]
    }, evidence)) == 2


def test_percentages_must_be_percentages_in_evidence():

    evidence = {"A1": {
        "analysis_type": "support",
        "most_unresolved_category_tickets": 918,
        "category_breakdown": [{
            "avg_resolution_hours": "36.44",
            "share_of_unresolved": 17.26
        }]
    }}

    def validate(text):

        return ValidationAgent().validate_numbers(
            {"key_findings": [text]}, evidence
        )

    assert validate("918 tickets, 17.26%, 36.44 hours [A1].") == []

    # The hours exist in the evidence, but not as a share.

    for text in ("36.44% of tickets", "36.44 percent of tickets"):
        assert "not a percentage" in validate(text)[0]


def review_with(monkeypatch, verdicts):

    result = validation_agent.ValidationResult(reviews=[
        {"claim": "c", "reasoning": "r", "verdict": verdict}
        for verdict in verdicts
    ])

    class LLM:
        def with_structured_output(self, _):
            return RunnableLambda(lambda _: result)

    monkeypatch.setattr(validation_agent, "get_llm", LLM)

    return ValidationAgent().run({
        "executive_summary": "Churn is 25% [A1].",
        "citations": ["A1"]
    }, get_evidence())


def test_approval_follows_claim_verdicts(monkeypatch):

    assert review_with(monkeypatch, ["acceptable"])["approved"]

    rejected = review_with(
        monkeypatch, ["acceptable", "invented_policy"]
    )

    assert not rejected["approved"]
    assert len(rejected["unsupported_claims"]) == 1

    # An empty review must not count as approval.

    assert not review_with(monkeypatch, [])["approved"]


def test_policy_statement_must_cite_the_policy():

    evidence = {
        "A2": {
            "analysis_type": "support",
            "category_breakdown": [
                {"category": "Billing Issue", "total_tickets": 9},
                {"category": "Internet Outage", "total_tickets": 8}
            ]
        },
        "S1": {
            "source": "escalation_policy.txt",
            "content": "Repeated billing complaints should be "
                       "escalated to the billing operations team."
        }
    }

    def issues(finding):

        return ValidationAgent().validate_citation_sources(
            {"key_findings": [finding]}, evidence
        )

    policy = (
        "Repeated billing complaints should be escalated "
        "to the billing operations team"
    )

    assert "[S1]" in issues(f"{policy} [A2].")[0]
    assert issues(f"{policy} [S1].") == []
    assert issues(f"{policy} [A2][S1].") == []
    assert issues(
        "Internet Outage has fewer total tickets "
        "than Billing Issue [A2]."
    ) == []


def test_customer_is_not_called_a_contract():

    evidence = {"A1": {
        "analysis_type": "churn_risk",
        "highest_risk": [{"customer_id": "5150-ITWWB"}]
    }}

    def validate(text):

        return ValidationAgent().validate_numbers(
            {"key_findings": [text]}, evidence
        )

    [issue] = validate("The top contract is '5150-ITWWB' [A1].")

    assert "is a customer" in issue

    assert validate("The top customer is 5150-ITWWB [A1].") == []
