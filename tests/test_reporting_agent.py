import pytest

from agents import reporting_agent


def run_with(monkeypatch, summary, citations):
    class StructuredOutput:
        def with_structured_output(self, _):
            return object()

    class Chain:
        def invoke(self, _):
            return reporting_agent.ReportContent(
                title="Churn",
                executive_summary=summary,
                key_findings=["The rate was 20% [A1]."],
                recommendations=["Review the result [A1]."],
                limitations=[],
                citations=citations,
            )

    class Prompt:
        def __or__(self, _):
            return Chain()

    monkeypatch.setattr(
        reporting_agent,
        "get_llm",
        lambda: StructuredOutput()
    )
    monkeypatch.setattr(reporting_agent, "REPORT_PROMPT", Prompt())

    return reporting_agent.ReportingAgent().run(
        question="Summarize churn.",
        evidence={"A1": {"analysis_type": "churn"}},
    )


def test_inline_citations_are_added_to_citation_registry(monkeypatch):
    for citations in ([], ["Data source: enterprise.customers"]):
        report = run_with(
            monkeypatch, "Churn was elevated [A1].", citations
        )
        assert report["citations"] == ["A1"]


def test_unknown_citations_are_refused(monkeypatch):
    with pytest.raises(ValueError, match="Unknown evidence"):
        run_with(monkeypatch, "Churn was elevated [A1].", ["S99"])

    with pytest.raises(ValueError, match="Invalid inline"):
        run_with(monkeypatch, "Churn was elevated [S99].", [])


def test_grouped_citations_are_split():
    split = reporting_agent.split_grouped_citations

    assert split("Rate is 42.71% [A1, Q2].") == "Rate is 42.71% [A1][Q2]."
    assert split(["x [A1; Q2 and S1]", "y [A1]"]) == [
        "x [A1][Q2][S1]",
        "y [A1]",
    ]
    assert split("See [note, A1].") == "See [note, A1]."
