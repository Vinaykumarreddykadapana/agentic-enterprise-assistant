"""Churn predictions, the Databricks adapters and monitoring."""

import httpx
import numpy as np
import pandas as pd
import pytest

from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from agents.analytics_agent import AnalyticsAgent
from agents.validation_agent import ValidationAgent

from config.settings import settings

from database.connection import engine as admin_engine

from ml import churn_model, predictions
from ml.connection import get_ingest_engine
from ml.databricks_import import load_export
from ml.monitoring import check_drift
from ml.risk import risk_level
from ml.sentiment import (
    PredictionUnavailableError,
    predict_sentiment
)

from tools import mcp_client
from tools.mcp_client import MCPToolError


@pytest.mark.parametrize("probability, level", [
    (0, "low"), (0.3999, "low"), (0.40, "medium"),
    (0.6999, "medium"), (0.70, "high"), (1, "high")
])
def test_risk_bands(probability, level):

    assert risk_level(probability) == level


@pytest.fixture
def customers():

    with admin_engine.connect() as connection:

        return connection.execute(text(
            "SELECT customer_id FROM enterprise.customers "
            "ORDER BY customer_id LIMIT 12"
        )).scalars().all()


@pytest.fixture
def remove_batches():

    """Delete only the batches that a test created."""

    version = "pytest-model"

    yield version

    with admin_engine.begin() as connection:

        connection.execute(text(
            "DELETE FROM enterprise.churn_predictions "
            "WHERE model_version = :version"
        ), {"version": version})


def count_rows(version):

    with admin_engine.connect() as connection:

        return connection.execute(text(
            "SELECT COUNT(*) FROM enterprise.churn_predictions "
            "WHERE model_version = :version"
        ), {"version": version}).scalar()


def test_loading_a_batch_twice_adds_nothing(
    customers, remove_batches
):

    for _ in range(2):

        predictions.save_predictions(
            customers, [0.5] * 12, remove_batches, "local_model"
        )

    assert count_rows(remove_batches) == 12


def test_batch_is_all_or_nothing(customers, remove_batches):

    for ids, scores in [
        ([*customers[:2], "NO-SUCH-CUSTOMER"], [0.1, 0.2, 0.3]),
        ([customers[0]] * 2, [0.1, 0.2]),
        (customers[:2], [0.1, 1.5]),
        ([], [])
    ]:

        with pytest.raises(ValueError):

            predictions.save_predictions(
                ids, scores, remove_batches, "local_model"
            )

    assert count_rows(remove_batches) == 0


def test_databricks_export(customers, remove_batches, tmp_path):

    """Uses a made-up file: this is not live Databricks data."""

    path = tmp_path / "export.csv"

    pd.DataFrame({
        "customerID": customers,
        "churn_probability": np.linspace(0.1, 0.9, 12),
        "predicted_churn": 0
    }).to_csv(path, index=False)

    assert load_export(path, remove_batches) == 12

    for frame, message in [
        (pd.DataFrame({"customerID": customers}), "Missing"),
        (pd.DataFrame({
            "customerID": customers,
            "churn_probability": ["bad"] * 12
        }), "between 0 and 1"),
        (pd.DataFrame({
            "customerID": customers,
            "churn_probability": [0, 1] * 6
        }), "labels")
    ]:

        frame.to_csv(path, index=False)

        with pytest.raises(ValueError, match=message):
            load_export(path, remove_batches)


@pytest.mark.parametrize("statement", [
    "DELETE FROM enterprise.churn_predictions WHERE FALSE",
    "UPDATE enterprise.customers SET tenure = 1 WHERE FALSE",
    "SELECT * FROM enterprise.sales LIMIT 1"
])
def test_ingestion_role_is_restricted(statement):

    with get_ingest_engine().connect() as connection:

        with pytest.raises(DBAPIError) as error:
            connection.execute(text(statement))

        assert error.value.orig.sqlstate == "42501"


def test_missing_feature_is_rejected():

    with pytest.raises(ValueError, match="contract"):

        churn_model.prepare(
            churn_model.load_customers().drop(columns="contract")
        )


def test_drift_is_detected():

    generator = np.random.default_rng(1)

    reference = pd.DataFrame({
        "tenure": generator.normal(30, 10, 2000),
        "contract": generator.choice(["a", "b"], 2000)
    })

    assert check_drift(reference, reference)["drifted"] == []

    changed = reference.assign(tenure=reference["tenure"] + 25)

    assert check_drift(reference, changed)["drifted"] == ["tenure"]


# --------------------------------------------------
# SENTIMENT
# --------------------------------------------------

@pytest.fixture
def databricks(monkeypatch):

    """Configure a workspace whose responses the test controls."""

    monkeypatch.setattr(
        settings, "DATABRICKS_HOST", "https://example.invalid"
    )

    monkeypatch.setattr(settings, "DATABRICKS_TOKEN", "test-token")

    def client(handler):

        return httpx.Client(
            transport=httpx.MockTransport(handler)
        )

    return client


def test_sentiment_contract(databricks):

    def handler(request):

        assert request.url.path == (
            "/serving-endpoints/sentiment-model-endpoint"
            "/invocations"
        )

        assert request.headers["authorization"] == (
            "Bearer test-token"
        )

        return httpx.Response(200, json={"predictions": [{
            "sentiment": "negative",
            "confidence": 0.91,
            "negative_probability": 0.91
        }]})

    result = predict_sentiment("Terrible", databricks(handler))

    assert result["sentiment"] == "negative"
    assert result["confidence"] == 0.91
    assert result["source"] == "databricks_serving"


@pytest.mark.parametrize("status, body, retryable", [
    (401, {}, False),
    (503, {}, True),
    (200, {"predictions": []}, False),
    (200, {"predictions": [{"label": "good"}]}, False),
    (200, {"predictions": [
        {"sentiment": "negative", "confidence": 7}
    ]}, False)
])
def test_sentiment_failures(databricks, status, body, retryable):

    client = databricks(
        lambda _: httpx.Response(status, json=body)
    )

    with pytest.raises(PredictionUnavailableError) as error:
        predict_sentiment("Hello", client)

    assert error.value.retryable is retryable
    assert "test-token" not in str(error.value)


def test_unreachable_provider(databricks):

    def handler(_):
        raise httpx.ConnectError("no route")

    with pytest.raises(PredictionUnavailableError) as error:
        predict_sentiment("Hello", databricks(handler))

    assert error.value.retryable is True


# --------------------------------------------------
# THROUGH MCP
# --------------------------------------------------

def test_churn_risk_through_mcp():

    result = AnalyticsAgent().run("churn_risk")

    assert result["model_version"]
    assert result["current_customers"] > 0

    assert ValidationAgent().validate_metrics({"A1": result}) == []

    broken = {**result, "high_risk_customers": -1}

    assert ValidationAgent().validate_metrics({"A1": broken})

    if result["highest_risk"]:

        top = result["highest_risk"][0]

        single = mcp_client.get_churn_risk(top["customer_id"])

        assert single["risk_level"] == "high"
        assert single["churn_probability"] == (
            top["churn_probability"]
        )

    with pytest.raises(MCPToolError) as error:
        mcp_client.get_churn_risk("NO-SUCH-CUSTOMER")

    assert error.value.code == "NOT_FOUND"


@pytest.mark.skipif(
    bool(settings.DATABRICKS_TOKEN),
    reason="A real Databricks workspace is configured"
)
def test_sentiment_is_honest_when_not_configured():

    with pytest.raises(MCPToolError) as error:

        AnalyticsAgent().run(
            "sentiment", question='Classify "I love it"'
        )

    assert error.value.code == "PREDICTION_UNAVAILABLE"

    with pytest.raises(MCPToolError, match="double quotes"):
        AnalyticsAgent().run("sentiment", question="Classify this")
