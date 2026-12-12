"""
Sentiment predictions from a Databricks serving endpoint.

The contract follows the registered model
amazon_food_reviews.reviews.sentiment_classifier: it receives a
text column and returns sentiment, confidence and one probability
per class. Without configuration, predictions are unavailable;
this module never substitutes invented results.
"""

from urllib.parse import quote, urlparse

import httpx

from pydantic import BaseModel, Field, ValidationError

from config.settings import settings


TIMEOUT_SECONDS = 30

LABELS = ("negative", "neutral", "positive")


class PredictionUnavailableError(RuntimeError):

    """The provider is not configured or did not answer."""

    def __init__(self, message, retryable=False):

        super().__init__(message)

        self.retryable = retryable


class SentimentPrediction(BaseModel):

    sentiment: str = Field(pattern="^(negative|neutral|positive)$")

    # The highest class probability.

    confidence: float = Field(ge=0, le=1)


def predict_sentiment(text, client=None):

    host = settings.DATABRICKS_HOST.rstrip("/")
    token = settings.DATABRICKS_TOKEN
    endpoint = settings.SENTIMENT_ENDPOINT

    if not (host and token):

        raise PredictionUnavailableError(
            "The sentiment provider is not configured"
        )

    if urlparse(host).scheme != "https":

        raise PredictionUnavailableError(
            "DATABRICKS_HOST must start with https://"
        )

    request = client or httpx.Client(timeout=TIMEOUT_SECONDS)

    try:

        response = request.post(
            f"{host}/serving-endpoints/"
            f"{quote(endpoint, safe='')}/invocations",
            headers={"Authorization": f"Bearer {token}"},
            json={"dataframe_records": [{"text": text}]}
        )

    except httpx.HTTPError as error:

        raise PredictionUnavailableError(
            "The sentiment provider did not respond",
            retryable=True
        ) from error

    finally:

        if client is None:
            request.close()

    if response.status_code in (401, 403):

        raise PredictionUnavailableError(
            "The sentiment provider refused the credentials"
        )

    if response.status_code != 200:

        raise PredictionUnavailableError(
            "The sentiment provider returned an error",
            retryable=response.status_code in (429, 503, 504)
        )

    try:

        [row] = response.json()["predictions"]

        prediction = SentimentPrediction.model_validate(row)

    except (
        KeyError, TypeError, ValueError, ValidationError
    ) as error:

        raise PredictionUnavailableError(
            "The sentiment provider returned an unknown format"
        ) from error

    return {
        **prediction.model_dump(),
        "source": "databricks_serving",
        "model": endpoint
    }
