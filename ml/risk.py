"""Churn risk bands, as defined in the customer retention policy."""

HIGH_RISK = 0.70

MEDIUM_RISK = 0.40


def risk_level(probability):

    if not 0 <= probability <= 1:
        raise ValueError("A probability must be between 0 and 1")

    if probability >= HIGH_RISK:
        return "high"

    if probability >= MEDIUM_RISK:
        return "medium"

    return "low"
