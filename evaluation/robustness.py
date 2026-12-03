"""Summaries of metric changes relative to the complete-modality baseline."""


def performance_degradation(baseline: float, observed: float) -> float:
    """Return absolute score drop; positive values indicate degradation."""
    return baseline - observed
