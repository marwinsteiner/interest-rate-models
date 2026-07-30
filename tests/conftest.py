# tests/conftest.py
import numpy as np
import pytest

from src.interest_rate_models.termstructure import DiscountCurve


@pytest.fixture
def market_curve() -> DiscountCurve:
    """A gently upward-sloping zero curve."""
    times = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0])
    zeros = np.array([0.030, 0.031, 0.032, 0.034, 0.035, 0.037, 0.038, 0.039])
    return DiscountCurve.from_zero_rates(times, zeros)


@pytest.fixture
def flat_curve() -> DiscountCurve:
    return DiscountCurve.flat(0.03)
