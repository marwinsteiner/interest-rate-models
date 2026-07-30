# tests/test_termstructure.py
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.interest_rate_models.termstructure import DiscountCurve


class TestConstruction:
    def test_from_discount_factors(self):
        curve = DiscountCurve([1.0, 2.0], [0.97, 0.94])
        assert float(curve.discount(1.0)) == pytest.approx(0.97)
        assert float(curve.discount(2.0)) == pytest.approx(0.94)

    def test_discount_at_zero_is_one(self, market_curve):
        assert float(market_curve.discount(0.0)) == pytest.approx(1.0)

    def test_from_zero_rates_round_trip(self, market_curve):
        assert float(market_curve.zero_rate(2.0)) == pytest.approx(0.034, abs=1e-12)
        assert float(market_curve.zero_rate(10.0)) == pytest.approx(0.039, abs=1e-12)

    def test_rejects_non_increasing_times(self):
        with pytest.raises(ValueError):
            DiscountCurve([1.0, 1.0], [0.97, 0.94])
        with pytest.raises(ValueError):
            DiscountCurve([2.0, 1.0], [0.97, 0.94])

    def test_rejects_negative_times(self):
        with pytest.raises(ValueError):
            DiscountCurve([-1.0, 1.0], [0.97, 0.94])

    def test_rejects_bad_discount_factors(self):
        with pytest.raises(ValueError):
            DiscountCurve([1.0], [0.0])
        with pytest.raises(ValueError):
            DiscountCurve([1.0], [-0.5])

    def test_accepts_negative_rates(self):
        curve = DiscountCurve.flat(-0.005)
        assert float(curve.discount(2.0)) == pytest.approx(np.exp(0.01))

    def test_rejects_shape_mismatch(self):
        with pytest.raises(ValueError):
            DiscountCurve([1.0, 2.0], [0.97])


class TestFlatCurve:
    def test_discount(self, flat_curve):
        t = np.array([0.5, 1.0, 5.0, 30.0])
        np.testing.assert_allclose(flat_curve.discount(t), np.exp(-0.03 * t), rtol=1e-12)

    def test_zero_rate_constant(self, flat_curve):
        t = np.array([0.1, 1.0, 7.0, 25.0])
        np.testing.assert_allclose(flat_curve.zero_rate(t), 0.03, rtol=1e-10)

    def test_inst_forward_constant(self, flat_curve):
        t = np.array([0.0, 0.5, 1.0, 10.0])
        np.testing.assert_allclose(flat_curve.inst_forward(t), 0.03, atol=1e-10)

    def test_forward_rate_matches_simple_compounding(self, flat_curve):
        f = flat_curve.forward_rate(1.0, 1.5)
        expected = (np.exp(0.03 * 0.5) - 1.0) / 0.5
        assert f == pytest.approx(expected, rel=1e-12)


class TestCurveShape:
    def test_discount_decreasing(self, market_curve):
        t = np.linspace(0.0, 12.0, 400)
        p = market_curve.discount(t)
        assert np.all(np.diff(p) < 0)

    def test_zero_rate_interpolates_pillars(self, market_curve):
        for t, r in [(0.25, 0.030), (5.0, 0.037)]:
            assert float(market_curve.zero_rate(t)) == pytest.approx(r, abs=1e-12)

    def test_inst_forward_continuous(self, market_curve):
        t = np.linspace(0.01, 10.0, 1000)
        f = market_curve.inst_forward(t)
        assert np.all(np.abs(np.diff(f)) < 0.01)

    def test_forward_consistent_with_log_discount_derivative(self, market_curve):
        t, h = 3.7, 1e-5
        fd = (np.log(float(market_curve.discount(t - h)))
              - np.log(float(market_curve.discount(t + h)))) / (2 * h)
        assert float(market_curve.inst_forward(t)) == pytest.approx(fd, rel=1e-6)

    def test_flat_forward_extrapolation(self, market_curve):
        f_end = float(market_curve.inst_forward(10.0))
        assert float(market_curve.inst_forward(15.0)) == pytest.approx(f_end)
        p15 = float(market_curve.discount(15.0))
        p10 = float(market_curve.discount(10.0))
        assert np.log(p10 / p15) == pytest.approx(5.0 * f_end, rel=1e-12)

    def test_zero_rate_at_zero_is_short_end_forward(self, market_curve):
        assert float(market_curve.zero_rate(0.0)) == pytest.approx(
            float(market_curve.inst_forward(0.0))
        )

    def test_negative_time_rejected(self, market_curve):
        with pytest.raises(ValueError):
            market_curve.discount(-0.5)
        with pytest.raises(ValueError):
            market_curve.inst_forward(-1.0)

    def test_forward_rate_argument_validation(self, market_curve):
        with pytest.raises(ValueError):
            market_curve.forward_rate(2.0, 1.0)
        with pytest.raises(ValueError):
            market_curve.forward_rate(-1.0, 1.0)

    def test_repr(self, market_curve):
        assert "DiscountCurve" in repr(market_curve)


@settings(max_examples=50, deadline=None)
@given(
    rate=st.floats(min_value=-0.01, max_value=0.15),
    t=st.floats(min_value=0.0, max_value=50.0),
)
def test_flat_curve_discount_property(rate, t):
    curve = DiscountCurve.flat(rate)
    assert float(curve.discount(t)) == pytest.approx(np.exp(-rate * t), rel=1e-9)


@settings(max_examples=30, deadline=None)
@given(
    fwds=st.lists(
        st.floats(min_value=0.001, max_value=0.12), min_size=2, max_size=8
    )
)
def test_positive_forwards_give_positive_decreasing_discounts(fwds):
    # Cumulative log-discount built from positive annual forwards
    times = np.arange(1.0, len(fwds) + 1.0)
    dfs = np.exp(-np.cumsum(np.array(fwds)))
    curve = DiscountCurve(times, dfs)
    t = np.linspace(0.01, float(times[-1]) + 5.0, 100)
    p = curve.discount(t)
    assert np.all(p > 0)
    # PCHIP may clamp the end slope to zero, so extrapolated discounts
    # can be flat, but never increasing.
    assert np.all(np.diff(p) <= 1e-15)
    assert np.all(p <= 1.0 + 1e-12)
