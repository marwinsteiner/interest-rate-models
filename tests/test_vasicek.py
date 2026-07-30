# tests/test_vasicek.py
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.interest_rate_models.short_rate.vasicek import Vasicek
from src.interest_rate_models.termstructure import DiscountCurve


@pytest.fixture
def model() -> Vasicek:
    return Vasicek(kappa=0.86, theta=0.05, sigma=0.02, r0=0.03)


class TestValidation:
    def test_rejects_bad_params(self):
        with pytest.raises(ValueError):
            Vasicek(kappa=0.0, theta=0.05, sigma=0.02)
        with pytest.raises(ValueError):
            Vasicek(kappa=0.5, theta=0.05, sigma=-0.01)

    def test_requires_rate_when_no_r0(self):
        m = Vasicek(kappa=0.5, theta=0.05, sigma=0.02)
        with pytest.raises(ValueError):
            m.bond_price(0.0, 1.0)

    def test_rejects_T_before_t(self, model):
        with pytest.raises(ValueError):
            model.bond_price(2.0, 1.0)


class TestBondPrice:
    def test_zero_maturity_is_one(self, model):
        assert model.bond_price(1.0, 1.0, r=0.04) == pytest.approx(1.0)

    def test_decreasing_in_rate(self, model):
        p_low = model.bond_price(0.0, 5.0, r=0.01)
        p_high = model.bond_price(0.0, 5.0, r=0.08)
        assert p_low > p_high

    def test_matches_hand_computed_affine_coefficients(self, model):
        # For tau = 2: B = (1 - exp(-2 kappa)) / kappa, then
        # ln A = (theta - sigma^2/(2 kappa^2)) (B - tau) - sigma^2 B^2/(4 kappa)
        k, th, s, tau, r = 0.86, 0.05, 0.02, 2.0, 0.03
        B = (1 - np.exp(-k * tau)) / k
        ln_A = (th - s**2 / (2 * k**2)) * (B - tau) - s**2 * B**2 / (4 * k)
        expected = np.exp(ln_A - B * r)
        assert model.bond_price(0.0, 2.0) == pytest.approx(expected, rel=1e-14)

    def test_long_end_zero_rate_limit(self, model):
        # R(0, T) -> theta - sigma^2 / (2 kappa^2) as T -> infinity
        r_inf = model.theta - model.sigma**2 / (2 * model.kappa**2)
        assert model.zero_rate(0.0, 400.0) == pytest.approx(r_inf, abs=1e-3)

    def test_mc_bond_price_matches_analytic(self, model):
        T = 2.0
        times, paths = model.simulate(T, n_steps=400, n_paths=40_000, seed=7)
        integral = np.trapezoid(paths, times, axis=1)
        mc = float(np.mean(np.exp(-integral)))
        assert mc == pytest.approx(model.bond_price(0.0, T), rel=2e-3)


class TestMoments:
    def test_simulated_moments_match_analytic(self, model):
        T = 3.0
        _, paths = model.simulate(T, n_steps=30, n_paths=100_000, seed=11)
        terminal = paths[:, -1]
        se = np.sqrt(model.variance(T) / terminal.size)
        assert float(np.mean(terminal)) == pytest.approx(model.mean(T), abs=4 * se)
        assert float(np.var(terminal)) == pytest.approx(model.variance(T), rel=0.02)

    def test_mean_reverts_to_theta(self, model):
        assert model.mean(200.0) == pytest.approx(model.theta)

    def test_variance_stationary_limit(self, model):
        v_inf = model.sigma**2 / (2 * model.kappa)
        assert model.variance(200.0) == pytest.approx(v_inf)


class TestBondOption:
    def test_put_call_parity(self, model):
        T, S, K = 1.0, 3.0, 0.9
        call = model.bond_option(T, S, K, kind="call")
        put = model.bond_option(T, S, K, kind="put")
        parity = model.bond_price(0.0, S) - K * model.bond_price(0.0, T)
        assert call - put == pytest.approx(parity, abs=1e-12)

    def test_call_decreasing_in_strike(self, model):
        prices = [model.bond_option(1.0, 3.0, k) for k in (0.85, 0.90, 0.95)]
        assert prices[0] > prices[1] > prices[2]

    def test_mc_option_price_matches_analytic(self, model):
        T, S, K = 1.0, 3.0, 0.92
        times, paths = model.simulate(T, n_steps=500, n_paths=60_000, seed=3)
        integral = np.trapezoid(paths, times, axis=1)
        p_ts = np.array([model.bond_price(T, S, r=float(r)) for r in paths[:, -1]])
        mc = float(np.mean(np.exp(-integral) * np.maximum(p_ts - K, 0.0)))
        analytic = model.bond_option(T, S, K, kind="call")
        assert mc == pytest.approx(analytic, rel=0.02)

    def test_argument_validation(self, model):
        with pytest.raises(ValueError):
            model.bond_option(2.0, 1.0, 0.9)
        with pytest.raises(ValueError):
            model.bond_option(1.0, 2.0, -0.1)
        with pytest.raises(ValueError):
            model.bond_option(1.0, 2.0, 0.9, kind="straddle")


class TestCalibration:
    def test_recovers_own_curve(self):
        true = Vasicek(kappa=1.2, theta=0.045, sigma=0.015, r0=0.025)
        pillars = np.array([0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0])
        curve = DiscountCurve(
            pillars, np.array([true.bond_price(0.0, float(t)) for t in pillars])
        )
        fitted = Vasicek(kappa=0.5, theta=0.03, sigma=0.02)
        params = fitted.calibrate(curve, r0=0.025)
        for t in pillars:
            assert fitted.zero_rate(0.0, float(t)) == pytest.approx(
                float(curve.zero_rate(t)), abs=1e-5
            )
        assert params["kappa"] == pytest.approx(1.2, rel=0.05)
        assert params["theta"] == pytest.approx(0.045, rel=0.05)


class TestSimulationInterface:
    def test_shapes_and_grid(self, model):
        times, paths = model.simulate(2.0, n_steps=10, n_paths=5, seed=1)
        assert times.shape == (11,)
        assert paths.shape == (5, 11)
        assert times[0] == 0.0 and times[-1] == pytest.approx(2.0)
        assert np.all(paths[:, 0] == 0.03)

    def test_seed_reproducibility(self, model):
        _, a = model.simulate(1.0, 10, 10, seed=42)
        _, b = model.simulate(1.0, 10, 10, seed=42)
        np.testing.assert_array_equal(a, b)

    def test_argument_validation(self, model):
        with pytest.raises(ValueError):
            model.simulate(-1.0, 10, 10)
        with pytest.raises(ValueError):
            model.simulate(1.0, 0, 10)


@settings(max_examples=40, deadline=None)
@given(
    kappa=st.floats(min_value=0.05, max_value=5.0),
    theta=st.floats(min_value=0.0, max_value=0.12),
    sigma=st.floats(min_value=0.001, max_value=0.05),
    r=st.floats(min_value=-0.02, max_value=0.15),
    tau=st.floats(min_value=0.01, max_value=30.0),
)
def test_bond_price_positive(kappa, theta, sigma, r, tau):
    model = Vasicek(kappa, theta, sigma)
    p = model.bond_price(0.0, tau, r=r)
    assert p > 0
