# tests/test_cir.py
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.interest_rate_models.short_rate.cir import CIR
from src.interest_rate_models.short_rate.vasicek import Vasicek
from src.interest_rate_models.termstructure import DiscountCurve


@pytest.fixture
def model() -> CIR:
    return CIR(kappa=0.9, theta=0.05, sigma=0.15, r0=0.04)


class TestValidation:
    def test_rejects_bad_params(self):
        with pytest.raises(ValueError):
            CIR(kappa=-0.1, theta=0.05, sigma=0.1)
        with pytest.raises(ValueError):
            CIR(kappa=0.5, theta=0.0, sigma=0.1)
        with pytest.raises(ValueError):
            CIR(kappa=0.5, theta=0.05, sigma=0.0)
        with pytest.raises(ValueError):
            CIR(kappa=0.5, theta=0.05, sigma=0.1, r0=-0.01)

    def test_feller_warning(self):
        with pytest.warns(UserWarning, match="Feller"):
            CIR(kappa=0.1, theta=0.02, sigma=0.5)

    def test_feller_holds_quietly(self, model):
        assert model.feller()

    def test_rejects_nonpositive_rate(self, model):
        with pytest.raises(ValueError):
            model.bond_price(0.0, 1.0, r=-0.01)


class TestBondPrice:
    def test_zero_maturity_is_one(self, model):
        assert model.bond_price(0.5, 0.5) == pytest.approx(1.0)

    def test_decreasing_in_rate(self, model):
        assert model.bond_price(0.0, 5.0, r=0.02) > model.bond_price(0.0, 5.0, r=0.08)

    def test_small_sigma_approaches_vasicek(self):
        # As sigma -> 0 both models converge to deterministic discounting
        cir = CIR(kappa=0.8, theta=0.05, sigma=1e-4, r0=0.03)
        vas = Vasicek(kappa=0.8, theta=0.05, sigma=1e-4, r0=0.03)
        for T in (1.0, 5.0, 10.0):
            assert cir.bond_price(0.0, T) == pytest.approx(
                vas.bond_price(0.0, T), rel=1e-6
            )

    def test_mc_bond_price_matches_analytic(self, model):
        T = 2.0
        times, paths = model.simulate(T, n_steps=400, n_paths=40_000, seed=17)
        integral = np.trapezoid(paths, times, axis=1)
        mc = float(np.mean(np.exp(-integral)))
        assert mc == pytest.approx(model.bond_price(0.0, T), rel=2e-3)


class TestMoments:
    def test_simulated_moments_match_analytic(self, model):
        T = 2.0
        _, paths = model.simulate(T, n_steps=20, n_paths=100_000, seed=23)
        terminal = paths[:, -1]
        se = np.sqrt(model.variance(T) / terminal.size)
        assert float(np.mean(terminal)) == pytest.approx(model.mean(T), abs=4 * se)
        assert float(np.var(terminal)) == pytest.approx(model.variance(T), rel=0.03)

    def test_paths_nonnegative(self):
        with pytest.warns(UserWarning):
            model = CIR(kappa=0.3, theta=0.02, sigma=0.25, r0=0.01)
        _, paths = model.simulate(5.0, n_steps=100, n_paths=20_000, seed=5)
        assert np.all(paths >= 0)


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
        T, S, K = 1.0, 3.0, 0.93
        times, paths = model.simulate(T, n_steps=500, n_paths=60_000, seed=29)
        integral = np.trapezoid(paths, times, axis=1)
        B_ts = model._B(S - T)
        A_ts = model._A(S - T)
        p_ts = A_ts * np.exp(-B_ts * paths[:, -1])
        mc = float(np.mean(np.exp(-integral) * np.maximum(p_ts - K, 0.0)))
        analytic = model.bond_option(T, S, K, kind="call")
        assert mc == pytest.approx(analytic, rel=0.03)

    def test_argument_validation(self, model):
        with pytest.raises(ValueError):
            model.bond_option(2.0, 1.0, 0.9)
        with pytest.raises(ValueError):
            model.bond_option(1.0, 2.0, 0.0)
        with pytest.raises(ValueError):
            model.bond_option(1.0, 2.0, 0.9, kind="chooser")


class TestCalibration:
    def test_recovers_own_curve(self):
        true = CIR(kappa=1.0, theta=0.05, sigma=0.12, r0=0.03)
        pillars = np.array([0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0])
        curve = DiscountCurve(
            pillars, np.array([true.bond_price(0.0, float(t)) for t in pillars])
        )
        fitted = CIR(kappa=0.5, theta=0.04, sigma=0.15)
        fitted.calibrate(curve, r0=0.03)
        for t in pillars:
            assert fitted.zero_rate(0.0, float(t)) == pytest.approx(
                float(curve.zero_rate(t)), abs=1e-5
            )

    def test_rejects_nonpositive_r0(self, model, flat_curve):
        with pytest.raises(ValueError):
            model.calibrate(flat_curve, r0=0.0)


class TestSimulationInterface:
    def test_shapes_seed_and_validation(self, model):
        times, paths = model.simulate(1.0, n_steps=12, n_paths=7, seed=2)
        assert times.shape == (13,) and paths.shape == (7, 13)
        _, again = model.simulate(1.0, n_steps=12, n_paths=7, seed=2)
        np.testing.assert_array_equal(paths, again)
        with pytest.raises(ValueError):
            model.simulate(1.0, 10, 0)


@settings(max_examples=40, deadline=None)
@given(
    kappa=st.floats(min_value=0.1, max_value=3.0),
    theta=st.floats(min_value=0.005, max_value=0.12),
    r=st.floats(min_value=0.001, max_value=0.15),
    tau=st.floats(min_value=0.01, max_value=30.0),
)
def test_bond_price_in_unit_interval(kappa, theta, r, tau):
    # sigma chosen to respect the Feller condition
    sigma = np.sqrt(kappa * theta)
    model = CIR(kappa, theta, sigma)
    p = model.bond_price(0.0, tau, r=r)
    assert 0 < p <= 1.0
