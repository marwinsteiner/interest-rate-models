# tests/test_hull_white.py
import numpy as np
import pytest

from src.interest_rate_models.short_rate.ho_lee import HoLee
from src.interest_rate_models.short_rate.hull_white import HullWhite


@pytest.fixture
def model(market_curve) -> HullWhite:
    return HullWhite(market_curve, a=0.1, sigma=0.01)


class TestValidation:
    def test_rejects_bad_inputs(self, market_curve):
        with pytest.raises(ValueError):
            HullWhite(market_curve, a=0.0, sigma=0.01)
        with pytest.raises(ValueError):
            HullWhite(market_curve, a=0.1, sigma=-0.01)
        with pytest.raises(TypeError):
            HullWhite(42, a=0.1, sigma=0.01)

    def test_requires_rate_after_time_zero(self, model):
        with pytest.raises(ValueError):
            model.bond_price(1.0, 2.0)


class TestCurveFit:
    def test_reproduces_input_curve_exactly(self, model, market_curve):
        for T in (0.25, 1.0, 4.0, 10.0):
            assert model.bond_price(0.0, T) == pytest.approx(
                float(market_curve.discount(T)), rel=1e-14
            )

    def test_time_zero_formula_consistent_with_curve(self, model, market_curve):
        for T in (1.0, 5.0):
            p = model.bond_price(0.0, T, r=model.r0)
            assert p == pytest.approx(float(market_curve.discount(T)), rel=1e-12)

    def test_mc_discount_factor_matches_curve(self, model, market_curve):
        T = 3.0
        times, paths = model.simulate(T, n_steps=300, n_paths=40_000, seed=61)
        integral = np.trapezoid(paths, times, axis=1)
        mc = float(np.mean(np.exp(-integral)))
        assert mc == pytest.approx(float(market_curve.discount(T)), rel=3e-3)


class TestMoments:
    def test_simulated_moments_match_analytic(self, model):
        T = 2.0
        _, paths = model.simulate(T, n_steps=20, n_paths=100_000, seed=67)
        terminal = paths[:, -1]
        se = np.sqrt(model.variance(T) / terminal.size)
        assert float(np.mean(terminal)) == pytest.approx(model.mean(T), abs=4 * se)
        assert float(np.var(terminal)) == pytest.approx(model.variance(T), rel=0.02)


class TestBondOption:
    def test_put_call_parity(self, model):
        T, S, K = 1.0, 3.0, 0.9
        call = model.bond_option(T, S, K, kind="call")
        put = model.bond_option(T, S, K, kind="put")
        parity = model.bond_price(0.0, S) - K * model.bond_price(0.0, T)
        assert call - put == pytest.approx(parity, abs=1e-12)

    def test_mc_option_price_matches_analytic(self, model):
        T, S, K = 1.0, 3.0, 0.93
        times, paths = model.simulate(T, n_steps=400, n_paths=40_000, seed=71)
        integral = np.trapezoid(paths, times, axis=1)
        p_ts = np.array(
            [model.bond_price(T, S, r=float(r)) for r in paths[:, -1]]
        )
        mc = float(np.mean(np.exp(-integral) * np.maximum(p_ts - K, 0.0)))
        analytic = model.bond_option(T, S, K, kind="call")
        assert mc == pytest.approx(analytic, rel=0.03)

    def test_small_mean_reversion_approaches_ho_lee(self, market_curve):
        hw = HullWhite(market_curve, a=1e-6, sigma=0.01)
        hl = HoLee(market_curve, sigma=0.01)
        for T, S, K in [(1.0, 3.0, 0.9), (2.0, 4.0, 0.93)]:
            assert hw.bond_option(T, S, K) == pytest.approx(
                hl.bond_option(T, S, K), rel=1e-4
            )

    def test_argument_validation(self, model):
        with pytest.raises(ValueError):
            model.bond_option(3.0, 1.0, 0.9)
        with pytest.raises(ValueError):
            model.bond_option(1.0, 3.0, -1.0)
        with pytest.raises(ValueError):
            model.bond_option(1.0, 3.0, 0.9, kind="asian")


class TestCapsFloors:
    def test_caplet_floorlet_parity(self, model, market_curve):
        T1, T2, K = 1.0, 1.5, 0.035
        tau = T2 - T1
        caplet = model.caplet_price(T1, T2, K)
        floorlet = model.floorlet_price(T1, T2, K)
        fwd = market_curve.forward_rate(T1, T2)
        fra = float(market_curve.discount(T2)) * (fwd - K) * tau
        assert caplet - floorlet == pytest.approx(fra, abs=1e-12)

    def test_mc_caplet_matches_replication(self, model):
        T1, T2, K = 1.0, 1.5, 0.035
        tau = T2 - T1
        times, paths = model.simulate(T2, n_steps=500, n_paths=60_000, seed=73)
        i1 = int(round(T1 / (T2 / 500)))
        p_t1_t2 = np.array(
            [model.bond_price(T1, T2, r=float(r)) for r in paths[:, i1]]
        )
        libor = (1.0 / p_t1_t2 - 1.0) / tau
        integral = np.trapezoid(paths, times, axis=1)
        payoff = tau * np.maximum(libor - K, 0.0)
        mc = float(np.mean(np.exp(-integral) * payoff))
        assert mc == pytest.approx(model.caplet_price(T1, T2, K), rel=0.03)

    def test_cap_decreasing_in_strike(self, model):
        caps = [model.cap_price(k, 3.0, 0.5) for k in (0.02, 0.035, 0.05)]
        assert caps[0] > caps[1] > caps[2]
