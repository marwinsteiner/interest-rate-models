# tests/test_g2pp.py
import numpy as np
import pytest

from src.interest_rate_models.short_rate.g2pp import G2PP
from src.interest_rate_models.short_rate.hull_white import HullWhite


@pytest.fixture
def model(market_curve) -> G2PP:
    return G2PP(market_curve, a=0.5, b=0.05, sigma=0.008, eta=0.006, rho=-0.7)


class TestValidation:
    def test_rejects_bad_inputs(self, market_curve):
        with pytest.raises(ValueError):
            G2PP(market_curve, a=0.0, b=0.1, sigma=0.01, eta=0.01, rho=0.0)
        with pytest.raises(ValueError):
            G2PP(market_curve, a=0.5, b=0.1, sigma=0.0, eta=0.01, rho=0.0)
        with pytest.raises(ValueError):
            G2PP(market_curve, a=0.5, b=0.1, sigma=0.01, eta=0.01, rho=1.5)
        with pytest.raises(TypeError):
            G2PP(None, a=0.5, b=0.1, sigma=0.01, eta=0.01, rho=0.0)

    def test_requires_state_after_time_zero(self, model):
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
            p = model.bond_price(0.0, T, r=(0.0, 0.0))
            assert p == pytest.approx(float(market_curve.discount(T)), rel=1e-12)

    def test_mc_discount_factor_matches_curve(self, model, market_curve):
        T = 3.0
        times, paths = model.simulate(T, n_steps=300, n_paths=40_000, seed=79)
        integral = np.trapezoid(paths, times, axis=1)
        mc = float(np.mean(np.exp(-integral)))
        assert mc == pytest.approx(float(market_curve.discount(T)), rel=3e-3)


class TestBondOption:
    def test_put_call_parity(self, model):
        T, S, K = 1.0, 3.0, 0.9
        call = model.bond_option(T, S, K, kind="call")
        put = model.bond_option(T, S, K, kind="put")
        parity = model.bond_price(0.0, S) - K * model.bond_price(0.0, T)
        assert call - put == pytest.approx(parity, abs=1e-12)

    def test_mc_option_price_matches_analytic(self, model):
        T, S, K = 1.0, 3.0, 0.93
        times, r, x, y = model.simulate(
            T, n_steps=400, n_paths=40_000, seed=83, return_factors=True
        )
        integral = np.trapezoid(r, times, axis=1)
        p_ts = np.array(
            [
                model.bond_price(T, S, r=(float(xi), float(yi)))
                for xi, yi in zip(x[:, -1], y[:, -1])
            ]
        )
        mc = float(np.mean(np.exp(-integral) * np.maximum(p_ts - K, 0.0)))
        analytic = model.bond_option(T, S, K, kind="call")
        assert mc == pytest.approx(analytic, rel=0.03)

    def test_degenerate_second_factor_approaches_hull_white(self, market_curve):
        g2 = G2PP(market_curve, a=0.1, b=0.5, sigma=0.01, eta=1e-8, rho=0.0)
        hw = HullWhite(market_curve, a=0.1, sigma=0.01)
        for T, S, K in [(1.0, 3.0, 0.9), (2.0, 5.0, 0.88)]:
            assert g2.bond_option(T, S, K) == pytest.approx(
                hw.bond_option(T, S, K), rel=1e-6
            )

    def test_argument_validation(self, model):
        with pytest.raises(ValueError):
            model.bond_option(3.0, 1.0, 0.9)
        with pytest.raises(ValueError):
            model.bond_option(1.0, 3.0, 0.9, kind="bermudan")


class TestCapsFloors:
    def test_caplet_floorlet_parity(self, model, market_curve):
        T1, T2, K = 1.0, 1.5, 0.035
        tau = T2 - T1
        caplet = model.caplet_price(T1, T2, K)
        floorlet = model.floorlet_price(T1, T2, K)
        fwd = market_curve.forward_rate(T1, T2)
        fra = float(market_curve.discount(T2)) * (fwd - K) * tau
        assert caplet - floorlet == pytest.approx(fra, abs=1e-12)

    def test_cap_decreasing_in_strike(self, model):
        caps = [model.cap_price(k, 3.0, 0.5) for k in (0.02, 0.035, 0.05)]
        assert caps[0] > caps[1] > caps[2]


class TestSimulation:
    def test_factor_paths_start_at_zero(self, model):
        _, r, x, y = model.simulate(1.0, 10, 5, seed=1, return_factors=True)
        assert np.all(x[:, 0] == 0.0)
        assert np.all(y[:, 0] == 0.0)
        assert np.all(r[:, 0] == pytest.approx(model.phi(0.0)))

    def test_short_rate_initial_value_is_curve_forward(self, model, market_curve):
        assert model.phi(0.0) == pytest.approx(float(market_curve.inst_forward(0.0)))

    def test_seed_reproducibility(self, model):
        _, a = model.simulate(1.0, 10, 10, seed=42)
        _, b = model.simulate(1.0, 10, 10, seed=42)
        np.testing.assert_array_equal(a, b)

    def test_perfect_correlation_supported(self, market_curve):
        m = G2PP(market_curve, a=0.3, b=0.2, sigma=0.01, eta=0.008, rho=1.0)
        _, paths = m.simulate(1.0, 10, 100, seed=3)
        assert np.all(np.isfinite(paths))

    def test_argument_validation(self, model):
        with pytest.raises(ValueError):
            model.simulate(1.0, 10, 0)
