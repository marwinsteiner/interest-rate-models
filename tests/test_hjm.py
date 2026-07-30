# tests/test_hjm.py
import numpy as np
import pytest

from src.interest_rate_models.full_curve.hjm import HJM
from src.interest_rate_models.short_rate.ho_lee import HoLee
from src.interest_rate_models.short_rate.hull_white import HullWhite


class TestValidation:
    def test_rejects_bad_inputs(self, market_curve):
        with pytest.raises(TypeError):
            HJM("curve", 0.01, 5.0, 50)
        with pytest.raises(ValueError):
            HJM(market_curve, 0.01, -1.0, 50)
        with pytest.raises(ValueError):
            HJM(market_curve, -0.01, 5.0, 50)
        with pytest.raises(ValueError):
            HJM(market_curve, [1, 2], 5.0, 50)
        with pytest.raises(ValueError):
            HJM.exponential_vol(market_curve, 0.01, -1.0, 5.0, 50)

    def test_off_grid_maturity_rejected(self, market_curve):
        model = HJM.constant_vol(market_curve, 0.01, 4.0, 40)
        with pytest.raises(ValueError):
            model.mc_bond_price(1.03)

    def test_simulate_argument_validation(self, market_curve):
        model = HJM.constant_vol(market_curve, 0.01, 4.0, 40)
        with pytest.raises(ValueError):
            model.simulate(0)


class TestDriftCondition:
    def test_mc_bond_price_matches_curve_single_factor(self, market_curve):
        # E[exp(-int r)] = P(0, T) iff the no-arbitrage drift is right
        model = HJM.constant_vol(market_curve, sigma=0.01, T_max=4.0, n_steps=100)
        for T in (2.0, 4.0):
            mc = model.mc_bond_price(T, n_paths=40_000, seed=101)
            assert mc == pytest.approx(float(market_curve.discount(T)), rel=4e-3)

    def test_mc_bond_price_matches_curve_two_factor(self, market_curve):
        def vol1(t, T):
            return 0.008 * np.exp(-0.5 * (T - t))

        def vol2(t, T):
            return 0.004 * np.ones_like(T)

        model = HJM(market_curve, [vol1, vol2], T_max=4.0, n_steps=100)
        mc = model.mc_bond_price(3.0, n_paths=40_000, seed=103)
        assert mc == pytest.approx(float(market_curve.discount(3.0)), rel=4e-3)


class TestModelEquivalences:
    def test_constant_vol_reproduces_ho_lee_option(self, market_curve):
        sigma = 0.01
        hjm = HJM.constant_vol(market_curve, sigma, T_max=3.0, n_steps=150)
        hl = HoLee(market_curve, sigma)
        T, S, K = 1.0, 3.0, 0.93
        mc = hjm.mc_bond_option(T, S, K, n_paths=60_000, seed=107)
        assert mc == pytest.approx(hl.bond_option(T, S, K), rel=0.03)

    def test_exponential_vol_reproduces_hull_white_option(self, market_curve):
        sigma, lam = 0.01, 0.1
        hjm = HJM.exponential_vol(market_curve, sigma, lam, T_max=3.0, n_steps=150)
        hw = HullWhite(market_curve, a=lam, sigma=sigma)
        T, S, K = 1.0, 3.0, 0.93
        mc = hjm.mc_bond_option(T, S, K, n_paths=60_000, seed=109)
        assert mc == pytest.approx(hw.bond_option(T, S, K), rel=0.03)

    def test_put_option_and_validation(self, market_curve):
        hjm = HJM.constant_vol(market_curve, 0.01, T_max=2.0, n_steps=100)
        put = hjm.mc_bond_option(1.0, 2.0, 0.99, kind="put", n_paths=20_000, seed=113)
        assert put > 0
        with pytest.raises(ValueError):
            hjm.mc_bond_option(1.0, 2.0, 0.9, kind="digital")
        with pytest.raises(ValueError):
            hjm.mc_bond_option(2.0, 1.0, 0.9)
        with pytest.raises(ValueError):
            hjm.mc_bond_option(1.0, 2.0, -0.9)


class TestSimulation:
    def test_short_rate_starts_at_curve_forward(self, market_curve):
        model = HJM.constant_vol(market_curve, 0.01, T_max=2.0, n_steps=50)
        times, rates = model.simulate(100, seed=127)
        assert times.shape == (51,)
        assert rates.shape == (100, 51)
        assert np.allclose(rates[:, 0], float(market_curve.inst_forward(0.0)))

    def test_seed_reproducibility(self, market_curve):
        model = HJM.constant_vol(market_curve, 0.01, T_max=2.0, n_steps=50)
        _, a = model.simulate(50, seed=42)
        _, b = model.simulate(50, seed=42)
        np.testing.assert_array_equal(a, b)
