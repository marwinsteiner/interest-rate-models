# tests/test_lmm.py
import numpy as np
import pytest

from src.interest_rate_models.full_curve.lmm import LiborMarketModel


@pytest.fixture
def model(market_curve) -> LiborMarketModel:
    return LiborMarketModel(
        market_curve, tenor=0.5, n_periods=8, vol=0.20, corr_beta=0.1
    )


class TestValidation:
    def test_rejects_bad_inputs(self, market_curve):
        with pytest.raises(TypeError):
            LiborMarketModel("x", 0.5, 8, 0.2)
        with pytest.raises(ValueError):
            LiborMarketModel(market_curve, -0.5, 8, 0.2)
        with pytest.raises(ValueError):
            LiborMarketModel(market_curve, 0.5, 1, 0.2)
        with pytest.raises(ValueError):
            LiborMarketModel(market_curve, 0.5, 8, -0.2)
        with pytest.raises(ValueError):
            LiborMarketModel(market_curve, 0.5, 8, [0.2, 0.2])
        with pytest.raises(ValueError):
            LiborMarketModel(market_curve, 0.5, 8, 0.2, corr_beta=-1.0)

    def test_initial_forwards_match_curve(self, model, market_curve):
        for i in range(8):
            expected = market_curve.forward_rate(0.5 * i, 0.5 * (i + 1))
            assert model.initial_forwards[i] == pytest.approx(expected, rel=1e-12)

    def test_correlation_matrix_properties(self, model):
        rho = model.correlation
        assert np.allclose(np.diag(rho), 1.0)
        assert np.allclose(rho, rho.T)
        w = np.linalg.eigvalsh(rho)
        assert np.all(w > -1e-12)

    def test_perfect_correlation_at_beta_zero(self, market_curve):
        m = LiborMarketModel(market_curve, 0.5, 4, 0.2, corr_beta=0.0)
        assert np.allclose(m.correlation, 1.0)


class TestBlackCaplets:
    def test_first_caplet_is_discounted_intrinsic(self, model, market_curve):
        F0 = float(model.initial_forwards[0])
        K = 0.01
        expected = 0.5 * float(market_curve.discount(0.5)) * (F0 - K)
        assert model.caplet_price(0, K) == pytest.approx(expected)

    def test_caplet_decreasing_in_strike(self, model):
        prices = [model.caplet_price(4, k) for k in (0.02, 0.035, 0.05)]
        assert prices[0] > prices[1] > prices[2]

    def test_caplet_increasing_in_vol(self, market_curve):
        lo = LiborMarketModel(market_curve, 0.5, 8, 0.10)
        hi = LiborMarketModel(market_curve, 0.5, 8, 0.30)
        assert hi.caplet_price(4, 0.035) > lo.caplet_price(4, 0.035)

    def test_cap_is_sum_of_caplets(self, model):
        K = 0.035
        total = sum(model.caplet_price(i, K) for i in range(1, 6))
        assert model.cap_price(K, 3.0) == pytest.approx(total)

    def test_cap_schedule_validation(self, model):
        with pytest.raises(ValueError):
            model.cap_price(0.03, 0.7)
        with pytest.raises(ValueError):
            model.cap_price(0.03, 10.0)
        with pytest.raises(ValueError):
            model.caplet_price(11, 0.03)


class TestSimulation:
    def test_shapes_and_freezing(self, model):
        dates, F, numeraire = model.simulate(500, seed=131)
        assert dates.shape == (9,)
        assert F.shape == (500, 8, 8)
        assert numeraire.shape == (500, 9)
        # Forward i is frozen from its fixing date onward
        for k in range(2, 8):
            np.testing.assert_array_equal(F[:, k, 1], F[:, 2, 1])

    def test_numeraire_increasing(self, model):
        _, _, numeraire = model.simulate(2_000, seed=137)
        assert np.all(np.diff(numeraire, axis=1) > 0)

    def test_seed_reproducibility(self, model):
        _, a, _ = model.simulate(100, seed=7)
        _, b, _ = model.simulate(100, seed=7)
        np.testing.assert_array_equal(a, b)

    def test_argument_validation(self, model):
        with pytest.raises(ValueError):
            model.simulate(0)
        with pytest.raises(ValueError):
            model.simulate(10, n_substeps=0)


class TestMartingaleAndPricing:
    def test_mc_zcb_matches_curve(self, model, market_curve):
        # E[1 / B(T_n)] = P(0, T_n): the discretely rebalanced bank
        # account reprices the curve at every tenor date.
        _, _, numeraire = model.simulate(100_000, seed=139)
        for n in (2, 4, 8):
            mc = float(np.mean(1.0 / numeraire[:, n]))
            expected = float(market_curve.discount(0.5 * n))
            assert mc == pytest.approx(expected, rel=4e-3)

    def test_mc_caplet_matches_black(self, model):
        K = 0.035
        for i in (2, 5):
            mc = model.mc_caplet_price(i, K, n_paths=100_000, seed=149)
            assert mc == pytest.approx(model.caplet_price(i, K), rel=0.02)

    def test_mc_caplet_validation(self, model):
        with pytest.raises(ValueError):
            model.mc_caplet_price(0, 0.03)


class TestSwaptions:
    def test_swap_rate_between_forward_bounds(self, model):
        s = model.swap_rate(2, 6)
        F = model.initial_forwards[2:6]
        assert F.min() <= s <= F.max()

    def test_rebonato_matches_mc(self, model):
        alpha, beta = 2, 6
        K = model.swap_rate(alpha, beta)  # ATM
        approx = model.swaption_price(alpha, beta, K)
        mc = model.mc_swaption_price(alpha, beta, K, n_paths=100_000, seed=151)
        assert mc == pytest.approx(approx, rel=0.03)

    def test_swaption_validation(self, model):
        with pytest.raises(ValueError):
            model.swaption_price(0, 4, 0.03)
        with pytest.raises(ValueError):
            model.swaption_price(4, 2, 0.03)
        with pytest.raises(ValueError):
            model.swaption_price(2, 4, -0.03)
        with pytest.raises(ValueError):
            model.mc_swaption_price(0, 4, 0.03)

    def test_annuity_positive(self, model):
        assert model.annuity(2, 6) > 0
