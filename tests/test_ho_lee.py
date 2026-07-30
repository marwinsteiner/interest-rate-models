# tests/test_ho_lee.py
import numpy as np
import pytest

from src.interest_rate_models.short_rate.ho_lee import HoLee


@pytest.fixture
def model(market_curve) -> HoLee:
    return HoLee(market_curve, sigma=0.01)


class TestValidation:
    def test_rejects_bad_inputs(self, market_curve):
        with pytest.raises(ValueError):
            HoLee(market_curve, sigma=0.0)
        with pytest.raises(TypeError):
            HoLee("not a curve", sigma=0.01)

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
        # Evaluating the affine formula at t=0 with r = f(0,0) must also
        # reproduce the curve.
        for T in (1.0, 5.0):
            p = model.bond_price(0.0, T, r=model.r0)
            assert p == pytest.approx(float(market_curve.discount(T)), rel=1e-12)

    def test_mc_discount_factor_matches_curve(self, model, market_curve):
        # E[exp(-int_0^T r dt)] = P(0, T) validates the no-arbitrage drift
        T = 3.0
        times, paths = model.simulate(T, n_steps=300, n_paths=40_000, seed=41)
        integral = np.trapezoid(paths, times, axis=1)
        mc = float(np.mean(np.exp(-integral)))
        assert mc == pytest.approx(float(market_curve.discount(T)), rel=3e-3)


class TestSimulation:
    def test_mean_matches_analytic(self, model, market_curve):
        T = 2.0
        times, paths = model.simulate(T, n_steps=20, n_paths=100_000, seed=43)
        expected = float(market_curve.inst_forward(T)) + 0.5 * model.sigma**2 * T**2
        se = model.sigma * np.sqrt(T) / np.sqrt(paths.shape[0])
        assert float(np.mean(paths[:, -1])) == pytest.approx(expected, abs=4 * se)

    def test_variance_is_sigma_squared_t(self, model):
        T = 2.0
        _, paths = model.simulate(T, n_steps=20, n_paths=100_000, seed=47)
        assert float(np.var(paths[:, -1])) == pytest.approx(
            model.sigma**2 * T, rel=0.02
        )

    def test_argument_validation(self, model):
        with pytest.raises(ValueError):
            model.simulate(0.0, 10, 10)


class TestBondOption:
    def test_put_call_parity(self, model):
        T, S, K = 1.0, 3.0, 0.9
        call = model.bond_option(T, S, K, kind="call")
        put = model.bond_option(T, S, K, kind="put")
        parity = model.bond_price(0.0, S) - K * model.bond_price(0.0, T)
        assert call - put == pytest.approx(parity, abs=1e-12)

    def test_mc_option_price_matches_analytic(self, model):
        T, S, K = 1.0, 3.0, 0.93
        times, paths = model.simulate(T, n_steps=400, n_paths=40_000, seed=53)
        integral = np.trapezoid(paths, times, axis=1)
        p_ts = np.array(
            [model.bond_price(T, S, r=float(r)) for r in paths[:, -1]]
        )
        mc = float(np.mean(np.exp(-integral) * np.maximum(p_ts - K, 0.0)))
        analytic = model.bond_option(T, S, K, kind="call")
        assert mc == pytest.approx(analytic, rel=0.03)

    def test_argument_validation(self, model):
        with pytest.raises(ValueError):
            model.bond_option(3.0, 1.0, 0.9)
        with pytest.raises(ValueError):
            model.bond_option(1.0, 3.0, 0.9, kind="digital")


class TestCapsFloors:
    def test_caplet_floorlet_parity(self, model, market_curve):
        # caplet - floorlet = value of an FRA paying (L - K) tau at T_end
        T1, T2, K = 1.0, 1.5, 0.035
        tau = T2 - T1
        caplet = model.caplet_price(T1, T2, K)
        floorlet = model.floorlet_price(T1, T2, K)
        fwd = market_curve.forward_rate(T1, T2)
        fra = float(market_curve.discount(T2)) * (fwd - K) * tau
        assert caplet - floorlet == pytest.approx(fra, abs=1e-12)

    def test_mc_caplet_matches_replication(self, model, market_curve):
        T1, T2, K = 1.0, 1.5, 0.035
        tau = T2 - T1
        times, paths = model.simulate(T2, n_steps=500, n_paths=60_000, seed=59)
        i1 = int(round(T1 / (T2 / 500)))
        p_t1_t2 = np.array(
            [model.bond_price(T1, T2, r=float(r)) for r in paths[:, i1]]
        )
        libor = (1.0 / p_t1_t2 - 1.0) / tau
        integral = np.trapezoid(paths, times, axis=1)
        payoff = tau * np.maximum(libor - K, 0.0)
        mc = float(np.mean(np.exp(-integral) * payoff))
        assert mc == pytest.approx(model.caplet_price(T1, T2, K), rel=0.03)

    def test_cap_is_sum_of_caplets(self, model):
        K, maturity, tenor = 0.035, 2.0, 0.5
        total = sum(
            model.caplet_price(i * tenor, (i + 1) * tenor, K) for i in range(1, 4)
        )
        assert model.cap_price(K, maturity, tenor) == pytest.approx(total)

    def test_cap_decreasing_in_strike(self, model):
        caps = [model.cap_price(k, 3.0, 0.5) for k in (0.02, 0.035, 0.05)]
        assert caps[0] > caps[1] > caps[2]

    def test_floor_increasing_in_strike(self, model):
        floors = [model.floor_price(k, 3.0, 0.5) for k in (0.02, 0.035, 0.05)]
        assert floors[0] < floors[1] < floors[2]

    def test_schedule_validation(self, model):
        with pytest.raises(ValueError):
            model.cap_price(0.03, 1.7, 0.5)
        with pytest.raises(ValueError):
            model.floor_price(0.03, 0.5, 0.5)
        with pytest.raises(ValueError):
            model.caplet_price(1.5, 1.0, 0.03)
