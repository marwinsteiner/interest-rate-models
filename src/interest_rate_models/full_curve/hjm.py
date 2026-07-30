# src/interest_rate_models/full_curve/hjm.py
"""Heath-Jarrow-Morton forward curve framework (Gaussian factors).

The framework, its no-arbitrage drift condition, and the discretization
used here are documented at
https://interest-rate-models.readthedocs.io/en/latest/models/hjm.html
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

from ..base import CurveModel
from ..termstructure import DiscountCurve

VolFunction = Callable[[float, NDArray[np.float64]], NDArray[np.float64]]


class HJM(CurveModel):
    """Heath-Jarrow-Morton model with deterministic factor volatilities.

    The instantaneous forward curve evolves under the risk-neutral
    measure with user-supplied factor volatility functions; the drift is
    fully determined by them through the HJM no-arbitrage condition and
    is computed internally by quadrature on the maturity grid. With
    deterministic volatilities the model is Gaussian; a constant factor
    volatility reproduces Ho-Lee and an exponentially damped one
    reproduces Hull-White, which is how the implementation is validated.

    The framework, drift condition, and discretization are documented at
    https://interest-rate-models.readthedocs.io/en/latest/models/hjm.html

    Parameters
    ----------
    curve : DiscountCurve
        Market discount curve providing the initial forward curve.
    vols : float, callable, or sequence of callables
        Factor volatility specification. A float means one constant
        factor. A callable must have signature ``vol(t, T_array) ->
        array`` returning the factor volatility for calendar time t at
        each maturity in ``T_array``. A sequence of callables defines a
        multi-factor model.
    T_max : float
        Longest maturity carried on the grid; also the simulation
        horizon.
    n_steps : int
        Number of uniform time steps on [0, T_max].
    """

    def __init__(
        self,
        curve: DiscountCurve,
        vols: float | VolFunction | Sequence[VolFunction],
        T_max: float,
        n_steps: int,
    ) -> None:
        if not isinstance(curve, DiscountCurve):
            raise TypeError("curve must be a DiscountCurve")
        if T_max <= 0 or n_steps < 2:
            raise ValueError("need T_max > 0 and n_steps >= 2")
        self.curve = curve
        self.T_max = float(T_max)
        self.n_steps = int(n_steps)
        self.dt = self.T_max / self.n_steps
        self.grid: NDArray[np.float64] = np.linspace(0.0, self.T_max, self.n_steps + 1)

        if isinstance(vols, (int, float)):
            s = float(vols)
            if s <= 0:
                raise ValueError("constant volatility must be positive")
            self.vols: list[VolFunction] = [lambda t, T, s=s: np.full_like(T, s)]
        elif callable(vols):
            self.vols = [vols]
        else:
            factors = list(vols)
            if not factors or not all(callable(v) for v in factors):
                raise ValueError("vols must be a float, callable, or list of callables")
            self.vols = factors

    @classmethod
    def constant_vol(
        cls, curve: DiscountCurve, sigma: float, T_max: float, n_steps: int
    ) -> "HJM":
        """One-factor HJM with constant volatility (Ho-Lee dynamics).

        Parameters
        ----------
        curve : DiscountCurve
            Market discount curve.
        sigma : float
            Constant forward-rate volatility, positive.
        T_max : float
            Longest maturity on the grid.
        n_steps : int
            Number of time steps.

        Returns
        -------
        HJM
        """
        return cls(curve, float(sigma), T_max, n_steps)

    @classmethod
    def exponential_vol(
        cls, curve: DiscountCurve, sigma: float, lam: float, T_max: float, n_steps: int
    ) -> "HJM":
        """One-factor HJM with exponentially damped volatility (Hull-White).

        Parameters
        ----------
        curve : DiscountCurve
            Market discount curve.
        sigma : float
            Short-end volatility level, positive.
        lam : float
            Damping (mean-reversion) rate, positive.
        T_max : float
            Longest maturity on the grid.
        n_steps : int
            Number of time steps.

        Returns
        -------
        HJM
        """
        if sigma <= 0 or lam <= 0:
            raise ValueError("need sigma > 0 and lam > 0")

        def vol(t: float, T: NDArray[np.float64]) -> NDArray[np.float64]:
            return sigma * np.exp(-lam * (T - t))

        return cls(curve, vol, T_max, n_steps)

    # ------------------------------------------------------------------ #
    # simulation
    # ------------------------------------------------------------------ #

    def simulate(
        self, n_paths: int, seed: int | None = None
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Evolve the forward curve and return the realized short rate.

        Uses an Euler scheme in calendar time on the fixed maturity
        grid, with the no-arbitrage drift recomputed each step by
        trapezoidal quadrature.

        Parameters
        ----------
        n_paths : int
            Number of Monte Carlo paths.
        seed : int, optional
            Seed for the random number generator.

        Returns
        -------
        times : ndarray, shape (n_steps + 1,)
            Simulation grid (equal to the maturity grid).
        short_rates : ndarray, shape (n_paths, n_steps + 1)
            The realized short rate r(t) = f(t, t) along each path.
        """
        if n_paths < 1:
            raise ValueError("need n_paths >= 1")
        times, short_rates, _ = self._simulate_full(n_paths, seed)
        return times, short_rates

    # ------------------------------------------------------------------ #
    # Monte Carlo pricing
    # ------------------------------------------------------------------ #

    def _simulate_full(
        self, n_paths: int, seed: int | None, snapshot_steps: set[int] | None = None
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], dict[int, NDArray[np.float64]]]:
        """Simulate returning short rates and stored curve snapshots.

        Returns the grid, short-rate paths, and a dict mapping step
        index k to the forward curve f(t_k, T_j), j >= k, per path.
        Storing every snapshot is memory-heavy, so snapshots are stored
        only at steps in ``snapshot_steps``.
        """
        rng = np.random.default_rng(seed)
        dt, grid = self.dt, self.grid
        n_fac = len(self.vols)
        want = snapshot_steps or set()

        f = np.tile(
            np.asarray(self.curve.inst_forward(grid), dtype=np.float64),
            (n_paths, 1),
        )
        short_rates = np.empty((n_paths, self.n_steps + 1))
        short_rates[:, 0] = f[:, 0]
        snapshots: dict[int, NDArray[np.float64]] = {}
        if 0 in want:
            snapshots[0] = f.copy()

        sqrt_dt = np.sqrt(dt)
        for k in range(self.n_steps):
            t = float(grid[k])
            T_active = grid[k:]
            sig = np.stack([np.asarray(v(t, T_active), dtype=np.float64) for v in self.vols])
            integral = np.concatenate(
                [
                    np.zeros((n_fac, 1)),
                    np.cumsum(0.5 * (sig[:, 1:] + sig[:, :-1]) * dt, axis=1),
                ],
                axis=1,
            )
            drift = np.sum(sig * integral, axis=0)
            z = rng.standard_normal((n_fac, n_paths))
            shock = sqrt_dt * (z.T @ sig)
            f[:, k:] += drift[None, :] * dt + shock
            short_rates[:, k + 1] = f[:, k + 1]
            if (k + 1) in want:
                snapshots[k + 1] = f.copy()
        return grid.copy(), short_rates, snapshots

    def _step_index(self, T: float, name: str) -> int:
        k = round(T / self.dt)
        if abs(k * self.dt - T) > 1e-9 or not 0 <= k <= self.n_steps:
            raise ValueError(
                f"{name}={T} must lie on the simulation grid "
                f"(multiples of {self.dt:g} up to {self.T_max:g})"
            )
        return int(k)

    def mc_bond_price(self, T: float, n_paths: int = 20_000, seed: int | None = None) -> float:
        """Monte Carlo zero-coupon bond price via the simulated bank account.

        A direct check of the drift condition: the result must equal the
        input curve's discount factor up to Monte Carlo error.

        Parameters
        ----------
        T : float
            Bond maturity; must be a grid point.
        n_paths : int, optional
            Number of paths.
        seed : int, optional
            Seed for the random number generator.

        Returns
        -------
        float
            The Monte Carlo estimate of P(0, T).
        """
        k = self._step_index(T, "T")
        times, short_rates, _ = self._simulate_full(n_paths, seed)
        integral = np.trapezoid(short_rates[:, : k + 1], times[: k + 1], axis=1)
        return float(np.mean(np.exp(-integral)))

    def mc_bond_option(
        self,
        T: float,
        S: float,
        strike: float,
        kind: str = "call",
        n_paths: int = 20_000,
        seed: int | None = None,
    ) -> float:
        """Monte Carlo European option on a zero-coupon bond.

        The bond price at expiry is computed from the simulated forward
        curve by trapezoidal integration over maturities in [T, S].

        Parameters
        ----------
        T : float
            Option expiry; must be a grid point.
        S : float
            Bond maturity, S > T; must be a grid point.
        strike : float
            Strike price, positive.
        kind : {'call', 'put'}
            Option type.
        n_paths : int, optional
            Number of paths.
        seed : int, optional
            Seed for the random number generator.

        Returns
        -------
        float
            The Monte Carlo option price.
        """
        if kind not in ("call", "put"):
            raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")
        if strike <= 0:
            raise ValueError("strike must be positive")
        kT = self._step_index(T, "T")
        kS = self._step_index(S, "S")
        if kS <= kT:
            raise ValueError("need S > T")
        times, short_rates, snapshots = self._simulate_full(
            n_paths, seed, snapshot_steps={kT}
        )
        f_at_T = snapshots[kT][:, kT : kS + 1]
        log_p = -np.trapezoid(f_at_T, times[kT : kS + 1], axis=1)
        p_ts = np.exp(log_p)
        integral = np.trapezoid(short_rates[:, : kT + 1], times[: kT + 1], axis=1)
        disc = np.exp(-integral)
        if kind == "call":
            payoff = np.maximum(p_ts - strike, 0.0)
        else:
            payoff = np.maximum(strike - p_ts, 0.0)
        return float(np.mean(disc * payoff))

    def __repr__(self) -> str:
        return (
            f"HJM({len(self.vols)} factor(s), T_max={self.T_max:g}, "
            f"n_steps={self.n_steps}, curve={self.curve!r})"
        )
