# src/interest_rate_models/short_rate/vasicek.py
"""Vasicek (1977) mean-reverting Gaussian short-rate model.

Model dynamics, bond-pricing and option formulas, and calibration notes:
https://interest-rate-models.readthedocs.io/en/latest/models/vasicek.html
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares
from scipy.stats import norm

from ..base import ModelCategory, ShortRateModel
from ..termstructure import DiscountCurve


class Vasicek(ShortRateModel):
    """Vasicek (1977) equilibrium short-rate model.

    The short rate follows a mean-reverting Ornstein-Uhlenbeck process
    with constant volatility, so the model is Gaussian and admits
    closed-form zero-coupon bond prices, closed-form European options on
    zero-coupon bonds, and exact Monte Carlo transition sampling. Rates
    can go negative.

    Dynamics and all formulas used here are documented at
    https://interest-rate-models.readthedocs.io/en/latest/models/vasicek.html

    Parameters
    ----------
    kappa : float
        Speed of mean reversion, positive.
    theta : float
        Long-run mean level of the short rate.
    sigma : float
        Absolute (normal) volatility of the short rate, positive.
    r0 : float, optional
        Initial short rate, used as the default state in pricing and
        simulation.
    """

    category = ModelCategory.EQUILIBRIUM

    def __init__(
        self, kappa: float, theta: float, sigma: float, r0: float | None = None
    ) -> None:
        if kappa <= 0:
            raise ValueError(f"kappa must be positive, got {kappa}")
        if sigma <= 0:
            raise ValueError(f"sigma must be positive, got {sigma}")
        self.kappa = float(kappa)
        self.theta = float(theta)
        self.sigma = float(sigma)
        self.r0 = None if r0 is None else float(r0)

    # ------------------------------------------------------------------ #
    # affine coefficients
    # ------------------------------------------------------------------ #

    def _B(self, tau: NDArray[np.float64] | float) -> NDArray[np.float64] | float:
        return (1.0 - np.exp(-self.kappa * tau)) / self.kappa

    def _log_A(self, tau: NDArray[np.float64] | float) -> NDArray[np.float64] | float:
        B = self._B(tau)
        k, s = self.kappa, self.sigma
        return (self.theta - s**2 / (2.0 * k**2)) * (B - tau) - s**2 * B**2 / (4.0 * k)

    def _resolve_rate(self, r: float | None) -> float:
        r = self.r0 if r is None else r
        if r is None:
            raise ValueError("short rate r is required (no r0 configured)")
        return float(r)

    # ------------------------------------------------------------------ #
    # pricing
    # ------------------------------------------------------------------ #

    def bond_price(self, t: float, T: float, r: float | None = None) -> float:
        """Zero-coupon bond price P(t, T).

        Parameters
        ----------
        t : float
            Valuation time in years.
        T : float
            Bond maturity in years, T >= t.
        r : float, optional
            Short rate at t; defaults to the configured ``r0``.

        Returns
        -------
        float
            The bond price.
        """
        t, T = float(t), float(T)
        if T < t:
            raise ValueError("need T >= t")
        tau = T - t
        r = self._resolve_rate(r)
        return float(np.exp(self._log_A(tau) - self._B(tau) * r))

    def bond_option(
        self,
        T: float,
        S: float,
        strike: float,
        kind: str = "call",
        r: float | None = None,
    ) -> float:
        """European option, expiring at T, on a zero-coupon bond maturing at S.

        Priced at time 0 with the closed-form Gaussian formula; see the
        model documentation page for the expression.

        Parameters
        ----------
        T : float
            Option expiry in years, positive.
        S : float
            Bond maturity in years, S > T.
        strike : float
            Strike price of the bond, positive.
        kind : {'call', 'put'}
            Option type.
        r : float, optional
            Short rate at time 0; defaults to the configured ``r0``.

        Returns
        -------
        float
            The option price.
        """
        T, S, strike = float(T), float(S), float(strike)
        if not 0.0 < T < S:
            raise ValueError("need 0 < T < S")
        if strike <= 0:
            raise ValueError("strike must be positive")
        if kind not in ("call", "put"):
            raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")
        r = self._resolve_rate(r)
        p_T = self.bond_price(0.0, T, r)
        p_S = self.bond_price(0.0, S, r)
        k = self.kappa
        sigma_p = (
            self.sigma
            / k
            * (1.0 - np.exp(-k * (S - T)))
            * np.sqrt((1.0 - np.exp(-2.0 * k * T)) / (2.0 * k))
        )
        h = np.log(p_S / (p_T * strike)) / sigma_p + 0.5 * sigma_p
        if kind == "call":
            return float(p_S * norm.cdf(h) - strike * p_T * norm.cdf(h - sigma_p))
        return float(strike * p_T * norm.cdf(sigma_p - h) - p_S * norm.cdf(-h))

    # ------------------------------------------------------------------ #
    # distribution of the short rate
    # ------------------------------------------------------------------ #

    def mean(self, t: float, r0: float | None = None) -> float:
        """Expected short rate at time t.

        Parameters
        ----------
        t : float
            Horizon in years, non-negative.
        r0 : float, optional
            Initial short rate; defaults to the configured ``r0``.

        Returns
        -------
        float
        """
        r0 = self._resolve_rate(r0)
        return self.theta + (r0 - self.theta) * float(np.exp(-self.kappa * t))

    def variance(self, t: float) -> float:
        """Variance of the short rate at time t.

        Parameters
        ----------
        t : float
            Horizon in years, non-negative.

        Returns
        -------
        float
        """
        k = self.kappa
        return self.sigma**2 / (2.0 * k) * (1.0 - float(np.exp(-2.0 * k * t)))

    # ------------------------------------------------------------------ #
    # simulation
    # ------------------------------------------------------------------ #

    def simulate(
        self,
        T: float,
        n_steps: int,
        n_paths: int,
        r0: float | None = None,
        seed: int | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Simulate short-rate paths by exact transition sampling.

        The Ornstein-Uhlenbeck transition is Gaussian with known mean
        and variance, so there is no discretization error at the grid
        points.

        Parameters
        ----------
        T : float
            Horizon in years, positive.
        n_steps : int
            Number of steps; the grid has n_steps + 1 points.
        n_paths : int
            Number of paths.
        r0 : float, optional
            Initial short rate; defaults to the configured ``r0``.
        seed : int, optional
            Seed for the random number generator.

        Returns
        -------
        times : ndarray, shape (n_steps + 1,)
        paths : ndarray, shape (n_paths, n_steps + 1)
        """
        if T <= 0 or n_steps < 1 or n_paths < 1:
            raise ValueError("need T > 0, n_steps >= 1, n_paths >= 1")
        r0 = self._resolve_rate(r0)
        rng = np.random.default_rng(seed)
        dt = T / n_steps
        e = np.exp(-self.kappa * dt)
        sd = np.sqrt(self.sigma**2 / (2.0 * self.kappa) * (1.0 - e**2))

        times = np.linspace(0.0, T, n_steps + 1)
        paths = np.empty((n_paths, n_steps + 1))
        paths[:, 0] = r0
        for i in range(n_steps):
            z = rng.standard_normal(n_paths)
            paths[:, i + 1] = self.theta + (paths[:, i] - self.theta) * e + sd * z
        return times, paths

    # ------------------------------------------------------------------ #
    # calibration
    # ------------------------------------------------------------------ #

    def calibrate(self, curve: DiscountCurve, r0: float) -> dict[str, float]:
        """Least-squares fit of (kappa, theta, sigma) to a market curve.

        Minimizes squared differences between model and market zero
        rates at the curve pillars. As an equilibrium model, Vasicek
        generally cannot reproduce an arbitrary curve exactly; the fit
        is a best approximation. The instance parameters are updated in
        place with the fitted values.

        Parameters
        ----------
        curve : DiscountCurve
            Market curve to fit.
        r0 : float
            Initial short rate to use during fitting; stored on the
            instance.

        Returns
        -------
        dict
            The fitted parameters ``{'kappa', 'theta', 'sigma', 'r0'}``.
        """
        t = curve.times
        market = np.asarray(curve.zero_rate(t), dtype=np.float64)
        r0 = float(r0)

        def residuals(x: NDArray[np.float64]) -> NDArray[np.float64]:
            kappa, theta, sigma = x
            model = Vasicek(kappa, theta, sigma, r0=r0)
            zeros = np.array([model.zero_rate(0.0, float(ti)) for ti in t])
            return zeros - market

        x0 = np.array([0.5, float(market[-1]), 0.01])
        res = least_squares(
            residuals,
            x0,
            bounds=([1e-4, -0.5, 1e-6], [10.0, 0.5, 1.0]),
            method="trf",
        )
        kappa, theta, sigma = (float(v) for v in res.x)
        self.kappa, self.theta, self.sigma, self.r0 = kappa, theta, sigma, r0
        return {"kappa": kappa, "theta": theta, "sigma": sigma, "r0": r0}

    def __repr__(self) -> str:
        return (
            f"Vasicek(kappa={self.kappa:g}, theta={self.theta:g}, "
            f"sigma={self.sigma:g}, r0={self.r0})"
        )
