# src/interest_rate_models/short_rate/ho_lee.py
"""Ho-Lee (1986) no-arbitrage Gaussian short-rate model.

Model dynamics, the curve-fitting drift, and pricing formulas:
https://interest-rate-models.readthedocs.io/en/latest/models/ho-lee.html
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from ..base import ModelCategory, ShortRateModel
from ..termstructure import DiscountCurve


class HoLee(ShortRateModel):
    """Ho-Lee no-arbitrage short-rate model.

    The short rate is a Brownian motion with a time-dependent drift
    chosen so the model reproduces the input discount curve exactly.
    The model is Gaussian with no mean reversion: zero-coupon bond
    prices, European bond options, and caps/floors are closed-form, and
    simulation is exact.

    Dynamics and all formulas used here are documented at
    https://interest-rate-models.readthedocs.io/en/latest/models/ho-lee.html

    Parameters
    ----------
    curve : DiscountCurve
        Market discount curve to fit.
    sigma : float
        Absolute (normal) volatility of the short rate, positive.
    """

    category = ModelCategory.NO_ARBITRAGE

    def __init__(self, curve: DiscountCurve, sigma: float) -> None:
        if not isinstance(curve, DiscountCurve):
            raise TypeError("curve must be a DiscountCurve")
        if sigma <= 0:
            raise ValueError(f"sigma must be positive, got {sigma}")
        self.curve = curve
        self.sigma = float(sigma)
        self.r0 = float(curve.inst_forward(0.0))

    # ------------------------------------------------------------------ #
    # pricing
    # ------------------------------------------------------------------ #

    def bond_price(self, t: float, T: float, r: float | None = None) -> float:
        """Zero-coupon bond price P(t, T).

        At t = 0 this reproduces the input curve exactly. For t > 0 the
        price is a closed-form function of the short rate at t.

        Parameters
        ----------
        t : float
            Valuation time in years.
        T : float
            Bond maturity in years, T >= t.
        r : float, optional
            Short rate at t. Required for t > 0; ignored at t = 0 when
            omitted.

        Returns
        -------
        float
            The bond price.
        """
        t, T = float(t), float(T)
        if T < t:
            raise ValueError("need T >= t")
        if t == 0.0 and r is None:
            return float(self.curve.discount(T))
        if r is None:
            raise ValueError("short rate r is required for t > 0")
        tau = T - t
        log_p = (
            np.log(float(self.curve.discount(T)) / float(self.curve.discount(t)))
            + tau * float(self.curve.inst_forward(t))
            - 0.5 * self.sigma**2 * t * tau**2
            - tau * float(r)
        )
        return float(np.exp(log_p))

    def bond_option(
        self, T: float, S: float, strike: float, kind: str = "call"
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
        p_T = float(self.curve.discount(T))
        p_S = float(self.curve.discount(S))
        sigma_p = self.sigma * (S - T) * np.sqrt(T)
        h = np.log(p_S / (p_T * strike)) / sigma_p + 0.5 * sigma_p
        if kind == "call":
            return float(p_S * norm.cdf(h) - strike * p_T * norm.cdf(h - sigma_p))
        return float(strike * p_T * norm.cdf(sigma_p - h) - p_S * norm.cdf(-h))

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
        """Simulate short-rate paths by exact sampling.

        Under the risk-neutral measure the Ho-Lee short rate is the
        initial forward curve plus a deterministic convexity term plus a
        scaled Brownian motion, so paths are exact at the grid points.

        Parameters
        ----------
        T : float
            Horizon in years, positive.
        n_steps : int
            Number of steps; the grid has n_steps + 1 points.
        n_paths : int
            Number of paths.
        r0 : float, optional
            Ignored; the initial rate is implied by the curve. Present
            for interface compatibility.
        seed : int, optional
            Seed for the random number generator.

        Returns
        -------
        times : ndarray, shape (n_steps + 1,)
        paths : ndarray, shape (n_paths, n_steps + 1)
        """
        if T <= 0 or n_steps < 1 or n_paths < 1:
            raise ValueError("need T > 0, n_steps >= 1, n_paths >= 1")
        rng = np.random.default_rng(seed)
        dt = T / n_steps
        times = np.linspace(0.0, T, n_steps + 1)
        dW = rng.standard_normal((n_paths, n_steps)) * np.sqrt(dt)
        W = np.concatenate(
            [np.zeros((n_paths, 1)), np.cumsum(dW, axis=1)], axis=1
        )
        drift = np.asarray(self.curve.inst_forward(times)) + 0.5 * self.sigma**2 * times**2
        return times, drift[None, :] + self.sigma * W

    def __repr__(self) -> str:
        return f"HoLee(sigma={self.sigma:g}, curve={self.curve!r})"
