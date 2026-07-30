# src/interest_rate_models/short_rate/hull_white.py
"""Hull-White (1990) one-factor no-arbitrage short-rate model.

Model dynamics, the curve-fitting drift, and pricing formulas:
https://interest-rate-models.readthedocs.io/en/latest/models/hull-white.html
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from ..base import ModelCategory, ShortRateModel
from ..termstructure import DiscountCurve


class HullWhite(ShortRateModel):
    """Hull-White one-factor model (extended Vasicek).

    Mean-reverting Gaussian short rate with a time-dependent drift
    chosen so the model reproduces the input discount curve exactly.
    Zero-coupon bonds, European bond options, and caps/floors are
    closed-form; simulation uses exact Gaussian transitions of the
    zero-mean factor.

    Dynamics and all formulas used here are documented at
    https://interest-rate-models.readthedocs.io/en/latest/models/hull-white.html

    Parameters
    ----------
    curve : DiscountCurve
        Market discount curve to fit.
    a : float
        Speed of mean reversion, positive.
    sigma : float
        Absolute (normal) volatility of the short rate, positive.
    """

    category = ModelCategory.NO_ARBITRAGE

    def __init__(self, curve: DiscountCurve, a: float, sigma: float) -> None:
        if not isinstance(curve, DiscountCurve):
            raise TypeError("curve must be a DiscountCurve")
        if a <= 0:
            raise ValueError(f"a must be positive, got {a}")
        if sigma <= 0:
            raise ValueError(f"sigma must be positive, got {sigma}")
        self.curve = curve
        self.a = float(a)
        self.sigma = float(sigma)
        self.r0 = float(curve.inst_forward(0.0))

    # ------------------------------------------------------------------ #
    # affine coefficients
    # ------------------------------------------------------------------ #

    def _B(self, t: float, T: float) -> float:
        return (1.0 - np.exp(-self.a * (T - t))) / self.a

    def alpha(self, t: float) -> float:
        """Deterministic shift alpha(t) of the short rate.

        The short rate decomposes as a zero-mean Ornstein-Uhlenbeck
        factor plus this curve-dependent function; see the model
        documentation page.

        Parameters
        ----------
        t : float
            Time in years, non-negative.

        Returns
        -------
        float
        """
        t = float(t)
        return float(self.curve.inst_forward(t)) + self.sigma**2 / (
            2.0 * self.a**2
        ) * (1.0 - np.exp(-self.a * t)) ** 2

    # ------------------------------------------------------------------ #
    # pricing
    # ------------------------------------------------------------------ #

    def bond_price(self, t: float, T: float, r: float | None = None) -> float:
        """Zero-coupon bond price P(t, T).

        At t = 0 this reproduces the input curve exactly. For t > 0 the
        price is exponential-affine in the short rate at t.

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
        B = self._B(t, T)
        log_a = (
            np.log(float(self.curve.discount(T)) / float(self.curve.discount(t)))
            + B * float(self.curve.inst_forward(t))
            - self.sigma**2
            / (4.0 * self.a)
            * (1.0 - np.exp(-2.0 * self.a * t))
            * B**2
        )
        return float(np.exp(log_a - B * float(r)))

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
        a = self.a
        sigma_p = (
            self.sigma
            / a
            * (1.0 - np.exp(-a * (S - T)))
            * np.sqrt((1.0 - np.exp(-2.0 * a * T)) / (2.0 * a))
        )
        h = np.log(p_S / (p_T * strike)) / sigma_p + 0.5 * sigma_p
        if kind == "call":
            return float(p_S * norm.cdf(h) - strike * p_T * norm.cdf(h - sigma_p))
        return float(strike * p_T * norm.cdf(sigma_p - h) - p_S * norm.cdf(-h))

    # ------------------------------------------------------------------ #
    # distribution of the short rate
    # ------------------------------------------------------------------ #

    def mean(self, t: float) -> float:
        """Expected short rate at time t under the risk-neutral measure.

        Parameters
        ----------
        t : float
            Horizon in years, non-negative.

        Returns
        -------
        float
        """
        return self.alpha(t)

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
        a = self.a
        return self.sigma**2 / (2.0 * a) * (1.0 - float(np.exp(-2.0 * a * t)))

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

        The zero-mean factor is an Ornstein-Uhlenbeck process with
        Gaussian transitions, sampled exactly; the deterministic shift
        :meth:`alpha` is added at each grid point.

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
        a = self.a
        e = np.exp(-a * dt)
        sd = np.sqrt(self.sigma**2 / (2.0 * a) * (1.0 - e**2))

        times = np.linspace(0.0, T, n_steps + 1)
        x = np.zeros((n_paths, n_steps + 1))
        for i in range(n_steps):
            x[:, i + 1] = x[:, i] * e + sd * rng.standard_normal(n_paths)
        shift = np.array([self.alpha(float(t)) for t in times])
        return times, x + shift[None, :]

    def __repr__(self) -> str:
        return f"HullWhite(a={self.a:g}, sigma={self.sigma:g}, curve={self.curve!r})"
