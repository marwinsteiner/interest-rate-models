# src/interest_rate_models/short_rate/g2pp.py
"""G2++ two-factor Gaussian no-arbitrage short-rate model.

Model dynamics, the curve-fitting shift, and pricing formulas:
https://interest-rate-models.readthedocs.io/en/latest/models/g2pp.html
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from ..base import ModelCategory, ShortRateModel
from ..termstructure import DiscountCurve


class G2PP(ShortRateModel):
    """G2++ two-factor additive Gaussian model.

    The short rate is the sum of two correlated zero-mean
    Ornstein-Uhlenbeck factors and a deterministic shift that fits the
    input discount curve exactly. Two factors decorrelate rates at
    different maturities, giving realistic curve movements (twists) that
    one-factor models cannot produce. Zero-coupon bonds, European bond
    options, and caps/floors are closed-form; simulation uses exact
    joint-Gaussian factor transitions.

    Dynamics and all formulas used here are documented at
    https://interest-rate-models.readthedocs.io/en/latest/models/g2pp.html

    Parameters
    ----------
    curve : DiscountCurve
        Market discount curve to fit.
    a : float
        Mean-reversion speed of the first factor, positive.
    b : float
        Mean-reversion speed of the second factor, positive.
    sigma : float
        Volatility of the first factor, positive.
    eta : float
        Volatility of the second factor, positive.
    rho : float
        Instantaneous correlation between the factors, in [-1, 1].
    """

    category = ModelCategory.NO_ARBITRAGE

    def __init__(
        self,
        curve: DiscountCurve,
        a: float,
        b: float,
        sigma: float,
        eta: float,
        rho: float,
    ) -> None:
        if not isinstance(curve, DiscountCurve):
            raise TypeError("curve must be a DiscountCurve")
        if a <= 0 or b <= 0:
            raise ValueError(f"a and b must be positive, got a={a}, b={b}")
        if sigma <= 0 or eta <= 0:
            raise ValueError(f"sigma and eta must be positive, got {sigma}, {eta}")
        if not -1.0 <= rho <= 1.0:
            raise ValueError(f"rho must be in [-1, 1], got {rho}")
        self.curve = curve
        self.a = float(a)
        self.b = float(b)
        self.sigma = float(sigma)
        self.eta = float(eta)
        self.rho = float(rho)
        self.r0 = float(curve.inst_forward(0.0))

    # ------------------------------------------------------------------ #
    # deterministic pieces
    # ------------------------------------------------------------------ #

    def _V(self, tau: float) -> float:
        """Variance of the integrated factors over a horizon tau."""
        a, b, s, e, rho = self.a, self.b, self.sigma, self.eta, self.rho
        ea, eb = np.exp(-a * tau), np.exp(-b * tau)
        term_x = s**2 / a**2 * (tau + 2.0 / a * ea - 1.0 / (2.0 * a) * ea**2 - 3.0 / (2.0 * a))
        term_y = e**2 / b**2 * (tau + 2.0 / b * eb - 1.0 / (2.0 * b) * eb**2 - 3.0 / (2.0 * b))
        term_xy = (
            2.0
            * rho
            * s
            * e
            / (a * b)
            * (tau + (ea - 1.0) / a + (eb - 1.0) / b - (np.exp(-(a + b) * tau) - 1.0) / (a + b))
        )
        return float(term_x + term_y + term_xy)

    def phi(self, t: float) -> float:
        """Deterministic shift phi(t) of the short rate.

        The short rate is the sum of the two zero-mean factors and this
        curve-dependent function; see the model documentation page.

        Parameters
        ----------
        t : float
            Time in years, non-negative.

        Returns
        -------
        float
        """
        t = float(t)
        a, b, s, e, rho = self.a, self.b, self.sigma, self.eta, self.rho
        ea, eb = 1.0 - np.exp(-a * t), 1.0 - np.exp(-b * t)
        return float(
            self.curve.inst_forward(t)
            + s**2 / (2.0 * a**2) * ea**2
            + e**2 / (2.0 * b**2) * eb**2
            + rho * s * e / (a * b) * ea * eb
        )

    # ------------------------------------------------------------------ #
    # pricing
    # ------------------------------------------------------------------ #

    def bond_price(
        self,
        t: float,
        T: float,
        r: tuple[float, float] | None = None,
    ) -> float:
        """Zero-coupon bond price P(t, T).

        At t = 0 this reproduces the input curve exactly. For t > 0 the
        price is exponential-affine in the two factor values at t, which
        are passed as the state instead of the short rate itself.

        Parameters
        ----------
        t : float
            Valuation time in years.
        T : float
            Bond maturity in years, T >= t.
        r : tuple of float, optional
            Factor state ``(x, y)`` at time t. Required for t > 0;
            ignored at t = 0 when omitted (the factors start at zero).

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
            raise ValueError("factor state (x, y) is required for t > 0")
        x, y = (float(v) for v in r)
        tau = T - t
        a, b = self.a, self.b
        B_a = (1.0 - np.exp(-a * tau)) / a
        B_b = (1.0 - np.exp(-b * tau)) / b
        log_p = (
            np.log(float(self.curve.discount(T)) / float(self.curve.discount(t)))
            + 0.5 * (self._V(tau) - self._V(T) + self._V(t))
            - B_a * x
            - B_b * y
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
        a, b, s, e, rho = self.a, self.b, self.sigma, self.eta, self.rho
        tau = S - T
        var = (
            s**2 / (2.0 * a**3) * (1.0 - np.exp(-a * tau)) ** 2 * (1.0 - np.exp(-2.0 * a * T))
            + e**2 / (2.0 * b**3) * (1.0 - np.exp(-b * tau)) ** 2 * (1.0 - np.exp(-2.0 * b * T))
            + 2.0
            * rho
            * s
            * e
            / (a * b * (a + b))
            * (1.0 - np.exp(-a * tau))
            * (1.0 - np.exp(-b * tau))
            * (1.0 - np.exp(-(a + b) * T))
        )
        big_sigma = float(np.sqrt(var))
        h = np.log(p_S / (p_T * strike)) / big_sigma + 0.5 * big_sigma
        if kind == "call":
            return float(p_S * norm.cdf(h) - strike * p_T * norm.cdf(h - big_sigma))
        return float(strike * p_T * norm.cdf(big_sigma - h) - p_S * norm.cdf(-h))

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
        return_factors: bool = False,
    ) -> tuple[NDArray[np.float64], ...]:
        """Simulate short-rate paths by exact joint-Gaussian sampling.

        The two zero-mean factors have jointly Gaussian transitions
        with known covariance, sampled exactly; the deterministic shift
        :meth:`phi` is added at each grid point.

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
        return_factors : bool, optional
            If True, also return the factor paths.

        Returns
        -------
        times : ndarray, shape (n_steps + 1,)
        paths : ndarray, shape (n_paths, n_steps + 1)
            Short-rate paths.
        x, y : ndarray, shape (n_paths, n_steps + 1)
            Factor paths, only when ``return_factors`` is True.
        """
        if T <= 0 or n_steps < 1 or n_paths < 1:
            raise ValueError("need T > 0, n_steps >= 1, n_paths >= 1")
        rng = np.random.default_rng(seed)
        dt = T / n_steps
        a, b, s, e, rho = self.a, self.b, self.sigma, self.eta, self.rho
        ea, eb = np.exp(-a * dt), np.exp(-b * dt)
        var_x = s**2 / (2.0 * a) * (1.0 - ea**2)
        var_y = e**2 / (2.0 * b) * (1.0 - eb**2)
        cov_xy = rho * s * e / (a + b) * (1.0 - ea * eb)
        # Closed-form 2x2 Cholesky factor; robust to |rho| = 1 where the
        # covariance matrix is singular.
        l11 = np.sqrt(var_x)
        l21 = cov_xy / l11
        l22 = np.sqrt(max(var_y - l21**2, 0.0))
        chol = np.array([[l11, 0.0], [l21, l22]])

        times = np.linspace(0.0, T, n_steps + 1)
        x = np.zeros((n_paths, n_steps + 1))
        y = np.zeros((n_paths, n_steps + 1))
        for i in range(n_steps):
            z = rng.standard_normal((2, n_paths))
            shock = chol @ z
            x[:, i + 1] = x[:, i] * ea + shock[0]
            y[:, i + 1] = y[:, i] * eb + shock[1]
        shift = np.array([self.phi(float(t)) for t in times])
        r = x + y + shift[None, :]
        if return_factors:
            return times, r, x, y
        return times, r

    def __repr__(self) -> str:
        return (
            f"G2PP(a={self.a:g}, b={self.b:g}, sigma={self.sigma:g}, "
            f"eta={self.eta:g}, rho={self.rho:g}, curve={self.curve!r})"
        )
