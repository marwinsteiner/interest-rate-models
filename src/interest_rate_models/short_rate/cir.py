# src/interest_rate_models/short_rate/cir.py
"""Cox-Ingersoll-Ross (1985) square-root short-rate model.

Model dynamics, bond-pricing and option formulas, and the Feller
condition are documented at
https://interest-rate-models.readthedocs.io/en/latest/models/cir.html
"""

from __future__ import annotations

import warnings

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares
from scipy.stats import ncx2

from ..base import ModelCategory, ShortRateModel
from ..termstructure import DiscountCurve


class CIR(ShortRateModel):
    """Cox-Ingersoll-Ross (1985) equilibrium short-rate model.

    The short rate follows a mean-reverting square-root diffusion, which
    keeps rates non-negative (strictly positive when the Feller
    condition holds). Bond prices are exponential-affine, European
    options on zero-coupon bonds have a closed form in terms of the
    noncentral chi-square distribution, and the exact transition law is
    a scaled noncentral chi-square, enabling exact Monte Carlo sampling.

    Dynamics and all formulas used here are documented at
    https://interest-rate-models.readthedocs.io/en/latest/models/cir.html

    Parameters
    ----------
    kappa : float
        Speed of mean reversion, positive.
    theta : float
        Long-run mean level of the short rate, positive.
    sigma : float
        Volatility coefficient of the square-root diffusion, positive.
    r0 : float, optional
        Initial short rate, used as the default state in pricing and
        simulation. Must be positive when given.

    Warns
    -----
    UserWarning
        If the Feller condition fails, in which case the process can
        touch zero.
    """

    category = ModelCategory.EQUILIBRIUM

    def __init__(
        self, kappa: float, theta: float, sigma: float, r0: float | None = None
    ) -> None:
        if kappa <= 0:
            raise ValueError(f"kappa must be positive, got {kappa}")
        if theta <= 0:
            raise ValueError(f"theta must be positive, got {theta}")
        if sigma <= 0:
            raise ValueError(f"sigma must be positive, got {sigma}")
        if r0 is not None and r0 <= 0:
            raise ValueError(f"r0 must be positive, got {r0}")
        self.kappa = float(kappa)
        self.theta = float(theta)
        self.sigma = float(sigma)
        self.r0 = None if r0 is None else float(r0)
        if not self.feller():
            warnings.warn(
                "Feller condition violated (2*kappa*theta < sigma**2); "
                "the short rate can reach zero.",
                UserWarning,
                stacklevel=2,
            )

    def feller(self) -> bool:
        """Whether the Feller condition holds (the origin is unattainable).

        Returns
        -------
        bool
        """
        return 2.0 * self.kappa * self.theta >= self.sigma**2

    # ------------------------------------------------------------------ #
    # affine coefficients
    # ------------------------------------------------------------------ #

    @property
    def _h(self) -> float:
        return float(np.sqrt(self.kappa**2 + 2.0 * self.sigma**2))

    def _B(self, tau: NDArray[np.float64] | float) -> NDArray[np.float64] | float:
        h, k = self._h, self.kappa
        e = np.exp(h * tau)
        return 2.0 * (e - 1.0) / (2.0 * h + (k + h) * (e - 1.0))

    def _A(self, tau: NDArray[np.float64] | float) -> NDArray[np.float64] | float:
        h, k = self._h, self.kappa
        e = np.exp(h * tau)
        base = 2.0 * h * np.exp((k + h) * tau / 2.0) / (2.0 * h + (k + h) * (e - 1.0))
        return base ** (2.0 * k * self.theta / self.sigma**2)

    def _resolve_rate(self, r: float | None) -> float:
        r = self.r0 if r is None else r
        if r is None:
            raise ValueError("short rate r is required (no r0 configured)")
        if r <= 0:
            raise ValueError(f"CIR short rate must be positive, got {r}")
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
        return float(self._A(tau) * np.exp(-self._B(tau) * r))

    def bond_option(
        self,
        T: float,
        S: float,
        strike: float,
        kind: str = "call",
        r: float | None = None,
    ) -> float:
        """European option, expiring at T, on a zero-coupon bond maturing at S.

        Priced at time 0 with the closed-form formula in terms of the
        noncentral chi-square distribution; see the model documentation
        page for the expression.

        Parameters
        ----------
        T : float
            Option expiry in years, positive.
        S : float
            Bond maturity in years, S > T.
        strike : float
            Strike price of the bond, in (0, 1) for meaningful exercise.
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

        h, k, s2 = self._h, self.kappa, self.sigma**2
        tau_s = S - T
        rho = 2.0 * h / (s2 * (np.exp(h * T) - 1.0))
        psi = (k + h) / s2
        B_ts = float(self._B(tau_s))
        A_ts = float(self._A(tau_s))
        r_star = np.log(A_ts / strike) / B_ts

        df = 4.0 * k * self.theta / s2
        nc_common = 2.0 * rho**2 * r * np.exp(h * T)

        p_T = self.bond_price(0.0, T, r)
        p_S = self.bond_price(0.0, S, r)
        call = p_S * ncx2.cdf(
            2.0 * r_star * (rho + psi + B_ts), df, nc_common / (rho + psi + B_ts)
        ) - strike * p_T * ncx2.cdf(
            2.0 * r_star * (rho + psi), df, nc_common / (rho + psi)
        )
        if kind == "call":
            return float(call)
        # put-call parity: ZBP = ZBC - P(0,S) + K P(0,T)
        return float(call - p_S + strike * p_T)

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

    def variance(self, t: float, r0: float | None = None) -> float:
        """Variance of the short rate at time t.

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
        k, s2 = self.kappa, self.sigma**2
        e = float(np.exp(-k * t))
        return r0 * s2 / k * (e - e**2) + self.theta * s2 / (2.0 * k) * (1.0 - e) ** 2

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

        The CIR transition law is a scaled noncentral chi-square, so
        paths are sampled without discretization error at the grid
        points and are non-negative by construction.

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
        k, s2 = self.kappa, self.sigma**2
        e = np.exp(-k * dt)
        c = s2 * (1.0 - e) / (4.0 * k)
        df = 4.0 * k * self.theta / s2

        times = np.linspace(0.0, T, n_steps + 1)
        paths = np.empty((n_paths, n_steps + 1))
        paths[:, 0] = r0
        for i in range(n_steps):
            nc = paths[:, i] * e / c
            paths[:, i + 1] = c * rng.noncentral_chisquare(df, nc)
        return times, paths

    # ------------------------------------------------------------------ #
    # calibration
    # ------------------------------------------------------------------ #

    def calibrate(self, curve: DiscountCurve, r0: float) -> dict[str, float]:
        """Least-squares fit of (kappa, theta, sigma) to a market curve.

        Minimizes squared differences between model and market zero
        rates at the curve pillars. As an equilibrium model, CIR
        generally cannot reproduce an arbitrary curve exactly; the fit
        is a best approximation. The instance parameters are updated in
        place with the fitted values.

        Parameters
        ----------
        curve : DiscountCurve
            Market curve to fit.
        r0 : float
            Initial short rate to use during fitting, positive; stored
            on the instance.

        Returns
        -------
        dict
            The fitted parameters ``{'kappa', 'theta', 'sigma', 'r0'}``.
        """
        if r0 <= 0:
            raise ValueError(f"r0 must be positive, got {r0}")
        t = curve.times
        market = np.asarray(curve.zero_rate(t), dtype=np.float64)
        r0 = float(r0)

        def residuals(x: NDArray[np.float64]) -> NDArray[np.float64]:
            kappa, theta, sigma = x
            model = CIR.__new__(CIR)
            model.kappa, model.theta, model.sigma, model.r0 = kappa, theta, sigma, r0
            zeros = np.array([model.zero_rate(0.0, float(ti)) for ti in t])
            return zeros - market

        x0 = np.array([0.5, max(float(market[-1]), 1e-3), 0.05])
        res = least_squares(
            residuals,
            x0,
            bounds=([1e-4, 1e-6, 1e-6], [10.0, 0.5, 2.0]),
            method="trf",
        )
        kappa, theta, sigma = (float(v) for v in res.x)
        self.kappa, self.theta, self.sigma, self.r0 = kappa, theta, sigma, r0
        return {"kappa": kappa, "theta": theta, "sigma": sigma, "r0": r0}

    def __repr__(self) -> str:
        return (
            f"CIR(kappa={self.kappa:g}, theta={self.theta:g}, "
            f"sigma={self.sigma:g}, r0={self.r0})"
        )
