# src/interest_rate_models/full_curve/lmm.py
"""LIBOR Market Model (Brace-Gatarek-Musiela) for forward market rates.

Model dynamics, the spot-measure drift, Black caplet pricing, and the
Rebonato swaption approximation are documented at
https://interest-rate-models.readthedocs.io/en/latest/models/lmm.html
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm

from ..base import CurveModel
from ..termstructure import DiscountCurve


class LiborMarketModel(CurveModel):
    """LIBOR Market Model with lognormal forwards and constant volatilities.

    Models the simply-compounded forward rates spanning a regular tenor
    structure. Each forward is lognormal under its own forward measure,
    so caplets price by Black's formula exactly; the joint evolution
    under the spot measure carries the state-dependent no-arbitrage
    drift and is simulated with a log-Euler scheme. Instantaneous
    correlation between forwards is exponentially decaying in tenor
    distance. European swaptions price approximately by Rebonato's
    formula and exactly by Monte Carlo.

    Dynamics and all formulas used here are documented at
    https://interest-rate-models.readthedocs.io/en/latest/models/lmm.html

    Parameters
    ----------
    curve : DiscountCurve
        Market discount curve providing the initial forwards.
    tenor : float
        Accrual period length in years (e.g. 0.5), positive.
    n_periods : int
        Number of forward rates; the tenor dates are 0, tenor, ...,
        n_periods * tenor. At least 2.
    vol : float or array_like
        Black volatility of each forward: a scalar applies to all, an
        array gives one per forward (length ``n_periods``).
    corr_beta : float, optional
        Decay rate of the instantaneous correlation between forwards
        with tenor-date distance; 0 (default) means perfectly correlated
        forwards (a one-factor model).
    """

    def __init__(
        self,
        curve: DiscountCurve,
        tenor: float,
        n_periods: int,
        vol: float | ArrayLike,
        corr_beta: float = 0.0,
    ) -> None:
        if not isinstance(curve, DiscountCurve):
            raise TypeError("curve must be a DiscountCurve")
        if tenor <= 0:
            raise ValueError(f"tenor must be positive, got {tenor}")
        if n_periods < 2:
            raise ValueError(f"need at least 2 periods, got {n_periods}")
        if corr_beta < 0:
            raise ValueError(f"corr_beta must be non-negative, got {corr_beta}")
        self.curve = curve
        self.tenor = float(tenor)
        self.n_periods = int(n_periods)
        self.corr_beta = float(corr_beta)

        n = self.n_periods
        self.tenor_dates: NDArray[np.float64] = self.tenor * np.arange(n + 1)
        self.initial_forwards: NDArray[np.float64] = np.array(
            [
                curve.forward_rate(float(self.tenor_dates[i]), float(self.tenor_dates[i + 1]))
                if i > 0
                else curve.forward_rate(0.0, float(self.tenor_dates[1]))
                for i in range(n)
            ]
        )

        sig = np.atleast_1d(np.asarray(vol, dtype=np.float64))
        if sig.size == 1:
            sig = np.full(n, float(sig[0]))
        if sig.shape != (n,):
            raise ValueError(f"vol must be scalar or length {n}, got shape {sig.shape}")
        if np.any(sig <= 0):
            raise ValueError("volatilities must be positive")
        self.sigmas: NDArray[np.float64] = sig

        dist = np.abs(self.tenor_dates[:n, None] - self.tenor_dates[None, :n])
        self.correlation: NDArray[np.float64] = np.exp(-self.corr_beta * dist)
        # PSD square root via eigendecomposition; robust when the
        # correlation matrix is singular (corr_beta = 0).
        w, v = np.linalg.eigh(self.correlation)
        self._corr_sqrt = v @ np.diag(np.sqrt(np.clip(w, 0.0, None)))

    # ------------------------------------------------------------------ #
    # analytic pricing
    # ------------------------------------------------------------------ #

    def caplet_price(self, i: int, strike: float, notional: float = 1.0) -> float:
        """Black caplet price on forward i.

        The caplet fixes at the forward's start date and pays at its end
        date. Forward 0 fixes immediately, so its caplet is the
        discounted intrinsic value.

        Parameters
        ----------
        i : int
            Forward index in [0, n_periods).
        strike : float
            Cap rate (simple compounding).
        notional : float, optional
            Contract notional, default 1.

        Returns
        -------
        float
            The caplet price.
        """
        if not 0 <= i < self.n_periods:
            raise ValueError(f"forward index must be in [0, {self.n_periods}), got {i}")
        tau = self.tenor
        F = float(self.initial_forwards[i])
        T_fix = float(self.tenor_dates[i])
        p_pay = float(self.curve.discount(float(self.tenor_dates[i + 1])))
        if i == 0:
            return notional * tau * p_pay * max(F - strike, 0.0)
        if strike <= 0:
            # Black's formula needs a positive strike; a zero/negative
            # cap rate caplet on a positive forward pays F - K surely.
            return notional * tau * p_pay * (F - strike)
        v = float(self.sigmas[i]) * np.sqrt(T_fix)
        d1 = (np.log(F / strike) + 0.5 * v * v) / v
        d2 = d1 - v
        return notional * tau * p_pay * float(F * norm.cdf(d1) - strike * norm.cdf(d2))

    def cap_price(self, strike: float, maturity: float, notional: float = 1.0) -> float:
        """Cap as a sum of Black caplets on the tenor schedule.

        The first period's caplet is excluded (its rate is already
        fixed), matching the short-rate models' convention.

        Parameters
        ----------
        strike : float
            Cap rate (simple compounding).
        maturity : float
            Final payment date; must be a tenor date, at least two
            periods out.
        notional : float, optional
            Contract notional, default 1.

        Returns
        -------
        float
            The cap price.
        """
        n = round(maturity / self.tenor)
        if n < 2 or abs(n * self.tenor - maturity) > 1e-9 or n > self.n_periods:
            raise ValueError(
                "maturity must be a tenor date covering at least 2 periods "
                f"and at most {self.n_periods}"
            )
        return sum(self.caplet_price(i, strike, notional) for i in range(1, n))

    # ------------------------------------------------------------------ #
    # swaps and swaptions
    # ------------------------------------------------------------------ #

    def annuity(self, alpha: int, beta: int) -> float:
        """Present value of the fixed-leg annuity for a swap over [T_alpha, T_beta].

        Parameters
        ----------
        alpha : int
            Index of the swap start tenor date.
        beta : int
            Index of the final payment tenor date, beta > alpha.

        Returns
        -------
        float
        """
        self._check_swap_indices(alpha, beta)
        return self.tenor * float(
            np.sum(
                [self.curve.discount(float(self.tenor_dates[j])) for j in range(alpha + 1, beta + 1)]
            )
        )

    def swap_rate(self, alpha: int, beta: int) -> float:
        """Par swap rate for a swap spanning tenor dates alpha to beta.

        Parameters
        ----------
        alpha : int
            Index of the swap start tenor date.
        beta : int
            Index of the final payment tenor date, beta > alpha.

        Returns
        -------
        float
        """
        self._check_swap_indices(alpha, beta)
        p_a = float(self.curve.discount(float(self.tenor_dates[alpha])))
        p_b = float(self.curve.discount(float(self.tenor_dates[beta])))
        return (p_a - p_b) / self.annuity(alpha, beta)

    def _check_swap_indices(self, alpha: int, beta: int) -> None:
        if not 0 <= alpha < beta <= self.n_periods:
            raise ValueError(
                f"need 0 <= alpha < beta <= {self.n_periods}, got ({alpha}, {beta})"
            )

    def swaption_price(self, alpha: int, beta: int, strike: float) -> float:
        """European payer swaption by Rebonato's approximation.

        Approximates the swap-rate Black volatility from the forward
        volatilities and correlations, then applies Black's formula on
        the annuity numeraire. Accurate to well within a percent for
        typical parameters; validate against :meth:`mc_swaption_price`.

        Parameters
        ----------
        alpha : int
            Expiry tenor-date index (swap starts at T_alpha), alpha >= 1.
        beta : int
            Final payment tenor-date index, beta > alpha.
        strike : float
            Fixed rate of the underlying swap, positive.

        Returns
        -------
        float
            The payer swaption price.
        """
        self._check_swap_indices(alpha, beta)
        if alpha < 1:
            raise ValueError("swaption expiry must be a future tenor date (alpha >= 1)")
        if strike <= 0:
            raise ValueError("strike must be positive")
        T_expiry = float(self.tenor_dates[alpha])
        S0 = self.swap_rate(alpha, beta)
        A = self.annuity(alpha, beta)
        tau = self.tenor
        idx = np.arange(alpha, beta)
        w = np.array(
            [
                tau * float(self.curve.discount(float(self.tenor_dates[i + 1])))
                for i in idx
            ]
        ) / A
        F = self.initial_forwards[idx]
        sig = self.sigmas[idx]
        rho = self.correlation[np.ix_(idx, idx)]
        var = float((w * F * sig) @ rho @ (w * F * sig)) / S0**2
        v = np.sqrt(var * T_expiry)
        d1 = (np.log(S0 / strike) + 0.5 * v * v) / v
        d2 = d1 - v
        return A * float(S0 * norm.cdf(d1) - strike * norm.cdf(d2))

    # ------------------------------------------------------------------ #
    # simulation
    # ------------------------------------------------------------------ #

    def simulate(
        self, n_paths: int, seed: int | None = None, n_substeps: int = 4
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Simulate the forwards under the spot measure.

        Uses a log-Euler scheme with the state-dependent spot-measure
        drift recomputed at every substep. Each forward is frozen at its
        fixing date; the numeraire is the discretely rebalanced bank
        account.

        Parameters
        ----------
        n_paths : int
            Number of Monte Carlo paths.
        seed : int, optional
            Seed for the random number generator.
        n_substeps : int, optional
            Euler substeps per tenor period, default 4.

        Returns
        -------
        tenor_dates : ndarray, shape (n_periods + 1,)
            The tenor structure.
        forwards : ndarray, shape (n_paths, n_periods, n_periods)
            ``forwards[p, k, i]`` is forward i observed at tenor date
            T_k on path p (frozen at its fixed value for i < k).
        numeraire : ndarray, shape (n_paths, n_periods + 1)
            The bank-account numeraire at each tenor date.
        """
        if n_paths < 1:
            raise ValueError("need n_paths >= 1")
        if n_substeps < 1:
            raise ValueError("need n_substeps >= 1")
        rng = np.random.default_rng(seed)
        n = self.n_periods
        tau = self.tenor
        dt = tau / n_substeps
        sqrt_dt = np.sqrt(dt)
        sig = self.sigmas
        rho = self.correlation

        F = np.tile(self.initial_forwards, (n_paths, 1))
        out = np.empty((n_paths, n, n))
        out[:, 0, :] = F
        numeraire = np.empty((n_paths, n + 1))
        numeraire[:, 0] = 1.0
        numeraire[:, 1] = 1.0 + tau * F[:, 0]

        for k in range(n - 1):
            alive = slice(k + 1, n)
            sig_a = sig[alive]
            # Lower triangle of the alive-block correlation: the
            # spot-measure drift of forward i sums over alive j <= i.
            tril_rho = np.tril(rho[alive, alive])
            for _ in range(n_substeps):
                Fa = F[:, alive]
                x = tau * sig_a[None, :] * Fa / (1.0 + tau * Fa)
                drift = sig_a[None, :] * np.einsum("ab,pb->pa", tril_rho, x)
                # Correlated Brownian increments: full-dimension shocks
                # restricted to alive forwards keep the exact correlation.
                z = rng.standard_normal((n_paths, n))
                dw = (z @ self._corr_sqrt.T)[:, alive] * sqrt_dt
                F[:, alive] = Fa * np.exp(
                    (drift - 0.5 * sig_a[None, :] ** 2) * dt + sig_a[None, :] * dw
                )
            out[:, k + 1, :] = F
            numeraire[:, k + 2] = numeraire[:, k + 1] * (1.0 + tau * F[:, k + 1])
        return self.tenor_dates.copy(), out, numeraire

    # ------------------------------------------------------------------ #
    # Monte Carlo pricing
    # ------------------------------------------------------------------ #

    def mc_caplet_price(
        self,
        i: int,
        strike: float,
        n_paths: int = 50_000,
        seed: int | None = None,
        n_substeps: int = 4,
    ) -> float:
        """Monte Carlo caplet price under the spot measure.

        A consistency check for the simulation: must converge to
        :meth:`caplet_price`.

        Parameters
        ----------
        i : int
            Forward index in [1, n_periods).
        strike : float
            Cap rate.
        n_paths : int, optional
            Number of paths.
        seed : int, optional
            Seed for the random number generator.
        n_substeps : int, optional
            Euler substeps per tenor period.

        Returns
        -------
        float
        """
        if not 1 <= i < self.n_periods:
            raise ValueError(f"forward index must be in [1, {self.n_periods}), got {i}")
        _, forwards, numeraire = self.simulate(n_paths, seed, n_substeps)
        fixed = forwards[:, i, i]
        payoff = self.tenor * np.maximum(fixed - strike, 0.0)
        return float(np.mean(payoff / numeraire[:, i + 1]))

    def mc_swaption_price(
        self,
        alpha: int,
        beta: int,
        strike: float,
        n_paths: int = 50_000,
        seed: int | None = None,
        n_substeps: int = 4,
    ) -> float:
        """Monte Carlo European payer swaption price under the spot measure.

        Reconstructs the discount curve at expiry from the simulated
        forwards, computes the swap rate and annuity, and discounts the
        payoff with the bank-account numeraire.

        Parameters
        ----------
        alpha : int
            Expiry tenor-date index, alpha >= 1.
        beta : int
            Final payment tenor-date index, beta > alpha.
        strike : float
            Fixed rate of the underlying swap.
        n_paths : int, optional
            Number of paths.
        seed : int, optional
            Seed for the random number generator.
        n_substeps : int, optional
            Euler substeps per tenor period.

        Returns
        -------
        float
        """
        self._check_swap_indices(alpha, beta)
        if alpha < 1:
            raise ValueError("swaption expiry must be a future tenor date (alpha >= 1)")
        _, forwards, numeraire = self.simulate(n_paths, seed, n_substeps)
        tau = self.tenor
        F_T = forwards[:, alpha, :]  # forwards observed at T_alpha
        # P(T_alpha, T_j) = prod_{l=alpha}^{j-1} 1 / (1 + tau F_l(T_alpha))
        discounts = np.cumprod(
            1.0 / (1.0 + tau * F_T[:, alpha:beta]), axis=1
        )  # columns j = alpha+1 .. beta
        annuity = tau * np.sum(discounts, axis=1)
        swap = (1.0 - discounts[:, -1]) / annuity
        payoff = annuity * np.maximum(swap - strike, 0.0)
        return float(np.mean(payoff / numeraire[:, alpha]))

    def __repr__(self) -> str:
        return (
            f"LiborMarketModel(tenor={self.tenor:g}, n_periods={self.n_periods}, "
            f"corr_beta={self.corr_beta:g}, curve={self.curve!r})"
        )
