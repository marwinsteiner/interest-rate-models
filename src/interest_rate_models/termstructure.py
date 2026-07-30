# src/interest_rate_models/termstructure.py
"""Discount curve construction and interpolation.

Provides the :class:`DiscountCurve` used as the market input to
no-arbitrage short-rate models (Ho-Lee, Hull-White, G2++) and to the
full-curve models (HJM, LMM).

Curve mathematics and interpolation details:
https://interest-rate-models.readthedocs.io/en/latest/termstructure.html
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import PchipInterpolator


class DiscountCurve:
    """Zero-coupon discount curve with smooth instantaneous forwards.

    The curve interpolates the cumulative log-discount (equivalently the
    integral of the instantaneous forward rate) with a shape-preserving
    monotone cubic (PCHIP), so discount factors stay positive and
    decreasing whenever the input forwards are positive, and the
    instantaneous forward curve is continuous. Beyond the last pillar the
    curve extrapolates with a constant instantaneous forward rate.

    See https://interest-rate-models.readthedocs.io/en/latest/termstructure.html
    for the interpolation scheme and the quantities defined on the curve.

    Parameters
    ----------
    times : array_like
        Strictly increasing pillar maturities in years, all positive.
    discount_factors : array_like
        Zero-coupon bond prices P(0, t) at the pillar maturities, each
        strictly positive. Values above one are allowed (negative
        rates).

    Raises
    ------
    ValueError
        If pillars are not strictly increasing and positive, or discount
        factors are not strictly positive.
    """

    def __init__(self, times: ArrayLike, discount_factors: ArrayLike) -> None:
        t = np.atleast_1d(np.asarray(times, dtype=np.float64))
        p = np.atleast_1d(np.asarray(discount_factors, dtype=np.float64))
        if t.ndim != 1 or p.ndim != 1 or t.shape != p.shape:
            raise ValueError("times and discount_factors must be 1-D and equal length")
        if t.size == 0:
            raise ValueError("need at least one pillar")
        if np.any(t <= 0) or np.any(np.diff(t) <= 0):
            raise ValueError("times must be positive and strictly increasing")
        if np.any(p <= 0):
            raise ValueError("discount factors must be strictly positive")

        self.times: NDArray[np.float64] = t
        self.discount_factors: NDArray[np.float64] = p

        # Interpolate Y(t) = -ln P(0, t), prepending the trivial knot Y(0) = 0.
        knots_t = np.concatenate([[0.0], t])
        knots_y = np.concatenate([[0.0], -np.log(p)])
        self._y = PchipInterpolator(knots_t, knots_y, extrapolate=False)
        self._dy = self._y.derivative()
        self._t_max = float(t[-1])
        self._y_max = float(knots_y[-1])
        # Constant-forward extrapolation slope beyond the last pillar
        self._f_max = float(self._dy(self._t_max))

    # ------------------------------------------------------------------ #
    # constructors
    # ------------------------------------------------------------------ #

    @classmethod
    def from_zero_rates(cls, times: ArrayLike, zero_rates: ArrayLike) -> "DiscountCurve":
        """Build a curve from continuously-compounded zero rates.

        Parameters
        ----------
        times : array_like
            Strictly increasing pillar maturities in years, all positive.
        zero_rates : array_like
            Continuously-compounded zero rates at the pillars.

        Returns
        -------
        DiscountCurve
        """
        t = np.atleast_1d(np.asarray(times, dtype=np.float64))
        r = np.atleast_1d(np.asarray(zero_rates, dtype=np.float64))
        return cls(t, np.exp(-r * t))

    @classmethod
    def flat(cls, rate: float) -> "DiscountCurve":
        """Build a flat curve with constant zero and forward rate.

        Parameters
        ----------
        rate : float
            The constant continuously-compounded rate.

        Returns
        -------
        DiscountCurve
        """
        return cls.from_zero_rates(np.array([1.0]), np.array([float(rate)]))

    # ------------------------------------------------------------------ #
    # curve quantities
    # ------------------------------------------------------------------ #

    def _log_discount(self, t: ArrayLike) -> NDArray[np.float64]:
        """Evaluate Y(t) = -ln P(0, t) with flat-forward extrapolation."""
        t = np.asarray(t, dtype=np.float64)
        if np.any(t < 0):
            raise ValueError("curve times must be non-negative")
        inside = np.minimum(t, self._t_max)
        y = np.asarray(self._y(inside), dtype=np.float64)
        return y + self._f_max * np.maximum(t - self._t_max, 0.0)

    def discount(self, t: ArrayLike) -> NDArray[np.float64] | float:
        """Discount factor P(0, t).

        Parameters
        ----------
        t : array_like
            Maturities in years, non-negative.

        Returns
        -------
        ndarray or float
            Discount factors; scalar input returns a scalar.
        """
        out = np.exp(-self._log_discount(t))
        return float(out) if np.isscalar(t) or np.ndim(t) == 0 else out

    def zero_rate(self, t: ArrayLike) -> NDArray[np.float64] | float:
        """Continuously-compounded zero rate R(0, t).

        At t = 0 the short-end limit (the instantaneous forward at zero)
        is returned.

        Parameters
        ----------
        t : array_like
            Maturities in years, non-negative.

        Returns
        -------
        ndarray or float
            Zero rates; scalar input returns a scalar.
        """
        t_arr = np.asarray(t, dtype=np.float64)
        y = self._log_discount(t_arr)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(t_arr > 0, y / np.where(t_arr > 0, t_arr, 1.0), self.inst_forward(0.0))
        return float(r) if np.isscalar(t) or np.ndim(t) == 0 else r

    def inst_forward(self, t: ArrayLike) -> NDArray[np.float64] | float:
        """Instantaneous forward rate f(0, t).

        Parameters
        ----------
        t : array_like
            Maturities in years, non-negative.

        Returns
        -------
        ndarray or float
            Instantaneous forwards; scalar input returns a scalar.
        """
        t_arr = np.asarray(t, dtype=np.float64)
        if np.any(t_arr < 0):
            raise ValueError("curve times must be non-negative")
        inside = np.minimum(t_arr, self._t_max)
        f = np.asarray(self._dy(inside), dtype=np.float64)
        f = np.where(t_arr > self._t_max, self._f_max, f)
        return float(f) if np.isscalar(t) or np.ndim(t) == 0 else f

    def forward_rate(self, t1: float, t2: float) -> float:
        """Simply-compounded forward rate F(0; t1, t2).

        Parameters
        ----------
        t1, t2 : float
            Accrual start and end in years, 0 <= t1 < t2.

        Returns
        -------
        float
            The simple forward rate over [t1, t2].
        """
        t1, t2 = float(t1), float(t2)
        if not 0.0 <= t1 < t2:
            raise ValueError("need 0 <= t1 < t2")
        p1 = float(self.discount(t1))
        p2 = float(self.discount(t2))
        return (p1 / p2 - 1.0) / (t2 - t1)

    def __repr__(self) -> str:
        return (
            f"DiscountCurve({self.times.size} pillars, "
            f"t_max={self._t_max:g}, "
            f"r({self._t_max:g})={float(self.zero_rate(self._t_max)):.4%})"
        )
