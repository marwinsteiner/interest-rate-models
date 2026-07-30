# src/interest_rate_models/base.py
"""Abstract base classes and model taxonomy.

The library groups models into two structural families:

* Short-rate models (:class:`ShortRateModel`) describe the instantaneous
  short rate. Equilibrium models (Vasicek, CIR) imply a curve from their
  parameters; no-arbitrage models (Ho-Lee, Hull-White, G2++) take the
  observed curve as an input and reproduce it exactly.
* Full-curve models (:class:`CurveModel`) describe the evolution of the
  whole forward curve (HJM) or a set of market forward rates (LMM).

Taxonomy and model selection guidance:
https://interest-rate-models.readthedocs.io/en/latest/models/index.html
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray


class ModelCategory(Enum):
    """Structural category of a model.

    Attributes
    ----------
    EQUILIBRIUM
        Short-rate model whose initial curve is an output of the model
        parameters (Vasicek, CIR). Fitting the market curve is a
        least-squares calibration, generally inexact.
    NO_ARBITRAGE
        Model that takes the observed discount curve as an input and
        reproduces it exactly by construction (Ho-Lee, Hull-White, G2++,
        HJM, LMM).
    """

    EQUILIBRIUM = "equilibrium"
    NO_ARBITRAGE = "no-arbitrage"


class ShortRateModel(ABC):
    """Base class for models of the instantaneous short rate.

    Concrete models provide analytic zero-coupon bond prices where the
    model admits them, Monte Carlo simulation of the short rate (exact
    transition sampling where available), and, for the Gaussian and CIR
    models, closed-form European options on zero-coupon bonds.
    """

    category: ClassVar[ModelCategory]

    @abstractmethod
    def bond_price(self, t: float, T: float, r: float | None = None) -> float:
        """Zero-coupon bond price P(t, T) given the short rate at t.

        Parameters
        ----------
        t : float
            Valuation time in years.
        T : float
            Bond maturity in years, T >= t.
        r : float, optional
            Short rate at time t. Models fitted to a curve allow
            omitting it at t = 0; equilibrium models fall back to their
            configured initial short rate.

        Returns
        -------
        float
            The bond price P(t, T).
        """

    def zero_rate(self, t: float, T: float, r: float | None = None) -> float:
        """Continuously-compounded zero rate R(t, T) implied by the model.

        Parameters
        ----------
        t : float
            Valuation time in years.
        T : float
            Maturity in years, T > t.
        r : float, optional
            Short rate at time t; see :meth:`bond_price`.

        Returns
        -------
        float
            The zero rate over [t, T].
        """
        t, T = float(t), float(T)
        if T <= t:
            raise ValueError("need T > t for a zero rate")
        return -float(np.log(self.bond_price(t, T, r))) / (T - t)

    @abstractmethod
    def simulate(
        self,
        T: float,
        n_steps: int,
        n_paths: int,
        r0: float | None = None,
        seed: int | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Simulate short-rate paths on a uniform time grid.

        Parameters
        ----------
        T : float
            Horizon in years.
        n_steps : int
            Number of time steps; the grid has n_steps + 1 points.
        n_paths : int
            Number of Monte Carlo paths.
        r0 : float, optional
            Initial short rate. Defaults to the model's configured or
            curve-implied initial rate.
        seed : int, optional
            Seed for the random number generator.

        Returns
        -------
        times : ndarray, shape (n_steps + 1,)
            The simulation grid.
        paths : ndarray, shape (n_paths, n_steps + 1)
            Simulated short-rate paths.
        """


class CurveModel(ABC):
    """Base class for models of the full forward curve.

    Concrete models (HJM, LMM) are constructed from a
    :class:`~interest_rate_models.termstructure.DiscountCurve` and price
    by Monte Carlo simulation of the whole curve, with closed-form
    formulas where the model admits them.
    """

    category: ClassVar[ModelCategory] = ModelCategory.NO_ARBITRAGE

    @abstractmethod
    def simulate(
        self, n_paths: int, seed: int | None = None
    ) -> tuple[NDArray[np.float64], ...]:
        """Simulate the model's curve state forward in time.

        Parameters
        ----------
        n_paths : int
            Number of Monte Carlo paths.
        seed : int, optional
            Seed for the random number generator.

        Returns
        -------
        tuple of ndarray
            Model-specific arrays; see the concrete model.
        """
