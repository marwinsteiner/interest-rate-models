"""Short-rate models.

Equilibrium models (Vasicek, CIR) imply the curve from their parameters;
no-arbitrage models (Ho-Lee, Hull-White, G2++) fit the observed curve
exactly.

Model taxonomy:
https://interest-rate-models.readthedocs.io/en/latest/models/index.html
"""

from .cir import CIR
from .vasicek import Vasicek

__all__ = ["CIR", "Vasicek"]
