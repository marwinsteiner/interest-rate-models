"""interest-rate-models: classic interest rate models in Python."""

try:
    from ._version import __version__
except ImportError:
    from importlib.metadata import version

    __version__ = version("interest-rate-models")

from .base import CurveModel, ModelCategory, ShortRateModel
from .factory import get_model
from .full_curve import HJM, LiborMarketModel
from .short_rate import CIR, G2PP, HoLee, HullWhite, Vasicek
from .termstructure import DiscountCurve

__all__ = [
    "CIR",
    "CurveModel",
    "DiscountCurve",
    "G2PP",
    "HJM",
    "HoLee",
    "HullWhite",
    "LiborMarketModel",
    "ModelCategory",
    "ShortRateModel",
    "Vasicek",
    "__version__",
    "get_model",
]
