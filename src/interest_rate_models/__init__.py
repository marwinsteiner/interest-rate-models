"""interest-rate-models: classic interest rate models in Python."""

try:
    from ._version import __version__
except ImportError:
    from importlib.metadata import version

    __version__ = version("interest-rate-models")

from .base import CurveModel, ModelCategory, ShortRateModel
from .termstructure import DiscountCurve

__all__ = [
    "CurveModel",
    "DiscountCurve",
    "ModelCategory",
    "ShortRateModel",
    "__version__",
]
