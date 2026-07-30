# src/interest_rate_models/factory.py
"""Model factory: instantiate any model of the library by name.

Available names and per-model configuration:
https://interest-rate-models.readthedocs.io/en/latest/models/index.html
"""

from __future__ import annotations

from .full_curve.hjm import HJM
from .full_curve.lmm import LiborMarketModel
from .short_rate.cir import CIR
from .short_rate.g2pp import G2PP
from .short_rate.ho_lee import HoLee
from .short_rate.hull_white import HullWhite
from .short_rate.vasicek import Vasicek

_MODELS: dict[str, type] = {
    "vasicek": Vasicek,
    "cir": CIR,
    "cox-ingersoll-ross": CIR,
    "ho-lee": HoLee,
    "holee": HoLee,
    "hull-white": HullWhite,
    "hullwhite": HullWhite,
    "hw": HullWhite,
    "g2++": G2PP,
    "g2pp": G2PP,
    "hjm": HJM,
    "heath-jarrow-morton": HJM,
    "lmm": LiborMarketModel,
    "libor-market-model": LiborMarketModel,
    "bgm": LiborMarketModel,
}


def get_model(name: str, **kwargs):
    """Instantiate a model by (case-insensitive) name.

    Parameters
    ----------
    name : str
        Model name or alias: ``'vasicek'``, ``'cir'``
        (``'cox-ingersoll-ross'``), ``'ho-lee'`` (``'holee'``),
        ``'hull-white'`` (``'hullwhite'``, ``'hw'``), ``'g2++'``
        (``'g2pp'``), ``'hjm'`` (``'heath-jarrow-morton'``), ``'lmm'``
        (``'libor-market-model'``, ``'bgm'``).
    **kwargs
        Passed to the model constructor; see each model's documentation
        for its parameters.

    Returns
    -------
    ShortRateModel or CurveModel
        The instantiated model.

    Raises
    ------
    ValueError
        If the name is not recognized.
    """
    key = name.strip().lower()
    if key not in _MODELS:
        known = ", ".join(sorted(_MODELS))
        raise ValueError(f"unknown model {name!r}; known models: {known}")
    return _MODELS[key](**kwargs)
