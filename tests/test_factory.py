# tests/test_factory.py
import pytest

from src.interest_rate_models.factory import get_model
from src.interest_rate_models.full_curve.hjm import HJM
from src.interest_rate_models.full_curve.lmm import LiborMarketModel
from src.interest_rate_models.short_rate.cir import CIR
from src.interest_rate_models.short_rate.g2pp import G2PP
from src.interest_rate_models.short_rate.ho_lee import HoLee
from src.interest_rate_models.short_rate.hull_white import HullWhite
from src.interest_rate_models.short_rate.vasicek import Vasicek


def test_vasicek_by_name():
    m = get_model("vasicek", kappa=0.5, theta=0.04, sigma=0.01)
    assert isinstance(m, Vasicek)


def test_cir_by_alias_and_case():
    m = get_model("Cox-Ingersoll-Ross", kappa=0.5, theta=0.04, sigma=0.1)
    assert isinstance(m, CIR)


def test_no_arbitrage_models_by_name(market_curve):
    assert isinstance(get_model("ho-lee", curve=market_curve, sigma=0.01), HoLee)
    assert isinstance(
        get_model("hw", curve=market_curve, a=0.1, sigma=0.01), HullWhite
    )
    assert isinstance(
        get_model(
            "g2++", curve=market_curve, a=0.5, b=0.05, sigma=0.008, eta=0.006, rho=-0.7
        ),
        G2PP,
    )


def test_full_curve_models_by_name(market_curve):
    assert isinstance(
        get_model("hjm", curve=market_curve, vols=0.01, T_max=2.0, n_steps=20), HJM
    )
    assert isinstance(
        get_model("bgm", curve=market_curve, tenor=0.5, n_periods=4, vol=0.2),
        LiborMarketModel,
    )


def test_unknown_name_raises():
    with pytest.raises(ValueError, match="unknown model"):
        get_model("bdt")
