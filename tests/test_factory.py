# tests/test_factory.py
import pytest

from src.interest_rate_models.factory import get_model
from src.interest_rate_models.short_rate.cir import CIR
from src.interest_rate_models.short_rate.vasicek import Vasicek


def test_vasicek_by_name():
    m = get_model("vasicek", kappa=0.5, theta=0.04, sigma=0.01)
    assert isinstance(m, Vasicek)


def test_cir_by_alias_and_case():
    m = get_model("Cox-Ingersoll-Ross", kappa=0.5, theta=0.04, sigma=0.1)
    assert isinstance(m, CIR)


def test_unknown_name_raises():
    with pytest.raises(ValueError, match="unknown model"):
        get_model("bdt")
