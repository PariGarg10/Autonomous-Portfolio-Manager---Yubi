import numpy as np
import pytest

from apms.clients import mandate_for_profile
from apms.universe import DEFAULT_UNIVERSE, ReferenceData

PRICES = np.linspace(50.0, 150.0, len(DEFAULT_UNIVERSE))


@pytest.fixture
def ref():
    return ReferenceData(DEFAULT_UNIVERSE)


@pytest.fixture
def prices():
    return PRICES.copy()


def holdings(ref, weights: dict[str, float], nav: float = 1_000_000.0, prices=PRICES):
    """Build (units, cash) for a target weight map; the remainder is cash."""
    units = np.zeros(ref.n)
    for t, w in weights.items():
        units[ref.index[t]] = w * nav / prices[ref.index[t]]
    cash = nav * (1 - sum(weights.values()))
    return units, cash


@pytest.fixture
def balanced():
    return mandate_for_profile("T1", 3)


@pytest.fixture
def conservative():
    return mandate_for_profile("T0", 1)
