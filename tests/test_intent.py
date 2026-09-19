"""
Tests for intent extraction.

Only the deterministic parts are covered; the LLM call itself is not exercised.
"""

import pytest

from autonomous_hdb_deepagents.agent.intent import _normalise_price


# A local 30B model returned 900 for "$900k". The query then asked for flats
# under nine hundred dollars, matched nothing, and the agent answered "No flats
# found matching your criteria" -- a silent wrong answer rather than an error.
@pytest.mark.parametrize("value,expected", [
    (900, 900_000),             # the actual failure
    (600, 600_000),
    (1.2, 1_200_000),
    (900_000, 900_000),         # already in dollars, left alone
    (700_000, 700_000),
    ("900k", 900_000),
    ("$500k", 500_000),
    ("1.2m", 1_200_000),
    ("600,000", 600_000),
    (None, None),
    (0, None),
    (-5, None),
    ("abc", None),
])
def test_normalise_price(value, expected):
    assert _normalise_price(value) == expected


def test_plausible_prices_are_never_rescaled():
    """Anything at or above the floor is already in dollars."""
    for price in (10_000, 250_000, 1_500_000):
        assert _normalise_price(price) == price
