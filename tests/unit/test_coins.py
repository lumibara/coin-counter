"""
Tests for the coin values.
"""

from common.coins import total_cents


def test_total_adds_the_denominations():
    assert total_cents(["2euro", "50cent", "1cent"]) == 251


def test_unclassified_coins_count_as_zero():
    assert total_cents(["1euro", None, None]) == 100


def test_no_coins_total_zero():
    assert total_cents([]) == 0
