"""
Tests for the full pipeline.
"""

import cv2
import numpy as np
import pytest

from common.coins import DENOMINATIONS
from common.paths import get_reference_path
from src.coin_classification import CoinClassifier
from src.pipeline import run_pipeline


@pytest.fixture(scope="module")
def classifier():
    """
    One classifier for every test, so the templates load once.
    """
    return CoinClassifier()


def two_disks():
    """
    Light background with two separate dark disks, and the disks drawn.
    """
    image = np.full((500, 700, 3), 230, np.uint8)
    drawn = [((180, 250), 90), ((500, 250), 80)]
    for (x, y), radius in drawn:
        cv2.circle(image, (x, y), radius, (40, 50, 140), -1)
    return image, drawn


def nearest(items, x, y, center):
    """
    The item whose center, as given by `center`, is closest to (x, y).
    """
    return min(
        items, key=lambda item: np.hypot(center(item)[0] - x, center(item)[1] - y)
    )


def test_two_disks_become_two_ellipses(classifier):
    """
    Two separate disks give two ellipses, close to the drawn circles.
    """
    image, drawn = two_disks()
    result = run_pipeline(image, classifier)

    assert len(result.ellipses) == 2
    for (x, y), radius in drawn:
        xc, yc, semi_major, semi_minor, _ = nearest(
            result.ellipses, x, y, lambda e: e[:2]
        )
        assert abs(xc - x) < 3 and abs(yc - y) < 3
        assert abs(semi_major - radius) < 3 and abs(semi_minor - radius) < 3


def test_each_coin_carries_its_ellipse_and_crop(classifier):
    """
    Every coin keeps its ellipse in image coordinates, and its crop covers the drawn disk.
    """
    image, drawn = two_disks()
    result = run_pipeline(image, classifier)

    assert len(result.coins) == 2
    assert [coin["ellipse"] for coin in result.coins] == result.ellipses
    for (x, y), radius in drawn:
        coin = nearest(result.coins, x, y, lambda c: c["ellipse"][:2])
        height, width = coin["crop"].shape[:2]
        assert abs(width - 2 * radius) < 6 and abs(height - 2 * radius) < 6


def test_blank_image_finds_no_coins(classifier):
    """
    A white image gives no ellipse and no coin.
    """
    image = np.full((200, 200, 3), 255, np.uint8)
    result = run_pipeline(image, classifier)

    assert result.ellipses == []
    assert result.coins == []


@pytest.mark.parametrize("name", DENOMINATIONS)
def test_reference_image_keeps_its_name(classifier, name):
    """
    A reference image gives one coin, named like the file.
    """
    image = cv2.imread(str(get_reference_path(name)))
    if image is None:
        raise FileNotFoundError(f"Cannot read {get_reference_path(name)}")
    result = run_pipeline(image, classifier)

    assert len(result.ellipses) == 1
    assert len(result.coins) == 1
    assert result.coins[0]["name"] == name
