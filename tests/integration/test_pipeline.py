"""
Tests for the full pipeline.
"""

import cv2
import numpy as np

from common.paths import get_reference_path
from src.coin_classification import CoinClassifier, extract_crops
from src.edge_detection import EdgeDetector
from src.ellipse_detection import EllipseDetector
from src.image_denoising import ImageDenoiser


def run_pipeline(image, classifier):
    """
    Run detection through classification on one image.
    """
    denoiser = ImageDenoiser(image)
    edges = EdgeDetector().detect(denoiser.for_edges())
    ellipses = EllipseDetector().detect(edges)
    crops, local_ellipses = extract_crops(image, ellipses)
    coins = classifier.classify(denoiser.clean_crops(crops), local_ellipses)
    return ellipses, coins


def test_two_disks_become_two_ellipses():
    """
    Two separate disks give two ellipses, close to the drawn circles.
    """
    image = np.full((500, 700, 3), 230, np.uint8)
    drawn = [((180, 250), 90), ((500, 250), 80)]
    for (x, y), radius in drawn:
        cv2.circle(image, (x, y), radius, (40, 50, 140), -1)

    ellipses, _ = run_pipeline(image, CoinClassifier())

    assert len(ellipses) == 2
    for (x, y), radius in drawn:
        xc, yc, semi_major, semi_minor, _ = min(
            ellipses, key=lambda ellipse: (ellipse[0] - x) ** 2 + (ellipse[1] - y) ** 2
        )
        assert abs(xc - x) < 3 and abs(yc - y) < 3
        assert abs(semi_major - radius) < 3 and abs(semi_minor - radius) < 3


def test_blank_image_finds_no_coins():
    """
    A white image gives no ellipse and no coin.
    """
    image = np.full((200, 200, 3), 255, np.uint8)
    ellipses, coins = run_pipeline(image, CoinClassifier())

    assert ellipses == []
    assert coins == []


def test_reference_photo_keeps_its_name():
    """
    A reference photo gives one coin, named like the file.
    """
    classifier = CoinClassifier()
    names = ["1cent", "2cent", "5cent", "10cent", "20cent", "50cent", "1euro", "2euro"]

    for name in names:
        image = cv2.imread(str(get_reference_path(name)))
        ellipses, coins = run_pipeline(image, classifier)

        assert len(ellipses) == 1
        assert len(coins) == 1
        assert coins[0]["name"] == name
