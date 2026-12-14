"""
Tests for turning pipeline coins into ImageRecords.
"""

import cv2
import numpy as np
import pytest

from common.structures import Coin, Ellipse
from evaluation.predictions import predict_image, to_image_record
from src.coin_classification import CoinClassifier, ellipse_box


@pytest.fixture(scope="module")
def classifier():
    """
    One classifier for every test, so the templates load once.
    """
    return CoinClassifier()


def coin(ellipse, name="1euro"):
    return Coin(ellipse=ellipse, crop=np.zeros((1, 1, 3), np.uint8), name=name)


def test_coin_inside_the_image_keeps_its_ellipse_box():
    ellipse = Ellipse(50.0, 60.0, 20.0, 10.0, 0.3)
    record = to_image_record("017.jpg", 200, 200, [coin(ellipse, "2cent")])
    boxed = record.coins[0]

    assert record.image_id == 17
    assert boxed.bbox == pytest.approx(ellipse_box(ellipse))
    assert boxed.area == pytest.approx(boxed.bbox.w * boxed.bbox.h)
    assert boxed.category == 1


def test_coin_across_the_edge_is_clipped():
    record = to_image_record("001.jpg", 200, 200, [coin(Ellipse(10.0, 190.0, 20.0, 20.0, 0.0))])

    assert record.coins[0].bbox == pytest.approx((0.0, 170.0, 30.0, 30.0))


def test_coin_ids_run_from_first_id():
    coins = [coin(Ellipse(50.0, 50.0, 10.0, 10.0, 0.0)), coin(Ellipse(150.0, 50.0, 10.0, 10.0, 0.0))]
    record = to_image_record("001.jpg", 200, 200, coins, first_id=7)

    assert [boxed.id for boxed in record.coins] == [7, 8]


def test_predict_image_reads_the_file_and_numbers_its_coins(tmp_path, classifier):
    """
    Two drawn disks give two coins, ids from first_id.
    """
    image = np.full((400, 600, 3), 230, np.uint8)
    for x in (150, 420):
        cv2.circle(image, (x, 200), 90, (40, 50, 140), -1)
    cv2.imwrite(str(tmp_path / "005.png"), image)

    record = predict_image(tmp_path / "005.png", classifier, first_id=3)

    assert (record.image_id, record.width, record.height) == (5, 600, 400)
    assert [boxed.id for boxed in record.coins] == [3, 4]


def test_unreadable_image_is_an_error(tmp_path, classifier):
    with pytest.raises(ValueError, match="cannot read"):
        predict_image(tmp_path / "001.png", classifier)
