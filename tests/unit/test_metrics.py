"""
Tests for matching predicted coins to labels and the metrics of a predictions file.
"""

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from common.coins import DENOMINATIONS
from common.structures import BoxedCoin, COCOBox, ImageRecord, Scores
from evaluation.metrics import evaluate, match_image
from evaluation.schema import SCHEMA, to_row


def boxed(name, x, y=0.0, size=20.0):
    """
    A coin of `size` px whose box starts at (x, y).
    """
    return BoxedCoin(
        id=1, bbox=COCOBox(x, y, size, size), area=size * size, category=DENOMINATIONS.index(name)
    )


def record(file_name, coins):
    return ImageRecord(image_id=int(file_name[:3]), file_name=file_name, width=200, height=200, coins=coins)


def write(path, *records):
    pq.write_table(pa.Table.from_pylist([to_row(item) for item in records], schema=SCHEMA), path)
    return path


def scores(tmp_path, labels, predictions):
    return evaluate(write(tmp_path / "labels.parquet", *labels), write(tmp_path / "predictions.parquet", *predictions))


def test_nearest_prediction_wins():
    label_coins = [boxed("1euro", 0.0)]
    pred_coins = [boxed("1euro", 3.0), boxed("1euro", 1.0)]

    assert match_image(label_coins, pred_coins) == [(0, 1)]


def test_duplicate_prediction_is_not_paired_twice():
    """
    Two predictions on one label coin: the nearer one pairs, the other stays extra.
    """
    label_coins = [boxed("1euro", 0.0), boxed("2euro", 100.0)]
    pred_coins = [boxed("1euro", 2.0), boxed("1euro", 1.0)]

    assert match_image(label_coins, pred_coins) == [(0, 1)]


def test_centres_more_than_half_a_radius_apart_do_not_match():
    """
    Radius 10 px: a 5 px shift matches, a 6 px shift does not.
    """
    assert match_image([boxed("1euro", 0.0)], [boxed("1euro", 5.0)]) == [(0, 0)]
    assert match_image([boxed("1euro", 0.0)], [boxed("1euro", 6.0)]) == []


def test_perfect_predictions_score_one(tmp_path):
    labels = [record("001.jpg", [boxed("1euro", 0.0), boxed("2cent", 50.0)])]
    metrics = scores(tmp_path, labels, labels)

    assert metrics.micro == Scores(1.0, 1.0, 1.0)
    assert metrics.localization == Scores(1.0, 1.0, 1.0)
    assert metrics.fully_correct_images_ratio == 1.0
    assert metrics.total_amount_mae == 0.0


def test_wrong_name_missed_and_extra_coins(tmp_path):
    """
    1euro right, 2cent named 1cent, 5cent missed, an extra 2euro.
    """
    labels = [record("001.jpg", [boxed("1euro", 0.0), boxed("2cent", 50.0), boxed("5cent", 100.0)])]
    predictions = [record("001.jpg", [boxed("1euro", 1.0), boxed("1cent", 50.0), boxed("2euro", 0.0, 100.0)])]
    metrics = scores(tmp_path, labels, predictions)

    # 2 of 3 coins found, whatever their names
    assert metrics.localization.precision == pytest.approx(2 / 3)
    assert metrics.localization.recall == pytest.approx(2 / 3)

    # 1 coin right out of 3 predictions and 3 labels
    assert metrics.micro.precision == pytest.approx(1 / 3)
    assert metrics.micro.recall == pytest.approx(1 / 3)
    # only 1euro scores, the other 7 classes score 0
    assert metrics.macro.precision == pytest.approx(1 / 8)
    assert metrics.per_class[DENOMINATIONS.index("1euro")] == Scores(1.0, 1.0, 1.0)

    counts = metrics.confusion_matrix
    assert counts[DENOMINATIONS.index("2cent")][DENOMINATIONS.index("1cent")] == 1
    assert counts[DENOMINATIONS.index("5cent")][-1] == 1
    assert counts[-1][DENOMINATIONS.index("2euro")] == 1

    assert metrics.fully_correct_images_ratio == 0.0
    # labels 107 cents, predictions 301 cents
    assert metrics.total_amount_mae == 194.0


def test_image_without_predictions_counts_its_coins_as_missed(tmp_path):
    metrics = scores(tmp_path, [record("001.jpg", [boxed("1euro", 0.0)])], [record("001.jpg", [])])

    assert metrics.localization == Scores(0.0, 0.0, 0.0)
    assert metrics.micro.recall == 0.0


def test_only_predicted_images_are_scored(tmp_path):
    labels = [record("001.jpg", [boxed("1euro", 0.0)]), record("002.jpg", [boxed("2euro", 0.0)])]
    metrics = scores(tmp_path, labels, [record("001.jpg", [boxed("1euro", 0.0)])])

    assert metrics.images == 1
    assert metrics.micro.recall == 1.0


def test_predicted_image_without_labels_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="has no labels"):
        scores(tmp_path, [record("001.jpg", [])], [record("002.jpg", [])])


def test_empty_predictions_file_scores_zero(tmp_path):
    metrics = scores(tmp_path, [record("001.jpg", [boxed("1euro", 0.0)])], [])

    assert metrics.images == 0
    assert metrics.micro == Scores(0.0, 0.0, 0.0)
    assert metrics.fully_correct_images_ratio == 0.0
    assert metrics.total_amount_mae == 0.0


def test_image_without_coins_on_both_sides_is_fully_correct(tmp_path):
    metrics = scores(tmp_path, [record("001.jpg", [])], [record("001.jpg", [])])

    assert metrics.fully_correct_images_ratio == 1.0
    assert metrics.total_amount_mae == 0.0


def test_predictions_on_an_image_without_coins_are_extra(tmp_path):
    metrics = scores(tmp_path, [record("001.jpg", [])], [record("001.jpg", [boxed("1euro", 0.0)])])

    assert metrics.localization == Scores(0.0, 0.0, 0.0)
    assert metrics.confusion_matrix[-1][DENOMINATIONS.index("1euro")] == 1
    assert metrics.fully_correct_images_ratio == 0.0


def test_image_scores_average_over_images(tmp_path):
    """
    001 is right. In 002 a 10cent is missed and a 10cent is extra elsewhere:
    the total is right, the image is not.
    """
    labels = [
        record("001.jpg", [boxed("1euro", 0.0)]),
        record("002.jpg", [boxed("10cent", 0.0)]),
        record("003.jpg", [boxed("2euro", 0.0)]),
    ]
    predictions = [
        record("001.jpg", [boxed("1euro", 0.0)]),
        record("002.jpg", [boxed("10cent", 100.0)]),
        record("003.jpg", [boxed("1euro", 0.0)]),
    ]
    metrics = scores(tmp_path, labels, predictions)

    assert metrics.fully_correct_images_ratio == pytest.approx(1 / 3)
    # errors 0, 0 and 100 cents
    assert metrics.total_amount_mae == pytest.approx(100 / 3)


def test_radius_is_half_the_shorter_box_side():
    """
    A 20x40 box has radius 10: a 5 px shift matches, a 6 px shift does not.
    """
    tall = BoxedCoin(id=1, bbox=COCOBox(0.0, 0.0, 20.0, 40.0), area=800.0, category=0)

    assert match_image([tall], [tall._replace(bbox=COCOBox(5.0, 0.0, 20.0, 40.0))]) == [(0, 0)]
    assert match_image([tall], [tall._replace(bbox=COCOBox(6.0, 0.0, 20.0, 40.0))]) == []
