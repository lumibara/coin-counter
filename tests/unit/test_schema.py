"""
Tests for the schema of the labels and predictions, and the row conversions.
"""

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from common.paths import get_annotations_path
from common.structures import BoxedCoin, COCOBox, ImageRecord
from evaluation.schema import (
    SCHEMA,
    from_row,
    to_row,
    validate,
)


def image(category=0, bbox=COCOBox(10.0, 20.0, 30.0, 40.0)):
    """
    One image of 100x100 with one coin.
    """
    coin = BoxedCoin(id=1, bbox=bbox, area=bbox.w * bbox.h, category=category)
    return ImageRecord(image_id=1, file_name="001.jpg", width=100, height=100, coins=[coin])


def table(*images):
    return pa.Table.from_pylist([to_row(item) for item in images], schema=SCHEMA)


def test_committed_annotations_are_valid():
    """
    validate raises ValueError on any broken rule, which fails the test.
    """
    validate(pq.read_table(get_annotations_path()))


def test_rows_survive_the_round_trip():
    """
    Every committed row comes back unchanged through from_row and to_row.
    """
    for row in pq.read_table(get_annotations_path()).to_pylist():
        assert to_row(from_row(row)) == row


def test_image_without_coins_has_empty_lists():
    empty = ImageRecord(image_id=2, file_name="002.jpg", width=100, height=100, coins=[])
    row = to_row(empty)

    assert all(values == [] for values in row["objects"].values())
    assert from_row(row) == empty
    validate(table(empty))


def test_category_out_of_range_fails():
    with pytest.raises(ValueError, match="out of range"):
        validate(table(image(-1)))


def test_box_past_the_image_edge_fails():
    with pytest.raises(ValueError, match="outside the image"):
        validate(table(image(bbox=COCOBox(80.0, 60.0, 30.0, 40.0))))
