"""
Parquet schema of the coin labels and predictions.
One row per image, coins as parallel lists under `objects`.
An image with no coins has empty lists.

    image_id     int64
    file_name    string               001.jpg
    width        int32                px
    height       int32                px
    objects
      id         list<int64>
      bbox       list<float32[4]>     COCO [x, y, w, h], px
      area       list<float32>        px^2
      category   list<int64>          index into DENOMINATIONS

Inspired by Hugging Face's object detection guide:
https://huggingface.co/docs/datasets/object_detection
"""

import json
from collections.abc import Iterator
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from common.coins import DENOMINATIONS
from common.structures import BoxedCoin, COCOBox, ImageRecord

OBJECTS = pa.struct(
    [
        pa.field("id", pa.list_(pa.int64()), nullable=False),
        pa.field("bbox", pa.list_(pa.list_(pa.float32(), 4)), nullable=False),
        pa.field("area", pa.list_(pa.float32()), nullable=False),
        pa.field("category", pa.list_(pa.int64()), nullable=False),
    ]
)

SCHEMA = pa.schema(
    [
        pa.field("image_id", pa.int64(), nullable=False),
        pa.field("file_name", pa.string(), nullable=False),
        pa.field("width", pa.int32(), nullable=False),
        pa.field("height", pa.int32(), nullable=False),
        pa.field("objects", OBJECTS, nullable=False),
    ],
    metadata={"categories": json.dumps(DENOMINATIONS)},
)


def validate(table: pa.Table) -> None:
    """
    Raise ValueError if the table does not follow SCHEMA.
    """
    if not table.schema.equals(SCHEMA, check_metadata=False):
        raise ValueError(f"Schema mismatch.\nExpected:\n{SCHEMA}\nGot:\n{table.schema}")

    ids, names = set(), set()
    for row in table.to_pylist():
        name = row["file_name"]
        if row["image_id"] in ids:
            raise ValueError(f"Duplicate image_id {row['image_id']} ({name})")
        if name in names:
            raise ValueError(f"Duplicate file_name {name}")
        ids.add(row["image_id"])
        names.add(name)

        objects = row["objects"]
        n = len(objects["id"])
        if any(len(objects[key]) != n for key in ("bbox", "area", "category")):
            raise ValueError(f"{name}: lists under objects differ in length")

        for bbox, area, category in zip(objects["bbox"], objects["area"], objects["category"]):
            if not 0 <= category < len(DENOMINATIONS):
                raise ValueError(f"{name}: category {category} is out of range")
            
            x, y, w, h = bbox
            if w <= 0 or h <= 0:
                raise ValueError(f"{name}: box {bbox} has no area")
            # float32 rounding can push a clipped edge slightly past the image
            if x < 0 or y < 0 or x + w > row["width"] + 1e-3 or y + h > row["height"] + 1e-3:
                raise ValueError(f"{name}: box {bbox} lies outside the image")
            # float32 rounding can push area slightly above w * h
            if not 0 < area <= w * h * (1 + 1e-6):
                raise ValueError(f"{name}: area {area} does not fit box {bbox}")


def from_row(row: dict) -> ImageRecord:
    """
    Parse one table row into an ImageRecord, one BoxedCoin per coin.
    """
    objects = row["objects"]
    coins = [
        BoxedCoin(id=coin_id, bbox=COCOBox(*bbox), area=area, category=category)
        for coin_id, bbox, area, category in zip(
            objects["id"], objects["bbox"], objects["area"], objects["category"]
        )
    ]
    return ImageRecord(
        image_id=row["image_id"],
        file_name=row["file_name"],
        width=row["width"],
        height=row["height"],
        coins=coins,
    )


def to_row(record: ImageRecord) -> dict:
    """
    Serialise one ImageRecord into a table row, coins split into parallel lists.
    """
    return {
        "image_id": record.image_id,
        "file_name": record.file_name,
        "width": record.width,
        "height": record.height,
        "objects": {
            "id": [coin.id for coin in record.coins],
            "bbox": [list(coin.bbox) for coin in record.coins],
            "area": [coin.area for coin in record.coins],
            "category": [coin.category for coin in record.coins],
        },
    }


def read_images(path: Path) -> list[ImageRecord]:
    """
    Read a labels or predictions parquet file, validate it, one ImageRecord per row.
    """
    table = pq.read_table(path)
    validate(table)
    return [from_row(row) for row in table.to_pylist()]


def iter_images(path: Path, batch_size: int = 1000) -> Iterator[ImageRecord]:
    """
    Read a labels or predictions parquet file one ImageRecord at a time.
    Each batch is validated as it is read.
    """
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size):
        table = pa.Table.from_batches([batch])
        validate(table)
        for row in table.to_pylist():
            yield from_row(row)
