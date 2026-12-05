"""
Parquet schema of the coin labels and predictions.
One row per image, coins as parallel lists under `objects`.
An image with no coins has empty lists.

    image_id     int64
    file_name    string               image_1.jpg
    width        int32                px
    height       int32                px
    objects
      id         list<int64>
      bbox       list<float32[4]>     COCO [x, y, w, h], px
      area       list<float32>        px^2
      category   list<int64>          index into REFERENCE_ORDER

Inspired by Hugging Face's object detection guide:
https://huggingface.co/docs/datasets/object_detection
"""

import json

import pyarrow as pa

from common.paths import REFERENCE_ORDER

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
    metadata={"categories": json.dumps(REFERENCE_ORDER)},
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
            if not 0 <= category < len(REFERENCE_ORDER):
                raise ValueError(f"{name}: category {category} is out of range")
            
            x, y, w, h = bbox
            if w <= 0 or h <= 0:
                raise ValueError(f"{name}: box {bbox} has no area")
            if x < 0 or y < 0 or x + w > row["width"] or y + h > row["height"]:
                raise ValueError(f"{name}: box {bbox} lies outside the image")
            # float32 rounding can push area slightly above w * h
            if not 0 < area <= w * h * (1 + 1e-6):
                raise ValueError(f"{name}: area {area} does not fit box {bbox}")
