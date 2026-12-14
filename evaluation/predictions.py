"""
Pipeline coins as ImageRecords, the layout of the labels.

    to_image_record    one image's classified coins
    predict_image      the pipeline on one image file
"""

from pathlib import Path

import cv2

from common.coins import DENOMINATIONS
from common.structures import BoxedCoin, COCOBox, Coin, ImageRecord
from src.coin_classification import CoinClassifier, ellipse_box
from src.pipeline import run_pipeline


def _clip_box(box: COCOBox, width: int, height: int) -> COCOBox:
    """
    The box clipped to the image.
    """
    x0, y0 = max(0.0, box.x), max(0.0, box.y)
    return COCOBox(
        x0, y0, min(width, box.x + box.w) - x0, min(height, box.y + box.h) - y0
    )


def to_image_record(
    file_name: str, width: int, height: int, coins: list[Coin], first_id: int = 1
) -> ImageRecord:
    """
    One image's coins. image_id is the number in the file name,
    017.jpg -> 17. Coin ids run from first_id.
    """
    boxed = []
    for coin in coins:
        assert coin.name is not None  # classify names every coin
        box = _clip_box(ellipse_box(coin.ellipse), width, height)
        boxed.append(
            BoxedCoin(
                id=first_id + len(boxed),
                bbox=box,
                area=box.w * box.h,
                category=DENOMINATIONS.index(coin.name),
            )
        )
    return ImageRecord(
        image_id=int(Path(file_name).stem),
        file_name=file_name,
        width=width,
        height=height,
        coins=boxed,
    )


def predict_image(
    path: Path, classifier: CoinClassifier, first_id: int = 1
) -> ImageRecord:
    """
    Run the pipeline on one image file. Coin ids run from first_id.
    """
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"cannot read {path.name}")
    height, width = image.shape[:2]
    coins = run_pipeline(image, classifier).coins
    return to_image_record(path.name, width, height, coins, first_id)
