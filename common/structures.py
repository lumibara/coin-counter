"""
Data structures shared by the pipeline stages and the evaluation.

Pipeline, in memory: run_pipeline() returns one Coin per detected coin

    Coin
    ├── ellipse        Ellipse
    ├── crop           image patch
    ├── name           denomination
    └── descriptors    CoinDescriptors, read by the figures only

Files, labels and predictions: one ImageRecord per parquet row

    ImageRecord
    ├── image_id, file_name, width, height
    └── coins          list of BoxedCoin
                       ├── id, area, category
                       └── bbox    COCOBox

A Coin becomes a BoxedCoin through ellipse_box(coin.ellipse), which gives its COCOBox.
evaluation/schema.py converts ImageRecord to and from parquet rows.

Evaluation: evaluate() in evaluation/metrics.py returns one Metrics per predictions file

    Metrics
    ├── images, fully_correct_images_ratio, total_amount_mae
    ├── confusion_matrix
    └── localization, micro, macro    Scores, per_class    list of Scores
                                      └── precision, recall, f1
"""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np


class Ellipse(NamedTuple):
    """
    Ellipse in image pixels.
    """

    xc: float  # centre, x
    yc: float  # centre, y
    a: float  # semi-major axis
    b: float  # semi-minor axis
    theta: float  # angle, radians


class COCOBox(NamedTuple):
    """
    Bounding box in COCO layout.
    """

    x: float  # top-left edge, x
    y: float  # top-left edge, y
    w: float  # width
    h: float  # height

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.w / 2, self.y + self.h / 2


@dataclass
class CoinDescriptors:
    """
    Descriptors the classifier used and produced for one coin.
    Required for the figures only.
    """

    warped: np.ndarray  # coin crop warped to a circle, BGR
    magnitude: np.ndarray  # gradient magnitude map of the warp, in [0, 1]
    hist_inner: np.ndarray  # HSV histograms of the inner disk, (3, bins)
    hist_outer: np.ndarray  # HSV histograms of the rim annulus, (3, bins)
    region_fracs: tuple[
        float, float, float
    ]  # inner disk radius, rim start and end, fractions of the radius
    names: list[str]  # templates tested
    scores: list[float]  # score per template, at its refined angle
    angle_scores: list[list[float]]  # score per template over the angle grid
    best_angles: list[float]  # refined angle per template, degrees
    aligned_refs: list[
        np.ndarray
    ]  # magnitude map times each template at its refined angle


@dataclass
class Coin:
    """
    One coin found in the image.

    The stages fill its fields in order:
        1. extract_crops    ellipse in the image, crop around it
        2. clean_crops      crop, replaced by the denoised patch
        3. classify         name (the denomination); descriptors (required for the figures only)
    """

    ellipse: Ellipse
    crop: np.ndarray  # note: other ellipses zeroed
    name: str | None = None
    descriptors: CoinDescriptors | None = None


class BoxedCoin(NamedTuple):
    """
    One coin of a label or prediction row.
    """

    id: int
    bbox: COCOBox
    area: float  # px^2
    category: int  # index into DENOMINATIONS


@dataclass
class ImageRecord:
    """
    One row of annotations.parquet or predictions.parquet.
    """

    image_id: int
    file_name: str
    width: int  # px
    height: int  # px
    coins: list[BoxedCoin]


@dataclass
class Scores:
    """
    Precision, recall and F1.
    """

    precision: float
    recall: float
    f1: float


@dataclass
class Metrics:
    """
    Metrics of a predictions file against the labels.
    localization, micro, macro and per_class all come from confusion_matrix.
    """

    images: int  # predicted images

    # rows: label classes in DENOMINATIONS order + a row for extra predictions
    # columns: predicted classes in DENOMINATIONS order + a column for missed labels
    confusion_matrix: np.ndarray
    localization: Scores  # localization-only metrics
    micro: Scores  # micro metrics
    macro: Scores  # macro metrics
    per_class: list[Scores]  # per-class metrics
    fully_correct_images_ratio: (
        float  # share of images with every coin found and named right
    )
    total_amount_mae: float
