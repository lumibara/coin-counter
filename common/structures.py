"""
Data structures shared by the pipeline stages.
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
    b: float  # semi-minor theta
    theta: float  # angle, radians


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
    region_fracs: tuple[float, float, float]  # inner disk radius, rim start and end, fractions of the radius
    names: list[str]  # templates tested
    scores: list[float]  # score per template, at its refined angle
    angle_scores: list[list[float]]  # score per template over the angle grid
    best_angles: list[float]  # refined angle per template, degrees
    aligned_refs: list[np.ndarray]  # magnitude map times each template at its refined angle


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
