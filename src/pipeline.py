"""
The full coin pipeline on one image: denoising, edges, ellipses, classification.

    result = run_pipeline(image)
    result.coins    one dict per coin, in image coordinates

Each coin is one dict, built up stage by stage:

    ellipse        Ellipse in the image, see common/structures.py
    crop           the denoised patch the coin was classified from
    name, score    the denomination and its match score
    names, scores, best_angles, image (the warp), map, hist_*    how it was decided
"""

from dataclasses import dataclass

import numpy as np

from common.structures import Ellipse
from src.coin_classification import CoinClassifier, extract_crops
from src.edge_detection import EdgeDetector
from src.ellipse_detection import EllipseDetector
from src.image_denoising import ImageDenoiser


@dataclass
class PipelineResult:
    denoised: np.ndarray  # image denoised for edge detection
    edges: list[np.ndarray]  # cleaned contours
    ellipses: list[Ellipse]  # every detected ellipse
    coins: list[dict]  # one per ellipse inside the image


def run_pipeline(
    image: np.ndarray, classifier: CoinClassifier | None = None
) -> PipelineResult:
    """
    Detect and classify the coins of one BGR image.

    Pass a classifier to reuse its loaded templates across images.
    """
    classifier = classifier or CoinClassifier()

    # Step 1: Estimate noise parameters (sigma, spike density) once;
    #         Then denoise for edge detection
    denoiser = ImageDenoiser(image)
    denoised = denoiser.for_edges()

    # Step 2: Edges, then ellipses
    edges = EdgeDetector().detect(denoised)
    ellipses = EllipseDetector().detect(edges)

    # Step 3: One record per ellipse inside the image: the ellipse and its crop;
    #         Then denoise each crop lightly
    coins = extract_crops(image, ellipses)
    coins = denoiser.clean_crops(coins)

    # Step 4: Classify coins
    coins = classifier.classify(coins)

    return PipelineResult(
        denoised=denoised, edges=edges, ellipses=ellipses, coins=coins
    )
