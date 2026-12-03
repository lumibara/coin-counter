"""
Main entry point for the Coin Counter ellipse detection pipeline.

This script orchestrates:
1. Noise estimation (sigma, spike density)
2. Edge denoising, then edge detection
3. Ellipse detection
4. Coin classification
5. Total amount, in euros
6. Optional figures, with --visualization and --matches
"""

import argparse
from pathlib import Path

import cv2

from common.logger import log_phase_start, setup_logger
from common.visualization import PipelineVisualizer, CoinMatchVisualizer
from src.edge_detection import EdgeDetector
from src.ellipse_detection import EllipseDetector
from src.coin_classification import CoinClassifier, extract_crops
from src.image_denoising import ImageDenoiser

logger = setup_logger(__name__)

# Cents per coin name. "none" is an unclassified coin.
_CENTS = {
    "none": 0,
    "1cent": 1,
    "2cent": 2,
    "5cent": 5,
    "10cent": 10,
    "20cent": 20,
    "50cent": 50,
    "1euro": 100,
    "2euro": 200,
}


def total_cents(coins):
    """
    Sum of classified coins, in cents. An unclassified coin is "none".
    """
    cents = 0
    for coin in coins:
        name = coin.get("name") if isinstance(coin, dict) else None
        cents += _CENTS.get(name or "none", 0)
    return cents


def main():
    parser = argparse.ArgumentParser(
        description="Coin Detection, Classification, and Counting Pipeline"
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to the input image (jpg, png, etc.)",
    )
    parser.add_argument(
        "--visualization",
        action="store_true",
        help="Save outputs/<stem>_visualization.png",
    )
    parser.add_argument(
        "--matches",
        action="store_true",
        help="Save outputs/<stem>_matches.png",
    )
    args = parser.parse_args()

    log_phase_start(
        logger=logger,
        phase_name="Coin Counter Pipeline",
        description="Starting full pipeline for image coin counting.",
    )

    logger.info(f"# Starting pipeline with image: {args.image}")

    # Step 1: Load image
    image_path = Path(args.image)
    if not image_path.exists():
        logger.error(f"ERROR! Image file not found: {image_path}")
        raise FileNotFoundError(f"Image file not found: {image_path}")

    image = cv2.imread(image_path)
    if image is None:
        logger.error(f"ERROR! Failed to load image (cv2.imread returned None): {image_path}")
        raise ValueError(f"Could not read image: {image_path}")

    logger.info(f"  Image loaded: {image_path.name}")
    logger.info("")

    # Step 2: Estimate noise parameters (sigma, spike density)
    denoiser = ImageDenoiser(image)

    # Step 3: Denoise for edges, then detect edges
    edge_detector = EdgeDetector()
    denoised_for_edges = denoiser.for_edges()
    edges = edge_detector.detect(denoised_for_edges)

    # Step 4: Ellipse detection
    ellipse_detector = EllipseDetector()
    ellipses = ellipse_detector.detect(edges)

    # Step 5: Crop each ellipse, denoise the crops, then classify
    classifier = CoinClassifier()
    crops_default, local_ellipses = extract_crops(image, ellipses)
    crops_denoised = denoiser.clean_crops(crops_default)
    coins = classifier.classify(crops_denoised, local_ellipses)


    # Step 6: Total amount
    cents = total_cents(coins)
    logger.info(f"# Total amount: {cents // 100}.{cents % 100:02d} euro")
    logger.info("")

    # Step 7: Optional figures
    if args.visualization:
        visualizer = PipelineVisualizer(
            original_img=image,
            denoised_img=denoised_for_edges,
            edges=edges,
            ellipses=ellipses,
            image_name=image_path.stem,
            warped=coins,
        )
        visualizer.show()

    if args.matches:
        visualizer = CoinMatchVisualizer(coins=coins, image_name=image_path.stem)
        visualizer.show()

    logger.info("SUCCESS! Coin Counter Pipeline finished successfully!")
    logger.info("")


if __name__ == "__main__":
    main()
