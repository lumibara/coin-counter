"""
Main entry point for the Coin Counter ellipse detection pipeline.

This script orchestrates:
1. Noise estimation (sigma, spike density)
2. Edge denoising, then edge detection
3. Ellipse detection
4. Future: coin classification, total amount
5. Optional visualization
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
        "--visualize",
        default=True,
        help="Show and save pipeline visualizations",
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
    # image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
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


    # TODO:
    # Step 6: Total amount calculation

    # Step 7: Optional pipeline visualization
    if args.visualize:
        visualizer = PipelineVisualizer(
            original_img=cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
            denoised_img=cv2.cvtColor(denoised_for_edges, cv2.COLOR_BGR2RGB),
            edges=edges,
            ellipses=ellipses,
            image_name=image_path.stem,
            warped=coins,
        )
        visualizer.show()

    visualizer = CoinMatchVisualizer(coins=coins, image_name=image_path.stem)
    visualizer.show()

    logger.info("SUCCESS! Coin Counter Pipeline finished successfully!")
    logger.info("")


if __name__ == "__main__":
    main()
