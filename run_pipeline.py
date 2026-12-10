"""
Count the coins in one image.

Runs src/pipeline.py (denoising, edge detection, ellipse detection,
coin classification), logs the total amount in euros, and optionally
saves figures with --visualization and --matches.
"""

import argparse
from pathlib import Path

import cv2

from common.coins import total_cents
from common.logger import log_phase_start, setup_logger
from common.visualization import CoinMatchVisualizer, PipelineVisualizer
from src.pipeline import run_pipeline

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
        logger.error(
            f"ERROR! Failed to load image (cv2.imread returned None): {image_path}"
        )
        raise ValueError(f"Could not read image: {image_path}")

    logger.info(f"  Image loaded: {image_path.name}")
    logger.info("")

    # Step 2: Denoise, detect edges and ellipses, classify each coin
    result = run_pipeline(image)

    # Step 3: Total amount
    cents = total_cents([coin["name"] for coin in result.coins])
    logger.info(f"# Total amount: {cents // 100}.{cents % 100:02d} euro")
    logger.info("")

    # Step 4: Optional figures
    if args.visualization:
        visualizer = PipelineVisualizer(
            original_img=image,
            denoised_img=result.denoised,
            edges=result.edges,
            ellipses=result.ellipses,
            image_name=image_path.stem,
            warped=result.coins,
        )
        visualizer.show()

    if args.matches:
        visualizer = CoinMatchVisualizer(coins=result.coins, image_name=image_path.stem)
        visualizer.show()

    logger.info("SUCCESS! Coin Counter Pipeline finished successfully!")
    logger.info("")


if __name__ == "__main__":
    main()
