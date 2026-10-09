#!/usr/bin/env python3
"""
Main entry point for the Coin Counter ellipse detection pipeline.

This script orchestrates the full pipeline:
1. Image Preprocessing (filtering)
2. Edge detection
3. Ellipse detection
3. Future: Coin classification, etc.
"""

import argparse
from pathlib import Path

import cv2

from common.logger import setup_logger, log_phase_start
from src.image_preprocessor import ImagePreprocessor
from src.edge_detection import EdgeDetector
from src.ellipse_detection import EllipseDetector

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
    args = parser.parse_args()

    log_phase_start(
        logger=logger,
        phase_name="Coin Counter Pipeline",
        description="Starting full pipeline for image coin counting.",
    )

    logger.info(f"Starting pipeline with image: {args.image}")

    # Step 1: Load image
    image_path = Path(args.image)
    if not image_path.exists():
        logger.error(f"Image file not found: {image_path}")
        raise FileNotFoundError(f"Image file not found: {image_path}")

    image = cv2.imread(image_path)
    if image is None:
        logger.error(f"Failed to load image (cv2.imread returned None): {image_path}")
        raise ValueError(f"Could not read image: {image_path}")

    logger.info("")
    logger.info(f"SUCCESS! Image loaded successfully: {image_path.name}")
    logger.info("")

    # Step 2: Image Preprocessing
    preprocessor = ImagePreprocessor()
    filtered_image = preprocessor.preprocess(image)

    #Step 3: Edge Detection
    edge_detector = EdgeDetector()
    edges = edge_detector.detect(filtered_image)

    # Step 4: Ellipse detection
    ellipse_detector = EllipseDetector()
    ellipses = ellipse_detector.detect(edges)

    # TODO:
    # Step 5: Coin classification
    # Step 6: Total amount calculation

    logger.info("SUCCESS! Coin Counter Pipeline finished successfully!")


if __name__ == "__main__":
    main()
