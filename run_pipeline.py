#!/usr/bin/env python3
"""
Main entry point for the Coin Counter ellipse detection pipeline.

This script orchestrates the full pipeline:
1. Image Preprocessing (filtering)
2. Ellipse detection
3. Future: Coin classification, etc.
"""

import argparse
from pathlib import Path

import numpy as np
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


    # === DRAW FILTERED EDGES (only the validated ones) ===
    debug_img = filtered_image.copy()
    if len(debug_img.shape) == 2:
        debug_img = cv2.cvtColor(debug_img, cv2.COLOR_GRAY2BGR)

    # Draw white filtered edges
    for edge in edges:
        if len(edge) > 0:
            cv2.polylines(
                debug_img,
                [edge.astype(np.int32)],
                isClosed=False,
                color=(255, 255, 255),      # white
                thickness=1,
                lineType=cv2.LINE_AA,
            )

    # Draw detected ellipses in red
    for params, _ in ellipses:              # ← unpack pair (params, contour)
        xc, yc, a, b, theta = params        # skimage format: (xc, yc, a, b, theta)

        center = (int(round(xc)), int(round(yc)))
        # cv2.ellipse expects FULL axis lengths → multiply semi-axes by 2
        axes = (int(round(a)), int(round(b)))
        angle_deg = float(np.rad2deg(theta))

        cv2.ellipse(
            debug_img,
            center=center,
            axes=axes,
            angle=angle_deg,
            startAngle=0,
            endAngle=360,
            color=(0, 0, 255),      # bright red (BGR)
            thickness=2,
            lineType=cv2.LINE_AA,
        )

    cv2.imwrite("debug_filtered_edges.png", debug_img)

    # TODO:
    # Step 5: Coin classification
    # Step 6: Total amount calculation

    logger.info("SUCCESS! Coin Counter Pipeline finished successfully!")


if __name__ == "__main__":
    main()
