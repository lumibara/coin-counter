"""
Image Preprocessor - General-purpose image filtering and enhancement module.

This class provides a clean, extensible pipeline for preprocessing images.

Current filters (applied in order):
1. Averaging blur
2. Bilateral filtering (edge-preserving noise reduction)
"""

import cv2
import numpy as np

from common.logger import log_phase_start, setup_logger

logger = setup_logger(__name__)


class ImagePreprocessor:
    def __init__(
        self,
        bilateral_diameter: int = 15,
        bilateral_sigma_color: float = 90.0,
        bilateral_sigma_space: float = 70.0,
        average_ksize: tuple[int] = (5, 5),
    ):
        """
        Initialize the image preprocessor.

        Args:
            bilateral_diameter: Diameter of each pixel neighborhood
            bilateral_sigma_color: Filter sigma in the color space
            bilateral_sigma_space: Filter sigma in the coordinate space
        """
        self._bilateral_diameter = bilateral_diameter
        self._bilateral_sigma_color = bilateral_sigma_color
        self._bilateral_sigma_space = bilateral_sigma_space

        self._average_ksize = average_ksize

    def _apply_bilateral_filter(self, image: np.ndarray) -> np.ndarray:
        """Apply bilateral filter (edge-preserving smoothing)."""
        logger.info("# Applying bilateral filter...")

        filtered = cv2.bilateralFilter(
            image,
            d=self._bilateral_diameter,
            sigmaColor=self._bilateral_sigma_color,
            sigmaSpace=self._bilateral_sigma_space,
        )

        logger.info(
            f"  Bilateral filter completed! (d={self._bilateral_diameter}, "
            f"sigma_color={self._bilateral_sigma_color}, "
            f"sigma_space={self._bilateral_sigma_space})"
        )
        logger.info("")

        return filtered

    def _apply_average_blur(self, image: np.ndarray) -> np.ndarray:
        """Apply averaging blur for noise reduction."""
        logger.info("# Applying average blur...")

        filtered = cv2.blur(
            image,
            ksize=self._average_ksize,
        )

        logger.info(f"  Average blur completed! (ksize={self._average_ksize})")
        logger.info("")

        return filtered

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Main preprocessing pipeline.
        Applies all filters sequentially.
        """
        log_phase_start(
            logger=logger,
            phase_name="Image Preprocessing",
            description="Applying a series of image filters for noise reduction.",
        )

        logger.info("Starting image preprocessing pipeline...")

        if image is None:
            logger.error("Input image cannot be None")
            raise ValueError("Input image cannot be None")

        processed = image.copy()

        # Filter pipeline
        processed = self._apply_average_blur(processed)
        processed = self._apply_bilateral_filter(processed)

        logger.info("SUCCESS! Image preprocessing pipeline completed successfully!")
        logger.info("")

        return processed
