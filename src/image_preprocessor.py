"""
Image Preprocessor - Adaptive image denoising and enhancement module.

This class implements a robust, content-aware preprocessing pipeline
optimized for images containing both Gaussian noise and spike noise.

The pipeline is fully automatic: filter parameters are estimated dynamically
from the input image content using statistical methods (wavelet analysis + local
outlier detection).

Current filters (applied sequentially):
    1. Adaptive parameter estimation
        * Gaussian noise level sigma (Donoho-Johnstone wavelet estimator on HH subband)
        * Spike noise density (local mean / standard deviation outlier analysis)
    2. Median blur:        removes spike noise (kernel size adapted to spike density)
    3. Bilateral filter:   reduces Gaussian noise while strongly preserving edges
    4. Gaussian blur:      final gentle smoothing
"""

import cv2
import numpy as np
import pywt

from common.logger import log_phase_start, setup_logger

logger = setup_logger(__name__)


class ImagePreprocessor:
    def __init__(self):
        pass

    def _compute_adaptive_filter_params(self, image: np.ndarray) -> None:
        """
        Dynamically estimate Gaussian noise (sigma) and spike noise density,
        then compute optimal filter parameters for median + bilateral filtering.

        This method sets the following internal parameters:
            self._median_ksize
            self._bilateral_sigma_color
            self._bilateral_sigma_space
            self._gaussian_ksize
        """
        logger.info("# Computing adaptive denoising parameters...")

        # Step 1: Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # Step 2: Estimate Gaussian noise sigma (Donoho-Johnstone wavelet estimator)
        try:
            _, (_, _, cD) = pywt.dwt2(gray.astype(float), "db4")
            sigma = float(np.median(np.abs(cD)) / 0.6745)
        except Exception as e:
            logger.error(f"Gaussian sigma estimation failed: {e}")
            sigma = 4.0

        self._bilateral_sigma_color = float(np.clip(sigma * 3, 15, 120))
        self._bilateral_sigma_space = float(np.clip(sigma * 2, 5, 30))

        if sigma < 5:
            self._gaussian_ksize = 3
        elif sigma < 15:
            self._gaussian_ksize = 5
        else:
            self._gaussian_ksize = 7

        # Step 3: Estimate spike noise density
        img_float = gray.astype(float)
        local_mean = cv2.blur(img_float, (5, 5))
        local_std = cv2.blur((img_float - local_mean) ** 2, (5, 5)) ** 0.5

        spikes = np.abs(img_float - local_mean) > 3.0 * (local_std + 1e-6)
        density = float(spikes.mean())
        ksize = int(np.clip(2 * round(density * 30) + 1, 3, 9))
        if ksize % 2 == 0:
            ksize += 1

        self._median_ksize = ksize

        logger.info(
            f"  * Estimated parameters: Gaussian sigma={sigma:.2f}, spike density={density:.2f}"
        )
        logger.info(f"  * Filter parameters: Median:     ksize={self._median_ksize}")
        logger.info(
            f"                       Bbilateral: sigmaColor={self._bilateral_sigma_color:.2f}"
        )
        logger.info(
            f"                                   sigmaSpace={self._bilateral_sigma_space:.2f}"
        )
        logger.info("")

    def _apply_median_blur(self, image: np.ndarray) -> np.ndarray:
        logger.info("# Applying median blur...")

        filtered = cv2.medianBlur(
            image,
            ksize=self._median_ksize,
        )

        logger.info(f"  Median blur completed! (ksize={self._median_ksize})")
        logger.info("")

        return filtered

    def _apply_bilateral_filter(self, image: np.ndarray) -> np.ndarray:
        logger.info("# Applying bilateral filter...")

        filtered = cv2.bilateralFilter(
            image,
            d=-1,
            sigmaColor=self._bilateral_sigma_color,
            sigmaSpace=self._bilateral_sigma_space,
        )

        logger.info(
            f"  Bilateral filter completed! ("
            f"sigma_color={self._bilateral_sigma_color:.2f}, "
            f"sigma_space={self._bilateral_sigma_space:.2f})"
        )
        logger.info("")

        return filtered

    def _apply_gaussian_blur(self, image: np.ndarray) -> np.ndarray:
        logger.info("# Applying Gaussian blur...")

        filtered = cv2.GaussianBlur(
            image, ksize=(self._gaussian_ksize, self._gaussian_ksize), sigmaX=0
        )

        logger.info(f"  Gaussian blur completed! (ksize={self._gaussian_ksize})")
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

        # Step 1: Compute filter parameters
        self._compute_adaptive_filter_params(processed)

        # Step 2: Apply filters sequentially
        processed = self._apply_median_blur(processed)
        processed = self._apply_bilateral_filter(processed)
        processed = self._apply_gaussian_blur(processed)

        logger.info("SUCCESS! Image preprocessing pipeline completed successfully!")
        logger.info("")

        return processed
