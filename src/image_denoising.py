"""
Image Denoiser - Adaptive image denoising and enhancement module.

Estimates noise once from the input image, then applies a recipe
chosen by the caller:

    for_edges()        strong chain for Canny (median + bilateral + Gaussian)
    for_classifier()   light chain for matching (median + mild bilateral)

Noise estimates:
    * Gaussian noise level sigma (Donoho-Johnstone wavelet estimator on HH subband)
    * Spike noise density (local mean / standard deviation outlier analysis)
"""

import cv2
import numpy as np
import pywt

from common.logger import log_phase_start, setup_logger
from common.structures import Coin

logger = setup_logger(__name__)


class ImageDenoiser:
    def __init__(self, image: np.ndarray):
        self._img = image.copy()

        self._sigma, self._density = self._compute_adaptive_filter_params()  # type: ignore

    def _compute_adaptive_filter_params(self) -> tuple[float, float]:
        """
        Dynamically estimate Gaussian noise (sigma) and spike noise density.
        """
        logger.info("# Computing adaptive denoising parameters...")

        # Step 1: Convert to grayscale
        if len(self._img.shape) == 3:
            gray = cv2.cvtColor(self._img, cv2.COLOR_BGR2GRAY)
        else:
            gray = self._img.copy()

        # Step 2: Estimate Gaussian noise sigma (Donoho-Johnstone wavelet estimator)
        try:
            _, (_, _, cD) = pywt.dwt2(gray.astype(float), "db4")
            sigma = float(np.median(np.abs(cD)) / 0.6745)
        except Exception as e:
            logger.error(f"ERROR! Gaussian sigma estimation failed: {e}")
            sigma = 4.0

        # Step 3: Estimate spike noise density
        img_float = gray.astype(float)
        local_mean = cv2.blur(img_float, (5, 5))
        local_var = cv2.blur((img_float - local_mean) ** 2, (5, 5))
        # Box-filter rounding can leave tiny negative variances on flat patches
        local_std = np.sqrt(np.maximum(local_var, 0.0))

        spikes = np.abs(img_float - local_mean) > 3.0 * (local_std + 1e-6)
        density = float(spikes.mean())

        logger.info(f"  Gaussian sigma={sigma:.2f}, spike density={density:.2f}")
        logger.info("")

        return sigma, density

    @staticmethod
    def _apply_median_blur(
        image: np.ndarray, ksize: int, label: str | None = None
    ) -> np.ndarray:
        prefix = f"{label}: " if label else ""
        logger.info(f"# {prefix}Applying median blur...")

        filtered = cv2.medianBlur(
            image,
            ksize=ksize,
        )

        logger.info(f"  {prefix}Median blur completed! (ksize={ksize})")
        logger.info("")

        return filtered

    @staticmethod
    def _apply_bilateral_filter(
        image: np.ndarray,
        sigma_color: float,
        sigma_space: float,
        label: str | None = None,
    ) -> np.ndarray:
        prefix = f"{label}: " if label else ""
        logger.info(f"# {prefix}Applying bilateral filter...")

        filtered = cv2.bilateralFilter(
            image,
            d=-1,
            sigmaColor=sigma_color,
            sigmaSpace=sigma_space,
        )

        logger.info(
            f"  {prefix}Bilateral filter completed! ("
            f"sigma_color={sigma_color:.2f}, "
            f"sigma_space={sigma_space:.2f})"
        )
        logger.info("")

        return filtered

    @staticmethod
    def _apply_gaussian_blur(
        image: np.ndarray, ksize: int, label: str | None = None
    ) -> np.ndarray:
        prefix = f"{label}: " if label else ""
        logger.info(f"# {prefix}Applying Gaussian blur...")

        filtered = cv2.GaussianBlur(image, ksize=(ksize, ksize), sigmaX=0)

        logger.info(f"  {prefix}Gaussian blur completed! (ksize={ksize})")
        logger.info("")

        return filtered

    def for_edges(self) -> np.ndarray:
        """
        Strong denoise for edge detection.
        """
        log_phase_start(
            logger=logger,
            phase_name="Edge Detection (1/2): Image denoising stage",
            description="Applying a series of image filters for noise reduction.",
        )

        processed = self._img.copy()

        # Step 1: Median blur
        median_ksize = int(np.clip(2 * round(self._density * 30) + 1, 3, 9))
        if median_ksize % 2 == 0:
            median_ksize += 1
        processed = self._apply_median_blur(processed, ksize=median_ksize)

        # Step 2: Bilateral filter
        bilateral_sigma_color = float(np.clip(self._sigma * 3, 15, 120))  # type: ignore
        bilateral_sigma_space = float(np.clip(self._sigma * 2, 5, 30))  # type: ignore
        processed = self._apply_bilateral_filter(
            processed,
            sigma_color=bilateral_sigma_color,
            sigma_space=bilateral_sigma_space,
        )

        # Step 3: Gaussian blur
        if self._sigma < 5:  # type: ignore
            gaussian_ksize = 3
        elif self._sigma < 15:  # type: ignore
            gaussian_ksize = 5
        else:
            gaussian_ksize = 7
        processed = self._apply_gaussian_blur(processed, ksize=gaussian_ksize)

        logger.info("SUCCESS! Image denoising stage completed!")
        logger.info("")

        return processed

    def for_classifier(self, crop, label=""):
        """
        Light denoise for one classification crop.

        Median 3x3 (spikes) -> mild bilateral from the stored sigma.
        No Gaussian: the design must survive for phase correlation.
        """
        # Step 1: Median — fixed small kernel, spikes only
        processed = self._apply_median_blur(crop, ksize=3, label=label)

        # Step 2: Bilateral — mild map of sigma
        sigma_color = float(np.clip(self._sigma * 1.5, 10, 40))  # type: ignore
        sigma_space = float(np.clip(self._sigma, 3, 8))  # type: ignore
        processed = self._apply_bilateral_filter(
            processed,
            sigma_color=sigma_color,
            sigma_space=sigma_space,
            label=label,
        )

        logger.info("SUCCESS! Image denoising stage completed!")
        logger.info("")

        return processed

    def clean_crops(self, coins: list[Coin]) -> list[Coin]:
        """
        Light-denoise the crop of each coin, in place.

        Second of the three classification stages.
        """
        log_phase_start(
            logger=logger,
            phase_name="Coin Classification (2/3): Crop denoising",
            description="Light denoise of ellipse crops before matching.",
        )

        n = len(coins)
        logger.info(f"Denoising {n} crop(s) for classification...")
        logger.info("")

        for i, coin in enumerate(coins, start=1):
            h, w = coin.crop.shape[:2]
            label = f"Crop {i}/{n} ({w}x{h})"
            coin.crop = self.for_classifier(coin.crop, label=label)

        logger.info(f"SUCCESS! Denoised {n} crop(s) for classification.")
        logger.info("")
        return coins
