"""
Ellipse Detector - Robust ellipse detection for low-SNR images.

Pipeline steps:
1. Compute adaptive Canny thresholds using Sobel gradient magnitude
3. Extract edges with cv2.Canny + findContours (RETR_LIST, CHAIN_APPROX_NONE)
5. For every extracted contour:
    a) Fit ellipse using cv2.fitEllipse
    b) Validate:
        - Minimum number of points
        - Major and minor axis lengths
        - Ellipticity (axis ratio)
        - Contour-to-ellipse overlap ratio (IoU) using exact analytic projection
6. Return list of filtered valid edges

Based on the method from:
Heet al., "A Robust Real-Time Ellipse Detection Method for Robot Applications",
Drones 2023, 7, 209.
https://doi.org/10.3390/drones7030209
"""

from typing import Tuple, List, Optional

import cv2
import numpy as np

from common.logger import log_phase_start, setup_logger

logger = setup_logger(__name__)


class EllipseDetector:
    def __init__(
        self,
        canny_aperture_size: int = 3,
        min_contour_points: int = 10,
        major_axis_thr: float = 50.0,
        minor_axis_thr: float = 50.0,
        ellipticity_thr: float = 2.0,
        point_distance_thr: float = 5.0,
        edge_ellipse_overlap_thr: float = 0.7,
    ):
        """
        Initialize the ellipse detector.

        Args:
            canny_aperture_size:   Sobel aperture size for Canny edge detector (3, 5 or 7)
            min_contour_points:    Minimum number of points a contour must have
                                   to be considered (early noise filter from the paper)
            major_axis_thr:        Minimum allowed major axis length (pixels)
                                   Reject smaller ellipses
            minor_axis_thr:        Minimum allowed minor axis length (pixels)
                                   Reject very thin ellipses
            ellipticity_thr:       Maximum allowed ellipticity = major/minor
                                   (values > 1.0; higher = more elongated)
            point_distance_thr:    Maximum Euclidean distance (pixels) for a contour
                                   point to be considered "on" the fitted ellipse
                                   (used in _compute_contour_overlap_ratio)
            edge_ellipse_overlap_thr: Minimum required overlap ratio (C_contour)
                                      between contour points and the fitted ellipse
                                      (range [0.0, 1.0])
        """
        self._canny_aperture_size = canny_aperture_size
        self._min_contour_points = min_contour_points

        # Validation thresholds
        self._major_axis_thr = major_axis_thr
        self._minor_axis_thr = minor_axis_thr
        self._ellipticity_thr = ellipticity_thr
        self._point_distance_thr = point_distance_thr
        self._edge_ellipse_overlap_thr = edge_ellipse_overlap_thr

    @staticmethod
    def _compute_canny_thresholds(gray: np.ndarray) -> tuple[int, int]:
        """
        Automatic Canny threshold estimation using the 10% strongest edges heuristic.

        gx, gy = Sobel gradients
        upper = 90th percentile of gradient magnitude
        lower = upper / 2
        """
        logger.info("  Computing automatic Canny thresholds using Sobel gradient...")

        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)

        grad = cv2.magnitude(gx, gy)

        upper = float(np.percentile(grad, 90))
        lower = upper / 2.0

        logger.info(f"  Auto Canny thresholds: lower={lower:.1f}, upper={upper:.1f}")
        return int(lower), int(upper)

    def _extract_edges(self, image: np.ndarray) -> List[np.ndarray]:
        """
        Extract edges using Canny and return full contours.
        """
        logger.info("Starting edge extraction...")

        # Step 1: Convert to grayscale
        if len(image.shape) == 3:
            grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            grayscale = image.copy()

        # Step 2: Cunny parameter estimation + Edge extraction
        lower_thr, upper_thr = self._compute_canny_thresholds(grayscale)
        edge_map = cv2.Canny(
            grayscale, lower_thr, upper_thr, apertureSize=self._canny_aperture_size
        )
        contours, _ = cv2.findContours(edge_map, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

        extracted_edges: List[np.ndarray] = []
        for contour in contours:
            points = contour.reshape(-1, 2).astype(np.float32)
            if len(points) < self._min_contour_points:
                continue
            extracted_edges.append(points)

        total_points = sum(len(edge) for edge in extracted_edges)
        logger.info(
            f"SUCCESS! Extracted {len(extracted_edges)} contours "
            f"with {total_points:,} points total"
        )
        logger.info("")

        return extracted_edges

    def _compute_contour_overlap_ratio(
        self, ellipse: Tuple, contour_points: np.ndarray
    ) -> float:
        """
        Compute the IoU ratio between a contour and the fitted ellipse.

        For each point in the contour, checks if it has a close pair on the ellipse
        (Newton-Raphson algorithm).

        Lies within [0, 1]
        """
        if len(contour_points) == 0:
            return 0.0

        cx, cy = ellipse[0]
        major, minor = ellipse[1]
        theta = ellipse[2]

        # Precompute rotation matrix elements
        cos_theta = np.cos(theta)
        sin_theta = np.sin(theta)

        # Step 1: Translate all points to ellipse center
        dx = contour_points[:, 0] - cx
        dy = contour_points[:, 1] - cy

        # 2. Rotate to align with ellipse axes
        x_rot = dx * cos_theta + dy * sin_theta
        y_rot = -dx * sin_theta + dy * cos_theta

        # Semi-axes
        a = major / 2.0
        b = minor / 2.0

        # 3. Newton-Raphson solver for the closest point parameter t
        t = np.max([a * np.abs(x_rot) - a**2, b * np.abs(y_rot) - b**2], axis=0)

        for _ in range(5):
            a2_t = a**2 + t
            b2_t = b**2 + t

            # Safeguard against division by zero
            a2_t = np.where(a2_t == 0, 1e-12, a2_t)
            b2_t = np.where(b2_t == 0, 1e-12, b2_t)

            f = (a * x_rot / a2_t) ** 2 + (b * y_rot / b2_t) ** 2 - 1.0
            df = -2.0 * ((a * x_rot) ** 2 / (a2_t**3) + (b * y_rot) ** 2 / (b2_t**3))
            df = np.where(df == 0, 1e-12, df)

            t -= f / df

        x_rot_closest = (a**2 * x_rot) / (a**2 + t)
        y_rot_closest = (b**2 * y_rot) / (b**2 + t)

        # Step 4: Rotate back and translate to original image space
        dx_closest = x_rot_closest * cos_theta - y_rot_closest * sin_theta
        dy_closest = x_rot_closest * sin_theta + y_rot_closest * cos_theta

        x_closest = cx + dx_closest
        y_closest = cy + dy_closest

        # Step 5: Euclidean distance to original contour points
        dists = np.sqrt(
            (contour_points[:, 0] - x_closest) ** 2
            + (contour_points[:, 1] - y_closest) ** 2
        )

        # Step 6: Calculate IoU
        close_points = np.sum(dists < self._point_distance_thr)
        ratio = close_points / len(contour_points)

        return float(ratio)

    def _validate_edge(self, contour_points: np.ndarray) -> bool:
        """
        Verify that a single contour (edge) produces a sound ellipse candidate.
        """
        # Step 1: Check if the number of points is sufficient
        if len(contour_points) < self._min_contour_points:
            return False

        # Step 2: Fit the ellipse
        contour = contour_points.reshape(-1, 1, 2).astype(np.int32)
        try:
            ellipse = cv2.fitEllipse(contour)
        except cv2.error as e:
            logger.error(f"cv2.fitEllipse failed: {e}")
            return False
        except Exception as e:
            logger.error(f"Unexpected error during cv2.fitEllipse: {e}")
            return False

        major, minor = ellipse[1]

        # Step 3: Verify main semi-axis, minor semi-axis and ellipticity (major/minor)
        if major < self._major_axis_thr or minor < self._minor_axis_thr:
            return False

        ellipticity = major / minor
        if ellipticity > self._ellipticity_thr:
            return False

        # Step 4: Verify IoU of the contour and the fitted ellipse is sufficient
        iou = self._compute_contour_overlap_ratio(ellipse, contour_points)
        if iou < self._edge_ellipse_overlap_thr:
            return False

        return True

    def _filter_edges(self, edges: List[np.ndarray]) -> List[dict]:
        """
        Launch full edge validation for all edges.
        """
        logger.info("Starting edge validation on all edges...")

        valid_edges: List[dict] = []

        for edge in edges:
            if self._validate_edge(edge):
                valid_edges.append(edge)

        logger.info(f"SUCCESS! Validation finished: {len(valid_edges)} valid edgges")
        logger.info("")

        return valid_edges

    def run(self, image: Optional[np.ndarray] = None) -> List[dict]:
        """
        Main detection pipeline.
        """
        log_phase_start(
            logger=logger,
            phase_name="Ellipse Detection",
            description="Canny edge extraction",
        )

        if image is None:
            logger.error("Input image cannot be None")
            raise ValueError("Input image cannot be None")

        # Step 1: Edge extraction
        edges = self._extract_edges(image)

        # Step 2: Filter extracted edges
        filtered_edges = self._filter_edges(edges)

        # TODO

        return []
