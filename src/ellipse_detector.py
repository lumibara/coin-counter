"""
Ellipse Detector - Robust multi-ellipse detection module.

This class implements a complete pipeline specifically designed
to detect one or multiple ellipses.

Pipeline steps:
    1. Edge extraction (Canny + full contour extraction)
    2. Per-contour validation + pruning:
       - Minimum point count
       - Curvature coherence check
       - Line-likeness rejection (PCA)
       - Minimum fitted ellipse area check
       - Outlier segment pruning via sliding-window voting
    3. Multi-ellipse detection using iterative RANSAC (with inlier removal)

The detector returns a list of detected ellipses in the format provided by
skimage.measure.EllipseModel.params: (xc, yc, a, b, theta).
"""

from typing import List, Optional

import cv2
import numpy as np
import random
from skimage.measure import EllipseModel

from common.logger import log_phase_start, setup_logger

logger = setup_logger(__name__)


class EllipseDetector:
    def __init__(
        self,
        canny_aperture_size: int = 7,
        min_contour_points: int = 150,
        curvature_coherence_thr: float = 0.85,
        line_pca_ratio_thr: float = 0.035,
        min_ellipse_area_thr: float = 6000.0,
        window_size: int = 25,
        min_fragment_len: int = 20,
        outlier_percentile: float = 5.0,
        max_ellipses: int = 20,
        max_ransac_trials: int = 80,
        ellipse_residual_threshold: float = 10.0,
        min_contours_per_ellipse: int = 1
    ):
        """
        Initialize the ellipse detector.

        Args:
            canny_aperture_size:          Sobel aperture size for Canny edge detector
            min_contour_points:           Minimum number of points a contour must have
                                            to be considered
            curvature_coherence_thr:      Minimum curvature coherence score required
                                            for a contour to be accepted as a potential ellipse arc
            line_pca_ratio_thr:           Minimum allowed PCA eigenvalue ratio (smallest / largest)
                                            below which a contour is considered too line-like
            min_ellipse_area_thr:         Minimum allowed area of the fitted ellipse (in pixels^2)

            # Pruning parameters (outlier segment removal)
            window_size:                  Size of the sliding window used for curvature-based pruning
            min_fragment_len:             Minimum number of points a pruned fragment must have
                                            to be kept. Smaller fragments are discarded
            outlier_percentile:           Percentile cutoff for statistical outliers in curvature
                                            coherence (applied to both tails)

            # Ellipse fit RANSAC parameters
            max_ellipses:                 Maximum number of ellipses to detect in one image
            max_ransac_trials:            Number of RANSAC trials per ellipse
            ellipse_residual_threshold:   Maximum allowed residual (distance) for a point to be
                                            considered an inlier of an ellipse
            min_contours_per_ellipse:     Minimum number of contours that must support an ellipse
                                            before it is accepted
        """
        self._canny_aperture_size = canny_aperture_size
        self._min_contour_points = min_contour_points
        self._curvature_coherence_thr = curvature_coherence_thr
        self._line_pca_ratio_thr = line_pca_ratio_thr
        self._min_ellipse_area_thr = min_ellipse_area_thr

        # Pruning parameters
        self._window_size = window_size
        self._min_fragment_len = min_fragment_len
        self._outlier_percentile = outlier_percentile

        # Ellipse detection parameters
        self._max_ellipses = max_ellipses
        self._max_ransac_trials = max_ransac_trials
        self._ellipse_residual_threshold = ellipse_residual_threshold
        self._min_contours_per_ellipse = min_contours_per_ellipse

    @staticmethod
    def _compute_canny_thresholds(gray: np.ndarray) -> tuple[int, int]:
        """
        Automatic Canny threshold estimation using the 10% strongest edges heuristic.

        gx, gy = Sobel gradients
        upper = 90th percentile of gradient magnitude
        lower = upper / 2
        """
        logger.info("# Computing automatic Canny thresholds using Sobel gradient...")

        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)

        grad = cv2.magnitude(gx, gy)

        upper = float(np.percentile(grad, 90))
        lower = upper / 2.0

        logger.info(f"  Auto Canny thresholds: lower={lower:.1f}, upper={upper:.1f}")
        logger.info("")

        return int(lower), int(upper)

    def _extract_edges(self, image: np.ndarray) -> List[np.ndarray]:
        """
        Extract edges using Canny and return full contours.
        """
        logger.info("[1/3] Starting edge extraction...")

        # Step 1: Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # Step 2: Cunny parameter estimation + Edge extraction
        lower_thr, upper_thr = self._compute_canny_thresholds(gray)
        edge_map = cv2.Canny(
            gray, lower_thr, upper_thr, apertureSize=self._canny_aperture_size
        )
        contours, _ = cv2.findContours(edge_map, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

        extracted_edges: List[np.ndarray] = []
        for contour in contours:
            points = contour.reshape(-1, 2).astype(np.float32)
            if len(points) < self._min_contour_points:
                continue
            extracted_edges.append(points)

        logger.info(f"SUCCESS! Extracted {len(extracted_edges)} contours")
        logger.info("")
        logger.info("*" * 50)
        logger.info("")

        return extracted_edges

    @staticmethod
    def _compute_curvature_coherence(
        contour_points: np.ndarray,
        segment_size: int = 10,
    ) -> float:
        """
        Compute geometric coherence of a contour.

        Measures how straight/smooth each segment is by the ratio:
            coherence = net displacement (chord) / total path length (arc)

        Range: [0, 1]

        0.0: Chaotic zig-zag, heavy noise, or broken edges
        1.0: Perfectly smooth arc or straight line
        """
        pts = contour_points.reshape(-1, 2).astype(float)
        N = len(pts)

        # Step 1: Evenly divide the contour into segments
        pad = (segment_size - N % segment_size) % segment_size
        if pad > 0:
            pts = np.pad(pts, ((0, pad), (0, 0)), mode="edge")

        segments = pts.reshape(-1, segment_size, 2)

        # Step 2: Calculate chord lengths
        net_vectors = segments[:, -1, :] - segments[:, 0, :]
        net_distances = np.linalg.norm(net_vectors, axis=1)

        # Step 3: Calculate Total contour length
        step_vectors = np.diff(segments, axis=1)
        step_lengths = np.linalg.norm(step_vectors, axis=2)
        total_path_lengths = step_lengths.sum(axis=1)

        # Step 4: Calculate coherence ratio (chord / arc)
        eps = 1e-6
        coherence_per_segment = np.divide(
            net_distances,
            total_path_lengths,
            out=np.full_like(net_distances, 1.0, dtype=float),
            where=total_path_lengths > eps
        )
        coherence_per_segment = np.clip(coherence_per_segment, 0.0, 1.0)

        return float(coherence_per_segment.mean())

    @staticmethod
    def _compute_line_likeness_pca(contour_points: np.ndarray) -> float:
        """
        Compute line-likeness using PCA eigenvalue ratio.

        Returns the ratio: smallest_eigenvalue / largest_eigenvalue

        ~ 0.0:   Points are almost perfectly collinear
        > 0.035: Significant curvature
        """
        # Step 1: Compute covariance matrix of the points
        cov = np.cov(contour_points.T)

        # Step 2: Calculate eigenvalue ratio
        eigvals = np.linalg.eigvalsh(cov)
        ratio = eigvals[0] / (eigvals[1] + 1e-12)

        return float(ratio)

    @staticmethod
    def _compute_fitted_ellipse_area(contour_points: np.ndarray) -> float:
        """
        Fit an ellipse to the contour using cv2.fitEllipse and compute its area.
        """
        contour_int = contour_points.reshape(-1, 1, 2).astype(np.int32)

        try:
            ellipse_fit = cv2.fitEllipse(contour_int)
            major, minor = ellipse_fit[1]
            area = np.pi * (major / 2.0) * (minor / 2.0)
        except cv2.error:
            logger.error("cv2.fitEllipse couldn't fit an ellipse")
            return 0.0
        except Exception as e:
            logger.error(f"Unexpected error during ellipse area computation: {e}")
            return 0.0

        return float(area)

    def _validate_edge(self, contour_points: np.ndarray) -> bool:
        """
        Verify that a single contour (edge) produces a sound ellipse candidate.
        """
        # Step 1: Check if the number of points is sufficient
        if len(contour_points) < self._min_contour_points:
            return False

        # Step 2: Check curvature coherence (early rejection of noisy or zigzag contours)
        coherence = self._compute_curvature_coherence(contour_points)
        if coherence < self._curvature_coherence_thr:
            return False

        # Step 3: Check line likeness
        line_likeness = self._compute_line_likeness_pca(contour_points)
        if line_likeness < self._line_pca_ratio_thr:
            return False

        # Step 4: Check if a sufficient ellipse can be fitted
        area = self._compute_fitted_ellipse_area(contour_points)
        if area < self._min_ellipse_area_thr:
            return False

        return True

    def _prune_outlier_segments(
        self,
        contour_points: np.ndarray,
    ) -> List[np.ndarray]:
        """
        Prune outlier segments using sliding-window curvature voting.

        This method:
        1. Slides a window of fixed size over the contour.
        2. Computes curvature coherence for each window.
        3. Builds a statistical distribution of coherence scores.
        4. Votes on each point: a point is "valid" if it belongs to at least one
           non-outlier window.
        5. Extracts continuous valid fragments.
        """
        pts = contour_points.astype(np.float32).copy()
        N = len(pts)

        # Step 1: Build coherence distribution using sliding windows
        coherences = []
        num_windows = N - self._window_size + 1

        for i in range(num_windows):
            segment = pts[i : i + self._window_size]
            coh = self._compute_curvature_coherence(
                segment, segment_size=self._window_size
            )
            coherences.append(coh)

        coherences = np.array(coherences)

        # Step 2: Set statistical thresholds (two-tailed)
        lower = np.percentile(coherences, self._outlier_percentile)
        upper = np.percentile(coherences, 100 - self._outlier_percentile)

        # Step 3: Perform point-wise voting:
        point_votes = np.zeros(N, dtype=bool)

        for i, coh in enumerate(coherences):
            if lower <= coh <= upper:
                point_votes[i : i + self._window_size] = True

        # Step 4: Extract continuous valid fragments
        diff = np.diff(point_votes.astype(np.int32))
        split_indices = np.where(diff != 0)[0] + 1

        pt_chunks = np.split(pts, split_indices)
        mask_chunks = np.split(point_votes, split_indices)

        valid_fragments: List[np.ndarray] = []

        for chunk, mask in zip(pt_chunks, mask_chunks):
            if len(chunk) >= self._min_fragment_len and mask[0]:
                valid_fragments.append(chunk)

        # Fallback: if everything was pruned, return the original contour
        if not valid_fragments:
            return [pts] if N >= self._min_fragment_len else []

        return valid_fragments

    def _validate_and_prune_edges(self, edges: List[np.ndarray]) -> List[dict]:
        """
        Perform full validation on every extracted edge and then prune outlier
        segments (those average curvature is a statistical outlier).
        """
        logger.info("[2/3] Starting edge validation and pruning...")

        valid_edges: List[dict] = []

        for edge in edges:
            # Step 1: Basic validation
            if not self._validate_edge(edge):
                continue

            # Step 2: Prune outlier segments
            clean_fragments = self._prune_outlier_segments(edge)
            valid_edges.extend(clean_fragments)

        logger.info(
            f"SUCCESS! Validation and pruning finished: {len(valid_edges)} valid edgges"
        )
        logger.info("")
        logger.info("*" * 50)
        logger.info("")

        return valid_edges

    def _detect_multiple_ellipses(
        self,
        contours: List[np.ndarray],
    ) -> List[tuple]:
        """
        Detect multiple ellipses using a RANSAC-style iterative approach.

        The algorithm works as follows:
          1. Iteratively select a seed contour and hypothesize an ellipse.
          2. If the seed is too small, combine it with a random sibling contour.
          3. Count inlier contours (those where ≥70% of points fit the ellipse).
          4. Refine the best model using all inliers.
          5. Remove inlier contours and repeat until no more ellipses can be found.
        """
        logger.info("[3/3] Starting multiple ellipse detection (RANSAC)...")

        # Safety check: ignore tiny contours (less than 5 points)
        active_contours = [c.reshape(-1, 2) for c in contours if len(c) >= 5]

        detected_ellipses = []

        for _ in range(self._max_ellipses):
            num_contours = len(active_contours)
            if num_contours < self._min_contours_per_ellipse:
                break

            best_model = None
            best_inlier_indices = []

            # RANSAC loop
            for _ in range(self._max_ransac_trials):
                if num_contours == 0:
                    break

                # Step 1: Pick a seed contour
                seed_idx = random.randrange(num_contours)
                seed_contour = active_contours[seed_idx]

                # Step 2: Fit hypothesis model
                model = EllipseModel()
                if not model.estimate(seed_contour):
                    continue

                # Step 3: Count inliers across all active contours
                current_inlier_indices = []
                for idx, pts in enumerate(active_contours):
                    residuals = model.residuals(pts)
                    if np.mean(residuals < self._ellipse_residual_threshold) > 0.70:
                        current_inlier_indices.append(idx)

                # Step 4: Keep best hypothesis
                if len(current_inlier_indices) > len(best_inlier_indices):
                    best_inlier_indices = current_inlier_indices
                    best_model = model

            # Accept only strong hypotheses
            if best_model is None or len(best_inlier_indices) < self._min_contours_per_ellipse:
                break

            # Refine using all inlier points
            all_inlier_pts = np.vstack([active_contours[i] for i in best_inlier_indices])
            best_model.estimate(all_inlier_pts)

            detected_ellipses.append(best_model.params)

            # Remove used contours
            active_contours = [
                c for idx, c in enumerate(active_contours) if idx not in best_inlier_indices
            ]

        logger.info(f"SUCCESS! Detected {len(detected_ellipses)} ellipses")
        logger.info("")

        return detected_ellipses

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

        # Step 2: Validate + Prune extracted edges
        edges = self._validate_and_prune_edges(edges)

        # Step 3: Fit ellipses
        ellipses = self._detect_multiple_ellipses(edges)

        return ellipses
