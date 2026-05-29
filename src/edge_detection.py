"""
Edge Detector - Robust Edge Extraction and Cleaning Module

This class provides a complete pipeline for extracting high-quality, 
reliable edges from images, optimized for subsequent ellipse detection.

It combines adaptive edge detection with strict geometric validation 
and noise reduction to produce clean contours even in challenging 
conditions (noise, partial arcs, broken edges).

Pipeline Steps:
    1. Adaptive Canny Edge Detection
       - Automatic threshold calculation using Otsu's method on Sobel gradient magnitude
    2. Per-Contour Validation
       - Minimum point count filter
       - Curvature coherence analysis (rejects zig-zag noise)
       - Line-likeness rejection via PCA eigenvalue ratio
       - Ellipse fitting quality check (area + ellipticity)
    3. Per-contour outlier Segment Pruning
       - Sliding window curvature voting
       - Removes locally noisy segments while preserving valid arcs

Output:
    List[np.ndarray]: each element is a cleaned contour
"""

from typing import Tuple, List, Optional

import cv2
import numpy as np

from common.logger import log_phase_start, setup_logger

logger = setup_logger(__name__)


class EdgeDetector:
    def __init__(
        self,
        canny_aperture_size: int = 7,
        min_edge_points: int = 150,
        curvature_coherence_thr: float = 0.85,
        line_pca_ratio_thr: float = 0.015,
        min_ellipse_area_thr: float = 6000.0,
        max_ellipticity_thr: float = 3.0,
        window_size: int = 25,
        min_fragment_len: int = 20,
        outlier_percentile: float = 10.0,
        votes_thr: int = 10,
    ):
        """
        Initialize the edge detector.

        Args:
            canny_aperture_size:          Sobel aperture size for Canny edge detector
            min_edge_points:              Minimum number of points an edge must have to be considered
            curvature_coherence_thr:      Minimum curvature coherence score required
                                            for an edge to be accepted as a potential ellipse arc
            line_pca_ratio_thr:           Minimum allowed PCA eigenvalue ratio (smallest / largest)
                                            below which an edge is considered too line-like
            min_ellipse_area_thr:         Minimum allowed area of the fitted ellipse (in pixels^2)
            max_ellipticity_thr:          Maximum allowed ellipse ellipticity

            # Pruning parameters (outlier segment removal)
            window_size:                  Size of the sliding window used for curvature-based pruning
            min_fragment_len:             Minimum number of points a pruned fragment must have
                                            to be kept. Smaller fragments are discarded
            outlier_percentile:           Percentile cutoff for statistical outliers in curvature
                                            coherence (applied to both tails)
            votes_thr:                    Maximum number of bad (outlier) votes a point can receive
                                            and still be considered valid
        """
        self._canny_aperture_size = canny_aperture_size
        self._min_edge_points = min_edge_points
        self._curvature_coherence_thr = curvature_coherence_thr
        self._line_pca_ratio_thr = line_pca_ratio_thr
        self._min_ellipse_area_thr = min_ellipse_area_thr
        self._max_ellipticity_thr = max_ellipticity_thr

        # Pruning parameters
        self._window_size = window_size
        self._min_fragment_len = min_fragment_len
        self._outlier_percentile = outlier_percentile
        self._votes_thr = votes_thr

    def _compute_canny_thresholds(self, gray: np.ndarray) -> tuple[int, int]:
        """
        Automatic Canny threshold estimation using Otsu's method on gradient magnitude.

        gx, gy = Sobel gradients
        upper = Otsu threshold on normalised gradient magnitude (scaled back to [0, max_grad])
        lower = upper / 2
        """
        logger.info("# Computing automatic Canny thresholds...")

        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=self._canny_aperture_size)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=self._canny_aperture_size)

        grad = cv2.magnitude(gx, gy)

        mag_u8 = cv2.normalize(grad, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        otsu_u8, _ = cv2.threshold(mag_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Scale the Otsu threshold back to the original gradient magnitude range
        scale = float(grad.max()) / 255.0
        upper = otsu_u8 * scale
        lower = upper / 2.0

        logger.info(f"  Auto Canny thresholds: lower={lower:.1f}, upper={upper:.1f}")
        logger.info("")

        return int(lower), int(upper)

    @staticmethod
    def _compute_curvature_coherence(
        edge_points: np.ndarray,
        segment_size: int = 10,
    ) -> float:
        """
        Compute geometric coherence of an edge.

        Measures how straight/smooth each segment is by the ratio:
            coherence = net displacement (chord) / total path length (arc)

        Range: [0, 1]

        0.0: Chaotic zig-zag, heavy noise, or broken edges
        1.0: Perfectly smooth arc or straight line
        """
        pts = edge_points.reshape(-1, 2).astype(float)
        N = len(pts)

        # Step 1: Evenly divide the edge into segments
        pad = (segment_size - N % segment_size) % segment_size
        if pad > 0:
            pts = np.pad(pts, ((0, pad), (0, 0)), mode="edge")

        segments = pts.reshape(-1, segment_size, 2)

        # Step 2: Calculate chord lengths
        net_vectors = segments[:, -1, :] - segments[:, 0, :]
        net_distances = np.linalg.norm(net_vectors, axis=1)

        # Step 3: Calculate Total edge length
        step_vectors = np.diff(segments, axis=1)
        step_lengths = np.linalg.norm(step_vectors, axis=2)
        total_path_lengths = step_lengths.sum(axis=1)

        # Step 4: Calculate coherence ratio (chord / arc)
        eps = 1e-6
        coherence_per_segment = np.divide(
            net_distances,
            total_path_lengths,
            out=np.full_like(net_distances, 1.0, dtype=float),
            where=total_path_lengths > eps,
        )
        coherence_per_segment = np.clip(coherence_per_segment, 0.0, 1.0)

        return float(coherence_per_segment.mean())

    @staticmethod
    def _compute_line_likeness_pca(edge_points: np.ndarray) -> float:
        """
        Compute line-likeness using PCA eigenvalue ratio.

        Returns the ratio: smallest_eigenvalue / largest_eigenvalue

        ~ 0.0:   Points are almost perfectly collinear
        > 0.015: Significant curvature
        """
        # Step 1: Compute covariance matrix of the points
        cov = np.cov(edge_points.T)

        # Step 2: Calculate eigenvalue ratio
        eigvals = np.linalg.eigvalsh(cov)
        ratio = eigvals[0] / (eigvals[1] + 1e-12)

        return float(ratio)

    @staticmethod
    def _compute_fitted_ellipse_area_and_ellipticity(
        edge_points: np.ndarray,
    ) -> Tuple[float, float]:
        """
        Fit an ellipse to the edge using cv2.fitEllipse and compute its area.
        """
        edge = edge_points.reshape(-1, 1, 2).astype(np.int32)

        try:
            ellipse_fit = cv2.fitEllipse(edge)
            major, minor = ellipse_fit[1]
            area = np.pi * (major / 2.0) * (minor / 2.0)
            ellipticity = max(major, minor) / min(major, minor)

            return float(area), float(ellipticity)

        except cv2.error:
            logger.error("cv2.fitEllipse couldn't fit an ellipse")
            return 0.0, 0.0
        except Exception as e:
            logger.error(f"Unexpected error during ellipse fit: {e}")
            return 0.0, 0.0

    def _validate_edge(self, edge_points: np.ndarray) -> bool:
        """
        Verify that a single edge produces a sound ellipse candidate.
        """
        # Step 1: Check if the number of points is sufficient
        if len(edge_points) < self._min_edge_points:
            return False

        # Step 2: Check curvature coherence (early rejection of noisy or zigzag edges)
        coherence = self._compute_curvature_coherence(edge_points)
        if coherence < self._curvature_coherence_thr:
            return False

        # Step 3: Check line-likeness
        line_likeness = self._compute_line_likeness_pca(edge_points)
        if line_likeness < self._line_pca_ratio_thr:
            return False

        # Step 4: Check if a sufficient ellipse can be fitted
        area, ellipticity = self._compute_fitted_ellipse_area_and_ellipticity(
            edge_points
        )
        if area < self._min_ellipse_area_thr:
            return False
        if ellipticity > self._max_ellipticity_thr:
            return False

        return True

    def _prune_outlier_segments(self, edge_points: np.ndarray) -> List[np.ndarray]:
        """
        Prune outlier segments using sliding-window curvature voting.

        Algorithm (bad-vote counting):
        1. Slides a window of fixed size over the edge.
        2. Computes curvature coherence for each window.
        3. Builds a statistical distribution of coherence scores.
        4. Counts how many outlier windows cover each point (bad votes).
        5. A point is considered valid if it has <= votes_thr bad votes.
        6. Extracts continuous valid fragments.

        Fallback: If everything is pruned, returns the original edge.
        """
        pts = edge_points.astype(np.float32).copy()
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

        # Step 3: Voting:
        #         count how many outlier windows cover each point
        point_votes = np.zeros(N, dtype=np.int32)

        for i, coh in enumerate(coherences):
            if coh <= lower or coh >= upper:
                point_votes[i : i + self._window_size] += 1

        # Step 4: Valid points = those with <= votes_thr bad votes
        valid_points = point_votes <= self._votes_thr

        # Step 5: Extract continuous valid fragments
        diff = np.diff(valid_points.astype(np.int32))
        split_indices = np.where(diff != 0)[0] + 1

        pt_chunks = np.split(pts, split_indices)
        mask_chunks = np.split(valid_points, split_indices)

        valid_fragments: List[np.ndarray] = []

        for chunk, mask in zip(pt_chunks, mask_chunks):
            if len(chunk) >= self._min_fragment_len and mask[0]:
                valid_fragments.append(chunk)

        # Fallback: if everything was pruned, return the original edge
        if not valid_fragments:
            return [pts] if N >= self._min_fragment_len else []

        return valid_fragments

    def _extract_edges(self, image: np.ndarray) -> List[np.ndarray]:
        """
        Extract edges using Canny and return full edges.
        """
        logger.info("[1/2] Starting edge extraction...")

        # Step 1: Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # Step 2: Canny parameter estimation + edge extraction
        lower_thr, upper_thr = self._compute_canny_thresholds(gray)
        edge_map = cv2.Canny(
            gray,
            lower_thr,
            upper_thr,
            apertureSize=self._canny_aperture_size,
            L2gradient=False,
        )
        contours, _ = cv2.findContours(edge_map, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

        extracted_edges: List[np.ndarray] = []
        for contour in contours:
            points = contour.reshape(-1, 2).astype(np.float32)
            if len(points) < self._min_edge_points:
                continue
            extracted_edges.append(points)

        logger.info(f"SUCCESS! Extracted {len(extracted_edges)} edges")
        logger.info("")
        logger.info("*" * 50)
        logger.info("")

        return extracted_edges

    def _validate_and_prune_edges(self, edges: List[np.ndarray]) -> List[dict]:
        """
        Perform full validation on every extracted edge and then prune outlier
        segments (those average curvature is a statistical outlier).
        """
        logger.info("[2/2] Starting edge validation and pruning...")

        valid_edges: List[dict] = []

        for edge in edges:
            # Step 1: Basic validation
            if not self._validate_edge(edge):
                continue

            # Step 2: Prune outlier segments
            clean_fragments = self._prune_outlier_segments(edge)
            valid_edges.extend(clean_fragments)

        logger.info("")
        logger.info(
            f"SUCCESS! Validation and pruning finished: {len(valid_edges)} valid edges"
        )
        logger.info("")

        return valid_edges

    def detect(self, image: Optional[np.ndarray] = None) -> List[np.ndarray]:
        """
        Main detection pipeline.
        """
        log_phase_start(
            logger=logger,
            phase_name="Edge Detection",
            description="Adaptive Canny extraction + Per-contour validation & outlier pruning",
        )

        if image is None:
            logger.error("Input image cannot be None")
            raise ValueError("Input image cannot be None")

        # Step 1: Edge extraction
        edges = self._extract_edges(image)

        # Step 2: Validate + Prune extracted edges
        edges = self._validate_and_prune_edges(edges)

        return edges
