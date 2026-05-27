"""
Ellipse Detector - Robust ellipse detection from pre-extracted edges module.

This class implements a complete pipeline specifically designed
to detect one or multiple ellipses.

This class takes a list of contours and performs:
    1. Selection of the longest contours
    2. Initial ellipse fitting
    3. Overlap-based contour merging
    4. Area-based small-ellipse merging
    5. Final ellipse re-fitting on merged groups

Returns list of detected ellipses in skimage EllipseModel format:
    (xc, yc, a, b, theta) — center, semi-major, semi-minor, rotation angle (radians)
"""

from collections import defaultdict
from typing import List, Tuple

import cv2
import numpy as np
from skimage.measure import EllipseModel

from common.logger import log_phase_start, setup_logger

logger = setup_logger(__name__)


class EllipseDetector:
    def __init__(
        self,
        fraction: float = 0.3,
        ellipse_overlap_thr: float = 0.5,
        area_ratio_thr: float = 0.5,
        max_ellipticity: float = 10.0,
    ):
        """
        Initialize the ellipse detector.

        Args:
            fraction:                    Fraction of the longest contours to use for initial fitting
            ellipse_overlap_threshold:   Minimum ellipse overlap ratio to merge contours
            area_ratio_thr:              Threshold to consider an ellipse "small"
            max_ellipticity:             Maximum allowed major axis/minor axis ratio
        """
        self._fraction = fraction
        self._ellipse_overlap_thr = ellipse_overlap_thr
        self._area_ratio_thr = area_ratio_thr
        self._max_ellipticity = max_ellipticity

    @staticmethod
    def _fit_ellipses_on_contours(
        contours: List[np.ndarray],
        max_ellipticity: float = 10.0,
    ) -> List[Tuple[tuple, np.ndarray]]:
        """
        Fit ellipses to a list of contours using skimage EllipseModel.

        Returns:
            List of (params, contour) tuples for further processing/merging.
        """
        model = EllipseModel()
        ellipse_contour_pairs = []

        for contour in contours:
            if len(contour) < 5:
                continue
            try:
                if model.estimate(contour):
                    params = model.params
                    a, b = params[2], params[3]
                    if a > 0 and b > 0 and a / b < max_ellipticity:
                        ellipse_contour_pairs.append((params, contour.copy()))
            except Exception:
                continue

        return ellipse_contour_pairs

    @staticmethod
    def _ellipse_overlap_ratio(e1: tuple, e2: tuple, canvas_size: int = 200) -> float:
        """
        Fast rasterization-based overlap ratio (intersection area / smaller ellipse area).

        Uses dynamic bounding box + scaling to avoid clipping and ensure accuracy.
        """
        xc1, yc1, a1, b1, theta1 = e1
        xc2, yc2, a2, b2, theta2 = e2

        # Step 1: Compute bounding box that fully contains both ellipses
        #         + Scale to fit canvas with padding (10%)
        r1 = max(a1, b1)
        r2 = max(a2, b2)

        min_x = min(xc1 - r1, xc2 - r2)
        max_x = max(xc1 + r1, xc2 + r2)
        min_y = min(yc1 - r1, yc2 - r2)
        max_y = max(yc1 + r1, yc2 + r2)

        span = max(max_x - min_x, max_y - min_y, 1e-6)

        scale = (canvas_size * 0.90) / span

        # Step 2: Create masks
        h = w = canvas_size
        mask1 = np.zeros((h, w), dtype=np.uint8)
        mask2 = np.zeros((h, w), dtype=np.uint8)

        # Helper: convert real coordinates to canvas coordinates
        def to_canvas(x, y):
            tx = int((x - min_x) * scale + canvas_size * 0.05)
            ty = int((y - min_y) * scale + canvas_size * 0.05)
            return (tx, ty)

        # Step 3: Draw filled ellipses
        cv2.ellipse(
            img=mask1,
            center=to_canvas(xc1, yc1),
            axes=(int(a1 * scale), int(b1 * scale)),
            angle=np.degrees(theta1),
            startAngle=0,
            endAngle=360,
            color=255,
            thickness=-1,  # filled
        )

        cv2.ellipse(
            img=mask2,
            center=to_canvas(xc2, yc2),
            axes=(int(a2 * scale), int(b2 * scale)),
            angle=np.degrees(theta2),
            startAngle=0,
            endAngle=360,
            color=255,
            thickness=-1,
        )

        # Step 4: Compute intersection ratio
        intersection = cv2.bitwise_and(mask1, mask2)
        inter_px = float(np.count_nonzero(intersection))

        # Individual areas (pixel count)
        area1_px = float(np.count_nonzero(mask1))
        area2_px = float(np.count_nonzero(mask2))
        smaller_area_px = min(area1_px, area2_px)

        if smaller_area_px == 0:
            return 0.0

        ratio = inter_px / smaller_area_px

        return float(np.clip(ratio, 0.0, 1.0))

    @staticmethod
    def _pointwise_distance_to_ellipse(
        contour_points: np.ndarray,
        params: tuple,
    ) -> float:
        """
        Compute the Euclidean distances of contour points to the ellipse surface.

        Uses robust Newton-Raphson orthogonal projection with sign restoration.
        """
        if len(contour_points) == 0:
                return np.array([], dtype=np.float64)

        xc, yc, a, b, theta = params
        a_semi = max(a / 1.0, 1e-6)
        b_semi = max(b / 1.0, 1e-6)

        cos_theta = np.cos(theta)
        sin_theta = np.sin(theta)

        # Step 1: Translate and rotate to ellipse-aligned coordinates
        dx = contour_points[:, 0] - xc
        dy = contour_points[:, 1] - yc
        x_rot = dx * cos_theta + dy * sin_theta
        y_rot = -dx * sin_theta + dy * cos_theta

        # Step 2: Map to the 1st quadrant using absolute values
        x_abs = np.abs(x_rot)
        y_abs = np.abs(y_rot)

        # Step 3: Generate evenly distributed points in the 1st quadrant using angles
        # Angles from 0 to pi/2 (90 degrees) covers the entire first quadrant perfectly
        angles = np.linspace(0, np.pi / 2, 200)
        ellipse_x = a_semi * np.cos(angles)  # shape: (200,)
        ellipse_y = b_semi * np.sin(angles)  # shape: (200,)

        # Step 4: Find the shortest distance for each contour point
        # We reshape arrays to leverage NumPy broadcasting for a mega-comparison matrix
        # x_abs[:, None] has shape (N, 1), ellipse_x[None, :] has shape (1, 200)
        dx_matrix = x_abs[:, None] - ellipse_x[None, :]
        dy_matrix = y_abs[:, None] - ellipse_y[None, :]
        
        # Combined distance matrix of shape (N, 200)
        dist_matrix = np.sqrt(dx_matrix**2 + dy_matrix**2)

        # For each of the N contour points, find the minimum distance out of the 200 samples
        min_dists = np.min(dist_matrix, axis=1)

        return min_dists

    def _compute_ellipse_contour_iou(
        self,
        params: tuple,
        contour: np.ndarray,
        distance_thr: float = 5.0,  # ±20px gap as you mentioned
    ) -> float:
        """
        Compute IoU-like ratio for a contour relative to a fitted ellipse.

        ratio = (number of contour points lying within ±distance_thr of the ellipse boundary)
                / total number of contour points

        Used to decide whether adding a free edge improves or degrades the ellipse fit.
        """
        # Reuse the same exact projection logic as in overlap ratio
        dists = self._pointwise_distance_to_ellipse(contour, params)

        close_points = np.sum(dists < distance_thr)
        iou_ratio = close_points / len(contour)

        return float(iou_ratio)

    def _fit_initial_ellipses(
        self,
        contours: List[np.ndarray],
    ) -> Tuple[List[Tuple[tuple, np.ndarray]], List[np.ndarray]]:
        """
        Select the longest of contours and fit ellipses to them using skimage EllipseModel.
        """
        logger.info("[1/*] Starting initial ellipse fitting on longest contours...")

        # Step 1: Select longest contours
        sorted_contours = sorted(contours, key=len, reverse=True)
        n = len(sorted_contours)
        num_to_take = max(1, int(np.ceil(self._fraction * n)))
        selected_contours = sorted_contours[:num_to_take]

        # The rest are free contours
        free_contours = sorted_contours[num_to_take:]

        logger.info(
            f"  Selected {num_to_take}/{n} longest contours for initial fitting"
        )
        logger.info("")

        # Step 2: Fit ellipses
        ellipse_contour_pairs = self._fit_ellipses_on_contours(selected_contours)

        logger.info(f"SUCCESS! Fitted {len(ellipse_contour_pairs)} initial ellipses")
        logger.info("")
        logger.info("*" * 50)
        logger.info("")

        return ellipse_contour_pairs, free_contours

    def _merge_contours_by_ellipse_overlap(
        self,
        ellipse_contour_pairs: List[Tuple[tuple, np.ndarray]],
    ) -> List[Tuple[tuple, np.ndarray]]:
        """
        Merge contours whose ellipses have high overlap.

        Strategy:
          1. Compute all pairwise overlap ratios
          2. Sort pairs by overlap ratio in descending order
          3. Greedily merge the highest-overlap pairs first
        """
        n = len(ellipse_contour_pairs)
        logger.info(
            f"[2/*] Starting overlap-based merging of {n} ellipse-contour pairs..."
        )

        if n <= 1:
            logger.info("No merging needed (<= 1 pair)")
            return ellipse_contour_pairs

        # Step 1: Build list of all pairs with their overlap ratio
        pairs = []
        for i in range(n):
            for j in range(i + 1, n):
                overlap = self._ellipse_overlap_ratio(
                    ellipse_contour_pairs[i][0], ellipse_contour_pairs[j][0]
                )
                if overlap > self._ellipse_overlap_thr:
                    pairs.append((overlap, i, j))

        # Step 2: Sort by overlap ratio (descending)
        pairs.sort(reverse=True)

        # Step 3: Greedy merging using Union-Find style groups
        parent = list(range(n))  # each contour starts in its own group

        def find(x):
            if parent[x] != x:
                parent[x] = find(parent[x])
            return parent[x]

        def union(x, y):
            px, py = find(x), find(y)
            if px != py:
                parent[px] = py

        for _, i, j in pairs:
            union(i, j)

        # Step 4: Group contours by their final parent
        groups = defaultdict(list)

        for i in range(n):
            root = find(i)
            groups[root].append(ellipse_contour_pairs[i])

        # Step 5: Merge each group and re-fit ellipse using helper method
        merged_pairs = []
        for group in groups.values():
            if len(group) == 1:
                merged_pairs.append(group[0])
            else:
                merged_contour = np.vstack([c for _, c in group])
                fitted = self._fit_ellipses_on_contours([merged_contour])
                if fitted:
                    merged_pairs.append(fitted[0])
                else:
                    # fallback: keep original first pair if refit fails
                    merged_pairs.append(group[0])

        logger.info(f"SUCCESS! Merged {n} pairs into {len(merged_pairs)} groups")
        logger.info("")
        logger.info("*" * 50)
        logger.info("")

        return merged_pairs

    def _merge_small_ellipses_by_area_and_distance(
        self, ellipse_contour_pairs: List[tuple]
    ) -> List[Tuple[tuple, np.ndarray]]:
        """
        Merge only small ellipses (area < 0.5 * max_area) if their centers
        are close enough (distance < major axis of the biggest ellipse).
        """
        logger.info("[3/*] Starting area-based merging of small ellipses...")

        if len(ellipse_contour_pairs) < 2:
            logger.info("No merging needed (less than 2 ellipses)")
            return ellipse_contour_pairs

        # Step 1: Precompute areas + thresholds
        areas = [np.pi * params[2] * params[3] for params, _ in ellipse_contour_pairs]
        max_area = max(areas)

        area_thr = self._area_ratio_thr * max_area
        center_distance_thr = 2 * max(params[2] for params, _ in ellipse_contour_pairs)

        logger.info(
            f"  Ellipse area = {max_area:.1f}, small threshold = {area_thr:.2f}"
        )
        logger.info(f"  Center distance threshold = {center_distance_thr:.2f}")
        logger.info("")

        # Step 2: Separate small and large ellipses
        small = []
        large_pairs = []

        for i, (params, contour) in enumerate(ellipse_contour_pairs):
            if areas[i] < area_thr:
                small.append((params, contour))
            else:
                large_pairs.append((params, contour.copy()))

        if not small:
            logger.info("No small ellipses to merge")
            return large_pairs

        # Step 3: Group small ellipses by center proximity
        groups = defaultdict(list)
        used = set()

        for i, (e1, c1) in enumerate(small):
            if i in used:
                continue
            group = [c1]
            xc1, yc1 = e1[0], e1[1]
            for j, (e2, c2) in enumerate(small):
                if j == i or j in used:
                    continue
                xc2, yc2 = e2[0], e2[1]
                dist = np.hypot(xc1 - xc2, yc1 - yc2)
                if dist < center_distance_thr:
                    group.append(c2)
                    used.add(j)
            used.add(i)
            merged = np.vstack(group) if len(group) > 1 else group[0]
            groups[len(groups)].append(merged)

        logger.info(f"  Found {len(groups)} small-ellipse groups to merge")

        # Step 4: Re-fit ellipses on merged groups and build final pairs
        merged_pairs = []
        for group_contours in groups.values():
            merged_contour = (
                np.vstack(group_contours)
                if len(group_contours) > 1
                else group_contours[0]
            )
            fitted = self._fit_ellipses_on_contours([merged_contour])
            if fitted:
                merged_pairs.append(fitted[0])
            else:
                # fallback
                merged_pairs.append((None, merged_contour))

        final_pairs = large_pairs + merged_pairs

        logger.info(
            f"SUCCESS! After small-ellipse merging: {len(final_pairs)} ellipse-contour pairs"
        )
        logger.info("")
        logger.info("*" * 50)
        logger.info("")

        return final_pairs

    def _assign_free_edges(
        self,
        current_pairs: List[Tuple[tuple, np.ndarray]],
        free_edges: List[np.ndarray],
    ) -> List[Tuple[tuple, np.ndarray]]:
        """
        Assign free edges (not selected in the initial longest pass) to existing ellipses
        or create new ellipses from them.

        Algorithm:
          1. Sort free edges by length (longest first).
          2. For each free edge:
             - Compute average distance to all current ellipses and rank them (closest first).
             - Try to merge with the best ellipses one by one.
             - Accept merge only if posterior IoU >= 0.9 * prior IoU.
             - If no ellipse accepts it -> create a new ellipse from this edge alone.
          3. When an ellipse is updated or a new one is created, the ranking for remaining
             edges is dynamically recomputed (small number of edges makes this feasible).
        """
        if not free_edges:
            return current_pairs

        logger.info(
            f"[4/*] Starting assignment of {len(free_edges)} free edges to ellipses..."
        )

        assigned_pairs = current_pairs[:]

        # Sort free edges by length (longest first)
        remaining_free = sorted(free_edges, key=len, reverse=True)

        for free_edge in remaining_free:
            # Compute current ranking of ellipses for this edge (closest first)
            ranked = []
            for params, _ in assigned_pairs:
                avg_dist = np.mean(
                    self._pointwise_distance_to_ellipse(free_edge, params)
                )
                ranked.append((avg_dist, params))

            ranked.sort(key=lambda x: x[0])  # smallest distance first

            assigned = False

            for avg_dist, best_params in ranked:
                # Find the pair containing this ellipse
                for idx, (existing_params, existing_contour) in enumerate(
                    assigned_pairs
                ):
                    if existing_params != best_params:
                        continue

                    if avg_dist > 3 * existing_params[2]:
                        continue

                    # Compute prior IoU
                    prior_iou = self._compute_ellipse_contour_iou(
                        existing_params, existing_contour
                    )

                    # Try merge
                    merged_contour = np.vstack([existing_contour, free_edge])
                    fitted = self._fit_ellipses_on_contours([merged_contour])
                    if not fitted:
                        continue

                    new_params, _ = fitted[0]

                    # Compute posterior IoU
                    posterior_iou = self._compute_ellipse_contour_iou(
                        new_params, merged_contour
                    )

                    if posterior_iou >= 0.95 * prior_iou:
                        # Accept the merge
                        assigned_pairs[idx] = (new_params, merged_contour)
                        assigned = True
                        logger.info(
                            f"  Assigned free edge ({len(free_edge)} pts) to existing ellipse"
                        )
                        break

                if assigned:
                    break

            if not assigned:
                # Create a new ellipse from this free edge
                new_pairs = self._fit_ellipses_on_contours([free_edge])
                if new_pairs:
                    assigned_pairs.extend(new_pairs)
                    logger.info(
                        f"  Created new ellipse from free edge ({len(free_edge)} pts)"
                    )

        logger.info(f"Assignment finished. Total ellipses: {len(assigned_pairs)}")
        logger.info("")

        return assigned_pairs

    def detect(self, edges: List[np.ndarray] = None) -> List[Tuple]:
        """
        Main detection pipeline.
        """
        log_phase_start(
            logger=logger,
            phase_name="Ellipse Detection",
            description="...",
        )

        if edges is None:
            logger.error("No edges ...")  # TODO
            raise ValueError("No edges ...")

        # Step 1: Fit initial ellipses
        ellipse_contour_pairs, free_edges = self._fit_initial_ellipses(edges)

        # Step 2: Merge edges with overlaping ellipses TODO
        ellipse_contour_pairs = self._merge_contours_by_ellipse_overlap(
            ellipse_contour_pairs
        )

        # Step 3: Merge edges ... # TODO
        ellipse_contour_pairs = self._merge_small_ellipses_by_area_and_distance(
            ellipse_contour_pairs
        )

        # Step 4: Assign remaining free edges to existing ellipses
        ellipse_contour_pairs = self._assign_free_edges(
            ellipse_contour_pairs, free_edges
        )

        # # Final result
        # final_ellipses = [params for params, _ in merged_pairs]

        return ellipse_contour_pairs
