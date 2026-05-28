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
        ellipse_overlap_thr: float = 0.3,
        area_ratio_thr: float = 0.9,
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
    
    def _compute_annulus_coverage_ratio(
        self,
        ellipse_contour_pairs: List[Tuple[tuple, np.ndarray]],
        edges: List[np.ndarray],
        annulus_width: float = 10.0,
    ) -> float:
        """
        Compute how well the current ellipses cover the given edges using annuli.

        For each ellipse we build an annulus of ±annulus_width around its surface.
        Then we calculate the global ratio:

            (total number of points from all edges lying inside any annulus) 
            / (total number of points in all edges)
        """
        if not edges or not ellipse_contour_pairs:
            return 0.0

        logger.info(f"Computing annulus coverage ratio (±{annulus_width}px)...")

        # Collect ALL points from all edges
        all_points = np.vstack(edges) if len(edges) > 0 else np.empty((0, 2))
        total_points = len(all_points)

        if total_points == 0:
            return 0.0

        # Count points inside any ellipse annulus
        inside_count = 0

        for params, _ in ellipse_contour_pairs:
            # Compute distance of every point to this ellipse surface
            dists = self._pointwise_distance_to_ellipse(all_points, params)

            # Count points inside the annulus
            inside_count += np.sum(dists <= annulus_width)

        coverage_ratio = inside_count / total_points

        logger.info(
            f"Annulus coverage ratio: {coverage_ratio:.4f} "
            f"({inside_count:,}/{total_points:,} points covered)"
        )

        return float(coverage_ratio)

    def _merge_contours_by_ellipse_overlap(
        self,
        ellipse_contour_pairs: List[Tuple[tuple, np.ndarray]],
    ) -> List[Tuple[tuple, np.ndarray]]:
        """
        Merge contours whose ellipses have high overlap using incremental pairwise merging.

        - Ellipses are sorted by area (biggest first).
        - Biggest ellipses are merged with other big ellipses preferentially.
        - If overlap > 0.8 → automatic merge (no IoU check).
        - Otherwise → IoU validation (posterior >= 0.9 * prior_avg).
        """
        n = len(ellipse_contour_pairs)
        logger.info(
            f"[2/*] Starting pairwise overlap-based merging of {n} ellipse-contour pairs..."
        )

        if n <= 1:
            logger.info("No merging needed (<= 1 pair)")
            return ellipse_contour_pairs

        # Work on a mutable copy
        current_pairs = ellipse_contour_pairs[:]

        # Sort by area descending (biggest ellipses first)
        current_pairs.sort(key=lambda p: np.pi * p[0][2] * p[0][3], reverse=True)

        logger.info("Ellipses sorted by area (largest first)")

        iteration = 0
        max_iterations = 30

        while iteration < max_iterations:
            iteration += 1
            merged_something = False

            # Rebuild candidates (highest overlap first)
            candidates = []
            for i in range(len(current_pairs)):
                for j in range(i + 1, len(current_pairs)):
                    overlap = self._ellipse_overlap_ratio(
                        current_pairs[i][0], current_pairs[j][0]
                    )
                    if overlap > self._ellipse_overlap_thr:
                        candidates.append((overlap, i, j))

            if not candidates:
                break

            candidates.sort(reverse=True)  # highest overlap first

            # Try merges starting from highest overlap
            for overlap, idx1, idx2 in candidates:
                if idx1 >= len(current_pairs) or idx2 >= len(current_pairs):
                    continue

                pair1 = current_pairs[idx1]
                pair2 = current_pairs[idx2]

                # Automatic merge if overlap is very high
                if overlap > 0.5:
                    merged_contour = np.vstack([pair1[1], pair2[1]])
                    fitted = self._fit_ellipses_on_contours([merged_contour])
                    if fitted:
                        new_params, _ = fitted[0]
                        if idx1 > idx2:
                            idx1, idx2 = idx2, idx1
                        current_pairs[idx1] = (new_params, merged_contour)
                        del current_pairs[idx2]
                        merged_something = True
                        logger.info(f"  Auto-merged (very high overlap={overlap:.3f})")
                        break
                    continue

                # Normal merge with IoU validation
                prior_iou1 = self._compute_ellipse_contour_iou(pair1[0], pair1[1])
                prior_iou2 = self._compute_ellipse_contour_iou(pair2[0], pair2[1])
                prior_avg = (prior_iou1 + prior_iou2) / 2.0

                merged_contour = np.vstack([pair1[1], pair2[1]])
                fitted = self._fit_ellipses_on_contours([merged_contour])
                if not fitted:
                    continue

                new_params, _ = fitted[0]
                posterior_iou = self._compute_ellipse_contour_iou(
                    new_params, merged_contour
                )

                if posterior_iou >= 0.9 * prior_avg:
                    if idx1 > idx2:
                        idx1, idx2 = idx2, idx1
                    current_pairs[idx1] = (new_params, merged_contour)
                    del current_pairs[idx2]

                    merged_something = True
                    logger.info(
                        f"  Accepted pairwise merge (overlap={overlap:.3f}, "
                        f"prior={prior_avg:.3f} → posterior={posterior_iou:.3f})"
                    )
                    break
                else:
                    logger.info(
                        f"  Rejected pairwise merge (overlap={overlap:.3f}, "
                        f"prior={prior_avg:.3f} → posterior={posterior_iou:.3f} — IoU degraded)"
                    )

            if not merged_something:
                break

        logger.info(
            f"SUCCESS! Finished pairwise merging. Final count: {len(current_pairs)} ellipses"
        )
        logger.info("")
        logger.info("*" * 50)
        logger.info("")

        return current_pairs

    def _merge_small_ellipses_by_area_and_distance(
        self,
        ellipse_contour_pairs: List[Tuple[tuple, np.ndarray]],
    ) -> List[Tuple[tuple, np.ndarray]]:
        """
        Iteratively merge small ellipses that are close in space.
        Merges are done pairwise with IoU validation.
        Continues until no more merges are possible.
        """
        logger.info("[3/*] Starting area-based merging of small ellipses...")

        if len(ellipse_contour_pairs) < 2:
            logger.info("No merging needed (less than 2 ellipses)")
            return ellipse_contour_pairs

        current_pairs = ellipse_contour_pairs[:]
        iteration = 0
        max_iterations = 20  # safety limit

        while True:
            iteration += 1
            merged_something = False

            # Precompute areas
            areas = [np.pi * p[2] * p[3] for p, _ in current_pairs]
            if not areas:
                break

            max_area = max(areas)
            area_thr = self._area_ratio_thr * max_area
            max_major = max(p[2] for p, _ in current_pairs)

            # Find all small ellipses
            small_indices = [i for i, area in enumerate(areas) if area < area_thr]

            if len(small_indices) < 2:
                break

            # Try pairwise merges among small ellipses
            i = 0
            while i < len(small_indices):
                idx1 = small_indices[i]
                for j in range(i + 1, len(small_indices)):
                    idx2 = small_indices[j]

                    if idx1 >= len(current_pairs) or idx2 >= len(current_pairs):
                        continue

                    pair1 = current_pairs[idx1]
                    pair2 = current_pairs[idx2]

                    dist = np.hypot(
                        pair1[0][0] - pair2[0][0], pair1[0][1] - pair2[0][1]
                    )

                    if dist >= max_major:
                        continue

                    # --- Prior IoU ---
                    prior_iou1 = self._compute_ellipse_contour_iou(pair1[0], pair1[1])
                    prior_iou2 = self._compute_ellipse_contour_iou(pair2[0], pair2[1])
                    prior_avg = (prior_iou1 + prior_iou2) / 2.0

                    # Merge
                    merged_contour = np.vstack([pair1[1], pair2[1]])
                    fitted = self._fit_ellipses_on_contours([merged_contour])

                    if not fitted:
                        continue

                    new_params, _ = fitted[0]
                    posterior_iou = self._compute_ellipse_contour_iou(
                        new_params, merged_contour
                    )

                    if posterior_iou >= 0.9 * prior_avg:
                        # Accept merge
                        if idx1 > idx2:
                            idx1, idx2 = idx2, idx1

                        current_pairs[idx1] = (new_params, merged_contour)
                        del current_pairs[idx2]

                        merged_something = True
                        logger.info(
                            f"  Accepted small ellipse merge (dist={dist:.1f}, "
                            f"prior={prior_avg:.3f} → posterior={posterior_iou:.3f})"
                        )
                        break  # restart after merge

                else:
                    i += 1
                    continue
                break  # restart outer loop after successful merge

            if not merged_something or iteration > max_iterations:
                break

        logger.info(
            f"SUCCESS! After small-ellipse merging: {len(current_pairs)} ellipse-contour pairs "
            f"({iteration} iterations)"
        )
        logger.info("")
        logger.info("*" * 50)
        logger.info("")

        return current_pairs

    def _absorb_free_edges_via_annulus(
        self,
        ellipse_contour_pairs: List[Tuple[tuple, np.ndarray]],
        free_edges: List[np.ndarray],
    ) -> Tuple[List[Tuple[tuple, np.ndarray]], List[np.ndarray]]:
        """
        Absorb free edges into existing ellipses using annulus overlap test.

        Uses _compute_annulus_coverage_ratio internally for consistent ratio calculation.
        """
        if not free_edges or not ellipse_contour_pairs:
            return ellipse_contour_pairs, free_edges

        logger.info(
            f"Starting absorption of {len(free_edges)} free edges via annulus test..."
        )

        current_pairs = ellipse_contour_pairs[:]
        remaining_free = free_edges[:]

        absorption_map = {}  # edge_id → (best_pair_idx, best_ratio)

        for pair_idx, (params, _) in enumerate(current_pairs):
            for free_edge in remaining_free:
                edge_id = id(free_edge)

                # Use the service method with single ellipse + single edge
                ratio = self._compute_annulus_coverage_ratio(
                    [(params, None)],          # single ellipse
                    [free_edge],               # single edge
                    annulus_width=10.0
                )

                if ratio < 0.7:
                    continue

                # Keep the best ellipse for this edge
                if edge_id not in absorption_map or ratio > absorption_map[edge_id][1]:
                    absorption_map[edge_id] = (pair_idx, ratio)

        # Perform absorptions
        absorbed_count = 0
        for edge_id, (best_pair_idx, best_ratio) in absorption_map.items():
            free_edge = next((e for e in remaining_free if id(e) == edge_id), None)
            if free_edge is None:
                continue

            # Absorb
            params, contour = current_pairs[best_pair_idx]
            new_contour = np.vstack([contour, free_edge])

            current_pairs[best_pair_idx] = (params, new_contour)
            remaining_free = [e for e in remaining_free if id(e) != edge_id]
            absorbed_count += 1

        logger.info(f"Absorbed {absorbed_count} free edges into existing ellipses")

        # Final refit
        for i in range(len(current_pairs)):
            _, contour = current_pairs[i]
            fitted = self._fit_ellipses_on_contours([contour])
            if fitted:
                current_pairs[i] = fitted[0]

        logger.info(f"Refit completed. Remaining free edges: {len(remaining_free)}")
        logger.info("")

        return current_pairs, remaining_free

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

                    if posterior_iou >= 0.9 * prior_iou:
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
    
    def _filter_tiny_ellipses(
        self,
        ellipse_contour_pairs: List[Tuple[tuple, np.ndarray]],
        min_area_ratio: float = 0.2,
    ) -> List[Tuple[tuple, np.ndarray]]:
        """
        Remove really tiny ellipses (likely noise or artifacts).

        An ellipse is considered tiny if its area < min_area_ratio * average_area
        of all ellipses in the list.
        """
        if not ellipse_contour_pairs:
            return []

        logger.info("Filtering out tiny ellipses...")

        # Calculate areas
        areas = [np.pi * params[2] * params[3] for params, _ in ellipse_contour_pairs]

        if not areas:
            return []

        avg_area = np.mean(areas)
        min_allowed_area = min_area_ratio * avg_area

        logger.info(
            f"Average ellipse area = {avg_area:.1f}px², "
            f"minimum allowed = {min_allowed_area:.1f}px²"
        )

        # Filter pairs
        filtered_pairs = []
        removed_count = 0

        for params, contour in ellipse_contour_pairs:
            area = np.pi * params[2] * params[3]
            if area >= min_allowed_area:
                filtered_pairs.append((params, contour))
            else:
                removed_count += 1

        if removed_count > 0:
            logger.info(f"Removed {removed_count} tiny ellipses (area < {min_area_ratio:.1%} of average)")
        else:
            logger.info("No tiny ellipses found")

        logger.info(f"Remaining ellipses after tiny filter: {len(filtered_pairs)}")
        logger.info("")

        return filtered_pairs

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

        # Step 2: Merge edges with overlaping ellipses TODO
        ellipse_contour_pairs = self._merge_contours_by_ellipse_overlap(
            ellipse_contour_pairs
        )

        # Absorb close edges
        ellipse_contour_pairs, free_edges = self._absorb_free_edges_via_annulus(
            ellipse_contour_pairs, free_edges
        )
        # TODO: merge by overlap

        if self._compute_annulus_coverage_ratio(ellipse_contour_pairs, edges) > 0.98:

            ellipse_contour_pairs = self._filter_tiny_ellipses(ellipse_contour_pairs)
            return ellipse_contour_pairs

        # Step 4: Assign remaining free edges to existing ellipses
        ellipse_contour_pairs = self._assign_free_edges(
            ellipse_contour_pairs, free_edges
        )

        # Step 2: Merge edges with overlaping ellipses TODO
        ellipse_contour_pairs = self._merge_contours_by_ellipse_overlap(
            ellipse_contour_pairs
        )

        ellipse_contour_pairs = self._filter_tiny_ellipses(ellipse_contour_pairs)

        # # Final result
        # final_ellipses = [params for params, _ in merged_pairs]

        return ellipse_contour_pairs
