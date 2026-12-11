"""
Ellipse Detector - Robust Multi-Ellipse Detection Pipeline

This class implements a complete, high-performance pipeline for detecting
one or multiple ellipses from pre-extracted contours. It is designed to
handle challenging conditions including noise, partial arcs, overlapping
contours, and fragmented edges.

The pipeline combines several robust strategies:

    1. Initial Fitting on Promising Contours
       - Selects the longest contours (most informative)
       - Fits ellipses using these contours only

    2. Iterative Pairwise Merging
       - Merges ellipses with significant spatial overlap
       - Uses two-stage logic: automatic merge for very high overlap,
         and IoU-validated merge for moderate overlap
       - Prioritizes larger ellipses

    3. Small Ellipse Clustering
       - Merges nearby small ellipses that likely belong to the same object
       - Applies strict IoU validation to prevent quality degradation

    4. Free Edge Absorption via Annulus Test
       - Uses annular regions around fitted ellipses to capture nearby free edges
       - Absorbs edges with high coverage ratio into the best-matching ellipse

    5. Final Assignment & Cleanup
       - Assigns remaining free edges using distance ranking + IoU validation
       - Removes tiny ellipses that are likely noise or artifacts
       - Optional early stopping based on overall coverage quality

Output format:
    List of Ellipse, see common/structures.py
"""

import cv2
import numpy as np
from skimage.measure import EllipseModel

from common.logger import log_phase_start, setup_logger
from common.structures import Ellipse

logger = setup_logger(__name__)


class EllipseDetector:
    def __init__(self):
        """
        Initialize the ellipse detector.

        Fixed thresholds, stored on the instance:
            fraction:                    Fraction of the longest contours to use for initial fitting
            ellipse_merge_thr:           Minimum ellipse overlap ratio to consider two ellipses
                                           as merge candidates
            ellipse_auto_merge_thr:      Overlap ratio above which two ellipses are merged automatically
            area_ratio_thr:              Threshold to consider an ellipse "small"
            merge_iou_ratio_thr:         Minimum allowed ratio of (posterior IoU / prior IoU)
                                           for a merge acceptance
            max_ellipticity:             Maximum allowed major axis/minor axis ratio
            ellipse_surface_width:       Width of the annulus around the ellipse surface (in pixels)
            min_annulus_coverage_thr:    Minimum coverage of a free edge by an annulus for absorption
            min_ellipse_area_ratio_thr:  Minimum ellipse area as a fraction of the average area
            final_coverage_thr:          Coverage above which detection stops before free-edge assignment
        """
        self._fraction = 0.3
        self._ellipse_merge_thr = 0.3
        self._ellipse_auto_merge_thr = 0.5
        self._area_ratio_thr = 0.9
        self._merge_iou_ratio_thr = 0.9
        self._max_ellipticity = 10.0
        self._ellipse_surface_width = 5.0
        self._min_annulus_coverage_thr = 0.7
        self._min_ellipse_area_ratio_thr = 0.3
        self._final_coverage_thr = 0.97

    def _fit_ellipses_on_contours(
        self, contours: list[np.ndarray]
    ) -> list[tuple[Ellipse, np.ndarray]]:
        """
        Fit ellipses to a list of contours using skimage EllipseModel.

        Returns:
            List of (ellipse, contour) pairs.
        """
        ellipse_contour_pairs = []

        for contour in contours:
            if len(contour) < 5:
                continue
            try:
                model = EllipseModel.from_estimate(contour)
                # A failed fit is a falsy FailedEstimation, not an exception
                if model:
                    # Plain floats, so ellipses compare with == and !=
                    ellipse = Ellipse(
                        xc=float(model.center[0]),
                        yc=float(model.center[1]),
                        a=float(model.axis_lengths[0]),
                        b=float(model.axis_lengths[1]),
                        theta=float(model.theta),
                    )
                    a, b = ellipse.a, ellipse.b
                    if a > 0 and b > 0 and a / b < self._max_ellipticity:
                        ellipse_contour_pairs.append((ellipse, contour.copy()))
            except Exception as e:
                logger.warning(
                    f" * Ellipse fitting failed on contour with {len(contour)} points: {e}"
                )
                continue

        return ellipse_contour_pairs

    @staticmethod
    def _ellipse_overlap_ratio(e1: Ellipse, e2: Ellipse, canvas_size: int = 200) -> float:
        """
        Compute the overlap ratio between two ellipses using rasterization.

        Calculates intersection area divided by the area of the smaller ellipse.
        Uses dynamic bounding box calculation and scaling to minimize clipping
        artifacts and ensure numerical accuracy.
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
        ellipse: Ellipse, contour: np.ndarray
    ) -> float:
        """
        Compute the Euclidean distance from each contour point to the nearest point
        on the ellipse surface.

        Uses dense angular sampling in the first quadrant + sign restoration
        for fast and robust approximation
        """
        if len(contour) == 0:
            return np.array([], dtype=np.float64) # type: ignore

        xc, yc, a, b, theta = ellipse
        a_semi = max(a / 1.0, 1e-6)
        b_semi = max(b / 1.0, 1e-6)

        cos_theta = np.cos(theta)
        sin_theta = np.sin(theta)

        # Step 1: Translate and rotate to ellipse-aligned coordinates
        dx = contour[:, 0] - xc
        dy = contour[:, 1] - yc
        x_rot = dx * cos_theta + dy * sin_theta
        y_rot = -dx * sin_theta + dy * cos_theta

        # Step 2: Map to the 1st quadrant using absolute values
        x_abs = np.abs(x_rot)
        y_abs = np.abs(y_rot)

        # Step 3: Generate evenly distributed points in the 1st quadrant using angles
        angles = np.linspace(0, np.pi / 2, 200)
        ellipse_x = a_semi * np.cos(angles)
        ellipse_y = b_semi * np.sin(angles)

        # Step 4: Find the shortest distance for each contour point
        dx_matrix = x_abs[:, None] - ellipse_x[None, :]
        dy_matrix = y_abs[:, None] - ellipse_y[None, :]
        dist_matrix = np.sqrt(dx_matrix**2 + dy_matrix**2)

        min_dists = np.min(dist_matrix, axis=1)

        return min_dists

    def _compute_ellipse_contour_iou(
        self, ellipse: Ellipse, contour: np.ndarray
    ) -> float:
        """
        Compute IoU-like ratio for a contour relative to a fitted ellipse.

        ratio = (number of contour points lying within +-ellipse_surface_width_thr of the ellipse surface)
                 / total number of contour points
        """
        dists = self._pointwise_distance_to_ellipse(ellipse, contour)

        close_points = np.sum(dists < self._ellipse_surface_width)
        iou_ratio = close_points / len(contour)

        return float(iou_ratio)

    def _fit_initial_ellipses(
        self,
        contours: list[np.ndarray],
    ) -> tuple[list[tuple[Ellipse, np.ndarray]], list[np.ndarray]]:
        """
        Select the longest of contours and fit ellipses to them using skimage EllipseModel.
        """
        logger.info("# Starting initial ellipse fitting on longest contours...")

        # Step 1: Select longest contours
        sorted_contours = sorted(contours, key=len, reverse=True)
        n = len(sorted_contours)
        num_to_take = max(1, int(np.ceil(self._fraction * n)))
        selected_contours = sorted_contours[:num_to_take]

        # The rest are free contours
        free_contours = sorted_contours[num_to_take:]

        logger.info(
            f"  * Selected {num_to_take}/{n} longest contours for initial fitting"
        )
        logger.info("")

        # Step 2: Fit ellipses
        ellipse_contour_pairs = self._fit_ellipses_on_contours(selected_contours)

        logger.info(
            f"SUCCESS! Finnished initial ellipse fiting. Current # of ellipses: {len(ellipse_contour_pairs)}"
        )
        logger.info("")
        logger.info("*" * 50)
        logger.info("")

        return ellipse_contour_pairs, free_contours

    def _compute_annulus_coverage_ratio(
        self,
        ellipse_contour_pairs: list[tuple[Ellipse, np.ndarray]],
        edges: list[np.ndarray],
    ) -> float:
        """
        Compute global coverage ratio of all edges by the union of all ellipse annuli.

        coverage_ratio = (total number of points from all edges lying inside any annulus)
                          / (total number of points in all edges)
        """
        if not edges:
            logger.warning("Cannot compute annulus coverage: no edges provided")
            return 0.0
        if not ellipse_contour_pairs:
            logger.warning("Cannot compute annulus coverage: no ellipses available")
            return 0.0

        # Step 1: Collect all points from all edges
        all_points = np.vstack(edges) if len(edges) > 0 else np.empty((0, 2))
        total_points = len(all_points)

        if total_points == 0:
            logger.warning("No points in provided edges")
            return 0.0

        # Step 2: Count points inside any ellipse annulus
        #         + calculate the coverage ratio
        covered = np.zeros(total_points, dtype=bool)

        for ellipse, _ in ellipse_contour_pairs:
            dists = self._pointwise_distance_to_ellipse(ellipse, all_points)
            covered |= dists <= 2 * self._ellipse_surface_width

        inside_count = np.sum(covered)

        coverage_ratio = inside_count / total_points

        return float(coverage_ratio)

    def _merge_contours_by_ellipse_overlap(
        self,
        ellipse_contour_pairs: list[tuple[Ellipse, np.ndarray]],
    ) -> list[tuple[Ellipse, np.ndarray]]:
        """
        Merge ellipses with significant overlap using greedy pairwise merging.

        Processing order:
            - Ellipses are sorted by area (largest first)
            - Pairs are considered in descending order of overlap ratio

        Merge rules:
            - If overlap > ellipse_auto_merge_thr -> automatic merge
            - Otherwise -> merge only if posterior IoU >= merge_iou_ratio_thr * prior_avg IoU
              (prevents quality degradation)

        The process repeats until no more valid merges are found.
        """
        n = len(ellipse_contour_pairs)
        logger.info(
            f"# Starting pairwise overlap-based merging of {n} ellipse-contour pairs..."
        )

        if n <= 1:
            logger.info("No merging needed: only one or less pair received")
            logger.info("")
            logger.info("*" * 50)
            logger.info("")
            return ellipse_contour_pairs

        current_pairs = ellipse_contour_pairs[:]

        # Sort by area descending
        current_pairs.sort(key=lambda p: np.pi * p[0].a * p[0].b, reverse=True)

        iteration = 0
        max_iterations = len(ellipse_contour_pairs)

        # Iteratively merge overlapping pairs until no more merges are possible
        while iteration < max_iterations:
            iteration += 1
            merged_something = False

            # Step 1: Rebuild candidates (highest overlap first)
            candidates = []
            for i in range(len(current_pairs)):
                for j in range(i + 1, len(current_pairs)):
                    overlap = self._ellipse_overlap_ratio(
                        current_pairs[i][0], current_pairs[j][0]
                    )
                    if overlap > self._ellipse_merge_thr:
                        candidates.append((overlap, i, j))

            if not candidates:
                break

            candidates.sort(reverse=True)

            # Step 2: Try merges starting from highest overlap
            for overlap, idx1, idx2 in candidates:
                if idx1 >= len(current_pairs) or idx2 >= len(current_pairs):
                    continue

                pair1 = current_pairs[idx1]
                pair2 = current_pairs[idx2]

                # Case A: Overlap ratio is bigger than ellipse_auto_merge_thr
                #         -> Automatic merge
                if overlap > self._ellipse_auto_merge_thr:
                    merged_contour = np.vstack([pair1[1], pair2[1]])
                    fitted = self._fit_ellipses_on_contours([merged_contour])
                    if fitted:
                        new_ellipse, _ = fitted[0]
                        if idx1 > idx2:
                            idx1, idx2 = idx2, idx1
                        current_pairs[idx1] = (new_ellipse, merged_contour)
                        del current_pairs[idx2]
                        merged_something = True
                        logger.info(
                            f"  * Overlap={overlap:.2f} : Auto accept pairwise merge"
                        )
                        break
                    continue

                # Case B: Overlap ratio lies within [ellipse_auto_merge_thr, ellipse_auto_merge_thr]
                #         -> Perform IoU validation to ensure merge doesn't degrade quality
                prior_iou1 = self._compute_ellipse_contour_iou(pair1[0], pair1[1])
                prior_iou2 = self._compute_ellipse_contour_iou(pair2[0], pair2[1])
                prior_avg = (prior_iou1 + prior_iou2) / 2.0

                merged_contour = np.vstack([pair1[1], pair2[1]])
                fitted = self._fit_ellipses_on_contours([merged_contour])
                if not fitted:
                    continue

                new_ellipse, _ = fitted[0]
                posterior_iou = self._compute_ellipse_contour_iou(
                    new_ellipse, merged_contour
                )

                if posterior_iou >= self._merge_iou_ratio_thr * prior_avg:
                    if idx1 > idx2:
                        idx1, idx2 = idx2, idx1
                    current_pairs[idx1] = (new_ellipse, merged_contour)
                    del current_pairs[idx2]

                    merged_something = True
                    logger.info(
                        f"  * Overlap={overlap:.2f} : IoU test: "
                        f"{prior_avg:.2f} -> {posterior_iou:.2f} : "
                        "Accept pairwise merge"
                    )
                    break
                else:
                    logger.info(
                        f"  * Overlap={overlap:.2f} : IoU test: "
                        f"{prior_avg:.2f} -> {posterior_iou:.2f} : "
                        "Reject merge (new ellipse doesn't fit well)"
                    )

            if not merged_something:
                break

        logger.info("")
        logger.info(
            f"SUCCESS! Finished pairwise merging. Current # of ellipses: {len(current_pairs)}"
        )
        logger.info("")
        logger.info("*" * 50)
        logger.info("")

        return current_pairs

    def _merge_small_ellipses_by_area_and_distance(
        self,
        ellipse_contour_pairs: list[tuple[Ellipse, np.ndarray]],
    ) -> list[tuple[Ellipse, np.ndarray]]:
        """
        Iteratively merge small ellipses that are spatially close to each other.

        Only ellipses whose area is below `area_ratio_thr * max_area` are considered
        for merging. Two small ellipses are merged if:
            - Their centers are closer than the major axis of the largest ellipse, and
            - The merge does not significantly degrade ellipse quality (IoU test).

        The process repeats pairwise until no more beneficial merges are found.
        """
        n = len(ellipse_contour_pairs)
        logger.info(
            f"# Starting pairwise distance-based merging of {n} ellipse-contour pairs..."
        )

        if n <= 2:
            logger.info("")
            logger.info("No merging needed: only two or less pairs received")
            logger.info("")
            logger.info("*" * 50)
            logger.info("")
            return ellipse_contour_pairs

        current_pairs = ellipse_contour_pairs[:]
        iteration = 0
        max_iterations = len(ellipse_contour_pairs)

        while iteration < max_iterations:
            iteration += 1
            merged_something = False

            # Step 1: Precompute areas, thresholds, and indeces of small ellipses
            areas = [np.pi * p.a * p.b for p, _ in current_pairs]
            if not areas:
                break

            max_area = max(areas)
            area_thr = self._area_ratio_thr * max_area
            max_major = max(p.a for p, _ in current_pairs)

            small_indices = [i for i, area in enumerate(areas) if area < area_thr]

            if len(small_indices) < 2:
                break

            # Step 2: Try to merge small ellipses pairwise
            i = 0
            while i < len(small_indices):
                idx1 = small_indices[i]
                merged_in_this_iteration = False

                for j in range(i + 1, len(small_indices)):
                    idx2 = small_indices[j]

                    if idx1 >= len(current_pairs) or idx2 >= len(current_pairs):
                        continue

                    pair1 = current_pairs[idx1]
                    pair2 = current_pairs[idx2]

                    dist = np.hypot(
                        pair1[0].xc - pair2[0].xc, pair1[0].yc - pair2[0].yc
                    )
                    if dist >= max_major:
                        continue

                    prior_iou1 = self._compute_ellipse_contour_iou(pair1[0], pair1[1])
                    prior_iou2 = self._compute_ellipse_contour_iou(pair2[0], pair2[1])
                    prior_avg = (prior_iou1 + prior_iou2) / 2.0

                    merged_contour = np.vstack([pair1[1], pair2[1]])
                    fitted = self._fit_ellipses_on_contours([merged_contour])
                    if not fitted:
                        continue

                    new_ellipse, _ = fitted[0]
                    posterior_iou = self._compute_ellipse_contour_iou(
                        new_ellipse, merged_contour
                    )

                    if posterior_iou >= self._merge_iou_ratio_thr * prior_avg:
                        if idx1 > idx2:
                            idx1, idx2 = idx2, idx1

                        current_pairs[idx1] = (new_ellipse, merged_contour)
                        del current_pairs[idx2]

                        merged_something = True
                        merged_in_this_iteration = True

                        logger.info(
                            f"  * Center distance={dist:.2f} : IoU test: "
                            f"{prior_avg:.2f} -> {posterior_iou:.2f} : "
                            "Accept pairwise merge"
                        )
                        break  # Break inner loop -> restart search
                    else:
                        logger.info(
                            f"  * Center distance={dist:.2f} : IoU test: "
                            f"{prior_avg:.2f} -> {posterior_iou:.2f} : "
                            "Reject merge (new ellipse doesn't fit well)"
                        )

                if merged_in_this_iteration:
                    break  # Break outer while loop -> restart full search

                i += 1  # Try next small ellipse

            # If no merge happened in this full pass, we are done
            if not merged_something:
                break

        logger.info("")
        logger.info(
            f"SUCCESS! Finished pairwise merging. Current # of ellipses: {len(current_pairs)}"
        )
        logger.info("")
        logger.info("*" * 50)
        logger.info("")

        return current_pairs

    def _absorb_free_edges_via_annulus(
        self,
        ellipse_contour_pairs: list[tuple[Ellipse, np.ndarray]],
        free_edges: list[np.ndarray],
    ) -> tuple[list[tuple[Ellipse, np.ndarray]], list[np.ndarray]]:
        """
        Absorb free edges into existing ellipses using annulus overlap test.

        Processing order:
            - For each existing ellipse, compute coverage ratio of every free edge
              inside its ±ellipse_surface_width_thr annulus.
            - If coverage ratio >= min_annulus_coverage_thr (default 0.7),
              mark the edge as a candidate for that ellipse.
            - If one free edge is a good candidate for multiple ellipses,
              choose the one with the highest coverage ratio.
            - Absorb (merge) the free edge into its best-matching ellipse.
            - After all absorptions, re-fit all updated ellipses.
        """
        logger.info(
            f"# Starting absorption of {len(free_edges)} free edges via annulus test..."
        )

        if not ellipse_contour_pairs:
            logger.info("")
            logger.warning("Cannot perform free edge absorption: no ellipses available")
            logger.info("")
            logger.info("*" * 50)
            logger.info("")
            return ellipse_contour_pairs, free_edges
        if not free_edges:
            logger.info("")
            logger.warning("Cannot perform free edge absorption: no free edges left")
            logger.info("")
            logger.info("*" * 50)
            logger.info("")
            return ellipse_contour_pairs, free_edges

        current_pairs = ellipse_contour_pairs[:]
        remaining_free = free_edges[:]

        absorption_map = {}  # edge_id -> (best_pair_idx, best_ratio)

        # Step 1: Find best ellipse for each free edge using annulus coverage
        for pair_idx, (ellipse, _) in enumerate(current_pairs):
            for free_edge in remaining_free:
                edge_id = id(free_edge)

                # Calculate what fraction of the free edge lies inside this ellipse's annulus
                ratio = self._compute_annulus_coverage_ratio(
                    [(ellipse, None)], [free_edge] # type: ignore
                )

                if ratio < self._min_annulus_coverage_thr:
                    continue

                # Keep the ellipse with the highest coverage ratio for this edge
                if edge_id not in absorption_map or ratio > absorption_map[edge_id][1]:
                    absorption_map[edge_id] = (pair_idx, ratio)

        # Step 2: Merge free edges into their best ellipse (absorption)
        absorbed_count = 0
        for edge_id, (best_pair_idx, best_ratio) in absorption_map.items():
            free_edge = next((e for e in remaining_free if id(e) == edge_id), None)
            if free_edge is None:
                continue

            # Absorb the edge into the chosen ellipse
            ellipse, contour = current_pairs[best_pair_idx]
            new_contour = np.vstack([contour, free_edge])

            current_pairs[best_pair_idx] = (ellipse, new_contour)
            remaining_free = [e for e in remaining_free if id(e) != edge_id]
            absorbed_count += 1

        logger.info(f"  * Absorbed {absorbed_count} free edges into existing ellipses")
        logger.info("")

        # Step 3: Final refit of all updated ellipses
        for i in range(len(current_pairs)):
            _, contour = current_pairs[i]
            fitted = self._fit_ellipses_on_contours([contour])
            if fitted:
                current_pairs[i] = fitted[0]

        logger.info(
            f"SUCCESS! Finished free contours absorption. Remaining free: {len(remaining_free)}"
        )
        logger.info("")
        logger.info("*" * 50)
        logger.info("")

        return current_pairs, remaining_free

    def _assign_free_edges(
        self,
        ellipse_contour_pairs: list[tuple[Ellipse, np.ndarray]],
        free_edges: list[np.ndarray],
    ) -> list[tuple[Ellipse, np.ndarray]]:
        """
        Assign remaining free edges to existing ellipses or create new ones.

        Processing order:
            1. Sort free edges by length (longest first).
            2. For each free edge:
                - Rank all existing ellipses by average point-to-ellipse distance.
                - Try to merge with the closest ellipses one by one.
                - Accept merge only if posterior IoU >= merge_iou_ratio_thr * prior IoU.
                - If no ellipse accepts it, create a new ellipse from this edge.
            3. Ranking is dynamically updated after each successful assignment.
        """
        logger.info(
            f"# Starting assignment of {len(free_edges)} free edges to ellipses..."
        )

        if not ellipse_contour_pairs:
            logger.info("")
            logger.warning("Cannot perform free edge assignment: no ellipses available")
            logger.info("")
            logger.info("*" * 50)
            logger.info("")
            return []
        if not free_edges:
            logger.info("")
            logger.warning("Cannot perform free edge aassignment: no free edges left")
            logger.info("")
            logger.info("*" * 50)
            logger.info("")
            return ellipse_contour_pairs

        assigned_pairs = ellipse_contour_pairs[:]

        # Sort free edges by length (longest first)
        remaining_free = sorted(free_edges, key=len, reverse=True)

        for free_edge in remaining_free:
            # Step 1: Rank ellipses by average distance (closest first)
            ranked = []
            for ellipse, _ in assigned_pairs:
                avg_dist = np.mean(
                    self._pointwise_distance_to_ellipse(ellipse, free_edge)
                )
                ranked.append((avg_dist, ellipse))

            ranked.sort(key=lambda x: x[0])  # smallest distance first

            assigned = False

            # Step 2: Try to merge with best ellipses in order
            for avg_dist, best_ellipse in ranked:
                # Find the pair containing this ellipse
                for idx, (existing_ellipse, existing_contour) in enumerate(
                    assigned_pairs
                ):
                    if existing_ellipse != best_ellipse:
                        continue

                    # Early rejection: too far from ellipse (rough distance check)
                    if avg_dist > 3 * existing_ellipse.a:
                        continue

                    prior_iou = self._compute_ellipse_contour_iou(
                        existing_ellipse, existing_contour
                    )

                    merged_contour = np.vstack([existing_contour, free_edge])
                    fitted = self._fit_ellipses_on_contours([merged_contour])
                    if not fitted:
                        continue
                    new_ellipse, _ = fitted[0]

                    posterior_iou = self._compute_ellipse_contour_iou(
                        new_ellipse, merged_contour
                    )

                    if posterior_iou >= self._merge_iou_ratio_thr * prior_iou:
                        # Accept the merge
                        assigned_pairs[idx] = (new_ellipse, merged_contour)
                        assigned = True
                        logger.info(
                            f"  * Assigned free edge ({len(free_edge)} pts) to existing ellipse"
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
                        f"  * Created new ellipse from free edge ({len(free_edge)} pts)"
                    )

        logger.info("")
        logger.info(
            f"SUCCESS! Assignment finished. Current # of ellipses: {len(assigned_pairs)}"
        )
        logger.info("")
        logger.info("*" * 50)
        logger.info("")

        return assigned_pairs

    def _filter_tiny_ellipses(
        self,
        ellipse_contour_pairs: list[tuple[Ellipse, np.ndarray]],
    ) -> list[tuple[Ellipse, np.ndarray]]:
        """
        Remove really tiny ellipses (likely noise or artifacts).

        An ellipse is considered tiny if its area < min_ellipse_area_ratio_thr * average_area
        of all ellipses.
        """
        logger.info("# Filtering out tiny ellipses...")

        if not ellipse_contour_pairs:
            logger.info("")
            logger.warning("Cannot perform free edge assignment: no ellipses available")
            logger.info("")
            logger.info("*" * 50)
            logger.info("")
            return []

        # Step 1: Calculate areas of all ellipses
        areas = [np.pi * ellipse.a * ellipse.b for ellipse, _ in ellipse_contour_pairs]

        if not areas:
            return []

        avg_area = np.mean(areas)
        min_allowed_area = self._min_ellipse_area_ratio_thr * avg_area

        logger.info(
            f"  * Average ellipse area={avg_area:.2f} px^2, "
            f"minimum allowed={min_allowed_area:.2f} px^2"
        )

        # Step 2: Filter out tiny ellipses
        filtered_pairs = []
        removed_count = 0

        for ellipse, contour in ellipse_contour_pairs:
            area = np.pi * ellipse.a * ellipse.b
            if area >= min_allowed_area:
                filtered_pairs.append((ellipse, contour))
            else:
                removed_count += 1

        if removed_count > 0:
            logger.info(
                f"  * Removed {removed_count} tiny ellipses (area < {self._min_ellipse_area_ratio_thr:.2f} of average)"
            )
            logger.info("")
        else:
            logger.info("  * No tiny ellipses found")
            logger.info("")

        logger.info(
            f"SUCCESS! Finished tiny ellipses filtering. Current # of ellipses: {len(filtered_pairs)}"
        )
        logger.info("")
        logger.info("*" * 50)
        logger.info("")

        return filtered_pairs

    def detect(self, edges: list[np.ndarray] | None = None) -> list[Ellipse]:
        """
        Main detection pipeline.
        """
        log_phase_start(
            logger=logger,
            phase_name="Ellipse Detection",
            description="Initial fitting + merging + absorption + final filtering",
        )

        if edges is None:
            logger.error("No edges provided")
            raise ValueError("No edges provided")

        # Step 1: Initial ellipse fitting on longest contours
        ellipse_contour_pairs, free_edges = self._fit_initial_ellipses(edges)

        # Step 2: Merge ellipses with high overlap
        ellipse_contour_pairs = self._merge_contours_by_ellipse_overlap(
            ellipse_contour_pairs
        )

        # Step 3: Merge small nearby ellipses
        ellipse_contour_pairs = self._merge_small_ellipses_by_area_and_distance(
            ellipse_contour_pairs
        )

        # Step 4: Merge ellipses with high overlap (again)
        ellipse_contour_pairs = self._merge_contours_by_ellipse_overlap(
            ellipse_contour_pairs
        )

        # Step 5: Absorb free edges using annulus coverage test
        ellipse_contour_pairs, free_edges = self._absorb_free_edges_via_annulus(
            ellipse_contour_pairs, free_edges
        )

        # Step 6: Check if most ellipses have already been found (early stopping)
        if (
            self._compute_annulus_coverage_ratio(ellipse_contour_pairs, edges)
            > self._final_coverage_thr
        ):
            # Final cleanup: remove tiny ellipses
            ellipse_contour_pairs = self._filter_tiny_ellipses(ellipse_contour_pairs)
            final_ellipses = [ellipse for ellipse, _ in ellipse_contour_pairs]

            logger.info("SUCCESS! Ellipse detection completed!")
            logger.info(f"         # of ellipses detected: {len(final_ellipses)}")
            logger.info("")

            return final_ellipses

        # Step 7: Assign remaining free edges using distance + IoU validation
        ellipse_contour_pairs = self._assign_free_edges(
            ellipse_contour_pairs, free_edges
        )

        # Step 8: Merge ellipses with high overlap (again)
        ellipse_contour_pairs = self._merge_contours_by_ellipse_overlap(
            ellipse_contour_pairs
        )

        # Step 9: Final cleanup: remove tiny ellipses
        ellipse_contour_pairs = self._filter_tiny_ellipses(ellipse_contour_pairs)

        # Final result
        final_ellipses = [ellipse for ellipse, _ in ellipse_contour_pairs]

        logger.info("SUCCESS! Ellipse detection completed!")
        logger.info(f"         # of ellipses detected: {len(final_ellipses)}")
        logger.info("")

        return final_ellipses
