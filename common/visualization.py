"""
Pipeline Visualizer - Multi-panel visualization of the coin detection pipeline.

Produces a two-row figure:
    Row 1: original image, denoised image, extracted edges
    Row 2: detected ellipses (each in a distinct color)
           Later: unwrapped coins + probability histograms + classification results
"""

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb

from common.logger import log_phase_start, setup_logger
from common.paths import get_outputs_dir

logger = setup_logger(__name__)


class PipelineVisualizer:
    def __init__(self, original_img, denoised_img, edges, ellipses, image_name):
        """
        Initialize the pipeline visualizer.

        Args:
            original_img:   BGR image loaded by OpenCV
            denoised_img:   Preprocessed image (BGR)
            edges:          List of contours (np.ndarray)
            ellipses:       List of (xc, yc, a, b, theta) tuples
            image_name:     Stem used for the saved figure filename
        """
        self._original_img = original_img
        self._denoised_img = denoised_img
        self._edges = edges
        self._ellipses = ellipses
        self._image_name = image_name

        self._ellipse_colors = [
            "deepskyblue",
            "tab:orange",
            "lime",
            "tab:red",
            "tab:purple",
            "gold",
            "tab:cyan",
            "magenta",
            "tab:green",
            "coral",
        ]

    def _named_color_to_bgr(self, color_name):
        """
        Convert a matplotlib color name to an OpenCV BGR tuple (0-255).
        """
        r, g, b = to_rgb(color_name)
        return (int(b * 255), int(g * 255), int(r * 255))

    def _prepare_contours(self, edges):
        """
        Convert edge detector output to the format OpenCV drawContours expects.

        Input:  list of float32 arrays of shape (N, 2)
        Output: list of int32 arrays of shape (N, 1, 2), empty ones removed
        """
        prepared = []
        if not edges:
            return prepared

        for c in edges:
            if c is None:
                continue
            arr = np.asarray(c)
            if arr.size == 0 or arr.ndim == 0:
                continue

            # Flatten to (N, 2) point list
            pts = arr.reshape(-1, 2)
            if len(pts) == 0:
                continue

            # int32 and shape (N, 1, 2)
            pts = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
            prepared.append(pts)

        return prepared

    def _draw_edges(self):
        """
        Draw extracted contours on a copy of the original image.
        """
        overlay_img = self._denoised_img.copy()

        # Step 1: Normalize contours for OpenCV
        valid_edges = self._prepare_contours(self._edges)
        if not valid_edges:
            return overlay_img

        # Step 2: Draw
        cv2.polylines(
            overlay_img,
            valid_edges,
            isClosed=False,
            color=(255, 255, 255),
            thickness=2,
        )

        return overlay_img

    def _draw_ellipses(self):
        """
        Draw each detected ellipse in a distinct color.
        """
        overlay = self._original_img.copy()
        if not self._ellipses:
            return overlay

        for i, ellipse in enumerate(self._ellipses):
            xc, yc, a, b, theta = ellipse
            color_name = self._ellipse_colors[i % len(self._ellipse_colors)]
            color = self._named_color_to_bgr(color_name)

            # skimage EllipseModel returns theta in radians; OpenCV expects degrees
            angle_deg = float(np.degrees(theta))

            cv2.ellipse(
                img=overlay,
                center=(round(xc), round(yc)),
                axes=(round(a), round(b)),
                angle=angle_deg,
                startAngle=0,
                endAngle=360,
                color=color,
                thickness=2,
            )

        return overlay

    def show(self):
        """
        Build and display the two-row pipeline visualization.
        """
        log_phase_start(
            logger=logger,
            phase_name="Visualization",
            description="Building two-row pipeline figure.",
        )

        logger.info("# Starting drawing...")

        # Step 1: Prepare overlay images
        edges_overlay = self._draw_edges()
        ellipses_overlay = self._draw_ellipses()

        # Step 2: Convert BGR -> RGB for matplotlib
        original_rgb = cv2.cvtColor(self._original_img, cv2.COLOR_BGR2RGB)
        denoised_rgb = cv2.cvtColor(self._denoised_img, cv2.COLOR_BGR2RGB)
        edges_rgb = cv2.cvtColor(edges_overlay, cv2.COLOR_BGR2RGB)
        ellipses_rgb = cv2.cvtColor(ellipses_overlay, cv2.COLOR_BGR2RGB)

        # Step 3: Create figure with 2 rows (GridSpec keeps the layout clean)
        fig = plt.figure(figsize=(10, 8))
        fig.suptitle(f"Pipeline visualization — {self._image_name}", fontsize=14)

        gs = fig.add_gridspec(
            2,
            3,
            height_ratios=[1, 1],
            hspace=0.12,
            wspace=0.03,
            top=0.90,
            bottom=0.02,
            left=0.02,
            right=0.98,
        )
        ax_orig = fig.add_subplot(gs[0, 0])
        ax_denoised = fig.add_subplot(gs[0, 1])
        ax_edges = fig.add_subplot(gs[0, 2])
        ax_ellipses = fig.add_subplot(gs[1, 1])

        # Step 4: Fill panels
        ax_orig.imshow(original_rgb)
        ax_orig.set_title("Original", pad=2)
        ax_orig.axis("off")

        ax_denoised.imshow(denoised_rgb)
        ax_denoised.set_title("Denoised", pad=2)
        ax_denoised.axis("off")

        ax_edges.imshow(edges_rgb)
        ax_edges.set_title(f"Edges ({len(self._edges)})", pad=2)
        ax_edges.axis("off")

        ax_ellipses.imshow(ellipses_rgb)
        ax_ellipses.set_title(f"Detected ellipses ({len(self._ellipses)})", pad=2)
        ax_ellipses.axis("off")

        # Step 5: Save figure
        save_path = get_outputs_dir() / f"{self._image_name}_visualization.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"  Saved to: {save_path}")
        logger.info("")

        logger.info("SUCCESS! Visualization completed!")
        logger.info("")
        logger.info("*" * 50)
        logger.info("")
