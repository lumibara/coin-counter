"""
Pipeline Visualizer - Multi-panel visualization of the coin detection pipeline.

Produces a two-row figure:
    Row 1: original image, denoised image, extracted edges
    Row 2: detected ellipses (each in a distinct color)
           Later: unwrapped coins + probability histograms + classification results
"""

import cv2
import matplotlib
from matplotlib.patches import Circle
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb

from common.logger import log_phase_start, setup_logger
from common.paths import get_outputs_dir

logger = setup_logger(__name__)


class PipelineVisualizer:
    def __init__(self, original_img, denoised_img, edges, ellipses, image_name, warped=None):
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
        self._warped = warped or []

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

        # Step 3: Two rows.
        #         Row 1: original, denoised, edges
        #         Row 2: ellipses on the left, one warped coin per row on the right
        n_warped = max(len(self._warped), 1)
        fig = plt.figure(figsize=(10, 8))
        fig.suptitle(f"Pipeline visualization — {self._image_name}", fontsize=14)

        outer = fig.add_gridspec(
            2, 1,
            height_ratios=[1, 1],
            hspace=0.12,
            top=0.90,
            bottom=0.02,
            left=0.02,
            right=0.98,
        )
        gs_top = outer[0].subgridspec(1, 3, wspace=0.03)
        gs_bot = outer[1].subgridspec(1, 2, wspace=0.04, width_ratios=[1.4, 1])
        gs_warps = gs_bot[0, 1].subgridspec(n_warped, 3, wspace=0.12, hspace=0.55, width_ratios=[1, 1, 2.2])

        ax_orig = fig.add_subplot(gs_top[0, 0])
        ax_denoised = fig.add_subplot(gs_top[0, 1])
        ax_edges = fig.add_subplot(gs_top[0, 2])
        ax_ellipses = fig.add_subplot(gs_bot[0, 0])

        # Step 4: Fill the top row and the ellipse panel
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

        # Step 5: One warped coin per row, color-matched to its ellipse
        for i in range(n_warped):
            ax = fig.add_subplot(gs_warps[i, 0])
            ax_edges = fig.add_subplot(gs_warps[i, 1])
            ax_hist = fig.add_subplot(gs_warps[i, 2])
            coin = self._warped[i] if i < len(self._warped) else None
            image = coin["image"] if isinstance(coin, dict) else coin
            title = coin.get("name", f"Coin {i + 1}") if isinstance(coin, dict) else f"Coin {i + 1}"
            if image is not None:
                ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            edges = coin.get("edges") if isinstance(coin, dict) else None
            if edges is not None:
                ax_edges.imshow(edges, cmap="gray")
            color = self._ellipse_colors[i % len(self._ellipse_colors)]
            ax.set_title(title, pad=2, color=color, fontsize=9)
            ax.axis("off")
            ax_edges.set_title("edges", fontsize=8, pad=1)
            ax_edges.axis("off")

        # Step 5: Save figure
        save_path = get_outputs_dir() / f"{self._image_name}_visualization.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"  Saved to: {save_path}")
        logger.info("")

        logger.info("SUCCESS! Visualization completed!")
        logger.info("")
        logger.info("*" * 50)
        logger.info("")


class CoinMatchVisualizer:
    """
    Temporary visualizer for coin matching only.

    One row per detected coin:
        warped coin | edges | 8 histograms of score vs angle
    The figure grows with the number of coins.
    """

    def __init__(self, coins, image_name, references=None):
        self._coins = coins or []
        self._image_name = image_name
        self._references = references or []

    def show(self):
        log_phase_start(
            logger=logger,
            phase_name="Coin match visualization",
            description="One row per coin: warp, edges, angle scores.",
        )

        n = max(len(self._coins), 1)
        n_ref = len(self._references)
        # optional reference row, then one row per coin
        fig = plt.figure(figsize=(22, 2.4 * (1 if n_ref else 0) + 3.2 * n))
        fig.suptitle(f"Coin matches — {self._image_name}", fontsize=14)

        if n_ref:
            gs_ref = fig.add_gridspec(
                1, n_ref, top=0.90, bottom=0.90 - 1.6 / (2.4 + 3.2 * n),
                left=0.02, right=0.98, wspace=0.15,
            )
            for j, (name, image) in enumerate(self._references):
                ax = fig.add_subplot(gs_ref[0, j])
                ax.imshow(image, cmap="gray", vmin=0, vmax=1)
                ax.set_title(name, fontsize=8)
                ax.axis("off")

        gs = fig.add_gridspec(
            n, 12,
            width_ratios=[1.2, 1.2, 1.6, 1.6] + [1] * 8,
            wspace=0.25,
            hspace=0.35,
            top=0.92,
            bottom=0.04,
            left=0.02,
            right=0.98,
        )

        for i in range(n):
            coin = self._coins[i] if i < len(self._coins) else None
            ax_img = fig.add_subplot(gs[i, 0])
            ax_mag = fig.add_subplot(gs[i, 1])

            # Step 1: Warped coin and its Gaussianized magnitude map
            image = coin.get("image") if isinstance(coin, dict) else None
            if image is not None:
                ax_img.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                # Inner boundary, then the two annulus boundaries
                h, w = image.shape[:2]
                c = (w / 2.0, h / 2.0)
                radius = min(h, w) / 2.0
                fracs = coin.get("region_fracs", (0.7, 0.85, 0.95)) if isinstance(coin, dict) else (0.7, 0.85, 0.95)
                for frac, color in zip(fracs, ("lime", "orange", "orange")):
                    ax_img.add_patch(Circle(c, frac * radius, fill=False, edgecolor=color, linewidth=0.8))
            mag = coin.get("map") if isinstance(coin, dict) else None
            if mag is not None:
                ax_mag.imshow(mag, cmap="gray", vmin=0, vmax=1)
            ax_img.set_title(coin.get("name", f"coin {i + 1}") if isinstance(coin, dict) else f"coin {i + 1}", fontsize=9)
            ax_img.axis("off")
            ax_mag.set_title("map", fontsize=8)
            ax_mag.axis("off")

            # HSV: same layout, H in [0, 180]
            ax_hsv = fig.add_subplot(gs[i, 2])
            hist_inner_hsv = coin.get("hist_inner_hsv") if isinstance(coin, dict) else None
            hist_outer_hsv = coin.get("hist_outer_hsv") if isinstance(coin, dict) else None
            if hist_inner_hsv is not None and hist_outer_hsv is not None:
                xs_hsv = np.linspace(0, 255, hist_inner_hsv.shape[1])
                colors_hsv = ["tab:orange", "tab:purple", "tab:gray"]
                labels_hsv = ["H", "S", "V"]
                for ch in range(3):
                    ax_hsv.plot(xs_hsv, hist_inner_hsv[ch], color=colors_hsv[ch], linewidth=0.9, label=f"in {labels_hsv[ch]}")
                    ax_hsv.plot(xs_hsv, hist_outer_hsv[ch], color=colors_hsv[ch], linewidth=0.9, linestyle="--", label=f"out {labels_hsv[ch]}")
                    for series in (hist_inner_hsv[ch], hist_outer_hsv[ch]):
                        peak = int(np.argmax(series))
                        value = xs_hsv[peak] * (180 / 255) if ch == 0 else xs_hsv[peak]
                        ax_hsv.annotate(f"{value:.0f}", (xs_hsv[peak], series[peak]), fontsize=5, color=colors_hsv[ch], ha="center", va="bottom")
                ax_hsv.legend(fontsize=5, ncol=2, frameon=False)
            ax_hsv.set_title("HSV inner / outer", fontsize=8)
            ax_hsv.tick_params(labelsize=5)

            # Step 2: Aligned reference edges above the angle histogram
            angle_scores = coin.get("angle_scores") if isinstance(coin, dict) else None
            aligned_refs = coin.get("aligned_refs") if isinstance(coin, dict) else None
            best_angles = coin.get("best_angles") if isinstance(coin, dict) else None
            js_scores = coin.get("js_scores") if isinstance(coin, dict) else None
            names = coin.get("names", []) if isinstance(coin, dict) else []
            if not angle_scores:
                continue
            angles = list(range(0, 5 * len(angle_scores[0]), 5))
            for j, series in enumerate(angle_scores):
                winner = j < len(names) and names[j] == coin.get("name")
                cell = gs[i, 3 + j].subgridspec(2, 1, height_ratios=[1.2, 1], hspace=0.05)
                ax_ref = fig.add_subplot(cell[0, 0])
                ax = fig.add_subplot(cell[1, 0])
                if aligned_refs and j < len(aligned_refs):
                    ax_ref.imshow(aligned_refs[j], cmap="gray", vmin=0, vmax=1)
                angle = best_angles[j] if best_angles and j < len(best_angles) else 0
                title = names[j] if j < len(names) else str(j)
                js = js_scores[j] if js_scores and j < len(js_scores) else None
                label = f"{title} @ {angle} deg" if js is None else f"{title} @ {angle}\nd {js:.3f}"
                ax_ref.set_title(label, fontsize=7, color="tab:orange" if winner else "black")  # aligned soft template
                ax_ref.axis("off")
                ax.plot(angles, series, color="tab:orange" if winner else "tab:gray", linewidth=0.9)
                ax.set_xlim(0, 355)
                ax.set_ylim(bottom=0)
                ax.set_xticks([0, 180, 355])
                ax.tick_params(labelsize=5)

        save_path = get_outputs_dir() / f"{self._image_name}_matches.png"
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
        logger.info(f"  Saved to: {save_path}")
        logger.info("")
        logger.info("SUCCESS! Coin match visualization completed!")
        logger.info("")

