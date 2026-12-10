"""
Figures for the detection pipeline and for the per-coin match.

PipelineVisualizer takes BGR images. CoinMatchVisualizer takes one
classification dict per coin; the warp image in that dict is BGR.
Both save a PNG under outputs/ and do not open a window.
"""

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle

from common.coins import DENOMINATIONS
from common.logger import log_phase_start, setup_logger
from common.paths import get_outputs_dir

logger = setup_logger(__name__)

_ELLIPSE_COLORS = [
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
_HSV_COLORS = ["tab:orange", "tab:purple", "tab:gray"]
_HSV_LABELS = ["H", "S", "V"]
_REGION_COLORS = ("lime", "orange", "orange")


def _bgr(color_name):
    """
    Matplotlib color name as an OpenCV BGR tuple.
    """
    red, green, blue = to_rgb(color_name)
    return (int(blue * 255), int(green * 255), int(red * 255))


def _contours(edges):
    """
    Edge points as the int32 (N, 1, 2) arrays polylines expects.
    """
    prepared = []
    for edge in edges or []:
        if edge is None:
            continue
        points = np.asarray(edge).reshape(-1, 2)
        if points.size == 0:
            continue
        prepared.append(np.round(points).astype(np.int32).reshape(-1, 1, 2))
    return prepared


def _record(coin):
    """
    A classification result is a dict. Anything else has no fields.
    """
    return coin if isinstance(coin, dict) else {}


def _rgb(image):
    """
    BGR uint8 image as RGB for matplotlib.
    """
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _off(ax, title, **title_kw):
    """
    Title an image axis and hide the frame.
    """
    ax.set_title(title, **title_kw)
    ax.axis("off")


def _max_score_bars(ax, coin, winner_color):
    """
    One bar per denomination. The score is written inside a bar that is tall enough.
    The tallest bar is the winner.
    """
    record = _record(coin)
    by_name = dict(zip(record.get("names") or [], record.get("scores") or []))
    values = [float(by_name.get(name, 0.0)) for name in DENOMINATIONS]
    colors = ["0.75"] * len(values)
    if values and max(values) > 0:
        colors[int(np.argmax(values))] = winner_color

    positions = np.arange(len(DENOMINATIONS))
    ax.bar(positions, values, color=colors, width=0.72)
    ax.set_ylim(0, 1)
    ax.set_xticks(positions)
    ax.set_xticklabels(DENOMINATIONS, rotation=90, fontsize=6, ha="center", va="top")
    ax.tick_params(axis="x", pad=1, length=0)
    ax.yaxis.tick_right()
    ax.tick_params(axis="y", labelsize=6, pad=1)
    ax.set_title("score", fontsize=8, pad=2)

    label_size = 4.5  # two decimals stay inside the bar
    ax.figure.canvas.draw()
    text_px = label_size / 72.0 * ax.figure.dpi
    for position, value in zip(positions, values):
        bar_px = abs(
            np.diff(ax.transData.transform([(0, 0), (0, value)]), axis=0)[0, 1]
        )
        if bar_px < text_px + 7:
            continue
        ax.annotate(
            f"{value:.2f}",
            xy=(position, value),
            xytext=(0, -5),
            textcoords="offset pixels",
            ha="center",
            va="top",
            fontsize=label_size,
            color="black",
            clip_on=True,
        )


def _plot_hsv(ax, coin):
    """
    Inner and outer H, S, V histograms. Hue annotations are on 0-180.
    """
    record = _record(coin)
    inner = record.get("hist_inner_hsv")
    outer = record.get("hist_outer_hsv")
    if inner is None or outer is None:
        return

    xs = np.linspace(0, 255, inner.shape[1])
    for channel in range(3):
        color = _HSV_COLORS[channel]
        label = _HSV_LABELS[channel]
        ax.plot(xs, inner[channel], color=color, linewidth=0.9, label=f"in {label}")
        ax.plot(
            xs,
            outer[channel],
            color=color,
            linewidth=0.9,
            linestyle="--",
            label=f"out {label}",
        )
        for series in (inner[channel], outer[channel]):
            peak = int(np.argmax(series))
            value = xs[peak] * (180 / 255) if channel == 0 else xs[peak]
            ax.annotate(
                f"{value:.0f}",
                (xs[peak], series[peak]),
                fontsize=5,
                color=color,
                ha="center",
                va="bottom",
            )
    ax.legend(fontsize=5, ncol=2, frameon=False)
    ax.tick_params(labelsize=5)


def _region_circles(ax, image, fracs):
    """
    Inner disk and the two rim radii, drawn on the warped coin.
    """
    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)
    radius = min(height, width) / 2.0
    for frac, color in zip(fracs, _REGION_COLORS):
        ax.add_patch(
            Circle(
                center,
                frac * radius,
                fill=False,
                edgecolor=color,
                linewidth=0.8,
            )
        )


def draw_boxes(image, boxes, labels, color="fuchsia"):
    """
    Copy of a BGR image with each COCO [x, y, w, h] box and its label.
    """
    canvas = image.copy()
    bgr = _bgr(color)
    font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2

    for (x, y, w, h), label in zip(boxes, labels):
        x0, y0 = round(x), round(y)
        cv2.rectangle(canvas, (x0, y0), (round(x + w), round(y + h)), bgr, 2)

        # Label on a filled strip above the box, or inside it at the top edge
        (text_w, text_h), _ = cv2.getTextSize(label, font, scale, thickness)
        text_y = max(y0, text_h + 6)
        cv2.rectangle(
            canvas, (x0, text_y - text_h - 6), (x0 + text_w + 4, text_y), bgr, -1
        )
        cv2.putText(
            canvas, label, (x0 + 2, text_y - 4), font, scale, (0, 0, 0), thickness
        )

    return canvas


def _save(fig, name):
    """
    Write the figure under outputs/ and close it.
    """
    path = get_outputs_dir() / name
    fig.savefig(path, dpi=fig.dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"  Saved to: {path}")
    logger.info("")
    return path


class PipelineVisualizer:
    """
    Two-row figure for one image.

    Top: original, denoised, edges.
    Bottom: ellipses, then one row per coin with the warp, the gradient map, and eight score bars.
    """

    def __init__(
        self, original_img, denoised_img, edges, ellipses, image_name, warped=None
    ):
        """
        Args:
            original_img:  BGR image
            denoised_img:  BGR image passed to the edge detector
            edges:         Contours, each an array of (x, y) points
            ellipses:      (xc, yc, a, b, theta) in radians
            image_name:    Stem of the saved file
            warped:        Classification results, one dict per coin
        """
        self._original_img = original_img
        self._denoised_img = denoised_img
        self._edges = edges
        self._ellipses = ellipses
        self._image_name = image_name
        self._warped = warped or []

    def _row_span(self):
        """
        Vertical crop around the ellipses. Edges set the crop when there are no
        ellipses. The full frame is kept when neither was found.
        """
        height = self._original_img.shape[0]
        rows = []
        for _xc, yc, semi_major, semi_minor, theta in self._ellipses or []:
            half = np.hypot(semi_major * np.sin(theta), semi_minor * np.cos(theta))
            rows.extend((yc - half, yc + half))
        if not rows:
            for edge in self._edges or []:
                points = np.asarray(edge).reshape(-1, 2)
                if points.size:
                    rows.extend((points[:, 1].min(), points[:, 1].max()))
        if not rows:
            return 0, height
        pad = 0.04 * height
        top = max(0, int(np.floor(min(rows) - pad)))
        bottom = min(height, int(np.ceil(max(rows) + pad)))
        return top, bottom

    def _draw_edges(self):
        """
        White contours on a copy of the denoised image.
        """
        overlay = self._denoised_img.copy()
        contours = _contours(self._edges)
        if contours:
            cv2.polylines(
                overlay, contours, isClosed=False, color=(255, 255, 255), thickness=2
            )
        return overlay

    def _draw_ellipses(self):
        """
        Each ellipse in its own color, on a copy of the original image.
        """
        overlay = self._original_img.copy()
        for index, (xc, yc, semi_major, semi_minor, theta) in enumerate(
            self._ellipses or []
        ):
            color = _bgr(_ELLIPSE_COLORS[index % len(_ELLIPSE_COLORS)])
            cv2.ellipse(
                overlay,
                (round(xc), round(yc)),
                (round(semi_major), round(semi_minor)),
                float(np.degrees(theta)),
                0,
                360,
                color,
                2,
            )
        return overlay

    def _coin_row(self, fig, grid, index):
        """
        Warp, gradient map, and one bar per denomination for one coin.
        """
        coin = self._warped[index] if index < len(self._warped) else None
        record = _record(coin)
        image = record.get("image") if isinstance(coin, dict) else coin
        title = record.get("name", f"Coin {index + 1}")
        color = _ELLIPSE_COLORS[index % len(_ELLIPSE_COLORS)]

        ax_coin = fig.add_subplot(grid[index, 0])
        ax_map = fig.add_subplot(grid[index, 1])
        ax_scores = fig.add_subplot(grid[index, 2])

        if image is not None:
            ax_coin.imshow(_rgb(image))
        magnitude = record.get("map")
        if magnitude is not None:
            ax_map.imshow(magnitude, cmap="gray", vmin=0, vmax=1)
        _max_score_bars(ax_scores, coin, color)

        _off(ax_coin, title, pad=2, color=color, fontsize=9)
        _off(ax_map, "map", fontsize=8, pad=1)

    def show(self):
        """
        Save outputs/<image>_visualization.png.
        """
        log_phase_start(
            logger=logger,
            phase_name="Visualization",
            description="Building two-row pipeline figure.",
        )
        logger.info("# Starting drawing...")

        n_coins = max(len(self._warped), 1)
        y0, y1 = self._row_span()
        span = max(y1 - y0, 1)
        width = self._original_img.shape[1]
        top_h = 10.0 * (span / width) / 3.0
        bottom_h = 1.15 * n_coins
        fig = plt.figure(figsize=(10, top_h + bottom_h + 0.7), dpi=150)
        fig.suptitle(f"Pipeline visualization — {self._image_name}", fontsize=14)

        outer = fig.add_gridspec(
            2,
            1,
            height_ratios=[top_h, bottom_h],
            hspace=0.08,
            top=0.90,
            bottom=0.06,
            left=0.02,
            right=0.98,
        )
        top = outer[0].subgridspec(1, 3, wspace=0.03)
        bottom = outer[1].subgridspec(1, 2, wspace=0.04, width_ratios=[1.4, 1])
        coins = bottom[0, 1].subgridspec(
            n_coins,
            3,
            wspace=0.28,
            hspace=0.55,
            width_ratios=[1, 1, 2.6],
        )

        def cropped(image):
            return image[y0:y1]

        panels = (
            (fig.add_subplot(top[0, 0]), _rgb(cropped(self._original_img)), "Original"),
            (fig.add_subplot(top[0, 1]), _rgb(cropped(self._denoised_img)), "Denoised"),
            (
                fig.add_subplot(top[0, 2]),
                _rgb(cropped(self._draw_edges())),
                f"Edges ({len(self._edges)})",
            ),
            (
                fig.add_subplot(bottom[0, 0]),
                _rgb(cropped(self._draw_ellipses())),
                f"Detected ellipses ({len(self._ellipses)})",
            ),
        )
        for ax, image, title in panels:
            ax.imshow(image)
            _off(ax, title, pad=2)

        for index in range(n_coins):
            self._coin_row(fig, coins, index)

        _save(fig, f"{self._image_name}_visualization.png")
        logger.info("SUCCESS! Visualization completed!")
        logger.info("")
        logger.info("*" * 50)
        logger.info("")


class CoinMatchVisualizer:
    """
    One row per coin: warp, gradient map, HSV, then one cell per template.
    Each cell is the template at its best angle, above the score-versus-angle curve.

    An optional reference row shows the passed templates above the coins.
    The figure grows with the number of coins.
    """

    def __init__(self, coins, image_name, references=None):
        """
        Args:
            coins:        Classification results, one dict per coin
            image_name:   Stem of the saved file
            references:   Optional (name, image) pairs for the top row
        """
        self._coins = coins or []
        self._image_name = image_name
        self._references = references or []

    def _reference_row(self, fig, n_coins):
        """
        Templates passed in, drawn across the top.
        """
        n_ref = len(self._references)
        if n_ref == 0:
            return
        grid = fig.add_gridspec(
            1,
            n_ref,
            top=0.90,
            bottom=0.90 - 1.6 / (2.4 + 3.2 * n_coins),
            left=0.02,
            right=0.98,
            wspace=0.15,
        )
        for index, (name, image) in enumerate(self._references):
            ax = fig.add_subplot(grid[0, index])
            ax.imshow(image, cmap="gray", vmin=0, vmax=1)
            _off(ax, name, fontsize=8)

    def _template_cell(self, fig, cell, coin, index):
        """
        Aligned template above its score-versus-angle curve.
        """
        record = _record(coin)
        names = record.get("names", [])
        angle_scores = record.get("angle_scores") or []
        aligned = record.get("aligned_refs") or []
        best_angles = record.get("best_angles") or []
        js_scores = record.get("js_scores") or []
        if index >= len(angle_scores):
            return

        series = angle_scores[index]
        name = names[index] if index < len(names) else str(index)
        winner = name == record.get("name")
        color = "tab:orange" if winner else "tab:gray"
        angle = best_angles[index] if index < len(best_angles) else 0
        label = f"{name} @ {angle} deg"
        if index < len(js_scores) and js_scores[index] is not None:
            label = f"{name} @ {angle}\nd {js_scores[index]:.3f}"

        ax_ref = fig.add_subplot(cell[0, 0])
        ax_score = fig.add_subplot(cell[1, 0])
        if index < len(aligned):
            ax_ref.imshow(aligned[index], cmap="gray", vmin=0, vmax=1)
        _off(ax_ref, label, fontsize=7, color="tab:orange" if winner else "black")

        angles = list(range(0, 5 * len(series), 5))
        ax_score.plot(angles, series, color=color, linewidth=0.9)
        ax_score.set_xlim(0, 355)
        ax_score.set_ylim(bottom=0)
        ax_score.set_xticks([0, 180, 355])
        ax_score.tick_params(labelsize=5)

    def _coin_row(self, fig, grid, index):
        """
        Warp with the region circles, gradient map, HSV, and one cell per template.
        """
        coin = self._coins[index] if index < len(self._coins) else None
        record = _record(coin)
        ax_coin = fig.add_subplot(grid[index, 0])
        ax_map = fig.add_subplot(grid[index, 1])
        ax_hsv = fig.add_subplot(grid[index, 2])

        image = record.get("image")
        if image is not None:
            ax_coin.imshow(_rgb(image))
            _region_circles(
                ax_coin, image, record.get("region_fracs", (0.7, 0.85, 0.95))
            )
        magnitude = record.get("map")
        if magnitude is not None:
            ax_map.imshow(magnitude, cmap="gray", vmin=0, vmax=1)
        _plot_hsv(ax_hsv, coin)

        _off(ax_coin, record.get("name", f"coin {index + 1}"), fontsize=9)
        _off(ax_map, "map", fontsize=8)
        ax_hsv.set_title("HSV inner / outer", fontsize=8)
        ax_hsv.tick_params(labelsize=5)

        angle_scores = record.get("angle_scores")
        if not angle_scores:
            return
        for template_index in range(len(angle_scores)):
            cell = grid[index, 3 + template_index].subgridspec(
                2,
                1,
                height_ratios=[1.2, 1],
                hspace=0.05,
            )
            self._template_cell(fig, cell, coin, template_index)

    def show(self):
        """
        Save outputs/<image>_matches.png.
        """
        log_phase_start(
            logger=logger,
            phase_name="Coin match visualization",
            description="One row per coin: warp, edges, angle scores.",
        )

        n_coins = max(len(self._coins), 1)
        fig = plt.figure(
            figsize=(22, 2.4 * (1 if self._references else 0) + 3.2 * n_coins),
            dpi=120,
        )
        fig.suptitle(f"Coin matches — {self._image_name}", fontsize=14)
        self._reference_row(fig, n_coins)

        grid = fig.add_gridspec(
            n_coins,
            12,
            width_ratios=[1.2, 1.2, 1.6, 1.6] + [1] * 8,
            wspace=0.25,
            hspace=0.35,
            top=0.92,
            bottom=0.04,
            left=0.02,
            right=0.98,
        )
        for index in range(n_coins):
            self._coin_row(fig, grid, index)

        _save(fig, f"{self._image_name}_matches.png")
        logger.info("SUCCESS! Coin match visualization completed!")
        logger.info("")
