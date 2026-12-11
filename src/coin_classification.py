"""
Coin Classification - Assign a denomination to each detected ellipse.

Pipeline:

    1. Crop
       One axis-aligned patch per ellipse. Pixels inside any other ellipse
       are masked out.

    2. Warp
       The ellipse becomes a circle of a fixed size.

    3. Match
       A large hue or saturation gap keeps only the bimetallic templates.
       The gradient pattern is then correlated against the soft templates.

Ellipses are common.structures.Ellipse.
"""

import cv2
import numpy as np

from common.coins import BIMETALLIC
from common.logger import log_phase_start, setup_logger
from common.paths import get_template_paths
from common.structures import Ellipse

logger = setup_logger(__name__)


def ellipse_box(ellipse: Ellipse) -> list[float]:
    """
    Axis-aligned box around a rotated ellipse, COCO [x, y, w, h] in px.
    """
    xc, yc, a, b, theta = ellipse
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    # The furthest point in x is at sqrt((a cos)^2 + (b sin)^2), in y with sin and cos swapped
    half_w = float(np.hypot(a * cos_t, b * sin_t))
    half_h = float(np.hypot(a * sin_t, b * cos_t))
    return [xc - half_w, yc - half_h, 2 * half_w, 2 * half_h]


def crop_origin(ellipse: Ellipse) -> tuple[int, int]:
    """
    Top-left corner (x0, y0) of the ellipse's crop. The image size only clips
    the right and bottom edges, so the ellipse alone fixes the origin.
    """
    x, y, _, _ = ellipse_box(ellipse)
    return max(0, int(np.floor(x))), max(0, int(np.floor(y)))


def to_crop(ellipse: Ellipse) -> Ellipse:
    """
    The same ellipse in the coordinates of its crop.
    """
    xc, yc, a, b, theta = ellipse
    x0, y0 = crop_origin(ellipse)
    return Ellipse(xc - x0, yc - y0, a, b, theta)


def crop_bounds(ellipse: Ellipse, shape: tuple) -> tuple[int, int, int, int] | None:
    """
    Integer bounds (x0, y0, x1, y1) of the ellipse's box, clipped to an image
    of this shape, or None when the box falls outside the image.
    """
    x, y, w, h = ellipse_box(ellipse)
    height, width = shape[:2]
    x0, y0 = crop_origin(ellipse)
    x1 = min(width, int(np.ceil(x + w)))
    y1 = min(height, int(np.ceil(y + h)))

    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def _extract_crop(
    image: np.ndarray, ellipse: Ellipse
) -> tuple[np.ndarray, tuple[int, int]] | None:
    """
    Cut the axis-aligned patch that bounds one ellipse.

    Returns (crop, origin), or None when the ellipse falls outside the image.
    """
    xc, yc = ellipse[:2]

    # Step 1: Integer bounds of the ellipse's box, clipped to the image
    bounds = crop_bounds(ellipse, image.shape)
    if bounds is None:
        logger.warning(
            f"  Ellipse at ({xc:.1f}, {yc:.1f}) is outside the image, crop skipped."
        )
        return None
    x0, y0, x1, y1 = bounds

    # Step 2: Cut the patch
    crop = image[y0:y1, x0:x1].copy()
    logger.info(
        f"  Crop at ({xc:.1f}, {yc:.1f}): "
        f"bounds=({x0}, {y0})-({x1}, {y1}), size={crop.shape[1]}x{crop.shape[0]}"
    )

    return crop, (x0, y0)


def _mask_overlaps(
    crop: np.ndarray,
    origin: tuple[int, int],
    ellipse: Ellipse,
    others: list[Ellipse],
) -> np.ndarray:
    """
    Zero pixels of this crop that fall inside any other ellipse.
    origin is the crop's top-left corner in the original image.
    """
    x0, y0 = origin
    mask = np.full(crop.shape[:2], 255, np.uint8)

    for other in others:
        if other is ellipse:
            continue
        ox, oy, oa, ob, otheta = other
        center = (int(round(ox - x0)), int(round(oy - y0)))
        axes = (int(round(oa)), int(round(ob)))
        cv2.ellipse(mask, center, axes, np.rad2deg(otheta), 0, 360, 0, -1)

    return cv2.bitwise_and(crop, crop, mask=mask)


def extract_crops(image: np.ndarray, ellipses: list[Ellipse]) -> list[dict]:
    """
    One coin record per ellipse inside the image; ellipses outside it are skipped.

        ellipse    Ellipse in the image; to_crop() gives it in the crop
        crop       the patch, with other ellipses zeroed
    """
    log_phase_start(
        logger=logger,
        phase_name="Coin Classification (1/3): Cropping",
        description="Cutting one patch per detected ellipse.",
    )

    logger.info(f"# Cropping {len(ellipses)} ellipse(s)...")

    coins = []
    for ellipse in ellipses:
        result = _extract_crop(image, ellipse)
        if result is None:
            continue
        crop, origin = result
        coins.append(
            {
                "ellipse": ellipse,
                "crop": _mask_overlaps(crop, origin, ellipse, ellipses),
            }
        )

    skipped = len(ellipses) - len(coins)
    if skipped:
        logger.warning(f"  Skipped {skipped} ellipse(s) outside the image.")

    logger.info(f"SUCCESS! Extracted {len(coins)} crop(s).")
    logger.info("")

    return coins


class CoinClassifier:
    def __init__(self, size: int = 100):
        """
        Initialize the classifier.

        Args:
            size:                       Side of the warped coin, in pixels.
                                          Templates are resized to this square.

        Fixed thresholds, stored on the instance:
            angle_step:                 Rotation grid, in degrees. One sample per step
                                          over a full turn.
            inner_frac:                 Radius of the inner disk, as a fraction of the
                                          coin radius. Its hue and saturation are compared
                                          with the rim.
            annulus_inner:              Inner radius of the rim annulus, same fraction.
                                          The disk and the annulus do not overlap.
            annulus_outer:              Outer radius of the rim annulus.
            pattern_frac:               Disk that sets the scale and the median of the
                                          gradient sigmoid.
            warp_fill:                  The fitted ellipse is larger than the metal, so
                                          each axis is scaled by this fraction. Correlation
                                          uses the same fraction of the canvas radius.
            gap_thr:                    Peak gap, on hue or on saturation, above which
                                          only the 1euro and 2euro templates are scored.
            hist_bins:                  Bins in each of the H, S and V histograms.
            hist_blur:                  Odd Gaussian kernel applied to a region before
                                          its histogram.
            sigmoid_steepness:          Slope of the logistic map on the scaled gradient.
        """
        self._size = size
        self._angle_step = 5
        self._angles = tuple(range(0, 360, self._angle_step))
        self._inner_frac = 0.7
        self._annulus_inner = 0.85
        self._annulus_outer = 0.95
        self._pattern_frac = 0.9
        self._warp_fill = 0.95
        self._gap_thr = 23.0
        self._hist_bins = 32
        self._hist_blur = 21
        self._sigmoid_steepness = 4.0
        self._templates = self._load_templates()

    def _load_templates(self) -> list[tuple[str, np.ndarray]]:
        """
        Soft digit templates, kept as saved. Not passed through the sigmoid.
        """
        templates = []
        for path in get_template_paths():
            if not path.exists():
                logger.warning(f"  No soft template: {path}")
                continue
            template = np.load(path).astype(np.float32)
            if template.shape[0] != self._size or template.shape[1] != self._size:
                template = cv2.resize(
                    template,
                    (self._size, self._size),
                    interpolation=cv2.INTER_AREA,
                )
            templates.append((path.stem, template))
            logger.info(f"  Loaded soft template: {path.stem}")
        logger.info(f"  {len(templates)} soft template(s) ready.")
        logger.info("")
        return templates

    def _warp(self, crop: np.ndarray, ellipse: Ellipse) -> np.ndarray:
        """
        Warp one crop so its ellipse becomes a circle of the canonical size.

        ellipse is in crop coordinates.
        """
        xc, yc, a, b, theta = ellipse
        radius = self._size / 2.0
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        # The fitted ellipse is a little larger than the metal.
        scale_x = radius / max(self._warp_fill * a, 1.0)
        scale_y = radius / max(self._warp_fill * b, 1.0)

        # Step 1: Affine map, ellipse to circle
        transform = np.array(
            [
                [
                    scale_x * cos_t,
                    scale_x * sin_t,
                    -scale_x * (cos_t * xc + sin_t * yc) + radius,
                ],
                [
                    -scale_y * sin_t,
                    scale_y * cos_t,
                    -scale_y * (-sin_t * xc + cos_t * yc) + radius,
                ],
            ],
            dtype=np.float32,
        )
        warped = cv2.warpAffine(
            crop,
            transform,
            (self._size, self._size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )

        # Step 2: Mask to the circle so the crop corners stay out
        mask = np.zeros((self._size, self._size), np.uint8)
        cv2.circle(mask, (self._size // 2, self._size // 2), self._size // 2, 255, -1)

        return cv2.bitwise_and(warped, warped, mask=mask)

    def _rotate(self, image: np.ndarray, angle: float) -> np.ndarray:
        """
        Rotate a centered coin by angle degrees.
        """
        center = (self._size / 2.0, self._size / 2.0)
        transform = cv2.getRotationMatrix2D(center, angle, 1.0)

        return cv2.warpAffine(image, transform, (self._size, self._size))

    def _magnitude_map(self, gray: np.ndarray) -> np.ndarray:
        """
        Gradient magnitude in [0, 1], scaled on the interior and passed through a sigmoid.
        """
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        magnitude = np.sqrt(gx * gx + gy * gy)

        # Step 1: Scale by the interior standard deviation
        h, w = magnitude.shape
        yy, xx = np.indices(magnitude.shape)
        radius = np.sqrt((yy - h / 2.0) ** 2 + (xx - w / 2.0) ** 2)
        interior = radius <= self._pattern_frac * (min(h, w) / 2.0)
        scale = float(np.std(magnitude[interior])) + 1e-8
        scaled = magnitude / scale

        # Step 2: Sigmoid around the interior median
        center = float(np.median(scaled[interior]))
        mapped = 1.0 / (1.0 + np.exp(-self._sigmoid_steepness * (scaled - center)))

        return mapped.astype(np.float32)

    def _hsv_histograms(self, hsv: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Normalized H, S, V histograms of one masked region.
        The region is filled with its mean colour and blurred first.
        """
        region = hsv.copy()
        if np.any(mask):
            region[~mask] = hsv[mask].mean(axis=0)
            blur = self._hist_blur
            region = cv2.GaussianBlur(region, (blur, blur), 0)

        bins = self._hist_bins
        histograms = np.zeros((3, bins), np.float32)
        ranges = ((0, 180), (0, 256), (0, 256))

        for channel, (low, high) in enumerate(ranges):
            values = region[:, :, channel][mask]
            if values.size == 0:
                continue
            hist, _ = np.histogram(values, bins=bins, range=(low, high))
            histograms[channel] = hist / (float(hist.sum()) + 1e-8)

        return histograms

    def _region_histograms(self, warped: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Inner-circle and rim histograms, each (3, bins) in H, S, V order.
        """
        yy, xx = np.indices(warped.shape[:2])
        center = self._size / 2.0
        radius = np.sqrt((yy - center) ** 2 + (xx - center) ** 2)
        inner = radius <= self._inner_frac * center
        outer = (radius >= self._annulus_inner * center) & (
            radius <= self._annulus_outer * center
        )

        hsv = cv2.cvtColor(warped, cv2.COLOR_BGR2HSV)

        return self._hsv_histograms(hsv, inner), self._hsv_histograms(hsv, outer)

    def _hue_saturation_gap(
        self, hist_inner: np.ndarray, hist_outer: np.ndarray
    ) -> tuple[float, float]:
        """
        Peak difference, inner circle minus rim, for hue and for saturation.
        """
        bins = hist_inner.shape[1]
        centers = np.linspace(0, 256, bins, endpoint=False) + 128.0 / bins

        hue_inner = centers[int(np.argmax(hist_inner[0]))]
        hue_outer = centers[int(np.argmax(hist_outer[0]))]
        sat_inner = centers[int(np.argmax(hist_inner[1]))]
        sat_outer = centers[int(np.argmax(hist_outer[1]))]

        return float(hue_inner - hue_outer), float(sat_inner - sat_outer)

    def _interior_mask(self) -> np.ndarray:
        """
        Disk covering the coin face. The outer rim is excluded.
        """
        yy, xx = np.indices((self._size, self._size))
        center = self._size / 2.0
        radius = np.sqrt((yy - center) ** 2 + (xx - center) ** 2)

        return (radius <= self._warp_fill * center).astype(np.float32)

    def _correlate(self, target: np.ndarray, template: np.ndarray) -> float:
        """
        Normalized cross-correlation on the interior.
        template is the raw soft map, in [0, 1].
        """
        region = self._interior_mask() > 0
        query = target[region].astype(np.float64)
        reference = template[region].astype(np.float64)
        query -= query.mean()
        reference -= reference.mean()
        denom = np.sqrt((query * query).sum() * (reference * reference).sum()) + 1e-8

        return abs(float((query * reference).sum() / denom))

    def _refine_angle(self, angles: tuple[int, ...], scores: list[float]) -> float:
        """
        Parabola through the peak and its two neighbours.
        Returns the vertex angle.
        """
        peak = int(np.argmax(scores))
        if peak == 0 or peak == len(scores) - 1:
            return float(angles[peak])

        y0, y1, y2 = scores[peak - 1], scores[peak], scores[peak + 1]
        denom = y0 - 2.0 * y1 + y2
        if denom == 0.0:
            return float(angles[peak])

        delta = 0.5 * (y0 - y2) / denom
        step = angles[1] - angles[0]

        return float(angles[peak] + delta * step)

    def _match(self, warped: np.ndarray, only_euro: bool = False):
        """
        Score every template over the angle grid, then rescore at the refined angle.

        only_euro keeps the bimetallic templates and skips the rest.
        Returns the best name and score, the per-template detail, and the query map.
        """
        target = self._magnitude_map(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY))
        best_name, best_score = None, -1.0
        names, scores, angle_scores, best_angles, aligned_refs = [], [], [], [], []

        for name, template in self._templates:
            # The two groups are disjoint: a gap selects 1euro and 2euro, otherwise the rest
            if only_euro and name not in BIMETALLIC:
                continue
            if not only_euro and name in BIMETALLIC:
                continue

            per_angle = [
                self._correlate(target, self._rotate(template, angle))
                for angle in self._angles
            ]
            best_angle = round(self._refine_angle(self._angles, per_angle), 2)
            aligned = self._rotate(template, best_angle)
            score = self._correlate(target, aligned)

            names.append(name)
            scores.append(score)
            angle_scores.append(per_angle)
            best_angles.append(best_angle)
            aligned_refs.append(target * aligned)
            logger.info(f"    {name}: peak={score:.3f} @ {best_angle} deg")
            if score > best_score:
                best_name, best_score = name, score

        return (
            best_name,
            best_score,
            names,
            scores,
            angle_scores,
            best_angles,
            aligned_refs,
            target,
        )

    def _classify_one(self, crop: np.ndarray, ellipse: Ellipse) -> dict:
        """
        Warp one coin, choose the template group, and match it.

        ellipse is in crop coordinates.
        """
        # Step 1: Warp the ellipse to a canonical circle
        warped = self._warp(crop, ellipse)
        logger.info(f"  Warped to {warped.shape[1]}x{warped.shape[0]}")
        hist_inner, hist_outer = self._region_histograms(warped)

        # Step 2: A large hue or saturation gap means a bimetallic coin
        hue_gap, sat_gap = self._hue_saturation_gap(hist_inner, hist_outer)
        only_euro = abs(hue_gap) > self._gap_thr or abs(sat_gap) > self._gap_thr
        if only_euro:
            logger.info(
                f"  Hue gap={hue_gap:.1f}, saturation gap={sat_gap:.1f}, "
                "testing 1euro and 2euro only"
            )

        # Step 3: Correlate the gradient pattern against the templates
        (
            name,
            score,
            names,
            scores,
            angle_scores,
            best_angles,
            aligned_refs,
            magnitude,
        ) = self._match(warped, only_euro=only_euro)
        logger.info(f"  Match: {name}  score={score:.3f}")

        return {
            "name": name,
            "score": score,
            "names": names,
            "scores": scores,
            "angle_scores": angle_scores,
            "best_angles": best_angles,
            "aligned_refs": aligned_refs,
            "image": warped,
            "map": magnitude,
            "hist_inner_hsv": hist_inner,
            "hist_outer_hsv": hist_outer,
            "region_fracs": (
                self._inner_frac,
                self._annulus_inner,
                self._annulus_outer,
            ),
        }

    def classify(self, coins: list[dict]) -> list[dict]:
        """
        Classify each coin record from its "crop" and "ellipse".

        Adds the name, the scores and the match statistics to each record.
        """
        log_phase_start(
            logger=logger,
            phase_name="Coin Classification (3/3): Matching",
            description="Classifying detected ellipses into coin denominations.",
        )

        n = len(coins)
        logger.info(f"# Classifying {n} coin(s)...")

        for i, coin in enumerate(coins, start=1):
            xc, yc = coin["ellipse"][:2]
            logger.info(f"# Coin {i}/{n} centered at ({xc:.1f}, {yc:.1f})")
            coin.update(self._classify_one(coin["crop"], to_crop(coin["ellipse"])))

        logger.info(f"SUCCESS! Classified {n} coin(s).")
        logger.info("")

        return coins
