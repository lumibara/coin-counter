"""
Coin Classification - Classify detected ellipses into coin denominations.

Receives the original image and a list of detected ellipses, then assigns
each ellipse a coin type (or rejects it).

Ellipses are tuples in skimage EllipseModel format: (xc, yc, a, b, theta)
"""

import cv2
import numpy as np
from scipy.spatial.distance import jensenshannon

from common.logger import log_phase_start, setup_logger
from common.paths import get_template_paths

logger = setup_logger(__name__)


def _extract_crop(image, ellipse):
    """
    Cut the axis-aligned patch that bounds one ellipse, plus a few pixels
    of padding so a later warp does not sample off the edge.

    Args:
        image:   BGR image
        ellipse: (xc, yc, a, b, theta)
        pad:     extra pixels around the ellipse bounds

    Returns:
        (crop, local_ellipse) or None if the ellipse falls outside the image.
        local_ellipse is (xc, yc, a, b, theta) in crop coordinates.
    """
    xc, yc, a, b, theta = ellipse
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    # Step 1: Axis-aligned half-extents of the rotated ellipse
    half_w = np.sqrt((a * cos_t) ** 2 + (b * sin_t) ** 2)
    half_h = np.sqrt((a * sin_t) ** 2 + (b * cos_t) ** 2)

    # Step 2: Integer bounds, clipped to the image
    h, w = image.shape[:2]
    x0 = max(0, int(np.floor(xc - half_w)))
    y0 = max(0, int(np.floor(yc - half_h)))
    x1 = min(w, int(np.ceil(xc + half_w)))
    y1 = min(h, int(np.ceil(yc + half_h)))

    if x1 <= x0 or y1 <= y0:
        logger.warning(
            f"  Ellipse at ({xc:.1f}, {yc:.1f}) is outside the image, crop skipped."
        )
        return None

    # Step 3: Cut the patch and shift the ellipse into crop coordinates
    crop = image[y0:y1, x0:x1].copy()
    local_ellipse = (xc - x0, yc - y0, a, b, theta)
    logger.info(
        f"  Crop at ({xc:.1f}, {yc:.1f}): "
        f"bounds=({x0}, {y0})-({x1}, {y1}), size={crop.shape[1]}x{crop.shape[0]}"
    )

    return crop, local_ellipse, (x0, y0)


def _mask_overlaps(crop, origin, ellipse, others):
    """
    Zero pixels of this crop that fall inside any other ellipse.
    origin is (x0, y0) of the crop in the original image.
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


def extract_crops(image, ellipses):
    """
    Cut one patch per ellipse. Ellipses that fall outside the image are skipped.

    Returns crops and the same ellipses expressed in crop coordinates,
    so a later warp does not need the original image frame.

    First of the three classification stages.
    """
    log_phase_start(
        logger=logger,
        phase_name="Coin Classification (1/3): Cropping",
        description="Cutting one patch per detected ellipse.",
    )

    logger.info(f"# Cropping {len(ellipses)} ellipse(s)...")

    crops = []
    local_ellipses = []
    for ellipse in ellipses:
        result = _extract_crop(image, ellipse)
        if result is None:
            continue
        crop, local_ellipse, origin = result
        crop = _mask_overlaps(crop, origin, ellipse, ellipses)
        crops.append(crop)
        local_ellipses.append(local_ellipse)

    skipped = len(ellipses) - len(crops)
    if skipped:
        logger.warning(f"  Skipped {skipped} ellipse(s) outside the image.")

    logger.info(f"SUCCESS! Extracted {len(crops)} crop(s).")
    logger.info("")

    return crops, local_ellipses


class CoinClassifier:
    def __init__(self, size=100):
        self._size = size
        self._angles = tuple(range(0, 360, 5))
        self._inner_frac = 0.7
        self._annulus_inner = 0.85
        self._annulus_outer = 0.95
        self._templates = self._load_templates()

    def _load_templates(self):
        """
        Soft digit templates, kept exactly as saved.
        Never passed through the sigmoid.
        """
        templates = []
        for path in get_template_paths():
            if not path.exists():
                logger.warning(f"  No soft template: {path}")
                continue
            template = np.load(path).astype(np.float32)
            if template.shape[0] != self._size or template.shape[1] != self._size:
                template = cv2.resize(template, (self._size, self._size), interpolation=cv2.INTER_AREA)
            templates.append((path.stem, template))
            logger.info(f"  Loaded soft template: {path.stem}")
        logger.info(f"  {len(templates)} soft template(s) ready.")
        logger.info("")
        return templates

    def _warp(self, crop, ellipse):
        """
        Warp one crop so its ellipse becomes a circle of the canonical size.

        ellipse is in crop coordinates: (xc, yc, a, b, theta)
        """
        xc, yc, a, b, theta = ellipse
        radius = self._size / 2.0
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        # Ellipse is a little larger than the metal. Scale so the coin
        # fills the canvas and the 0.95 ring sits inside the edge.
        scale_x = radius / max(0.95 * a, 1.0)
        scale_y = radius / max(0.95 * b, 1.0)

        # Step 1: Affine map, ellipse -> circle
        M = np.array(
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
            M,
            (self._size, self._size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )

        # Step 2: Mask to the circle so crop corners stay out
        mask = np.zeros((self._size, self._size), np.uint8)
        cv2.circle(
            mask, (self._size // 2, self._size // 2), self._size // 2, 255, -1
        )
        warped = cv2.bitwise_and(warped, warped, mask=mask)

        return warped

    def _rotate(self, image, angle):
        """
        Rotate a centered coin by angle degrees.
        """
        center = (self._size / 2.0, self._size / 2.0)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(image, M, (self._size, self._size))

    def _magnitude_map(self, gray):
        """
        Weighted pattern in [0, 1].

        Interior (0.9 of the radius) sets the scale and the Normal
        transform. Everything outside that range is clipped.
        """
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx * gx + gy * gy)

        # Step 1: Scale by the interior std
        h, w = mag.shape
        yy, xx = np.indices(mag.shape)
        r = np.sqrt((yy - h / 2.0) ** 2 + (xx - w / 2.0) ** 2)
        interior = r <= 0.9 * (min(h, w) / 2.0)
        scale = float(np.std(mag[interior])) + 1e-8
        x = mag / scale

        # Step 2: Sigmoid around the interior median.
        # Below it falls toward 0, above it rises toward 1.
        center = float(np.median(x[interior]))
        steepness = 4.0
        mag = 1.0 / (1.0 + np.exp(-steepness * (x - center)))

        return mag.astype(np.float32)

    def _region_histograms(self, warped):
        """
        Channel histograms of two regions of the warped coin.

        Inner: circle of radius _inner_frac * size/2
        Outer: annulus from _annulus_inner to _annulus_outer

        Returns (inner, outer), each a (3, bins) array in BGR order.
        """
        gray_shape = warped.shape[:2]
        yy, xx = np.indices(gray_shape)
        c = self._size / 2.0
        r = np.sqrt((yy - c) ** 2 + (xx - c) ** 2)
        radius = c
        inner_mask = r <= self._inner_frac * radius
        outer_mask = (r >= self._annulus_inner * radius) & (r <= self._annulus_outer * radius)

        bins = 32

        # HSV on the same separately blurred regions
        hsv = cv2.cvtColor(warped, cv2.COLOR_BGR2HSV)

        def blur_region_hsv(mask, ksize=21):
            region = hsv.copy()
            if not np.any(mask):
                return region
            mean_color = hsv[mask].mean(axis=0)
            region[~mask] = mean_color
            return cv2.GaussianBlur(region, (ksize, ksize), 0)

        def hists_hsv(mask):
            blurred = blur_region_hsv(mask)
            out = np.zeros((3, bins), np.float32)
            ranges = ((0, 180), (0, 256), (0, 256))  # H, S, V
            for ch, (lo, hi) in enumerate(ranges):
                values = blurred[:, :, ch][mask]
                if values.size == 0:
                    continue
                hist, _ = np.histogram(values, bins=bins, range=(lo, hi))
                total = float(hist.sum()) + 1e-8
                out[ch] = hist / total
            return out

        return hists_hsv(inner_mask), hists_hsv(outer_mask)

    def _hue_saturation_gap(self, hist_inner_hsv, hist_outer_hsv):
        """
        Difference of the S-channel peaks, inner circle minus rim.
        """
        bins = hist_inner_hsv.shape[1]
        centers = np.linspace(0, 256, bins, endpoint=False) + 128.0 / bins

        h_inner = centers[int(np.argmax(hist_inner_hsv[0]))]
        h_outer = centers[int(np.argmax(hist_outer_hsv[0]))]

        s_inner = centers[int(np.argmax(hist_inner_hsv[1]))]
        s_outer = centers[int(np.argmax(hist_outer_hsv[1]))]

        return float(h_inner - h_outer), float(s_inner - s_outer)

    def _interior_mask(self):
        """
        Disk of 0.95 of the radius. The outer rim is excluded.
        """
        yy, xx = np.indices((self._size, self._size))
        c = self._size / 2.0
        r = np.sqrt((yy - c) ** 2 + (xx - c) ** 2)
        return (r <= 0.95 * c).astype(np.float32)

    def _correlate(self, target, template):
        """
        Normalized cross-correlation on the interior.
        template is the raw soft map, in [0, 1].
        """
        region = self._interior_mask() > 0
        t = target[region].astype(np.float64)
        s = template[region].astype(np.float64)
        t -= t.mean()
        s -= s.mean()
        denom = np.sqrt((t * t).sum() * (s * s).sum()) + 1e-8
        return abs(float((t * s).sum() / denom))

    def _refine_angle(self, angles, scores):
        """
        Parabola through the peak and its two neighbours.
        Returns the vertex angle. The caller rescores there.
        """
        i = int(np.argmax(scores))
        if i == 0 or i == len(scores) - 1:
            return angles[i]
        y0, y1, y2 = scores[i - 1], scores[i], scores[i + 1]
        denom = y0 - 2.0 * y1 + y2
        if denom == 0.0:
            return angles[i]
        delta = 0.5 * (y0 - y2) / denom
        step = angles[1] - angles[0]
        return angles[i] + delta * step

    def _match(self, crop, ellipse, warped, only_euro=False):
        """
        Rotate each reference through 72 angles and score it against
        the query gradient field.

        Returns the best name/score and a score per reference.
        """
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        target = self._magnitude_map(gray)
        best_name, best_score = None, -1.0
        names, scores, angle_scores, best_angles, aligned_refs = [], [], [], [], []

        templates = {name: template for name, template in self._templates}
        euro = {"1euro", "2euro"}
        for name, _ in self._templates:
            if only_euro and name not in euro:
                continue
            if only_euro is False and name in euro:
                continue
            template = templates.get(name)
            if template is None:
                continue
            # template = self._magnitude_map(template)
            per_angle = []
            for angle in self._angles:
                rotated = self._rotate(template, angle)
                per_angle.append(self._correlate(target, rotated))

            ref_best = max(per_angle) if per_angle else 0.0
            best_angle = round(self._refine_angle(self._angles, per_angle), 2) if per_angle else 0

            template_aligned = self._rotate(template, best_angle)
            ref_best = self._correlate(target, template_aligned)

            target_filtered = target * template_aligned

            names.append(name)
            scores.append(ref_best)
            angle_scores.append(per_angle)
            best_angles.append(best_angle)
            aligned_refs.append(target_filtered)
            logger.info(f"    {name}: peak={ref_best:.3f} @ {best_angle} deg")
            if ref_best > best_score:
                best_name, best_score = name, ref_best

        return best_name, best_score, names, scores, angle_scores, best_angles, aligned_refs

    def _classify_one(self, crop, ellipse):
        """
        Classification pipeline for a single coin.

        ellipse is in crop coordinates: (xc, yc, a, b, theta)
        """
        # Step 1: Warp the ellipse to a canonical circle
        warped = self._warp(crop, ellipse)
        logger.info(f"  Warped to {warped.shape[1]}x{warped.shape[0]}")
        hist_inner_hsv, hist_outer_hsv = self._region_histograms(warped)

        # Step 2: bimetallic coins have a large saturation gap
        h_gap, s_gap = self._hue_saturation_gap(hist_inner_hsv, hist_outer_hsv)
        only_euro = abs(h_gap) > 23 or abs(s_gap) > 23
        if only_euro:
            logger.info(f"  Saturation gap {h_gap:.1f} > 23 or {s_gap}, testing 1euro and 2euro only")

        # Step 2: 72-angle shallow correlation of magnitude maps
        name, score, names, scores, angle_scores, best_angles, aligned_refs = self._match(crop, ellipse, warped, only_euro=only_euro)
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
            "map": self._magnitude_map(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)),
            "hist_inner_hsv": hist_inner_hsv,
            "hist_outer_hsv": hist_outer_hsv,
            "region_fracs": (self._inner_frac, self._annulus_inner, self._annulus_outer),
        }

    def classify(self, crops, ellipses):
        """
        Classify each detected ellipse from its prepared crop.

        Args:
            crops:    list of BGR patches, one per ellipse
            ellipses: list of (xc, yc, a, b, theta) in crop coordinates

        Returns:
            list of classification results
        """
        log_phase_start(
            logger=logger,
            phase_name="Coin Classification (3/3): Matching",
            description="Classifying detected ellipses into coin denominations.",
        )

        n = len(crops)
        logger.info(f"# Classifying {n} coin(s)...")

        coins = []
        for i, (crop, ellipse) in enumerate(zip(crops, ellipses), start=1):
            xc, yc = ellipse[0], ellipse[1]
            logger.info(f"# Coin {i}/{n} at crop ({xc:.1f}, {yc:.1f})")
            coins.append(self._classify_one(crop, ellipse))

        logger.info(f"SUCCESS! Classified {n} coin(s).")
        logger.info("")
        
        return coins
