"""
Build a soft template from each reference photo.

For every photo:

    1. Sigmoid magnitude map of the raw image.
    2. Shift, rotate and stretch that map on an explicit grid.
    3. Average the grid with a multivariate Normal, mu = 0, so the
       center of the box counts more than its corners.
    4. Scale the average to [0, 1].

The range given for each parameter is its 3 sigma.
Writes <name>.npy and <name>.png into the output folder.
"""

import argparse
import sys
from itertools import product
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.coins import DENOMINATIONS
from common.paths import get_reference_dir, get_templates_dir

# 3 sigma of each parameter.
DX = 5.0
DY = 5.0
ANGLE = 2.5
ASPECT = 0.1

# Largest allowed step. The grid uses this step, from -3 sigma to 3 sigma.
DX_MAX_STEP = 1.0
DY_MAX_STEP = 1.0
ANGLE_MAX_STEP = 0.5
ASPECT_MAX_STEP = 0.01


def axis(three_sigma, max_step):
    """
    Points from -3 sigma to 3 sigma, spaced by at most max_step.
    """
    return np.round(np.arange(-three_sigma, three_sigma + max_step / 2.0, max_step), 5)


def normal_weight(dx, dy, angle, aspect):
    """
    Multivariate Normal density, independent axes, mu = 0.
    The given range is 3 sigma, so sigma = range / 3.
    """
    sx, sy = DX / 3.0, DY / 3.0
    sa, sp = ANGLE / 3.0, ASPECT / 3.0
    q = (dx / sx) ** 2 + (dy / sy) ** 2 + (angle / sa) ** 2 + (aspect / sp) ** 2
    return np.exp(-0.5 * q)


def magnitude_map(gray):
    """
    Sigmoid magnitude map in [0, 1]. Interior sets the scale.
    """
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.sqrt(gx * gx + gy * gy)

    h, w = magnitude.shape
    yy, xx = np.indices(magnitude.shape)
    radius = np.sqrt((yy - h / 2.0) ** 2 + (xx - w / 2.0) ** 2)
    interior = radius <= 0.9 * (min(h, w) / 2.0)
    scale = float(np.std(magnitude[interior])) + 1e-8
    scaled = magnitude / scale

    center = float(np.median(scaled[interior]))
    mapped = 1.0 / (1.0 + np.exp(-4.0 * (scaled - center)))

    # Outside the coin is background. It must be black, not sigmoid gray.
    disk = np.zeros_like(mapped)
    cv2.circle(disk, (w // 2, h // 2), min(h, w) // 2, 1.0, -1)
    mapped *= disk
    return mapped.astype(np.float32)


def warp(image, dx, dy, angle, aspect):
    """
    Shift, rotate and stretch around the image center.
    """
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    stretch = np.array(
        [
            [aspect, 0.0, center[0] * (1.0 - aspect)],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    stretched = cv2.warpAffine(image, stretch, (w, h))
    rotation = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotation[0, 2] += dx
    rotation[1, 2] += dy
    return cv2.warpAffine(stretched, rotation, (w, h))


def variation_grid():
    """
    Every (dx, dy, angle, aspect) used in the Normal average.
    """
    return list(
        product(
            axis(DX, DX_MAX_STEP),
            axis(DY, DY_MAX_STEP),
            axis(ANGLE, ANGLE_MAX_STEP),
            1.0 + axis(ASPECT, ASPECT_MAX_STEP),
        )
    )


def average_template(gray):
    """
    Normal-weighted average of the magnitude map over the variation grid.
    """
    base = magnitude_map(gray)
    average = np.zeros_like(base)
    weight_sum = 0.0
    for dx, dy, angle, aspect in variation_grid():
        weight = normal_weight(dx, dy, angle, aspect - 1.0)
        average += weight * warp(base, dx, dy, angle, aspect)
        weight_sum += weight

    average /= weight_sum
    average /= float(average.max()) + 1e-8
    return average.astype(np.float32)


def reference_photos(folder):
    """
    PNG photos in folder. Known denominations come first, in DENOMINATIONS.
    """
    by_stem = {path.stem: path for path in folder.glob("*.png")}
    ordered = [by_stem.pop(name) for name in DENOMINATIONS if name in by_stem]
    ordered.extend(by_stem[name] for name in sorted(by_stem))
    return ordered


def save_template(template, folder, name):
    """
    Write <name>.npy and a grayscale <name>.png.
    """
    folder.mkdir(parents=True, exist_ok=True)
    array_path = folder / f"{name}.npy"
    image_path = folder / f"{name}.png"
    np.save(array_path, template)
    cv2.imwrite(str(image_path), (template * 255).astype(np.uint8))
    return array_path, image_path


def main():
    parser = argparse.ArgumentParser(
        description="Average a soft template from each reference photo."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=get_reference_dir(),
        help="Folder of reference photos. Default: data/references",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=get_templates_dir(),
        help="Folder for <name>.npy and <name>.png. Default: data/templates",
    )
    args = parser.parse_args()

    photos = reference_photos(args.input)
    if not photos:
        raise SystemExit(f"no PNG photos in {args.input}")

    grid_size = len(variation_grid())
    for photo in photos:
        gray = cv2.imread(str(photo), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise SystemExit(f"could not read {photo}")
        print(f"{photo.stem}: {gray.shape[1]}x{gray.shape[0]}, {grid_size} variations")
        template = average_template(gray)
        array_path, image_path = save_template(template, args.output, photo.stem)
        print(f"  wrote {array_path}")
        print(f"  wrote {image_path}")


if __name__ == "__main__":
    main()
