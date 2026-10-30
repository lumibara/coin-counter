"""
Soft reference from a raw coin image.

1. Sigmoid magnitude map of the raw image.
2. Explicit grid from -3 sigma to 3 sigma, step at most MAX_STEP.
3. Average weighted by a multivariate Normal, mu = 0, so the
   center of the box counts more than its corners.

The range given for each parameter is its 3 sigma.
"""

from itertools import product
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

# --- hardcoded -----------------------------------------------------------

IMAGE = Path("refs_default_legacy/2euro.png")
OUT = Path("refs_legacy_soft/2euro_test")

# 3 sigma of each parameter.
DX = 5.0
DY = 5.0
ANGLE = 2.5
ASPECT = 0.1

# Largest allowed step. The grid uses this step, from -3s to 3s.
DX_MAX_STEP = 1.0
DY_MAX_STEP = 1.0
ANGLE_MAX_STEP = 0.5
ASPECT_MAX_STEP = 0.01

# -------------------------------------------------------------------------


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
    mag = np.sqrt(gx * gx + gy * gy)

    h, w = mag.shape
    yy, xx = np.indices(mag.shape)
    r = np.sqrt((yy - h / 2.0) ** 2 + (xx - w / 2.0) ** 2)
    interior = r <= 0.9 * (min(h, w) / 2.0)
    scale = float(np.std(mag[interior])) + 1e-8
    x = mag / scale

    center = float(np.median(x[interior]))
    mag = 1.0 / (1.0 + np.exp(-4.0 * (x - center)))

    # Outside the coin is background. It must be black, not sigmoid gray.
    disk = np.zeros_like(mag)
    cv2.circle(disk, (w // 2, h // 2), min(h, w) // 2 + 0, 1.0, -1)
    mag *= disk
    return mag.astype(np.float32)


def warp(image, dx, dy, angle, aspect):
    """
    Shift, rotate and stretch around the image center.
    """
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    M = np.array(
        [
            [aspect, 0.0, center[0] * (1.0 - aspect)],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    stretched = cv2.warpAffine(image, M, (w, h))
    R = cv2.getRotationMatrix2D(center, angle, 1.0)
    R[0, 2] += dx
    R[1, 2] += dy
    return cv2.warpAffine(stretched, R, (w, h))


def main():
    image = cv2.imread(str(IMAGE), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise SystemExit(f"could not read {IMAGE}")
    base = magnitude_map(image)

    grid = list(product(
        axis(DX, DX_MAX_STEP),
        axis(DY, DY_MAX_STEP),
        axis(ANGLE, ANGLE_MAX_STEP),
        1.0 + axis(ASPECT, ASPECT_MAX_STEP),
    ))
    print(f"{base.shape[1]}x{base.shape[0]}, {len(grid)} variations")

    average = np.zeros_like(base)
    weight_sum = 0.0
    for dx, dy, angle, aspect in grid:
        w = normal_weight(dx, dy, angle, aspect - 1.0)
        average += w * warp(base, dx, dy, angle, aspect)
        weight_sum += w

    average /= weight_sum
    average /= float(average.max()) + 1e-8

    OUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / "average.png"), (average * 255).astype(np.uint8))
    np.save(OUT / "average.npy", average)

    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(average, cmap="gray", vmin=0, vmax=1)
    ax.set_title(IMAGE.stem)
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.savefig(OUT / "average_figure.png", dpi=120, bbox_inches="tight")
    print(f"wrote {OUT / 'average.png'}")


if __name__ == "__main__":
    main()
