"""
One-off script: turn cropped reference coins into canonical circles.

The GIMP crop already bounds the coin, so the ellipse is the image
rectangle: center at (w/2, h/2), axes = image width/height, angle = 0.

For each PNG it writes:
    <name>.png        color circle, masked, fixed size
    <name>_gray.png   grayscale version of the same circle

It also writes prototypes.npz with per-coin RGB histograms (inner and outer).

Usage:
    python prepare_references.py --input refs_raw --output refs_canon --size 96
"""

import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def warp_to_circle(image, radius):
    """
    Warp the image-bounded ellipse to a circle of the given radius.
    """
    h, w = image.shape[:2]
    xc, yc = w / 2.0, h / 2.0
    a, b = w / 2.0, h / 2.0

    scale_x = radius / a
    scale_y = radius / b

    # Axis-aligned: angle = 0
    M = np.array(
        [
            [scale_x, 0, -scale_x * xc + radius],
            [0, scale_y, -scale_y * yc + radius],
        ],
        dtype=np.float32,
    )

    size = int(2 * radius)
    return cv2.warpAffine(
        image,
        M,
        (size, size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


def circle_mask(size, margin=2):
    mask = np.zeros((size, size), np.uint8)
    cv2.circle(mask, (size // 2, size // 2), size // 2 - margin, 255, -1)
    return mask


def find_metal_boundary(image):
    """
    On a warped coin, find the radius where the inner metal meets the outer ring.

    Uses the median hue and saturation along each radius so numerals and the
    map do not dominate. Searches only the outer half of the coin, where the
    metal join sits. Returns the boundary as a fraction of the coin radius,
    or None if no clear join exists (plain copper/gold).
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    max_r = int(min(cx, cy) - 2)

    n_angles = 180
    hue_med = np.zeros(max_r, np.float32)
    sat_med = np.zeros(max_r, np.float32)
    angles = np.linspace(0, 2 * np.pi, n_angles, endpoint=False)

    for r in range(1, max_r):
        xs = np.clip(np.round(cx + r * np.cos(angles)).astype(int), 0, w - 1)
        ys = np.clip(np.round(cy + r * np.sin(angles)).astype(int), 0, h - 1)
        hue_med[r] = np.median(hsv[ys, xs, 0])
        sat_med[r] = np.median(hsv[ys, xs, 1])

    # Combined signal: hue plus saturation (bimetal join changes both)
    signal = hue_med + 0.5 * sat_med
    signal = cv2.GaussianBlur(signal.reshape(-1, 1), (1, 9), 0).ravel()

    # Metal join is in the outer half; ignore the design in the center
    lo, hi = int(0.55 * max_r), int(0.85 * max_r)
    grad = np.abs(np.diff(signal))
    band = grad[lo:hi]
    if band.size == 0 or band.max() < 2.0:
        return None

    boundary = lo + int(np.argmax(band))
    return boundary / max_r


def ring_masks(size, boundary_frac):
    """
    Inner disk and outer ring.

    boundary_frac: where the inner metal ends, as a fraction of coin radius.
    None → plain coin, use a wide inner disk and a thin outer ring.
    Masks stay off the boundary.
    """
    center = (size // 2, size // 2)
    radius = size // 2 - 2
    inner = np.zeros((size, size), np.uint8)
    outer = np.zeros((size, size), np.uint8)

    if boundary_frac is None:
        inner_r = 0.55
        outer_in, outer_out = 0.70, 0.95
    else:
        inner_r = max(0.35, boundary_frac - 0.08)
        outer_in = min(0.90, boundary_frac + 0.08)
        outer_out = 0.95

    cv2.circle(inner, center, int(radius * inner_r), 255, -1)
    cv2.circle(outer, center, int(radius * outer_out), 255, -1)
    cv2.circle(outer, center, int(radius * outer_in), 0, -1)
    return inner, outer, inner_r, outer_in, outer_out


def rgb_hist(image, mask, bins=64):
    """
    Normalized R, G, B histograms. Returns shape (3, bins), OpenCV order BGR.
    """
    hists = []
    for ch in range(3):
        hist = cv2.calcHist([image], [ch], mask, [bins], [0, 256])
        hist = hist.astype(np.float32).ravel()
        total = hist.sum()
        if total > 0:
            hist /= total
        hists.append(hist)
    return np.stack(hists)


def draw_service(image, size, inner_r, outer_in, outer_out):
    """
    Draw the inner-disk edge and the annulus edges on a copy of the coin.
    """
    vis = image.copy()
    center = (size // 2, size // 2)
    radius = size // 2 - 2
    cv2.circle(vis, center, int(radius * inner_r), (0, 255, 0), 1)
    cv2.circle(vis, center, int(radius * outer_in), (0, 165, 255), 1)
    cv2.circle(vis, center, int(radius * outer_out), (0, 165, 255), 1)
    return vis


def process_one(path, out_dir, size, mask):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        print(f"skip (unreadable): {path.name}")
        return None

    # Step 1: Warp image ellipse -> circle
    canon = warp_to_circle(image, size // 2)
    canon = cv2.bitwise_and(canon, canon, mask=mask)

    # Step 2: Save color + gray
    gray = cv2.cvtColor(canon, cv2.COLOR_BGR2GRAY)
    stem = path.stem
    cv2.imwrite(str(out_dir / f"{stem}.png"), canon)
    cv2.imwrite(str(out_dir / f"{stem}_gray.png"), gray)

    # Step 3: Detect metal join and build masks
    boundary = find_metal_boundary(canon)
    inner, outer, inner_r, outer_in, outer_out = ring_masks(size, boundary)

    # Step 4: Service image
    service = draw_service(canon, size, inner_r, outer_in, outer_out)
    cv2.imwrite(str(out_dir / f"{stem}_service.png"), service)

    # Step 5: Histograms
    tag = f"boundary={boundary:.2f}" if boundary is not None else "plain"
    print(f"{path.name} -> {stem}.png, {stem}_gray.png, {stem}_service.png  ({tag})")
    return rgb_hist(canon, inner), rgb_hist(canon, outer)


def save_histogram_overview(out_dir, names, inners, outers):
    """
    8 rows: canonical coin and R/G/B histograms.
    Solid = inner disk, dashed = outer ring.
    """
    n = len(names)
    fig, axes = plt.subplots(n, 2, figsize=(8, 2.0 * n))
    if n == 1:
        axes = np.array([axes])

    colors = {"B": "tab:blue", "G": "tab:green", "R": "tab:red"}
    # stored as BGR
    order = [(0, "B"), (1, "G"), (2, "R")]
    xs = np.linspace(0, 255, inners[0].shape[1])

    def smooth(hist):
        # 1-D Gaussian smooth so the curves are readable
        k = 5
        kernel = cv2.getGaussianKernel(k, 1.2).ravel()
        return np.convolve(hist, kernel, mode="same")

    for i, name in enumerate(names):
        coin = cv2.cvtColor(cv2.imread(str(out_dir / f"{name}.png")), cv2.COLOR_BGR2RGB)
        axes[i, 0].imshow(coin)
        axes[i, 0].set_title(name)
        axes[i, 0].axis("off")

        ax = axes[i, 1]
        peak_bits = [name]
        for ch, label in order:
            for hist, style, zone in (
                (inners[i][ch], "-", "inner"),
                (outers[i][ch], "--", "outer"),
            ):
                curve = smooth(hist)
                ax.plot(xs, curve, color=colors[label], linestyle=style, label=f"{label} {zone}", linewidth=1.4)
                k = int(np.argmax(curve))
                peak_x = xs[k]
                ax.plot(peak_x, curve[k], "o", color=colors[label], markersize=4)
                ax.annotate(
                    f"{peak_x:.0f}",
                    (peak_x, curve[k]),
                    textcoords="offset points",
                    xytext=(0, 6),
                    ha="center",
                    fontsize=7,
                    color=colors[label],
                )
                peak_bits.append(f"{label} {zone}={peak_x:.0f}")
        print("  ".join(peak_bits))
        ax.set_xlim(0, 255)
        ax.set_xlabel("value")
        ax.set_ylabel("mass")
        ax.legend(fontsize=7, ncol=2, loc="upper right")

    fig.tight_layout()
    path = out_dir / "histograms.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Histogram overview saved to {path}")


def main():
    parser = argparse.ArgumentParser(description="Canonicalize reference coin crops")
    parser.add_argument("--input", required=True, help="Folder with the 8 cropped PNGs")
    parser.add_argument("--output", required=True, help="Folder for canonical circles")
    parser.add_argument("--size", type=int, default=96, help="Output side length in pixels")
    args = parser.parse_args()

    in_dir = Path(args.input)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    order = [
        "1cent", "2cent", "5cent",
        "10cent", "20cent", "50cent",
        "1euro", "2euro",
    ]
    found = {p.stem: p for p in in_dir.glob("*.png") if not p.stem.endswith("_gray")}
    paths = [found[name] for name in order if name in found]
    missing = [name for name in order if name not in found]
    if missing:
        print(f"missing: {', '.join(missing)}")
    if not paths:
        raise SystemExit(f"No PNGs in {in_dir}")

    mask = circle_mask(args.size)
    names, inners, outers = [], [], []

    for path in paths:
        result = process_one(path, out_dir, args.size, mask)
        if result is None:
            continue
        hist_inner, hist_outer = result
        names.append(path.stem)
        inners.append(hist_inner)
        outers.append(hist_outer)

    np.savez(
        out_dir / "prototypes.npz",
        names=np.array(names),
        hist_inner=np.stack(inners),
        hist_outer=np.stack(outers),
    )
    print(f"Done. {len(names)} coins, prototypes saved to {out_dir / 'prototypes.npz'}")
    save_histogram_overview(out_dir, names, inners, outers)


if __name__ == "__main__":
    main()
