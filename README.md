# Coin counter

Find the euro coins in an image, name each one, and print the total in euros.

The pipeline uses only classical computer vision (OpenCV, scikit-image, NumPy) and no learned models. Every threshold is either measured from the image or fixed in code, so a decision can always be traced to a number.

## Installation

This project uses a conda environment named `coin-counter`:

```bash
conda create -n coin-counter python=3.12
conda activate coin-counter
pip install -e .            # pipeline only
pip install -e '.[eval]'    # + evaluation
pip install -e '.[dev]'     # + evaluation + tests
```

## Dataset

The multi-coin images in `data/target/images/` are not in git. They live in a
GitHub release, and git keeps their annotations and checksums. Download them
once (see [`fetch_dataset`](#fetch_dataset)):

```bash
python scripts/fetch_dataset.py
```

Files, versioning and release steps are in [data/target/README.md](data/target/README.md).

## Quickstart

```bash
python run_pipeline.py --image data/target/images/001.jpg
```

The log ends with the detected total:

```
# Total amount: 0.23 euro
```

## Command-line tools

### `run_pipeline`

Count the coins in one image. It estimates the noise, denoises, extracts and
cleans the edges, fits one ellipse per coin, classifies each coin against the
templates in `data/templates/`, and logs the sum. Optional figures are written to
`outputs/`.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `--image` | path | **required** | Input image (`.jpg`, `.png`, or anything else `cv2.imread` reads). Relative to the working directory, or absolute. |
| `--visualization` | flag | — | Save `outputs/<stem>_visualization.png`, which shows the original image, the denoised image, the cleaned edges, the fitted ellipses, and every warped coin with its label. |
| `--matches` | flag | — | Save `outputs/<stem>_matches.png`, with one row per coin: the warped crop, its edges, the inner/outer HSV histograms of the colour gate, and the correlation over the angle grid for every template. Start here when a coin is misclassified. |

`<stem>` is the input file name without its extension. Figures are saved to
`outputs/` and never shown in a window, so the pipeline also runs headless. The
`outputs/` directory is created if it does not exist.

> **Logs.** Each run writes to stdout and to its own file,
> `logs/coin_counter_pipeline_<YYYY-MM-DD_HH-MM-SS>.log`, named after the time
> the process started. Each line has the form
> `HH:MM:SS | LEVEL | module | message`, and a banner marks the start of each
> phase.

```bash
# Count only
python run_pipeline.py --image data/target/images/001.jpg

# Count and save both figures
python run_pipeline.py --image data/target/images/001.jpg --visualization --matches
```

### `fetch_dataset`

Download the target images into `data/target/images/` and check each one
against `data/target/images.sha256`. The release comes from
`data/target/release.toml`. If the folder already matches, nothing is
downloaded. The download is unpacked in a temporary folder and replaces the
local images only after every checksum matches. Needs no extra packages.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `--repo` | repo | `repo` in `release.toml` | GitHub repository whose release holds the images, e.g. `lumibara/coin-counter`. |
| `--force` | flag | — | Replace local images that differ from the checksums. Without it, the run stops and lists the differences. |

`GITHUB_TOKEN`, if set, authenticates the GitHub API requests. A private
repository needs it, and in CI it avoids the shared anonymous rate limit.

```bash
python scripts/fetch_dataset.py
```

### `visualize_dataset`

Draw the annotated coins on the target images: each box with its
denomination, as stored in `data/target/annotations.parquet`. The annotations
are checked against the schema first. Needs the `eval` extra (pyarrow).

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `--images` | names | every image | Images to draw, by file name or stem: `001` or `001.jpg`. An unknown name stops the run before anything is drawn. |
| `--out` | directory | `outputs/target_annotations` | Destination for the drawn images, saved under their original names. |

```bash
# Every image
python scripts/visualize_dataset.py

# Two images
python scripts/visualize_dataset.py --images 001 017
```

### `generate_templates`

Rebuild the soft templates from the reference images. Run this only after
changing a reference image. The committed templates are ready to use.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `--input` | directory | `data/references` | One single-coin image per denomination, named `<denomination>.png` (`1cent` … `2euro`). |
| `--output` | directory | `data/templates` | Destination for `<denomination>.npy` (used by the classifier) and `<denomination>.png` (preview). |

```bash
python scripts/generate_templates.py
```

## Pipeline

| | Stage | Module | Output |
| --- | --- | --- | --- |
| **1** | Denoising | `src/image_denoising.py` | denoised image |
| **2** | Edge detection | `src/edge_detection.py` | cleaned contours |
| **3** | Ellipse detection | `src/ellipse_detection.py` | `Ellipse(xc, yc, a, b, theta)` per coin |
| **4** | Classification | `src/coin_classification.py` | denomination per coin |

`src/pipeline.py` chains the stages: `run_pipeline(image)` returns the
denoised image, the edges, the ellipses, and one `Coin` per coin with its
ellipse, crop and denomination.

The thresholds below are the defaults in each class's `__init__`.

### 1. Denoising

Two noise parameters are measured once and drive every filter:

- **sigma**, the level of Gaussian noise: the Donoho–Johnstone estimator,
  `MAD(HH wavelet subband) / 0.6745`;
- **density**, the fraction of spike pixels: pixels more than 3 local standard
  deviations from their neighbourhood mean.

Each later stage needs a different amount of smoothing, so each gets its own
chain:

| Chain | Steps | Used by |
| --- | --- | --- |
| `for_edges()` | median (3–9, from density) → bilateral (scaled by sigma) → Gaussian (3/5/7) | Edge detection. Only the coin rim should survive. |
| `clean_crops()` | median 3×3 → mild bilateral | Classification. The engraving must stay sharp. |

### 2. Edge detection

Canny thresholds are set per image: Otsu splits the Sobel gradient magnitude,
and the low threshold is half the high one. Fixed thresholds fail when the
images vary in brightness.

Each contour must pass four checks before it counts as a candidate rim:

| Check | Rule | Rejects |
| --- | --- | --- |
| Length | ≥ 150 points | short fragments |
| Curvature coherence | mean `chord / arc` over 10-point segments ≥ 0.85 | zig-zag noise |
| Line-likeness | PCA eigenvalue ratio (min / max) ≥ 0.015 | straight edges |
| Ellipse fit | area ≥ 6000 px², major / minor < 3 | tiny or degenerate fits |

The contours that pass are then pruned. A 25-point window slides along each
contour and computes curvature coherence. Windows in either outer 10th
percentile vote against the points they cover. A point with more than 10
votes is dropped, and the remaining runs shorter than 20 points are discarded.

### 3. Ellipse detection

A custom detector that fits a few coin-sized ellipses to the cleaned contours.

1. **Initial fit.** Fit `EllipseModel` to the longest 30 % of contours and drop
   fits with an axis ratio above 10. The other contours are kept as free edges.
2. **Merge by overlap.** Overlap = intersection(ellipse 1, ellipse 2) / smaller ellipse area. Pairs above 0.5
   merge automatically. Pairs between 0.3 and 0.5 merge only if the refit keeps
   at least 0.9 of the prior IoU, where IoU is the share of points within 5 px
   of the ellipse. Larger ellipses go first, and the loop repeats until nothing
   merges.
3. **Cluster small ellipses.** Ellipses smaller than 0.9 of the largest area
   merge when their centres are closer than its major axis, with the same IoU
   test.
4. **Absorb free edges.** An edge with ≥ 70 % of its points in an ellipse's 5 px
   annulus joins the ellipse with the best coverage, which is then refit.
5. **Assign and clean up.** Stop if the annuli already cover 97 % of the edge
   points. Otherwise each remaining edge joins the nearest ellipse that passes
   the IoU test, or else becomes a new ellipse. Last, ellipses smaller than 0.3
   of the mean area are removed.

### 4. Classification

1. **Crop** the bounding box of each ellipse from the raw image. Pixels in the
   intersection with other ellipses are zeroed so that neighbouring coins do not
   leak in.
2. **Denoise** each crop with `clean_crops()`: median 3×3 → mild bilateral (see
   [Denoising](#1-denoising)).
3. **Warp** the ellipse to a 100×100 circle and mask the corners.
4. **Colour gate.** Compare the hue and saturation peaks of the inner disk
   (0.7 r) with those of the rim annulus (0.85–0.95 r). If either gap is above
   23, the coin is bimetallic, so only `1euro` and `2euro` are tested.
   Otherwise only the six cent coins are tested.
5. **Match.** Correlate the query's magnitude map with each eligible template
   at 72 angles (5° steps). Refine the peak angle with a parabola and rescore
   there. The template with the highest score is the answer.

**Representation.** The classifier matches the Sobel magnitude, scaled by the
interior standard deviation and passed through a sigmoid centred on the interior
median. In the resulting `[0, 1]` map the engraving is bright and flat metal is
dark.

**Soft templates.** A detected ellipse is never exact: the centre can shift,
the eccentricity can be slightly off, and some rotation remains. Each template
is therefore an average of its reference's magnitude map over shifts of ±5 px,
rotations of ±2.5° and aspect changes of ±0.1, weighted by a Normal with these
ranges as 3σ, so the strokes survive as soft ridges.

## Tests

```bash
pytest tests/unit           # per-module tests
pytest tests/integration    # end to end, on synthetic disks and the reference images
pytest                      # everything
```

## Project structure

```
coin-counter/
├── run_pipeline.py                   # Main pipeline entry point
├── src/                              # Core pipeline modules
│   ├── image_denoising.py            # Adaptive denoising: median, bilateral & Gaussian blur
│   ├── edge_detection.py             # Adaptive Canny + per-contour validation & outlier pruning
│   ├── ellipse_detection.py          # Multi-ellipse detection: fitting, merging & edge absorption
│   ├── coin_classification.py        # Warp to a circle and match magnitude maps to the templates
│   └── pipeline.py                   # Full pipeline on one image: run_pipeline()
├── common/                           # Shared utilities
│   ├── coins.py                      # Denominations, values in cents, bimetallic coins
│   ├── dataset.py                    # Image checksums, dataset fingerprint, release.toml reader
│   ├── logger.py                     # Structured logging setup
│   ├── paths.py                      # Project-root-relative path helpers
│   ├── structures.py                 # Data structures: Ellipse, COCOBox, Coin, CoinDescriptors, BoxedCoin, ImageRecord
│   └── visualization.py              # Pipeline and per-coin match figures, annotated boxes
├── data/
│   ├── references/                   # Single-coin reference images, one per denomination
│   ├── templates/                    # Averaged magnitude maps, one .npy per denomination
│   └── target/
│       ├── images/                   # The images (not committed)
│       ├── annotations.parquet       # Coins per image: class and box
│       ├── images.sha256             # Checksum of every image
│       ├── release.toml              # GitHub release of the images: repo and tag
│       └── README.md                 # Dataset files, versioning and release steps
├── scripts/
│   ├── fetch_dataset.py              # Download and check the target images of the release
│   ├── generate_templates.py         # Build the templates from the reference images
│   ├── release_dataset.py            # Write images.sha256 and the release zip
│   └── visualize_dataset.py          # Draw the annotated boxes on the target images
├── evaluation/
│   └── schema.py                     # Parquet schema of the labels and predictions
├── tests/
│   ├── integration/                  # End-to-end pipeline tests
│   └── unit/                         # Per-module unit tests
├── logs/                             # Runtime logs (auto-created)
├── outputs/                          # Saved figures (auto-created)
├── pyproject.toml                    # Package metadata, dependencies, pytest settings
├── LICENSE
└── README.md
```
