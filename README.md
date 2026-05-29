# Coin Detection, Classification, and Counting

**Computer Vision Pipeline for Euro Coin Recognition**

Infrastructure for automatically detecting, classifying, and valuing coins in photographs using only classical computer vision techniques (OpenCV, NumPy). No deep learning or neural networks are used.

## Project structure

```
coin-counter/
├── data/
│   ├── reference/                    # Single-coin reference images (labeled by filename)
│   └── target/                       # Images to process (multiple coins)
├── common/                           # Shared utilities
│   ├── logger.py                     # Structured logging setup
│   └── paths.py                      # Project-root-relative path helpers
├── src/                              # Core pipeline modules
│   ├── image_preprocessor.py         # Adaptive denoising: median, bilateral & Gaussian blur
│   ├── edge_detection.py             # Adaptive Canny + per-contour validation & outlier pruning
│   └── ellipse_detection.py          # Multi-ellipse detection: fitting, merging & edge absorption
├── notebooks/                        # Exploratory / R&D notebooks
├── tests/
│   ├── integration/                  # End-to-end pipeline tests
│   └── unit/                         # Per-module unit tests
├── logs/                             # Runtime logs (auto-created)
├── run_pipeline.py                   # Main pipeline entry point
├── README.md
└── requirements.txt
```

## Environment setup

This project uses a conda environment named `coin-counter`.

**Create and activate:**
```bash
conda create -n coin-counter python=3.12
conda activate coin-counter
pip install -r requirements.txt
```

**On subsequent sessions:**
```bash
conda activate coin-counter
```

## Running the pipeline

Run the pipeline on a single image by passing the path via `--image`:

```bash
python run_pipeline.py --image data/target/image_1.jpg
```

The path can be relative to the project root or absolute.

**What happens:**
1. **Image loading** — reads and validates the input file
2. **Preprocessing** — adaptive denoising with parameters estimated from image content (Gaussian noise sigma via wavelet, spike density via local outlier detection); applies median blur → bilateral filter → Gaussian blur
3. **Edge detection** — adaptive Canny (thresholds derived via Otsu on gradient magnitude), followed by per-contour filtering (curvature coherence, PCA line-likeness, ellipse fit quality) and outlier segment pruning
4. **Ellipse detection** — fits ellipses (`skimage.EllipseModel`) to the longest contours, then iterative pairwise merging by overlap and center distance, free-edge absorption via annulus coverage test, and final tiny-ellipse filtering

Pipeline logs are written to `logs/coin_counter_pipeline.log`.
