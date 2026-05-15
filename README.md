# Coin Detection, Classification, and Counting

**Computer Vision Pipeline for Euro Coin Recognition**

Infrastructure for automatically detecting, classifying, and valuing coins in photographs using only classical computer vision techniques (OpenCV, NumPy). No deep learning or neural networks are used.

## Project structure

```
coin-counter/
├── data/
│   ├── reference/                    # Single-coin reference images (labeled by filename)
│   └── target/                       # Images to process (multiple coins)
├── src/                              # Core Python modules (clean, production-ready code)
│   ├── ...                           # ...
│   └── ...                           # Main orchestrator (detect → classify → value)
├── notebooks/
│   ├── assignment_module_one.ipynb   # Original assignment notebook
│   └── experiments_*.ipynb           # Exploratory / R&D notebooks
├── tests/
│   ├── integration/                  # End-to-end pipeline tests
│   └── unit/                         # Per-module unit tests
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
