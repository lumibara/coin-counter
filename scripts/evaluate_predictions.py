"""
Score a predictions file against the labels and save the metrics.

    1. Check that the predictions were made on the current target images.
    2. Compute the metrics (see evaluation/metrics.py and Metrics in common/structures.py).
    3. Write metrics.json and metrics.md, and log the main numbers.

Only the images in the predictions file are scored.

Usage:
    python scripts/evaluate_predictions.py \
        --labels data/target/annotations.parquet \
        --predictions outputs/predictions/predictions.parquet
"""

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.dataset import fingerprint
from common.logger import log_phase_start, setup_logger
from common.paths import get_manifest_path, get_outputs_dir
from evaluation.metrics import evaluate
from evaluation.report import to_markdown

logger = setup_logger(__name__)


def score(labels: Path, predictions: Path, out_dir: Path) -> None:
    # Step 1: Verify that the dataset fingerprint of the predictions matches the target images
    metadata = pq.read_schema(predictions).metadata or {}
    made_on = metadata.get(b"dataset_fingerprint", b"").decode()
    current = fingerprint(get_manifest_path())
    if not made_on:
        raise ValueError(
            f"{predictions.name} has no dataset fingerprint in its metadata. "
            "Run scripts/predict_dataset.py again."
        )
    if made_on != current:
        width = max(len(predictions.name), len("The target images"))
        raise ValueError(
            "Dataset fingerprint mismatch:\n"
            f"  {predictions.name:<{width}} : {made_on}\n"
            f"  {'The target images':<{width}} : {current}\n"
            "Run scripts/predict_dataset.py again."
        )

    # Step 2: Compute metrics
    metrics = evaluate(labels, predictions)

    # Step 3: Save metrics as JSON and as a markdown report
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(
        json.dumps(dataclasses.asdict(metrics), indent=2, default=lambda v: v.tolist())
    )
    (out_dir / "metrics.md").write_text(to_markdown(metrics))

    shown = out_dir.relative_to(ROOT) if out_dir.is_relative_to(ROOT) else out_dir
    logger.info("SUCCESS! Metrics saved.")
    logger.info(f"  Images:          {metrics.images}")
    for name in ("localization", "micro", "macro"):
        scores = getattr(metrics, name)
        logger.info(
            f"  {name.capitalize() + ':':<16} P {scores.precision:.3f}  R {scores.recall:.3f}  F1 {scores.f1:.3f}"
        )
    logger.info(
        f"  Fully correct:   {metrics.fully_correct_images_ratio:.1%} of images"
    )
    logger.info(f"  Amount MAE:      {metrics.total_amount_mae:.1f} cents")
    logger.info(f"  Saved:           {shown}")
    logger.info("")


def main():
    parser = argparse.ArgumentParser(
        description="Score a predictions file against the labels and save the metrics."
    )
    parser.add_argument(
        "--labels",
        type=Path,
        required=True,
        help="Labels parquet file, e.g. data/target/annotations.parquet",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="Predictions parquet file, e.g. outputs/predictions/predictions.parquet",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=get_outputs_dir() / "metrics",
        help="Folder for metrics.json and metrics.md. Default: outputs/metrics",
    )
    args = parser.parse_args()

    log_phase_start(
        logger=logger,
        phase_name="Predictions evaluation",
        description="Score the predicted coins against the labels.",
    )

    try:
        score(args.labels.resolve(), args.predictions.resolve(), args.out_dir.resolve())
    except (OSError, ValueError) as error:
        logger.error(f"ERROR! {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
