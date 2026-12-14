"""
Run the pipeline on every target image and save the predicted coins.

    1. Check the images against data/target/images.sha256.
    2. Run the pipeline on each image, in name order.
    3. Write each image's row to the parquet file as soon as it is ready.

The file has the layout of annotations.parquet, see evaluation/schema.py.
Its metadata holds the dataset fingerprint, the sha256 of images.sha256.
An image that fails gets a row with no coins and is logged; the run then
ends with an error once every image is done.

Usage:
    python scripts/predict_dataset.py
    python scripts/predict_dataset.py --out outputs/predictions/test.parquet
"""

import argparse
import logging
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.dataset import fingerprint, image_files, verify
from common.logger import log_phase_start, setup_logger
from common.paths import get_manifest_path, get_outputs_dir, get_target_images_dir
from common.structures import ImageRecord
from evaluation.predictions import predict_image
from evaluation.schema import SCHEMA, to_row
from src.coin_classification import CoinClassifier

logger = setup_logger(__name__)


def predict(images_dir: Path, out: Path) -> None:
    manifest = get_manifest_path()

    # Step 1: Predictions only make sense on the images the labels describe
    verify(images_dir, manifest)
    paths = image_files(images_dir)

    # Step 2: Keep the per-coin logs of the pipeline out of the run log
    for name in list(logging.root.manager.loggerDict):
        if name.startswith("src."):
            logging.getLogger(name).setLevel(logging.WARNING)

    # Step 3: One row per image, written as soon as the image is done
    schema = SCHEMA.with_metadata(
        {**SCHEMA.metadata, b"dataset_fingerprint": fingerprint(manifest)}
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    classifier = CoinClassifier()
    failed = []
    next_id = 1

    with pq.ParquetWriter(out, schema) as writer:
        for index, path in enumerate(paths, start=1):
            try:
                record = predict_image(path, classifier, first_id=next_id)
                logger.info(
                    f"  {index:>3}/{len(paths)}  {path.name}  {len(record.coins)} coins"
                )
            except Exception as error:
                logger.error(f"  {index:>3}/{len(paths)}  {path.name}  FAILED, {error}")
                failed.append(path.name)
                record = ImageRecord(int(path.stem), path.name, 0, 0, [])

            writer.write_table(pa.Table.from_pylist([to_row(record)], schema=schema))
            next_id += len(record.coins)

    logger.info("")
    shown = out.relative_to(ROOT) if out.is_relative_to(ROOT) else out
    if failed:
        raise ValueError(
            f"{len(failed)} images failed: {', '.join(failed)}. Saved: {shown}"
        )

    logger.info("SUCCESS! Predictions saved.")
    logger.info(f"  Images:  {len(paths)}")
    logger.info(f"  Coins:   {next_id - 1}")
    logger.info(f"  Saved:   {shown}")
    logger.info("")


def main():
    parser = argparse.ArgumentParser(
        description="Run the pipeline on every target image and save the predicted coins."
    )
    parser.add_argument(
        "--images",
        type=Path,
        default=get_target_images_dir(),
        help="Image folder, checked against images.sha256. Default: data/target/images",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=get_outputs_dir() / "predictions" / "predictions.parquet",
        help="Parquet file to write. Default: outputs/predictions/predictions.parquet",
    )
    args = parser.parse_args()

    log_phase_start(
        logger=logger,
        phase_name="Dataset prediction",
        description="Run the pipeline on every target image and save the predicted coins.",
    )

    try:
        predict(args.images.resolve(), args.out.resolve())
    except (OSError, ValueError) as error:
        logger.error(f"ERROR! {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
