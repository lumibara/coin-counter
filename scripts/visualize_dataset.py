"""
Draw the annotated coins on the target images.

Reads data/target/annotations.parquet and saves each image from
data/target/images/ with its boxes, denomination names and total value
to outputs/target_annotations/.

Usage:
    python scripts/visualize_dataset.py                  # every image
    python scripts/visualize_dataset.py --images 001 017 # some images, by name
"""

import argparse
import sys
from pathlib import Path

import cv2
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.coins import DENOMINATIONS
from common.logger import log_phase_start, setup_logger
from common.paths import get_annotations_path, get_outputs_dir, get_target_images_dir
from common.visualization import draw_boxes
from evaluation.schema import validate

logger = setup_logger(__name__)


def select(rows: list[dict], names: list[str] | None) -> list[dict]:
    """
    Rows whose file name or stem is in `names`, or every row.
    """
    if not names:
        return rows
    wanted = {Path(name).stem for name in names}
    chosen = [row for row in rows if Path(row["file_name"]).stem in wanted]
    unknown = wanted - {Path(row["file_name"]).stem for row in chosen}
    if unknown:
        raise ValueError(f"Not in the annotations: {', '.join(sorted(unknown))}")
    return chosen


def visualize(names: list[str] | None, out_dir: Path) -> None:
    table = pq.read_table(get_annotations_path())
    validate(table)
    rows = select(table.to_pylist(), names)

    images_dir = get_target_images_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    n_coins = 0

    for row in rows:
        path = images_dir / row["file_name"]
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(f"Cannot read {path}")

        objects = row["objects"]
        labels = [DENOMINATIONS[category] for category in objects["category"]]
        canvas = draw_boxes(image, objects["bbox"], labels)

        cv2.imwrite(str(out_dir / row["file_name"]), canvas)
        n_coins += len(labels)

    logger.info("SUCCESS! Annotations drawn.")
    logger.info(f"  Images:  {len(rows)}")
    logger.info(f"  Coins:   {n_coins}")
    shown = out_dir.relative_to(ROOT) if out_dir.is_relative_to(ROOT) else out_dir
    logger.info(f"  Saved:   {shown}")
    logger.info("")


def main():
    parser = argparse.ArgumentParser(
        description="Draw the annotated coins on the target images."
    )
    parser.add_argument(
        "--images",
        nargs="+",
        metavar="NAME",
        help="Images to draw, e.g. 001 or 001.jpg. Default: every image",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=get_outputs_dir() / "target_annotations",
        help="Destination folder. Default: outputs/target_annotations",
    )
    args = parser.parse_args()

    log_phase_start(
        logger=logger,
        phase_name="Target dataset visualization",
        description="Draw the annotated boxes and denominations on the target images.",
    )

    try:
        visualize(args.images, args.out.resolve())
    except (OSError, ValueError) as error:
        logger.error(f"ERROR! {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
