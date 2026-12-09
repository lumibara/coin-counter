"""
Write the checksum file and the zip for a new set of target images.

Git does not store the images. The script updates the two things that
stand in for them:

    1. data/target/images.sha256, one checksum per image
    2. outputs/target_images_<tag>.zip, the file to be attached to a GitHub release

The release tag must be the tag in data/target/release.toml.
The labels in data/target/annotations.parquet are committed as they are.

Usage:
    python scripts/release_dataset.py
"""

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.dataset import (
    fingerprint,
    image_files,
    read_release,
    release_asset,
    write_manifest,
)
from common.logger import log_phase_start, setup_logger
from common.paths import (
    get_manifest_path,
    get_outputs_dir,
    get_release_path,
    get_target_images_dir,
)

logger = setup_logger(__name__)


def release() -> None:
    images_dir = get_target_images_dir()
    manifest = get_manifest_path()
    release_path = get_release_path()

    # Step 1: Read the tag first, so a broken release.toml fails before any file is written
    _, tag = read_release(release_path)

    # Step 2: Checksum every image, sorted by name, into images.sha256
    write_manifest(images_dir, manifest)
    images = image_files(images_dir)

    # Step 3: Zip those same images. JPEGs are already compressed
    archive = get_outputs_dir() / release_asset(tag)
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as zf:
        for path in images:
            zf.write(path, arcname=path.name)

    logger.info("SUCCESS! Release files written.")
    logger.info(f"  Tag:          {tag}   ({release_path.relative_to(ROOT)})")
    logger.info(f"  Images:       {len(images)}")
    logger.info(f"  Manifest:     {manifest.relative_to(ROOT)}")
    logger.info(f"  Archive:      {archive.relative_to(ROOT)}")
    logger.info(f"  Fingerprint:  {fingerprint(manifest)}")
    logger.info("")


def main():
    log_phase_start(
        logger=logger,
        phase_name="Dataset release preparation",
        description="Checksum the target images and zip them for a GitHub release.",
    )

    try:
        release()
    except (OSError, ValueError) as error:
        logger.error(f"ERROR! {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
