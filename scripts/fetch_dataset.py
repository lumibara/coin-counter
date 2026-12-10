"""
Get the target images and check them against the committed checksums.

Git stores data/target/images.sha256. The images themselves come from the
GitHub release named in data/target/release.toml.

    1. If data/target/images/ already matches images.sha256, stop.
    2. Otherwise download target_images_<tag>.zip from that release.
    3. Unpack it and check every file against images.sha256.

The labels stay in data/target/annotations.parquet, which git does store.
GITHUB_TOKEN, if set, is sent with the download. A private repo needs it.

Usage:
    python scripts/fetch_dataset.py
    python scripts/fetch_dataset.py --force    # replace local images that differ
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.dataset import (
    fingerprint,
    read_manifest,
    read_release,
    release_asset,
    verify,
)
from common.logger import log_phase_start, setup_logger
from common.paths import (
    get_manifest_path,
    get_release_path,
    get_target_dir,
    get_target_images_dir,
)

logger = setup_logger(__name__)


def github_get(url: str, accept: str) -> bytes:
    """
    GET from GitHub. Send GITHUB_TOKEN when it is set.
    """
    request = urllib.request.Request(
        url, headers={"Accept": accept, "User-Agent": "coin-counter"}
    )
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        # Only the API request carries the token: the download redirects to signed
        # storage URLs, which reject an extra Authorization header (and shouldn't see the token)
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def download_asset(repo: str, tag: str, out: Path) -> None:
    """
    Save the zip of release `tag` of `repo`.
    """
    release = json.loads(
        github_get(
            f"https://api.github.com/repos/{repo}/releases/tags/{tag}",
            "application/vnd.github+json",
        )
    )
    name = release_asset(tag)
    assets = [item for item in release["assets"] if item["name"] == name]
    if not assets:
        raise ValueError(f"Release {tag} has no {name}")
    out.write_bytes(github_get(assets[0]["url"], "application/octet-stream"))


def unpack(archive: Path, out_dir: Path, names: set[str]) -> None:
    """
    Extract the files named in the checksum list, and nothing else.
    """
    with zipfile.ZipFile(archive) as zf:
        members = [member for member in zf.infolist() if not member.is_dir()]
        unexpected = sorted(m.filename for m in members if m.filename not in names)
        if unexpected:
            raise ValueError(
                f"{archive.name} has files outside the manifest: {', '.join(unexpected)}"
            )
        for member in members:
            with zf.open(member) as src, open(out_dir / member.filename, "wb") as dst:
                shutil.copyfileobj(src, dst)


def fetch(repo_override: str | None, force: bool) -> None:
    images_dir = get_target_images_dir()
    manifest = get_manifest_path()
    release_path = get_release_path()

    # Step 1: Read the release first, so a broken release.toml fails before any download
    repo, tag = read_release(release_path)
    repo = repo_override or repo

    # Step 2: Keep the local folder when it already matches the checksums
    status = "downloaded"
    if images_dir.exists():
        try:
            verify(images_dir, manifest)
            status = "already up to date"
        except ValueError as error:
            if not force:
                raise ValueError(
                    f"{error}\nRun with --force to replace the folder."
                ) from None

    # Step 3: Download into a temporary folder, accept it only when every checksum matches
    if status == "downloaded":
        with tempfile.TemporaryDirectory(dir=get_target_dir()) as tmp:
            archive = Path(tmp) / release_asset(tag)
            unpacked = Path(tmp) / "images"
            unpacked.mkdir()

            logger.info(f"# Downloading {archive.name} from {repo}...")
            download_asset(repo, tag, archive)
            unpack(archive, unpacked, set(read_manifest(manifest)))
            verify(unpacked, manifest)

            if images_dir.exists():
                shutil.rmtree(images_dir)
            unpacked.rename(images_dir)
        logger.info("")

    logger.info(f"SUCCESS! Target images {status}.")
    logger.info(f"  Release:      {repo} @ {tag}   ({release_path.relative_to(ROOT)})")
    logger.info(f"  Images:       {len(read_manifest(manifest))}")
    logger.info(f"  Folder:       {images_dir.relative_to(ROOT)}")
    logger.info(f"  Fingerprint:  {fingerprint(manifest)}")
    logger.info("")


def main():
    parser = argparse.ArgumentParser(
        description="Get the target images and check their checksums."
    )
    parser.add_argument(
        "--repo",
        help="Repo with the release. Default: the repo in data/target/release.toml",
    )
    parser.add_argument(
        "--force", action="store_true", help="Replace local images that differ"
    )
    args = parser.parse_args()

    log_phase_start(
        logger=logger,
        phase_name="Dataset fetch",
        description="Download the target images from their GitHub release and check them.",
    )

    try:
        fetch(args.repo, args.force)
    except (OSError, ValueError) as error:
        logger.error(f"ERROR! {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
