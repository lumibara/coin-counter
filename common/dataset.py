"""
Checksums of the target images.

images.sha256 holds "<sha256>  <file name>" per image, the format sha256sum writes.
Its own sha256 is the fingerprint of the whole dataset: it changes when any image is changed, added, removed or renamed.
"""

import hashlib
import re
import tomllib
from pathlib import Path


def read_release(path: Path) -> tuple[str, str]:
    """
    Repository and tag of the GitHub release that holds the images.
    """
    release = tomllib.loads(path.read_text())
    missing = {"repo", "dataset_tag"} - release.keys()
    if missing:
        raise ValueError(f"{path.name}: missing {', '.join(sorted(missing))}")
    return release["repo"], release["dataset_tag"]


def release_asset(tag: str) -> str:
    """
    Name of the zip attached to release `tag`, e.g. target_images_dataset_v1.zip.
    """
    return f"target_images_{tag}.zip"


def sha256(path: Path) -> str:
    """
    Hex sha256 of a file, read in 1 MiB chunks.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_files(images_dir: Path) -> list[Path]:
    """
    Files of the image folder sorted by name, hidden files skipped.
    """
    return sorted(
        p for p in images_dir.iterdir() if p.is_file() and not p.name.startswith(".")
    )


def read_manifest(path: Path) -> dict[str, str]:
    """
    File name -> sha256, from a sha256sum-style manifest.
    """
    entries = {}
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        digest, separator, name = line.partition("  ")
        if not separator or not re.fullmatch(r"[0-9a-f]{64}", digest) or not name:
            raise ValueError(f"{path.name}:{number}: expected '<sha256>  <file name>'")
        if name in entries:
            raise ValueError(f"{path.name}:{number}: duplicate {name}")
        entries[name] = digest
    return entries


def write_manifest(images_dir: Path, path: Path) -> None:
    """
    Write the checksum of every image, sorted by name.
    """
    lines = [f"{sha256(p)}  {p.name}\n" for p in image_files(images_dir)]
    if not lines:
        raise ValueError(f"No images in {images_dir}")
    path.write_text("".join(lines))


def verify(images_dir: Path, manifest: Path) -> None:
    """
    Raise ValueError if the images differ from the manifest:
    missing, unexpected or changed files.
    """
    expected = read_manifest(manifest)
    found = {p.name for p in image_files(images_dir)} if images_dir.is_dir() else set()

    missing = sorted(expected.keys() - found)
    extra = sorted(found - expected.keys())
    changed = [
        name
        for name in sorted(expected.keys() & found)
        if sha256(images_dir / name) != expected[name]
    ]

    problems = []
    for label, names in (
        ("missing", missing),
        ("unexpected", extra),
        ("changed", changed),
    ):
        if names:
            problems.append(f"{len(names)} {label}: {', '.join(names)}")
    if problems:
        raise ValueError(
            f"{images_dir} does not match {manifest.name}. " + "; ".join(problems)
        )


def fingerprint(manifest: Path) -> str:
    """
    One hash for the whole dataset: the sha256 of its manifest.
    """
    return sha256(manifest)
