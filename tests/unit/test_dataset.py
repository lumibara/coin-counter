"""
Tests for the dataset checksums and their agreement with the annotations.
"""

import pytest

from common.paths import get_annotations_path, get_manifest_path
from common.dataset import read_manifest, verify, write_manifest


@pytest.fixture
def images(tmp_path):
    """
    Three small files and their manifest.
    """
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    for i in (1, 2, 10):
        (images_dir / f"{i:03d}.jpg").write_bytes(bytes([i]) * 100)
    manifest = tmp_path / "images.sha256"
    write_manifest(images_dir, manifest)
    return images_dir, manifest


def test_manifest_is_sorted_by_name(images):
    _, manifest = images
    assert list(read_manifest(manifest)) == ["001.jpg", "002.jpg", "010.jpg"]


def test_unchanged_images_pass(images):
    verify(*images)


@pytest.mark.parametrize(
    "change, problem",
    [
        (lambda d: (d / "002.jpg").write_bytes(b"edited"), "1 changed: 002.jpg"),
        (lambda d: (d / "002.jpg").unlink(), "1 missing: 002.jpg"),
        (lambda d: (d / "003.jpg").write_bytes(b"new"), "1 unexpected: 003.jpg"),
        (lambda d: (d / "002.jpg").rename(d / "003.jpg"), "1 missing: 002.jpg"),
    ],
    ids=["changed", "missing", "unexpected", "renamed"],
)
def test_any_change_is_reported(images, change, problem):
    images_dir, manifest = images
    change(images_dir)
    with pytest.raises(ValueError, match=problem):
        verify(images_dir, manifest)


def test_malformed_line_is_rejected(tmp_path):
    manifest = tmp_path / "images.sha256"
    manifest.write_text("abc 001.jpg\n")
    with pytest.raises(ValueError, match="images.sha256:1"):
        read_manifest(manifest)


def test_annotations_cover_exactly_the_manifest():
    pq = pytest.importorskip("pyarrow.parquet")
    annotated = pq.read_table(get_annotations_path(), columns=["file_name"]).column("file_name").to_pylist()
    assert sorted(annotated) == sorted(read_manifest(get_manifest_path()))
