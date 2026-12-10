# Target dataset

Multi-coin images with known coins, used to measure the pipeline.

The images and labels come from the
[Euro Coins Dataset](https://www.kaggle.com/datasets/janstaffa/euro-coins-dataset)
by janstaffa on Kaggle, licensed under the
[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0); the
project's MIT licence covers the code only. Changes from the original:

- 8 of the 150 images were used for the single-coin references in `data/references/`.
- The other 142 are renumbered `001.jpg` … `142.jpg`.
- Their colour channels are swapped (BGR instead of RGB).
- Gaussian and spike noise are added.
- The YOLO labels are converted to `annotations.parquet`, with COCO pixel boxes and one row per image.

The images are too large for git and live in a GitHub release. Git keeps the
annotations and one checksum per image, so any copy of the images can be
checked against the commit it belongs to.

## Files

| File | In git | Content |
| --- | --- | --- |
| `images/` | no | The images, `001.jpg`, `002.jpg`, … . Attached to a release as `target_images_<tag>.zip`. |
| `annotations.parquet` | yes | The coins in each image: denomination and box. Schema in [`evaluation/schema.py`](../../evaluation/schema.py). |
| `release.toml` | yes | `repo` and `dataset_tag` of the GitHub release that holds the images. `git log release.toml` lists every version. |
| `images.sha256` | yes | `<sha256>  <file name>` per image, sorted by name, the format `sha256sum` writes. |

**Note**: The sha256 of `images.sha256` identifies the whole dataset.

## Checking the images

```bash
cd data/target/images
sha256sum -c --quiet ../images.sha256    # prints only the files that differ
```

## Releasing a new version

A published release is never edited. Any change to the images gets a new tag.

1. Update the images in `images/`, named `NNN.jpg`.
2. Update the annotations, if the coins changed, and keep one row per image.
3. **Set the new tag** as `dataset_tag` in `release.toml`, e.g. `dataset_v2`.
4. Write the checksums and the zip:

   ```bash
   python scripts/release_dataset.py
   ```

   It rewrites `images.sha256`, writes `outputs/target_images_<tag>.zip` and logs the
   fingerprint.
5. **Test** that the annotations and the checksums list the same images:

   ```bash
   pytest tests/unit/test_dataset.py
   ```

6. Commit and push `images.sha256`, `annotations.parquet` and `release.toml` together.
7. **Publish the release** with the new tag:

   ```bash
   gh release create dataset_v2 outputs/target_images_dataset_v2.zip \
     --target <branch> \
     --title dataset_v2 \
     --notes "Target images dataset: v2. Fingerprint (sha256 of data/target/images.sha256): <fingerprint>" \
     --latest=false
   ```

   Without `gh`: *Releases → Draft a new release* on GitHub, with the same tag,
   target, title and notes. Attach `outputs/target_images_<tag>.zip`, and untick
   *Set as the latest release*.

   `--latest=false` keeps the dataset from being shown as the project's latest
   release.
