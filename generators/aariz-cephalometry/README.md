# aariz-cephalometry generator

Builds and checks the dataset [`tirandazdylan/aariz-cephalometry`](https://huggingface.co/datasets/tirandazdylan/aariz-cephalometry) from the [Aariz cephalometric dataset](https://doi.org/10.6084/m9.figshare.27986417.v1) (figshare, CC BY 4.0). Each script declares its own dependencies and resolves them as of 2026-11-01 (`exclude-newer`), so plain `uv run` works. The archive's file list is checksum-pinned in the builder, every member is checked against its CRC-32, and the SHA-256 of every source image goes into `build_report.json`.

| Script                | What it does                                                                                                                                                                                                  |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `build_dataset.py`    | Reads `Aariz.zip` (2.1 GB) member by member with HTTP range requests (about 2 GB of it is fetched), calibrates pixel sizes, renders the images and writes the dataset.                                        |
| `validate_dataset.py` | Rebuilds every key, device group, copy and same-patient check, pixel size, tolerance, fold and image from the cached members without the builder's code, checks every row, and runs the environment's scorer. |
| `mutation_test.py`    | Plants 21 faults in the test split and the build report; the validator must catch every one.                                                                                                                  |
| `upload_dataset.py`   | Uploads a complete build to the Hugging Face Hub (private unless `--public`).                                                                                                                                 |

```bash
uv run generators/aariz-cephalometry/build_dataset.py --work-dir ~/aariz-build
uv run generators/aariz-cephalometry/validate_dataset.py --work-dir ~/aariz-build
uv run generators/aariz-cephalometry/mutation_test.py --work-dir ~/aariz-build
uv run scripts/aariz-cephalometry/baselines.py --dataset ~/aariz-build/dataset --json baselines.json --markdown baselines.md
uv run generators/aariz-cephalometry/build_dataset.py --work-dir ~/aariz-build --card-only --baselines baselines.md
uv run generators/aariz-cephalometry/upload_dataset.py --repo-id <user>/aariz-cephalometry --dataset ~/aariz-build/dataset
```

Use a dedicated work directory. Archive members are cached gzip-wrapped (their deflate streams, not recompressed) under `downloads/`, so an interrupted build resumes and a rebuild needs no network. A rebuild from the cache wrote byte-identical parquet shards, `build_report.json` and card. `--out DIR` writes the dataset elsewhere, and `--limit N` builds a small partial dataset from N images of each split for testing. The validator imports `environments/aariz-cephalometry/aariz_cephalometry/scoring.py`.

## How the tasks are made

The build of 21 November 2026 has 818 tasks (train 576, validation 121, test 121) from 818 patients. Both configs, `tasks` (pass at 22 of 29 landmarks within tolerance) and `strict` (all 29), read the same parquet files under `tasks/`. The dataset card lists the count at every step.

- **One task is one radiograph.** The answer is a JSON object with the pixel position of all 29 Aariz landmarks. The key is the official Aariz ground truth, the mean of the junior and the senior orthodontists' files.
- **Images.** Greyscale JPEG, quality 95, long side at most 2048 pixels (Lanczos), pixel size updated. The patient text burnt into the images (names, ages and dates that the Aariz authors blurred, often still legible) is blacked out: the bottom strip of ART Plus images, and the margins above and below the radiograph frame of Smart3D and Veraviewepocs images. Two cases with a landmark near that area are dropped.
- **Device groups.** Units whose images share a size form one group (ART Plus; ProMax 2D and ProMax with ProTouch; Rotograph EVO; Smart3D and Veraviewepocs 2D). A blind policy can tell groups apart by image and pixel size, but not units within a group.
- **Copies and repeat patients.** Within each group, every pair of images is compared at 1/8 scale. A phase-correlation peak of 0.35 or more marks the same radiograph at any shift: 32 copies (21 ProMax copies, exact or re-encoded, and 11 Smart3D and Veraviewepocs radiographs that appear under both labels, shifted by tens of pixels); every other pair peaks at 0.18 or less. A correlation of 0.972 or more after aligning both images on the group's mean landmark shape marks one patient on two exposures: 3 ART Plus pairs at 0.979 to 0.982, against at most 0.964 for different patients, each pair checked side by side. Only the image in the earliest official split is kept (14 of these pairs crossed splits).
- **Pixel sizes**, on the 820 images left. ART Plus, ProMax 2D and ProMax with ProTouch keep their stated pixel sizes. For Rotograph EVO and for Smart3D with Veraviewepocs 2D the stated sizes give impossible anatomy, so each group gets a correction from ten anatomical distances compared with the calibrated units; it is accepted only when the ten agree and one scale fits all the group's images. Smart3D and Veraviewepocs 2D share one size (0.2326 mm) because the same radiographs carry both labels. Rulers in sample images agree up to the ruler's magnification. Hyperion X5 images were cropped and resized one by one and are left out (143 images).
- **Tolerances.** Per landmark, the 95th percentile of the junior-senior distance on the 516 calibrated-unit images among those 820, rounded up to 0.5 mm, at least 3 mm: Or 4.5, Po 4.5, Go 4.5, UIA 4.5, Co 4, R 4, LIA 3.5, the rest 3 mm.
- **Split.** The official Aariz split, made disjoint by the removals above; no validation or test image has a copy among the Aariz training images.
- **Guessable cases dropped.** Per device group and hash fold, the mean shape, the median shape and 5 k-means shapes of the other folds' keys; a case goes when any of them puts 22 or more landmarks within tolerance (2 cases).
- **No model in the loop.** Selection uses the annotations, fixed seeds and fixed scripts only.
