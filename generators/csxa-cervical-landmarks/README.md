# csxa-cervical-landmarks generator

Builds and checks the dataset [`tirandazdylan/csxa-cervical-landmarks`](https://huggingface.co/datasets/tirandazdylan/csxa-cervical-landmarks) from the [Cervical Spine X-ray Atlas (CSXA) V3.0](https://doi.org/10.57760/sciencedb.15391) (Science Data Bank, CC BY 4.0). Each script declares its own dependencies and resolves them as of 2026-11-01 (`exclude-newer`), so plain `uv run` works. The archive's file list is checksum-pinned in the builder, every member is checked against its CRC-32, the spreadsheet against its MD5, and the SHA-256 of every source file goes into `build_report.json`.

| Script                | What it does                                                                                                                                                                                                                              |
| --------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `build_dataset.py`    | Reads `datasets-JSON.zip` (1.47 GB, 4,963 labelme files with the image embedded) member by member with HTTP range requests, and `datasets.xlsx`; applies the quality rules, finds repeat images, splits by person and writes the dataset. |
| `validate_dataset.py` | Rebuilds every key, quality rule, facing, pixel size, C2 centroid construction, repeat-image check, split, fold, floor and image from the cached sources without the builder's code, checks every row, and runs the environment's scorer. |
| `mutation_test.py`    | Plants 25 faults in the test split and the build report; the validator must catch every one.                                                                                                                                              |
| `upload_dataset.py`   | Uploads a complete build to the Hugging Face Hub (private unless `--public`). Not run by the build.                                                                                                                                       |

```bash
uv run generators/csxa-cervical-landmarks/build_dataset.py --work-dir ~/csxa-build
uv run generators/csxa-cervical-landmarks/validate_dataset.py --work-dir ~/csxa-build
uv run generators/csxa-cervical-landmarks/mutation_test.py --work-dir ~/csxa-build
uv run scripts/csxa-cervical-landmarks/baselines.py --dataset ~/csxa-build/dataset --work-dir ~/csxa-build --json baselines.json --markdown baselines.md
uv run generators/csxa-cervical-landmarks/build_dataset.py --work-dir ~/csxa-build --card-only --baselines baselines.md
uv run generators/csxa-cervical-landmarks/upload_dataset.py --repo-id <user>/csxa-cervical-landmarks --dataset ~/csxa-build/dataset
```

Use a dedicated work directory. The Science Data Bank server is slow (40 to 60 s before the first byte, and its gateway answers about half of all requests with 504 after 60 s), so the download takes one to three hours; the builder retries each request up to 40 times, alternating between two hosts, and `--fetch-only` downloads without building. Archive members are cached gzip-wrapped (their deflate streams, not recompressed) under `downloads/`, so an interrupted build resumes and a rebuild needs no network (about a minute). `--out DIR` writes the dataset elsewhere, and `--limit N` builds a partial dataset from the first N archive members for testing. The validator and the baselines import `environments/csxa-cervical-landmarks/csxa_cervical_landmarks/scoring.py`.

## How the tasks are made

The build of 21 November 2026 has 4,809 tasks (train 3,367, validation 481, test 961) from 4,809 people, in one config, `strict` (all 23 keypoints within tolerance), read from the parquet files under `tasks/`. The dataset card lists the count at every step.

- **One task is one radiograph.** The answer is a JSON object with the pixel position of the 23 CSXA keypoints. The key is the published CSXA annotation; keypoints stored as labelme polygons of a few clicks within 2 px are averaged.
- **Images.** The PNG embedded in each labelme file, converted to greyscale at its own resolution (transparent edge pixels shown black), baseline JPEG quality 95. The workstation's burnt-in text, side marker, frame and toolbar stay; the prompt says to ignore them. A case is dropped when a coloured or transparent pixel lies within 6 px of a keypoint (4 cases).
- **Quality rules.** File name (sex, age) matches the spreadsheet; every endplate has its L corner left of its R corner (6 files fail: corners swapped on some levels) and the endplates run head to foot (1); the facing read from the keypoints and from the image agree (7 fail; all face left, one cue misread); the median C3-C6 endplate width is 13 to 26 mm with the spreadsheet's pixel size (17 fail).
- **C2 centroid.** CSXA does not define it. The prompt defines it by construction from the two C2 corners (0.75 endplate lengths toward the head, 0.2 toward the posterior corner), which puts the key within 3 mm in 95.2% and within 4 mm in 99.4% of cases; the 31 cases more than 4 mm off are dropped.
- **Repeat images.** CSXA holds some radiographs under two or three ids (re-captured with another crop, toolbar or inverted display, sometimes with another age in the file name). A landmark-aligned, high-passed correlation of at least 0.80, or 256-bit difference hashes at most 16 bits apart, marks the same radiograph; 90 such pairs were found, each looked at, and 87 images dropped. Different people correlate at most 0.77 and stay at least 21 hash bits apart.
- **Splits.** 70/10/20 by person (one image each after the repeat check), ordered by a salted hash.
- **Guessable cases dropped.** Per hash fold, 14 blind shapes (mean, median and 5 k-means shapes, in image-normalised coordinates and in mm from the image centre) learned on the other folds; a case goes when one puts all 23 keypoints within tolerance (none does).
- **Why only `strict`.** A config passing at k of 23 needs a k where blind shapes pass at most 1% and a two-point oracle (mean shape placed on the true C2 centroid and C7 posterior-inferior corner) at most 5% of cases. The oracle passes 19.4% at k = 21 and 9.4% even at 23, so only `strict` ships.
- **No model in the loop.** Selection uses the annotations, the spreadsheet, the images, fixed seeds and fixed scripts only.
