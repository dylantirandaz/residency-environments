# lidc-nodule-point generator

Builds and checks the dataset [`tirandazdylan/lidc-nodule-point`](https://huggingface.co/datasets/tirandazdylan/lidc-nodule-point) from [LIDC-IDRI](https://www.cancerimagingarchive.net/collection/lidc-idri/) (TCIA, CC BY 3.0). Each script declares its own dependencies and resolves them as of 2026-11-01 (`exclude-newer`), so plain `uv run` works. The XML zip and the CT part of the NBIA series list are checksum-pinned in the builder, and the SHA-256 of every slice goes into `build_report.json`.

| Script                | What it does                                                                                                                                              |
| --------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `build_dataset.py`    | Downloads the LIDC XML reads and one DICOM slice per task from TCIA (public NBIA API, no login), chooses the slices, renders them and writes the dataset. |
| `validate_dataset.py` | Rebuilds every task from the XML and the cached slices without the builder's code, checks every row and image, and runs the environment's scorer.         |
| `mutation_test.py`    | Plants 17 faults in the test split; the validator must catch every one.                                                                                   |
| `upload_dataset.py`   | Uploads a complete build to the Hugging Face Hub (private unless `--public`).                                                                             |
| `detectors.py`        | The simple lung mask and the cheap detectors, shared by the builder, the validator and `scripts/lidc-nodule-point/baselines.py`.                          |

```bash
uv run generators/lidc-nodule-point/build_dataset.py --work-dir ~/lidc-build
uv run generators/lidc-nodule-point/validate_dataset.py --work-dir ~/lidc-build
uv run generators/lidc-nodule-point/mutation_test.py --work-dir ~/lidc-build
uv run scripts/lidc-nodule-point/baselines.py --dataset ~/lidc-build/dataset --json baselines.json --markdown baselines.md
uv run generators/lidc-nodule-point/build_dataset.py --work-dir ~/lidc-build --card-only --baselines baselines.md
uv run generators/lidc-nodule-point/upload_dataset.py --repo-id <user>/lidc-nodule-point --dataset ~/lidc-build/dataset
```

Use a dedicated work directory. Downloads (about 740 MB of gzip-compressed slices) are cached under `downloads/`, so an interrupted build resumes and a rebuild needs no network; a slice TCIA does not serve leaves a `.missing` marker. A rebuild from the cache wrote byte-identical parquet shards and `build_report.json`. `--out DIR` writes the dataset elsewhere, and `--patients N` builds a small partial dataset from N patients of each split for testing.

## How the tasks are made

The build of 19 November 2026 has 2,504 tasks in `tasks` (train 2,073, validation 137, test 294) from 1,485 nodules of 732 patients, and 1,041 in `hard` (867, 55, 119). The dataset card lists the count at every step.

- **One task is one slice.** An axial CT slice in a lung window (-1350 to 150 HU, 1000 x 1000 pixels) on which at least two radiologists outlined one nodule and no reader marked anything else. The answer is the mean of the readers' contour centroids; the reward is 1 within 30 canvas units.
- **Reads.** CT series with exactly one XML read file, at most four reading sessions and unambiguous slice positions. A reader's outline on a slice is the area inside its inclusion contours minus its exclusion contours.
- **Nodules.** Outlines of different readers belong to one nodule when, on a slice both outlined, their centroids lie within 15 CT pixels. A nodule needs two or more readers and no reader twice.
- **Slice rules.** At least two readers outlined it on the slice, their centroids lie within 8 CT pixels of each other, the mean outlined area is a disc of at least 3 mm, and no reader made any other mark on the slice. The pixel spacing comes from the DICOM, so the builder first fetches one slice per series.
- **Split by patient.** 20% of patients to test, 10% to validation, the rest to train, by a salted hash. Validation and test take each nodule's key slice; train takes every qualifying slice at least 3 mm apart, greedily from the key slice outward.
- **Guessable cases dropped.** A slice goes when the image centre, the lung-mask centre, the best fixed point or one of five fixed points (learned on other patients, five folds) lands within 30 units of its key. Train slices dropped after rendering are replaced by re-running the spacing rule.
- **Detector flags and `hard`.** Eight cheap detectors run on the task image itself; each row stores the rank of each detector's first hit in its top 5. The `hard` config keeps the rows no detector finds. A ninth family, `round_free`, is held out of that filter.
- **No model in the loop.** Selection uses the reads, fixed seeds and fixed scripts only.
