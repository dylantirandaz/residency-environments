# afids-brain-fiducials generator

Builds and checks the dataset [`tirandazdylan/afids-brain-fiducials`](https://huggingface.co/datasets/tirandazdylan/afids-brain-fiducials) from two AFIDs-annotated OpenNeuro datasets: [ds004471](https://doi.org/10.18112/openneuro.ds004471.v1.0.1) (LHSCPD, 40 subjects, 5 raters) and [ds004470](https://doi.org/10.18112/openneuro.ds004470.v1.0.1) (SNSX, 32 subjects, 3 raters), both at snapshot 1.0.1. OpenNeuro lists them as CC0 and the [afids-data](https://github.com/afids/afids-data) README as CC BY 4.0; the dataset ships under CC BY 4.0 with attribution. Each script declares its own dependencies and resolves them as of 2026-11-01 (`exclude-newer`), so plain `uv run` works.

This is an evaluation set: only 72 subjects with AFIDs annotations have openly redistributable images, too few to train on, so every task is in the `test` split.

| Script                | What it does                                                                                                                                                                                          |
| --------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `build_dataset.py`    | Downloads both snapshots (1.4 GB, no login), resamples and crops every T1w volume, computes the tolerances and the guessable-case filter, and writes the dataset, its card and `build_report.json`.   |
| `validate_dataset.py` | Rebuilds every checksum, key, rater placement, tolerance, crop, grey-level window and volume from the cached sources without the builder's code, checks every row, and runs the environment's scorer. |
| `mutation_test.py`    | Plants 26 faults in a copy of the dataset and its build report; the validator must catch every one.                                                                                                   |
| `upload_dataset.py`   | Uploads a complete build to the Hugging Face Hub (private unless `--public`). Not run so far.                                                                                                         |

```bash
uv run generators/afids-brain-fiducials/build_dataset.py --work-dir ~/afids-build
uv run generators/afids-brain-fiducials/validate_dataset.py --work-dir ~/afids-build
uv run generators/afids-brain-fiducials/mutation_test.py --work-dir ~/afids-build
uv run scripts/afids-brain-fiducials/baselines.py --dataset ~/afids-build/dataset --json baselines.json --markdown baselines.md
uv run generators/afids-brain-fiducials/build_dataset.py --work-dir ~/afids-build --card-only --baselines baselines.md
uv run generators/afids-brain-fiducials/upload_dataset.py --repo-id <user>/afids-brain-fiducials --dataset ~/afids-build/dataset
```

Use a dedicated work directory. The snapshot file lists come from OpenNeuro's GraphQL API and are pinned by a SHA-256; every file URL carries its S3 version id, and every downloaded file is checked against the SHA-256 in its git-annex key (images) or its git blob SHA-1. The AFIDs protocol is read at a pinned commit and checked by SHA-256. Files are cached under `downloads/`, so an interrupted build resumes and a rebuild needs no network. `--out DIR` writes the dataset elsewhere, `--limit N` builds a small partial dataset from N subjects of each source, and `--fetch-only` stops after the downloads. The validator imports `environments/afids-brain-fiducials/afids_brain_fiducials/scoring.py`. A full build takes about 2 minutes with 2 worker processes; the validator, which recomputes every blind shape of the guessable-case filter with its own k-means, about 4.

## How the tasks are made

The build of 21 November 2026 has 69 tasks (LHSCPD 37, SNSX 32), one per subject, all in `test`, under one config, `strict` (all 32 fiducials within tolerance). The dataset card lists the count at every step.

- **One task is one subject.** The agent gets `brain_t1.npy` (uint8, 150 x 200 x 160, 1 mm voxels, axis 0 to the patient's right, axis 1 anterior, axis 2 superior, about 4.8 MB) and answers with a JSON object of the 32 AFIDs in voxel coordinates. The key is the released AFIDs ground truth, the mean of the raters' placements. It equals the plain mean of the rater files in 69 of 72 subjects; in 3 SNSX subjects the authors left one rater's outlying ventral occipital horn placement out (4 fiducials in all, listed per row in `key_differs_from_rater_mean` and `rater_left_out`). The builder finds each such placement (the ground truth must equal the mean of all raters but one) and the validator finds it again on its own.
- **Fiducial files** are read by fiducial number, since rows are often out of order. One SNSX rater file numbers its left olfactory sulcal fundus 31 instead of 32 and is read as 32.
- **Volume.** Resampled (trilinear) onto a 1 mm grid on whole scanner millimetres. A head mask (largest region above 0.2 times the 99.5th percentile after a 2 mm Gaussian, holes filled) places the crop: centred left-right and front-back on the head mask's top 120 mm, top edge 10 mm above the vertex. The 1st and 99th percentile inside the head mask eroded by 12 mm map to 0 and 255, which keeps grey-white contrast on the gadolinium-enhanced 1.5 T LHSCPD scans. The crop never uses the fiducials.
- **Tolerances.** Per fiducial, the 95th percentile over all 296 rater-subject pairs of the distance from one rater to the mean of the subject's other raters, rounded up to 0.5 mm, at least 3 mm (3 to 7.5 mm). The 4 left-out placements are left out of the tolerances and the human reference (with them, RVOH would be 5.5 mm instead of 5.0 and LVOH 8.5 mm instead of 6.0).
- **Near duplicates.** Phase correlation of every pair of crops (reduced 3 times) and the distance between centred key shapes. The highest peak between two subjects is 0.12 against a threshold of 0.35; nothing is removed.
- **Guessable cases dropped.** Leave one subject out, the mean, median and k-means shapes (k = 3 and 5, 5 seeds each) of the other keys, learnt from all other subjects and from the same source only, in three image-derived frames (crop voxels, the head-mask centroid inside the crop, the head-mask centroid of the stored volume): 252 shapes per case. 3 subjects (ds004471 sub-131, sub-138, sub-150) are passed at 32 of 32 by one of these shapes and are dropped.
- **Threshold.** The threshold rule picks the most lenient k with blind pass@5 at most 1%, an oracle-anchored shape prior at most 5% and a single rater passing most rater-subject pairs. No k below 32 qualifies (the shape prior on the true fiducial centroid passes 9.7% at k = 31, and a single rater passes 49.7% at k = 32), so there is no `tasks` config. The sweep is in the card and in `build_report.json`.
- **Prompt.** The definitions quote the AFIDs protocol. Two notes restate the protocol's meaning in this array's anatomical terms (RVOH's "last visible coronal slice" becomes the most posterior one; PMJ's "ventral" is said to mean inferior, inside the brainstem); the environment README gives the reasons. The builder checks that every note not listed in `VERBATIM_EXCEPTIONS` appears word for word in the pinned protocol.
- **No model in the loop.** Selection uses the annotations, the images, fixed seeds and fixed scripts only.
