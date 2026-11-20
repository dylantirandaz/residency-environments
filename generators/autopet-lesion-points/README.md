# autopet-lesion-points generator

Builds and checks the dataset [`tirandazdylan/autopet-lesion-points`](https://huggingface.co/datasets/tirandazdylan/autopet-lesion-points) from [FDG-PET-CT-Lesions](https://www.cancerimagingarchive.net/collection/fdg-pet-ct-lesions/) (TCIA, defaced release, CC BY 4.0). Each script declares its own dependencies and resolves them as of 2026-11-01 (`exclude-newer`), so plain `uv run` works. The PT and SEG part of the NBIA series list and the clinical CSV are checksum-pinned in the builder, and the pin of every PET and SEG series goes into `build_report.json` and the dataset. The pin is a hash of the DICOM content: the SHA-256 of the sorted SHA-256 values of the series' `.dcm` files (`pet_dicom_sha256`, `seg_dicom_sha256`). It reproduces on a fresh download. The SHA-256 of the zip itself (`pet_zip_sha256`, `seg_zip_sha256`) is only a record of the download the build used, because NBIA stamps the zip entries with the download time and the zip hash changes from one download to the next.

| Script                | What it does                                                                                                                                      |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| `build_dataset.py`    | Downloads the SEG and PET series from TCIA (public NBIA API, no login), applies the lesion rules, renders the projections and writes the data.    |
| `validate_dataset.py` | Rebuilds every key and image from the SEG zips and the PET cache without the builder's code, checks every row, and runs the environment's scorer. |
| `mutation_test.py`    | Plants 17 faults in the test split; the validator must catch every one.                                                                           |
| `upload_dataset.py`   | Uploads a complete build to the Hugging Face Hub (private unless `--public`).                                                                     |
| `detectors.py`        | The cheap detectors and the physiological-uptake atlas, shared by the builder, the validator and `scripts/autopet-lesion-points/baselines.py`.    |
| `blind.py`            | The search for blind fixed point sets, shared by the builder and `baselines.py`.                                                                  |
| `card.py`             | The dataset card, written from `build_report.json`.                                                                                               |

```bash
uv run generators/autopet-lesion-points/build_dataset.py --work-dir ~/autopet-build
uv run generators/autopet-lesion-points/validate_dataset.py --work-dir ~/autopet-build
uv run generators/autopet-lesion-points/mutation_test.py --work-dir ~/autopet-build
uv run scripts/autopet-lesion-points/baselines.py --dataset ~/autopet-build/dataset --json baselines.json --markdown baselines.md
uv run generators/autopet-lesion-points/build_dataset.py --work-dir ~/autopet-build --card-only --baselines baselines.md
uv run generators/autopet-lesion-points/upload_dataset.py --repo-id <user>/autopet-lesion-points --dataset ~/autopet-build/dataset
```

Use a dedicated work directory. SEG zips (about 19 MB in all) stay in `downloads/seg/`. Each PET zip (18 to 40 MB) is read once, reduced to its six SUV projections and its defacing blank in `cache/<study>.npz` (about 3 MB each), and deleted, so an interrupted build resumes, a rebuild from the cache needs no network, and the work directory peaks at about 1.5 GB. `--fetch-only` stops after the downloads, `--out DIR` writes the dataset elsewhere, and `--patients N` builds a small partial dataset from N patients of each split. The validator takes the PET-derived numbers (projections, blank, SUV factor) from the cache; checking those against TCIA again means deleting a study's cache file and rebuilding it. A study's cache file also stores `pet_dicom_sha256` and `pet_dicom_files` of the series it was made from; a fresh download reproduces them, so a second download can be checked against the cache without re-deriving anything.

## How the tasks are made

- **One task is one projection.** A maximum-intensity projection of the PET volume in SUV, inverted grey (SUV 0 white, 8 and above black), isotropic pixels, 960 pixels high. Validation and test take the front view of each study; train adds views turned 30, 60, 90, 120 and 150 degrees around the body axis toward the patient's left. The prompt names the view.
- **Grids.** The SEG frames are stored with flipped rows relative to the PET (their column direction is -y); both are mapped to one patient-aligned grid through their DICOM geometry before anything is projected.
- **Targets.** 3-D connected lesion components, projected along the view; projections that overlap, touch or lie within 6.5 mm (pixel centre to pixel centre on the native PET grid) form one target. The prompt says "within about 6 mm" and states the image's pixel size. A target whose lesions leave a depth gap over 20 mm along the view is ambiguous and drops the view.
- **Defacing.** The blank prism is a compact area of the axial plane (filling at least 95% of its convex hull) whose columns share one zero run: the leading zero run when the prism reaches the top slice, otherwise each column's longest zero run (raised arms show above the prism in whole-body scans). The whole prism must be zero. A lesion within 20 mm of it drops the study; a target overlapping its projection drops the view.
- **Visibility.** On the MIP smoothed by a 2 mm Gaussian, each target's peak display SUV must beat the median of a 5 to 15 mm ring by 1.0 SUV and by a factor of 1.3.
- **Split by patient.** 20% of patients to test, 10% to validation, the rest to train, by a salted hash, over patients with a study that gives 1 to 8 unambiguous front-view targets from the masks alone.
- **Guessable cases dropped.** Per angle and per size n from 1 to 8, the best fixed set of n points and the five best sets are learned on the candidates of the other four patient folds; a task any of them passes is dropped.
- **Detector flags and `hard`.** Four detector families run on each task image; a family passes a task when one of its five best settings (chosen on train) gives an exactly correct list. The `hard` config keeps the tasks no family passes.
- **No model in the loop.** Selection uses the masks, the PET values, fixed seeds and fixed scripts only.
