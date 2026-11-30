# lung-nodule-list generator

Builds and checks the dataset [`tirandazdylan/lung-nodule-list`](https://huggingface.co/datasets/tirandazdylan/lung-nodule-list) from two sets of four-reader nodule reads on low-dose chest CT: [LIDC-annot-NLST501](https://www.cancerimagingarchive.net/collection/lidc-annot-nlst501/) on NLST scans (CC BY 4.0) and [LIDC-IDRI](https://www.cancerimagingarchive.net/collection/lidc-idri/) (CC BY 3.0). The CT series come from the public Imaging Data Commons bucket (`idc-open-data`, no login). Each script declares its own dependencies and resolves them as of 2026-11-01 (`exclude-newer`), so plain `uv run` works.

| Script                | What it does                                                                                                                                                                                 |
| --------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `build_dataset.py`    | Plans every scan from the reads and the DICOM headers, then streams the chosen series one at a time (fetch into memory, convert, crop, keep only the `.npz`) and writes the dataset.         |
| `validate_dataset.py` | Rebuilds every key from the sources and the stored volumes with its own code, checks every row and file, and runs the environment's scorer. `--refetch N` compares N volumes with the DICOM. |
| `mutation_test.py`    | Plants 22 faults in the test split; the validator must catch every one.                                                                                                                |
| `upload_dataset.py`   | Uploads a complete build to the Hugging Face Hub (private unless `--public`), resumable.                                                                                                               |
| `detectors.py`        | The simple lung mask and the two cheap 3D blob detectors, shared by the builder, the validator and `scripts/lung-nodule-list/baselines.py`.                                                  |
| `card.py`             | Renders the dataset card from `build_report.json`.                                                                                                                                           |

```bash
uv run generators/lung-nodule-list/build_dataset.py --work-dir ~/nodule-build --plan-only
uv run generators/lung-nodule-list/build_dataset.py --work-dir ~/nodule-build
uv run generators/lung-nodule-list/validate_dataset.py --work-dir ~/nodule-build --refetch 3
uv run generators/lung-nodule-list/mutation_test.py --work-dir ~/nodule-build
uv run scripts/lung-nodule-list/baselines.py --dataset ~/nodule-build/dataset --json baselines.json
uv run generators/lung-nodule-list/upload_dataset.py --repo-id <user>/lung-nodule-list --dataset ~/nodule-build/dataset
```

## Inputs and pins

| Input                                                                       | How it is pinned                                                       |
| --------------------------------------------------------------------------- | ---------------------------------------------------------------------- |
| NLST501 tables: annotations, patients, readers, series, correction (CSV)    | SHA-256 of each file in the builder and the validator                  |
| `LIDC-XML-only.zip`                                                         | SHA-256 in the builder and the validator                               |
| `idc-index-data` 25.0.5 wheel from PyPI (the IDC series index, a parquet)   | Version and SHA-256 of the wheel; only the needed rows are kept        |
| CT series (DICOM) from `idc-open-data` on S3                                | Every voxel's checksum per task (`hu_sha256`), plus the `.npz` SHA-256 |

The 24 NLST501 series that the annotators corrected have new series UIDs, and the annotations use those. The corrected series are in IDC too (analysis result `lidc_annot_nlst501`), so the builder fetches exactly the series the readers annotated. The 2 series corrected by copying slices into a gap are left out.

## How a build runs

1. **Plan.** Read both sets of reads, list each series in the bucket and fetch the header of every slice with an HTTP range request (cached in `<work-dir>/headers`, about 25 MB for 1,500 series). Check the geometry, place every reader mark in voxels, cluster the marks and keep the scans with at least one candidate target. Split the patients. `--plan-only` stops here and writes `plan_report.json`.
2. **Volumes.** For each chosen scan: fetch every slice into memory, convert to HU, check each slice against its cached header, crop to the lung bounding box plus 10 mm, apply the density rule and find the calcified foci, run the detectors and the blind guesses, and write `<work-dir>/volumes/<task_id>.npz` and `<work-dir>/scans/<task_id>.json`. No DICOM touches the disk. A finished scan is skipped on a rerun, so an interrupted build resumes. Before each scan the builder checks that the disk has room for it plus `--min-free-mb` (400 by default) and stops cleanly otherwise.
3. **Write.** Rank the rows by salted hash, write `tasks` and `hard` as one parquet file per split, hard-link the volumes into `<out>/volumes`, and write `build_report.json` and the dataset card.

`--split test --limit N` builds the first N test scans of each source in hashed order into `dataset-partial`. `upload_dataset.py` refuses a partial build.

## Coordinates

- The volume is `hu[z, y, x]`: slices sorted by `ImagePositionPatient` z, ascending, so z runs from the feet to the head; y is the DICOM row (front to back) and x the column (patient's right to left). Only standard axial supine orientation is accepted (`ImageOrientationPatient` 1,0,0,0,1,0 and position HFS, FFS or unset), so this holds for every task.
- NLST501 `location_x` and `location_y` are the column and row. `location_z` counts slices from the head end, starting at 1, so the slice index is `n_slices - location_z`. This was checked on the images, not taken from the documentation: on the first 6 NLST scans fetched, 168 of 169 reader marks of 8 mm or more land on tissue denser than -400 HU with this mapping, against 137 with a 0-based count and far fewer with any other flip. The validator also checks every task: at least half of its targets must have a mean above -750 HU within `max(1.5 mm, d / 4)` of the centre.
- LIDC-IDRI marks give the slice by SOP instance UID; x and y are the column and row of the contour points.

## Rules

| Rule                          | Value                                                                                                                                                                  |
| ----------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Readers                       | Exactly 4: NLST501 every series; LIDC-IDRI series with one XML read file of four reading sessions                                                                      |
| Geometry                      | Slice spacing at most 3 mm, every gap within 0.05 mm of the median (no missing or doubled slices), square pixels, one grid, uncompressed pixels, supine axial          |
| IV contrast                   | DICOM ContrastBolusAgent names an IV agent: dropped. Unset, NONE, H2O, oral or rectal only and `W/O ...` count as unenhanced                                           |
| Nodule marks                  | NLST501 TL and Mass rows; LIDC nodules outlined at 3 mm or more (centre: area-weighted outline centroid; diameter: longest chord of an outline)                         |
| Other marks (don't care only) | NLST501 NTL rows; LIDC small-nodule points and non-nodule points                                                                                                       |
| Clusters                      | Marks of different readers link when within `max(5 mm, 0.5 x larger diameter)`; complete linkage, one mark per reader, pairs merged in order of distance               |
| Targets                       | Clusters of all 4 readers, median diameter 4 to 30 mm, not calcified                                                                                                   |
| Calcified (ratings)           | A strict majority of the readers who rated it said calcified (LIDC `calcification` 1-5; NLST501 `tl_calcification` other than Absent)                                  |
| Calcified (density)           | Mean HU of the 3 x 3 x 3 block around the brightest voxel within half the diameter of the centre above 200 HU                                                          |
| Calcified foci                | Connected components (face connectivity) of voxels above 200 HU inside the lung mask with an equivalent sphere diameter of at least 3 mm                                |
| Radii                         | `max(8 mm, 0.75 x diameter)` for targets and every zone (unknown diameter: 8 mm)                                                                                       |
| Dropped scans                 | No target; more than 30 targets; empty lung mask; a target outside the lung crop; the volume centre, the lung centroid or a fixed point learned on other folds passes  |
| Splits                        | By patient within each source, salted hash: 20% test, 10% validation, 70% train                                                                                        |
| Lung mask                     | Air below -400 HU not touching a side face, components of at least 25% of the largest and 50 mL, holes filled slice by slice                                           |
| Crop                          | Lung-mask bounding box plus 10 mm on every side, clipped to the scan                                                                                                   |
| Volume file                   | `.npz` (deflate, fixed timestamps) of `hu` (int16, clipped to -1024..3071), `spacing_mm` (float64, z y x) and `offset` (int64, the crop's first voxel in the series) |
| Detectors                     | Scale-normalised 3D LoG and a Hessian dot filter at sigma 1 to 5 mm, peaks in the lung mask, 10 mm suppression, first k for k in 1, 2, 3, 5, 8                         |
| No model in the loop          | Selection uses the reads, the images, fixed seeds and fixed scripts only                                                                                                |
