# Lung Nodule List

An agent gets one low-dose chest CT scan and must list every lung nodule that four radiologists all marked. This is the everyday job of a radiologist reading a lung cancer screening scan: report every nodule, so each one can be followed up. A lung nodule is a small round spot in the lung, a few millimetres to a few centimetres across, that may be a scar, an old infection or an early cancer.

Each task is one CT volume, given as the file `ct.npz` in the sandbox: the array `hu` holds Hounsfield units (int16) in the axis order (z, y, x), with z running from the feet toward the head, y from front to back and x from the patient's right to left. The prompt states the shape and the voxel spacing. The agent ends its reply with `Answer: {"nodules": [[z, y, x], ...]}` in voxel indices. The reward is 1 only when the list is right as a whole, else 0:

- **Required nodules (targets).** Every nodule that all 4 readers marked, whose median diameter over the 4 readers is 4 to 30 mm, and that is not calcified. Each needs its own point within `max(8 mm, 0.75 x diameter)` of the readers' mean centre.
- **Optional points.** A point is neither required nor penalised when it lies in a don't-care zone: a nodule fewer than 4 readers marked, a calcified nodule, a nodule outside 4 to 30 mm, any other finding a reader recorded, or a calcified focus in the lung (a spot above 200 HU of 3 mm or more). Zones use the same radius rule.
- **Anything else fails the task**, and so does a missed target or more than 30 points.

The prompt says all of this plainly but never how many targets a scan has. Scans with no target are left out, since an empty answer would pass them. A second text part says what the sandbox holds: "The scan is saved as ct.npz in the working directory (load it with numpy.load). Python 3 has Pillow and NumPy installed. The sandbox has no network."

Why calcified nodules are optional: an earlier 8-case pilot of this task shape on LIDC (3 of 4 readers, PNG slices) was judged hard but fair, except that calcified granulomas made it unfair, because readers marked them inconsistently. So calcified nodules never count as targets, and dense spots are excused.

## Data

The dataset `tirandazdylan/lung-nodule-list` is not on the Hugging Face Hub yet, so `DATASET_REVISION` in [`taskset.py`](lung_nodule_list/taskset.py) is `None`. Build it with [`generators/lung-nodule-list`](../../generators/lung-nodule-list) and pass the build directory with `--env.taskset.dataset <work-dir>/dataset`. The volumes are stored as `volumes/<task_id>.npz` beside the parquet tables, and the taskset fetches the one a task needs at setup (from the local build or with `hf_hub_download`), checking its SHA-256. They are 10 to 60 MB each, too big to copy into every trace record.

Two sources, one task shape:

| Source    | Scans                                                      | Reads                                                                                                     | Licence   |
| --------- | ---------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- | --------- |
| NLST501   | NLST low-dose screening CT, from the Imaging Data Commons  | 4 of 20 board-certified radiologists per scan, independent, blinded to clinical data, no unblinded phase | CC BY 4.0 |
| LIDC-IDRI | LIDC-IDRI CT (screening and diagnostic), from the IDC      | 4 thoracic radiologists per scan, blinded reads followed by an unblinded review of the others' marks     | CC BY 3.0 |

### Planned counts (all rules that need no pixels)

The plan reads every series header (spacing from the DICOM, not the tables). These are exact counts before the rules that need the volume: the density rule, the contrast check and the blind-guess check.

| Source    | Split      | Scans | Patients | Candidate targets |
| --------- | ---------- | ----: | -------: | ----------------: |
| NLST501   | train      |   214 |      214 |               416 |
| NLST501   | validation |    31 |       31 |                51 |
| NLST501   | test       |    61 |       61 |               131 |
| LIDC-IDRI | train      |   337 |      334 |               521 |
| LIDC-IDRI | validation |    49 |       48 |                68 |
| LIDC-IDRI | test       |    96 |       96 |               144 |
| all       | all        |   788 |      784 |             1,331 |

| Step                                                                     | NLST501 | LIDC-IDRI |
| ------------------------------------------------------------------------ | ------: | --------: |
| Series with reads                                                         |     501 |     1,018 |
| Dropped: more than one XML read file, or not exactly 4 reading sessions   |       0 |         9 |
| Dropped: not 4 readers in the table                                       |       2 |         0 |
| Dropped: NLST501 filled a gap by copying slices                           |       2 |         0 |
| Dropped: prone (DICOM patient position)                                   |       0 |        14 |
| Dropped: missing, doubled or irregular slices                             |       5 |         9 |
| Dropped: slice spacing over 3 mm                                          |       0 |         3 |
| Dropped: a read names a slice the series does not have                    |       0 |         3 |
| Clusters of reader marks                                                  |   5,516 |     2,595 |
| Clusters all 4 readers marked                                             |     734 |       872 |
| of which outside 4-30 mm                                                  |      10 |        26 |
| of which 4-30 mm but rated calcified by a majority of the raters          |     126 |       113 |
| Candidate targets                                                         |     598 |       733 |
| Dropped: no candidate target                                              |     186 |       498 |
| Scans planned                                                             |     306 |       482 |

### Pilot build (test split only)

A pilot of 25 test-split scans kept 21, with 35 targets: one was dropped for having no lung mask and three by the fixed-point guard. Volumes run 21 to 164 MB, 65 MB on average, so the full build of 788 scans comes to about 51 GB. The validator passes on it and the mutation test catches 21 of 21 planted faults.

| Source    | Scans | Solved by the LoG detector | In `hard` |
| --------- | ----: | -------------------------: | --------: |
| NLST501   |    11 |                          1 |        10 |
| LIDC-IDRI |    10 |                          3 |         7 |
| all       |    21 |                          4 |        17 |

## Gold defensibility

| Question                    | NLST501                                                                                                                                      | LIDC-IDRI                                                                                                                       |
| --------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| Who read                    | 20 board-certified radiologists (8 junior, 7 mid-level, 5 senior), each scan by exactly 4 of them                                            | 12 thoracic radiologists at 5 sites, 4 per scan                                                                                 |
| Blinding                    | Blinded to NLST clinical data and to each other; no consensus and no unblinded phase                                                         | A blinded read, then an unblinded read in which each reader saw the others' blinded marks; the final (unblinded) reads are used |
| Per-reader release          | Every reader's findings are released separately (TL, Mass, NTL with centre, diameter and, for the 6 most suspicious, calcification)          | Every reader's final marks are released separately (outlines for 3 mm or more, points for smaller nodules and non-nodules)      |
| Agreement rule here         | All 4 readers marked it as a nodule (TL or Mass)                                                                                             | All 4 readers outlined it as a nodule of 3 mm or more                                                                           |
| Independence of 4/4         | Fully independent                                                                                                                            | Not fully independent: a reader could add a nodule after seeing another reader's mark                                           |
| Licence                     | Images CC BY 4.0 (NLST); reads CC BY 4.0 (LIDC-annot-NLST501)                                                                                | Images and reads CC BY 3.0                                                                                                      |

Each row stores `source_name` and `gold_protocol`, and `--env.taskset.source NLST501` keeps only the fully independent reads. The key is the mean of the four readers' centres; for NLST501 that is the centre each reader declared, for LIDC-IDRI the area-weighted centroid of each reader's outlines. Diameters are the readers' reported measures (NLST501) or the longest chord of an outline (LIDC-IDRI, whose outlines are drawn just outside the nodule, so these run a little large).

Things a reviewer should know:

- **Calcification.** NLST501 readers rated calcification only for their 6 most suspicious lesions; 3,170 TL and Mass rows are unrated, and the vote counts only the readers who rated. The density rule backs this up from the pixels (see below). A nodule that is calcified but not dense enough for the rule and that most raters called non-calcified stays a target.
- **Contrast-enhanced scans are left out.** Enhanced vessels pass a 200 HU rule, so the builder drops a scan when the 99.9th percentile of HU inside its lung mask exceeds 150 HU. This affects LIDC-IDRI only; NLST is unenhanced screening CT.
- **No model was used** to choose, label or filter anything.

## Rules in detail

[`generators/lung-nodule-list/README.md`](../../generators/lung-nodule-list/README.md) lists every rule and constant. In short:

- **Clusters.** Nodule marks of different readers join when their centres lie within `max(5 mm, 0.5 x larger diameter)`; complete linkage, one mark per reader.
- **Calcified (a 4/4 cluster becomes a don't-care zone).** A strict majority of the readers who rated it said calcified (LIDC `calcification` 1-5; NLST501 Solid, Central, Non-central, Popcorn or Laminated), or the density rule: the mean HU of the 3 x 3 x 3 voxel block around the brightest voxel within half the diameter of the centre exceeds 200 HU.
- **Calcified foci.** Connected components (face connectivity) of voxels above 200 HU inside the lung mask, with an equivalent sphere diameter of at least 3 mm. Their centres are don't-care zones.
- **Input.** Slices sorted feet to head, HU rounded and clipped to -1024..3071, cropped to the bounding box of a simple lung mask plus 10 mm. Only standard axial supine series with slice spacing of 3 mm or less and no missing or irregular slices. No coordinates, IDs or reader data in what the model sees; the file holds `hu`, `spacing_mm` and `offset` (where the crop starts in the original series).
- **Splits.** By patient within each source, salted hash: 20% test, 10% validation, 70% train.
- **`hard`.** The tasks no cheap 3D detector solves: a scale-normalised Laplacian of Gaussian and a Hessian dot filter, peaks inside the lung mask, the first k candidates for k in 1, 2, 3, 5 and 8.
- **Blind guesses.** A scan where the volume centre or the lung centroid alone would pass is dropped. The empty answer fails every scan.

## Run

The environment gives the agent no tools. A coding harness plays each task in a fresh Prime sandbox with the midog-mitosis image (Python, NumPy, Pillow) and no network but the model's API. The targets never enter the sandbox.

```bash
uv pip install -e ./environments/lung-nodule-list
# until the dataset is on the Hub, add --env.taskset.dataset <build dir> to each eval
uv run --no-sync eval @ configs/lung-nodule-list/pi.toml -m <model> --sampling.reasoning-effort high -n 1 -r 2
uv run --no-sync eval @ configs/lung-nodule-list/pi.toml -m <model> --sampling.reasoning-effort high -n 24 -r 5
uv run scripts/lung-nodule-list/report.py outputs/<run-dir>
uv run --no-sync validate --taskset.id lung-nodule-list --only-gold
```

The configs give each attempt an 8 GB sandbox, since 3D filters on a float copy of a volume need several GB. `num_examples` in `pyproject.toml` is 24; set it to the test split size after a full build. Recorded but not rewarded: `nodules/answered`, `nodules/n_points`, `nodules/n_targets`, `nodules/n_matched`, `nodules/recall`, `nodules/n_unexplained` (points that are neither a match nor excused), `nodules/n_excused` and `nodules/too_many`. Taskset options (`--env.taskset.*`): `dataset`, `revision`, `config` (`tasks` or `hard`), `split`, `source` (`all`, `NLST501` or `LIDC-IDRI`).

## Scoring

[`scoring.py`](lung_nodule_list/scoring.py) holds pure functions with no verifiers import.

- The answer is the text after the last non-empty `Answer:` that starts a line (`*`, `_` and backticks are ignored). All of it must be one JSON object whose `"nodules"` value is a list of `[z, y, x]` number triples. Anything else scores 0.
- Distances are in millimetres: voxel offsets times the spacing.
- The answer passes when some one-to-one matching covers every target and every point outside all don't-care zones can be matched to a target. By the Mendelsohn-Dulmage theorem these two conditions together mean one matching covers both, so no search over assignments is needed.
- A second point on the same target fails, unless it falls in a don't-care zone.
- The stored answer scores 1 on every task and the empty answer 0 (checked by the validator and by `validate`).

## Limitations

- The key is four readers' marks, not pathology. Four readers agreeing is strong evidence that a nodule is there, but a real nodule that one reader missed is optional, not required, and a point on a nodule nobody marked fails.
- LIDC-IDRI four-reader agreement followed an unblinded review, so it is weaker evidence than NLST501's.
- The density rule and the calcified foci use a fixed 200 HU threshold; in noisy low-dose scans a few non-calcified spots may pass it and become optional.
- The lung mask is a threshold-and-fill heuristic. It sets the crop and where calcified foci are looked for; it can miss lung near the diaphragm or include a little of the airway.
- Large NTL findings (pleural effusion, big masses) can have large don't-care radii.
- A research benchmark, not a clinical tool.

## Citation

Code [Apache-2.0](LICENSE). Data: NLST and NLST501 CC BY 4.0, LIDC-IDRI CC BY 3.0. Cite:

- Renoust, B., et al. LIDC-annot-NLST501: LIDC-IDRI-like multi-reader annotations of lung nodules on NLST CT scans. The Cancer Imaging Archive.
- National Lung Screening Trial Research Team (2013). Data from the National Lung Screening Trial (NLST). The Cancer Imaging Archive. [10.7937/TCIA.HMQ8-J677](https://doi.org/10.7937/TCIA.HMQ8-J677)
- Armato III, S. G., et al. (2015). Data From LIDC-IDRI. The Cancer Imaging Archive. [10.7937/K9/TCIA.2015.LO9QL9SX](https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX)
- Armato III, S. G., et al. The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI). Medical Physics 38(2), 915-931 (2011). [10.1118/1.3528204](https://doi.org/10.1118/1.3528204)
- Fedorov, A., et al. National Cancer Institute Imaging Data Commons. RadioGraphics 43(12) (2023). [10.1148/rg.230180](https://doi.org/10.1148/rg.230180)

TCIA asks for this acknowledgement: "The authors acknowledge the National Cancer Institute and the Foundation for the National Institutes of Health, and their critical role in the creation of the free publicly available LIDC/IDRI Database used in this study."
