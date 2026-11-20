# LIDC Nodule Point

An agent looks at one slice of a chest CT scan and must point to the lung nodule that thoracic radiologists outlined on it. A lung nodule is a small round spot in the lung, a few millimetres to a few centimetres across, that may be a scar, an infection or an early cancer. The scans and the radiologists' outlines come from [LIDC-IDRI](https://www.cancerimagingarchive.net/collection/lidc-idri/) on The Cancer Imaging Archive.

Each task is one axial CT slice in a lung window (-1350 to 150 HU), 1000 × 1000 px, greyscale. On that slice at least two radiologists outlined the same nodule of 3 mm or more, and no reader marked anything else. The agent ends its reply with `Answer: x, y`, with x and y from 0 to 1000 across the image's width and height. The reward is 1 if the point lies within 30 units of the key, the mean of the readers' contour centroids on that slice; otherwise 0. One task is one image with one answer.

Every task has the same prompt:

> This is one axial slice of a chest CT shown in a lung window. Thoracic radiologists outlined one lung nodule (at least 3 mm across) on this slice. Give the centre of that nodule. End your reply with a line of the form Answer: x, y where x and y run from 0 to 1000 across the image width and height, with 0, 0 at the top-left corner.

A second text part follows it: "The image is also saved as image.jpg in the working directory. Python 3 has Pillow and NumPy installed. The sandbox has no network."

## Data

The dataset `tirandazdylan/lidc-nodule-point` (CC BY 3.0) is not on the Hugging Face Hub yet, so `DATASET_REVISION` in [`taskset.py`](lidc_nodule_point/taskset.py) is `None`. Set it to the release commit after the upload. Until then, build the dataset with [`generators/lidc-nodule-point`](../../generators/lidc-nodule-point) and pass the build's `dataset` directory with `--env.taskset.dataset <work-dir>/dataset`.

Two configs share one patient split:

- `tasks` (default): every slice that passes the rules below and that no blind guess passes.
- `hard`: the tasks of `tasks` on which none of eight cheap pixel detectors puts any of its first five candidates within 30 units of the key.

| Config  | Split      | Tasks | Nodules | Patients | Key slices | Other slices |
| ------- | ---------- | ----: | ------: | -------: | ---------: | -----------: |
| `tasks` | train      | 2,073 |   1,054 |      514 |      1,044 |        1,029 |
| `tasks` | validation |   137 |     137 |       74 |        137 |            0 |
| `tasks` | test       |   294 |     294 |      144 |        294 |            0 |
| `tasks` | all        | 2,504 |   1,485 |      732 |      1,475 |        1,029 |
| `hard`  | train      |   867 |     602 |      363 |        435 |          432 |
| `hard`  | validation |    55 |      55 |       41 |         55 |            0 |
| `hard`  | test       |   119 |     119 |       80 |        119 |            0 |
| `hard`  | all        | 1,041 |     776 |      484 |        609 |          432 |

The benchmark is the 294 test tasks of `tasks` (`-n 294`, the `num_examples` in `pyproject.toml`); the 119 test tasks of `hard` are the harder benchmark (`--env.taskset.config hard -n 119`).

Splits are by patient and seeded: of the 765 patients with a candidate slice, 20% go to test, 10% to validation and the rest to train, so no patient is in two splits. Validation and test hold one slice per nodule, its key slice. Train holds every qualifying slice of each nodule, kept at least 3 mm apart along the scan, so several train tasks can show one nodule.

- **Source.** The LIDC-IDRI XML reads (`LIDC-XML-only.zip`, SHA-256 pinned in the builder) and one DICOM slice per task from TCIA's public NBIA API, each slice's SHA-256 stored in the `slice_sha256` column. Up to four radiologists read each scan, first blinded and then unblinded to the others' marks, with no forced consensus.
- **Reads.** CT series with exactly one XML read file of at most 4 reading sessions and an unambiguous slice numbering: 1,007 series of 999 patients.
- **Nodules.** Two readers' outlines are one nodule when, on a slice both outlined, their centroids lie within 15 CT pixels; groups chain. A nodule needs 2 or more readers and no reader twice.
- **Slices.** A slice qualifies when at least 2 readers outlined the nodule there, every two readers' centroids lie within 8 CT pixels of each other, the mean outlined area equals a disc of at least 3 mm, and no reader made any other mark on the slice (no other nodule outline, small-nodule point or non-nodule mark). The key slice of a nodule is the qualifying slice with the most readers, then the largest summed outline area.
- **Key.** The mean of the readers' contour centroids on the slice, in CT pixels, mapped to the canvas as `(x + 0.5) * 1000 / 512`. The dataset's `answer` column gives it to one decimal.
- **Image.** DICOM to HU, clipped to -1350 to 150 HU, padding outside the scanner's field set to black, resized from 512 to 1000 px (bicubic), baseline JPEG at quality 95 with no EXIF and no comment, in the stored orientation (radiological convention). 54 tasks (4 in test) come from scans of patients lying prone; shown as stored, they appear upside down relative to the supine scans, with the spine at the top, and their keys follow the image as stored. Nothing is drawn on the image. Mean size 199 kB, largest 440 kB.
- **Guessable slices are dropped, in every split.** A slice goes when a policy that never looks for the nodule lands within 30 units of its key: the image centre, the centre of a simple lung mask of the slice, the best fixed point, or any of five fixed points chosen greedily on a 5-unit lattice. The fixed points are learned on other patients' key slices (5 patient folds, cross-fitted).

| Step                                                                 | train | validation | test |
| -------------------------------------------------------------------- | ----: | ---------: | ---: |
| candidate slices (train: every qualifying slice; others: key slices) | 5,330 |        142 |  324 |
| dropped: hit by the image centre                                     |     4 |          0 |    0 |
| dropped: hit by the best fixed point (held-out patients)             |    56 |          0 |    4 |
| dropped: hit by one of five fixed points (held-out patients)         |   400 |          5 |   29 |
| dropped: hit by the lung-mask centre (of those left)                 |    12 |          0 |    1 |
| dropped as guessable (any of the above)                              |   416 |          5 |   30 |
| skipped: within 3 mm of a kept slice of the nodule                   | 2,841 |          0 |    0 |
| tasks (`tasks` config)                                               | 2,073 |        137 |  294 |
| left out of `hard`: a detector finds it at top-5                     | 1,206 |         82 |  175 |
| tasks (`hard` config)                                                |   867 |         55 |  119 |

The policies overlap, so the dropped rows do not add up. Before that, 11,903 outlined slices of 1,829 nodules lost 1,428 for fewer than 2 readers, 69 for reader centroids more than 8 px apart, 282 for a mean outline under 3 mm, 2,644 for another mark on the slice and 4 that TCIA did not serve, leaving 7,476 qualifying slices of 1,591 nodules. The dataset card and `build_report.json` carry every count, the pinned inputs, every excluded candidate with its reason and the patients of every split. How the dataset is built and checked: [`generators/lidc-nodule-point`](../../generators/lidc-nodule-point).

## Run

The environment gives the agent no tools. A coding harness, an agent program such as Pi, Claude Code or Codex, plays each task with its own tools. Every attempt runs in a fresh Prime Intellect sandbox, an isolated container holding only the prompt and `image.jpg` (with Python, Pillow and NumPy). It uses the midog-mitosis sandbox image and network policy: the answers never enter the sandbox, and it cannot reach the internet except the model's API (DNS lookups still resolve; midog-mitosis measured this with its egress probe, and it was not repeated here). You need a model that reads images, `verifiers>=0.3.1` (the framework this environment runs on; its CLI is `eval`, `vf-eval` in newer versions) and a `PRIME_API_KEY`.

```bash
uv pip install -e ./environments/lidc-nodule-point
# until the dataset is on the Hub, add --env.taskset.dataset <build dir> to each eval
# quick check: 1 task, 2 attempts
uv run --no-sync eval @ configs/lidc-nodule-point/pi.toml -m anthropic/claude-opus-5.5 --sampling.reasoning-effort high -n 1 -r 2
# full evaluation: start the image relay (see pi.toml), then the 294 test tasks, five attempts each
uv run scripts/midog-mitosis/jpeg_proxy.py &
uv run --no-sync eval @ configs/lidc-nodule-point/pi.toml -m anthropic/claude-opus-5.5 --sampling.reasoning-effort high -n 294 -r 5 \
  --client.base-url http://127.0.0.1:8899/api/v1
# the hard benchmark: the 119 hard test tasks
uv run --no-sync eval @ configs/lidc-nodule-point/pi.toml -m anthropic/claude-opus-5.5 --sampling.reasoning-effort high -n 119 -r 5 \
  --env.taskset.config hard --client.base-url http://127.0.0.1:8899/api/v1
uv run scripts/lidc-nodule-point/report.py outputs/<run-dir>   # pass rates with intervals clustered by nodule
uv run --no-sync validate --taskset.id lidc-nodule-point --only-gold  # every expected answer scores 1 (starts sandboxes, needs PRIME_API_KEY)
```

[`pi.toml`](../../configs/lidc-nodule-point/pi.toml) gives each attempt an 8 GB sandbox and reruns it, up to twice, if the infrastructure fails. It keeps midog-mitosis's image relay, which re-encodes every image that is not already JPEG as JPEG: Pi resends every image the agent has opened on every turn, the provider rejects requests with more than about 24 MB of images, a task image here is up to 440 kB, and finding a small nodule invites zoomed crops. [`claude_code.toml`](../../configs/lidc-nodule-point/claude_code.toml) and [`codex.toml`](../../configs/lidc-nodule-point/codex.toml) run Claude and OpenAI models in their own harnesses. Recorded but not rewarded: `point/answered` (the reply parsed), `point/distance` (canvas units from the answer to the key; the canvas diagonal, 1414, when nothing parsed) and `point/hit`. Taskset options (`--env.taskset.*`): `dataset`, `revision`, `config` (`tasks` or `hard`), `split`. Don't evaluate a model trained on this release's test patients.

## Scoring

[`scoring.py`](lidc_nodule_point/scoring.py) holds pure functions with no verifiers import.

- The answer is the text after the last non-empty `Answer:` that starts a line (`Final answer:` also counts; `*`, `_` and backticks are ignored). All of it must be one point written as `x, y`, `[x, y]` or `(x, y)`. Prose after the point, a second point, words and anything else score 0.
- The reward is 1 if the point lies within 30 canvas units of the key (Euclidean distance, boundary included), else 0. Points outside 0 to 1000 parse but cannot pass, since every key lies inside the canvas.
- Why 30: 30 canvas units are 15.4 CT pixels, 10.8 mm at the median pixel spacing of 0.70 mm. The median outline on a task slice is 7.3 mm across (6.5 mm in the `tasks` test split), so a point anywhere on a nodule of median size passes, and so does one up to about two of its radii beside it. The readers' centroids on a kept slice lie within 8 CT pixels of each other, inside the radius. A uniform random point passes 0.28% of the time (π × 30² / 1000²).
- The stored `answer` scores 1 on every task (checked for every row by the dataset validator and by the `validate` command under Run).

## Baselines

No model has been run on these tasks. Every number below is the pass rate of a fixed policy or a script, recomputed from the built dataset by [`scripts/lidc-nodule-point/baselines.py`](../../scripts/lidc-nodule-point/baselines.py). k is the number of answers allowed: k = 5 means any of five points within the radius (pass@5). The held-out fixed points are learned on the training and validation patients for the test split, and on five patient folds for the whole dataset. Uniform and random-in-lung rates are exact expectations. The detector families run on the task image itself: `*_lung` search a simple lung mask eroded by 3 px, `*_free` search the whole scan, which finds nodules on the pleura. In `hard`, the eight filtered families pass 0% at top-5 by construction; `round_free` (the roundest compact solid components anywhere) was kept out of that filter to show what an unseen cheap detector still finds.

| Policy                                    | k   | `tasks` test | `tasks` all | `hard` test | `hard` all |
| ----------------------------------------- | --- | ------------ | ----------- | ----------- | ---------- |
| Tasks (n)                                 |     | 294          | 2,504       | 119         | 1,041      |
| uniform point                             | 1   | 0.28%        | 0.28%       | 0.28%       | 0.28%      |
| five uniform points                       | 5   | 1.4%         | 1.4%        | 1.4%        | 1.4%       |
| image centre                              | 1   | 0.00%        | 0.00%       | 0.00%       | 0.00%      |
| lung-mask centre                          | 1   | 0.00%        | 0.00%       | 0.00%       | 0.00%      |
| best fixed point (held out)               | 1   | 1.0%         | 0.64%       | 0.84%       | 0.77%      |
| five fixed points (held out)              | 5   | 5.4%         | 5.0%        | 5.9%        | 4.9%       |
| one random point in the lung              | 1   | 1.6%         | 1.6%        | 1.2%        | 1.1%       |
| five random points in the lung            | 5   | 7.6%         | 7.5%        | 5.9%        | 5.4%       |
| blob_lung top-1                           | 1   | 17.0%        | 21.6%       | 0.00%       | 0.00%      |
| blob_lung top-5                           | 5   | 38.8%        | 41.1%       | 0.00%       | 0.00%      |
| blob_free top-1                           | 1   | 6.1%         | 5.3%        | 0.00%       | 0.00%      |
| blob_free top-5                           | 5   | 15.3%        | 13.7%       | 0.00%       | 0.00%      |
| component top-1                           | 1   | 15.6%        | 21.5%       | 0.00%       | 0.00%      |
| component top-5                           | 5   | 35.0%        | 38.9%       | 0.00%       | 0.00%      |
| dot_lung top-1                            | 1   | 15.6%        | 12.9%       | 0.00%       | 0.00%      |
| dot_lung top-5                            | 5   | 37.4%        | 32.7%       | 0.00%       | 0.00%      |
| dot_free top-1                            | 1   | 15.0%        | 11.9%       | 0.00%       | 0.00%      |
| dot_free top-5                            | 5   | 36.7%        | 32.8%       | 0.00%       | 0.00%      |
| log_lung top-1                            | 1   | 15.0%        | 13.9%       | 0.00%       | 0.00%      |
| log_lung top-5                            | 5   | 31.6%        | 30.3%       | 0.00%       | 0.00%      |
| log_free top-1                            | 1   | 9.2%         | 7.2%        | 0.00%       | 0.00%      |
| log_free top-5                            | 5   | 21.8%        | 20.3%       | 0.00%       | 0.00%      |
| max_hu top-1                              | 1   | 13.9%        | 17.2%       | 0.00%       | 0.00%      |
| max_hu top-5                              | 5   | 31.0%        | 33.6%       | 0.00%       | 0.00%      |
| round_free (held out of the filter) top-1 | 1   | 7.1%         | 4.9%        | 5.0%        | 2.8%       |
| round_free (held out of the filter) top-5 | 5   | 27.6%        | 20.0%       | 18.5%       | 11.2%      |
| any filtered family top-1                 | 1   | 33.0%        | 35.9%       | 0.00%       | 0.00%      |
| any filtered family top-5                 | 5   | 59.5%        | 58.4%       | 0.00%       | 0.00%      |

The detector flags are stored per row (`det_top1_hit`, `det_top3_hit`, `det_top5_hit` and the rank of each family's first hit), so a `tasks` run can be split into the cases a cheap script finds and those it does not; `report.py` does this. How `hard` differs from `tasks`:

| Measure                                             | `tasks` test | `tasks` all | `hard` test | `hard` all |
| --------------------------------------------------- | ------------ | ----------- | ----------- | ---------- |
| Key within 3 mm of the lung-mask edge or outside it | 21.4%        | 22.1%       | 35.3%       | 38.0%      |
| Key outside the lung mask                           | 13.3%        | 15.9%       | 22.7%       | 27.4%      |
| Median outline diameter on the slice (mm)           | 6.5          | 7.29        | 5.64        | 5.83       |
| Median subtlety (1 subtle to 5 obvious)             | 4            | 4.5         | 3.5         | 4          |
| Mean readers outlining the slice                    | 3.248        | 3.29        | 2.975       | 3.01       |

## Limitations

- No model has been run on these tasks. Nobody has measured whether a vision-language model can find a nodule of about 10 CT pixels on a 1000-pixel slice, so the table above gives floors from fixed policies, not difficulty estimates.
- No subtlety floor was applied: 22 of the 294 `tasks` test tasks and 16 of the 119 `hard` test tasks have a median subtlety rating of 2 or less (1 is extremely subtle). The `subtlety` column lets a user filter them.
- The key is the mean of two to four readers' contour centroids on one slice. The readers worked without forced consensus, and a reader who did not outline the nodule on the slice may have judged it under 3 mm or not a nodule; such a slice is dropped only when that reader left some other mark on it.
- Visual checks of 28 `hard` test tasks (16 when the dataset was built, 12 more in a later review) found a visible nodule at the key in 23. In the other 5 the nodule was not clear to a non-radiologist: a pleural opacity where a fissure meets the pleura, a small opacity beside hilar vessels, a small paravertebral bump, a spot in a thin strip of lung beside the spleen and a faint pleural bump. Of 18 other test tasks looked at, 17 showed the nodule; in one, on a noisy scan, the pleural nodule was not clear. Many `hard` keys sit on the pleura, where a nodule merges with the chest wall.
- The detectors are cheap and hand-written. A trained detector would find many `hard` nodules; `hard` only removes what simple scripts find.
- On nodules wider than about 21 mm (97 of 2,504 tasks, 9 of the 294 `tasks` test tasks) a point inside the outline near its edge lies more than 30 units from the key and scores 0.
- The lung mask is a threshold-and-fill heuristic. It leaves some pleural nodules outside the mask and can fail near the lung apex or base, which affects the lung-centre guess, the in-lung detectors and the `key_in_lung` and `pleura_mm` columns.
- Train slices of one nodule are at least 3 mm apart but show the same nodule, so they are not independent cases.
- Slices are 512 × 512 px upsampled to 1000 × 1000. Slice thickness differs between scans (0.6 to 5 mm, median 2 mm), and thick slices blur small nodules.
- A research benchmark, not a clinical tool.

## Citation

Code [Apache-2.0](LICENSE); data CC BY 3.0, derived from LIDC-IDRI. Cite:

- Armato III, S. G., et al. (2015). Data From LIDC-IDRI [Data set]. The Cancer Imaging Archive. [10.7937/K9/TCIA.2015.LO9QL9SX](https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX)
- Armato III, S. G., et al. The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI): a completed reference database of lung nodules on CT scans. Medical Physics 38(2), 915-931 (2011). [10.1118/1.3528204](https://doi.org/10.1118/1.3528204)
- Clark, K., et al. The Cancer Imaging Archive (TCIA): maintaining and operating a public information repository. Journal of Digital Imaging 26(6), 1045-1057 (2013). [10.1007/s10278-013-9622-7](https://doi.org/10.1007/s10278-013-9622-7)

TCIA asks for this acknowledgement: "The authors acknowledge the National Cancer Institute and the Foundation for the National Institutes of Health, and their critical role in the creation of the free publicly available LIDC/IDRI Database used in this study."
