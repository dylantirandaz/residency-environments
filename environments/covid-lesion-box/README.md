# COVID Lesion Box

An agent looks at one slice of a chest CT scan from a patient with COVID-19 and must draw a box around the largest COVID-19 lesion in the lungs. COVID-19 pneumonia shows on CT as hazy patches (ground glass) and denser white areas (consolidation). The scans come from the TCIA collection [CT Images in COVID-19](https://doi.org/10.7937/TCIA.2020.GQRY-NC81), and the lesion masks from the [COVID-19-20 Lung CT Lesion Segmentation Challenge](https://covid-segmentation.grand-challenge.org/Data/).

Each task is one axial CT slice in a lung window (-1350 to 150 HU), 1000 × 1000 px, greyscale. The agent ends its reply with `Answer: x0, y0, x1, y1`, the top-left and bottom-right corners of the box, with values from 0 to 1000 across the image's width and height. The reward is 1 if the box overlaps the key box (the bounding box of the largest lesion component on the slice) with an intersection over union (IoU) of at least 0.5; otherwise 0. One task is one image with one answer.

Every task has the same prompt:

> This is one axial slice of a chest CT shown in a lung window, from a patient with COVID-19. Draw a box around the largest COVID-19 lung lesion on this slice. End your reply with a line of the form Answer: x0, y0, x1, y1 giving the top-left and bottom-right corners, with values from 0 to 1000 across the image width and height.

A second text part follows it: "The image is also saved as image.jpg in the working directory. Python 3 has Pillow and NumPy installed. The sandbox has no network."

## Data

The dataset `tirandazdylan/covid-lesion-box` (CC BY 4.0) is not on the Hugging Face Hub yet, so `DATASET_REVISION` in [`taskset.py`](covid_lesion_box/taskset.py) is `None`. Set it to the release commit after the upload. Until then, build the dataset with [`generators/covid-lesion-box`](../../generators/covid-lesion-box) and pass the build's `dataset` directory with `--env.taskset.dataset <work-dir>/dataset`.

Two configs share one patient split:

- `tasks` (default): every slice that passes the key rules below and that no blind or prior box passes.
- `hard`: the tasks of `tasks` on which none of four cheap lesion detectors puts any of its first five boxes at IoU 0.5 or more with the key. The fourth detector is a sweep over 18 settings of one blob detector, and a hit from any setting counts.

| Config  | Split      | Tasks | Patients |
| ------- | ---------- | ----: | -------: |
| `tasks` | train      |   519 |      123 |
| `tasks` | validation |    90 |       19 |
| `tasks` | test       |   210 |       48 |
| `tasks` | all        |   819 |      190 |
| `hard`  | train      |   160 |       76 |
| `hard`  | validation |    32 |       15 |
| `hard`  | test       |    60 |       28 |
| `hard`  | all        |   252 |      119 |

The benchmark is the 210 test tasks of `tasks` (`-n 210`, the `num_examples` in `pyproject.toml`); the 60 test tasks of `hard` are the harder benchmark (`--env.taskset.config hard -n 60`).

In this dataset a case is a patient (`case_id`, also the split group `group_id`). Splits are by patient and seeded: of the 190 patients with a task, 48 (25%) go to test, 19 (10%) to validation and 123 to train, so no patient is in two splits. Test takes a larger share than usual because there are only 199 patients. One patient gives 1 to 11 tasks, on slices at least 15 mm apart.

- **Source.** The 199 training volumes of COVID-19-20 (CT and mask, NIfTI), fetched from the Hugging Face mirror [`MedOtter/COVID-19-20`](https://huggingface.co/datasets/MedOtter/COVID-19-20) at commit `e6ce5e1c`, because the TCIA collection could not be pulled from NBIA. Every file's size and SHA-256 is pinned in the builder and stored per row (`ct_sha256`, `seg_sha256`). The build checks the mirror against the challenge: its 199 volume ids equal the official training list, every CT and mask agree in shape and affine, and the masks hold only 0 and 1. All 199 patients are RT-PCR positive, so no PCR label enters the task.
- **Key.** On each slice, the lesion components are the 8-connected components of the mask after a 3 × 3 binary opening, ignoring components under 30 px. The key is the bounding box of the largest component in CT pixels (`box_ct`), mapped to the canvas and rounded outward to whole units (`box_px`, which is also the `answer`).
- **Slices.** A slice qualifies when its largest component covers at least 300 mm², the second-largest is at most 0.5 times the largest, the largest does not touch the image border, the key and the ratio rule come out the same with 4-connected components, and at least 90% of the largest component lies within 30 mm of a simple lung mask of the slice (a leak check). From each volume the build takes as many qualifying slices as it can while keeping them at least 15 mm apart.
- **Image.** NIfTI to HU, reoriented to the closest canonical orientation, shown in radiological convention (anterior up, the patient's right on the image left), clipped to -1350 to 150 HU, resized from 512 to 1000 px (bicubic), baseline greyscale JPEG at quality 95 with no EXIF and no comment. Nothing is drawn on the image. Mean size 196 KB, largest 247 KB.
- **Guessable slices are dropped, in every split.** A slice goes when a box that does not look for the lesion reaches IoU 0.5 with its key: the box of the whole lung mask, the box of either lung, the best fixed box, or any of five fixed boxes. The fixed boxes are learned on other patients (10 patient folds, cross-fitted).

| Step                                            | Slices | Removed |
| ----------------------------------------------- | -----: | ------: |
| all slices of the 199 volumes                   | 13,705 |         |
| with any lesion pixel                           |  4,981 |   8,724 |
| opened mask at least 300 mm²                    |  3,885 |   1,096 |
| largest component at least 300 mm²              |  3,702 |     183 |
| second component at most 0.5 × the largest      |  2,741 |     961 |
| largest component off the image border          |  2,741 |       0 |
| same key and ratio rule under 4-connectivity    |  2,740 |       1 |
| at least 90% within 30 mm of the lung mask      |  2,576 |     164 |
| whole-lung box below IoU 0.5                    |  2,570 |       6 |
| each lung's box below IoU 0.5                   |  2,393 |     177 |
| best fixed box (cross-fitted) below IoU 0.5     |  2,281 |     112 |
| five fixed boxes (cross-fitted) below IoU 0.5   |  2,118 |     163 |
| slices of one volume at least 15 mm apart       |    819 |   1,299 |
| `hard`: no detector box at IoU 0.5 within top 5 |    252 |     567 |

At a looser second-component ratio the same steps give more tasks: 954 at 0.8 and 884 at 0.65. The ratio is 0.5 so that the largest lesion is clearly the largest. The dataset card and `build_report.json` carry every count, the pinned inputs, the cross-fitted fixed boxes and the patients of every split. How the dataset is built and checked, and why two rules differ from the first plan (the leak margin and the spacing rule): [`generators/covid-lesion-box`](../../generators/covid-lesion-box).

## Run

The environment gives the agent no tools. A coding harness, an agent program such as Pi, Claude Code or Codex, plays each task with its own tools. Every attempt runs in a fresh Prime Intellect sandbox, an isolated container holding only the prompt and `image.jpg` (with Python, Pillow and NumPy). It uses the midog-mitosis sandbox image and network policy: the answers never enter the sandbox, and it cannot reach the internet except the model's API (DNS lookups still resolve; midog-mitosis measured this with its egress probe, and it was not repeated here). You need a model that reads images, `verifiers>=0.3.1` (the framework this environment runs on; its CLI is `eval`, `vf-eval` in newer versions) and a `PRIME_API_KEY`.

```bash
uv pip install -e ./environments/covid-lesion-box
# until the dataset is on the Hub, add --env.taskset.dataset <build dir> to each eval
# quick check: 1 task, 2 attempts
uv run --no-sync eval @ configs/covid-lesion-box/pi.toml -m anthropic/claude-opus-5.5 --sampling.reasoning-effort high -n 1 -r 2
# full evaluation: start the image relay (see pi.toml), then the 210 test tasks, five attempts each
uv run scripts/midog-mitosis/jpeg_proxy.py &
uv run --no-sync eval @ configs/covid-lesion-box/pi.toml -m anthropic/claude-opus-5.5 --sampling.reasoning-effort high -n 210 -r 5 \
  --client.base-url http://127.0.0.1:8899/api/v1
# the hard benchmark: the 60 hard test tasks
uv run --no-sync eval @ configs/covid-lesion-box/pi.toml -m anthropic/claude-opus-5.5 --sampling.reasoning-effort high -n 60 -r 5 \
  --env.taskset.config hard --client.base-url http://127.0.0.1:8899/api/v1
uv run scripts/covid-lesion-box/report.py outputs/<run-dir>    # pass rates with intervals clustered by patient
uv run --no-sync validate --taskset.id covid-lesion-box --only-gold  # every expected answer scores 1
```

[`pi.toml`](../../configs/covid-lesion-box/pi.toml) gives each attempt an 8 GB sandbox and reruns it, up to twice, if the infrastructure fails. It keeps midog-mitosis's image relay, which re-encodes every image that is not already JPEG as JPEG: Pi resends every image the agent has opened on every turn, the provider rejects requests with more than about 24 MB of images, a task image here is up to 247 KB, and judging faint ground glass invites zoomed or contrast-stretched crops. [`claude_code.toml`](../../configs/covid-lesion-box/claude_code.toml) and [`codex.toml`](../../configs/covid-lesion-box/codex.toml) run Claude and OpenAI models in their own harnesses. Recorded but not rewarded: `box/answered` (the reply parsed) and `box/iou` (the IoU with the key box; 0 when nothing parsed). Taskset options (`--env.taskset.*`): `dataset`, `revision`, `config` (`tasks` or `hard`), `split`. Don't evaluate a model trained on this release's test patients.

## Scoring

[`scoring.py`](covid_lesion_box/scoring.py) holds pure functions with no verifiers import.

- The answer is the text after the last non-empty `Answer:` that starts a line (`Final answer:` also counts; `*`, `_` and backticks are ignored). All of it must be four non-negative numbers in ASCII digits separated by commas, bare (`x0, y0, x1, y1`) or inside one pair of square or round brackets. Prose after the box, a second box, words, fullwidth or other non-ASCII digits and anything else score 0 (midog-mitosis's pattern uses `\d`, which in Python also matches those digits; this one does not).
- Every value must lie from 0 to 1000, with x0 < x1 and y0 < y1. A box with reversed corners does not parse and scores 0: the prompt gives the order, so the reward follows it.
- The reward is 1 if the IoU of the answer box and the key box (both on the canvas) is at least 0.5, else 0.
- Why 0.5: the challenge paper reports a human inter-observer Dice of 0.70 ± 0.17 on these masks, so a stricter overlap would fail correct readers. At 0.5 a fixed box can still pass a few slices, which is why the dataset drops every slice a held-out fixed box or a lung box passes. The median key box spans 102 × 87 canvas units, 0.87% of the image.
- The stored `answer` scores 1 on every task (checked for every row by the dataset validator and by the `validate` command under Run).

## Baselines

No model has been run on these tasks. Every number below is the pass rate of a fixed policy or a script, recomputed from the built dataset by [`scripts/covid-lesion-box/baselines.py`](../../scripts/covid-lesion-box/baselines.py), with 95% intervals from a bootstrap over patients. k is the number of boxes allowed: k = 5 means any of five boxes at IoU 0.5 (pass@5). For the test split the fixed boxes are fitted on the train and validation tasks of the same config; for the whole dataset they are cross-fitted over 10 patient folds. Candidates are a 50-unit grid plus the training key boxes. The build already drops every slice such a box passes, so these rows show what a refit still finds. The lung boxes and the detectors run on the task image (the JPEG the model sees, shrunk back to 512 px):

- `blob`: the design-study scout's detector, -700 to -100 HU inside a lung mask, components ranked by area.
- `dense`: -500 to +100 HU inside the lung mask.
- `outlier`: at least 200 HU above the slice's median lung density.
- `sweep`: the blob idea with 18 settings, six HU bands (-850 to -250, -800 to -200, -750 to -150, -700 to -300, -650 to -200, -600 to -50) times three lung-mask erosions (1, 3, 6 mm). Each setting proposes its own boxes, and a task counts when any setting hits, so its row is an upper bound over 18 scripts. "best single sweep setting" is one script: the setting with the most top-5 hits on the training tasks.
- held-out ground-glass detector: -750 to -150 HU inside a lung mask eroded by 4 px, on the image shrunk to 500 px. It played no part in building `hard`; it has the shape of a detector an independent reviewer wrote to probe `hard`, and shows what a detector outside the four finds there.

The `hard` config holds the rows on which the build's own run of the four detectors on the HU slice had no top-5 hit, so the few `hard` hits of those four below come from the JPEG re-run.

| Policy                               | k      | `tasks` test      | `tasks` all       | `hard` test     | `hard` all     |
| ------------------------------------ | ------ | ----------------- | ----------------- | --------------- | -------------- |
| Tasks (n)                            |        | 210               | 819               | 60              | 252            |
| best fixed box (held out)            | 1      | 1.0% (0.0-2.4)    | 1.2% (0.5-2.1)    | 1.7% (0.0-5.9)  | 1.2% (0.0-2.7) |
| five fixed boxes (held out)          | 5      | 5.7% (2.3-9.8)    | 5.5% (3.9-7.2)    | 6.7% (0.0-15.9) | 5.2% (2.3-8.3) |
| whole-lung box                       | 1      | 0.0%              | 0.0%              | 0.0%            | 0.0%           |
| right lung's box                     | 1      | 0.0%              | 0.0%              | 0.0%            | 0.0%           |
| left lung's box                      | 1      | 0.0%              | 0.0%              | 0.0%            | 0.0%           |
| either lung's box                    | 2      | 0.0%              | 0.0%              | 0.0%            | 0.0%           |
| blob top-1                           | 1      | 11.9% (7.4-16.7)  | 14.3% (11.4-17.2) | 0.0%            | 0.4% (0.0-1.3) |
| blob top-5                           | 5      | 15.7% (10.0-21.9) | 17.3% (14.3-20.5) | 0.0%            | 0.4% (0.0-1.3) |
| dense top-1                          | 1      | 1.9% (0.0-4.7)    | 4.2% (2.6-5.9)    | 0.0%            | 0.0%           |
| dense top-5                          | 5      | 2.9% (0.6-5.9)    | 4.9% (3.2-6.7)    | 0.0%            | 0.0%           |
| outlier top-1                        | 1      | 9.5% (5.4-14.5)   | 12.5% (9.8-15.3)  | 0.0%            | 0.0%           |
| outlier top-5                        | 5      | 17.6% (12.0-23.9) | 17.9% (14.8-21.3) | 0.0%            | 0.0%           |
| sweep top-1, any setting             | 1 each | 53.8% (45.3-62.7) | 51.9% (47.4-56.4) | 5.0% (0.0-11.9) | 2.8% (0.9-4.9) |
| sweep top-5, any setting             | 5 each | 71.4% (63.1-79.8) | 69.0% (64.9-73.0) | 5.0% (0.0-11.9) | 4.8% (2.3-7.4) |
| best single sweep setting top-1      | 1      | 22.4% (14.7-30.6) | 25.8% (21.6-29.9) | 1.7% (0.0-6.0)  | 0.0%           |
| best single sweep setting top-5      | 5      | 31.9% (22.3-42.1) | 35.0% (30.3-39.6) | 1.7% (0.0-6.0)  | 0.0%           |
| any detector top-1                   | 1 each | 53.8% (45.3-62.7) | 52.7% (48.2-57.2) | 5.0% (0.0-11.9) | 3.2% (1.2-5.4) |
| any detector top-5                   | 5 each | 71.4% (63.1-79.8) | 69.7% (65.7-73.6) | 5.0% (0.0-11.9) | 5.2% (2.6-7.9) |
| held-out ground-glass detector top-1 | 1      | 16.7% (10.8-22.4) | 17.8% (14.2-21.3) | 1.7% (0.0-5.4)  | 1.2% (0.0-2.6) |
| held-out ground-glass detector top-5 | 5      | 21.4% (15.5-27.4) | 21.6% (17.9-25.3) | 3.3% (0.0-8.5)  | 2.0% (0.4-3.8) |

A single cheap script, the best sweep setting, boxes about a third of the `tasks` test split at top-5, so `tasks` is not a hard benchmark on its own; the flags below separate the rows such scripts find. The detector flags are stored per row (`det_top1_hit`, `det_top3_hit`, `det_top5_hit` and `det_rank_blob`, `det_rank_dense`, `det_rank_outlier`, `det_rank_sweep`, the rank of each detector's first hit, 0 for none; for `sweep` the best rank over its settings), so a `tasks` run can be split into the cases a cheap script finds and those it does not; `report.py` does this. On the HU slice the stored flags give 53.3% (top-1) and 71.4% (top-5) for any detector on the `tasks` test split; the full table, with both the stored and the re-run figures, is in the dataset card.

Why `hard` uses the sweep: the first three detectors alone miss 615 of the 819 tasks at top-5, but the single setting -800 to -200 HU in a lung mask eroded by 1 mm boxes 179 of those 615 (29%), and the 18 settings together box 363. A `hard` config defined by the first three detectors (615 tasks, 158 in test) was hard only for those three scripts; an independent reviewer's ground-glass detector boxed 8.9% of its test tasks at top-5, against 3.3% of the current `hard` test tasks. The 18 settings were fixed as a grid before their hits were counted. The price is size: `hard` went from 615 to 252 tasks.

How `hard` differs from `tasks`:

| Measure                                         | `tasks` test | `tasks` all | `hard` test | `hard` all |
| ----------------------------------------------- | ------------ | ----------- | ----------- | ---------- |
| Median area of the largest lesion (mm²)         | 796          | 839         | 816         | 749        |
| Median key box width × height (canvas units)    | 108 × 83     | 102 × 87    | 112 × 86    | 98 × 85    |
| Slices with a single lesion component           | 66.2%        | 61.2%       | 60.0%       | 59.5%      |
| Median share of the lesion inside the lung mask | 99.4%        | 99.5%       | 100.0%      | 99.8%      |
| Median `lesion_grey` (lung-window grey, 0-255)  | 124.1        | 122.5       | 104.6       | 108.3      |

The lesions in `hard` are about as large as those in `tasks` but fainter (a lower mean grey), so `hard` is not a set of small lesions. In the visual check below, 7 of 16 `hard` keys were clearly visible lesions that the detectors still missed (often consolidation against the mediastinum or the posterior chest wall) and the rest faint ground glass.

## Limitations

- No model has been run on these tasks. Nobody has measured whether a vision-language model can box faint ground glass on a 1000-pixel CT slice, so the table above gives floors from fixed policies and scripts, not difficulty estimates.
- The key began as a model segmentation that three board-certified radiologists corrected, as the challenge paper describes; the paper reports a human inter-observer Dice of 0.70 ± 0.17, so the keys carry annotation noise. Those annotation details come from the paper as cited in the design study and were not re-checked against it here.
- A visual check of 28 test tasks (12 of `tasks` and 16 other ones of `hard`, key drawn on a copy) found every key box on a lung opacity and none on the heart, mediastinum, chest wall, liver or outside the body. The boxed lesion was clearly visible as the largest in 5 of the 12 `tasks` rows and in 7 of the 16 `hard` rows; in the rest it is faint ground glass or a subtle band at the lung base. On some basal slices the top of the liver shows as a round bright area inside the lung field that a reader could take for the lesion. A second check of 20 other test tasks (12 of `tasks` and 8 drawn from an earlier, larger `hard` defined by three detectors, with a fixed seed) found the same: every key on a lung opacity, the lesion clearly visible in 4 of the 12 and 5 of the 8, and one key debatable, a small dense patch at one lung base while the other base shows a dense posterior band.
- The leak check uses a simple lung mask with a 30 mm margin, because dense consolidation against the pleura lies outside any air-threshold mask. A slice can still show a key whose full extent the lung window hides: dense consolidation against the heart, the chest wall, the diaphragm or the spleen has the grey of the organ beside it. 19 rows (18 of them in `hard`, 5 in each test split) have a dense lesion (`lesion_grey` above the grey of -300 HU) with more than half of the 3 mm ring around it as dense (`ring_tissue_share` above 0.5). In a review of 21 rows flagged by the same ring rule on the mean lesion HU, 8 lesions could not be told apart from the organ beside them (for example a basal consolidation against the spleen and diaphragm) and 13 were visible consolidations against the pleura or mediastinum. No simple rule separated the two groups, so no row was dropped; the columns let a user filter them.
- Several tasks come from one patient (up to 11, on slices at least 15 mm apart), and lesions of one patient are correlated, so report intervals clustered by patient; `report.py` does this.
- The detectors are cheap and hand-written. A trained detector would box many `hard` lesions; `hard` only removes what the four detectors find. A detector outside them still finds a few: the held-out ground-glass detector boxes 1.7% (top-1) and 3.3% (top-5) of the `hard` test tasks.
- The images came through a third-party mirror of the challenge data; the build pins its commit and every file's SHA-256 and checks the volume list against the challenge's own.
- Slices are 512 × 512 px upsampled to 1000 × 1000, and 97% of the tasks come from scans with 5 mm slices.
- A research benchmark, not a clinical tool.

## Citation

Code [Apache-2.0](LICENSE); data CC BY 4.0 (CT scans CC BY 4.0, lesion masks CC0), derived from COVID-19-20 and the TCIA collection CT Images in COVID-19. Cite:

- An, P., Xu, S., Harmon, S. A., Turkbey, E. B., Sanford, T. H., Amalou, A., Kassin, M., Varble, N., Blain, M., Anderson, V., Patella, F., Carrafiello, G., Turkbey, B. T., & Wood, B. J. (2020). CT Images in COVID-19 [Data set]. The Cancer Imaging Archive. [10.7937/TCIA.2020.GQRY-NC81](https://doi.org/10.7937/TCIA.2020.GQRY-NC81)
- Harmon, S. A., et al. Artificial intelligence for the detection of COVID-19 pneumonia on chest CT using multinational datasets. Nature Communications 11, 4080 (2020). [10.1038/s41467-020-17971-2](https://doi.org/10.1038/s41467-020-17971-2)
- Roth, H. R., et al. Rapid artificial intelligence solutions in a pandemic: the COVID-19-20 Lung CT Lesion Segmentation Challenge. Medical Image Analysis 82, 102605 (2022). [10.1016/j.media.2022.102605](https://doi.org/10.1016/j.media.2022.102605)
