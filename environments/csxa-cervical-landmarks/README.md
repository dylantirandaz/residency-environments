# CSXA Cervical Landmarks

An agent looks at one lateral cervical spine radiograph, a side-view X-ray of the neck, and must mark 23 keypoints on the vertebrae: both corners of the lower endplate of C2, the C2 centroid, and the four corners of each vertebral body from C3 to C7. The radiographs and the spine surgeons' annotations come from the [Cervical Spine X-ray Atlas](https://doi.org/10.1038/s41597-024-03383-0) (CSXA, Ran et al., Scientific Data 2024), released on [Science Data Bank](https://doi.org/10.57760/sciencedb.15391) under CC BY 4.0.

Each task is one greyscale radiograph, 674 to 1063 px on its long side (0.19 to 0.50 mm per pixel, median 0.37), with the patient facing left. The prompt states the image size, the size of one pixel in mm, which side is anterior, and each keypoint's code, definition and tolerance. The agent ends its reply with `Answer: {"C2-BL": [x, y], "C2-BR": [x, y], ...}`, one JSON object that gives every keypoint's position in pixels of the image. A keypoint counts when it lies within its tolerance of the key, the published CSXA annotation: 3 mm for a corner, 4 mm for the C2 centroid. The reward is 1 only when all 23 count, otherwise 0. One task is one image with one answer.

Every task has this prompt, with its own image size and pixel size:

```text
This is a lateral cervical spine radiograph, <width> x <height> pixels, with the patient facing left: anterior is image left and posterior is image right. One pixel is <pixel size> mm. The image is a screen capture from a viewing workstation; ignore burnt-in overlays such as text, side markers, a coloured frame or a software toolbar. Give the position of each of the 23 vertebral keypoints below in pixel coordinates of this image (x to the right, y down, origin at the top-left corner). A corner is the point where the endplate cortex meets the anterior or posterior wall of the vertebral body. In the codes, T and B mean the upper (top) and lower (bottom) endplate, and L and R the image side.

Keypoints (code: definition; tolerance):
- C2-BL: C2 lower endplate, anterior corner (image left in this image); 3 mm
- C2-BR: C2 lower endplate, posterior corner (image right in this image); 3 mm
- C2-CEN: C2 centroid, as marked in this dataset: start at the midpoint of the C2 lower endplate (between C2-BL and C2-BR) and move 0.75 endplate lengths (the C2-BL to C2-BR distance) perpendicular to the endplate toward the head, then 0.2 endplate lengths parallel to it toward the posterior corner; 4 mm
- C3-TL: C3 upper endplate, anterior corner (image left in this image); 3 mm
- C3-TR: C3 upper endplate, posterior corner (image right in this image); 3 mm
- C3-BL: C3 lower endplate, anterior corner (image left in this image); 3 mm
- C3-BR: C3 lower endplate, posterior corner (image right in this image); 3 mm
- ... the same four lines for C4, C5 and C6 ...
- C7-TL: C7 upper endplate, anterior corner (image left in this image); 3 mm
- C7-TR: C7 upper endplate, posterior corner (image right in this image); 3 mm
- C7-BL: C7 lower endplate, anterior corner (image left in this image); 3 mm
- C7-BR: C7 lower endplate, posterior corner (image right in this image); 3 mm

A keypoint counts as correct when it lies within its tolerance of the reference position marked by spine surgeons. The answer passes only when all 23 keypoints are correct.

End your reply with one line that gives every code above exactly once, written as shown:
Answer: {"C2-BL": [x, y], "C2-BR": [x, y], "C2-CEN": [x, y], ..., "C7-BR": [x, y]}
```

The prompt lists all 23 lines in full. For the 288 captures that show the radiograph with inverted grey levels, one more sentence after the first says "The grey scale is inverted: bone appears dark." A second text part follows the prompt: "The image is also saved as image.jpg in the working directory. Python 3 has Pillow and NumPy installed. The sandbox has no network." The prompt states the pass rule of the one config, so instructions and reward match.

## Data

The dataset `tirandazdylan/csxa-cervical-landmarks` (CC BY 4.0) is not on the Hugging Face Hub yet, so `DATASET_REVISION` in [`taskset.py`](csxa_cervical_landmarks/taskset.py) is `None`. Set it to the release commit after the upload. Until then, build the dataset with [`generators/csxa-cervical-landmarks`](../../generators/csxa-cervical-landmarks) and pass the build's `dataset` directory with `--env.taskset.dataset <work-dir>/dataset`.

There is one config, `strict` (default): reward 1 only when all 23 keypoints lie within tolerance. It reads the parquet files under `tasks/` of the dataset; the taskset takes the threshold from `K_REQUIRED` in [`scoring.py`](csxa_cervical_landmarks/scoring.py) and checks it against each row's `k_required`. Why there is no more lenient config: see [Baselines](#baselines).

| Split      | Tasks | People | Female |  Male | Spondylosis | Healthy | Inverted grey scale |
| ---------- | ----: | -----: | -----: | ----: | ----------: | ------: | ------------------: |
| train      | 3,367 |  3,367 |  2,185 | 1,182 |       3,246 |     120 |                 201 |
| validation |   481 |    481 |    310 |   171 |         456 |      25 |                  32 |
| test       |   961 |    961 |    607 |   354 |         930 |      31 |                  55 |
| all        | 4,809 |  4,809 |  3,102 | 1,707 |       4,632 |     176 |                 288 |

Every person has one image, so tasks, cases and people coincide. One train row has no disease class in the CSXA spreadsheet. Ages run from 18 to 87. The benchmark is the 961 test tasks (`-n 961`, the `num_examples` in `pyproject.toml`). Sex, age and the CSXA disease and curvature classes are stored per row and never shown to the agent.

- **Source.** One archive, `datasets-JSON.zip` (1,466,370,159 bytes; the published MD5 is recorded, but the builder never downloads the whole archive, so it does not check it), read member by member with HTTP range requests; each member is checked against its CRC-32, the list of members is pinned by a SHA-256, and the SHA-256 of every source file is stored in the `source_sha256` column. It holds 4,963 labelme files, each with the screen-captured PNG embedded and 23 keypoints. A spreadsheet, `datasets.xlsx` (MD5 pinned), gives sex, age and a pixel equivalent measured on each image's linear scale. Fig. 1C of the [paper](https://doi.org/10.1038/s41597-024-03383-0) shows one orthopaedic spine surgeon annotating every image and three more checking the annotations in turn and re-annotating points; the four then discussed the re-annotated points until they agreed. The paper's Methods add that the cross-checked labels went to a senior orthopaedic spine surgeon (over 12 years of experience) for final review.
- **Key.** The published annotation, in image pixels. The `answer` column gives it to 0.1 px. CSXA names corners by image side (L has the smaller x on every endplate); every kept image faces left, so L is anterior and R posterior, and the prompt says both.
- **Pixel size.** 10 divided by the spreadsheet's pixel equivalent (px per cm), rounded to 4 decimals, the same value in the prompt and the scorer. A case is dropped when its median C3 to C6 upper endplate width falls outside 13 to 26 mm.
- **C2 centroid.** CSXA gives no geometric definition of its "C2 centroid", and the obvious reading, the centre of the body below the dens, lies 2 to 5 mm below the key. The prompt defines it by construction from the two C2 corners. Over the 4,948 cases that pass the parse, order and facing checks, the key lies within 3 mm of the constructed point in 95.2% and within 4 mm in 99.35% (median 1.31 mm, 95th percentile 2.98 mm). The 31 cases more than 4 mm off are dropped, so the stated definition locates the key within tolerance in every task.
- **Facing.** Read from the keypoints (the C2 centroid lies toward the posterior corner) and from the image (with grey-scale polarity measured on the vertebral bodies, the strip behind the bodies is brighter than the airway in front). A case is dropped when they disagree.
- **Image.** 8-bit greyscale at the source resolution, transparent pixels shown black, baseline JPEG at quality 95 with no EXIF and no comment (84 kB median, 247 kB at most). The burnt-in workstation marks (window and level text, a side marker, a red frame, sometimes an input-method toolbar) stay; a case is dropped when a coloured or transparent pixel lies within 6 px of a keypoint, so no mark points at a key. Nothing is drawn on the image.
- **Repeat images.** CSXA describes one image per person, but some radiographs appear under two or three ids, re-captured with another crop, toolbar or inverted display, sometimes with a different age in the file name. Each image is aligned on its own key and correlated with every other, and a 256-bit difference hash is compared (against the complement for inverted captures). 90 pairs are the same radiograph (aligned correlation at least 0.80 or hashes at most 16 bits apart); all were looked at side by side, as were the closest pairs below the rule (different people). Of each pair the image with the higher sequence number is dropped (87 images).
- **Split.** People are ordered by a salted hash: the first 70% go to train, the next 10% to validation, the rest to test.
- **Guessable cases are dropped.** Cases go to 5 folds by a salted hash. For each fold the mean, the median and 5 k-means shapes of the other folds' keys, in image-normalised coordinates and in mm from the image centre (14 shapes), are tried on the case; it goes when any of them puts all 23 keypoints within tolerance. None did.

| Step                                                              | Removed |  Left |
| ----------------------------------------------------------------- | ------: | ----: |
| Files in `datasets-JSON.zip` (one image each, 23 keypoints)       |         | 4,963 |
| File name (sex, age) does not match the spreadsheet row           |       0 |       |
| A keypoint missing, repeated or not a single point                |       1 |       |
| Image size differs from the file, or a keypoint outside the image |       0 |       |
| L corner not left of R corner on some endplate                    |       6 |       |
| Endplates not in head-to-foot order                               |       1 |       |
| Facing from keypoints and from the image disagree                 |       7 |       |
| Median C3-C6 endplate width outside 13-26 mm                      |      17 |       |
| Key C2 centroid more than 4 mm from its definition                |      31 |       |
| Coloured or transparent pixel within 6 px of a keypoint           |       4 |       |
| Cases after the quality rules                                     |         | 4,896 |
| Same radiograph as an image kept earlier (copy under another id)  |      87 |       |
| A blind shape passes (all 23 within tolerance)                    |       0 |       |
| Tasks                                                             |         | 4,809 |

The dataset card and `build_report.json` carry every count, the pinned archive and spreadsheet, the C2 centroid spread, the closest image pairs, the blind shapes of every fold, every excluded file with its reason and the people of every split. How the dataset is built and checked: [`generators/csxa-cervical-landmarks`](../../generators/csxa-cervical-landmarks).

## Run

The environment gives the agent no tools. A coding harness, an agent program such as Pi, Claude Code or Codex, plays each task with its own tools. Every attempt runs in a fresh Prime Intellect sandbox, an isolated container holding only the prompt and `image.jpg` (with Python, Pillow and NumPy). It uses the midog-mitosis sandbox image and network policy: the answers never enter the sandbox, and it cannot reach the internet except the model's API (DNS lookups still resolve; midog-mitosis measured this with its egress probe, and it was not repeated here). You need a model that reads images, `verifiers>=0.3.1` (the framework this environment runs on; its CLI is `eval`, `vf-eval` in newer versions) and a `PRIME_API_KEY`.

```bash
uv pip install -e ./environments/csxa-cervical-landmarks
# until the dataset is on the Hub, add --env.taskset.dataset <build dir> to each eval
# quick check: 1 task, 2 attempts
uv run --no-sync eval @ configs/csxa-cervical-landmarks/pi.toml -m anthropic/claude-opus-5.5 --sampling.reasoning-effort high -n 1 -r 2
# full evaluation: start the image relay (see pi.toml), then the 961 test tasks, five attempts each
uv run scripts/midog-mitosis/jpeg_proxy.py &
uv run --no-sync eval @ configs/csxa-cervical-landmarks/pi.toml -m anthropic/claude-opus-5.5 --sampling.reasoning-effort high -n 961 -r 5 \
  --client.base-url http://127.0.0.1:8899/api/v1
uv run scripts/csxa-cervical-landmarks/report.py outputs/<run-dir>   # pass rates with 95% intervals
uv run --no-sync validate --taskset.id csxa-cervical-landmarks --only-gold  # every expected answer scores 1 (starts sandboxes, needs PRIME_API_KEY)
```

[`pi.toml`](../../configs/csxa-cervical-landmarks/pi.toml) gives each attempt an 8 GB sandbox and reruns it, up to twice, if the infrastructure fails. It keeps midog-mitosis's image relay, which re-encodes every image that is not already JPEG as JPEG. The task images are small, but Pi resends every image the agent has opened on every turn, the provider rejects requests with more than about 24 MB of images, and placing 23 keypoints within about 8 px invites many zoomed crops, often saved as PNG. [`claude_code.toml`](../../configs/csxa-cervical-landmarks/claude_code.toml) and [`codex.toml`](../../configs/csxa-cervical-landmarks/codex.toml) run Claude and OpenAI models in their own harnesses. Recorded but not rewarded: `keypoints/answered` (the answer was one JSON object), `keypoints/n_valid` (keypoints given once as two finite numbers), `keypoints/n_within` and its split into `n_within_left` (image-left, anterior, of 11) and `n_within_right` (of 11), `keypoints/c2_centroid_within`, and `keypoints/mean_error_mm` over the usable keypoints (100 when there are none). Taskset options (`--env.taskset.*`): `dataset`, `revision`, `config` (`strict`), `split`. Don't evaluate a model trained on this release's test people, or on CSXA images in general: the source archive is public.

## Scoring

[`scoring.py`](csxa_cervical_landmarks/scoring.py) holds pure functions with no verifiers import.

- The answer is the text after the last non-empty `Answer:` that starts a line (`Final answer:` also counts; `*`, `_` and backticks are ignored). All of it must be one JSON object; a JSON array, a number, prose after the object or anything that does not parse scores 0. A fenced code block with a language tag (```` ```json ````) does not parse either: the backticks go, but the tag stays in front of the object.
- Inside the object, a keypoint is usable when its code appears exactly once and its value is a list of two finite numbers. A missing, duplicated or malformed keypoint counts as outside tolerance. Keys that are not keypoint codes are ignored. Codes match exactly.
- A usable keypoint is within tolerance when its Euclidean distance to the key, times the pixel size stated in the prompt, is at most its tolerance in mm (boundary included).
- The reward is 1 when all 23 keypoints are within tolerance, else 0.
- Why 3 mm for a corner: CSXA publishes no inter-observer error, so the tolerance is a design choice, about 16% of the depth of a vertebral body (median C3 to C6 endplate width 18.3 mm) and about 8 px on a median image. The two annotations of each repeated radiograph (see Baselines) agree within it on all 23 keypoints in 97.7% of pairs.
- Why 4 mm for the C2 centroid: it is a constructed point, not an anatomical corner, and the key lies up to 4 mm (median 1.3 mm) from the construction the prompt gives; cases beyond 4 mm are dropped.
- The stored `answer` puts all 23 keypoints within tolerance on every task (checked for every row by the dataset validator and by the taskset's `validate`).

## Baselines

No full model evaluation has been run on these tasks; the pilot below covers 12 test tasks. Every other number below is the pass rate of a fixed policy or of a second annotation, recomputed from the built dataset by [`scripts/csxa-cervical-landmarks/baselines.py`](../../scripts/csxa-cervical-landmarks/baselines.py). All rates use the environment's scorer with all 23 keypoints required. Pass@5 counts a task when any of 5 guesses passes. Mean and max within are the keypoints within tolerance of the first guess. The held-out shapes are learned on the train and validation keys and applied to the test split; they play no part in building the dataset. The cross-fitted shapes are the ones the guessable-case filter used, so they pass no case by construction.

| Policy                                | Shapes from        | Tasks | Pass@1 | Pass@5 | Mean within | Max within |
| ------------------------------------- | ------------------ | ----: | -----: | -----: | ----------: | ---------: |
| Mean shape, normalised                | held out           |   961 |   0.0% |        |        0.44 |         20 |
| Median shape, normalised              | held out           |   961 |   0.0% |        |        0.44 |         19 |
| Mean shape, mm from centre            | held out           |   961 |   0.0% |        |        0.43 |         22 |
| Median shape, mm from centre          | held out           |   961 |   0.0% |        |        0.43 |         22 |
| 5 k-means shapes, normalised          | held out           |   961 |   0.0% |   0.0% |        0.33 |         20 |
| 5 k-means shapes, mm                  | held out           |   961 |   0.0% |   0.0% |        0.45 |         21 |
| Best of the 14 filter shapes          | cross-fitted, test |   961 |   0.0% |        |        2.10 |         22 |
| Best of the 14 filter shapes          | cross-fitted, all  | 4,809 |   0.0% |        |        2.24 |         22 |
| Two-point oracle (true C2-CEN, C7-BR) | cross-fitted, test |   961 |  10.4% |        |       13.27 |         23 |
| Two-point oracle (true C2-CEN, C7-BR) | cross-fitted, all  | 4,809 |   9.4% |        |       13.21 |         23 |

The two-point oracle is not blind: it takes the fold's mean shape in mm and places it with the similarity transform that maps its C2 centroid and C7 posterior-inferior corner onto the true points. It shows that for about one spine in ten the average shape between C2 and C7 lies within 3 mm of every corner once both ends are known exactly. These cases stay in the dataset; the `oracle_n_within` column marks them (23). An earlier search measured 4.9% for this oracle at 23 on a 102-case sample with a leave-one-out mean shape; the build's cross-fitted oracle on the full data gives 9.4%.

**Why only `strict`.** A second config, `tasks`, passing at 21 of 23, was considered. The rule for choosing its threshold k is the most lenient k at which the blind shapes pass at most 1% of cases and the two-point oracle at most 5%, on the test split and on all cases. Measured over all cases before the blind filter:

| k of 23 | Blind, all | Blind, test | Oracle, all | Oracle, test |
| ------: | ---------: | ----------: | ----------: | -----------: |
|      19 |       0.2% |        0.2% |       27.8% |        29.8% |
|      20 |       0.1% |        0.1% |       23.8% |        25.6% |
|      21 |       0.0% |        0.1% |       19.4% |        20.6% |
|      22 |       0.0% |        0.1% |       14.7% |        15.8% |
|      23 |       0.0% |        0.0% |        9.4% |        10.4% |

No k meets the oracle bar, not even 23, so only `strict` ships. Strict's own oracle floor (9.4%, 10.4% on test) is above the 5% bar too; it is reported, not filtered, because the oracle is given two true keypoints.

Per keypoint: the share of tasks with the keypoint within tolerance, for the held-out blind mean shape in mm (test split) and the two-point oracle (all tasks; 100% on its two anchors by construction).

| Keypoint | Tolerance (mm) | Blind mean shape | Two-point oracle |
| -------- | -------------: | ---------------: | ---------------: |
| `C2-BL`  |              3 |             2.1% |            74.7% |
| `C2-BR`  |              3 |             2.0% |            87.9% |
| `C2-CEN` |              4 |             2.8% |           100.0% |
| `C3-TL`  |              3 |             2.1% |            64.5% |
| `C3-TR`  |              3 |             2.2% |            73.4% |
| `C3-BL`  |              3 |             1.4% |            47.2% |
| `C3-BR`  |              3 |             1.6% |            51.5% |
| `C4-TL`  |              3 |             1.4% |            41.7% |
| `C4-TR`  |              3 |             2.2% |            44.7% |
| `C4-BL`  |              3 |             1.1% |            38.0% |
| `C4-BR`  |              3 |             1.9% |            40.9% |
| `C5-TL`  |              3 |             1.2% |            36.4% |
| `C5-TR`  |              3 |             1.4% |            38.9% |
| `C5-BL`  |              3 |             1.6% |            39.5% |
| `C5-BR`  |              3 |             2.1% |            44.2% |
| `C6-TL`  |              3 |             2.0% |            40.2% |
| `C6-TR`  |              3 |             1.8% |            45.3% |
| `C6-BL`  |              3 |             1.5% |            51.1% |
| `C6-BR`  |              3 |             2.4% |            66.6% |
| `C7-TL`  |              3 |             1.9% |            54.5% |
| `C7-TR`  |              3 |             2.5% |            77.0% |
| `C7-BL`  |              3 |             1.8% |            62.4% |
| `C7-BR`  |              3 |             2.1% |           100.0% |

Human reference. CSXA publishes no inter-observer error. The closest thing is the 90 pairs of ids that show the same radiograph, each annotated on its own. With the second image registered onto the first by phase correlation (87 pairs register; 3 were re-captured at another zoom), the second annotation passes the strict rule against the first in 97.7% of pairs and reaches at least 21 of 23 in 100%; the median mean distance is 0.66 mm. Both annotations probably come from the same team, so this is an upper bound for an independent expert.

## Limitations

- Pilot: one attempt of an Opus model on 12 test tasks (seeded, one with inverted grey scale) passed 0 of 12. It placed 7 to 22 of 23 keypoints within tolerance (median 18), with mean errors of 1.2 to 4.9 mm per case; misses fell mostly on the C7 corners under the shoulders and on posterior corners. Twelve cases are too few to estimate a pass rate, and no full evaluation has been run.
- In a search pilot before this build, a frontier agent working on 8 CSXA images placed 12 to 22 of 23 keypoints within tolerance (mean error 1.83 mm) and passed 0 of 8. Its prompt defined the C2 centroid as the centre of the body; applying this build's construction to the agent's own C2 corners, one pilot case reaches 23 of 23 and another 22. Eight cases are too few to estimate a pass rate.
- The key is one consensus annotation and CSXA publishes no inter-observer error, so the 3 mm tolerance is a design choice, not a measured expert agreement. Reader noise of about 1 mm per corner would make a second expert miss one of 23 corners now and then, so the expert pass rate is probably below 100%. The repeat-annotation agreement (97.7%) is an upper bound.
- The C2 centroid follows a construction fitted to the CSXA annotations, not an anatomical landmark.
- The two-point oracle passes about 10% of tasks. A model that finds the C2 centroid and the C7 posterior-inferior corner exactly and then places an average spine between them would pass those; it still has to find both points within tolerance from the image.
- Pixel sizes come from the spreadsheet's pixel equivalent, one ruler measurement per image, checked only for plausible vertebral widths. An error of a few percent changes a 3 mm tolerance by about 0.1 mm.
- The images are low resolution screen captures (median 0.37 mm per pixel), so 3 mm is about 8 px on most images, and 6 px on the coarsest.
- CSXA gives no person ids. The repeat check finds the same radiograph under another id at any crop or display polarity; a person radiographed twice in a very different posture might not be found.
- Almost all cases (96%) are in the spondylosis class; healthy spines are few.
- A research benchmark, not a clinical tool.

## Citation

Code [Apache-2.0](LICENSE); data CC BY 4.0, derived from CSXA. Cite:

- Ran, Y., Qin, W., Qin, C. et al. A high-quality dataset featuring classified and annotated cervical spine X-ray atlas. Scientific Data 11, 625 (2024). [10.1038/s41597-024-03383-0](https://doi.org/10.1038/s41597-024-03383-0)
- Cervical Spine X-ray Atlas (CSXA), Science Data Bank. [10.57760/sciencedb.15391](https://doi.org/10.57760/sciencedb.15391)
