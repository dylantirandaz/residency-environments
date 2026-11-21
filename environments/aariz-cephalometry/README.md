# Aariz Cephalometry

An agent looks at one lateral cephalometric radiograph, a side-view X-ray of the skull that orthodontists use to plan treatment, and must mark 29 anatomical landmarks on it: 15 on the bones, 8 on the teeth and 6 on the soft-tissue profile. The radiographs and the orthodontists' markings come from [Aariz](https://doi.org/10.1038/s41597-025-05542-3) (Khalid et al., Scientific Data 2025), released on [figshare](https://doi.org/10.6084/m9.figshare.27986417.v1) under CC BY 4.0.

Each task is one greyscale radiograph, 1198 to 2048 px on its long side, with the patient facing right. The prompt states the image size, the size of one pixel in mm, and each landmark's name, definition and tolerance. The agent ends its reply with `Answer: {"S": [x, y], "N": [x, y], ...}`, one JSON object that gives every landmark's position in pixels of the image. A landmark counts when it lies within its tolerance (3 to 4.5 mm) of the key, the mean of the junior and senior orthodontists' markings. In the `tasks` config the reward is 1 when at least 22 of the 29 landmarks count, in `strict` only when all 29 do; otherwise 0. One task is one image with one answer.

Every task has this prompt, with its own image size and pixel size:

```text
This is a lateral cephalometric radiograph, <width> x <height> pixels, with the patient facing right; one pixel is <pixel size> mm. Give the position of each of the 29 landmarks below in pixel coordinates of this image (x to the right, y down, origin at the top-left corner); a landmark counts as correct when it lies within its tolerance of the reference position, the mean of the junior and senior orthodontists' markings.

Landmarks (symbol: name, definition; tolerance):
- S: Sella, the midpoint of the cavity of the sella turcica; 3 mm
- N: Nasion, the most anterior point of the frontonasal suture, where the nasal and frontal bones meet; 3 mm
- Or: Orbitale, the lowest point on the inferior margin of the orbit; 4.5 mm
- Po: Porion, the midpoint of the upper contour of the external auditory canal (anatomic porion); 4.5 mm
- Co: Condylion, the most posterior and superior point on the condyle of the mandible; 4 mm
- Ar: Articulare, the intersection of the shadow of the zygomatic arch and the posterior border of the mandibular ramus; 3 mm
- R: Ramus, the most convex point on the posterior border of the mandibular ramus; 4 mm
- Go: Gonion, the midpoint of the curved contour connecting the ramus and the body of the mandible; 4.5 mm
- Me: Menton, the lowest point on the mandibular symphysis; 3 mm
- Gn: Gnathion, the point on the contour of the symphysis midway between pogonion and menton; 3 mm
- Pog: Pogonion, the most anterior point on the contour of the bony chin; 3 mm
- B: B-point (supramentale), the deepest point on the anterior contour of the mandible between the lower incisor and the bony chin; 3 mm
- A: A-point (subspinale), the deepest point on the anterior contour of the premaxilla between the anterior nasal spine and the upper incisor; 3 mm
- ANS: Anterior nasal spine, the tip of the anterior nasal spine, the most anterior point of the maxilla; 3 mm
- PNS: Posterior nasal spine, the tip of the posterior spine of the palatine bone, at the junction of the hard and soft palate; 3 mm
- UIT: Upper incisor tip, the incisal edge of the upper central incisor; 3 mm
- UIA: Upper incisor apex, the root apex of the upper central incisor; 4.5 mm
- LIT: Lower incisor tip, the incisal edge of the lower central incisor; 3 mm
- LIA: Lower incisor apex, the root apex of the lower central incisor; 3.5 mm
- UPM: Upper premolar, the buccal cusp tip of the upper second premolar; 3 mm
- LPM: Lower premolar, the buccal cusp tip of the lower second premolar; 3 mm
- UMT: Upper molar, the mesio-buccal cusp tip of the upper first permanent molar, the first molar behind the second premolar; 3 mm
- LMT: Lower molar, the mesio-buccal cusp tip of the lower first permanent molar, the first two-rooted tooth behind the second premolar; 3 mm
- N': Soft-tissue nasion, the point on the soft-tissue profile at the level of nasion; 3 mm
- Pn: Pronasale, the tip of the nose; 3 mm
- Sn: Subnasale, the point where the base of the columella meets the upper lip; 3 mm
- Ls: Labrale superius, the most prominent point of the upper lip vermilion; 3 mm
- Li: Labrale inferius, the most prominent point of the lower lip vermilion; 3 mm
- Pog': Soft-tissue pogonion, the most prominent point of the soft-tissue chin; 3 mm

End your reply with one line that gives every symbol above exactly once, written as shown:
Answer: {"S": [x, y], "N": [x, y], ..., "Pog'": [x, y]}
```

A second text part follows it: "The image is also saved as image.jpg in the working directory. Python 3 has Pillow and NumPy installed. The sandbox has no network." The prompt is the same in both configs and states no pass threshold: it asks for every landmark within its tolerance, which passes both configs. The definitions follow Table 4 of the Aariz paper, with N', UMT and LMT worded more tightly.

## Data

The dataset `tirandazdylan/aariz-cephalometry` (CC BY 4.0) is not on the Hugging Face Hub yet, so `DATASET_REVISION` in [`taskset.py`](aariz_cephalometry/taskset.py) is `None`. Set it to the release commit after the upload. Until then, build the dataset with [`generators/aariz-cephalometry`](../../generators/aariz-cephalometry) and pass the build's `dataset` directory with `--env.taskset.dataset <work-dir>/dataset`.

Two configs hold the same tasks and splits and differ only in the pass threshold:

- `tasks` (default): reward 1 when at least 22 of the 29 landmarks lie within tolerance.
- `strict`: reward 1 only when all 29 do.

Both read the parquet files under `tasks/` of the dataset (the dataset card maps both config names to them); the taskset takes the threshold from the config name (`K_REQUIRED` in [`scoring.py`](aariz_cephalometry/scoring.py)) and checks it against the row's `k_required_tasks` or `k_required_strict`.

| Split      | Tasks | Patients | ART Plus | ProMax 2D | ProMax with ProTouch | Rotograph EVO | Smart3D | Veraviewepocs 2D |
| ---------- | ----: | -------: | -------: | --------: | -------------------: | ------------: | ------: | ---------------: |
| train      |   576 |      576 |      252 |        29 |                   81 |            54 |      40 |              120 |
| validation |   121 |      121 |       53 |         6 |                   16 |            12 |       8 |               26 |
| test       |   121 |      121 |       54 |         6 |                   17 |            13 |       8 |               23 |
| all        |   818 |      818 |      359 |        41 |                  114 |            79 |      56 |              169 |

The counts are the same for `tasks` and `strict`. Every patient has one image, so tasks, cases and patients coincide. The benchmark is the 121 test tasks (`-n 121`, the `num_examples` in `pyproject.toml`), under `tasks`; `--env.taskset.config strict` scores the same tasks under the all-29 rule. The X-ray unit (`device` column) is never shown to the agent, though the image size and pixel size identify its device group (`device_group`: units whose images share a size).

- **Source.** One archive, `Aariz.zip` (figshare file 51041642, 2,098,209,792 bytes, MD5 pinned in the builder), read member by member with HTTP range requests; each member is checked against its CRC-32 and the SHA-256 of every source image is stored in the `source_sha256` column. Aariz holds 1,000 radiographs of 1,000 patients aged 12 to 62 from 7 X-ray units. Two junior orthodontists marked the 29 landmarks on every image (their mean is the junior file); two senior orthodontists then reviewed and corrected them together (the senior file).
- **Key.** The mean of the junior and senior files, which the paper defines as the ground truth, mapped to the task image as `(x + 0.5) * scale - 0.5`. The `answer` column gives it to 0.1 px.
- **Pixel sizes.** ART Plus, ProMax 2D and ProMax with ProTouch keep the sizes in the Aariz device table (median sella-nasion distance 71 to 73 mm). The stated sizes of the other units give impossible anatomy (S-N of 118 mm on Rotograph EVO, 45 mm on Veraviewepocs 2D, 30 mm on Smart3D, 24 mm on Hyperion X5). Hyperion X5 (143 images) was cropped and resized image by image, no single size fits it, and it is left out. The others get a corrected size per device group, the median of ten estimates (each an anatomical distance's median in mm on the calibrated units over its median in pixels on the group), computed on the images left after removing copies and repeat patients and accepted only because the ten estimates agree within 3.5% and one scale fits all the group's images: Rotograph EVO 0.0814 mm and Smart3D with Veraviewepocs 2D 0.2326 mm. Smart3D and Veraviewepocs 2D share one size because their images have the same size and frame and 11 radiographs appear under both labels (see Split); each label on its own would give 0.2403 or 0.2308 mm, a 4% difference that the identical copies show is not real. Rulers and scale bars in sample images agree up to the ruler's magnification. The `pixel_size_source` column says `stated` or `anatomy`.
- **Tolerances.** For each landmark, the 95th percentile of the distance between the junior and senior files on the 516 images of the three calibrated units left after removing copies and repeat patients (before the guessable-case filter), rounded up to 0.5 mm, at least 3 mm: Or 4.5, Po 4.5, Go 4.5, UIA 4.5, Co 4, R 4, LIA 3.5 and 3 mm for the other 22.
- **Image.** 8-bit greyscale, downscaled with a Lanczos filter where the long side exceeds 2048 px (the pixel size is updated to match and rounded to 4 decimals, the same value in the prompt and the scorer), baseline JPEG at quality 95 with no EXIF and no comment. Rulers, scale bars and software marks burnt into the radiograph stay. The patient names, ages and exam dates burnt into the images, which the Aariz authors blurred but which often stay legible, are blacked out (`text_boxes` column): along the bottom edge of ART Plus images, and on Smart3D and Veraviewepocs 2D images in the black margins above and below the radiograph frame. Nothing is drawn on the image. Median size 0.71 MB, largest 1.36 MB.
- **Split.** The official Aariz split (train, valid, test), so the ratio is 70/15/15. Aariz describes one image per patient, but within each device group 32 images repeat another radiograph under a new id (21 exact or re-encoded ProMax copies, and 11 Smart3D and Veraviewepocs 2D radiographs that appear under both labels, shifted by tens of pixels, up to about 100), found by phase correlation at any shift; 11 of these copies sit in a different official split from their original. 3 more ART Plus images show a patient already in the data on another exposure (each in a different split from the first), found by correlating the images after aligning them on their landmarks and confirmed side by side. Of each such pair only the image in the earliest split (train, then validation, then test) is kept, so no radiograph and no patient these checks find is in two splits, and no validation or test image has a copy among the Aariz training images.
- **Guessable cases are dropped, in every split and both configs.** Images go to 5 folds by a salted hash. For each device group and fold, the mean shape, the median shape and 5 k-means shapes of the other folds' keys are tried on the case; it goes when any of them puts 22 or more landmarks within tolerance.

| Step                                                             | Removed |  Left |
| ---------------------------------------------------------------- | ------: | ----: |
| Images in `Aariz.zip` (29 landmarks in both files)               |         | 1,000 |
| X-ray unit without a reliable pixel size (Hyperion X5)           |     143 |       |
| Colour image, key outside the image, patient not facing right    |       0 |       |
| A landmark within 20 px of the blacked-out patient text          |       2 |       |
| Same radiograph as an image kept earlier (copy under another id) |      32 |       |
| Same patient as an image kept earlier (another exposure)         |       3 |       |
| Cases before the blind filter                                    |         |   820 |
| A blind shape reaches 22 of 29                                   |       2 |       |
| Tasks                                                            |         |   818 |

The dataset card and `build_report.json` carry every count, the pinned archive, the per-unit and per-group calibration, the blind shapes of every fold, every excluded image with its reason and the patients of every split. How the dataset is built and checked: [`generators/aariz-cephalometry`](../../generators/aariz-cephalometry).

## Run

The environment gives the agent no tools. A coding harness, an agent program such as Pi, Claude Code or Codex, plays each task with its own tools. Every attempt runs in a fresh Prime Intellect sandbox, an isolated container holding only the prompt and `image.jpg` (with Python, Pillow and NumPy). It uses the midog-mitosis sandbox image and network policy: the answers never enter the sandbox, and it cannot reach the internet except the model's API (DNS lookups still resolve; midog-mitosis measured this with its egress probe, and it was not repeated here). You need a model that reads images, `verifiers>=0.3.1` (the framework this environment runs on; its CLI is `eval`, `vf-eval` in newer versions) and a `PRIME_API_KEY`.

```bash
uv pip install -e ./environments/aariz-cephalometry
# until the dataset is on the Hub, add --env.taskset.dataset <build dir> to each eval
# quick check: 1 task, 2 attempts
uv run --no-sync eval @ configs/aariz-cephalometry/pi.toml -m anthropic/claude-opus-5.5 --sampling.reasoning-effort high -n 1 -r 2
# full evaluation: start the image relay (see pi.toml), then the 121 test tasks, five attempts each
uv run scripts/midog-mitosis/jpeg_proxy.py &
uv run --no-sync eval @ configs/aariz-cephalometry/pi.toml -m anthropic/claude-opus-5.5 --sampling.reasoning-effort high -n 121 -r 5 \
  --client.base-url http://127.0.0.1:8899/api/v1
# the same tasks under the all-29 rule
uv run --no-sync eval @ configs/aariz-cephalometry/pi.toml -m anthropic/claude-opus-5.5 --sampling.reasoning-effort high -n 121 -r 5 \
  --env.taskset.config strict --client.base-url http://127.0.0.1:8899/api/v1
uv run scripts/aariz-cephalometry/report.py outputs/<run-dir>   # pass rates with 95% intervals
uv run --no-sync validate --taskset.id aariz-cephalometry --only-gold  # every expected answer scores 1 (starts sandboxes, needs PRIME_API_KEY)
```

[`pi.toml`](../../configs/aariz-cephalometry/pi.toml) gives each attempt an 8 GB sandbox and reruns it, up to twice, if the infrastructure fails. It keeps midog-mitosis's image relay, which re-encodes every image that is not already JPEG as JPEG: Pi resends every image the agent has opened on every turn, the provider rejects requests with more than about 24 MB of images, a task image here is up to 1.36 MB, and placing 29 landmarks within a few millimetres invites many zoomed crops. [`claude_code.toml`](../../configs/aariz-cephalometry/claude_code.toml) and [`codex.toml`](../../configs/aariz-cephalometry/codex.toml) run Claude and OpenAI models in their own harnesses. Recorded but not rewarded: `landmarks/answered` (the answer was one JSON object), `landmarks/n_valid` (landmarks given once as two finite numbers), `landmarks/n_within` and its split into `n_within_skeletal` (of 15), `n_within_dental` (of 8) and `n_within_soft_tissue` (of 6), and `landmarks/mean_error_mm` over the usable landmarks (100 when there are none). Taskset options (`--env.taskset.*`): `dataset`, `revision`, `config` (`tasks` or `strict`), `split`. Don't evaluate a model trained on this release's test patients, or on the Aariz test images.

## Scoring

[`scoring.py`](aariz_cephalometry/scoring.py) holds pure functions with no verifiers import.

- The answer is the text after the last non-empty `Answer:` that starts a line (`Final answer:` also counts; `*`, `_` and backticks are ignored). All of it must be one JSON object; a JSON array, a number, prose after the object or anything that does not parse scores 0. A fenced code block with a language tag (```` ```json ````) does not parse either: the backticks go, but the tag stays in front of the object.
- Inside the object, a landmark is usable when its symbol appears exactly once and its value is a list of two finite numbers. A missing, duplicated or malformed landmark counts as outside tolerance. Keys that are not landmark symbols are ignored. Symbols match exactly; `N'` and `Pog'` use the ASCII apostrophe.
- A usable landmark is within tolerance when its Euclidean distance to the key, times the pixel size stated in the prompt, is at most its tolerance in mm (boundary included).
- The reward is 1 when at least 22 landmarks (`tasks`) or all 29 (`strict`) are within tolerance, else 0.
- Why these tolerances: each is the 95th percentile of the junior-senior distance for that landmark on the three calibrated units (516 images, after removing copies and repeat patients), rounded up to 0.5 mm, with a 3 mm floor. The percentile widens the tolerance where the two orthodontist files disagree more (orbitale, porion, gonion, the incisor apices, condylion, ramus); the floor keeps landmarks the two files mark almost identically (sella, the premolars and molars) from getting a tolerance near zero. On the smallest images (Smart3D and Veraviewepocs 2D, about 0.23 mm per pixel) 3 mm is about 13 px; on ART Plus images (0.1086 mm per pixel) it is about 28 px.
- Why 22 of 29: the junior file is within tolerance of the senior file on at least 24 landmarks in every task (and of the key on at least 26), so 22 leaves a margin for an expert reader; a blind shape per device group reached 22 on 0.2% of cases (2 of 820) before those cases were dropped. `strict` removes the margin: the junior file puts all 29 within tolerance of the key on 94.6% of tasks, and of the senior file on 58.9%.
- The stored `answer` puts all 29 landmarks within tolerance on every task (checked for every row by the dataset validator and by the taskset's `validate`).

## Baselines

No model has been run on these tasks. Every number below is the pass rate of a fixed policy, a cheap pixel script or a human file, recomputed from the built dataset by [`scripts/aariz-cephalometry/baselines.py`](../../scripts/aariz-cephalometry/baselines.py). k is the number of guesses; a task passes when any guess passes. Mean landmarks within is for the first guess. The cross-fitted shapes are the ones the guessable-case filter used, so they pass no `tasks` case by construction. The held-out shapes are learned on the train and validation keys with a different k-means initialisation and were kept out of the filter, to show what an unseen blind policy still passes.

| Policy                                                                          | Split | Tasks | `tasks` (>= 22) | `strict` (29) | Mean landmarks within | k   |
| ------------------------------------------------------------------------------- | ----- | ----- | --------------- | ------------- | --------------------- | --- |
| Blind mean shape per device group, held out (train + validation -> test)        | test  | 121   | 0.0%            | 0.0%          | 1.44                  | 1   |
| Blind 5 k-means shapes per device group, held out (train + validation -> test)  | test  | 121   | 0.8%            | 0.0%          | 1.41                  | 5   |
| Blind mean shape per device group, cross-fitted (build filter)                  | test  | 121   | 0.0%            | 0.0%          | 1.41                  | 1   |
| Blind 5 k-means shapes per device group, cross-fitted (build filter)            | test  | 121   | 0.0%            | 0.0%          | 1.70                  | 5   |
| Blind mean shape per device group, cross-fitted (build filter)                  | all   | 818   | 0.0%            | 0.0%          | 1.82                  | 1   |
| Blind 5 k-means shapes per device group, cross-fitted (build filter)            | all   | 818   | 0.0%            | 0.0%          | 1.79                  | 5   |
| Best of the 7 cross-fitted shapes, before the filter                            | all   | 820   | 0.2%            | 0.0%          |                       | 7   |
| Median shape placed on the true S and N (not blind)                             | test  | 121   | 0.0%            | 0.0%          | 8.36                  | 1   |
| Median shape placed on the true S and N (not blind)                             | all   | 818   | 1.1%            | 0.0%          | 8.46                  | 1   |
| Translation-only atlas, the best match shifted (pixel script, not blind)        | test  | 121   | 0.0%            | 0.0%          | 7.19                  | 1   |
| Translation-only atlas, median of the 5 best matches (pixel script, not blind)  | test  | 121   | 3.3%            | 0.0%          | 10.29                 | 1   |
| Translation-only atlas, median of the 15 best matches (pixel script, not blind) | test  | 121   | 0.8%            | 0.0%          | 10.72                 | 1   |

The two "true S and N" rows are given the true sella and nasion and place the median face shape on them with a similarity transform; they show how far an average face is from each case, and they reach 22 on at most 1.1% of tasks. The atlas rows are a short script that uses the image but learns nothing: it phase-correlates the test image (reduced 8 times) with every train and validation image of its device group and shifts the keys of the best matches by the measured offset, with no scaling or rotation. Its median of the 5 best matches passes 4 of the 121 test tasks (3.3%) at 22 or more and none under `strict`. Those cases stay in the dataset; no per-row flag marks them.

Human reference. The key is the mean of the junior and senior files, so each file sits at half the junior-senior distance from it, and both files score the same against the key. These rates are upper bounds for an independent orthodontist.

| Reference        | Split | Tasks | `tasks` (>= 22) | `strict` (29) | Mean landmarks within |
| ---------------- | ----- | ----- | --------------- | ------------- | --------------------- |
| junior vs key    | test  | 121   | 100.0%          | 93.4%         | 28.92                 |
| senior vs key    | test  | 121   | 100.0%          | 93.4%         | 28.92                 |
| junior vs senior | test  | 121   | 100.0%          | 55.4%         | 28.31                 |
| junior vs key    | all   | 818   | 100.0%          | 94.6%         | 28.94                 |
| senior vs key    | all   | 818   | 100.0%          | 94.6%         | 28.94                 |
| junior vs senior | all   | 818   | 100.0%          | 58.9%         | 28.40                 |

Per landmark: the share of tasks with the landmark within tolerance (junior file and shape prior on the whole dataset, held-out blind mean shape on the test split).

| Landmark | Tolerance (mm) | Junior-senior p95 (mm) | Junior file | Blind mean shape | Shape prior on true S, N |
| -------- | -------------- | ---------------------- | ----------- | ---------------- | ------------------------ |
| `S`      | 3              | 0.70                   | 100.0%      | 3.3%             | 100.0%                   |
| `N`      | 3              | 1.89                   | 99.3%       | 1.7%             | 100.0%                   |
| `Or`     | 4.5            | 4.23                   | 99.8%       | 14.9%            | 76.3%                    |
| `Po`     | 4.5            | 4.33                   | 99.3%       | 14.9%            | 53.3%                    |
| `Co`     | 4              | 3.83                   | 99.8%       | 14.9%            | 50.0%                    |
| `Ar`     | 3              | 2.25                   | 99.4%       | 4.1%             | 31.7%                    |
| `R`      | 4              | 3.92                   | 99.8%       | 7.4%             | 31.7%                    |
| `Go`     | 4.5            | 4.23                   | 99.6%       | 9.1%             | 25.1%                    |
| `Me`     | 3              | 2.24                   | 100.0%      | 2.5%             | 7.2%                     |
| `Gn`     | 3              | 1.42                   | 100.0%      | 2.5%             | 5.8%                     |
| `Pog`    | 3              | 1.60                   | 100.0%      | 2.5%             | 6.5%                     |
| `B`      | 3              | 2.78                   | 100.0%      | 1.7%             | 7.5%                     |
| `A`      | 3              | 2.12                   | 99.9%       | 3.3%             | 26.3%                    |
| `ANS`    | 3              | 2.48                   | 99.3%       | 3.3%             | 27.8%                    |
| `PNS`    | 3              | 1.09                   | 99.8%       | 4.1%             | 30.8%                    |
| `UIT`    | 3              | 1.26                   | 99.5%       | 4.1%             | 11.9%                    |
| `UIA`    | 4.5            | 4.38                   | 100.0%      | 9.9%             | 45.0%                    |
| `LIT`    | 3              | 1.50                   | 99.9%       | 1.7%             | 10.0%                    |
| `LIA`    | 3.5            | 3.42                   | 100.0%      | 3.3%             | 11.6%                    |
| `UPM`    | 3              | 0.00                   | 100.0%      | 5.0%             | 15.8%                    |
| `LPM`    | 3              | 0.00                   | 99.8%       | 3.3%             | 13.1%                    |
| `UMT`    | 3              | 0.00                   | 99.9%       | 5.8%             | 14.5%                    |
| `LMT`    | 3              | 0.00                   | 99.9%       | 4.1%             | 13.3%                    |
| `N'`     | 3              | 1.82                   | 99.4%       | 3.3%             | 58.3%                    |
| `Pn`     | 3              | 1.53                   | 100.0%      | 3.3%             | 19.9%                    |
| `Sn`     | 3              | 1.52                   | 100.0%      | 2.5%             | 21.5%                    |
| `Ls`     | 3              | 0.80                   | 100.0%      | 2.5%             | 14.9%                    |
| `Li`     | 3              | 1.32                   | 100.0%      | 3.3%             | 10.5%                    |
| `Pog'`   | 3              | 1.82                   | 99.9%       | 1.7%             | 6.1%                     |

## Limitations

- No model has been run on these tasks. In a pilot before this build, on 8 Aariz images, a frontier agent placed 12 to 21 of 29 landmarks within tolerance (0 of 8 at 22 or more). That pilot is too small to estimate a pass rate.
- The key is the mean of two files that are not independent: the seniors corrected the juniors' markings, and more than half of the coordinates are identical. For the premolar and molar points (UPM, LPM, UMT, LMT) the two files agree at the 95th percentile, so their tolerance is the 3 mm floor and says nothing about how much two orthodontists would differ. The human reference rates are upper bounds.
- Rotograph EVO, Smart3D and Veraviewepocs 2D (304 tasks) use pixel sizes derived from anatomy per device group, checked against rulers in a few images, not measured per image. An error of a few percent changes a 3 mm tolerance by about 0.1 mm. Smart3D and Veraviewepocs 2D share one size because identical radiographs carry both labels, so the device label of those images is not reliable. `report.py` splits results by `pixel_size_source`.
- The 143 Hyperion X5 images are left out because no single pixel size fits them.
- Aariz gives no patient ids. The checks find a radiograph repeated under another id at any shift, and a repeat exposure whose image still correlates closely with the first after aligning both on their landmarks (3 found, all ART Plus). A patient radiographed years apart, or positioned very differently, would not be found.
- The official split is kept, so the test split is 15% of the tasks, not 20%.
- Bilateral structures (porion, orbitale, gonion, ramus, condyle) often show twice on the radiograph; the key follows the orthodontists' choice.
- In 32 of 818 keys the lower incisor tip lies more than 5 px in front of the upper one; junior and senior agree, and these are plausibly Class III bites. They were not changed.
- The burnt-in patient text is blacked out here but stays in the public source archive.
- A research benchmark, not a clinical tool.

## Citation

Code [Apache-2.0](LICENSE); data CC BY 4.0, derived from Aariz. Cite:

- Khalid, M. A., Zulfiqar, K., Bashir, U., et al. A benchmark dataset for automatic cephalometric landmark detection and CVM stage classification. Scientific Data 12, 1336 (2025). [10.1038/s41597-025-05542-3](https://doi.org/10.1038/s41597-025-05542-3)
- Aariz cephalometric dataset, figshare (2025). [10.6084/m9.figshare.27986417.v1](https://doi.org/10.6084/m9.figshare.27986417.v1)
