# AutoPET Lesion Points

An agent looks at one whole-body FDG PET scan, shown as a maximum-intensity projection (MIP), and must mark the centre of every tumour lesion that physicians segmented on it. FDG is a radioactive sugar analogue that tumours take up avidly; a PET scan maps where it collects. A MIP collapses the 3-D scan into one picture by keeping, along each line of sight, the hottest voxel, and radiologists read it with hot spots dark. Tumours are not the only hot spots: the brain, heart, kidneys, bladder, bowel, liver and muscle take up FDG too, and none of that is a lesion. The agent is not told how many lesions there are. The scans and the lesion masks come from [FDG-PET-CT-Lesions](https://www.cancerimagingarchive.net/collection/fdg-pet-ct-lesions/) on The Cancer Imaging Archive (TCIA), patients with melanoma, lung cancer or lymphoma.

Each task is one view of one study: a greyscale image, 960 px high and 394 to 1026 px wide, SUV 0 white and SUV 8 or more black, with the pixel size (0.8 to 2.1 mm) set by the scan length. The agent ends its reply with `Answer: [[x, y], ...]`, one point per lesion target, with x and y from 0 to 1000 across the image's width and height. The reward is 1 if and only if the points and the lesion targets match one-to-one, every target matched and no point extra; otherwise 0. One task is one image with one answer.

Every task has the same prompt, except that the front view says "viewed from the front", a train view at another angle names the angle, and the pixel size of the image (`mm_per_px`, 0.79 to 2.07 mm) is filled in (1.41 mm in this example):

> This is a maximum-intensity projection of a whole-body FDG PET scan of a patient with melanoma, lung cancer or lymphoma, viewed from the front; darker means more FDG uptake, and image content above the base of the neck may be blanked out for privacy. Mark the centre of every malignant FDG-avid lesion; lesions that overlap, touch or lie within about 6 mm of each other in the image count as one (one image pixel is 1.41 mm). End your reply with a line of the form Answer: \[[x, y], ...\] with one [x, y] per lesion, where x and y run from 0 to 1000 across the image width and height (0, 0 is the top-left corner).

A second text part follows it: "The image is also saved as image.jpg in the working directory. Python 3 has Pillow and NumPy installed. The sandbox has no network."

## Data

The dataset `tirandazdylan/autopet-lesion-points` (CC BY 4.0) is not on the Hugging Face Hub yet, so `DATASET_REVISION` in [`taskset.py`](autopet_lesion_points/taskset.py) is `None`. Set it to the release commit after the upload. Until then, build the dataset with [`generators/autopet-lesion-points`](../../generators/autopet-lesion-points) and pass the build's `dataset` directory with `--env.taskset.dataset <work-dir>/dataset`.

Two configs share one patient split:

- `tasks` (default): every view that passes the rules below and that no fixed set of points passes.
- `hard`: the tasks of `tasks` that none of four cheap pixel detectors solves among its five best settings.

A case is a study, a group is a patient (a patient can have several studies, and never appears in two splits).

| Config  | Split      | Tasks | Studies | Patients |
| ------- | ---------- | ----: | ------: | -------: |
| `tasks` | train      |   653 |     153 |      150 |
| `tasks` | validation |    21 |      21 |       20 |
| `tasks` | test       |    30 |      30 |       30 |
| `tasks` | all        |   704 |     204 |      200 |
| `hard`  | train      |   557 |     146 |      143 |
| `hard`  | validation |    19 |      19 |       18 |
| `hard`  | test       |    26 |      26 |       26 |
| `hard`  | all        |   602 |     191 |      187 |

The benchmark is the 30 test tasks of `tasks` (`-n 30`, the `num_examples` in `pyproject.toml`); the 26 test tasks of `hard` are the harder benchmark (`--env.taskset.config hard -n 26`). The test split is small: one task is 3.3 points of pass rate, so run five attempts per task and read the intervals that [`report.py`](../../scripts/autopet-lesion-points/report.py) prints. The 21 validation tasks run the same way and can be pooled with test for a tighter estimate.

Validation and test hold the front view of each study. Train adds views turned 30, 60, 90, 120 and 150 degrees around the body axis toward the patient's left (90 is a left side view), each a separate task kept only if it passes the same rules. Train has 124 front views and 529 other views in `tasks` (4.27 tasks per study), and the views of one study are not independent cases. Targets per task in `tasks`, all splits: 1 target 240 tasks, 2: 176, 3: 127, 4: 45, 5: 48, 6: 35, 7: 22, 8: 11. The 30 test tasks have 13 lung cancer, 12 melanoma and 5 lymphoma patients.

Splits are by patient and seeded: of the 338 patients with at least one study that gives 1 to 8 unambiguous front-view targets from the lesion mask alone, 20% go to test, 10% to validation and the rest to train, before the filters below, which remove some patients' studies.

- **Source.** TCIA FDG-PET-CT-Lesions, the "Images - Defaced" release (CC BY 4.0, [doi:10.7937/gkr0-xv29](https://doi.org/10.7937/gkr0-xv29)), fetched anonymously through TCIA's NBIA API: one PET series and one lesion segmentation (SEG) series per study, with the pin of every series in `build_report.json` and in the `pet_dicom_sha256` and `seg_dicom_sha256` columns: the SHA-256 of the sorted SHA-256 values of the series' DICOM files, which a fresh download reproduces. The `pet_zip_sha256` and `seg_zip_sha256` columns hash the zip as the build downloaded it and only record that download, because NBIA stamps the zip entries with the download time. The non-defaced controlled-access release is not used. The 501 lesion-positive studies are the pool; the 513 negative controls are not tasks, because an empty answer is too easy to guess.
- **Annotation.** A radiologist and a nuclear medicine physician identified the primary tumours and metastases in consensus at the clinical read, and a single reader then segmented every FDG-avid lesion judged malignant, slice by slice on the PET. One reader drew every mask. No model selected or labelled any task.
- **Image.** DICOM PET converted to SUV (body weight, from the headers: weight, injected dose, half-life, decay from injection to series start), maximum-intensity projected at the view angle, resampled to isotropic pixels 960 px high, and shown inverted (SUV 0 white, 8 and above black). Baseline greyscale JPEG at quality 95, no EXIF, no comment. Nothing is drawn on the image.
- **Targets.** The 3-D connected components (26-connectivity) of the lesion mask, projected along the view. Projections that overlap, touch or lie within 6.5 mm of each other (pixel centre to pixel centre on the native PET grid, 2.04 mm pixels) form one target. The prompt says "within about 6 mm" and states the pixel size, so the agent can read the rule off the image; a target can therefore show two or more separate blobs a few millimetres apart (in the `tasks` test split 7 of 93 targets in 5 of 30 tasks, with gaps of 3 to 6 mm; in train 140 of 1,698 targets). A merged target whose lesions leave a depth gap over 20 mm along the view is ambiguous (separate lesions that happen to overlap) and the view is dropped.
- **Count.** 1 to 8 targets per image.
- **Defacing.** TCIA's defaced release sets a prism over the head and neck to exactly zero. The build finds it in every PET volume. A study is dropped when any lesion voxel lies within 20 mm of the prism, and a view is dropped when a target overlaps the prism's projection. This removes about 30% of front-view candidates, and head and neck lesions are mostly lost.
- **Visibility.** On the MIP smoothed by a 2 mm Gaussian, each target's hottest display SUV must exceed the median display SUV of a ring 5 to 15 mm outside its mask (leaving out pixels within 5 mm of any lesion) by at least 1 SUV and by a factor of 1.3. A view with any failing target is dropped. The first build used the raw peak, which let single-voxel noise-level targets through.
- **Guessable views are dropped, in every split.** For each angle and each number of targets n from 1 to 8, the best fixed set of n points and the five best sets (greedy) are learned on the candidates of the other four patient folds (cross-fitted); a view any of them passes is dropped. The empty answer passes nothing.
- **Detector flags and `hard`.** Four families of cheap pixel scripts run on each task image: the k hottest smoothed peaks (k = 1 to 8), the same after masking an atlas of physiological hot spots learned on train (brain, heart, kidneys, bladder), and thresholded SUV regions with size rules, with and without the atlas. A family passes a task when one of its five best settings (chosen on train) gives an exactly correct list. `hard` keeps the tasks no family passes.

| Step                                                                | Front view (all splits) | Extra angles (train) |
| ------------------------------------------------------------------- | ----------------------: | -------------------: |
| candidates                                                          |                     347 |                1,210 |
| dropped: more than 8 targets                                        |                       3 |                   18 |
| dropped: ambiguous merged target (depth gap over 20 mm)             |                       1 |                  100 |
| dropped: a lesion within 20 mm of the blank (whole study)           |                     103 |                  314 |
| dropped: a target overlaps the projected blank                      |                       5 |                   27 |
| dropped: a target fails the visibility rule                         |                      46 |                  149 |
| left                                                                |                     189 |                  602 |
| dropped: a fixed point set passes it (best set / other of the five) |              14 (8 / 6) |         73 (44 / 29) |
| tasks (`tasks` config)                                              |                     175 |                  529 |

Before these filters, the lesion masks alone give 368 front views with 1 to 8 targets (280 with 2 to 8) and 133 with more than 8, out of the 501 lesion-positive studies. The 704 tasks come from 204 studies of 200 patients. The dataset card and `build_report.json` carry every count, the pinned inputs, the patients of every split, the learned fixed sets, the atlas and the detector settings. How the dataset is built and checked: [`generators/autopet-lesion-points`](../../generators/autopet-lesion-points).

## Run

The environment gives the agent no tools. A coding harness, an agent program such as Pi, Claude Code or Codex, plays each task with its own tools. Every attempt runs in a fresh Prime Intellect sandbox, an isolated container holding only the prompt and `image.jpg` (with Python, Pillow and NumPy). It uses the midog-mitosis sandbox image and network policy: the answers never enter the sandbox, and it cannot reach the internet except the model's API (DNS lookups still resolve; midog-mitosis measured this with its egress probe, and it was not repeated here). You need a model that reads images, `verifiers>=0.3.1` (the framework this environment runs on; its CLI is `eval`, `vf-eval` in newer versions) and a `PRIME_API_KEY`.

```bash
uv pip install -e ./environments/autopet-lesion-points
# until the dataset is on the Hub, add --env.taskset.dataset <build dir> to each eval
# quick check: 1 task, 2 attempts
uv run --no-sync eval @ configs/autopet-lesion-points/pi.toml -m anthropic/claude-opus-5.5 --sampling.reasoning-effort high -n 1 -r 2
# full evaluation: start the image relay (see pi.toml), then the 30 test tasks, five attempts each
uv run scripts/midog-mitosis/jpeg_proxy.py &
uv run --no-sync eval @ configs/autopet-lesion-points/pi.toml -m anthropic/claude-opus-5.5 --sampling.reasoning-effort high -n 30 -r 5 \
  --client.base-url http://127.0.0.1:8899/api/v1
# the hard benchmark: the 26 hard test tasks
uv run --no-sync eval @ configs/autopet-lesion-points/pi.toml -m anthropic/claude-opus-5.5 --sampling.reasoning-effort high -n 26 -r 5 \
  --env.taskset.config hard --client.base-url http://127.0.0.1:8899/api/v1
uv run scripts/autopet-lesion-points/report.py outputs/<run-dir>   # pass rates with intervals clustered by study
uv run --no-sync validate --taskset.id autopet-lesion-points --only-gold  # every expected answer scores 1 (starts sandboxes, needs PRIME_API_KEY)
```

[`pi.toml`](../../configs/autopet-lesion-points/pi.toml) gives each attempt an 8 GB sandbox and reruns it, up to twice, if the infrastructure fails. It keeps midog-mitosis's image relay, which re-encodes every image that is not already JPEG as JPEG: Pi resends every image the agent has opened on every turn, the provider rejects requests with more than about 24 MB of images, a task image here is up to 110 kB, and finding a faint lesion invites zoomed crops that an agent often saves as PNG. [`claude_code.toml`](../../configs/autopet-lesion-points/claude_code.toml) and [`codex.toml`](../../configs/autopet-lesion-points/codex.toml) run Claude and OpenAI models in their own harnesses. Recorded but not rewarded: `lesion/answered` (the reply parsed), `lesion/n_predicted`, `lesion/n_key`, `lesion/f1`, `lesion/precision` and `lesion/recall` (of the one-to-one matching). Taskset options (`--env.taskset.*`): `dataset`, `revision`, `config` (`tasks` or `hard`), `split`. Don't evaluate a model trained on this release's test patients.

## Scoring

[`scoring.py`](autopet_lesion_points/scoring.py) holds pure functions with no verifiers import.

- The answer is the text after the last non-empty `Answer:` that starts a line (`Final answer:` also counts; `*`, `_` and backticks are ignored). All of it must be one JSON list of `[x, y]` number pairs; `[]` is a valid answer that matches no target. Prose after the list, a pair with a different length, strings, and anything else score 0.
- Each task stores its targets as the projected mask (row runs of image pixels) and the centroid of each target. A point matches a target if it lies within 10 mm of a mask pixel centre (the mask dilated by 10 mm) or within 15 mm of the target's centroid. Millimetres come from the task's pixel size (`mm_per_px`).
- The reward is 1 if and only if the points and the targets match one-to-one: the largest one-to-one matching (augmenting paths, so a point near two targets is used where it helps) pairs every point with a target and every target with a point. A missing target, an extra point, two points on one target and an unreadable answer score 0. The empty answer scores 0 on every task, since every task has at least one target.
- Why 10 and 15 mm: PET resolution is about 5 to 7 mm (FWHM) and the masks were drawn on 2 x 2 x 3 mm voxels, so 10 mm covers the visible rim of uptake around a drawn mask without reaching most neighbouring structures. The centroid rule keeps the centre of a curved or merged target, which can lie outside its own mask, a valid answer. The stored `answer` is the target centroids on the 0 to 1000 canvas.
- The stored `answer` scores 1 on every task (checked for every row by the dataset validator and by the `validate` command under Run).

## Baselines

No model has been run on these tasks. Every number below is the pass rate of a fixed policy or a script, recomputed from the built dataset by [`scripts/autopet-lesion-points/baselines.py`](../../scripts/autopet-lesion-points/baselines.py). Blind fixed sets are learned on other patients (training and validation tasks for the test split, five patient folds for the whole dataset). The detectors run on the task images, with the atlas and settings chosen on the training split. `peaks` are the k hottest smoothed peaks, `threshold` thresholded regions with size rules, `_atlas` masks physiological sites learned on training tasks. The fixed-set rates on the whole dataset are residual: the build already dropped the views the cross-fitted sets passed (14 of 189 front-view and 73 of 602 extra-angle candidates).

| Policy                      | `tasks` test |     `tasks` all | `hard` test |    `hard` all |
| --------------------------- | -----------: | --------------: | ----------: | ------------: |
| empty answer                |  0.0% (0/30) |    0.0% (0/704) | 0.0% (0/26) |  0.0% (0/602) |
| best fixed set (pass@1)     |  0.0% (0/30) |    1.0% (7/704) | 0.0% (0/26) |  0.5% (3/602) |
| five fixed sets (pass@5)    |  0.0% (0/30) |   3.7% (26/704) | 0.0% (0/26) | 2.3% (14/602) |
| peaks (pass@1)              |  0.0% (0/30) |   2.0% (14/704) | 0.0% (0/26) |  0.0% (0/602) |
| peaks (pass@5)              |  0.0% (0/30) |   2.0% (14/704) | 0.0% (0/26) |  0.0% (0/602) |
| peaks_atlas (pass@1)        |  3.3% (1/30) |   7.7% (54/704) | 0.0% (0/26) |  0.0% (0/602) |
| peaks_atlas (pass@5)        |  3.3% (1/30) |   8.5% (60/704) | 0.0% (0/26) |  0.0% (0/602) |
| threshold (pass@1)          |  3.3% (1/30) |   1.8% (13/704) | 0.0% (0/26) |  0.0% (0/602) |
| threshold (pass@5)          |  3.3% (1/30) |   3.4% (24/704) | 0.0% (0/26) |  0.0% (0/602) |
| threshold_atlas (pass@1)    |  6.7% (2/30) |   3.8% (27/704) | 0.0% (0/26) |  0.0% (0/602) |
| threshold_atlas (pass@5)    | 10.0% (3/30) |   8.2% (58/704) | 0.0% (0/26) |  0.0% (0/602) |
| union of detectors (pass@1) | 10.0% (3/30) |  11.2% (79/704) | 0.0% (0/26) |  0.0% (0/602) |
| union of detectors (pass@5) | 13.3% (4/30) | 14.5% (102/704) | 0.0% (0/26) |  0.0% (0/602) |

The 0.0% of the fixed sets on the test split is for the sets the build learned; a differently fitted blind set can still pass a few one-target tasks (see Limitations).

In `hard`, the four detector families pass 0% by construction; the fixed sets pass 14 of 602 tasks over the whole dataset (cross-fitted, 0 of 26 on test). The detector flags are stored per row (`det_top1_*`, `det_top5_*`, `det_top5_hit`), so a `tasks` run can be split into the views a cheap script solves and those it does not; `report.py` does this.

## Limitations

- No model has been run on these tasks. Nobody has measured whether a vision-language model can find lesions of a few pixels on a 960-px projection, or tell them from physiological uptake, so the table above gives floors from fixed policies and scripts, not difficulty estimates.
- One reader drew the masks. Lesions the reader segmented may be faint or hidden for a non-expert on a projection; the visibility rule removes the faintest, but not all doubtful ones. Several melanoma targets are 2 to 4 px dots that pass the rule but need zoom, and they are the hardest tasks.
- The agent must find all lesions and no others. Physiological uptake (heart, kidneys, bladder, bowel, liver, brown fat, muscle) is never keyed, yet it is often the darkest structure in the image. An unkeyed hot spot the physicians did not segment, such as symmetric neck uptake in one lymphoma study, is a distractor whose status the image cannot show.
- Merging lesions within 6.5 mm into one target is a judgement call; lesions slightly farther apart still count as two. The prompt states the rule as "within about 6 mm", so a rare target with a gap near the limit is ambiguous by a pixel or two. One test study merges a long retroperitoneal and iliac chain into a single target, as the prompt's rule says.
- Head and neck lesions are lost to the defacing rule, so the dataset under-represents them. The prompt says that content above the base of the neck may be blanked. One study has no detectable blank (its lower face is a non-convex shoulder outline); it stays as one validation task whose targets lie 200 mm or more below the neck.
- A MIP hides lesions behind hotter structures. The visibility rule tests contrast against the local ring only.
- The prompt names the three tumour types but not the patient's diagnosis, so no policy can condition on it.
- The blind floor on the test split is 0 for the policies the build and `baselines.py` fit, but not for every possible blind policy. A medoid-style greedy fixed set, fitted by an independent check on the train and validation front views, passed 0 of 30 test tasks at pass@1 and 2 of 30 at pass@5 (0 of 26 in `hard`); both passes were among the 8 one-target test tasks. A differently fitted blind set can therefore still pass a few one-target tasks (about 1 in 4 of the 8 at pass@5), so read the test floor for those tasks as non-zero. The empty answer and the n >= 2 tasks showed no such pass.
- The test split has 30 tasks (26 in `hard`), so its pass rates are coarse. The whole-dataset detector rates are the better estimate of what a cheap script solves.
- Train views at other angles are not independent of the front view of the same study.
- The PET-derived numbers (projections, blank, SUV factor) were read from TCIA and cached; the validator uses the cache. After the build, all 345 PET series were downloaded a second time to record their DICOM pins; each fresh download had the cached number of slices, the same slice positions and the same maximum SUV. The projections and blanks were not re-derived from the second download.
- A research benchmark, not a clinical tool.

## Citation

Code [Apache-2.0](LICENSE); data CC BY 4.0, derived from the defaced release of FDG-PET-CT-Lesions. Use is subject to the [TCIA data usage policy](https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/); do not attempt to re-identify patients. Cite:

- Gatidis, S., Kuestner, T. (2022). A whole-body FDG-PET/CT dataset with manually annotated tumor lesions (FDG-PET-CT-Lesions) (Version 2) [Data set]. The Cancer Imaging Archive. [10.7937/gkr0-xv29](https://doi.org/10.7937/gkr0-xv29)
- Gatidis, S., Hepp, T., Früh, M., et al. A whole-body FDG-PET/CT dataset with manually annotated tumor lesions. Scientific Data 9, 601 (2022). [10.1038/s41597-022-01718-3](https://doi.org/10.1038/s41597-022-01718-3)
- Clark, K., et al. The Cancer Imaging Archive (TCIA): maintaining and operating a public information repository. Journal of Digital Imaging 26(6), 1045-1057 (2013). [10.1007/s10278-013-9622-7](https://doi.org/10.1007/s10278-013-9622-7)
