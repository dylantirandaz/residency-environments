"""Dataset card (README.md) for ``autopet-lesion-points``, written from ``build_report.json``."""

from __future__ import annotations

SPLITS = ("train", "validation", "test")
CONFIGS = ("tasks", "hard")
STEP_TEXT = {
    "targets_0": "no lesion target",
    "targets_over_8": "more than 8 targets",
    "ambiguous_merge": "a merged target with a depth gap over 20 mm",
    "near_blank": "a lesion within 20 mm of the defacing blank (whole study)",
    "overlaps_blank": "a target overlapping the projected blank",
    "not_visible": "a target that fails the visibility rule",
}

HEADER = """---
license: cc-by-4.0
pretty_name: autopet-lesion-points
task_categories:
- object-detection
tags:
- medical-imaging
- pet
- fdg
- oncology
size_categories:
- 1K<n<10K
configs:
- config_name: tasks
  default: true
  data_files:
  - split: train
    path: tasks/train-*.parquet
  - split: validation
    path: tasks/validation-*.parquet
  - split: test
    path: tasks/test-*.parquet
- config_name: hard
  data_files:
  - split: train
    path: hard/train-*.parquet
  - split: validation
    path: hard/validation-*.parquet
  - split: test
    path: hard/test-*.parquet
---
"""


def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(" --- " for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def dataset_card(report: dict, baselines: str | None) -> str:
    s = report["settings"]
    c = report["configs"]
    q = report["quality"]
    pre = report["prescreen"]
    counts = report["counts"]
    check = report["clinical_check"]
    split_rows = [
        [config, split, c[config][split]["tasks"], c[config][split]["cases"], c[config][split]["groups"]]
        for config in CONFIGS
        for split in SPLITS
    ]
    steps = []
    for kind, label in (("eval", "front view (all splits)"), ("extra_angle", "extra angles (train only)")):
        left = q[kind].get("candidates", 0)
        steps.append([label, "candidates", "", left])
        for step in STEP_TEXT:
            removed = q[kind].get(step, 0)
            left -= removed
            steps.append([label, f"drop: {STEP_TEXT[step]}", removed, left])
        removed = counts.get(f"guess_{kind}_removed", 0)
        left -= removed
        steps.append([label, "drop: a blind fixed point set passes it", removed, left])
    lesions = c["tasks"]["all"].get("n_lesions", {})
    parts = [
        HEADER,
        "# autopet-lesion-points",
        "",
        "Whole-body FDG PET maximum-intensity projections (MIPs) of patients with melanoma, lung cancer or lymphoma. "
        "Each task is one image; the answer lists the centre of every malignant FDG-avid lesion. The lesion masks come "
        "from [TCIA FDG-PET-CT-Lesions](https://www.cancerimagingarchive.net/collection/fdg-pet-ct-lesions/) "
        f"(doi:[{report['sources']['collection_doi']}](https://doi.org/{report['sources']['collection_doi']})), "
        "defaced release, CC BY 4.0. The dataset backs the `autopet-lesion-points` environment.",
        "",
        "```python",
        "from datasets import load_dataset",
        "",
        'tasks = load_dataset("__REPO_ID__", "tasks", split="test")',
        'hard = load_dataset("__REPO_ID__", "hard", split="test")',
        "```",
        "",
        "## Tasks",
        "",
        "- **Image.** A MIP of the PET volume in SUV (body weight), inverted greyscale: SUV 0 is white and SUV "
        f"{s['suv_window']:g} or more is black. Pixels are isotropic and every image is {s['height']} pixels high, "
        "so the pixel size is the scan length divided by 960 (column `mm_per_px`). Validation and test show the front "
        "view (coronal MIP). Training adds views turned 30, 60, 90, 120 and 150 degrees around the body axis toward the "
        "patient's left (90 is a left side view); the prompt names the view.",
        "- **Answer.** `Answer: [[x, y], ...]`, with x and y from 0 to 1000 across the image width and height.",
        "- **Lesion targets.** The 3-D connected components (26-connectivity) of the lesion mask, projected along the "
        f"view. Projections that overlap, touch or lie within {s['merge_mm']:g} mm of each other (pixel centre to pixel "
        'centre on the PET grid) form one target. The prompt says "within about 6 mm" and gives the pixel size of '
        "the image (`mm_per_px`), so the rule can be read off the picture. A target can therefore show two separate "
        "blobs with a gap of a few millimetres.",
        f"- **Reward.** 1 if and only if the points and the targets match one-to-one: a point matches a target within "
        f"{s['dilate_mm']:g} mm of its projected mask or within {s['centroid_mm']:g} mm of its centroid. Column "
        "`lesions` stores each target's mask as row runs of image pixels plus its centroid, so the check is exact.",
        "",
        "## Key provenance",
        "",
        "The source paper (Gatidis et al. 2022, *Scientific Data*, "
        "[doi:10.1038/s41597-022-01718-3](https://doi.org/10.1038/s41597-022-01718-3)) describes the annotation: a "
        "radiologist and a nuclear medicine physician identified the primary tumours and metastases in consensus at the "
        "clinical read, and a single reader then segmented every FDG-avid lesion judged malignant, slice by slice on "
        "the PET. One reader drew every mask. No model was used to select or label tasks.",
        "",
        "## Rules",
        "",
        "- **Studies.** The 501 lesion-positive studies of the clinical table (the 513 negative controls are not used: an "
        "empty answer is too easy to guess).",
        "- **Defacing.** TCIA's defaced release sets a prism over the head and neck to exactly zero. The build finds it "
        "per study as a compact area of the axial plane whose columns share one zero run ending at the prism's lower "
        "face (air is also zero, but noisy), and checks that the whole prism is zero. A study is dropped when any lesion "
        f"voxel lies within {s['blank_margin_mm']:g} mm of the prism, and a view is dropped when a target overlaps the "
        "prism's projection.",
        f"- **Count.** 1 to {s['max_targets']} targets per image. A target merged from lesions whose depth ranges along "
        f"the view leave a gap over {s['depth_gap_mm']:g} mm is ambiguous (separate lesions that happen to overlap); "
        "such views are dropped.",
        "- **Visibility.** On the MIP smoothed by a Gaussian of "
        f"{s['visibility_smooth_mm']:g} mm (about one PET pixel, so a single hot voxel counts no more than noise "
        "speckle), each target's hottest display SUV (clipped at the window) must exceed the median display SUV "
        f"of a ring {s['ring_mm'][0]:g} to {s['ring_mm'][1]:g} mm outside its mask (leaving out pixels within "
        f"{s['ring_exclude_mm']:g} mm of any lesion) by at least {s['min_contrast_suv']:g} SUV and by a factor of "
        f"{s['min_ratio']:g}; a view with any failing target is dropped. A lesion inside saturated uptake fails.",
        "- **Splits.** By patient (several studies can come from one patient), seeded: 20% test, 10% validation, 70% "
        "train, over the patients with at least one study that gives 1 to 8 unambiguous front-view targets from the "
        "lesion mask alone.",
        "- **Guessable cases.** For each angle and each size n from 1 to 8, the best fixed set of n points and the five "
        "best sets (greedy, pass@5) are learned on the candidates of the other four patient folds; a task any of them "
        "passes is dropped. The empty answer passes nothing.",
        "- **Detector flags and `hard`.** Four families of cheap pixel scripts run on each task image (column "
        "`det_top5_*`): the k hottest smoothed peaks (k = 1 to 8), the same after masking an atlas of physiological "
        "hot spots learned on training tasks, and thresholded SUV regions with size rules, with and without the atlas. "
        "A family passes a task when one of its five best settings (chosen on train) gives an exactly correct list. "
        "`hard` keeps the tasks no family passes, with the same split membership.",
        "",
        "## Counts",
        "",
        table(["Config", "Split", "Tasks", "Studies", "Patients"], split_rows),
        "",
        f"Front view, from the lesion masks alone (all {pre['studies_positive']} positive studies): "
        f"{pre.get('targets_1_to_8', 0)} studies have 1 to 8 targets ({pre.get('targets_2_to_8', 0)} have 2 to 8), "
        f"{pre.get('targets_over_8', 0)} have more than 8 and {pre.get('targets_0', 0)} have none. "
        f"{counts.get('patients_split', 0)} patients enter the split.",
        "",
        table(["Pool", "Step", "Removed", "Left"], steps),
        "",
        "Targets per task (`tasks`, all splits): "
        + ", ".join(f"{k}: {v}" for k, v in lesions.items())
        + f". Tasks per study in train: {c['tasks']['train'].get('tasks_per_case', 0)}.",
        "",
        "## Baselines",
        "",
        "Pass rate of each fixed policy or script under the environment's scorer, from `scripts/autopet-lesion-points/baselines.py`. "
        "Blind fixed sets are learned on other patients (training and validation tasks for the test split, five patient folds "
        "for the whole dataset). The detectors run on the task images, with the atlas and settings chosen on the training "
        "split. `peaks` are the k hottest smoothed peaks, `threshold` thresholded regions with size rules, `_atlas` masks "
        "physiological sites learned on training tasks.",
        "",
        baselines.strip()
        if baselines
        else "Run `scripts/autopet-lesion-points/baselines.py` and rebuild the card with `--baselines`.",
        "",
        "No model has been run on these tasks.",
        "",
        "## Columns",
        "",
        table(
            ["Column", "Meaning"],
            [
                ["`task_id`", "first 12 hex digits of sha1(salt + source_id)"],
                ["`source_id`", "`<StudyInstanceUID>:<angle>`"],
                ["`group_id`, `patient_id`", "TCIA patient id (the split unit)"],
                ["`case_id`, `study_uid`", "the study (several angles of one study share it)"],
                ["`rank`", "seeded order within the split"],
                ["`question`", "the exact prompt"],
                ["`answer`", "the gold `Answer:` content: target centroids on the 0-1000 canvas"],
                ["`image`, `width`, `height`, `mm_per_px`", "the JPEG and its geometry"],
                ["`angle_deg`, `n_lesions`, `points`", "view, number of targets, gold points"],
                [
                    "`lesions`",
                    "per target: `centroid_px`, `runs` ([row, first col, last col]), `members`, `area_mm2`, `peak_suv`, `background_suv`",
                ],
                [
                    "`det_top1_*`, `det_top5_*`",
                    "detector flags per family and for any family (`det_top5_hit` false = `hard`)",
                ],
                ["`diagnosis`, `age`, `sex`", "from the TCIA clinical table (not in the prompt)"],
                [
                    "`pet_series_uid`, `seg_series_uid`, `pet_dicom_sha256`, `seg_dicom_sha256`, `pet_zip_sha256`, "
                    "`seg_zip_sha256`, `slices`, `suv_factor`",
                    "provenance",
                ],
            ],
        ),
        "",
        "## Build",
        "",
        "Built with `generators/autopet-lesion-points/build_dataset.py` in the residency-environments repository: the "
        "NBIA series list (PT and SEG part pinned by SHA-256), the clinical CSV (pinned), and one PET and one SEG series "
        "per study from TCIA's public NBIA API (`getImage`). SUV uses the DICOM weight, injected dose and half-life, "
        "decayed from injection to the series start. "
        f"DICOM sex matched the clinical table in {check['sex_matches']} of {check['studies']} studies used and age in "
        f"{check['age_matches']}. `build_report.json` lists the pinned inputs, the SHA-256 of every PET and SEG series, "
        "the counts, the split membership, the learned fixed sets, the atlas and the detector settings. "
        "`validate_dataset.py` rebuilds every key and image from the sources. The pin of a series is `pet_dicom_sha256` "
        "or `seg_dicom_sha256`: the SHA-256 of the sorted SHA-256 values of its DICOM files, which a fresh download "
        "reproduces. `pet_zip_sha256` and `seg_zip_sha256` hash the zip as the build downloaded it and only record "
        "that download: NBIA stamps the zip entries with the download time, so a new download has another zip hash "
        "and the same DICOM files.",
        "",
        "## Limitations",
        "",
        "- One reader drew the masks. Small or faint lesions the reader segmented may be hard to see on a projection; "
        "the visibility rule removes the faintest, but not all doubtful ones.",
        "- Head and neck lesions are lost to the defacing rule, so the dataset under-represents them.",
        "- A MIP hides lesions behind hotter structures; the visibility rule tests contrast against the local ring only.",
        "- Merging lesions within 6.5 mm into one target is a judgement call; lesions slightly farther apart still count "
        f"as two. In the `tasks` test split {c['tasks']['test']['multi_blob_targets']} of "
        f"{c['tasks']['test']['targets']} targets in {c['tasks']['test']['tasks_with_multi_blob_target']} of "
        f"{c['tasks']['test']['tasks']} tasks show two or more separate blobs in the image, a few millimetres apart; "
        f'the prompt\'s "within about 6 mm" covers them. In `tasks` train the count is '
        f"{c['tasks']['train']['multi_blob_targets']} of {c['tasks']['train']['targets']:,} targets.",
        "- The blind fixed-set floor is not exactly 0 for every possible policy: the build's cross-fitted sets pass 0 "
        "tasks of the kept test split, but a differently fitted blind set can still pass a few 1-target tasks. An "
        "independent medoid-style greedy policy, fitted on the train and validation front views, passed 2 of the 8 "
        "one-target `tasks` test tasks at pass@5 (2 of 30 overall, 0 of 26 in `hard`) and none at pass@1. Read the test "
        "floor for one-target tasks as non-zero.",
        "- Train views at other angles are not independent of the front view of the same study.",
        "",
        "## Licence and citation",
        "",
        "CC BY 4.0, as the source images. Data citation: Gatidis, S., Kuestner, T. (2022). A whole-body FDG-PET/CT "
        "dataset with manually annotated tumor lesions (FDG-PET-CT-Lesions) (Version 2) [dataset]. The Cancer Imaging "
        "Archive. "
        "https://doi.org/10.7937/gkr0-xv29. Gatidis S, Hepp T, Früh M, et al. A whole-body FDG-PET/CT dataset with "
        "manually annotated tumor lesions. Sci Data 9, 601 (2022). https://doi.org/10.1038/s41597-022-01718-3. Use is "
        "subject to the [TCIA data usage policy](https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/); "
        "do not attempt to re-identify patients.",
        "",
    ]
    return "\n".join(parts)
