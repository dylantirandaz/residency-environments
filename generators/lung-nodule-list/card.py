"""The dataset card of a ``lung-nodule-list`` build, rendered from its ``build_report.json``."""

from __future__ import annotations

SPLITS = ("train", "validation", "test")
SOURCES = ("NLST501", "LIDC-IDRI")

HEADER = """---
license: other
license_name: cc-by-4.0-and-cc-by-3.0
license_details: NLST images and NLST501 reads CC BY 4.0; LIDC-IDRI images and reads CC BY 3.0
language:
- en
pretty_name: lung-nodule-list
task_categories:
- object-detection
tags:
- medical
- radiology
- chest-ct
- lung-nodule
- nlst
- lidc-idri
- verifiers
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

REASONS = {
    "missing_slices_filled_by_copies": "NLST501 corrected the series by copying slices into a gap",
    "not_four_readers": "not read by exactly four readers",
    "several_read_files": "more than one LIDC XML read file",
    "not_in_idc": "series not in the IDC index",
    "prone_or_decubitus": "patient position other than supine (DICOM PatientPosition)",
    "prone_or_oblique_orientation": "image orientation other than standard axial supine (prone or tilted)",
    "irregular_spacing": "missing or irregular slices (a gap more than 0.05 mm off the median)",
    "duplicate_positions": "two slices at one position",
    "slice_spacing_over_3mm": "slice spacing over 3 mm",
    "compressed_pixels": "compressed pixel data",
    "varying_slice_grid": "slices of different size or pixel spacing",
    "non_square_pixels": "non-square pixels",
    "shifted_slices": "slice origins shifted in plane",
    "xml_names_missing_slice": "a read names a slice the series does not have",
    "mark_outside_volume": "a mark outside the volume",
    "no_target": "no cluster of 4 readers, 4-30 mm, not rated calcified by a majority",
    "no_target_after_density_rule": "every candidate target calcified by the density rule",
    "contrast_agent_in_dicom": "IV contrast (DICOM ContrastBolusAgent names an IV agent)",
    "fixed_point": "a fixed point learned on other patients (5 folds) alone passes",
    "guessable": "the volume centre or the lung centroid alone passes",
    "more_than_30_targets": "more than 30 targets",
    "no_lung_mask": "the lung mask is empty",
    "target_outside_crop": "a target outside the lung crop (the lung mask missed part of the lung)",
}


def table(header: list[str], rows: list[list]) -> str:
    cells = [header] + [[f"{c:,}" if isinstance(c, int) else str(c) for c in row] for row in rows]
    widths = [max(len(r[i]) for r in cells) for i in range(len(header))]

    def line(row):
        return "| " + " | ".join(c.ljust(w) for c, w in zip(row, widths)) + " |"

    return "\n".join([line(cells[0]), line(["-" * w for w in widths])] + [line(r) for r in cells[1:]])


def render(report: dict) -> str:
    c, s, plan, configs = report["counts"], report["settings"], report["plan"], report["configs"]
    steps = []
    for source in SOURCES:
        for key in sorted(k for k in c if k.startswith(f"{source}_excluded_") or k.startswith(f"{source}_built_")):
            reason = key.split("_excluded_", 1)[1]
            steps.append([source, REASONS.get(reason, reason.replace("_", " ")), c[key]])
    clusters = [
        [source, c.get(f"{source}_clusters", 0), c.get(f"{source}_clusters_4of4", 0),
         c.get(f"{source}_clusters_4of4_outside_4_30mm", 0), c.get(f"{source}_clusters_4of4_rated_calcified", 0)]
        for source in SOURCES
    ]  # fmt: skip
    plan_rows = [
        [key.split("/")[0], key.split("/")[1], v["scans"], v["patients"], v["target_candidates"]]
        for key, v in plan.items()
    ]
    config_rows = []
    for config in ("tasks", "hard"):
        for split in SPLITS + ("all",):
            d = configs[config][split]
            config_rows.append(
                [f"`{config}`", split, d["tasks"], d.get("patients", 0), d.get("targets", 0),
                 ", ".join(f"{k} {v}" for k, v in d.get("by_source", {}).items()),
                 f"{100 * d['det_pass_share']:.0f}%" if d["tasks"] else "-"]
            )  # fmt: skip
    partial = (
        "\n**This is a partial build** "
        f"(split {report['selection']['split'] or 'all'}, at most {report['selection']['limit']} scans per source). "
        "Do not publish it.\n"
        if report["partial"]
        else ""
    )
    return f"""{HEADER}
# lung-nodule-list
{partial}
Each task is one low-dose screening chest CT volume. The model lists every pulmonary nodule that all four
radiologists marked, that measures {s["diameter_mm"][0]:g} to {s["diameter_mm"][1]:g} mm (the median of their
diameters) and that is not calcified, as `[z, y, x]` voxel positions. The reward is 1 only when every such nodule is
matched one-to-one by a point within `max({s["radius"]["min_mm"]:g} mm, {s["radius"]["factor"]:g} x diameter)` of
the readers' mean centre and every other point lies in a don't-care zone; otherwise 0.

- `tasks` (default): every scan that passes the rules below.
- `hard`: the scans on which no cheap 3D blob detector (Laplacian of Gaussian or Hessian dot filter, first k
  candidates for k in {", ".join(str(k) for k in s["detector"]["k"])}) passes. Same splits.

The volumes are `volumes/<task_id>.npz` files beside the parquet tables: `hu` (int16 HU, axis order z, y, x, z from
the feet toward the head), `spacing_mm` and `offset` (the crop's first voxel in the original series). The rows hold
the question, the answer, the targets and the don't-care zones.

{table(["Config", "Split", "Tasks", "Patients", "Targets", "By source", "Detector passes"], config_rows)}

## Sources and licences

| Part | Source | Licence |
| --- | --- | --- |
| NLST CT images | National Lung Screening Trial, TCIA, served by the Imaging Data Commons bucket | CC BY 4.0 |
| NLST501 reads | LIDC-annot-NLST501, TCIA (tables pinned by SHA-256) | CC BY 4.0 |
| LIDC-IDRI CT images and XML reads | LIDC-IDRI, TCIA (XML zip pinned by SHA-256), images from IDC | CC BY 3.0 |

Rows carry their own licence in the `licence` column. Changes made: DICOM converted to HU (rescale slope and
intercept, rounded, clipped to {s["hu_range"][0]} to {s["hu_range"][1]}), slices sorted feet to head, cropped to the
bounding box of a simple lung mask plus {s["crop_margin_mm"]:g} mm. Reader marks were reduced to centres and
diameters; no read was altered.

## How the key is made

- **Reads.** NLST501: every scan was read by exactly 4 of 20 board-certified radiologists, independently and blinded
  to clinical data, with no consensus or unblinded phase. TL (4-30 mm nodule) and Mass rows are nodule marks; NTL rows
  are don't-care marks. LIDC-IDRI: series with one XML read file of exactly four reading sessions. The final reads were
  made after each reader saw the others' blinded marks, so four-reader agreement is not fully independent there. The
  `gold_protocol` column says which applies.
- **Clusters.** Nodule marks of different readers join when their centres lie within `max({s["link"]["min_mm"]:g} mm,
  {s["link"]["factor"]:g} x larger diameter)`, complete linkage, one mark per reader.
- **Targets.** Clusters of all 4 readers, median diameter 4-30 mm, not calcified. Calcified means a strict majority
  of the readers who rated calcification said calcified (LIDC rating 1-5; NLST501 anything but Absent, rated only for
  each reader's 6 most suspicious lesions), or the density rule: the mean HU of the 3 x 3 x 3 block around the
  brightest voxel within half the diameter of the centre exceeds {s["calcified_hu"]:g} HU.
- **Don't-care zones** (radius `max(8 mm, 0.75 x diameter)`): every other cluster, every reader mark not in a target
  (LIDC small-nodule and non-nodule points, NLST501 NTL findings, marks under 4 mm), and every calcified focus:
  a connected component of voxels above {s["calcified_hu"]:g} HU inside the lung mask with an equivalent sphere
  diameter of {s["focus_min_diameter_mm"]:g} mm or more.
- **Split by patient.** Within each source, 20% of patients to test and 10% to validation by salted hash.

Clusters before the target rules:

{table(["Source", "Clusters", "All 4 readers", "4/4 outside 4-30 mm", "4/4 rated calcified (in range)"], clusters)}

Scans dropped, by first failing rule:

{table(["Source", "Rule", "Scans"], steps)}

Planned scans before the volume rules (density rule, crop, blind guesses):

{table(["Source", "Split", "Scans", "Patients", "Candidate targets"], plan_rows)}

## The prompt

```text
{s["question"]}
```

## Use

```python
from datasets import load_dataset
from huggingface_hub import hf_hub_download

test = load_dataset("__REPO_ID__", "tasks", split="test")
volume = hf_hub_download("__REPO_ID__", test[0]["volume_file"], repo_type="dataset")
```

`build_report.json` holds every count, the pinned inputs, the excluded scans with reasons, the targets that the
density rule turned into don't-care zones, the patients of every split and the library versions.
"""
