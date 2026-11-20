# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy==2.5.5",
#     "pillow==13.0.0",
#     "pyarrow==26.0.1",
#     "scipy==1.18.1",
# ]
# ///
"""Recompute every covid-lesion-box baseline from the built dataset.

    uv run scripts/covid-lesion-box/baselines.py --dataset ~/covid-lesion-box/dataset \\
        --json ~/covid-lesion-box/baselines.json --markdown ~/covid-lesion-box/baselines.md

Policies, each scored with the environment's rule (IoU with the key box of at least 0.5):

- best fixed box (pass@1) and five fixed boxes (pass@5), chosen greedily on training key boxes from a 50-unit grid
  plus the training key boxes. On the test split they are fitted on the train and validation tasks; on the whole
  dataset they are cross-fitted over 10 folds of patients.
- the whole-lung box, each lung's box and either lung's box (pass@2), from a lung mask of the task image itself.
- the four cheap detectors that define the ``hard`` config at top-1 and top-5 and their union, re-run on the task
  image (the JPEG the model sees, shrunk back to the CT matrix), next to the flags the build stored from the HU slice.
  ``sweep`` is 18 settings of one blob detector; a row counts for it when any setting hits, and the single best
  setting (chosen on training rows like the fixed boxes) is reported as its own policy.
- a held-out detector that does not define ``hard``: a ground-glass band (-750 to -150 HU) inside a lung mask eroded
  by 4 px, on the task image at 500 x 500, components ranked by area (the shape of a detector an independent
  reviewer wrote to probe ``hard``).

Every rate comes with a 95% interval from a bootstrap over patients (``case_id``), since several tasks come from one
patient. Only the dataset is read; the scripts and the source data are not needed.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from scipy import ndimage as ndi

SPLITS = ("train", "validation", "test")
CONFIGS = ("tasks", "hard")
DETECTORS = ("blob", "dense", "outlier", "sweep")
SWEEP_BANDS_HU = (
    (-850.0, -250.0),
    (-800.0, -200.0),
    (-750.0, -150.0),
    (-700.0, -300.0),
    (-650.0, -200.0),
    (-600.0, -50.0),
)
SWEEP_EROSIONS_MM = (1.0, 3.0, 6.0)
THRESHOLD = 0.5
WINDOW = (-1350.0, 150.0)
FOLDS = 10
BOOTSTRAP = 2000
SEED = "covid-lesion-box-baselines"


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    width = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    height = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = width * height
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter)


def passes(boxes: list[list[float]], key: list[int]) -> bool:
    if not boxes:
        return False
    return bool((iou_matrix(np.array(boxes, np.float64), np.array([key], np.float64))[:, 0] >= THRESHOLD).any())


# --------------------------------------------------------------------------------------
# Fixed boxes
# --------------------------------------------------------------------------------------
def fit_fixed(train_keys: np.ndarray, k: int = 5) -> np.ndarray:
    ticks = range(0, 1001, 50)
    spans = [(a, b) for a in ticks for b in ticks if a < b]
    grid = np.array([(x0, y0, x1, y1) for x0, x1 in spans for y0, y1 in spans], np.float64)
    candidates = np.concatenate([grid, train_keys])
    cover = np.concatenate(
        [iou_matrix(candidates[s : s + 2048], train_keys) >= THRESHOLD for s in range(0, len(candidates), 2048)]
    )
    covered = np.zeros(len(train_keys), bool)
    chosen = []
    for _ in range(k):
        best = int(np.argmax(np.count_nonzero(cover & ~covered, axis=1)))
        chosen.append(candidates[best])
        covered |= cover[best]
    return np.array(chosen)


def fixed_outcomes(train: list[dict], test: list[dict]) -> tuple[list[bool], list[bool]]:
    boxes = fit_fixed(np.array([r["box_px"] for r in train], np.float64))
    hit = iou_matrix(boxes, np.array([r["box_px"] for r in test], np.float64)) >= THRESHOLD
    return hit[0].tolist(), hit.any(axis=0).tolist()


def cross_fitted(rows: list[dict]) -> tuple[list[bool], list[bool]]:
    patients = sorted({r["case_id"] for r in rows})
    random.Random(f"{SEED}:folds").shuffle(patients)
    fold_of = {p: i % FOLDS for i, p in enumerate(patients)}
    one, five = [False] * len(rows), [False] * len(rows)
    for fold in range(FOLDS):
        held = [i for i, r in enumerate(rows) if fold_of[r["case_id"]] == fold]
        if not held:
            continue
        train = [r for r in rows if fold_of[r["case_id"]] != fold]
        hit1, hit5 = fixed_outcomes(train, [rows[i] for i in held])
        for i, a, b in zip(held, hit1, hit5):
            one[i], five[i] = a, b
    return one, five


# --------------------------------------------------------------------------------------
# Lung boxes and detectors on the task image
# --------------------------------------------------------------------------------------
def element(radius: float) -> np.ndarray:
    reach = int(radius)
    grid = np.arange(-reach, reach + 1)
    return grid[:, None] ** 2 + grid[None, :] ** 2 <= radius**2


def components_by_area(mask: np.ndarray, min_px: float, structure=None) -> list[list[int]]:
    labels, count = ndi.label(mask, structure=structure)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    ranked = sorted((lab for lab in range(1, count + 1) if sizes[lab] >= min_px), key=lambda lab: (-sizes[lab], lab))
    objects = ndi.find_objects(labels)
    return [
        [objects[lab - 1][1].start, objects[lab - 1][0].start, objects[lab - 1][1].stop, objects[lab - 1][0].stop]
        for lab in ranked[:5]
    ]


def lung_mask(hu: np.ndarray, px: float) -> list[np.ndarray]:
    """Air below -400 HU inside the body; the two largest components of at least 500 mm^2, closed (10 mm) and filled."""
    square = np.ones((3, 3), bool)
    labels, count = ndi.label(hu > -500, structure=square)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    body = ndi.binary_fill_holes(labels == 1 + int(np.argmax(sizes[1:])))
    labels, count = ndi.label((hu < -400) & body, structure=square)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    parts = []
    for lab in sorted(range(1, count + 1), key=lambda lab: (-sizes[lab], lab))[:2]:
        if sizes[lab] * px * px < 500:
            continue
        pad = int(math.ceil(10 / px)) + 2
        grown = ndi.distance_transform_edt(~np.pad(labels == lab, pad)) * px <= 10
        closed = (ndi.distance_transform_edt(grown) * px > 10)[pad:-pad, pad:-pad]
        parts.append(ndi.binary_fill_holes(closed))
    return sorted(parts, key=lambda part: np.argwhere(part)[:, 1].mean())


def edges(mask: np.ndarray) -> list[int]:
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    return [int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1]


def image_policies(job: tuple[str, bytes, float, list[int]]) -> tuple[str, dict]:
    """Lung boxes and detector boxes from one task image, shrunk back to its CT matrix, in canvas units."""
    task_id, data, px, matrix = job
    gray = Image.open(io.BytesIO(data)).convert("L").resize(tuple(matrix), Image.Resampling.BILINEAR)
    hu = WINDOW[0] + np.asarray(gray, np.float64) / 255.0 * (WINDOW[1] - WINDOW[0])
    scale = (1000 / matrix[0], 1000 / matrix[1])

    def canvas(box: list[int]) -> list[float]:
        return [box[0] * scale[0], box[1] * scale[1], box[2] * scale[0], box[3] * scale[1]]

    parts = lung_mask(hu, px)
    lung = np.logical_or.reduce(parts) if parts else np.zeros(hu.shape, bool)
    out: dict = {"lung": [], "right_lung": [], "left_lung": []}
    if parts:
        whole = np.logical_or.reduce(parts)
        if len(parts) == 1:
            cut = int(round(np.argwhere(parts[0])[:, 1].mean()))
            right, left = parts[0].copy(), parts[0].copy()
            right[:, cut:], left[:, :cut] = False, False
            parts = [right, left]
        out["lung"] = [canvas(edges(whole))]
        out["right_lung"] = [canvas(edges(parts[0]))] if parts[0].any() else []
        out["left_lung"] = [canvas(edges(parts[1]))] if parts[1].any() else []

    labels, count = ndi.label(hu < -400)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    rim = set(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]).tolist())
    keep = np.isin(labels, [lab for lab in range(1, count + 1) if lab not in rim and sizes[lab] >= 1500])
    blob = []
    if keep.any():
        scout = ndi.binary_fill_holes(ndi.binary_closing(keep, structure=element(9)))
        if scout.sum() >= 5000:
            smooth = ndi.gaussian_filter(hu, 1.0)
            core = ndi.binary_erosion(scout, structure=element(6))
            blob = components_by_area(
                ndi.binary_opening(core & (smooth > -700) & (smooth < -100), structure=element(2)), 40
            )
    dense, outlier = [], []
    if lung.sum() * px * px >= 2000:
        square = np.ones((3, 3), bool)
        smooth = ndi.gaussian_filter(hu, 1.0 / px)
        core = ndi.binary_erosion(lung, structure=element(2.0 / px))
        band = ndi.binary_opening(core & (smooth > -500) & (smooth < 100), structure=element(1.5 / px))
        dense = components_by_area(band, 30.0 / (px * px), square)
        smooth = ndi.gaussian_filter(hu, 2.0 / px)
        core = ndi.binary_erosion(lung, structure=element(3.0 / px))
        band = ndi.binary_opening(core & (smooth > np.median(hu[lung]) + 200), structure=element(1.5 / px))
        outlier = components_by_area(band, 30.0 / (px * px), square)
    settings = [[] for _ in SWEEP_EROSIONS_MM for _ in SWEEP_BANDS_HU]
    if lung.sum() * px * px >= 2000:
        square = np.ones((3, 3), bool)
        smooth = ndi.gaussian_filter(hu, 1.0 / px)
        settings = []
        for erosion in SWEEP_EROSIONS_MM:
            core = ndi.binary_erosion(lung, structure=element(erosion / px))
            for low, high in SWEEP_BANDS_HU:
                band = ndi.binary_opening(core & (smooth > low) & (smooth < high), structure=element(1.5 / px))
                settings.append([canvas(b) for b in components_by_area(band, 20.0 / (px * px), square)])
    out |= {
        "blob": [canvas(b) for b in blob],
        "dense": [canvas(b) for b in dense],
        "outlier": [canvas(b) for b in outlier],
        "sweep": settings,
        "held_out": held_out_detector(data),
    }
    return task_id, out


def held_out_detector(data: bytes) -> list[list[float]]:
    """Ground-glass band on the task image at 500 x 500: -750 to -150 HU inside the two largest air regions (below
    -400 HU, off the image border, over 500 px; each closed 8 times and filled) eroded 4 times, opened twice;
    components of at least 40 px, largest first. Boxes in canvas units."""
    small = Image.open(io.BytesIO(data)).convert("L").resize((500, 500), Image.Resampling.BILINEAR)
    hu = WINDOW[0] + np.asarray(small, np.float64) / 255.0 * (WINDOW[1] - WINDOW[0])
    labels, count = ndi.label(hu < -400)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    rim = set(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]).tolist())
    regions = sorted(
        (lab for lab in range(1, count + 1) if lab not in rim and sizes[lab] > 500), key=lambda lab: -sizes[lab]
    )
    lung = np.zeros(hu.shape, bool)
    for lab in regions[:2]:
        lung |= ndi.binary_fill_holes(ndi.binary_closing(labels == lab, iterations=8))
    band = (hu > -750) & (hu < -150) & ndi.binary_erosion(lung, iterations=4)
    return [[2.0 * v for v in box] for box in components_by_area(ndi.binary_opening(band, iterations=2), 40)]


def best_setting(rows: list[dict], found: dict) -> int:
    """The sweep setting that boxes the most of ``rows`` within its top 5 (ties: the first)."""
    hits = [
        sum(passes(found[r["task_id"]]["sweep"][i], r["box_px"]) for r in rows)
        for i in range(len(SWEEP_BANDS_HU) * len(SWEEP_EROSIONS_MM))
    ]
    return int(np.argmax(hits))


def setting_outcomes(train: list[dict], test: list[dict], found: dict) -> tuple[list[bool], list[bool]]:
    i = best_setting(train, found)
    one = [passes(found[r["task_id"]]["sweep"][i][:1], r["box_px"]) for r in test]
    five = [passes(found[r["task_id"]]["sweep"][i], r["box_px"]) for r in test]
    return one, five


def cross_fitted_setting(rows: list[dict], found: dict) -> tuple[list[bool], list[bool]]:
    patients = sorted({r["case_id"] for r in rows})
    random.Random(f"{SEED}:folds").shuffle(patients)
    fold_of = {p: i % FOLDS for i, p in enumerate(patients)}
    one, five = [False] * len(rows), [False] * len(rows)
    for fold in range(FOLDS):
        held = [i for i, r in enumerate(rows) if fold_of[r["case_id"]] == fold]
        if not held:
            continue
        train = [r for r in rows if fold_of[r["case_id"]] != fold]
        hit1, hit5 = setting_outcomes(train, [rows[i] for i in held], found)
        for i, a, b in zip(held, hit1, hit5):
            one[i], five[i] = a, b
    return one, five


# --------------------------------------------------------------------------------------
# Rates with patient-clustered intervals
# --------------------------------------------------------------------------------------
def rate(outcomes: list[bool], patients: list[str]) -> dict:
    hits = np.array(outcomes, float)
    groups = sorted(set(patients))
    index = {p: i for i, p in enumerate(groups)}
    by = np.array([index[p] for p in patients])
    hit_sum = np.bincount(by, weights=hits, minlength=len(groups))
    count = np.bincount(by, minlength=len(groups)).astype(float)
    rng = np.random.default_rng(int.from_bytes(SEED.encode()[:8], "little"))
    draws = rng.integers(0, len(groups), size=(BOOTSTRAP, len(groups)))
    boot = hit_sum[draws].sum(axis=1) / count[draws].sum(axis=1)
    low, high = np.quantile(boot, [0.025, 0.975])
    return {
        "passed": int(hits.sum()),
        "total": len(hits),
        "rate": float(hits.mean()),
        "ci95": [float(low), float(high)],
    }


def cell(result: dict) -> str:
    return f"{100 * result['rate']:.1f}% ({result['passed']}/{result['total']}; {100 * result['ci95'][0]:.1f} to {100 * result['ci95'][1]:.1f})"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--json", required=True, help="Where to write the results (the dataset card reads this).")
    parser.add_argument("--markdown", required=True, help="Where to write a readable table.")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    root = Path(args.dataset).expanduser()
    data = {
        (config, split): [
            row
            for path in sorted((root / config).glob(f"{split}-*.parquet"))
            for row in pq.read_table(path).to_pylist()
        ]
        for config in CONFIGS
        for split in SPLITS
    }
    tasks = [r for split in SPLITS for r in data[("tasks", split)]]
    shapes = json.loads((root / "build_report.json").read_text())["source"]["checks"]["in_plane_shape"]
    assert len(shapes) == 1, shapes
    matrix = [int(v) for v in next(iter(shapes)).split("x")]
    jobs = [(r["task_id"], r["image"]["bytes"], r["pixel_spacing_mm"][0], matrix) for r in tasks]
    with ProcessPoolExecutor(args.workers) as pool:
        found = dict(pool.map(image_policies, jobs, chunksize=8))

    policies: dict[str, dict[str, bool]] = {}
    for name, pick in (
        ("whole-lung box", lambda f: f["lung"]),
        ("right lung's box", lambda f: f["right_lung"]),
        ("left lung's box", lambda f: f["left_lung"]),
        ("either lung's box", lambda f: f["right_lung"] + f["left_lung"]),
    ):
        policies[name] = {r["task_id"]: passes(pick(found[r["task_id"]]), r["box_px"]) for r in tasks}

    def detector_passes(f: dict, name: str, k: int, key: list[int]) -> bool:
        if name == "sweep":
            return any(passes(boxes[:k], key) for boxes in f["sweep"])
        return passes(f[name][:k], key)

    for name in DETECTORS:
        for k in (1, 5):
            policies[f"{name} detector, top-{k}, task image"] = {
                r["task_id"]: detector_passes(found[r["task_id"]], name, k, r["box_px"]) for r in tasks
            }
            policies[f"{name} detector, top-{k}, stored flag"] = {
                r["task_id"]: 1 <= r[f"det_rank_{name}"] <= k for r in tasks
            }
    for k in (1, 5):
        policies[f"any detector, top-{k}, task image"] = {
            r["task_id"]: any(detector_passes(found[r["task_id"]], name, k, r["box_px"]) for name in DETECTORS)
            for r in tasks
        }
        policies[f"any detector, top-{k}, stored flag"] = {r["task_id"]: bool(r[f"det_top{k}_hit"]) for r in tasks}
        policies[f"held-out ground-glass detector, top-{k}, task image"] = {
            r["task_id"]: passes(found[r["task_id"]]["held_out"][:k], r["box_px"]) for r in tasks
        }

    columns = ["tasks, test", "tasks, all", "hard, test", "hard, all"]
    rows_out = []
    order = [("best fixed box (held out)", 1), ("five fixed boxes (held out)", 5)]
    order += [
        (name, 2 if name.startswith("either") else 1)
        for name in ("whole-lung box", "right lung's box", "left lung's box", "either lung's box")
    ]
    order += [
        (f"{name} detector, top-{k}, {where}", f"{k} per setting" if name == "sweep" else k)
        for name in DETECTORS
        for k in (1, 5)
        for where in ("task image", "stored flag")
    ]
    order += [("best single sweep setting (held out), top-1, task image", 1)]
    order += [("best single sweep setting (held out), top-5, task image", 5)]
    order += [
        (f"any detector, top-{k}, {where}", f"{k} per detector")
        for k in (1, 5)
        for where in ("task image", "stored flag")
    ]
    order += [(f"held-out ground-glass detector, top-{k}, task image", k) for k in (1, 5)]
    results: dict[str, dict] = {}
    for config in CONFIGS:
        test = data[(config, "test")]
        everything = [r for split in SPLITS for r in data[(config, split)]]
        held_in = [r for split in ("train", "validation") for r in data[(config, split)]]
        fixed_test = fixed_outcomes(held_in, test)
        fixed_all = cross_fitted(everything)
        setting_test = setting_outcomes(held_in, test, found)
        setting_all = cross_fitted_setting(everything, found)
        for scope, part in (("test", test), ("all", everything)):
            patients = [r["case_id"] for r in part]
            outcome = fixed_test if scope == "test" else fixed_all
            setting = setting_test if scope == "test" else setting_all
            results[f"{config}, {scope}"] = {
                "best fixed box (held out)": rate(outcome[0], patients),
                "five fixed boxes (held out)": rate(outcome[1], patients),
                "best single sweep setting (held out), top-1, task image": rate(setting[0], patients),
                "best single sweep setting (held out), top-5, task image": rate(setting[1], patients),
            } | {name: rate([policies[name][r["task_id"]] for r in part], patients) for name in policies}
    for name, k in order:
        rows_out.append(
            {
                "policy": name,
                "k": k,
                "cells": {c: cell(results[c][name]) for c in columns},
                "values": {c: results[c][name] for c in columns},
            }
        )

    intro = (
        "Pass rates of policies that never read the image (fixed boxes) or read it with a few lines of code, scored with "
        "the environment's rule (IoU at least 0.5). Cells: rate (passed/total; 95% interval from a bootstrap over "
        "patients). `attempts` is the number of boxes a policy may try (pass@k); a union of detectors or settings may "
        "try that many boxes from each, so it is an upper bound on any one of them. Recomputed from this dataset by "
        "`scripts/covid-lesion-box/baselines.py`."
    )
    notes = (
        "Fixed boxes on the test split are fitted on the train and validation tasks of the same config; on the whole "
        "dataset they are cross-fitted over 10 folds of patients. Their candidates are a 50-unit grid plus the training "
        "key boxes. The build drops every slice that a box of these kinds passes, so the fixed-box and lung-box rows "
        'show what a refit finds after that filter. "task image" re-runs the lung mask and the detectors on the JPEG '
        'the model sees, shrunk back to the CT matrix; "stored flag" is what the build computed from the HU slice and '
        "stored in `det_rank_*`. The `hard` config holds the rows whose stored top-5 flag is false, so every stored-flag "
        "row is 0 on `hard`; the task-image rows show how much of that survives re-running the detectors on the JPEG. "
        "The `sweep` rows count a task when any of the 18 settings hits; the best single setting is chosen on the train "
        "and validation tasks (test columns) or cross-fitted over 10 folds of patients (all columns), like the fixed "
        "boxes. The held-out ground-glass detector played no part in building `hard`: it shows what a detector outside "
        "the four finds there. No language model has been run on these tasks."
    )
    out = {"intro": intro, "columns": columns, "rows": rows_out, "notes": notes, "results": results}
    Path(args.json).expanduser().write_text(json.dumps(out, indent=1))
    table = [["policy", "attempts", *columns]] + [
        [r["policy"], str(r["k"]), *(r["cells"][c] for c in columns)] for r in rows_out
    ]
    widths = [max(len(row[i]) for row in table) for i in range(len(table[0]))]
    aligned = ["| " + " | ".join(cell.ljust(w) for cell, w in zip(row, widths)) + " |" for row in table]
    aligned.insert(1, "| " + " | ".join("-" * w for w in widths) + " |")
    lines = ["# covid-lesion-box baselines", "", intro, "", *aligned, "", notes, ""]
    Path(args.markdown).expanduser().write_text("\n".join(lines))
    for r in rows_out:
        print(f"{r['policy']:45s} " + " | ".join(f"{100 * r['values'][c]['rate']:5.1f}%" for c in columns))


if __name__ == "__main__":
    main()
