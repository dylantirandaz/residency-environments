# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "nibabel==5.5.0",
#     "numpy==2.5.5",
#     "pillow==13.0.0",
#     "pyarrow==26.0.1",
#     "scipy==1.18.1",
# ]
# ///
"""Validate a built ``covid-lesion-box`` dataset against the COVID-19-20 source data.

Independent of the builder's code. From the raw mask files (pinned by SHA-256, kept by the build under
``<work-dir>/download/seg``) it reorients every mask with its own reading of the affine, recomputes every row's
lesion components, key boxes, areas and ratios, and re-runs the whole slice selection of each volume: the key rules,
the lung-mask leak rule on the staged HU slices, the guess filter (the recorded cross-fitted fixed boxes are checked
to be greedy-optimal on their training folds) and the 15 mm spacing, so a slice that should be a task and is missing
fails as well as one that should not be there. It recomputes the detector ranks that define the ``hard`` config,
checks every JPEG (baseline, no metadata, quality 95, pixels equal to an independent render of the staged slice),
the splits, ranks, ids and report counts, and runs the environment's scorer on every gold answer and on near misses.
``--spot-check N`` re-downloads N CT volumes, verifies their SHA-256 and compares every staged slice of them with the
source, so the cache itself cannot be wrong.

    uv run generators/covid-lesion-box/validate_dataset.py --work-dir ~/covid-lesion-box

Exits non-zero if any check fails, after printing every problem.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import math
import random
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from scipy import ndimage as ndi

MIRROR = "MedOtter/COVID-19-20"
MIRROR_REVISION = "e6ce5e1c01f59b29843e6a969655a42d33a52729"
MANIFEST_SHA256 = "24877c7b501476a324417e1c240c80eb41a5d78a62dad438f40a5912b33165d6"
RESOLVE = "https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}"
SPLITS = ("train", "validation", "test")
CONFIGS = ("tasks", "hard")
DETECTORS = ("blob", "dense", "outlier", "sweep")
SWEEP_BANDS_HU = [
    [-850.0, -250.0],
    [-800.0, -200.0],
    [-750.0, -150.0],
    [-700.0, -300.0],
    [-650.0, -200.0],
    [-600.0, -50.0],
]
SWEEP_EROSIONS_MM = [1.0, 3.0, 6.0]
SALT = "covid-lesion-box-v1"
QUESTION = (
    "This is one axial slice of a chest CT shown in a lung window, from a patient with COVID-19. "
    "Draw a box around the largest COVID-19 lung lesion on this slice. "
    "End your reply with a line of the form Answer: x0, y0, x1, y1 giving the top-left and bottom-right corners, "
    "with values from 0 to 1000 across the image width and height."
)
EXPECTED_SETTINGS = {
    "opening": [3, 3],
    "connectivity": 8,
    "agreement_connectivity": 4,
    "min_component_px": 30,
    "min_lesion_mm2": 300.0,
    "max_second_ratio": 0.5,
    "body_hu": -500.0,
    "lung_air_hu": -400.0,
    "lung_min_mm2": 500.0,
    "lung_closing_mm": 10.0,
    "leak_margin_mm": 30.0,
    "min_near_lung_share": 0.9,
    "min_spacing_mm": 15.0,
    "window_hu": [-1350.0, 150.0],
    "canvas": 1000,
    "jpeg_quality": 95,
    "folds": 10,
    "fixed_boxes": 5,
    "fixed_grid_step": 50,
    "top_k": 5,
    "detectors": list(DETECTORS),
    "sweep_bands_hu": SWEEP_BANDS_HU,
    "sweep_erosions_mm": SWEEP_EROSIONS_MM,
    "ring_mm": 3.0,
    "tissue_hu": -300.0,
    "salt": SALT,
    "question": QUESTION,
}
"""The rules of the spec (and the documented leak-rule margin) the dataset must have been built with."""
SPLIT_SHARES = {"test": 0.25, "validation": 0.10}
MAD_MAX = 2.0
"""Largest mean absolute difference (gray levels) between a stored JPEG and an independent render of its slice;
quality 95 costs well under one level, a neighbouring slice or a flip costs far more."""
BLIND_MAX = {1: 0.03, 5: 0.08}
"""Largest share of test tasks that fixed boxes fitted on the train tasks may pass at pass@1 and pass@5. Before the
filter one fixed box passed 3 to 7% of slices in the design study, and the filter drops every cross-fitted pass."""


def load_scoring():
    """``environments/covid-lesion-box/covid_lesion_box/scoring.py``, which imports only the standard library."""
    path = Path(__file__).resolve().parents[2] / "environments" / "covid-lesion-box" / "covid_lesion_box" / "scoring.py"
    spec = importlib.util.spec_from_file_location("covid_lesion_box_scoring", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["covid_lesion_box_scoring"] = module
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------------------
# Independent geometry: orientation from the affine, components, boxes
# --------------------------------------------------------------------------------------
def view_steps(affine: np.ndarray) -> tuple[int, int]:
    """Array steps that show axis 0 from the patient's right to left and axis 1 from anterior to posterior.

    In nibabel's RAS+ world a negative ``affine[0, 0]`` means axis 0 already runs toward the patient's left and a
    negative ``affine[1, 1]`` that axis 1 runs toward posterior; otherwise the axis is reversed.
    """
    rotation = affine[:3, :3]
    assert all(np.argmax(np.abs(rotation[:, i])) == i for i in range(3)), "oblique or permuted volume"
    return (1 if affine[0, 0] < 0 else -1), (1 if affine[1, 1] < 0 else -1)


def raw_slice(volume: np.ndarray, affine: np.ndarray, index: int) -> np.ndarray:
    """Slice ``index`` of the file's third axis as (rows anterior to posterior, columns patient right to left)."""
    sx, sy = view_steps(affine)
    return volume[::sx, ::sy, index].T


def components(smoothed: np.ndarray, eight: bool) -> tuple[np.ndarray, list[int], np.ndarray]:
    """8- or 4-connected components of at least 30 px, largest first."""
    labels, count = ndi.label(smoothed, structure=np.ones((3, 3), bool) if eight else None)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    ranked = sorted((label for label in range(1, count + 1) if sizes[label] >= 30), key=lambda lab: (-sizes[lab], lab))
    return labels, ranked, sizes


def edges(mask: np.ndarray) -> list[int]:
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    return [int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1]


def to_canvas(box: list[int], width: int, height: int) -> list[int]:
    """Outward rounding to whole canvas units, in integer arithmetic."""
    x0, y0, x1, y1 = box
    return [(x0 * 1000) // width, (y0 * 1000) // height, -((-x1 * 1000) // width), -((-y1 * 1000) // height)]


def box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def lungs(hu: np.ndarray, spacing: list[float]) -> list[np.ndarray]:
    """Air below -400 HU inside the body (largest region above -500 HU, filled); the two largest components of at
    least 500 mm^2, each closed with a 10 mm disk and filled; patient's right lung first."""
    square = np.ones((3, 3), bool)
    sampling = (spacing[1], spacing[0])
    labels, count = ndi.label(hu > -500, structure=square)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    body = ndi.binary_fill_holes(labels == 1 + int(np.argmax(sizes[1:])))
    labels, count = ndi.label((hu < -400) & body, structure=square)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    ranked = sorted(range(1, count + 1), key=lambda lab: (-sizes[lab], lab))[:2]
    parts = []
    for label in ranked:
        if sizes[label] * spacing[0] * spacing[1] < 500:
            continue
        margin = int(math.ceil(10 / min(sampling))) + 2
        padded = np.pad(labels == label, margin)
        dilated = ndi.distance_transform_edt(~padded, sampling=sampling) <= 10
        closed = ndi.distance_transform_edt(dilated, sampling=sampling) > 10
        parts.append(ndi.binary_fill_holes(closed[margin:-margin, margin:-margin]))
    parts.sort(key=lambda part: np.argwhere(part)[:, 1].mean())
    return parts


def lung_guess_boxes(parts: list[np.ndarray]) -> list[list[float]]:
    """Canvas boxes of the whole lung mask and of each lung (one part is split at its centroid column)."""
    if not parts:
        return []
    height, width = parts[0].shape
    whole = parts[0] | parts[1] if len(parts) == 2 else parts[0]
    if len(parts) == 1:
        cut = int(round(np.argwhere(parts[0])[:, 1].mean()))
        right = parts[0].copy()
        right[:, cut:] = False
        left = parts[0].copy()
        left[:, :cut] = False
        parts = [right, left]
    boxes = [edges(m) for m in (whole, *parts) if m.any()]
    return [[x0 * 1000 / width, y0 * 1000 / height, x1 * 1000 / width, y1 * 1000 / height] for x0, y0, x1, y1 in boxes]


# --------------------------------------------------------------------------------------
# Independent detectors (as the dataset card describes them)
# --------------------------------------------------------------------------------------
def round_element(radius: float) -> np.ndarray:
    reach = int(radius)
    grid = np.arange(-reach, reach + 1)
    return grid[:, None] ** 2 + grid[None, :] ** 2 <= radius**2


def ranked_boxes(mask: np.ndarray, min_px: float, structure=None) -> list[list[int]]:
    labels, count = ndi.label(mask, structure=structure)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    ranked = sorted((lab for lab in range(1, count + 1) if sizes[lab] >= min_px), key=lambda lab: (-sizes[lab], lab))
    return [edges(labels == lab) for lab in ranked[:5]]


def detector_boxes(hu: np.ndarray, spacing: list[float], parts: list[np.ndarray]) -> dict[str, list[list[int]]]:
    view = np.clip(hu.astype(np.float64), -1350.0, 150.0)
    px = spacing[0]
    found = {name: [] for name in DETECTORS}
    labels, count = ndi.label(view < -400)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    rim = set(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]).tolist())
    keep = np.isin(labels, [lab for lab in range(1, count + 1) if lab not in rim and sizes[lab] >= 1500])
    if keep.any():
        scout = ndi.binary_fill_holes(ndi.binary_closing(keep, structure=round_element(9)))
        if scout.sum() >= 5000:
            smooth = ndi.gaussian_filter(view, 1.0)
            core = ndi.binary_erosion(scout, structure=round_element(6))
            band = ndi.binary_opening(core & (smooth > -700) & (smooth < -100), structure=round_element(2))
            found["blob"] = ranked_boxes(band, 40)
    lung = np.zeros(hu.shape, bool)
    for part in parts:
        lung |= part
    if lung.sum() * px * px >= 2000:
        square = np.ones((3, 3), bool)
        smooth = ndi.gaussian_filter(view, 1.0 / px)
        core = ndi.binary_erosion(lung, structure=round_element(2.0 / px))
        band = ndi.binary_opening(core & (smooth > -500) & (smooth < 100), structure=round_element(1.5 / px))
        found["dense"] = ranked_boxes(band, 30.0 / (px * px), square)
        smooth = ndi.gaussian_filter(view, 2.0 / px)
        core = ndi.binary_erosion(lung, structure=round_element(3.0 / px))
        band = ndi.binary_opening(core & (smooth > np.median(view[lung]) + 200), structure=round_element(1.5 / px))
        found["outlier"] = ranked_boxes(band, 30.0 / (px * px), square)
    # sweep: one list of boxes per (erosion, band) setting; its rank is the best over the settings
    found["sweep"] = [[] for _ in SWEEP_EROSIONS_MM for _ in SWEEP_BANDS_HU]
    if lung.sum() * px * px >= 2000:
        smooth = ndi.gaussian_filter(view, 1.0 / px)
        found["sweep"] = []
        for erosion in SWEEP_EROSIONS_MM:
            core = ndi.binary_erosion(lung, structure=round_element(erosion / px))
            for low, high in SWEEP_BANDS_HU:
                band = ndi.binary_opening(core & (smooth > low) & (smooth < high), structure=round_element(1.5 / px))
                found["sweep"].append(ranked_boxes(band, 20.0 / (px * px), np.ones((3, 3), bool)))
    return found


def ring_contrast(hu: np.ndarray, largest: np.ndarray, lesion: np.ndarray, spacing: list[float]) -> dict[str, float]:
    """Mean window grey of the component, minus that of the non-lesion pixels within 3 mm outside it, and the share of
    those ring pixels above -300 HU."""
    gray = np.clip((hu.astype(np.float64) + 1350.0) / 1500.0, 0.0, 1.0) * 255.0
    distance = ndi.distance_transform_edt(np.logical_not(largest), sampling=(spacing[1], spacing[0]))
    ring = (distance > 0) & (distance <= 3.0) & np.logical_not(lesion)
    inside = gray[largest].mean()
    return {
        "lesion_grey": float(inside),
        "lesion_contrast": float(inside - gray[ring].mean()),
        "ring_tissue_share": float((hu[ring] > -300).mean()),
    }


# --------------------------------------------------------------------------------------
# Per-volume recomputation (worker)
# --------------------------------------------------------------------------------------
def recompute_volume(job: tuple[str, str, str, dict[int, bytes]]) -> dict:
    """Every key-qualifying slice of one volume, with its key, lung shares and lung boxes; for the slices that are
    rows, also the detector boxes and how far the stored JPEG is from an independent render (and from its mirror)."""
    volume, seg_path, stage_dir, row_images = job
    image = nib.load(seg_path)
    mask = np.asarray(image.dataobj) > 0
    affine = image.affine
    spacing = [float(z) for z in image.header.get_zooms()[:3]]
    meta = json.loads((Path(stage_dir) / f"{volume}.json").read_text())
    staged = np.load(Path(stage_dir) / f"{volume}.npz")
    flip = affine[2, 2] < 0
    count = mask.shape[2]
    staged_at = {(count - 1 - k) if flip else k: i for i, k in enumerate(staged["canonical_z"].tolist())}
    slices = {}
    missing_stage = []
    for index in range(count):
        lesion = raw_slice(mask, affine, index)
        if not lesion.any():
            continue
        square = np.ones((3, 3), bool)
        smoothed = ndi.binary_dilation(ndi.binary_erosion(lesion, structure=square), structure=square)
        labels, ranked, sizes = components(smoothed, eight=True)
        if not ranked:
            continue
        areas = [float(sizes[lab]) * spacing[0] * spacing[1] for lab in ranked]
        if areas[0] < 300.0:
            continue
        largest = labels == ranked[0]
        height, width = lesion.shape
        box = edges(largest)
        labels4, ranked4, sizes4 = components(smoothed, eight=False)
        ratio4 = float(sizes4[ranked4[1]] / sizes4[ranked4[0]]) if len(ranked4) > 1 else 0.0
        record = {
            "slice_index": index,
            "z_mm": index * spacing[2],
            "shape": [width, height],
            "areas_mm2": areas,
            "n_components": len(ranked),
            "ratio_second": float(sizes[ranked[1]] / sizes[ranked[0]]) if len(ranked) > 1 else 0.0,
            "box_ct": box,
            "box_px": to_canvas(box, width, height),
            "touches_border": box[0] == 0 or box[1] == 0 or box[2] == width or box[3] == height,
            "agrees_4": bool(ranked4) and edges(labels4 == ranked4[0]) == box and ratio4 <= 0.5,
        }
        if record["ratio_second"] <= 0.5 and not record["touches_border"] and record["agrees_4"]:
            if index not in staged_at:
                missing_stage.append(index)
                continue
            hu = staged["hu"][staged_at[index]]
            parts = lungs(hu, spacing)
            lung = np.zeros(hu.shape, bool)
            for part in parts:
                lung |= part
            near = (ndi.distance_transform_edt(~lung, sampling=(spacing[1], spacing[0])) <= 30) if parts else lung
            record["lesion_lung_share"] = float(np.count_nonzero(largest & lung) / np.count_nonzero(largest))
            record["lesion_near_lung_share"] = float(np.count_nonzero(largest & near) / np.count_nonzero(largest))
            record["lung_boxes"] = lung_guess_boxes(parts)
            record |= ring_contrast(hu, largest, lesion, spacing)
            if index in row_images:
                record["detections"] = detector_boxes(hu, spacing, parts)
                low, high = -1350.0, 150.0
                gray = np.round(np.clip((hu.astype(np.float64) - low) / (high - low), 0, 1) * 255).astype(np.uint8)
                render = np.asarray(Image.fromarray(gray).resize((1000, 1000), Image.Resampling.BICUBIC), np.float64)
                stored = np.asarray(Image.open(io.BytesIO(row_images[index])).convert("L"), np.float64)
                record["mad"] = float(np.abs(stored - render).mean())
                record["mad_mirrored"] = float(np.abs(stored - render[:, ::-1]).mean())
        slices[index] = record
    return {
        "volume": volume,
        "spacing": spacing,
        "num_slices": count,
        "slices": slices,
        "missing_stage": missing_stage,
        "meta_shape": meta["shape"],
    }


def best_spacing(records: list[dict]) -> tuple[int, float]:
    """The most slices at least 15 mm apart and, among sets of that size, the largest total lesion area (a backward
    dynamic program over the slices in z order)."""
    ordered = sorted(records, key=lambda r: r["z_mm"])
    best: list[tuple[int, float]] = [(0, 0.0)] * (len(ordered) + 1)
    for i in range(len(ordered) - 1, -1, -1):
        after = (j for j in range(i + 1, len(ordered)) if ordered[j]["z_mm"] - ordered[i]["z_mm"] >= 15.0 - 1e-6)
        nxt = next(after, len(ordered))
        best[i] = max(best[i + 1], (best[nxt][0] + 1, best[nxt][1] + ordered[i]["areas_mm2"][0]))
    return best[0]


# --------------------------------------------------------------------------------------
# Spot check of the stage against re-downloaded CTs
# --------------------------------------------------------------------------------------
def spot_check(work: Path, volumes: list[str], files: dict, check) -> None:
    tmp = work / "download" / "spot"
    tmp.mkdir(parents=True, exist_ok=True)
    for volume in volumes:
        entry = files[f"{volume}_ct.nii.gz"]
        dest = tmp / f"{volume}_ct.nii.gz"
        request = urllib.request.Request(
            RESOLVE.format(repo=MIRROR, revision=MIRROR_REVISION, path=entry["path"]),
            headers={"User-Agent": "covid-lesion-box-validate/1.0"},
        )
        with urllib.request.urlopen(request, timeout=300) as response, dest.open("wb") as out:
            while chunk := response.read(1 << 20):
                out.write(chunk)
        with dest.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        check(digest == entry["sha256"], f"spot-check {volume}: CT SHA-256 {digest} differs from the manifest")
        image = nib.load(dest)
        ct = np.asarray(image.dataobj)
        staged = np.load(work / "stage" / f"{volume}.npz")
        count = ct.shape[2]
        flip = image.affine[2, 2] < 0
        same = 0
        for k, hu in zip(staged["canonical_z"].tolist(), staged["hu"]):
            index = count - 1 - k if flip else k
            source = raw_slice(ct, image.affine, index)
            ok = np.array_equal(source.astype(np.int64), hu.astype(np.int64))
            check(ok, f"spot-check {volume}: staged slice {index} differs from the source CT")
            same += ok
        print(f"  {volume}: {same}/{len(staged['canonical_z'])} staged slices equal the source", flush=True)
        dest.unlink()


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def read_split(root: Path, config: str, split: str) -> list[dict]:
    paths = sorted((root / config).glob(f"{split}-*.parquet"))
    if not paths:
        return []
    return [row for path in paths for row in pq.read_table(path).to_pylist()]


def jpeg_markers(data: bytes) -> list[int]:
    """Marker codes of the JPEG header segments, up to the start of scan."""
    markers, i = [], 2
    while i + 4 <= len(data) and data[i] == 0xFF:
        marker = data[i + 1]
        markers.append(marker)
        if marker == 0xDA:
            break
        i += 2 + int.from_bytes(data[i + 2 : i + 4], "big")
    return markers


def quality95_luma() -> list[int]:
    """The IJG luminance quantization table scaled to quality 95, in natural order (as Pillow reports tables)."""
    base = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22,
            29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103,
            121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99]  # fmt: skip
    return [min(255, max(1, (q * 10 + 50) // 100)) for q in base]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="~/covid-lesion-box")
    parser.add_argument("--dataset", help="Dataset directory (default: <work-dir>/dataset).")
    parser.add_argument("--spot-check", type=int, default=2, help="CT volumes to re-download and compare (0 to skip).")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    work = Path(args.work_dir).expanduser()
    root = Path(args.dataset).expanduser() if args.dataset else work / "dataset"
    scoring = load_scoring()
    problems: list[str] = []

    def check(condition: bool, message: str) -> None:
        if not condition:
            problems.append(message)

    started = time.time()
    # ---- layout, report, settings
    for name in ("README.md", "build_report.json"):
        check((root / name).exists(), f"missing {name}")
    report = json.loads((root / "build_report.json").read_text())
    settings = report["settings"]
    for key, value in EXPECTED_SETTINGS.items():
        check(
            settings.get(key) == value, f"build_report settings[{key!r}] is {settings.get(key)!r}, expected {value!r}"
        )
    check(settings.get("iou_threshold") == scoring.IOU_THRESHOLD, "report IoU threshold differs from the scorer's")
    check(settings.get("canvas") == scoring.BOX_SCALE, "report canvas differs from the scorer's box scale")
    check(report["source"]["revision"] == MIRROR_REVISION, "report names another mirror revision")
    check(report["source"]["manifest_sha256"] == MANIFEST_SHA256, "report names another manifest digest")
    rows = {(config, split): read_split(root, config, split) for config in CONFIGS for split in SPLITS}
    for (config, split), part in rows.items():
        check(len(part) > 0, f"{config}/{split} is empty or missing")
        expected = report["configs"][config][split]
        check(len(part) == expected["tasks"], f"{config}/{split}: {len(part)} rows, report says {expected['tasks']}")
        check(
            len({r["case_id"] for r in part}) == expected["cases"], f"{config}/{split}: case count differs from report"
        )
        check(
            len({r["group_id"] for r in part}) == expected["groups"],
            f"{config}/{split}: group count differs from report",
        )

    # ---- pinned sources
    files = json.loads((work / "source" / "manifest.json").read_text())
    lines = sorted(f"{f['path']}\t{f['size']}\t{f['sha256']}\n" for f in files.values())
    check(hashlib.sha256("".join(lines).encode()).hexdigest() == MANIFEST_SHA256, "cached manifest digest differs")
    volumes = sorted(name.removesuffix("_ct.nii.gz") for name in files if name.endswith("_ct.nii.gz"))
    check(len(volumes) == 199, f"{len(volumes)} volumes in the manifest")
    for volume in volumes:
        path = work / "download" / "seg" / f"{volume}_seg.nii.gz"
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        check(digest == files[f"{volume}_seg.nii.gz"]["sha256"], f"{volume}: mask SHA-256 differs from the manifest")

    # ---- ids, provenance, prompt and answer text of every row
    task_rows = [r for split in SPLITS for r in rows[("tasks", split)]]
    for split in SPLITS:
        for config in CONFIGS:
            part = rows[(config, split)]
            check(sorted(r["rank"] for r in part) == list(range(len(part))), f"{config}/{split}: ranks are not 0..n-1")
    for split in SPLITS:
        for r in rows[("tasks", split)] + rows[("hard", split)]:
            tid = r["task_id"]
            volume = r["volume_id"]
            check(r["source_id"] == f"{volume}:{r['slice_index']}", f"{tid}: source_id {r['source_id']}")
            check(
                tid == hashlib.sha1(f"{SALT}:{r['source_id']}".encode()).hexdigest()[:12],
                f"{tid}: task_id is not the salted hash",
            )
            check(r["group_id"] == r["case_id"] == volume.split("_")[0], f"{tid}: group/case is not the patient")
            check(r["question"] == QUESTION, f"{tid}: question text differs")
            check(r["answer"] == ", ".join(str(v) for v in r["box_px"]), f"{tid}: answer differs from box_px")
            check(r["width"] == 1000 and r["height"] == 1000, f"{tid}: size {r['width']}x{r['height']}")
            check(r["mirror_revision"] == MIRROR_REVISION, f"{tid}: mirror revision")
            for kind in ("ct", "seg"):
                entry = files.get(r[f"{kind}_file"])
                check(
                    entry is not None
                    and r[f"{kind}_file"] == f"{volume}_{kind}.nii.gz"
                    and entry["sha256"] == r[f"{kind}_sha256"],
                    f"{tid}: {kind} provenance differs from the manifest",
                )
    check(len({r["task_id"] for r in task_rows}) == len(task_rows), "duplicate task_id in tasks")
    check(len({r["source_id"] for r in task_rows}) == len(task_rows), "duplicate source_id in tasks")

    # ---- splits: patients in one split, shares, report membership; hard = tasks without a top-5 detector hit
    patient_split: dict[str, set[str]] = defaultdict(set)
    for split in SPLITS:
        for r in rows[("tasks", split)]:
            patient_split[r["group_id"]].add(split)
    shared = sorted(p for p, s in patient_split.items() if len(s) > 1)
    check(not shared, f"patients in more than one split: {shared[:5]}")
    n_patients = len(patient_split)
    for split, share in SPLIT_SHARES.items():
        got = sum(split in s for s in patient_split.values())
        check(
            got == round(share * n_patients),
            f"{split}: {got} patients, expected {round(share * n_patients)} of {n_patients}",
        )
    for split in SPLITS:
        declared = set(report["split_membership"][split])
        actual = {r["group_id"] for r in rows[("tasks", split)]}
        check(declared == actual, f"{split}: split membership differs from build_report")
    for split in SPLITS:
        tasks_by_id = {r["task_id"]: r for r in rows[("tasks", split)]}
        hard = rows[("hard", split)]
        expected_hard = [
            r["task_id"] for r in sorted(rows[("tasks", split)], key=lambda r: r["rank"]) if not r["det_top5_hit"]
        ]
        check(
            [r["task_id"] for r in sorted(hard, key=lambda r: r["rank"])] == expected_hard,
            f"hard/{split}: rows or order differ from the tasks rows without a top-5 hit",
        )
        for r in hard:
            source = tasks_by_id.get(r["task_id"])
            if source is None:
                continue
            differ = [k for k in r if k not in ("rank", "image") and r[k] != source[k]]
            check(
                not differ and r["image"]["bytes"] == source["image"]["bytes"],
                f"{r['task_id']}: hard row differs from its tasks row in {differ}",
            )

    # ---- recompute every volume: keys, leak rule, guess filter, spacing, detectors, renders
    rows_by_volume: dict[str, list[dict]] = defaultdict(list)
    for r in task_rows:
        rows_by_volume[r["volume_id"]].append(r)
    jobs = [
        (
            v,
            str(work / "download" / "seg" / f"{v}_seg.nii.gz"),
            str(work / "stage"),
            {r["slice_index"]: r["image"]["bytes"] for r in rows_by_volume[v]},
        )
        for v in volumes
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        recomputed = {result["volume"]: result for result in pool.map(recompute_volume, jobs)}
    print(f"recomputed {len(recomputed)} volumes in {time.time() - started:.0f}s", flush=True)
    for v, result in recomputed.items():
        check(not result["missing_stage"], f"{v}: key-qualifying slices {result['missing_stage'][:5]} were not staged")

    # qualifying pool (key rules + leak rule), as the spec and the card define it
    pool = []
    for v in volumes:
        for index, s in sorted(recomputed[v]["slices"].items()):
            if (
                s["ratio_second"] <= 0.5
                and not s["touches_border"]
                and "lesion_near_lung_share" in s
                and s["lesion_near_lung_share"] >= 0.9
            ):
                pool.append((v, index, s))
    check(
        len(pool) == report["guess_filter"]["qualifying_slices"],
        f"{len(pool)} qualifying slices, report says {report['guess_filter']['qualifying_slices']}",
    )

    # cross-fitted fixed boxes: the recorded boxes must be greedy-optimal on their training folds
    fold_of = report["guess_filter"]["fold_of_patient"]
    check(sorted(fold_of) == sorted({v.split("_")[0] for v in volumes}), "fold assignment does not cover every patient")
    ticks = range(0, 1001, 50)
    spans = [(a, b) for a in ticks for b in ticks if a < b]
    grid = np.array([(x0, y0, x1, y1) for x0, x1 in spans for y0, y1 in spans], np.float64)
    keys = np.array([s["box_px"] for _, _, s in pool], np.float64)
    folds = np.array([fold_of[v.split("_")[0]] for v, _, _ in pool])

    def pass_matrix(candidates: np.ndarray, targets: np.ndarray) -> np.ndarray:
        out = np.zeros((len(candidates), len(targets)), bool)
        for start in range(0, len(candidates), 1024):
            c = candidates[start : start + 1024]
            ix = np.clip(
                np.minimum(c[:, None, 2], targets[None, :, 2]) - np.maximum(c[:, None, 0], targets[None, :, 0]), 0, None
            )
            iy = np.clip(
                np.minimum(c[:, None, 3], targets[None, :, 3]) - np.maximum(c[:, None, 1], targets[None, :, 1]), 0, None
            )
            inter = ix * iy
            union = (
                ((c[:, 2] - c[:, 0]) * (c[:, 3] - c[:, 1]))[:, None]
                + ((targets[:, 2] - targets[:, 0]) * (targets[:, 3] - targets[:, 1]))[None, :]
                - inter
            )
            out[start : start + 1024] = inter / union >= scoring.IOU_THRESHOLD
        return out

    fold_boxes = {}
    for fitted in report["guess_filter"]["folds"]:
        fold = fitted["fold"]
        train = folds != fold
        candidates = np.concatenate([grid, keys[train]])
        cover = pass_matrix(candidates, keys[train])
        covered = np.zeros(int(train.sum()), bool)
        recorded = np.array(fitted["boxes"], np.float64)
        check(len(recorded) == 5, f"fold {fold}: {len(recorded)} fixed boxes")
        for step, box in enumerate(recorded):
            best_gain = int(np.count_nonzero(cover & ~covered, axis=1).max())
            own = pass_matrix(box[None, :], keys[train])[0]
            gain = int(np.count_nonzero(own & ~covered))
            check(
                gain == best_gain,
                f"fold {fold}: fixed box {step + 1} passes {gain} new training keys, the best candidate {best_gain}",
            )
            covered |= own
        fold_boxes[fold] = recorded.tolist()

    # guess filter and spacing per volume: the expected rows of every volume
    survivors_by_volume: dict[str, list[dict]] = defaultdict(list)
    passes = Counter()
    for v, index, s in pool:
        fold = fold_of[v.split("_")[0]]
        guesses = [box_iou(b, s["box_px"]) for b in s["lung_boxes"]] + [
            box_iou(b, s["box_px"]) for b in fold_boxes[fold]
        ]
        s["guess_max"] = max(guesses)
        passes["lung"] += bool(s["lung_boxes"]) and box_iou(s["lung_boxes"][0], s["box_px"]) >= 0.5
        passes["one_lung"] += any(box_iou(b, s["box_px"]) >= 0.5 for b in s["lung_boxes"][1:])
        passes["fixed_1"] += box_iou(fold_boxes[fold][0], s["box_px"]) >= 0.5
        passes["fixed_5"] += max(box_iou(b, s["box_px"]) for b in fold_boxes[fold]) >= 0.5
        if s["guess_max"] < scoring.IOU_THRESHOLD:
            survivors_by_volume[v].append(s)
    for policy in ("lung", "one_lung", "fixed_1", "fixed_5"):
        check(
            passes[policy] == report["guess_filter"]["passed_by_policy"][policy],
            f"guess policy {policy}: passes {passes[policy]}, report says {report['guess_filter']['passed_by_policy'][policy]}",
        )
    expected_count = 0
    for v in volumes:
        survivors = {s["slice_index"]: s for s in survivors_by_volume[v]}
        actual = sorted(r["slice_index"] for r in rows_by_volume[v])
        chosen = [survivors[i] for i in actual if i in survivors]
        count, area = best_spacing(survivors_by_volume[v])
        expected_count += count
        z = sorted(c["z_mm"] for c in chosen)
        spaced = all(b - a >= 15.0 - 1e-6 for a, b in zip(z, z[1:]))
        total = sum(c["areas_mm2"][0] for c in chosen)
        check(
            len(chosen) == len(actual) == count and spaced and abs(total - area) < 1e-6,
            f"{v}: task slices {actual[:8]} are not the largest well-spaced set of surviving slices ({count} slices, "
            f"{area:.1f} mm2 expected; {len(chosen)} of {len(actual)} survive, spaced={spaced}, {total:.1f} mm2)",
        )
    check(expected_count == len(task_rows), f"{len(task_rows)} tasks, the recomputed selection has {expected_count}")

    # every row: key columns, shares, guess margin, detector ranks, image
    image_hashes: set[str] = set()
    for r in task_rows:
        tid = r["task_id"]
        result = recomputed[r["volume_id"]]
        s = result["slices"].get(r["slice_index"])
        if s is None or "lesion_near_lung_share" not in s:
            check(False, f"{tid}: slice {r['slice_index']} does not qualify on recomputation")
            continue
        for column in ("box_ct", "box_px", "n_components"):
            check(r[column] == s[column], f"{tid}: {column} {r[column]} differs from the recomputed {s[column]}")
        check(
            len(r["areas_mm2"]) == len(s["areas_mm2"])
            and np.allclose(r["areas_mm2"], s["areas_mm2"], rtol=1e-9, atol=1e-9),
            f"{tid}: areas_mm2 differ",
        )
        for column in ("ratio_second", "lesion_lung_share", "lesion_near_lung_share"):
            check(
                abs(r[column] - s[column]) < 1e-9,
                f"{tid}: {column} {r[column]} differs from the recomputed {s[column]}",
            )
        for column in ("lesion_grey", "lesion_contrast", "ring_tissue_share"):
            check(
                abs(r[column] - s[column]) < 1e-6,
                f"{tid}: {column} {r[column]} differs from the recomputed {s[column]}",
            )
        check(
            r["areas_mm2"][0] >= 300 and r["ratio_second"] <= 0.5 and r["lesion_near_lung_share"] >= 0.9,
            f"{tid}: breaks a key rule",
        )
        check(
            abs(r["guess_max_iou"] - s["guess_max"]) < 1e-9 and r["guess_max_iou"] < 0.5,
            f"{tid}: guess_max_iou {r['guess_max_iou']} vs {s['guess_max']}",
        )
        check(
            np.allclose(r["pixel_spacing_mm"], result["spacing"][:2])
            and abs(r["slice_thickness_mm"] - result["spacing"][2]) < 1e-6,
            f"{tid}: spacing",
        )
        check(r["num_slices"] == result["num_slices"], f"{tid}: num_slices")
        width, height = s["shape"]

        def first_rank(boxes: list[list[int]]) -> int:
            scaled = (
                [x0 * 1000 / width, y0 * 1000 / height, x1 * 1000 / width, y1 * 1000 / height]
                for x0, y0, x1, y1 in boxes
            )
            return next((i for i, b in enumerate(scaled, 1) if box_iou(b, r["box_px"]) >= 0.5), 0)

        ranks = {name: first_rank(s["detections"][name]) for name in DETECTORS if name != "sweep"}
        ranks["sweep"] = min([k for k in map(first_rank, s["detections"]["sweep"]) if k], default=0)
        for name in DETECTORS:
            check(
                r[f"det_rank_{name}"] == ranks[name],
                f"{tid}: det_rank_{name} {r[f'det_rank_{name}']} differs from the recomputed {ranks[name]}",
            )
        hits = [k for k in ranks.values() if k]
        for k in (1, 3, 5):
            check(r[f"det_top{k}_hit"] == any(h <= k for h in hits), f"{tid}: det_top{k}_hit")

        data = r["image"]["bytes"]
        digest = hashlib.sha256(data).hexdigest()
        check(digest not in image_hashes, f"{tid}: image repeats another row's")
        image_hashes.add(digest)
        markers = jpeg_markers(data)
        check(data[:2] == b"\xff\xd8" and 0xC0 in markers and 0xC2 not in markers, f"{tid}: not a baseline JPEG")
        check(0xE1 not in markers and 0xFE not in markers, f"{tid}: JPEG carries EXIF or a comment")
        picture = Image.open(io.BytesIO(data))
        check(picture.mode == "L" and picture.size == (1000, 1000), f"{tid}: image {picture.mode} {picture.size}")
        tables = picture.quantization
        check(len(tables) == 1 and list(tables[0]) == quality95_luma(), f"{tid}: quantization is not quality 95")
        mad, mirrored = s["mad"], s["mad_mirrored"]
        check(
            mad <= MAD_MAX and mirrored > 4 * mad + 2,
            f"{tid}: image differs from its slice (MAD {mad:.2f}, mirrored {mirrored:.2f})",
        )

    # ---- report counts behind the card's contrast notes
    tissue_grey = (-300 + 1350) / 1500 * 255
    for config in CONFIGS:
        for split in SPLITS:
            dense = sum(r["lesion_grey"] > tissue_grey and r["ring_tissue_share"] > 0.5 for r in rows[(config, split)])
            check(
                report["dense_lesion_against_tissue"]["rows"][config][split] == dense,
                f"{config}/{split}: {dense} dense lesions against tissue, the report says otherwise",
            )
    faint = sum(abs(r["lesion_contrast"]) <= 10 for r in task_rows)
    check(report["low_contrast_rows"]["tasks"] == faint, f"{faint} low-contrast rows, the report says otherwise")

    # ---- scorer: gold, brackets, near misses, malformed answers
    for r in task_rows:
        key = tuple(float(v) for v in r["box_px"])
        tid = r["task_id"]
        x0, y0, x1, y1 = r["box_px"]
        check(
            scoring.score_box(f"Answer: {r['answer']}", key).reward == 1.0, f"{tid}: the gold answer does not score 1"
        )
        check(
            scoring.score_box(f"**Answer:** [{r['answer']}]", key).reward == 1.0,
            f"{tid}: the bracketed gold answer does not score 1",
        )
        check(
            scoring.score_box(f"Answer: ({r['answer']})", key).reward == 1.0,
            f"{tid}: the parenthesized gold answer does not score 1",
        )
        width = x1 - x0
        far_shift = math.floor(width / 3) + 2
        near_shift = max(0, math.ceil(width / 3) - 2)
        direction = 1 if x1 + far_shift <= 1000 else -1
        miss = (x0 + direction * far_shift, y0, x1 + direction * far_shift, y1)
        close = (x0 + direction * near_shift, y0, x1 + direction * near_shift, y1)
        check(
            scoring.score_box("Answer: " + ", ".join(map(str, miss)), key).reward == 0.0,
            f"{tid}: a box shifted to IoU < 0.5 scores 1",
        )
        check(
            scoring.score_box("Answer: " + ", ".join(map(str, close)), key).reward == 1.0,
            f"{tid}: a box shifted to IoU > 0.5 scores 0",
        )
        check(
            scoring.score_box(f"Answer: {x1}, {y1}, {x0}, {y0}", key).reward == 0.0, f"{tid}: reversed corners score 1"
        )
        check(scoring.score_box(f"Answer: {r['answer']}.", key).reward == 0.0, f"{tid}: trailing text scores 1")
    for bad in (
        "",
        "Answer:",
        "Answer: 1, 2, 3",
        "Answer: 10, 10, 1001, 20",
        "Answer: [10, 10, 20, 20",
        "Answer: -1, 0, 5, 5",
        "Answer: \uff11\uff10, 10, 20, 20",
        "Answer: \u0661\u0660, 10, 20, 20",
    ):
        check(scoring.score_box(bad, (10.0, 10.0, 20.0, 20.0)).reward == 0.0, f"malformed answer {bad!r} scores 1")
    check(
        scoring.score_box("Answer: 1, 1, 2, 2\nAnswer: 10, 10, 20, 20", (10.0, 10.0, 20.0, 20.0)).reward == 1.0,
        "the last Answer line is not the one scored",
    )

    # ---- blind attack: fixed boxes fitted on train, applied to test
    train_keys = np.array([r["box_px"] for r in rows[("tasks", "train")]], np.float64)
    test_keys = np.array([r["box_px"] for r in rows[("tasks", "test")]], np.float64)
    candidates = np.concatenate([grid, train_keys])
    cover = pass_matrix(candidates, train_keys)
    covered = np.zeros(len(train_keys), bool)
    chosen = []
    for _ in range(5):
        best = int(np.argmax(np.count_nonzero(cover & ~covered, axis=1)))
        chosen.append(candidates[best])
        covered |= cover[best]
    test_cover = pass_matrix(np.array(chosen), test_keys)
    blind = {1: float(test_cover[0].mean()), 5: float(test_cover.any(axis=0).mean())}
    for k, limit in BLIND_MAX.items():
        check(
            blind[k] <= limit,
            f"fixed boxes fitted on train pass {blind[k]:.1%} of test at pass@{k} (limit {limit:.0%})",
        )
    print(
        f"blind fixed boxes fitted on train: pass@1 {blind[1]:.1%}, pass@5 {blind[5]:.1%} of {len(test_keys)} test tasks"
    )

    if args.spot_check:
        test_volumes = sorted({r["volume_id"] for r in rows[("tasks", "test")]})
        picks = sorted(random.Random(SALT).sample(test_volumes, min(args.spot_check, len(test_volumes))))
        print(f"spot check: re-downloading {picks}", flush=True)
        spot_check(work, picks, files, check)

    counts = {f"{c}/{s}": len(rows[(c, s)]) for c in CONFIGS for s in SPLITS}
    print(f"rows {counts}; {len(pool)} qualifying slices; {time.time() - started:.0f}s")
    if problems:
        print(f"\n{len(problems)} PROBLEMS:")
        for message in problems[:3000]:
            print("  -", message)
        return 1
    print("\nOK: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
