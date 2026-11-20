# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "datasets==5.2.0",
#     "nibabel==5.5.0",
#     "numpy==2.5.5",
#     "pillow==13.0.0",
#     "pyarrow==26.0.1",
#     "scipy==1.18.1",
# ]
# ///
"""Build the ``covid-lesion-box`` dataset from the COVID-19-20 challenge training set.

Source: the 199 training CT volumes of the COVID-19-20 Lung CT Lesion Segmentation Challenge (Roth et al., Medical
Image Analysis 82, 102605, 2022) with their lesion masks, fetched from the Hugging Face mirror ``MedOtter/COVID-19-20``
at a pinned commit. CT CC BY 4.0 (TCIA "CT Images in COVID-19", DOI 10.7937/TCIA.2020.GQRY-NC81), masks CC0.

One task is one axial CT slice in a lung window and one answer: the box around the largest lesion component on the
slice. The build runs in two stages under ``--work-dir``:

1. ``stage``: download every mask (kept, 10 MB) and, one volume at a time, the CT; keep the HU of every slice whose
   opened mask covers at least 300 mm^2, then delete the CT. An interrupted stage resumes.
2. ``assemble``: compute keys, filters, detector flags and splits from the masks and the staged slices, render the
   images and write the dataset. It needs no network, so ``--out`` rebuilds a copy from the cache.

    uv run generators/covid-lesion-box/build_dataset.py --work-dir ~/covid-lesion-box

``--card-only`` re-renders the dataset card from ``build_report.json``, with the baseline table from ``--baselines``
(the JSON written by ``scripts/covid-lesion-box/baselines.py``).
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import io
import json
import math
import platform
import random
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import nibabel as nib
import numpy as np
import PIL
import scipy
from PIL import Image
from scipy import ndimage as ndi

MIRROR = "MedOtter/COVID-19-20"
MIRROR_REVISION = "e6ce5e1c01f59b29843e6a969655a42d33a52729"
"""Commit of the Hugging Face mirror. Every file is fetched at this commit and checked against its SHA-256."""
MANIFEST_SHA256 = "24877c7b501476a324417e1c240c80eb41a5d78a62dad438f40a5912b33165d6"
"""SHA-256 of the sorted ``path<TAB>size<TAB>sha256`` lines of the 398 files under ``Train/`` at that commit."""
SIDE_FILES = {
    "COVID-19-20_TrainValidation.xlsx": "81010df2d0d71a2585ecc01b55ae4b7cf7618da002d9999a926e8b250bdf7440",
    "README.md": "19fed8678d7157de0f9725293f7e72b89204f794d1e3fc1bfd6f038275f17b6d",
}
"""Small non-LFS files of the mirror (official train/validation lists, mirror card), pinned by SHA-256."""
TREE_API = "https://huggingface.co/api/datasets/{repo}/tree/{revision}/Train"
RESOLVE = "https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}"
USER_AGENT = "covid-lesion-box-build/1.0 (open-source dataset build)"
N_VOLUMES = 199
VOLUME_ID = re.compile(r"^volume-covid19-A-\d{4}(_\d)?$")

STAGE_VERSION = 1
"""Bump when the staging code changes in a way the constants in ``stage_settings`` do not capture."""
OPENING = np.ones((3, 3), bool)
"""Lesion components are the connected components of the mask after a binary opening with this 3 x 3 square."""
CONNECTIVITY = np.ones((3, 3), bool)
"""8-connectivity: pixels touching at a corner belong to one component."""
MIN_COMPONENT_PX = 30
"""Components smaller than this (slice pixels) are ignored everywhere: not counted, not a runner-up."""
MIN_LESION_MM2 = 300.0
"""The largest component must cover at least this area. The stage keeps every slice whose opened mask reaches it."""
MAX_SECOND_RATIO = 0.5
"""The second-largest component may be at most this fraction of the largest, so "the largest lesion" is not a tie."""
REPORTED_RATIOS = (0.8, 0.65, 0.5)

BODY_HU = -500.0
"""The body is the largest connected region denser than this, holes filled. Air outside it (room air, the table
cushion) is never lung."""
LUNG_AIR_HU = -400.0
"""Air threshold of the lung mask. Aerated lung lies far below it and soft tissue far above."""
LUNG_MIN_MM2 = 500.0
"""An air component smaller than this is not a lung."""
LUNG_CLOSING_MM = 10.0
"""Each lung is closed with a disk of this radius and hole-filled, which brings small juxtapleural lesions inside."""
LEAK_MARGIN_MM = 30.0
MIN_NEAR_LUNG_SHARE = 0.9
"""Mask-leak rule: at least this share of the largest component lies within ``LEAK_MARGIN_MM`` of the lung mask. Dense
consolidation against the pleura is lung although no air threshold catches it; without the margin the rule removed
28 to 44% of the slices (over the thresholds and closings tried), and the flagged slices reviewed were nearly all real
consolidations. Beyond 30 mm they were mostly dense crescents at the lung base beside the liver, whose extent a lung
window cannot show."""

MIN_SPACING_MM = 15.0
"""Tasks of one volume lie at least this far apart along the patient axis. Each volume gives the largest such set
(ties: the largest total lesion area), which keeps 11% more slices than a greedy pass by lesion area."""
WINDOW_HU = (-1350.0, 150.0)
CANVAS = 1000
JPEG_QUALITY = 95
IOU_THRESHOLD = 0.5
"""Reward threshold of the environment's scorer; a guess policy "passes" a slice when it reaches it."""

FOLDS = 10
"""Patients are split into this many folds; the fixed boxes applied to one fold are learned on the other nine."""
FIXED_BOXES = 5
FIXED_GRID_STEP = 50
"""Fixed-box candidates: every box on this grid of the 1000-unit canvas, plus every training key box."""
TOP_K = 5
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
"""The ``sweep`` detector is the blob detector re-run over every pair of these HU bands and lung-mask erosions (18
variants, fixed before looking at their hits). One re-parameterised band alone boxed 29% of the rows the first three
detectors missed, so ``hard`` must not depend on one choice of band and erosion."""
RING_MM = 3.0
TISSUE_HU = -300.0
"""Contrast columns: the ring is the non-lesion pixels within ``RING_MM`` outside the largest component;
``ring_tissue_share`` is the share of them denser than ``TISSUE_HU`` (soft tissue, or lung as dense as it)."""

SALT = "covid-lesion-box-v1"
"""Seeds folds, splits and task order, and salts task ids; no choice uses a model's performance."""
SPLIT_SHARES = {"test": 0.25, "validation": 0.10}
"""Shares of patients; the rest go to train. Only 199 patients exist, so test takes a larger share than usual."""
SPLITS = ("train", "validation", "test")
CONFIGS = ("tasks", "hard")
QUESTION = (
    "This is one axial slice of a chest CT shown in a lung window, from a patient with COVID-19. "
    "Draw a box around the largest COVID-19 lung lesion on this slice. "
    "End your reply with a line of the form Answer: x0, y0, x1, y1 giving the top-left and bottom-right corners, "
    "with values from 0 to 1000 across the image width and height."
)


# --------------------------------------------------------------------------------------
# Source files
# --------------------------------------------------------------------------------------
def http_get(url: str, retries: int = 6) -> bytes:
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.read()
        except (urllib.error.URLError, OSError):
            if attempt == retries - 1:
                raise
            time.sleep(min(5 * 2**attempt, 120))
    raise AssertionError("unreachable")


def manifest(work: Path) -> dict[str, dict]:
    """``{file name: {path, size, sha256}}`` for the 398 files under ``Train/`` at the pinned commit (cached)."""
    cache = work / "source" / "manifest.json"
    if not cache.exists():
        listing = json.loads(http_get(TREE_API.format(repo=MIRROR, revision=MIRROR_REVISION)))
        files = {
            Path(e["path"]).name: {"path": e["path"], "size": e["size"], "sha256": e["lfs"]["oid"]}
            for e in listing
            if e["type"] == "file"
        }
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(files, indent=1, sort_keys=True))
    files = json.loads(cache.read_text())
    lines = sorted(f"{f['path']}\t{f['size']}\t{f['sha256']}\n" for f in files.values())
    digest = hashlib.sha256("".join(lines).encode()).hexdigest()
    if digest != MANIFEST_SHA256:
        raise SystemExit(
            f"the mirror listing at {MIRROR_REVISION} changed (digest {digest}); delete {cache} to refetch"
        )
    return files


def volume_ids(files: dict[str, dict]) -> list[str]:
    """The volume ids, checked against the challenge description: 199 cases, each with a CT and a mask."""
    cts = sorted(name.removesuffix("_ct.nii.gz") for name in files if name.endswith("_ct.nii.gz"))
    segs = sorted(name.removesuffix("_seg.nii.gz") for name in files if name.endswith("_seg.nii.gz"))
    assert cts == segs and len(cts) == N_VOLUMES, (len(cts), len(segs))
    assert all(VOLUME_ID.match(v) for v in cts), [v for v in cts if not VOLUME_ID.match(v)]
    return cts


def patient_id(volume: str) -> str:
    """Seven volume ids carry a series suffix (``_0``, ``_1``); the patient is the id without it."""
    return volume.split("_")[0]


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(entry: dict, dest: Path) -> Path:
    """Fetch one mirror file to ``dest`` (skipped if already there and intact); never leaves a partial file behind."""
    out = dest / Path(entry["path"]).name
    if out.exists() and sha256_file(out) == entry["sha256"]:
        return out
    dest.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(".part")
    url = RESOLVE.format(repo=MIRROR, revision=MIRROR_REVISION, path=entry["path"])
    for attempt in range(6):
        digest = hashlib.sha256()
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=120) as response, part.open("wb") as stream:
                while chunk := response.read(1 << 20):
                    stream.write(chunk)
                    digest.update(chunk)
        except (urllib.error.URLError, OSError):
            part.unlink(missing_ok=True)
            if attempt == 5:
                raise
            time.sleep(min(5 * 2**attempt, 120))
            continue
        if digest.hexdigest() == entry["sha256"]:
            part.rename(out)
            return out
        part.unlink()
    raise RuntimeError(f"SHA-256 mismatch for {entry['path']} after 6 attempts")


def side_files(work: Path) -> None:
    """Fetch the official train/validation list and the mirror card, pinned by SHA-256."""
    root = work / "download" / "root"
    root.mkdir(parents=True, exist_ok=True)
    for name, expected in SIDE_FILES.items():
        path = root / name
        if not path.exists():
            path.write_bytes(http_get(RESOLVE.format(repo=MIRROR, revision=MIRROR_REVISION, path=name)))
        actual = sha256_file(path)
        if actual != expected:
            raise SystemExit(f"{name}: SHA-256 {actual}, expected {expected}")


def official_training_ids(xlsx: Path) -> list[str]:
    """Volume ids of the ``Train set`` sheet, read from the sheet XML with the standard library."""
    import zipfile
    from xml.etree import ElementTree

    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(xlsx) as archive:
        shared = [
            "".join(t.text or "" for t in item.iter(f"{{{ns['m']}}}t"))
            for item in ElementTree.fromstring(archive.read("xl/sharedStrings.xml")).findall("m:si", ns)
        ]
        book = ElementTree.fromstring(archive.read("xl/workbook.xml"))
        names = [sheet.get("name") for sheet in book.find("m:sheets", ns)]
        sheet = ElementTree.fromstring(archive.read(f"xl/worksheets/sheet{names.index('Train set') + 1}.xml"))
    values = []
    for cell in sheet.iter(f"{{{ns['m']}}}c"):
        if cell.get("r", "").startswith("A") and (v := cell.find("m:v", ns)) is not None:
            values.append(shared[int(v.text)] if cell.get("t") == "s" else v.text)
    assert values[0] == "FILENAME", values[:2]
    return sorted(values[1:])


# --------------------------------------------------------------------------------------
# Slice geometry, keys and boxes
# --------------------------------------------------------------------------------------
def display(volume: np.ndarray, k: int) -> np.ndarray:
    """Axial slice ``k`` of a canonical (RAS+) array in radiological convention: anterior up, patient's right on the left.

    Canonical axis 0 runs toward the patient's right and axis 1 toward anterior, so both are reversed and transposed to
    (rows, columns).
    """
    return volume[::-1, ::-1, k].T


def opened(mask: np.ndarray) -> np.ndarray:
    return ndi.binary_opening(mask, structure=OPENING)


def bbox(mask: np.ndarray) -> list[int] | None:
    """``[x0, y0, x1, y1]`` of a mask in pixel edges (x1 and y1 exclusive), or None when it is empty."""
    rows, cols = np.nonzero(mask)
    if len(rows) == 0:
        return None
    return [int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1]


def canvas_box(box: list[int], width: int, height: int) -> list[int]:
    """A pixel-edge box on the 0-1000 canvas, rounded outward to whole units."""
    x0, y0, x1, y1 = box
    return [
        math.floor(x0 * CANVAS / width),
        math.floor(y0 * CANVAS / height),
        math.ceil(x1 * CANVAS / width),
        math.ceil(y1 * CANVAS / height),
    ]


def canvas_float(box: list[int], width: int, height: int) -> list[float]:
    x0, y0, x1, y1 = box
    return [x0 * CANVAS / width, y0 * CANVAS / height, x1 * CANVAS / width, y1 * CANVAS / height]


def iou(a: list[float], b: list[float]) -> float:
    """Intersection over union of two ``[x0, y0, x1, y1]`` boxes, as the environment's scorer computes it."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(0.0, width) * max(0.0, height)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    width = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])
    height = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
    inter = np.clip(width, 0, None) * np.clip(height, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter)


def ranked_components(mask: np.ndarray, structure: np.ndarray | None) -> tuple[np.ndarray, list[int], np.ndarray]:
    """Labels, the labels of components of at least ``MIN_COMPONENT_PX`` pixels (largest first), and all sizes."""
    labels, n = ndi.label(mask, structure=structure)
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    order = [int(i) + 1 for i in np.argsort(-sizes[1:], kind="stable") if sizes[i + 1] >= MIN_COMPONENT_PX]
    return labels, order, sizes


def slice_key(lesion: np.ndarray, spacing: list[float]) -> tuple[dict, np.ndarray] | None:
    """The key features of one slice and the mask of its largest component, or None without a component.

    Components: 8-connected components of the 3 x 3 opened mask with at least ``MIN_COMPONENT_PX`` pixels. The box and
    runner-up ratio under 4-connectivity are kept too, so a key that depends on the choice can be dropped.
    """
    smooth = opened(lesion)
    labels, order, sizes = ranked_components(smooth, CONNECTIVITY)
    if not order:
        return None
    pixel_mm2 = spacing[0] * spacing[1]
    largest = labels == order[0]
    height, width = lesion.shape
    box = bbox(largest)
    labels4, order4, sizes4 = ranked_components(smooth, None)
    key = {
        "areas_mm2": [float(sizes[i]) * pixel_mm2 for i in order],
        "n_components": len(order),
        "ratio_second": float(sizes[order[1]] / sizes[order[0]]) if len(order) > 1 else 0.0,
        "box_ct": box,
        "box_px": canvas_box(box, width, height),
        "touches_border": box[0] == 0 or box[1] == 0 or box[2] == width or box[3] == height,
        "box_ct_4": bbox(labels4 == order4[0]) if order4 else None,
        "ratio_second_4": float(sizes4[order4[1]] / sizes4[order4[0]]) if len(order4) > 1 else 0.0,
    }
    return key, largest


def close_mm(mask: np.ndarray, radius_mm: float, sampling: tuple[float, float]) -> np.ndarray:
    """Binary closing with a disk of ``radius_mm``, through distance transforms (exact for a disk, fast for any size)."""
    pad = int(math.ceil(radius_mm / min(sampling))) + 2
    grown = ndi.distance_transform_edt(~np.pad(mask, pad), sampling=sampling) <= radius_mm
    return (ndi.distance_transform_edt(grown, sampling=sampling) > radius_mm)[pad:-pad, pad:-pad]


def lung_parts(hu: np.ndarray, spacing: list[float]) -> list[np.ndarray]:
    """The lungs on one slice, patient's right lung (image left) first.

    Air below ``LUNG_AIR_HU`` inside the body; the two largest components of at least ``LUNG_MIN_MM2``, each closed
    with a ``LUNG_CLOSING_MM`` disk and hole-filled.
    """
    sampling = (spacing[1], spacing[0])
    tissue, n = ndi.label(hu > BODY_HU, structure=CONNECTIVITY)
    sizes = np.bincount(tissue.ravel(), minlength=n + 1)
    sizes[0] = 0
    body = ndi.binary_fill_holes(tissue == int(np.argmax(sizes)))
    air, n = ndi.label((hu < LUNG_AIR_HU) & body, structure=CONNECTIVITY)
    sizes = np.bincount(air.ravel(), minlength=n + 1)
    sizes[0] = 0
    biggest = [
        int(i) for i in np.argsort(-sizes, kind="stable")[:2] if sizes[i] * spacing[0] * spacing[1] >= LUNG_MIN_MM2
    ]
    parts = [ndi.binary_fill_holes(close_mm(air == i, LUNG_CLOSING_MM, sampling)) for i in biggest]
    return sorted(parts, key=lambda part: np.nonzero(part)[1].mean())


def lung_boxes(parts: list[np.ndarray]) -> dict[str, list[float]]:
    """Canvas boxes of the whole lung mask and of each lung. A single part (lungs touching, or one lung without air)
    is split at its centroid column."""
    if not parts:
        return {}
    height, width = parts[0].shape
    union = np.logical_or.reduce(parts)
    if len(parts) == 1:
        cut = int(round(np.nonzero(parts[0])[1].mean()))
        right, left = parts[0].copy(), parts[0].copy()
        right[:, cut:] = False
        left[:, :cut] = False
        parts = [right, left]
    boxes = {"lung": bbox(union), "right_lung": bbox(parts[0]), "left_lung": bbox(parts[1])}
    return {name: canvas_float(box, width, height) for name, box in boxes.items() if box is not None}


# --------------------------------------------------------------------------------------
# Cheap detectors: top-5 boxes from the windowed HU, ranked by component area
# --------------------------------------------------------------------------------------
def disk(radius_px: float) -> np.ndarray:
    r = int(math.floor(radius_px))
    y, x = np.ogrid[-r : r + 1, -r : r + 1]
    return x * x + y * y <= radius_px * radius_px


def boxes_by_area(mask: np.ndarray, min_px: float, structure: np.ndarray | None = None) -> list[list[int]]:
    labels, n = ndi.label(mask, structure=structure)
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    order = [int(i) + 1 for i in np.argsort(-sizes[1:], kind="stable") if sizes[i + 1] >= min_px][:TOP_K]
    objects = ndi.find_objects(labels)
    return [
        [objects[i - 1][1].start, objects[i - 1][0].start, objects[i - 1][1].stop, objects[i - 1][0].stop]
        for i in order
    ]


def scout_lung(view: np.ndarray) -> np.ndarray:
    """The design-study scout's lung mask: air below -400 HU not touching the image border, components of at least
    1500 px, closed with a 9 px disk and hole-filled (4-connected labels, as the scout ran it)."""
    labels, n = ndi.label(view < -400)
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    sizes[0] = 0
    sizes[np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))] = 0
    keep = np.isin(labels, np.flatnonzero(sizes >= 1500))
    if not keep.any():
        return keep
    return ndi.binary_fill_holes(ndi.binary_closing(keep, structure=disk(9)))


def detect_blob(view: np.ndarray) -> list[list[int]]:
    """The scout's lesion-like blob detector: -700 to -100 HU (ground glass and consolidation) after a 1 px Gaussian,
    inside its lung mask eroded by 6 px, opened with a 2 px disk; components of at least 40 px."""
    lung = scout_lung(view)
    if lung.sum() < 5000:
        return []
    smooth = ndi.gaussian_filter(view, 1.0)
    inner = ndi.binary_erosion(lung, structure=disk(6))
    candidate = ndi.binary_opening(inner & (smooth > -700) & (smooth < -100), structure=disk(2))
    return boxes_by_area(candidate, 40)


def detect_dense(view: np.ndarray, spacing: list[float], lung: np.ndarray) -> list[list[int]]:
    """Variant with another band: -500 to +100 HU (dense ground glass and consolidation) after a 1 mm Gaussian, inside
    the build's lung mask eroded by 2 mm, opened with a 1.5 mm disk; components of at least 30 mm^2."""
    px = spacing[0]
    if lung.sum() * px * px < 2000:
        return []
    smooth = ndi.gaussian_filter(view, 1.0 / px)
    inner = ndi.binary_erosion(lung, structure=disk(2.0 / px))
    candidate = ndi.binary_opening(inner & (smooth > -500) & (smooth < 100), structure=disk(1.5 / px))
    return boxes_by_area(candidate, 30.0 / (px * px), CONNECTIVITY)


def detect_outlier(view: np.ndarray, spacing: list[float], lung: np.ndarray) -> list[list[int]]:
    """Variant relative to the slice: pixels at least 200 HU above the median lung density after a 2 mm Gaussian,
    inside the build's lung mask eroded by 3 mm, opened with a 1.5 mm disk; components of at least 30 mm^2."""
    px = spacing[0]
    if lung.sum() * px * px < 2000:
        return []
    smooth = ndi.gaussian_filter(view, 2.0 / px)
    inner = ndi.binary_erosion(lung, structure=disk(3.0 / px))
    candidate = ndi.binary_opening(inner & (smooth > np.median(view[lung]) + 200), structure=disk(1.5 / px))
    return boxes_by_area(candidate, 30.0 / (px * px), CONNECTIVITY)


def sweep_name(band: tuple[float, float], erosion_mm: float) -> str:
    return f"{band[0]:g}:{band[1]:g}:{erosion_mm:g}"


def detect_sweep(view: np.ndarray, spacing: list[float], lung: np.ndarray) -> dict[str, list[list[int]]]:
    """Blob-detector variants: each HU band of ``SWEEP_BANDS_HU`` after a 1 mm Gaussian, inside the build's lung mask
    eroded by each of ``SWEEP_EROSIONS_MM``, opened with a 1.5 mm disk; components of at least 20 mm^2."""
    px = spacing[0]
    if lung.sum() * px * px < 2000:
        return {sweep_name(b, e): [] for e in SWEEP_EROSIONS_MM for b in SWEEP_BANDS_HU}
    smooth = ndi.gaussian_filter(view, 1.0 / px)
    found = {}
    for erosion in SWEEP_EROSIONS_MM:
        inner = ndi.binary_erosion(lung, structure=disk(erosion / px))
        for band in SWEEP_BANDS_HU:
            candidate = ndi.binary_opening(inner & (smooth > band[0]) & (smooth < band[1]), structure=disk(1.5 / px))
            found[sweep_name(band, erosion)] = boxes_by_area(candidate, 20.0 / (px * px), CONNECTIVITY)
    return found


def detections(hu: np.ndarray, spacing: list[float]) -> dict[str, list[list[float]]]:
    """Top-5 canvas boxes of every detector, and of every sweep variant under ``sweep/<variant>``. Detectors see the
    HU clipped to the lung window, as the image shows it."""
    view = np.clip(hu.astype(np.float64), *WINDOW_HU)
    lung = np.logical_or.reduce(lung_parts(hu, spacing) or [np.zeros(hu.shape, bool)])
    found = {
        "blob": detect_blob(view),
        "dense": detect_dense(view, spacing, lung),
        "outlier": detect_outlier(view, spacing, lung),
    } | {f"sweep/{name}": boxes for name, boxes in detect_sweep(view, spacing, lung).items()}
    height, width = hu.shape
    return {name: [canvas_float(box, width, height) for box in boxes] for name, boxes in found.items()}


def first_hit(boxes: list[list[float]], key: list[int]) -> int:
    """1-based rank of the first box that reaches the reward threshold, or 0."""
    return next((rank for rank, box in enumerate(boxes, 1) if iou(box, key) >= IOU_THRESHOLD), 0)


def detector_ranks(found: dict[str, list[list[float]]], key: list[int]) -> tuple[dict[str, int], dict[str, int]]:
    """First-hit rank of every detector, and of every sweep variant. The ``sweep`` rank is the best over its variants."""
    variants = {name.removeprefix("sweep/"): first_hit(boxes, key) for name, boxes in found.items() if "/" in name}
    ranks = {name: first_hit(found[name], key) for name in DETECTORS if name != "sweep"}
    ranks["sweep"] = min((r for r in variants.values() if r), default=0)
    return ranks, variants


def contrast(hu: np.ndarray, largest: np.ndarray, lesion: np.ndarray, spacing: list[float]) -> dict[str, float]:
    """Mean lung-window grey (0 to 255) of the largest component, that minus the mean grey of its ring, and the share
    of the ring denser than ``TISSUE_HU``. The ring excludes every lesion pixel of the raw mask."""
    gray = np.clip((hu.astype(np.float64) - WINDOW_HU[0]) / (WINDOW_HU[1] - WINDOW_HU[0]), 0.0, 1.0) * 255.0
    ring = (ndi.distance_transform_edt(~largest, sampling=(spacing[1], spacing[0])) <= RING_MM) & ~largest & ~lesion
    inside = float(gray[largest].mean())
    return {
        "lesion_grey": inside,
        "lesion_contrast": inside - float(gray[ring].mean()),
        "ring_tissue_share": float(np.count_nonzero(hu[ring] > TISSUE_HU) / np.count_nonzero(ring)),
    }


def is_dense_against_tissue(row: dict) -> bool:
    """A dense lesion (mean grey above that of ``TISSUE_HU``) with most of its ring as dense: its edge against the
    neighbouring organ or chest wall may not show in the lung window. Reported, not filtered."""
    tissue_grey = (TISSUE_HU - WINDOW_HU[0]) / (WINDOW_HU[1] - WINDOW_HU[0]) * 255.0
    return row["lesion_grey"] > tissue_grey and row["ring_tissue_share"] > 0.5


def render(hu: np.ndarray) -> bytes:
    """Lung window, bicubic resize to the canvas, grayscale baseline JPEG without metadata."""
    low, high = WINDOW_HU
    gray = np.round(np.clip((hu.astype(np.float64) - low) / (high - low), 0.0, 1.0) * 255.0).astype(np.uint8)
    image = Image.fromarray(gray).resize((CANVAS, CANVAS), Image.Resampling.BICUBIC)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=JPEG_QUALITY, optimize=False, progressive=False)
    return buffer.getvalue()


# --------------------------------------------------------------------------------------
# Stage: one volume at a time
# --------------------------------------------------------------------------------------
def stage_settings() -> dict:
    return {
        "stage_version": STAGE_VERSION,
        "mirror_revision": MIRROR_REVISION,
        "opening": list(OPENING.shape),
        "min_lesion_mm2": MIN_LESION_MM2,
    }


def stage_volume(job: tuple[str, dict, dict, str]) -> str:
    """Download one CT, check it against its mask, keep the HU of the candidate slices, and delete the CT."""
    volume, ct_entry, seg_entry, work_dir = job
    work = Path(work_dir)
    seg_path = work / "download" / "seg" / Path(seg_entry["path"]).name
    ct_path = download(ct_entry, work / "download" / "ct")
    ct_img, seg_img = nib.load(ct_path), nib.load(seg_path)
    if ct_img.shape != seg_img.shape or not np.allclose(ct_img.affine, seg_img.affine, atol=1e-3):
        raise ValueError(f"{volume}: CT {ct_img.shape} and mask {seg_img.shape} geometry differ")
    raw_codes = "".join(nib.aff2axcodes(ct_img.affine))
    ornt = nib.orientations.io_orientation(ct_img.affine)
    # The slice axis must stay the slice axis, so a canonical slice index maps back to one file slice.
    assert ornt[:, 0].tolist() == [0, 1, 2], (volume, raw_codes)
    ct_c, seg_c = nib.as_closest_canonical(ct_img), nib.as_closest_canonical(seg_img)
    hu = np.asarray(ct_c.dataobj)
    if hu.dtype != np.int16:
        assert np.array_equal(hu, np.round(hu)) and hu.min() >= -32768 and hu.max() <= 32767, volume
        hu = hu.astype(np.int16)
    labels = np.unique(np.asarray(seg_c.dataobj))
    if not set(labels.tolist()) <= {0, 1}:
        raise ValueError(f"{volume}: mask labels {labels.tolist()}")
    mask = np.asarray(seg_c.dataobj) > 0
    zooms = [float(z) for z in ct_c.header.get_zooms()[:3]]
    keep, per_slice = [], []
    for k in range(mask.shape[2]):
        lesion = display(mask, k)
        area = int(opened(lesion).sum()) if lesion.any() else 0
        per_slice.append([int(lesion.sum()), area])
        if area * zooms[0] * zooms[1] >= MIN_LESION_MM2:
            keep.append(k)
    slices = np.stack([display(hu, k) for k in keep]) if keep else np.zeros((0, *display(hu, 0).shape), np.int16)
    np.savez_compressed(work / "stage" / f"{volume}.npz", hu=slices, canonical_z=np.array(keep, np.int32))
    meta = {
        "volume": volume,
        "ct_file": Path(ct_entry["path"]).name,
        "ct_sha256": ct_entry["sha256"],
        "ct_bytes": ct_entry["size"],
        "seg_file": Path(seg_entry["path"]).name,
        "seg_sha256": seg_entry["sha256"],
        "raw_axcodes": raw_codes,
        "flip_z": bool(ornt[2, 1] < 0),
        "shape": [int(s) for s in ct_c.shape],
        "zooms_mm": zooms,
        "canonical_affine": np.round(ct_c.affine, 6).tolist(),
        "ct_dtype": str(ct_img.get_data_dtype()),
        "seg_dtype": str(seg_img.get_data_dtype()),
        "hu_range": [int(hu.min()), int(hu.max())],
        "per_slice": per_slice,
        "staged_slices": keep,
    }
    (work / "stage" / f"{volume}.json").write_text(json.dumps(meta, indent=1))
    ct_path.unlink()
    return volume


def run_stage(work: Path, files: dict[str, dict], volumes: list[str], workers: int) -> None:
    stage = work / "stage"
    stage.mkdir(parents=True, exist_ok=True)
    marker = stage / "settings.json"
    if marker.exists() and json.loads(marker.read_text()) != stage_settings():
        raise SystemExit(f"{stage} was staged with other settings; delete it or use another --work-dir")
    marker.write_text(json.dumps(stage_settings(), indent=1, sort_keys=True))
    for volume in volumes:
        download(files[f"{volume}_seg.nii.gz"], work / "download" / "seg")
    pending = [v for v in volumes if not (stage / f"{v}.json").exists()]
    print(f"volumes={len(volumes)} pending={len(pending)}", flush=True)
    if not pending:
        return
    jobs = [(v, files[f"{v}_ct.nii.gz"], files[f"{v}_seg.nii.gz"], str(work)) for v in pending]
    started = time.time()
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(stage_volume, job) for job in jobs]
        try:
            for done, future in enumerate(as_completed(futures), 1):
                future.result()
                if done % 10 == 0 or done == len(futures):
                    rate = done / (time.time() - started)
                    print(f"staged {done}/{len(futures)} eta={(len(futures) - done) / rate / 60:.1f}min", flush=True)
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise


# --------------------------------------------------------------------------------------
# Assemble: keys and filters over every staged slice, then tasks, splits and files
# --------------------------------------------------------------------------------------
def slice_records(job: tuple[str, str]) -> list[dict]:
    """Key, lung shares and lung boxes of every staged slice of one volume."""
    volume, work_dir = job
    work = Path(work_dir)
    meta = json.loads((work / "stage" / f"{volume}.json").read_text())
    staged = np.load(work / "stage" / f"{volume}.npz")
    mask = np.asarray(nib.as_closest_canonical(nib.load(work / "download" / "seg" / meta["seg_file"])).dataobj) > 0
    spacing = meta["zooms_mm"]
    records = []
    for hu, k in zip(staged["hu"], staged["canonical_z"].tolist()):
        record = {
            "volume": volume,
            "patient": patient_id(volume),
            "canonical_z": k,
            "slice_index": meta["shape"][2] - 1 - k if meta["flip_z"] else k,
            "z_mm": k * spacing[2],
        }
        lesion = display(mask, k)
        found = slice_key(lesion, spacing)
        if found is not None:
            key, largest = found
            parts = lung_parts(hu, spacing)
            lung = np.logical_or.reduce(parts) if parts else np.zeros(hu.shape, bool)
            far = ndi.distance_transform_edt(~lung, sampling=(spacing[1], spacing[0])) if parts else np.inf
            record |= (
                key
                | {
                    "lesion_lung_share": float((largest & lung).sum() / largest.sum()),
                    "lesion_near_lung_share": float((largest & (far <= LEAK_MARGIN_MM)).sum() / largest.sum()),
                    "lung_parts": len(parts),
                    "lung_boxes": lung_boxes(parts),
                }
                | contrast(hu, largest, lesion, spacing)
            )
        records.append(record)
    return records


def grid_boxes() -> np.ndarray:
    ticks = range(0, CANVAS + 1, FIXED_GRID_STEP)
    spans = [(a, b) for a in ticks for b in ticks if a < b]
    return np.array([(x0, y0, x1, y1) for x0, x1 in spans for y0, y1 in spans], np.float64)


def fit_fixed_boxes(keys: np.ndarray, folds: np.ndarray) -> list[dict]:
    """Per fold, ``FIXED_BOXES`` boxes chosen greedily on the other folds' key boxes: the first passes the most of them
    (the best fixed box), each next one the most of those still unpassed. Ties go to the earlier candidate."""
    grid = grid_boxes()
    candidates = np.concatenate([grid, keys])
    cover = np.concatenate(
        [iou_matrix(candidates[s : s + 2048], keys) >= IOU_THRESHOLD for s in range(0, len(candidates), 2048)]
    )
    fitted = []
    for fold in range(FOLDS):
        train = folds != fold
        allowed = np.concatenate([np.ones(len(grid), bool), train])
        sub = cover[:, train]
        covered = np.zeros(int(train.sum()), bool)
        boxes, gains = [], []
        for _ in range(FIXED_BOXES):
            gain = np.count_nonzero(sub & ~covered, axis=1)
            gain[~allowed] = -1
            best = int(np.argmax(gain))
            boxes.append(candidates[best].tolist())
            gains.append(int(gain[best]))
            covered |= sub[best]
        fitted.append({"fold": fold, "train_keys": int(train.sum()), "boxes": boxes, "gains": gains})
    return fitted


def space_slices(records: list[dict]) -> list[dict]:
    """The most slices of one volume that lie at least ``MIN_SPACING_MM`` apart; among sets of that size, the one with
    the largest total lesion area (largest components). Dynamic programming over the slices in z order."""
    ordered = sorted(records, key=lambda r: r["z_mm"])
    z = [r["z_mm"] for r in ordered]
    best = [(0, 0.0)]  # best (count, area) using the first i slices
    back: list[int | None] = [None]
    for i, record in enumerate(ordered):
        fits = bisect.bisect_right(z, z[i] - MIN_SPACING_MM + 1e-6, 0, i)
        with_it = (best[fits][0] + 1, best[fits][1] + record["areas_mm2"][0])
        if with_it > best[i]:
            best.append(with_it)
            back.append(fits)
        else:
            best.append(best[i])
            back.append(None)
    chosen, i = [], len(ordered)
    while i > 0:
        if back[i] is None:
            i -= 1
        else:
            chosen.append(ordered[i - 1])
            i = back[i]
    return chosen[::-1]


def select(pool: list[dict], max_ratio: float, fold_of: dict[str, int]) -> dict:
    """Qualifying slices, the guessable-slice filter and spacing at one runner-up ratio; counts every step."""
    steps = [("staged slices", pool)]
    keyed = [r for r in pool if "box_px" in r]
    steps.append((f"with a component of at least {MIN_COMPONENT_PX} px", keyed))
    big = [r for r in keyed if r["areas_mm2"][0] >= MIN_LESION_MM2]
    steps.append((f"largest component at least {MIN_LESION_MM2:g} mm2", big))
    single = [r for r in big if r["ratio_second"] <= max_ratio]
    steps.append((f"second component at most {max_ratio:g} x the largest", single))
    off_border = [r for r in single if not r["touches_border"]]
    steps.append(("largest component off the image border", off_border))
    inside = [r for r in off_border if r["box_ct_4"] == r["box_ct"] and r["ratio_second_4"] <= max_ratio]
    steps.append(("same key box and ratio rule under 4-connectivity", inside))
    clean = [r for r in inside if r["lesion_near_lung_share"] >= MIN_NEAR_LUNG_SHARE]
    steps.append((f"at least {MIN_NEAR_LUNG_SHARE:.0%} of it within {LEAK_MARGIN_MM:g} mm of the lung mask", clean))

    folds = np.array([fold_of[r["patient"]] for r in clean])
    fitted = fit_fixed_boxes(np.array([r["box_px"] for r in clean], np.float64), folds)
    guesses = {}
    for r, fold in zip(clean, folds.tolist()):
        boxes = fitted[fold]["boxes"]
        guesses[r["rid"]] = {
            "lung": iou(r["lung_boxes"]["lung"], r["box_px"]) if "lung" in r["lung_boxes"] else 0.0,
            "one_lung": max(
                [iou(r["lung_boxes"][s], r["box_px"]) for s in ("right_lung", "left_lung") if s in r["lung_boxes"]]
                or [0.0]
            ),
            "fixed_1": iou(boxes[0], r["box_px"]),
            "fixed_5": max(iou(box, r["box_px"]) for box in boxes),
        }
    passes = {
        policy: sum(g[policy] >= IOU_THRESHOLD for g in guesses.values())
        for policy in ("lung", "one_lung", "fixed_1", "fixed_5")
    }
    remaining = clean
    for policy, label in (
        ("lung", "whole-lung box below IoU 0.5"),
        ("one_lung", "each lung's box below IoU 0.5"),
        ("fixed_1", "best fixed box (cross-fitted) below IoU 0.5"),
        ("fixed_5", "five fixed boxes (cross-fitted) below IoU 0.5"),
    ):
        remaining = [r for r in remaining if guesses[r["rid"]][policy] < IOU_THRESHOLD]
        steps.append((label, remaining))
    by_volume = defaultdict(list)
    for r in remaining:
        by_volume[r["volume"]].append(r)
    tasks = [t for volume in sorted(by_volume) for t in space_slices(by_volume[volume])]
    steps.append((f"slices of one volume at least {MIN_SPACING_MM:g} mm apart", tasks))
    counts = [
        {
            "step": label,
            "slices": len(rows),
            "volumes": len({r["volume"] for r in rows}),
            "removed": len(steps[i - 1][1]) - len(rows) if i else 0,
        }
        for i, (label, rows) in enumerate(steps)
    ]
    leak = {
        "slices_before_leak_rule": len(inside),
        "removed_with_margin": len(inside) - len(clean),
        "removed_without_margin": sum(r["lesion_lung_share"] < MIN_NEAR_LUNG_SHARE for r in inside),
    }
    return {
        "tasks": tasks,
        "guesses": guesses,
        "folds": fitted,
        "counts": counts,
        "passes": passes,
        "qualifying": len(clean),
        "leak_rule": leak,
    }


def finish_volume(job: tuple[str, list[int], str]) -> dict[int, dict]:
    """Detector boxes and the rendered JPEG of the chosen slices of one volume."""
    volume, chosen, work_dir = job
    work = Path(work_dir)
    meta = json.loads((work / "stage" / f"{volume}.json").read_text())
    staged = np.load(work / "stage" / f"{volume}.npz")
    where = {k: i for i, k in enumerate(staged["canonical_z"].tolist())}
    out = {}
    for k in chosen:
        hu = staged["hu"][where[k]]
        out[k] = {"detections": detections(hu, meta["zooms_mm"]), "jpeg": render(hu)}
    return out


def assign_folds(patients: list[str]) -> dict[str, int]:
    order = sorted(patients)
    random.Random(f"{SALT}:folds").shuffle(order)
    return {p: i % FOLDS for i, p in enumerate(order)}


def assign_splits(patients: list[str]) -> dict[str, str]:
    order = sorted(patients)
    random.Random(f"{SALT}:splits").shuffle(order)
    n_test = round(SPLIT_SHARES["test"] * len(order))
    n_validation = round(SPLIT_SHARES["validation"] * len(order))
    return {
        p: "test" if i < n_test else "validation" if i < n_test + n_validation else "train" for i, p in enumerate(order)
    }


def task_id(source_id: str) -> str:
    return hashlib.sha1(f"{SALT}:{source_id}".encode()).hexdigest()[:12]


def features():
    from datasets import Features, List, Value
    from datasets import Image as HFImage

    return Features(
        {
            "task_id": Value("string"),
            "source_id": Value("string"),
            "group_id": Value("string"),
            "case_id": Value("string"),
            "rank": Value("int32"),
            "question": Value("string"),
            "answer": Value("string"),
            "image": HFImage(),
            "width": Value("int32"),
            "height": Value("int32"),
            "box_px": List(Value("int32"), length=4),
            "box_ct": List(Value("int32"), length=4),
            "areas_mm2": List(Value("float64")),
            "n_components": Value("int32"),
            "ratio_second": Value("float64"),
            "lesion_lung_share": Value("float64"),
            "lesion_near_lung_share": Value("float64"),
            "lesion_grey": Value("float64"),
            "lesion_contrast": Value("float64"),
            "ring_tissue_share": Value("float64"),
            "guess_max_iou": Value("float64"),
            "slice_index": Value("int32"),
            "num_slices": Value("int32"),
            "pixel_spacing_mm": List(Value("float64"), length=2),
            "slice_thickness_mm": Value("float64"),
            "det_top1_hit": Value("bool"),
            "det_top3_hit": Value("bool"),
            "det_top5_hit": Value("bool"),
            **{f"det_rank_{name}": Value("int32") for name in DETECTORS},
            "volume_id": Value("string"),
            "mirror_revision": Value("string"),
            "ct_file": Value("string"),
            "ct_sha256": Value("string"),
            "seg_file": Value("string"),
            "seg_sha256": Value("string"),
        }
    )


def settings() -> dict:
    return {
        "opening": list(OPENING.shape),
        "connectivity": 8,
        "agreement_connectivity": 4,
        "min_component_px": MIN_COMPONENT_PX,
        "min_lesion_mm2": MIN_LESION_MM2,
        "max_second_ratio": MAX_SECOND_RATIO,
        "reported_ratios": list(REPORTED_RATIOS),
        "body_hu": BODY_HU,
        "lung_air_hu": LUNG_AIR_HU,
        "lung_min_mm2": LUNG_MIN_MM2,
        "lung_closing_mm": LUNG_CLOSING_MM,
        "leak_margin_mm": LEAK_MARGIN_MM,
        "min_near_lung_share": MIN_NEAR_LUNG_SHARE,
        "min_spacing_mm": MIN_SPACING_MM,
        "window_hu": list(WINDOW_HU),
        "canvas": CANVAS,
        "jpeg_quality": JPEG_QUALITY,
        "iou_threshold": IOU_THRESHOLD,
        "folds": FOLDS,
        "fixed_boxes": FIXED_BOXES,
        "fixed_grid_step": FIXED_GRID_STEP,
        "top_k": TOP_K,
        "detectors": list(DETECTORS),
        "sweep_bands_hu": [list(band) for band in SWEEP_BANDS_HU],
        "sweep_erosions_mm": list(SWEEP_EROSIONS_MM),
        "ring_mm": RING_MM,
        "tissue_hu": TISSUE_HU,
        "salt": SALT,
        "split_shares": SPLIT_SHARES,
        "question": QUESTION,
    }


def run_assemble(work: Path, out: Path, workers: int) -> None:
    from datasets import Dataset

    files = manifest(work)
    volumes = volume_ids(files)
    metas = {v: json.loads((work / "stage" / f"{v}.json").read_text()) for v in volumes}
    started = time.time()
    with ProcessPoolExecutor(workers) as pool:
        pool_records = [r for part in pool.map(slice_records, [(v, str(work)) for v in volumes]) for r in part]
    for rid, record in enumerate(pool_records):
        record["rid"] = rid
    print(f"keys and lung masks for {len(pool_records)} staged slices in {time.time() - started:.0f}s", flush=True)

    fold_of = assign_folds(sorted({patient_id(v) for v in volumes}))
    sweeps = {ratio: select(pool_records, ratio, fold_of) for ratio in REPORTED_RATIOS}
    chosen = sweeps[MAX_SECOND_RATIO]
    tasks = chosen["tasks"]

    by_volume = defaultdict(list)
    for t in tasks:
        by_volume[t["volume"]].append(t["canonical_z"])
    started = time.time()
    with ProcessPoolExecutor(workers) as pool:
        finished = dict(
            zip(sorted(by_volume), pool.map(finish_volume, [(v, by_volume[v], str(work)) for v in sorted(by_volume)]))
        )
    print(f"detectors and images for {len(tasks)} tasks in {time.time() - started:.0f}s", flush=True)

    split_of = assign_splits(sorted({t["patient"] for t in tasks}))
    rows_by_split: dict[str, list[dict]] = {split: [] for split in SPLITS}
    variant_ranks: dict[str, dict[str, int]] = {}
    for t in tasks:
        meta = metas[t["volume"]]
        extra = finished[t["volume"]][t["canonical_z"]]
        ranks, variants = detector_ranks(extra["detections"], t["box_px"])
        hits = [r for r in ranks.values() if r]
        source_id = f"{t['volume']}:{t['slice_index']}"
        variant_ranks[source_id] = variants
        rows_by_split[split_of[t["patient"]]].append(
            {
                "task_id": task_id(source_id),
                "source_id": source_id,
                "group_id": t["patient"],
                "case_id": t["patient"],
                "rank": -1,
                "question": QUESTION,
                "answer": ", ".join(str(v) for v in t["box_px"]),
                "image": {"bytes": extra["jpeg"], "path": None},
                "width": CANVAS,
                "height": CANVAS,
                "box_px": t["box_px"],
                "box_ct": t["box_ct"],
                "areas_mm2": t["areas_mm2"],
                "n_components": t["n_components"],
                "ratio_second": t["ratio_second"],
                "lesion_lung_share": t["lesion_lung_share"],
                "lesion_near_lung_share": t["lesion_near_lung_share"],
                "lesion_grey": t["lesion_grey"],
                "lesion_contrast": t["lesion_contrast"],
                "ring_tissue_share": t["ring_tissue_share"],
                "guess_max_iou": max(chosen["guesses"][t["rid"]].values()),
                "slice_index": t["slice_index"],
                "num_slices": meta["shape"][2],
                "pixel_spacing_mm": meta["zooms_mm"][:2],
                "slice_thickness_mm": meta["zooms_mm"][2],
                "det_top1_hit": any(r == 1 for r in hits),
                "det_top3_hit": any(r <= 3 for r in hits),
                "det_top5_hit": any(r <= TOP_K for r in hits),
                **{f"det_rank_{name}": rank for name, rank in ranks.items()},
                "volume_id": t["volume"],
                "mirror_revision": MIRROR_REVISION,
                "ct_file": meta["ct_file"],
                "ct_sha256": meta["ct_sha256"],
                "seg_file": meta["seg_file"],
                "seg_sha256": meta["seg_sha256"],
            }
        )
    configs = {"tasks": {}, "hard": {}}
    for split, rows in rows_by_split.items():
        rows.sort(key=lambda r: r["task_id"])
        random.Random(f"{SALT}:rank:{split}").shuffle(rows)
        for rank, row in enumerate(rows):
            row["rank"] = rank
        configs["tasks"][split] = rows
        hard = [dict(row) for row in rows if not row["det_top5_hit"]]
        for rank, row in enumerate(hard):
            row["rank"] = rank
        configs["hard"][split] = hard

    if out.exists():
        shutil.rmtree(out)
    for config, splits in configs.items():
        (out / config).mkdir(parents=True)
        for split, rows in splits.items():
            Dataset.from_list(rows, features=features()).to_parquet(out / config / f"{split}-00000-of-00001.parquet")

    report = build_report(work, files, volumes, metas, pool_records, sweeps, fold_of, split_of, configs, variant_ranks)
    (out / "build_report.json").write_text(json.dumps(report, indent=1, sort_keys=True))
    (out / "README.md").write_text(dataset_card(report, None))
    summary = {config: {split: report["configs"][config][split] for split in SPLITS} for config in CONFIGS}
    print(json.dumps(summary, indent=1))


def build_report(work, files, volumes, metas, pool_records, sweeps, fold_of, split_of, configs, variant_ranks) -> dict:
    import datasets
    import pyarrow

    chosen = sweeps[MAX_SECOND_RATIO]
    task_rows = [row for split in SPLITS for row in configs["tasks"][split]]
    per_volume = Counter(row["volume_id"] for row in task_rows)
    # Rows the first three detectors miss at top 5, i.e. the hard config before the sweep detector existed.
    missed_by_three = [row for row in task_rows if not any(1 <= row[f"det_rank_{n}"] <= TOP_K for n in DETECTORS[:3])]
    abutting = {
        config: {split: sum(is_dense_against_tissue(row) for row in rows) for split, rows in configs[config].items()}
        for config in CONFIGS
    }
    report = {
        "partial": False,
        "source": {
            "mirror": MIRROR,
            "revision": MIRROR_REVISION,
            "manifest_sha256": MANIFEST_SHA256,
            "files": {name: {"size": f["size"], "sha256": f["sha256"]} for name, f in sorted(files.items())},
            "side_files_sha256": SIDE_FILES,
            "checks": {
                "volumes": len(volumes),
                "official_training_list_matches": True,
                "ct_and_mask_geometry_agree": len(volumes),
                "mask_labels": "{0, 1}",
                "raw_axcodes": dict(Counter(m["raw_axcodes"] for m in metas.values())),
                "in_plane_shape": dict(Counter(f"{m['shape'][0]}x{m['shape'][1]}" for m in metas.values())),
                "slice_spacing_mm": dict(Counter(f"{m['zooms_mm'][2]:g}" for m in metas.values())),
                "pixel_spacing_mm_range": [
                    min(m["zooms_mm"][0] for m in metas.values()),
                    max(m["zooms_mm"][0] for m in metas.values()),
                ],
                "total_slices": sum(m["shape"][2] for m in metas.values()),
                "slices_with_lesion": sum(sum(1 for n, _ in m["per_slice"] if n) for m in metas.values()),
            },
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "nibabel": nib.__version__,
            "pillow": PIL.__version__,
            "datasets": datasets.__version__,
            "pyarrow": pyarrow.__version__,
        },
        "settings": settings(),
        "seeds": {
            "task_id": f"sha1('{SALT}:' + source_id)[:12]",
            "folds": f"random.Random('{SALT}:folds').shuffle(sorted patients); fold = position % {FOLDS}",
            "splits": f"random.Random('{SALT}:splits').shuffle(sorted patients); test first, then validation",
            "rank": f"random.Random('{SALT}:rank:<split>').shuffle(rows sorted by task_id)",
        },
        "filter_counts": chosen["counts"],
        "ratio_sweep": {
            f"{ratio:g}": {"counts": sweep["counts"], "tasks": len(sweep["tasks"])} for ratio, sweep in sweeps.items()
        },
        "guess_filter": {
            "qualifying_slices": chosen["qualifying"],
            "leak_rule": chosen["leak_rule"],
            "passed_by_policy": chosen["passes"],
            "folds": chosen["folds"],
            "fold_of_patient": fold_of,
        },
        "detectors": {
            name: {f"top{k}": sum(1 <= row[f"det_rank_{name}"] <= k for row in task_rows) for k in (1, 3, 5)}
            for name in DETECTORS
        }
        | {"any": {f"top{k}": sum(row[f"det_top{k}_hit"] for row in task_rows) for k in (1, 3, 5)}},
        "sweep_variants": {
            "rows_missed_by_blob_dense_outlier": len(missed_by_three),
            "top5_on_all_tasks": {
                name: sum(1 <= variant_ranks[row["source_id"]][name] <= TOP_K for row in task_rows)
                for name in sorted(next(iter(variant_ranks.values())))
            },
            "top5_on_rows_missed_by_blob_dense_outlier": {
                name: sum(1 <= variant_ranks[row["source_id"]][name] <= TOP_K for row in missed_by_three)
                for name in sorted(next(iter(variant_ranks.values())))
            },
        },
        "dense_lesion_against_tissue": {
            "rule": f"lesion_grey above the grey of {TISSUE_HU:g} HU and ring_tissue_share above 0.5",
            "rows": abutting,
        },
        "low_contrast_rows": {
            "rule": "abs(lesion_contrast) <= 10 grey levels",
            "tasks": sum(abs(row["lesion_contrast"]) <= 10 for row in task_rows),
        },
        "configs": {
            config: {
                split: {
                    "tasks": len(rows),
                    "cases": len({r["case_id"] for r in rows}),
                    "groups": len({r["group_id"] for r in rows}),
                }
                for split, rows in splits.items()
            }
            for config, splits in configs.items()
        },
        "tasks_per_volume": {v: per_volume.get(v, 0) for v in volumes},
        "tasks_per_volume_histogram": dict(sorted(Counter(per_volume.get(v, 0) for v in volumes).items())),
        "split_membership": {split: sorted(p for p, s in split_of.items() if s == split) for split in SPLITS},
        "pool_slices": len(pool_records),
    }
    return report


# --------------------------------------------------------------------------------------
# Dataset card
# --------------------------------------------------------------------------------------
CARD = """---
license: cc-by-4.0
language:
- en
pretty_name: covid-lesion-box
size_categories:
- n<1K
task_categories:
- object-detection
- visual-question-answering
tags:
- medical
- radiology
- chest-ct
- covid-19
- lesion
- verifiers
configs:
- config_name: tasks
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

# covid-lesion-box

Each row is one task: one axial chest CT slice in a lung window, from a patient with RT-PCR-confirmed COVID-19, and
one answer, the box around the largest COVID-19 lung lesion on that slice. The answer is `x0, y0, x1, y1` on a
0 to 1000 canvas across the image width and height. The reward is 1 when the box overlaps the key box with an
intersection over union (IoU) of at least 0.5, else 0. This is the data of the `covid-lesion-box`
[Verifiers](https://github.com/PrimeIntellect-ai/verifiers) environment.

- `tasks` holds every slice that passes the key rules and that no blind or prior box passes: {n_tasks} tasks from
  {n_patients} patients.
- `hard` holds the `tasks` rows that none of four cheap lesion detectors (one of them a sweep over 18 parameter
  settings) boxes within its top 5 boxes: {n_hard} tasks. It uses the same splits.

## Source and licence

The slices and keys come from the 199 training volumes of the
[COVID-19-20 Lung CT Lesion Segmentation Challenge](https://covid-segmentation.grand-challenge.org/Data/)
(Roth et al., [Medical Image Analysis 82, 102605, 2022](https://doi.org/10.1016/j.media.2022.102605)). The CT scans
are from the TCIA collection [CT Images in COVID-19](https://doi.org/10.7937/TCIA.2020.GQRY-NC81) (CC BY 4.0); the
lesion masks are CC0. This dataset is released under CC BY 4.0. Please cite:

- An, P., Xu, S., Harmon, S. A., Turkbey, E. B., Sanford, T. H., Amalou, A., Kassin, M., Varble, N., Blain, M.,
  Anderson, V., Patella, F., Carrafiello, G., Turkbey, B. T., & Wood, B. J. (2020). CT Images in COVID-19 [Data set].
  The Cancer Imaging Archive. <https://doi.org/10.7937/TCIA.2020.GQRY-NC81>
- Harmon, S. A., Sanford, T. H., Xu, S., Turkbey, E. B., et al. (2020). Artificial intelligence for the detection of
  COVID-19 pneumonia on chest CT using multinational datasets. Nature Communications, 11, 4080.
  <https://doi.org/10.1038/s41467-020-17971-2>
- Roth, H. R., Xu, Z., Tor-Diez, C., Sanchez Jacob, R., Zember, J., Molto, J., et al. (2022). Rapid artificial
  intelligence solutions in a pandemic: The COVID-19-20 Lung CT Lesion Segmentation Challenge. Medical Image
  Analysis, 82, 102605. <https://doi.org/10.1016/j.media.2022.102605>

The files came through a third-party mirror, [`{mirror}`](https://huggingface.co/datasets/{mirror}) at commit
`{revision}`, because the TCIA collection could not be pulled from NBIA. The build checks the mirror against the
challenge description: its 199 volume ids equal the official training list in the mirror's
`COVID-19-20_TrainValidation.xlsx`, every CT and mask agree in shape and affine, and the masks hold only 0 and 1.
`build_report.json` records the size and SHA-256 of every source file.

**Changes made:** volumes were reoriented with nibabel to the closest canonical orientation, and slices were shown in
radiological convention (anterior up, the patient's right on the image left), mapped to the lung window
-1350 to 150 HU, resized from 512 x 512 to 1000 x 1000 (bicubic) and saved as grayscale baseline JPEG (quality 95)
without metadata. Masks were reduced to one box per slice. No mask was edited.

## The key

The masks began as a model segmentation that radiologists corrected (three board-certified radiologists, as the
challenge paper describes); the paper reports a human inter-observer Dice of 0.70 +/- 0.17, so the keys carry
annotation noise. On each slice:

- lesion components are the 8-connected components of the mask after a 3 x 3 binary opening, ignoring components
  under {min_px} px;
- the key box is the bounding box of the largest component in slice pixels (`box_ct`), mapped to the canvas and
  rounded outward to whole units (`box_px`, also the `answer`).

A slice qualifies when its largest component covers at least {min_mm2:g} mm2, the second-largest is at most
{ratio:g} times the largest, the largest does not touch the image border, the key box and the ratio rule come out the
same with 4-connected components (two blobs that touch only at a corner make the key ambiguous), and at least
{near:.0%} of the largest component lies within
{margin:g} mm of a simple lung mask of the slice. The lung mask is air below {air:g} HU inside the body (the largest
region above {body:g} HU, holes filled); its two largest components are each closed with a {closing:g} mm disk and
hole-filled. The margin exists because dense consolidation against the pleura is lung, but no air threshold catches
it: with no margin the rule removed {no_margin_hint}. The shares inside the mask (`lesion_lung_share`) and within the
margin (`lesion_near_lung_share`) are both stored.

From each volume the build takes as many qualifying slices as it can, as long as they lie at least {spacing:g} mm
apart; among sets of that size it takes the one with the largest total lesion area. (A greedy pass by lesion area
keeps about 11% fewer slices under the same rule.) Several slices of one patient are correlated, so splits keep each
patient in one split and intervals should cluster by patient (`case_id`).

## Slices that a guess passes are dropped

A slice is dropped from both configs when any of these boxes reaches IoU 0.5 with its key: the box of the whole lung
mask, the box of either lung, or any of five fixed boxes. The fixed boxes are cross-fitted: patients are split into
{folds} folds, and each fold gets five boxes chosen greedily on the key boxes of the other nine folds (the first is
the best single fixed box; candidates are a {grid}-unit grid and every training key box).

{guess_table}

## Counts at every step

{counts_table}

The second-component ratio decides how many slices survive. The same steps at looser ratios:

{ratio_table}

Tasks per volume:

{per_volume}

## Cheap detectors and the hard config

Four detectors propose up to five boxes each, ranked by area, from the HU clipped to the lung window:

- `blob`: the design-study scout's lesion-like blob detector, replicated: -700 to -100 HU after a 1 px Gaussian,
  inside its own lung mask eroded by 6 px, opened with a 2 px disk, components of at least 40 px.
- `dense`: -500 to +100 HU after a 1 mm Gaussian, inside the build's lung mask eroded by 2 mm, opened with a 1.5 mm
  disk, components of at least 30 mm2.
- `outlier`: at least 200 HU above the slice's median lung density after a 2 mm Gaussian, inside the lung mask eroded
  by 3 mm, opened with a 1.5 mm disk, components of at least 30 mm2.
- `sweep`: the blob idea re-run with 18 settings, every pair of the HU bands {sweep_bands} and lung-mask erosions of
  {sweep_erosions} mm, each after a 1 mm Gaussian and a 1.5 mm opening, components of at least 20 mm2. Each setting
  proposes its own five boxes; the detector's rank is the best rank over the settings.

`det_rank_<name>` is the rank of a detector's first box that reaches IoU 0.5 (0 for none in the top 5), and
`det_top1_hit`, `det_top3_hit`, `det_top5_hit` say whether any detector got there. Rows with `det_top5_hit` false form
the `hard` config. These detectors are a lower bound on what a script can do; a trained detector would solve more.

{detector_table}

Why the sweep: the first three detectors miss {missed_three} of the {n_tasks} tasks at top 5, but a single
re-parameterised band ({best_variant}) boxes {best_variant_hits} of those {missed_three} rows within its own top 5, and
the 18 settings together box {sweep_on_missed}. Without the sweep, `hard` would only be hard for three particular
scripts. The settings were fixed as a grid before their hits were counted. A detector outside this family can still
box some `hard` rows; the baseline table below includes one such held-out detector.

## Splits

By patient, seeded: about 65% of patients to train, 10% to validation and 25% to test (only 199 patients, so test
takes a larger share). `build_report.json` lists the patients of each split.

{split_table}

## Baselines

{baselines}

## Columns

{columns_table}

## Limitations

- Not for clinical use.
- All 199 patients are RT-PCR positive, so no PCR label enters the task, and every slice shows lesions.
- The keys are corrected model segmentations with reported inter-observer Dice of 0.70 +/- 0.17. The IoU threshold of
  0.5 allows for that noise, but some keys are still debatable.
- The lung mask and the 30 mm leak margin are simple rules. A slice can still show a key whose extent the lung window
  hides: dense consolidation against the heart, the chest wall, the diaphragm or the spleen has the grey of the organ
  beside it. {abutting} rows ({abutting_hard} of them in `hard`) have a dense lesion (`lesion_grey` above the grey of
  {tissue_hu:g} HU) with more than half of its {ring_mm:g} mm ring as dense (`ring_tissue_share` above 0.5). A review
  of the 21 rows whose mean lesion HU is above {tissue_hu:g} with the same ring rule found 8 whose lesion cannot be
  told apart from the organ beside it and 13 visible consolidations against the pleura or mediastinum. No simple rule
  separated the two groups, so no row was dropped; filter on these columns to remove them.
- Faint keys: `lesion_contrast` (the mean grey inside the lesion minus that of its ring, which holds lung and any
  tissue it touches) is within 10 grey levels of 0 in {faint} rows; many of them are faint ground glass.
- A visual review of 28 test tasks (the first 12 of `tasks` and 16 more of `hard`, key drawn on a copy) found every key
  box on a lung opacity. The boxed lesion was clearly visible as the largest in 5 of the 12 `tasks` rows and in 7 of
  the 16 `hard` rows, and faint or subtle in the rest.
- The cheap detectors and fixed boxes set lower bounds on what scripts and priors do. No language model has been run
  on these tasks.
- The images came through a third-party mirror; the build pins its commit and every file's SHA-256.

Built by `generators/covid-lesion-box/build_dataset.py` (salt `{salt}`). `build_report.json` holds the settings, the
counts, the cross-fitted fixed boxes, the split membership, the source checksums and the library versions.
"""


COLUMNS = [
    ("`task_id`", "first 12 hex digits of sha1(salt + `source_id`); says nothing about the key"),
    ("`source_id`", "`<volume id>:<slice index>`"),
    ("`group_id`, `case_id`", "the patient (volume id without its series suffix); splits and intervals use it"),
    ("`rank`", "position in the split's seeded order"),
    ("`question`", "the exact prompt text"),
    ("`answer`", "content of the expected `Answer:` line: `x0, y0, x1, y1` on the 0 to 1000 canvas"),
    ("`image`", "the 1000 x 1000 grayscale JPEG the model sees"),
    ("`width`, `height`", "1000, 1000"),
    ("`box_px`", "key box on the canvas `[x0, y0, x1, y1]`, integers, rounded outward"),
    ("`box_ct`", "key box in slice pixels of the displayed slice, pixel edges (`x1`, `y1` exclusive)"),
    ("`areas_mm2`", "areas of all components on the slice, largest first"),
    ("`n_components`", "number of components (at least {min_px} px)"),
    ("`ratio_second`", "second-largest area over the largest (0 with one component)"),
    ("`lesion_lung_share`", "share of the largest component inside the lung mask"),
    (
        "`lesion_near_lung_share`",
        "share of the largest component within {margin:g} mm of the lung mask (filtered at {near:.0%})",
    ),
    ("`lesion_grey`", "mean lung-window grey (0 to 255, at slice resolution) of the largest component"),
    (
        "`lesion_contrast`",
        "`lesion_grey` minus the mean grey of the non-lesion pixels within {ring_mm:g} mm outside the component",
    ),
    ("`ring_tissue_share`", "share of those ring pixels denser than {tissue_hu:g} HU"),
    ("`guess_max_iou`", "highest IoU any dropped-if-passing guess box reached (below 0.5)"),
    ("`slice_index`", "index of the slice along the third axis of the source NIfTI file"),
    ("`num_slices`", "slices in the volume"),
    ("`pixel_spacing_mm`", "`[x, y]` pixel spacing"),
    ("`slice_thickness_mm`", "slice spacing of the volume"),
    (
        "`det_top1_hit`, `det_top3_hit`, `det_top5_hit`",
        "whether any detector reaches IoU 0.5 within its top 1, 3 or 5 boxes",
    ),
    (
        "`det_rank_blob`, `det_rank_dense`, `det_rank_outlier`, `det_rank_sweep`",
        "rank of each detector's first box that reaches IoU 0.5, 0 for none in the top 5 (`sweep`: best over its settings)",
    ),
    ("`volume_id`, `mirror_revision`, `ct_file`, `ct_sha256`, `seg_file`, `seg_sha256`", "provenance"),
]


def markdown_table(header: list[str], rows: list[list]) -> str:
    """A table with aligned pipes (markdownlint MD060, aligned style)."""
    cells = [[str(c) for c in header]] + [[str(c) for c in row] for row in rows]
    widths = [max(3, *(len(row[i]) for row in cells)) for i in range(len(header))]

    def line(row: list[str]) -> str:
        return "| " + " | ".join(c.ljust(w) for c, w in zip(row, widths)) + " |"

    return "\n".join([line(cells[0]), line(["-" * w for w in widths]), *(line(row) for row in cells[1:])])


def baseline_table(baselines: dict | None) -> str:
    if baselines is None:
        return "Not yet computed: run `scripts/covid-lesion-box/baselines.py` and re-render with `--card-only --baselines`."
    columns = baselines["columns"]
    rows = [[row["policy"], row["k"]] + [row["cells"][c] for c in columns] for row in baselines["rows"]]
    return (
        baselines["intro"]
        + "\n\n"
        + markdown_table(["policy", "attempts"] + columns, rows)
        + "\n\n"
        + baselines["notes"]
    )


def dataset_card(report: dict, baselines: dict | None) -> str:
    s = report["settings"]
    counts = report["filter_counts"]
    configs = report["configs"]
    guess = report["guess_filter"]
    passed = guess["passed_by_policy"]
    n = guess["qualifying_slices"]
    guess_table = markdown_table(
        ["guess policy (on the qualifying slices)", "slices it passes", "share"],
        [
            ["whole-lung box", passed["lung"], f"{100 * passed['lung'] / n:.1f}%"],
            ["either lung's box", passed["one_lung"], f"{100 * passed['one_lung'] / n:.1f}%"],
            ["best fixed box, cross-fitted (pass@1)", passed["fixed_1"], f"{100 * passed['fixed_1'] / n:.1f}%"],
            ["five fixed boxes, cross-fitted (pass@5)", passed["fixed_5"], f"{100 * passed['fixed_5'] / n:.1f}%"],
        ],
    )
    checks = report["source"]["checks"]
    staged = counts[0]["slices"]
    lead = [
        ["all slices of the 199 volumes", checks["total_slices"], 0, checks["volumes"]],
        [
            "with any lesion pixel",
            checks["slices_with_lesion"],
            checks["total_slices"] - checks["slices_with_lesion"],
            "",
        ],
        [
            f"opened mask at least {s['min_lesion_mm2']:g} mm2 (staged)",
            staged,
            checks["slices_with_lesion"] - staged,
            counts[0]["volumes"],
        ],
    ]
    counts_table = markdown_table(
        ["step", "slices", "removed", "volumes"],
        lead + [[c["step"], c["slices"], c["removed"], c["volumes"]] for c in counts[1:]],
    )
    sweep = report["ratio_sweep"]
    # Step positions in ``select``: 3 = ratio rule, 6 = leak rule (qualifying), 10 = last guess policy.
    ratio_rows = [
        [ratio] + [sweep[ratio]["counts"][i]["slices"] for i in (3, 6, 10)] + [sweep[ratio]["tasks"]]
        for ratio in sorted(sweep, key=float, reverse=True)
    ]
    ratio_table = markdown_table(
        [
            "max second/largest ratio",
            "slices passing the ratio",
            "qualifying slices",
            "after the guess filter",
            "tasks after spacing",
        ],
        ratio_rows,
    )
    det = report["detectors"]
    total = sum(configs["tasks"][split]["tasks"] for split in SPLITS)
    detector_table = markdown_table(
        ["detector", "top-1", "top-3", "top-5"],
        [
            [name] + [f"{det[name][f'top{k}']} ({100 * det[name][f'top{k}'] / total:.1f}%)" for k in (1, 3, 5)]
            for name in [*DETECTORS, "any"]
        ],
    )
    split_table = markdown_table(
        ["config", "split", "tasks", "cases (patients)", "groups (patients)"],
        [
            [c, split, configs[c][split]["tasks"], configs[c][split]["cases"], configs[c][split]["groups"]]
            for c in CONFIGS
            for split in SPLITS
        ],
    )
    variants = report["sweep_variants"]
    on_missed = variants["top5_on_rows_missed_by_blob_dense_outlier"]
    best_variant = max(sorted(on_missed), key=lambda name: on_missed[name])
    low, high, erosion = best_variant.split(":")
    abutting = report["dense_lesion_against_tissue"]["rows"]
    hist = report["tasks_per_volume_histogram"]
    leak = guess["leak_rule"]
    no_margin = (
        f"{leak['removed_without_margin']} of {leak['slices_before_leak_rule']} slices "
        f"({100 * leak['removed_without_margin'] / leak['slices_before_leak_rule']:.0f}%), against "
        f"{leak['removed_with_margin']} with it; in a review of 24 slices flagged without the margin, nearly all were "
        "real consolidations"
    )
    return CARD.format(
        n_tasks=total,
        n_patients=sum(configs["tasks"][split]["groups"] for split in SPLITS),
        n_hard=sum(configs["hard"][split]["tasks"] for split in SPLITS),
        mirror=report["source"]["mirror"],
        revision=report["source"]["revision"],
        min_px=s["min_component_px"],
        min_mm2=s["min_lesion_mm2"],
        ratio=s["max_second_ratio"],
        near=s["min_near_lung_share"],
        margin=s["leak_margin_mm"],
        air=s["lung_air_hu"],
        body=s["body_hu"],
        closing=s["lung_closing_mm"],
        no_margin_hint=no_margin,
        spacing=s["min_spacing_mm"],
        folds=s["folds"],
        grid=s["fixed_grid_step"],
        guess_table=guess_table,
        counts_table=counts_table,
        ratio_table=ratio_table,
        per_volume=markdown_table(["tasks from the volume", "volumes"], [[k, v] for k, v in hist.items()]),
        detector_table=detector_table,
        sweep_bands=", ".join(f"{a:g} to {b:g}" for a, b in s["sweep_bands_hu"]),
        sweep_erosions=", ".join(f"{e:g}" for e in s["sweep_erosions_mm"]),
        missed_three=variants["rows_missed_by_blob_dense_outlier"],
        best_variant=f"{low} to {high} HU inside the lung mask eroded by {erosion} mm",
        best_variant_hits=on_missed[best_variant],
        sweep_on_missed=variants["rows_missed_by_blob_dense_outlier"]
        - sum(configs["hard"][split]["tasks"] for split in SPLITS),
        abutting=sum(abutting["tasks"].values()),
        abutting_hard=sum(abutting["hard"].values()),
        tissue_hu=s["tissue_hu"],
        ring_mm=s["ring_mm"],
        faint=report["low_contrast_rows"]["tasks"],
        split_table=split_table,
        baselines=baseline_table(baselines),
        salt=s["salt"],
        columns_table=markdown_table(
            ["column", "meaning"],
            [
                [
                    name,
                    meaning.format(
                        min_px=s["min_component_px"],
                        margin=s["leak_margin_mm"],
                        near=s["min_near_lung_share"],
                        ring_mm=s["ring_mm"],
                        tissue_hu=s["tissue_hu"],
                    ),
                ]
                for name, meaning in COLUMNS
            ],
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="~/covid-lesion-box", help="Downloads, stage and output root.")
    parser.add_argument("--out", help="Dataset directory to write (default: <work-dir>/dataset).")
    parser.add_argument("--workers", type=int, default=2, help="Worker processes for staging and assembling.")
    parser.add_argument("--stage-only", action="store_true", help="Download and stage, then stop.")
    parser.add_argument("--card-only", action="store_true", help="Re-render README.md from build_report.json.")
    parser.add_argument("--baselines", help="baselines.json from scripts/covid-lesion-box/baselines.py, for the card.")
    args = parser.parse_args()
    work = Path(args.work_dir).expanduser()
    out = Path(args.out).expanduser() if args.out else work / "dataset"
    if args.card_only:
        report = json.loads((out / "build_report.json").read_text())
        baselines = json.loads(Path(args.baselines).read_text()) if args.baselines else None
        (out / "README.md").write_text(dataset_card(report, baselines))
        return
    files = manifest(work)
    volumes = volume_ids(files)
    side_files(work)
    official = official_training_ids(work / "download" / "root" / "COVID-19-20_TrainValidation.xlsx")
    assert official == volumes, "the mirror's volumes are not the official training list"
    run_stage(work, files, volumes, args.workers)
    if not args.stage_only:
        run_assemble(work, out, args.workers)


if __name__ == "__main__":
    sys.exit(main())
