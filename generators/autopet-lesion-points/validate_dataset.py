# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy>=2.1",
#     "pillow>=11.0",
#     "pyarrow>=17.0",
#     "pydicom>=3.0",
#     "scipy>=1.14",
# ]
#
# [tool.uv]
# exclude-newer = "2026-11-01T00:00:00Z"
# ///
"""Validate a built ``autopet-lesion-points`` dataset against its sources.

    uv run generators/autopet-lesion-points/validate_dataset.py --work-dir ~/autopet-build

This script does not import ``build_dataset.py``. It rebuilds every key from the SEG zips (lesion masks) and the PET
cache (the SUV projections and the defacing blank the builder took from each PET zip, whose SHA-256 it records):

- lesion components, their projections at the task's angle, the merge and ambiguity rules, the distance to the blank,
  the visibility rule, the rendered JPEG (byte for byte), the target masks, centroids and the answer;
- the patient split, the set of tasks (every study and angle that passes the rules, minus the guessable ones the build
  report lists), the ``hard`` config, ranks, ids and the prompt;
- the image format (baseline JPEG, greyscale, no EXIF or comment) and the detector flags (with the shared
  ``detectors.py``);
- the environment's scorer: the gold reply scores 1 and near misses score 0, and no blind fixed set from the build
  report passes a kept task.

``--quick`` checks only the test split and skips the whole-dataset checks (used by ``mutation_test.py``). The script
prints ``FAIL <check>: <detail>`` for every problem and exits non-zero if there is any.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
import multiprocessing
import sys
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import detectors
import numpy as np
import pyarrow.parquet as pq
import pydicom
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

SALT = "autopet-lesion-points-v1"
ANGLES = (0, 30, 60, 90, 120, 150)
HEIGHT = 960
SUV_WINDOW = 8.0
MAX_TARGETS = 8
MERGE_MM = 6.5
DEPTH_GAP_MM = 20.0
BLANK_MARGIN_MM = 20.0
RING = (5.0, 15.0)
RING_EXCLUDE = 5.0
MIN_CONTRAST, MIN_RATIO = 1.0, 1.3
SMOOTH_MM = 2.0
N = 400
SPLITS = ("train", "validation", "test")
CONFIGS = ("tasks", "hard")
SHARES = {"test": 0.2, "validation": 0.1}
FOLDS = 5
TEMPLATE = (
    "This is a maximum-intensity projection of a whole-body FDG PET scan of a patient with melanoma, lung cancer or "
    "lymphoma, viewed {view}; darker means more FDG uptake, and image content above the base of the neck may be "
    "blanked out for privacy. Mark the centre of every malignant FDG-avid lesion; lesions that overlap, touch or lie "
    "within about 6 mm of each other in the image count as one (one image pixel is {mm} mm). End your reply with a "
    "line of the form Answer: [[x, y], ...] with one [x, y] per lesion, where x and y run from 0 to 1000 across the "
    "image width and height (0, 0 is the top-left corner)."
)
SPAWN = multiprocessing.get_context("spawn")

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "autopet_scoring", ROOT / "environments/autopet-lesion-points/autopet_lesion_points/scoring.py"
)
scoring = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = scoring
_spec.loader.exec_module(scoring)


def view(angle: int) -> str:
    if angle == 0:
        return "from the front"
    return f"from a direction turned {angle} degrees from the front toward the patient's left (90 degrees is a left side view)"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def dicom_set_sha(path: Path) -> str:
    """SHA-256 over the sorted SHA-256 values (one hex value per line) of the ``.dcm`` files in a series zip. The zip's
    own SHA-256 changes with every download because NBIA stamps the entries with the download time."""
    with zipfile.ZipFile(path) as archive:
        digests = sorted(sha(archive.read(n)) for n in archive.namelist() if n.endswith(".dcm"))
    return sha("".join(f"{d}\n" for d in digests).encode())


def hashed(items, purpose: str) -> list:
    return sorted(items, key=lambda i: sha(f"{SALT}:{purpose}:{i}".encode()))


# --------------------------------------------------------------------------------------
# Independent rebuild of one study
# --------------------------------------------------------------------------------------
def seg_frames(path: Path) -> tuple[dict[float, list[tuple[np.ndarray, np.ndarray]]], tuple, float, tuple]:
    """SEG voxels per slice position as patient (x, y) coordinates of the set pixels, the pixel spacing, the slice
    spacing, and the patient (x, y) of the field-of-view corner with the smallest x and y."""
    with zipfile.ZipFile(path) as archive:
        (name,) = [n for n in archive.namelist() if n.endswith(".dcm")]
        ds = pydicom.dcmread(io.BytesIO(archive.read(name)))
    shared = ds.SharedFunctionalGroupsSequence[0]
    row_mm, col_mm = (float(v) for v in shared.PixelMeasuresSequence[0].PixelSpacing)
    iop = [float(v) for v in shared.PlaneOrientationSequence[0].ImageOrientationPatient]
    frames = ds.pixel_array.reshape(-1, ds.Rows, ds.Columns)
    out: dict[float, list] = defaultdict(list)
    corners = set()
    for k, group in enumerate(ds.PerFrameFunctionalGroupsSequence):
        position = [float(v) for v in group.PlanePositionSequence[0].ImagePositionPatient]

        def patient(r, c):
            return (
                position[0] + c * col_mm * iop[0] + r * row_mm * iop[3],
                position[1] + c * col_mm * iop[1] + r * row_mm * iop[4],
            )

        r, c = np.nonzero(frames[k])
        out[round(position[2], 3)].append(patient(r, c))
        xs, ys = patient(np.array([0, 0, ds.Rows - 1, ds.Rows - 1]), np.array([0, ds.Columns - 1, 0, ds.Columns - 1]))
        corners.add((round(float(xs.min()), 3), round(float(ys.min()), 3)))
    (corner,) = corners
    return out, (row_mm, col_mm), float(shared.PixelMeasuresSequence[0].SpacingBetweenSlices), corner


def lesion_volume(frames, z: list[float], origin: tuple[float, float], spacing: tuple[float, float]) -> np.ndarray:
    volume = np.zeros((len(z), N, N), bool)
    index = {round(v, 3): i for i, v in enumerate(z)}
    for position, parts in frames.items():
        for x, y in parts:
            cols = np.rint((x - origin[0]) / spacing[1]).astype(int)
            rows = np.rint((y - origin[1]) / spacing[0]).astype(int)
            volume[index[position], rows, cols] = True
    return volume


def rays(angle: int) -> tuple[np.ndarray, np.ndarray]:
    """Sampled (row, col) in the axial plane for image column j (first index) and depth d (second index)."""
    t = math.radians(angle)
    cos, sin = round(math.cos(t), 12), round(math.sin(t), 12)
    c = (N - 1) / 2
    j = (np.arange(N) - c)[:, None]
    d = (np.arange(N) - c)[None, :]
    return c + j * sin + d * cos, c + j * cos - d * sin


def nearest(rows: np.ndarray, cols: np.ndarray, plane: np.ndarray, fill=0) -> np.ndarray:
    r, c = np.rint(rows).astype(int), np.rint(cols).astype(int)
    inside = (r >= 0) & (r < N) & (c >= 0) & (c < N)
    return np.where(inside, plane[np.clip(r, 0, N - 1), np.clip(c, 0, N - 1)], fill)


def targets_of(labels: np.ndarray, count: int, angle: int, slice_mm: float, col_mm: float) -> list[dict]:
    rows, cols = rays(angle)
    shadow = np.zeros((count, labels.shape[0], N), bool)
    for k in range(labels.shape[0]):
        if labels[k].any():
            seen = nearest(rows, cols, labels[k])
            for lab in np.unique(seen[seen > 0]):
                shadow[lab - 1, k] = (seen == lab).any(axis=1)
    pieces, n = ndimage.label(shadow.any(0), structure=np.ones((3, 3)))
    group = list(range(n + 1))

    def find(i):
        while group[i] != i:
            i = group[i]
        return i

    def join(a, b):
        a, b = find(a), find(b)
        if a != b:
            group[max(a, b)] = min(a, b)

    for member in shadow:
        hit = sorted(set(pieces[member].tolist()))
        for other in hit[1:]:
            join(hit[0], other)
    coords = {p: np.argwhere(pieces == p) * [slice_mm, col_mm] for p in range(1, n + 1)}
    for a in range(1, n + 1):
        for b in range(a + 1, n + 1):
            if (
                find(a) != find(b)
                and cKDTree(coords[a]).query(coords[b], distance_upper_bound=MERGE_MM + 1e-9)[0].min() <= MERGE_MM
            ):
                join(a, b)
    t = math.radians(angle)
    centre = (N - 1) / 2
    depth = {}
    for lab, box in enumerate(ndimage.find_objects(labels, count), 1):
        _, r, c = np.nonzero(labels[box] == lab)
        r, c = r + box[1].start, c + box[2].start
        d = (-(c - centre) * math.sin(t) + (r - centre) * math.cos(t)) * col_mm
        depth[lab] = (d.min(), d.max())
    out = []
    for root in sorted({find(p) for p in range(1, n + 1)}):
        mask = np.isin(pieces, [p for p in range(1, n + 1) if find(p) == root])
        members = [lab for lab in range(1, count + 1) if (shadow[lab - 1] & mask).any()]
        spans = sorted(depth[m] for m in members)
        reach, gap = spans[0][1], False
        for lo, hi in spans[1:]:
            gap |= lo - reach > DEPTH_GAP_MM
            reach = max(reach, hi)
        out.append({"mask": mask, "members": members, "ambiguous": gap})
    out.sort(key=lambda t: tuple(np.argwhere(t["mask"])[0]))
    return out


def rebuild(job: tuple[str, str, str | None, list[int]]) -> dict:
    """The verdict and key of every angle of one study; SEG-only (no cache) when ``cache`` is None."""
    study, seg_file, cache_file, angles = job
    frames, spacing, slice_mm, corner = seg_frames(Path(seg_file))
    result = {"study": study, "angles": {}}
    if cache_file is None:
        top, bottom = max(frames), min(frames)
        z = [round(top - i * slice_mm, 3) for i in range(round((top - bottom) / slice_mm) + 1)]
        labels, count = ndimage.label(lesion_volume(frames, z, corner, spacing), structure=np.ones((3, 3, 3)))
        for angle in angles:
            found = targets_of(labels, count, angle, slice_mm, spacing[1]) if count else []
            result["angles"][angle] = {"targets": len(found), "ambiguous": any(t["ambiguous"] for t in found)}
        return result
    with np.load(cache_file) as data:
        mips, z, meta = data["mips"], [float(v) for v in data["z"]], json.loads(str(data["meta"]))
        blank = np.unpackbits(data["blank"])[: N * N].reshape(N, N).astype(bool)
    origin, (row_mm, col_mm) = tuple(meta["origin"]), meta["spacing"]
    if corner != origin or abs(slice_mm - meta["slice_mm"]) > 1e-3:
        raise ValueError(f"{study}: SEG and PET grids differ")
    labels, count = ndimage.label(lesion_volume(frames, z, origin, (row_mm, col_mm)), structure=np.ones((3, 3, 3)))
    result |= {"meta": meta, "components": count}
    top, bottom = meta["blank_start"], meta["blank_stop"]
    if bottom and count:
        planar = ndimage.distance_transform_edt(~blank, sampling=(row_mm, col_mm))
        k, r, c = np.nonzero(labels)
        above_or_below = np.clip(np.maximum(k - (bottom - 1), top - k), 0, None) * slice_mm
        to_blank = float(np.hypot(above_or_below, planar[r, c]).min())
    else:
        to_blank = math.inf
    result["to_blank"] = to_blank
    for angle in angles:
        found = targets_of(labels, count, angle, slice_mm, col_mm) if count else []
        verdict: dict = {"targets": len(found)}
        result["angles"][angle] = verdict
        if not 1 <= len(found) <= MAX_TARGETS:
            verdict["failed"] = "count"
            continue
        if any(t["ambiguous"] for t in found):
            verdict["failed"] = "ambiguous_merge"
            continue
        if to_blank <= BLANK_MARGIN_MM:
            verdict["failed"] = "near_blank"
            continue
        rows, cols = rays(angle)
        shadow = np.zeros((len(z), N), bool)
        shadow[top:bottom] = nearest(rows, cols, blank, False).any(axis=1)
        if any((t["mask"] & shadow).any() for t in found):
            verdict["failed"] = "overlaps_blank"
            continue
        mip = mips[ANGLES.index(angle)]
        shown = np.minimum(
            ndimage.gaussian_filter(mip, (SMOOTH_MM / slice_mm, SMOOTH_MM / col_mm), mode="nearest"), SUV_WINDOW
        )
        all_masks = np.logical_or.reduce([t["mask"] for t in found])
        crowd = ndimage.distance_transform_edt(~all_masks, sampling=(slice_mm, col_mm)) <= RING_EXCLUDE
        measured = []
        for t in found:
            dist = ndimage.distance_transform_edt(~t["mask"], sampling=(slice_mm, col_mm))
            ring = (dist > RING[0]) & (dist <= RING[1]) & ~crowd
            peak = float(shown[t["mask"]].max())
            back = float(np.median(shown[ring])) if ring.any() else SUV_WINDOW
            measured.append(
                (peak, back, peak - back >= MIN_CONTRAST and peak >= MIN_RATIO * back, float(mip[t["mask"]].max()))
            )
        if not all(m[2] for m in measured):
            verdict["failed"] = "not_visible"
            continue
        mm = len(z) * slice_mm / HEIGHT
        width = round(N * col_mm / mm)
        ry = (np.arange(HEIGHT) + 0.5) * mm / slice_mm
        cx = (np.arange(width) + 0.5) * mm / col_mm
        grid_r, grid_c = np.meshgrid(ry - 0.5, cx - 0.5, indexing="ij")
        suv = ndimage.map_coordinates(mip, [grid_r, grid_c], order=1, mode="nearest", prefilter=False)
        grey = np.rint(255.0 * (1.0 - np.clip(suv / SUV_WINDOW, 0.0, 1.0))).astype(np.uint8)
        buffer = io.BytesIO()
        Image.fromarray(grey, mode="L").save(buffer, format="JPEG", quality=95)
        pick_r = np.minimum(ry.astype(int), len(z) - 1)
        pick_c = np.minimum(cx.astype(int), N - 1)
        lesions = []
        for t, (peak, back, _, raw) in zip(found, measured):
            pixels = t["mask"][pick_r][:, pick_c]
            yy, xx = np.nonzero(pixels)
            runs = []
            for row in sorted(set(yy.tolist())):
                cols_in = np.nonzero(pixels[row])[0]
                breaks = np.nonzero(np.diff(cols_in) > 1)[0]
                for a, b in zip(np.r_[0, breaks + 1], np.r_[breaks, len(cols_in) - 1]):
                    runs.append([row, int(cols_in[a]), int(cols_in[b])])
            lesions.append(
                {
                    "centroid_px": [float(xx.mean() + 0.5), float(yy.mean() + 0.5)],
                    "runs": runs,
                    "members": len(t["members"]),
                    "area_mm2": float(t["mask"].sum() * slice_mm * col_mm),
                    "peak_suv": raw,
                    "background_suv": back,
                }
            )
        verdict.update(
            {
                "jpeg_sha256": sha(buffer.getvalue()),
                "width": width,
                "height": HEIGHT,
                "mm_per_px": mm,
                "lesions": lesions,
            }
        )
    return result


# --------------------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------------------
class Report:
    def __init__(self):
        self.failures: Counter = Counter()

    def fail(self, check: str, detail: str) -> None:
        self.failures[check] += 1
        if self.failures[check] <= 5:
            print(f"FAIL {check}: {detail}", flush=True)

    def require(self, ok: bool, check: str, detail: str) -> None:
        if not ok:
            self.fail(check, detail)


def load(root: Path, config: str, split: str) -> list[dict]:
    rows = []
    for path in sorted((root / config).glob(f"{split}-*.parquet")):
        rows += pq.read_table(path).to_pylist()
    return rows


def jpeg_problems(data: bytes, width: int, height: int) -> list[str]:
    problems = []
    if data[:2] != b"\xff\xd8":
        return ["not a JPEG"]
    i = 2
    while i + 4 <= len(data):
        if data[i] != 0xFF:
            return problems + ["broken marker stream"]
        marker = data[i + 1]
        length = int.from_bytes(data[i + 2 : i + 4], "big")
        if marker == 0xE1:
            problems.append("EXIF/APP1 segment")
        if marker == 0xFE:
            problems.append("comment segment")
        if marker in (0xC2, 0xC6, 0xCA, 0xCE):
            problems.append("progressive JPEG")
        if marker == 0xC0:
            h, w, components = (
                int.from_bytes(data[i + 5 : i + 7], "big"),
                int.from_bytes(data[i + 7 : i + 9], "big"),
                data[i + 9],
            )
            if (w, h) != (width, height):
                problems.append(f"size {w}x{h} != {width}x{height}")
            if components != 1:
                problems.append(f"{components} colour components")
        if marker == 0xDA:
            break
        i += 2 + length
    return problems


def near_misses(row: dict) -> list[tuple[str, str]]:
    """Replies that must score 0 for this row."""
    points = row["points"]
    far = [[x, y] for x, y in [[1.0, 1.0], [999.0, 1.0], [1.0, 999.0], [999.0, 999.0], [500.0, 1.0]]]
    extra = next(
        p
        for p in far
        if not any(
            scoring.hits(p[0] * row["width"] / 1000, p[1] * row["height"] / 1000, t, row["mm_per_px"])
            for t in row["lesions"]
        )
    )
    misses = [
        ("missing one", json.dumps(points[1:])),
        ("one extra", json.dumps(points + [extra])),
        ("duplicate", json.dumps(points + [points[0]])),
        ("empty", "[]"),
        ("malformed", json.dumps(points)[:-1]),
        ("moved off", json.dumps([extra] + points[1:])),
    ]
    return misses


def check_row(
    row: dict, expected: dict | None, report: Report, fold_sets: dict, folds: dict[str, int], clinical: dict
) -> None:
    sid = row["source_id"]
    study, angle_text = sid.rsplit(":", 1)
    angle = int(angle_text)
    report.require(row["task_id"] == hashlib.sha1(f"{SALT}:{sid}".encode()).hexdigest()[:12], "task_id", sid)
    report.require(row["case_id"] == row["study_uid"] == study, "case_id", sid)
    report.require(row["group_id"] == row["patient_id"], "group_id", sid)
    report.require(row["angle_deg"] == angle, "angle", sid)
    report.require(row["question"] == TEMPLATE.format(view=view(angle), mm=f"{row['mm_per_px']:.2f}"), "question", sid)
    report.require(row["n_lesions"] == len(row["lesions"]) == len(row["points"]), "n_lesions", sid)
    gold_points = [
        [round(t["centroid_px"][0] * 1000 / row["width"], 1), round(t["centroid_px"][1] * 1000 / row["height"], 1)]
        for t in row["lesions"]
    ]
    report.require(row["points"] == gold_points, "points", sid)
    report.require(row["answer"] == json.dumps(gold_points), "answer", sid)
    facts = clinical.get(study)
    report.require(
        facts is not None and (row["diagnosis"], row["age"], row["sex"], row["patient_id"]) == facts, "clinical", sid
    )
    for problem in jpeg_problems(row["image"]["bytes"], row["width"], row["height"]):
        report.fail("jpeg_format", f"{sid}: {problem}")
    if expected is None:
        report.fail("unexpected_task", f"{sid} fails the quality rules on rebuild")
    else:
        report.require(
            sha(row["image"]["bytes"]) == expected["jpeg_sha256"], "image", f"{sid} differs from the rebuilt render"
        )
        report.require((row["width"], row["height"]) == (expected["width"], expected["height"]), "size", sid)
        report.require(math.isclose(row["mm_per_px"], expected["mm_per_px"], rel_tol=1e-12), "mm_per_px", sid)
        same = len(row["lesions"]) == len(expected["lesions"]) and all(
            a["runs"] == b["runs"]
            and a["members"] == b["members"]
            and np.allclose(a["centroid_px"], b["centroid_px"], rtol=0, atol=1e-9)
            and math.isclose(a["area_mm2"], b["area_mm2"], rel_tol=1e-5)
            and math.isclose(a["peak_suv"], b["peak_suv"], rel_tol=1e-5)
            and math.isclose(a["background_suv"], b["background_suv"], rel_tol=1e-5)
            for a, b in zip(row["lesions"], expected["lesions"])
        )
        report.require(same, "lesions", f"{sid} key differs from the rebuilt key")
    gold = scoring.score_reply(
        f"Some reasoning.\nAnswer: {row['answer']}", row["lesions"], row["width"], row["height"], row["mm_per_px"]
    )
    report.require(gold.reward == 1.0, "gold_scores_1", sid)
    for name, reply in near_misses(row):
        result = scoring.score_reply(f"Answer: {reply}", row["lesions"], row["width"], row["height"], row["mm_per_px"])
        report.require(result.reward == 0.0, "near_miss_scores_0", f"{sid}: {name}")
    for points in fold_sets.get(f"{angle}:{row['n_lesions']}:{folds.get(row['patient_id'])}", []):
        result = scoring.score_points(
            [tuple(p) for p in points], row["lesions"], row["width"], row["height"], row["mm_per_px"]
        )
        report.require(result.reward == 0.0, "blind_set_passes", sid)


def check_flags(rows: list[dict], learned: dict, report: Report) -> None:
    atlases = {int(a): detectors.atlas_from_rows(r) for a, r in learned["atlas"].items()}
    for row in rows:
        outputs = detectors.outputs(row["image"]["bytes"], row["mm_per_px"], atlases[row["angle_deg"]])
        flags = {}
        for family in detectors.FAMILIES:
            ok = {}
            for name in learned["settings"][family]:
                points = outputs[family][name]
                ok[name] = (
                    len(points) == row["n_lesions"]
                    and scoring.score_points(
                        [tuple(p) for p in points], row["lesions"], row["width"], row["height"], row["mm_per_px"]
                    ).reward
                    == 1.0
                )
            flags[f"det_top1_{family}"] = ok[learned["settings"][family][0]]
            flags[f"det_top5_{family}"] = any(ok.values())
        flags["det_top1_hit"] = any(flags[f"det_top1_{f}"] for f in detectors.FAMILIES)
        flags["det_top5_hit"] = any(flags[f"det_top5_{f}"] for f in detectors.FAMILIES)
        for name, value in flags.items():
            report.require(row[name] == value, "detector_flag", f"{row['source_id']} {name}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="~/autopet-build")
    parser.add_argument("--dataset", help="Dataset directory (default: <work-dir>/dataset).")
    parser.add_argument("--quick", action="store_true", help="Check the test split only.")
    args = parser.parse_args()
    work = Path(args.work_dir).expanduser()
    root = Path(args.dataset).expanduser() if args.dataset else work / "dataset"
    build = json.loads((root / "build_report.json").read_text())
    report = Report()
    splits_checked = ("test",) if args.quick else SPLITS
    rows = {c: {s: load(root, c, s) for s in SPLITS} for c in CONFIGS}

    series = json.loads((work / "downloads/meta/series.json").read_text())
    with (work / "downloads/meta/Clinical-Metadata-FDG-PET_CT-Lesions.csv").open(newline="") as handle:
        clinical_rows = {r["Study UID"]: r for r in csv.DictReader(handle)}
    report.require(
        sha((work / "downloads/meta/Clinical-Metadata-FDG-PET_CT-Lesions.csv").read_bytes())
        == build["sources"]["clinical_csv_sha256"],
        "clinical_csv",
        "checksum",
    )
    parts: dict[str, dict] = defaultdict(dict)
    for s in series:
        if s["Modality"] in ("PT", "SEG"):
            parts[s["StudyInstanceUID"]][s["Modality"]] = s
    positive = {u: p for u, p in parts.items() if clinical_rows[u]["diagnosis"] != "NEGATIVE"}
    clinical = {
        u: (clinical_rows[u]["diagnosis"], clinical_rows[u]["age"], clinical_rows[u]["sex"], p["PT"]["PatientID"])
        for u, p in positive.items()
    }
    seg_file = {u: work / "downloads/seg" / f"{p['SEG']['SeriesInstanceUID']}.zip" for u, p in positive.items()}
    patient = {u: p["PT"]["PatientID"] for u, p in positive.items()}

    split_of = {p: s for s, members in build["splits"].items() for p in members}
    angles_for = {u: (ANGLES if split_of.get(patient[u]) == "train" else (0,)) for u in positive}

    with ProcessPoolExecutor(2, mp_context=SPAWN) as pool:
        if not args.quick:
            # The split: patients with a study that gives 1 to 8 unambiguous front-view targets from the SEG alone.
            seg_only = {
                r["study"]: r
                for r in pool.map(rebuild, [(u, str(seg_file[u]), None, [0]) for u in sorted(positive)], chunksize=4)
            }
            eligible = sorted(
                {
                    patient[u]
                    for u, r in seg_only.items()
                    if 1 <= r["angles"][0]["targets"] <= MAX_TARGETS and not r["angles"][0]["ambiguous"]
                }
            )
            order = hashed(eligible, "split")
            n_test, n_val = round(SHARES["test"] * len(order)), round(SHARES["validation"] * len(order))
            expected_split = {
                p: "test" if i < n_test else "validation" if i < n_test + n_val else "train"
                for i, p in enumerate(order)
            }
            report.require(
                expected_split == split_of,
                "split",
                f"{len(expected_split)} rebuilt vs {len(split_of)} reported patients",
            )
        checked = [u for u in sorted(positive) if split_of.get(patient[u]) in splits_checked]
        cached = [u for u in checked if (work / "cache" / f"{u}.npz").exists()]
        jobs = [(u, str(seg_file[u]), str(work / "cache" / f"{u}.npz"), list(angles_for[u])) for u in cached]
        rebuilt = {r["study"]: r for r in pool.map(rebuild, jobs, chunksize=2)}
        uncached = [u for u in checked if u not in rebuilt]
        if not args.quick:
            for r in pool.map(
                rebuild, [(u, str(seg_file[u]), None, list(angles_for[u])) for u in uncached], chunksize=4
            ):
                for angle, v in r["angles"].items():
                    report.require(
                        not (1 <= v["targets"] <= MAX_TARGETS and not v["ambiguous"]),
                        "uncached_study",
                        f"{r['study']}:{angle} could give a task but has no PET cache",
                    )

    excluded = {e["source_id"] for e in build["excluded_guessable"]}
    expected_ids = {
        f"{u}:{a}" for u, r in rebuilt.items() for a, v in r["angles"].items() if "failed" not in v
    } - excluded
    folds = {p: i % FOLDS for i, p in enumerate(hashed(sorted(split_of), "fold"))}
    seen_groups: dict[str, str] = {}
    for split in splits_checked:
        task_rows = rows["tasks"][split]
        for row in task_rows:
            study, angle = row["source_id"].rsplit(":", 1)
            r = rebuilt.get(study)
            verdict = r["angles"].get(int(angle)) if r else None
            expected = verdict if verdict is not None and "failed" not in verdict else None
            check_row(row, expected, report, build["fixed_sets"], folds, clinical)
            if r is not None:
                meta = r["meta"]
                report.require(
                    row["pet_zip_sha256"] == meta["pet_zip_sha256"]
                    and row["pet_dicom_sha256"] == meta["pet_dicom_sha256"]
                    and meta["pet_dicom_files"] == meta["slices"]
                    and row["slices"] == meta["slices"]
                    and math.isclose(row["suv_factor"], meta["suv_factor"], rel_tol=1e-12),
                    "pet_provenance",
                    row["source_id"],
                )
                report.require(
                    row["seg_zip_sha256"] == sha(seg_file[study].read_bytes())
                    and row["seg_dicom_sha256"] == dicom_set_sha(seg_file[study]),
                    "seg_provenance",
                    row["source_id"],
                )
            report.require(
                split_of.get(row["group_id"]) == split,
                "group_split",
                f"{row['source_id']} patient is in {split_of.get(row['group_id'])}",
            )
            report.require(
                seen_groups.setdefault(row["group_id"], split) == split, "group_crosses_splits", row["group_id"]
            )
        ids = [r["source_id"] for r in task_rows]
        report.require(len(ids) == len(set(ids)), "duplicate_task", split)
        in_split = {i for i in expected_ids if split_of.get(patient[i.rsplit(":", 1)[0]]) == split}
        for missing in sorted(in_split - set(ids))[:5]:
            report.fail("missing_task", f"{split}: {missing} passes every rule but is not in the dataset")
        for kept in sorted(set(ids) & excluded)[:5]:
            report.fail("guessable_kept", f"{split}: {kept} is listed as guessable but is in the dataset")
        ordered = sorted(task_rows, key=lambda r: sha(f"{SALT}:rank:{r['task_id']}".encode()))
        report.require(
            [r["rank"] for r in task_rows] == list(range(len(task_rows))) and ordered == task_rows,
            "rank",
            f"tasks/{split}",
        )
        hard = [r for r in task_rows if not r["det_top5_hit"]]
        hard_rows = rows["hard"][split]
        strip = lambda r: {k: v for k, v in r.items() if k != "rank"}  # noqa: E731
        report.require(
            [strip(r) for r in hard_rows] == [strip(r) for r in hard],
            "hard_config",
            f"hard/{split} is not the tasks rows without a detector hit",
        )
        report.require([r["rank"] for r in hard_rows] == list(range(len(hard_rows))), "rank", f"hard/{split}")
        for config in CONFIGS:
            report.require(
                build["configs"][config][split]["tasks"] == len(rows[config][split]),
                "report_counts",
                f"{config}/{split}",
            )
        check_flags(task_rows, build["detectors"], report)
    if not args.quick:
        task_ids = [r["task_id"] for s in SPLITS for r in rows["tasks"][s]]
        report.require(len(task_ids) == len(set(task_ids)), "duplicate_task_id", "across splits")
        train = rows["tasks"]["train"]
        false_peaks: dict[int, list] = defaultdict(list)
        for row in train:
            smoothed = detectors.smooth(detectors.suv_view(row["image"]["bytes"]), row["mm_per_px"])
            for x, y, _ in detectors.peaks(smoothed, row["mm_per_px"]):
                px, py = x * row["width"] / 1000, y * row["height"] / 1000
                if not any(scoring.hits(px, py, t, row["mm_per_px"]) for t in row["lesions"]):
                    false_peaks[row["angle_deg"]].append((x, y))
        for angle in ANGLES:
            report.require(
                detectors.atlas_to_rows(detectors.learn_atlas(false_peaks[angle]))
                == build["detectors"]["atlas"][str(angle)],
                "atlas",
                f"angle {angle}",
            )
    total = sum(len(rows["tasks"][s]) for s in splits_checked)
    if report.failures:
        print(f"validation FAILED: {sum(report.failures.values())} problems in {total} tasks: {dict(report.failures)}")
        return 1
    print(
        f"validation passed: {total} tasks in {', '.join(splits_checked)} ({sum(len(rows['hard'][s]) for s in splits_checked)} hard)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
