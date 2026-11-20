# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "datasets>=4.0",
#     "defusedxml>=0.7",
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
"""Validate a built ``lidc-nodule-point`` dataset against the LIDC-IDRI sources.

It does not import ``build_dataset.py``. From the pinned XML zip and the cached slices it rebuilds, with its own code,
every reader outline, nodule, slice rule, key, key slice, patient split, the fixed-point guesses of the
guessable-case filter and the train slice selection. Then it checks every row of both configs against that rebuild:
the columns, the expected answer, the image (re-rendered from the cached DICOM and compared byte for byte), the JPEG
format, the lung-mask facts and detector ranks (recomputed with ``detectors.py`` on the stored image), ranks, ids and
split membership. Every candidate missing from the dataset must have a verified reason. Finally the environment's
scorer must give the expected answer 1, near answers 1 and misses or unreadable answers 0.

    uv run generators/lidc-nodule-point/validate_dataset.py --work-dir ~/lidc-build

``--quick`` re-renders images and recomputes detectors only for the test split (the mutation test uses it). Exits
non-zero if any check fails.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import io
import json
import math
import multiprocessing
import statistics
import sys
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import detectors
import numpy as np
import pyarrow.parquet as pq
import pydicom
from defusedxml import ElementTree
from PIL import Image

XML_SHA256 = "644557a3aa305602609c718b0cae33a93be762e8901a80bcd9df735b0ec6ab90"
CT_SERIES_SHA256 = "16a534574e1bc617b0159a34d8e67a3baad010401f4a454fc107b8de1060c192"
SALT = "lidc-nodule-point-v1"
NS = "{http://www.nih.gov}"
CANVAS, GRID, RADIUS = 1000.0, 512, 30.0
WINDOW = (-1350.0, 150.0)
SPLITS = ("train", "validation", "test")
CONFIGS = ("tasks", "hard")
QUESTION = (
    "This is one axial slice of a chest CT shown in a lung window. Thoracic radiologists outlined one lung nodule "
    "(at least 3 mm across) on this slice. Give the centre of that nodule. End your reply with a line of the form "
    "Answer: x, y where x and y run from 0 to 1000 across the image width and height, with 0, 0 at the top-left corner."
)
FAMILIES = ("blob_lung", "blob_free", "component", "dot_lung", "dot_free", "log_lung", "log_free", "max_hu")
HELD_OUT = "round_free"
COLUMNS = (
    ["task_id", "source_id", "group_id", "case_id", "rank", "question", "answer", "image", "width", "height"]
    + ["point_px", "point_ct", "readers", "nodule_readers", "spread_px", "diameter_mm", "subtlety", "malignancy"]
    + ["pixel_spacing_mm", "slice_thickness_mm", "is_key_slice", "key_in_lung", "pleura_mm"]
    + ["det_top1_hit", "det_top3_hit", "det_top5_hit"]
    + [f"det_rank_{f}" for f in FAMILIES + (HELD_OUT,)]
    + ["patient_id", "series_uid", "study_uid", "sop_uid", "slice_z_mm", "slice_sha256", "xml_file"]
    + ["reader_nodule_ids"]
)
BLIND = ("image_centre", "lung_centre", "best_fixed_point", "five_fixed_points")
UNUSABLE = ("slice_unavailable", "slice_mismatch", "not_512", "non_square_pixels", "z_mismatch")


# --------------------------------------------------------------------------------------
# Expected tasks, rebuilt from the sources
# --------------------------------------------------------------------------------------
def fan(points: list[tuple[int, int]]) -> tuple[float, float, float]:
    """Area and centroid of a polygon, summed over the triangles fanned out from its first vertex."""
    if len(points) < 3:
        return 0.0, 0.0, 0.0
    (x0, y0), signed, mx, my = points[0], 0.0, 0.0, 0.0
    for (x1, y1), (x2, y2) in zip(points[1:-1], points[2:]):
        part = ((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)) / 2
        signed += part
        mx += part * (x0 + x1 + x2) / 3
        my += part * (y0 + y1 + y2) / 3
    if abs(signed) < 1e-9:
        return 0.0, 0.0, 0.0
    return abs(signed), mx / signed, my / signed


def read_file(name: str, data: bytes) -> dict | None:
    """Nodules (with per-slice outlines) and marks of one CT read file, or None for a radiograph read."""
    root = ElementTree.fromstring(data)
    if root.tag != NS + "LidcReadMessage":
        return None
    sessions = root.findall(NS + "readingSession")
    places: dict[str, set] = defaultdict(set)
    nodules, marks = [], defaultdict(list)
    for reader, session in enumerate(sessions):
        for number, element in enumerate(session.findall(NS + "unblindedReadNodule")):
            owner = ("n", reader, number)
            parts: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
            for roi in element.findall(NS + "roi"):
                sop = roi.find(NS + "imageSOP_UID").text.strip()
                places[sop].add(round(float(roi.find(NS + "imageZposition").text), 3))
                marks[sop].append(owner)
                edge = [
                    (int(e.find(NS + "xCoord").text), int(e.find(NS + "yCoord").text)) for e in roi.iter(NS + "edgeMap")
                ]
                area, cx, cy = fan(edge)
                if len(edge) >= 3:
                    sign = 1.0 if roi.find(NS + "inclusion").text.strip().upper() == "TRUE" else -1.0
                    parts[sop][0] += sign * area
                    parts[sop][1] += sign * area * cx
                    parts[sop][2] += sign * area * cy
            outline = {sop: (sx / a, sy / a, a) for sop, (a, sx, sy) in parts.items() if a > 0}
            ratings = element.find(NS + "characteristics")

            def score(tag: str, ratings=ratings) -> int | None:
                node = ratings.find(NS + tag) if ratings is not None else None
                return int(node.text) if node is not None and node.text and node.text.strip().isdigit() else None

            nodule_id = element.find(NS + "noduleID").text.strip()
            nodules.append(
                {"owner": owner, "reader": reader, "id": nodule_id, "outline": outline}
                | {"subtlety": score("subtlety"), "malignancy": score("malignancy")}
            )
        for number, element in enumerate(session.findall(NS + "nonNodule")):
            sop = element.find(NS + "imageSOP_UID").text.strip()
            places[sop].add(round(float(element.find(NS + "imageZposition").text), 3))
            marks[sop].append(("x", reader, number))
    header = root.find(NS + "ResponseHeader")
    zs = [next(iter(v)) for v in places.values() if len(v) == 1]
    return {
        "series": header.find(NS + "SeriesInstanceUid").text.strip(),
        "study": (header.findtext(NS + "StudyInstanceUID") or "").strip(),
        "file": name,
        "sessions": len(sessions),
        "nodules": nodules,
        "marks": marks,
        "z": {sop: min(v) for sop, v in places.items()},
        "ambiguous": len(zs) < len(places) or len(set(zs)) < len(zs),
    }


def groups(read: dict) -> list[list[dict]]:
    """Connected components (depth-first search) of outlined nodules, joined across readers on a shared slice with
    centroids at most 15 px apart."""
    drawn = [n for n in read["nodules"] if n["outline"]]
    near = defaultdict(set)
    for i, a in enumerate(drawn):
        for j in range(i + 1, len(drawn)):
            b = drawn[j]
            shared = set(a["outline"]) & set(b["outline"])
            if a["reader"] != b["reader"] and any(
                math.hypot(a["outline"][s][0] - b["outline"][s][0], a["outline"][s][1] - b["outline"][s][1]) <= 15.0
                for s in shared
            ):
                near[i].add(j)
                near[j].add(i)
    seen, found = set(), []
    for start in range(len(drawn)):
        if start in seen:
            continue
        stack, members = [start], []
        seen.add(start)
        while stack:
            i = stack.pop()
            members.append(i)
            for j in near[i] - seen:
                seen.add(j)
                stack.append(j)
        found.append([drawn[i] for i in sorted(members)])
    return found


def header_of(path: Path) -> tuple[bytes, pydicom.Dataset]:
    raw = gzip.decompress(path.read_bytes())
    return raw, pydicom.dcmread(io.BytesIO(raw), stop_before_pixels=True)


def slice_problem(work: Path, series: str, sop: str, patient: str, z: float) -> str | None:
    """Why a slice cannot be used, or None; from the cache alone."""
    base = work / "downloads" / "slices" / series / sop
    cached = base.with_name(sop + ".dcm.gz")
    if not cached.exists():
        return "slice_unavailable" if base.with_name(sop + ".dcm.missing").exists() else "not_cached"
    _, ds = header_of(cached)
    if (ds.SeriesInstanceUID, ds.SOPInstanceUID, ds.PatientID) != (series, sop, patient):
        return "slice_mismatch"
    if (int(ds.Rows), int(ds.Columns)) != (GRID, GRID):
        return "not_512"
    if float(ds.PixelSpacing[0]) != float(ds.PixelSpacing[1]):
        return "non_square_pixels"
    if abs(float(ds.ImagePositionPatient[2]) - z) > 0.05:
        return "z_mismatch"
    return None


def expected(work: Path, check, partial_patients: set[str] | None) -> dict:
    """Every nodule, candidate slice, split and fold, rebuilt from the sources."""
    archive_path = work / "downloads" / "source" / "LIDC-XML-only.zip"
    check(hashlib.sha256(archive_path.read_bytes()).hexdigest() == XML_SHA256, "XML zip checksum differs")
    listing = json.loads((work / "downloads" / "source" / "series.json").read_text())
    patient_of = {r["SeriesInstanceUID"]: r["PatientID"] for r in listing if r["Modality"] == "CT"}
    table = "".join(f"{s} {p}\n" for s, p in sorted(patient_of.items()))
    check(hashlib.sha256(table.encode()).hexdigest() == CT_SERIES_SHA256, "CT series table differs from the pin")
    files = defaultdict(list)
    with zipfile.ZipFile(archive_path) as archive:
        for name in sorted(archive.namelist()):
            if name.lower().endswith(".xml") and (read := read_file(name, archive.read(name))) is not None:
                files[read["series"]].append(read)
    reads = [v[0] for _, v in sorted(files.items()) if len(v) == 1 and v[0]["sessions"] <= 4 and not v[0]["ambiguous"]]
    nodules = []
    for read in reads:
        patient = patient_of[read["series"]]
        found = groups(read)
        found.sort(key=lambda g: (min(read["z"][s] for n in g for s in n["outline"]), [n["owner"] for n in g]))
        number = sum(1 for n in nodules if n["patient"] == patient)
        for members in found:
            readers = [n["reader"] for n in members]
            if len(set(readers)) < 2 or len(set(readers)) < len(readers):
                continue
            owners = {n["owner"] for n in members}
            slices = []
            for sop in sorted({s for n in members for s in n["outline"]}, key=lambda s: (read["z"][s], s)):
                outs = sorted((n["reader"], n["outline"][sop]) for n in members if sop in n["outline"])
                points = [(o[0], o[1]) for _, o in outs]
                slices.append(
                    {
                        "sop": sop,
                        "z": read["z"][sop],
                        "readers": len(outs),
                        "points": points,
                        "areas": [o[2] for _, o in outs],
                        "spread": max(
                            (
                                math.hypot(p[0] - q[0], p[1] - q[1])
                                for k, p in enumerate(points)
                                for q in points[k + 1 :]
                            ),
                            default=0.0,
                        ),
                        "others": sum(1 for owner in read["marks"][sop] if owner not in owners),
                    }
                )
            nodules.append(
                {"case_id": f"{patient}/n{number:02d}", "patient": patient, "read": read, "members": members}
                | {"slices": slices}
            )
            number += 1
    eligible = sorted(
        {
            n["patient"]
            for n in nodules
            if any(s["readers"] >= 2 and s["spread"] <= 8 and not s["others"] for s in n["slices"])
        }
    )

    def order(purpose: str) -> list[str]:
        return sorted(eligible, key=lambda p: hashlib.sha256(f"{SALT}:{purpose}:{p}".encode()).hexdigest())

    n_test, n_val = round(0.2 * len(eligible)), round(0.1 * len(eligible))
    split_of = {
        p: ("test" if i < n_test else "validation" if i < n_test + n_val else "train")
        for i, p in enumerate(order("split"))
    }
    fold_of = {p: i % 5 for i, p in enumerate(order("fold"))}
    if partial_patients is not None:
        nodules = [n for n in nodules if n["patient"] in partial_patients]
    spacing = {}
    for series in sorted({n["read"]["series"] for n in nodules}):
        values = set()
        for path in sorted((work / "downloads" / "slices" / series).glob("*.dcm.gz")):
            _, ds = header_of(path)
            if (int(ds.Rows), int(ds.Columns)) == (GRID, GRID) and ds.SeriesInstanceUID == series:
                values.add(float(ds.PixelSpacing[0]))
        check(len(values) <= 1, f"{series}: cached slices disagree on pixel spacing {values}")
        if values:
            spacing[series] = values.pop()
    for n in nodules:
        pitch = spacing.get(n["read"]["series"])
        n["qualifying"] = [
            s
            for s in n["slices"]
            if pitch is not None
            and s["readers"] >= 2
            and s["spread"] <= 8
            and 2 * math.sqrt(statistics.fmean(s["areas"]) * pitch**2 / math.pi) >= 3
            and not s["others"]
        ]
        n["key"] = max(n["qualifying"], key=lambda s: (s["readers"], sum(s["areas"]), -s["z"], s["sop"]), default=None)
    nodules = [n for n in nodules if n["key"] is not None]
    return {"nodules": nodules, "split": split_of, "fold": fold_of, "spacing": spacing, "eligible": eligible}


def canvas(point: tuple[float, float]) -> tuple[float, float]:
    return ((point[0] + 0.5) * CANVAS / GRID, (point[1] + 0.5) * CANVAS / GRID)


def centre(s: dict) -> tuple[float, float]:
    return (statistics.fmean(p[0] for p in s["points"]), statistics.fmean(p[1] for p in s["points"]))


def greedy_points(keys: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Five lattice points (step 5, x-major order, first best wins) covering the most keys, chosen one by one."""
    steps = np.arange(0, 201) * 5.0
    left = list(keys)
    chosen = []
    for _ in range(5):
        grid = np.zeros((201, 201), int)
        for kx, ky in left:
            for i in range(max(0, math.floor((kx - RADIUS) / 5)), min(200, math.ceil((kx + RADIUS) / 5)) + 1):
                dy = RADIUS**2 - (steps[i] - kx) ** 2
                if dy < 0:
                    continue
                for j in range(
                    max(0, math.ceil((ky - math.sqrt(dy)) / 5) - 1),
                    min(200, math.floor((ky + math.sqrt(dy)) / 5) + 1) + 1,
                ):
                    if (steps[i] - kx) ** 2 + (steps[j] - ky) ** 2 <= RADIUS**2:
                        grid[i, j] += 1
        i, j = divmod(int(np.argmax(grid)), 201)
        point = (float(steps[i]), float(steps[j]))
        chosen.append(point)
        left = [k for k in left if (k[0] - point[0]) ** 2 + (k[1] - point[1]) ** 2 > RADIUS**2]
    return chosen


def spaced(slices: list[dict], z0: float) -> list[str]:
    kept: list[dict] = []
    for s in sorted(slices, key=lambda s: (abs(s["z"] - z0), s["z"], s["sop"])):
        if all(abs(s["z"] - k["z"]) >= 3.0 - 1e-6 for k in kept):
            kept.append(s)
    return [s["sop"] for s in kept]


# --------------------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------------------
def render(raw: bytes) -> bytes:
    ds = pydicom.dcmread(io.BytesIO(raw))
    pixels = ds.pixel_array
    hu = pixels.astype(np.float32) * np.float32(ds.RescaleSlope) + np.float32(ds.RescaleIntercept)
    grey = np.clip((hu - np.float32(WINDOW[0])) * np.float32(255.0 / (WINDOW[1] - WINDOW[0])), 0, 255)
    if "PixelPaddingValue" in ds:
        grey[pixels == ds.PixelPaddingValue] = 0
    big = Image.fromarray(grey).resize((1000, 1000), Image.Resampling.BICUBIC)
    out = io.BytesIO()
    Image.fromarray(np.clip(np.rint(np.asarray(big)), 0, 255).astype(np.uint8)).save(
        out, format="JPEG", quality=95, optimize=True
    )
    return out.getvalue()


def jpeg_markers(data: bytes) -> list[int]:
    found, at = [], 2
    while at + 4 <= len(data) and data[at] == 0xFF:
        marker = data[at + 1]
        found.append(marker)
        if marker == 0xDA:
            break
        at += 2 + int.from_bytes(data[at + 2 : at + 4], "big")
    return found


def measure(job: tuple[bytes, tuple[float, float], float, str]) -> dict:
    """What the stored image gives: lung facts, detector ranks, and whether the cached DICOM re-renders to it."""
    image, key, pitch, slice_file = job
    hu = detectors.grid_view(image)
    lung = detectors.lung_mask(hu)
    found = detectors.detect(hu, lung)
    return {
        "lung_centre": detectors.to_canvas(*detectors.lung_centre(lung)),
        "pleura_mm": detectors.pleura_mm(lung, key, pitch),
        "ranks": {f: detectors.first_hit(found[f], key) for f in FAMILIES + (HELD_OUT,)},
        "rendered_same": render(gzip.decompress(Path(slice_file).read_bytes())) == image,
    }


def lung_centre_of(slice_file: str) -> tuple[float, float]:
    image = render(gzip.decompress(Path(slice_file).read_bytes()))
    return detectors.to_canvas(*detectors.lung_centre(detectors.lung_mask(detectors.grid_view(image))))


def load_scoring():
    path = (
        Path(__file__).resolve().parents[2] / "environments" / "lidc-nodule-point" / "lidc_nodule_point" / "scoring.py"
    )
    spec = importlib.util.spec_from_file_location("lidc_scoring", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["lidc_scoring"] = module
    spec.loader.exec_module(module)
    return module


def check_scorer(scoring, row: dict, check) -> None:
    key = tuple(row["point_px"])
    x, y = key
    tid = row["task_id"]
    accept = [
        f"Answer: {row['answer']}",
        f"I looked at the slice.\n\n**Answer:** [{x:.2f}, {y:.2f}]",
        f"Answer: ({x:.0f}, {y:.0f})",
        f"Answer: {x + 21:.1f}, {y - 21:.1f}",
        f"Answer: 1, 1\nOn reflection:\nAnswer: {row['answer']}",
    ]
    reject = [
        f"Answer: {x + 24:.1f}, {y + 24:.1f}",
        f"Answer: {x + 31:.1f}, {y:.1f}",
        f"Answer: {x:.1f} {y:.1f}",
        f"Answer: x={x:.1f}, y={y:.1f}",
        f"Answer: [[{x:.1f}, {y:.1f}]]",
        f"The centre is {row['answer']}.",
        f"Answer: {row['answer']}\nAnswer: 1, 1",
        "Answer: none",
    ]
    for reply in accept:
        check(scoring.score_point(reply, key).reward == 1.0, f"{tid}: the scorer rejects {reply!r}")
    for reply in reject:
        check(scoring.score_point(reply, key).reward == 0.0, f"{tid}: the scorer accepts {reply!r}")


# --------------------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------------------
def load_rows(root: Path, config: str, split: str) -> list[dict]:
    rows = []
    for path in sorted((root / config).glob(f"{split}-*.parquet")):
        rows += pq.read_table(path).to_pylist()
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="~/lidc-build")
    parser.add_argument("--dataset", help="Dataset directory (default: <work-dir>/dataset).")
    parser.add_argument("--quick", action="store_true", help="Re-render and re-detect only the test split.")
    args = parser.parse_args()
    work = Path(args.work_dir).expanduser()
    root = Path(args.dataset).expanduser() if args.dataset else work / "dataset"
    problems: list[str] = []

    def check(condition: bool, message: str) -> None:
        if not condition:
            problems.append(message)

    report = json.loads((root / "build_report.json").read_text())
    partial = report["partial"]
    members = {p for split in SPLITS for p in report["splits"][split]}
    truth = expected(work, check, members if partial else None)
    split_of, fold_of = truth["split"], truth["fold"]
    for split in SPLITS:
        check(
            all(split_of.get(p) == split for p in report["splits"][split]),
            f"build_report puts patients in {split} that the split rule does not",
        )
    if not partial:
        check(members == set(truth["eligible"]), "build_report split lists do not cover the eligible patients")

    # guessable-case filter: fixed points per fold, from the key slices of the other folds' nodules
    points = {}
    for fold in range(5):
        keys = [canvas(centre(n["key"])) for n in truth["nodules"] if fold_of[n["patient"]] != fold]
        points[fold] = greedy_points(keys)
        stored = [tuple(p) for p in report["fold_points"][str(fold)]]
        check(stored == points[fold], f"fold {fold}: fixed points {stored} differ from the rebuild {points[fold]}")

    def key_only_hits(key: tuple[float, float], patient: str) -> list[str]:
        fold = points[fold_of[patient]]
        hits = []
        if math.dist(key, (500.0, 500.0)) <= RADIUS:
            hits.append("image_centre")
        if math.dist(key, fold[0]) <= RADIUS:
            hits.append("best_fixed_point")
        if any(math.dist(key, p) <= RADIUS for p in fold):
            hits.append("five_fixed_points")
        return hits

    # candidates and the recorded reasons for every candidate that is not a task
    candidates = {}
    for n in truth["nodules"]:
        split = split_of[n["patient"]]
        for s in n["qualifying"] if split == "train" else [n["key"]]:
            candidates[f"{n['patient']}/{s['sop']}"] = (n, s, split)
    excluded = {e["source_id"]: e for e in report["excluded"]}
    check(
        set(excluded) <= set(candidates), f"{len(set(excluded) - set(candidates))} excluded entries are not candidates"
    )
    lung_jobs = {}
    for source, entry in excluded.items():
        if source not in candidates:
            continue
        n, s, split = candidates[source]
        key = canvas(centre(s))
        reasons = entry["reasons"]
        if set(reasons) <= set(UNUSABLE):
            problem = slice_problem(work, n["read"]["series"], s["sop"], n["patient"], s["z"])
            check(reasons == [problem], f"{source}: recorded {reasons}, the cache says {problem}")
        elif reasons == ["lung_centre"]:
            check(not key_only_hits(key, n["patient"]), f"{source}: excluded by the lung centre after a key-only hit")
            lung_jobs[source] = str(work / "downloads" / "slices" / n["read"]["series"] / f"{s['sop']}.dcm.gz")
        else:
            check(
                reasons == key_only_hits(key, n["patient"]),
                f"{source}: recorded {reasons}, rebuild gives {key_only_hits(key, n['patient'])}",
            )
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(2, mp_context=spawn) as pool:
        for source, found in zip(lung_jobs, pool.map(lung_centre_of, lung_jobs.values(), chunksize=4)):
            key = canvas(centre(candidates[source][1]))
            check(
                math.dist(key, found) <= RADIUS,
                f"{source}: excluded by the lung centre, which lies {math.dist(key, found):.1f} away",
            )

    # which candidates must be tasks: every live held-out key slice, and the spaced live train slices of each nodule
    wanted = {source for source, (n, s, split) in candidates.items() if split != "train" and source not in excluded}
    by_nodule = defaultdict(list)
    for source, (n, s, split) in candidates.items():
        if split == "train" and source not in excluded:
            by_nodule[n["case_id"]].append((n, s))
    for pairs in by_nodule.values():
        n = pairs[0][0]
        wanted |= {f"{n['patient']}/{sop}" for sop in spaced([s for _, s in pairs], n["key"]["z"])}

    scoring = load_scoring()
    quality = Image.open(io.BytesIO(render_reference())).quantization
    seen_rows = {}
    groups_by_split = {}
    for split in SPLITS:
        rows = load_rows(root, "tasks", split)
        hard_rows = load_rows(root, "hard", split)
        groups_by_split[split] = {r["group_id"] for r in rows}
        listed = report["configs"]["tasks"][split]["tasks"], report["configs"]["hard"][split]["tasks"]
        check(
            (len(rows), len(hard_rows)) == listed, f"{split}: {len(rows)}/{len(hard_rows)} rows, report says {listed}"
        )
        schema = pq.read_schema(sorted((root / "tasks").glob(f"{split}-*.parquet"))[0])
        check(list(schema.names) == COLUMNS, f"{split}: columns {schema.names} differ from the contract")
        features = json.loads(schema.metadata[b"huggingface"])["info"]["features"]
        check(features["image"]["_type"] == "Image", f"{split}: the image column is not a datasets Image")
        sources = {r["source_id"] for r in rows}
        check(len(sources) == len(rows), f"{split}: repeated source_id")
        due = {s for s in wanted if candidates[s][2] == split}
        check(
            sources == due,
            f"{split}: tasks differ from the rebuild: {len(sources - due)} unexpected, {len(due - sources)} missing",
        )
        order = sorted(rows, key=lambda r: hashlib.sha256(f"{SALT}:rank:{r['task_id']}".encode()).hexdigest())
        check([r["rank"] for r in rows] == list(range(len(rows))), f"tasks/{split}: ranks are not 0..n-1 in file order")
        check(
            [r["task_id"] for r in order] == [r["task_id"] for r in rows],
            f"tasks/{split}: rows are not in seeded rank order",
        )
        check(
            [r["rank"] for r in hard_rows] == list(range(len(hard_rows))),
            f"hard/{split}: ranks are not 0..n-1 in file order",
        )
        hard_expected = [r for r in rows if not r["det_top5_hit"]]
        check(
            [{k: v for k, v in r.items() if k != "rank"} for r in hard_rows]
            == [{k: v for k, v in r.items() if k != "rank"} for r in hard_expected],
            f"hard/{split}: rows differ from the tasks rows without a detector hit at top 5",
        )
        jobs = []
        for row in rows:
            tid = row["task_id"]
            check(tid not in seen_rows, f"{tid}: task_id repeated across splits")
            seen_rows[tid] = split
            if row["source_id"] not in candidates:
                check(False, f"{tid}: {row['source_id']} is not a candidate slice")
                continue
            n, s, cand_split = candidates[row["source_id"]]
            read = n["read"]
            key_ct = centre(s)
            key = canvas(key_ct)
            pitch = truth["spacing"][read["series"]]
            check(cand_split == split, f"{tid}: patient {n['patient']} belongs to {cand_split}")
            check(
                tid == hashlib.sha1(f"{SALT}:{row['source_id']}".encode()).hexdigest()[:12],
                f"{tid}: task_id is not the salted hash of source_id",
            )
            check(row["question"] == QUESTION, f"{tid}: question text differs")
            check(
                row["answer"] == f"{key[0]:.1f}, {key[1]:.1f}",
                f"{tid}: answer {row['answer']!r}, expected {key[0]:.1f}, {key[1]:.1f}",
            )
            check(
                math.dist(row["point_px"], key) < 1e-6 and math.dist(row["point_ct"], key_ct) < 1e-6,
                f"{tid}: key point differs from the readers' mean centroid",
            )
            facts = {
                "group_id": n["patient"],
                "patient_id": n["patient"],
                "case_id": n["case_id"],
                "series_uid": read["series"],
                "study_uid": read["study"],
                "sop_uid": s["sop"],
                "xml_file": read["file"],
                "width": 1000,
                "height": 1000,
                "readers": s["readers"],
                "nodule_readers": len(n["members"]),
                "is_key_slice": s is n["key"],
                "reader_nodule_ids": [f"{m['reader']}:{m['id']}" for m in n["members"]],
            }
            for name, value in facts.items():
                check(row[name] == value, f"{tid}: {name} {row[name]!r}, expected {value!r}")
            close = {
                "spread_px": s["spread"] * CANVAS / GRID,
                "diameter_mm": 2 * math.sqrt(statistics.fmean(s["areas"]) * pitch**2 / math.pi),
                "pixel_spacing_mm": pitch,
                "slice_z_mm": s["z"],
            }
            for name, value in close.items():
                check(
                    abs(row[name] - value) <= 1e-4 * max(1.0, abs(value)),
                    f"{tid}: {name} {row[name]}, expected {value}",
                )
            for name in ("subtlety", "malignancy"):
                ratings = [m[name] for m in n["members"] if m[name] is not None]
                want = float(statistics.median(ratings)) if ratings else math.nan
                check(
                    row[name] == want or (math.isnan(want) and math.isnan(row[name])),
                    f"{tid}: {name} {row[name]}, expected {want}",
                )
            check(row["readers"] >= 2 and s["spread"] <= 8 and row["diameter_mm"] >= 3, f"{tid}: breaks a slice rule")
            check(not key_only_hits(key, n["patient"]), f"{tid}: a key-only blind guess passes it")
            cached = work / "downloads" / "slices" / read["series"] / f"{s['sop']}.dcm.gz"
            raw, ds = header_of(cached)
            check(
                hashlib.sha256(raw).hexdigest() == row["slice_sha256"] == report["slice_sha256"][row["source_id"]],
                f"{tid}: slice checksum differs",
            )
            thickness = float(ds.SliceThickness) if "SliceThickness" in ds else math.nan
            check(abs(row["slice_thickness_mm"] - thickness) < 1e-4, f"{tid}: slice thickness differs from the DICOM")
            check(
                slice_problem(work, read["series"], s["sop"], n["patient"], s["z"]) is None,
                f"{tid}: the slice fails a header check",
            )
            ranks = [row[f"det_rank_{f}"] for f in FAMILIES]
            check(
                row["det_top1_hit"] == (1 in ranks) and row["det_top3_hit"] == any(1 <= r <= 3 for r in ranks),
                f"{tid}: top-1/top-3 flags disagree with the ranks",
            )
            check(row["det_top5_hit"] == any(ranks), f"{tid}: top-5 flag disagrees with the ranks")
            check(all(0 <= row[f"det_rank_{f}"] <= 5 for f in FAMILIES + (HELD_OUT,)), f"{tid}: a rank is outside 0-5")
            check_scorer(scoring, row, check)
            image = row["image"]["bytes"]
            markers = jpeg_markers(image)
            picture = Image.open(io.BytesIO(image))
            check(
                markers[:2] == [0xE0, 0xDB]
                and 0xC0 in markers
                and 0xC2 not in markers
                and 0xE1 not in markers
                and 0xFE not in markers,
                f"{tid}: JPEG is not baseline JFIF without EXIF or comments ({[hex(m) for m in markers]})",
            )
            check(picture.size == (1000, 1000) and picture.mode == "L", f"{tid}: image {picture.size} {picture.mode}")
            check(picture.quantization == quality, f"{tid}: not JPEG quality 95")
            if not args.quick or split == "test":
                jobs.append((row, (image, key, pitch, str(cached))))
        with ProcessPoolExecutor(2, mp_context=spawn) as pool:
            measured = list(pool.map(measure, [job for _, job in jobs], chunksize=4))
        for (row, _), m in zip(jobs, measured):
            tid = row["task_id"]
            key = tuple(row["point_px"])
            check(math.dist(key, m["lung_centre"]) > RADIUS, f"{tid}: the lung-mask centre passes it")
            check(
                abs(row["pleura_mm"] - m["pleura_mm"]) < 1e-3 and row["key_in_lung"] == (m["pleura_mm"] > 0),
                f"{tid}: lung-mask facts differ from a recomputation",
            )
            check(
                all(row[f"det_rank_{f}"] == r for f, r in m["ranks"].items()),
                f"{tid}: detector ranks differ from a recomputation",
            )
            check(m["rendered_same"], f"{tid}: image differs from a fresh render of the cached slice")
        counts = report["counts"]
        mine = {
            "candidates": sum(1 for c in candidates.values() if c[2] == split),
            "tasks": len(rows),
            "dropped_guessable": sum(
                1
                for s, e in excluded.items()
                if s in candidates and candidates[s][2] == split and set(e["reasons"]) & set(BLIND)
            ),
        }
        for name, value in mine.items():
            check(
                counts.get(f"{split}_{name}") == value,
                f"build_report {split}_{name} is {counts.get(f'{split}_{name}')}, rebuild gives {value}",
            )
        print(
            f"{split:10s} tasks {len(rows):5d}  hard {len(hard_rows):5d}  "
            f"patients {len({r['group_id'] for r in rows}):4d}  nodules {len({r['case_id'] for r in rows}):5d}",
            flush=True,
        )
    for a in SPLITS:
        for b in SPLITS:
            if a < b:
                check(not groups_by_split[a] & groups_by_split[b], f"patients shared between {a} and {b}")
    if problems:
        print(f"\n{len(problems)} PROBLEMS:")
        for message in problems:
            print("  -", message)
        return 1
    print("\nOK: all checks passed")
    return 0


def render_reference() -> bytes:
    out = io.BytesIO()
    Image.fromarray(np.tile(np.arange(256, dtype=np.uint8), (64, 1))).save(
        out, format="JPEG", quality=95, optimize=True
    )
    return out.getvalue()


if __name__ == "__main__":
    sys.exit(main())
