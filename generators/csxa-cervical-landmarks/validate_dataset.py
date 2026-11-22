# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy>=2.1",
#     "openpyxl>=3.1",
#     "pillow>=11.0",
#     "pyarrow>=17.0",
# ]
#
# [tool.uv]
# exclude-newer = "2026-11-01T00:00:00Z"
# ///
"""Validate a built ``csxa-cervical-landmarks`` dataset against the cached CSXA sources.

It does not import ``build_dataset.py``. From the cached archive members and the spreadsheet it rebuilds, with its own
code, every key, the metadata match, the corner and level order, the facing (from the keypoints and from the image),
the pixel size and its plausibility check, the C2 centroid construction, the overlay check, the repeat-image check
(landmark-aligned correlation and difference hash of every pair of candidates), the person groups, the splits, the
blind-filter folds and the floors behind the choice of config. Then it checks every row: ids, split, rank order, key,
pixel size, tolerances, expected answer, prompt, image (re-encoded from the cached source and compared byte for byte),
JPEG format, the blind and oracle columns (re-scored against the fold shapes in ``build_report.json``, whose mean,
median and k-means properties are checked too) and the provenance columns. Every CSXA file missing from the dataset
must have a reason the validator reproduces. Finally the environment's scorer must give the expected answer 1, near
answers the right reward and malformed answers 0.

    uv run generators/csxa-cervical-landmarks/validate_dataset.py --work-dir ~/csxa-build

``--quick`` compares image bytes for the test split only (the mutation test uses it). Exits non-zero if any check
fails.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import importlib.util
import io
import json
import multiprocessing
import sys
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import openpyxl
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
MEMBERS_SHA256 = "26b13c919f9735162cb5934550c3f3e726c20fe115b114388068fe33c241b868"
XLSX_MD5 = "9c6d27010efc62554ffb1f16dc0a8cb3"
SALT = "csxa-cervical-landmarks-v1"
SPLITS = ("train", "validation", "test")
K = 23
CORNER_MM, CENTROID_MM = 3.0, 4.0
UP, BACK = 0.75, 0.20
WIDTH_MM = (13.0, 26.0)
OVERLAY_RADIUS = 6
COPY_CORRELATION, COPY_BITS = 0.80, 16
BLIND_BAR, ORACLE_BAR = 0.01, 0.05


def load_scoring():
    """``environments/csxa-cervical-landmarks/csxa_cervical_landmarks/scoring.py`` (standard library only)."""
    path = ROOT / "environments/csxa-cervical-landmarks/csxa_cervical_landmarks/scoring.py"
    spec = importlib.util.spec_from_file_location("csxa_scoring", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["csxa_scoring"] = module
    spec.loader.exec_module(module)
    return module


scoring = load_scoring()
NAMES = list(scoring.NAMES)
IDX = {n: i for i, n in enumerate(NAMES)}
TOL_MM = np.array([CENTROID_MM if n == "C2-CEN" else CORNER_MM for n in NAMES])
PLATES = [("C2", "B")] + [(f"C{v}", t) for v in range(3, 8) for t in "TB"]


class Problems:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def check(self, condition: bool, message: str) -> None:
        if not condition:
            self.messages.append(message)


# --------------------------------------------------------------------------------------
# Sources
# --------------------------------------------------------------------------------------
def label_of(code: str) -> str:
    if code == "C2-CEN":
        return "C2 centroid"
    level, corner = code.split("-")
    return f"{level} {dict(T='top', B='bottom')[corner[0]]} {dict(L='left', R='right')[corner[1]]}"


def keypoints(shapes: list[dict]) -> np.ndarray | None:
    found = defaultdict(list)
    for shape in shapes:
        found[shape["label"]].append(np.asarray(shape["points"], dtype=float).reshape(-1, 2))
    if set(found) != {label_of(n) for n in NAMES} or any(len(v) != 1 for v in found.values()):
        return None
    out = []
    for name in NAMES:
        clicks = found[label_of(name)][0]
        if max(np.hypot(*(a - b)) for a in clicks for b in clicks) > 2.0:
            return None
        out.append(clicks.mean(axis=0))
    return np.array(out)


def mid(p: np.ndarray, level: str, t: str) -> np.ndarray:
    return (p[IDX[f"{level}-{t}L"]] + p[IDX[f"{level}-{t}R"]]) / 2


def construct_centroid(p: np.ndarray) -> np.ndarray:
    """The prompt's construction for a patient facing left (posterior corner = C2-BR)."""
    a, b = p[IDX["C2-BL"]], p[IDX["C2-BR"]]
    length = np.hypot(*(b - a))
    along = (b - a) / length
    normal = np.array([along[1], -along[0]])
    normal = -normal if normal[1] > 0 else normal
    return (a + b) / 2 + length * (UP * normal + BACK * along)


def smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    y = np.pad(x, r, mode="edge")
    y = np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 1, y)
    return np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 0, y)


def examine(path: str) -> dict:
    """Everything the checks need from one cached member, computed from scratch."""
    raw = gzip.decompress(Path(path).read_bytes())
    doc = json.loads(raw)
    png = base64.b64decode(doc["imageData"])
    rgba = Image.open(io.BytesIO(png)).convert("RGBA")
    grey = Image.alpha_composite(Image.new("RGBA", rgba.size, (0, 0, 0, 255)), rgba).convert("L")
    buffer = io.BytesIO()
    grey.save(buffer, format="JPEG", quality=95)
    small = np.asarray(grey.resize((17, 16), Image.Resampling.LANCZOS), dtype=np.int16)
    a = np.asarray(rgba).astype(np.int16)
    marks = (np.abs(a[..., 0] - a[..., 1]) > 8) | (np.abs(a[..., 0] - a[..., 2]) > 8) | (a[..., 3] < 255)
    p = keypoints(doc["shapes"])
    out = {
        "sha_json": hashlib.sha256(raw).hexdigest(),
        "sha_png": hashlib.sha256(png).hexdigest(),
        "size": grey.size,
        "declared": (doc["imageWidth"], doc["imageHeight"]),
        "jpeg": buffer.getvalue(),
        "bits": (small[:, 1:] > small[:, :-1]).ravel(),
        "colour": float(((np.abs(a[..., 0] - a[..., 1]) > 8) | (np.abs(a[..., 0] - a[..., 2]) > 8)).mean()),
        "p": p,
    }
    if p is None or not ((p >= 0).all() and (p[:, 0] < grey.width).all() and (p[:, 1] < grey.height).all()):
        return out
    out["marks"] = int(
        sum(marks[max(0, y - 6) : y + 7, max(0, x - 6) : x + 7].sum() for x, y in np.rint(p).astype(int))
    )
    g = np.asarray(grey, dtype=np.float64)
    fill = Image.new("1", grey.size, 0)
    for v in ("C3", "C4", "C5", "C6"):
        ImageDraw.Draw(fill).polygon([tuple(p[IDX[f"{v}-{c}"]]) for c in ("TL", "TR", "BR", "BL")], fill=1)
    body = np.asarray(fill, dtype=bool)
    d = max(1, round(float(np.median([np.hypot(*(p[IDX[f"C{v}-TR"]] - p[IDX[f"C{v}-TL"]])) for v in range(3, 7)]))))
    left = g[np.roll(body, -d, axis=1) & (np.arange(g.shape[1]) < g.shape[1] - d)].mean()
    right = g[np.roll(body, d, axis=1) & (np.arange(g.shape[1]) >= d)].mean()
    sign = 1 if g[body].mean() >= (left + right) / 2 else -1
    out["sign"] = sign
    out["image_back"] = "right" if sign * (right - left) > 0 else "left"
    # Landmark-aligned view: C2 and C7 lower endplate midpoints at (32, 16) and (32, 96) of an 80 x 120 grid.
    top, bottom = mid(p, "C2", "B"), mid(p, "C7", "B")
    step = (bottom - top) / 80
    across = np.array([step[1], -step[0]]) * (1 if out["image_back"] == "right" else -1)
    origin = top - 32 * across - 16 * step
    blurred = grey.filter(ImageFilter.GaussianBlur(float(np.hypot(*step)) / 2))
    coeffs = (across[0], step[0], origin[0], across[1], step[1], origin[1])
    grid = blurred.transform((80, 120), Image.Transform.AFFINE, coeffs, Image.Resampling.BILINEAR)
    view = sign * np.asarray(grid).astype(np.float64)
    high = view - smooth(view, 3.0)
    out["view"] = ((high - high.mean()) / (high.std() + 1e-9)).astype(np.float32).ravel()
    return out


# --------------------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------------------
def jpeg_markers(data: bytes) -> list[int]:
    found, at = [], 2
    while at + 4 <= len(data) and data[at] == 0xFF:
        found.append(data[at + 1])
        if data[at + 1] == 0xDA:
            break
        at += 2 + int.from_bytes(data[at + 2 : at + 4], "big")
    return found


def within_count(guess: np.ndarray, key: np.ndarray, pixel_mm: float) -> int:
    return int((np.hypot(*(guess - key).T) * pixel_mm <= TOL_MM + 1e-9).sum())


def placed(shape: np.ndarray, kind: str, w: int, h: int, pixel_mm: float) -> np.ndarray:
    if kind.endswith("norm"):
        return shape * [w, h]
    return shape / pixel_mm + [w / 2, h / 2]


def check_templates(report: dict, cases: dict[str, dict], folds: dict[str, int], problems: Problems) -> None:
    """Mean and median shapes equal the out-of-fold statistics; every k-means centre is the mean of its members."""
    for fold, t in report["blind_templates"].items():
        train = [c for s, c in cases.items() if folds[s] != int(fold)]
        spaces = {
            "norm": np.array([c["p"] / c["size"] for c in train]),
            "mm": np.array([(c["p"] - np.array(c["size"]) / 2) * c["pixel_mm"] for c in train]),
        }
        for space, shapes in spaces.items():
            problems.check(np.allclose(shapes.mean(0), t[f"mean_{space}"], atol=1e-6), f"fold {fold}: mean_{space}")
            problems.check(
                np.allclose(np.median(shapes, 0), t[f"median_{space}"], atol=1e-6), f"fold {fold}: median_{space}"
            )
            centres = np.array(t[f"kmeans_{space}"]).reshape(5, -1)
            flat = shapes.reshape(len(shapes), -1)
            nearest = ((flat[:, None] - centres[None]) ** 2).sum(-1).argmin(1)
            for i in range(len(centres)):
                members = flat[nearest == i]
                problems.check(
                    len(members) > 0 and np.allclose(members.mean(0), centres[i], atol=1e-6),
                    f"fold {fold}: k-means {space} centre {i} is not the mean of its members",
                )


def blind_and_oracle(case: dict, template: dict) -> tuple[int, int]:
    w, h = case["size"]
    best = 0
    for space in ("norm", "mm"):
        shapes = [template[f"mean_{space}"], template[f"median_{space}"], *template[f"kmeans_{space}"]]
        for shape in shapes:
            guess = placed(np.array(shape), space, w, h, case["pixel_mm"])
            best = max(best, within_count(guess, case["p"], case["pixel_mm"]))
    mean = np.array(template["mean_mm"]) @ [1, 1j]
    anchors = [IDX["C2-CEN"], IDX["C7-BR"]]
    target = case["p"][anchors] @ [1, 1j]
    scale = (target[1] - target[0]) / (mean[anchors[1]] - mean[anchors[0]])
    z = (mean - mean[anchors[0]]) * scale + target[0]
    return best, within_count(np.stack([z.real, z.imag], 1), case["p"], case["pixel_mm"])


def check_scorer(row: dict, problems: Problems) -> None:
    tid, key, ps = row["task_id"], [list(p) for p in row["key_px"]], row["pixel_size_mm"]
    tol_mm, tol_px = row["tolerance_mm"], np.array(row["tolerance_px"])

    def reward(reply: str) -> float:
        return scoring.score_keypoints(reply, key, tol_mm, ps, K).reward

    def reply(points) -> str:
        return "Answer: " + json.dumps({n: [float(x), float(y)] for n, (x, y) in zip(NAMES, points)})

    problems.check(reward("Here are the keypoints.\nAnswer: " + row["answer"]) == 1, f"{tid}: gold does not score 1")
    k = np.array(key)
    for factor, moved_n, expect in ((0.95, 23, 1), (1.05, 1, 0), (1.05, 23, 0)):
        moved = k.copy()
        moved[:moved_n, 1] += factor * tol_px[:moved_n]
        problems.check(reward(reply(moved)) == expect, f"{tid}: {moved_n} points moved {factor} tolerances")
    payload = {n: list(p) for n, p in zip(NAMES, key)}
    missing = {n: v for n, v in payload.items() if n != "C7-BR"}
    problems.check(reward("Answer: " + json.dumps(missing)) == 0, f"{tid}: a missing keypoint passes")
    duplicated = "Answer: " + json.dumps(payload)[:-1] + ', "C3-TL": ' + json.dumps(key[3]) + "}"
    problems.check(reward(duplicated) == 0, f"{tid}: a duplicated keypoint passes")
    for bad in ("Answer: " + json.dumps(list(payload.values())), "Answer: C2-BL=(1, 2)", "no answer line"):
        problems.check(reward(bad) == 0, f"{tid}: a malformed answer scores 1")


def read_rows(dataset: Path) -> dict[str, list[dict]]:
    out = {}
    for split in SPLITS:
        rows = []
        for path in sorted((dataset / "tasks").glob(f"{split}-*.parquet")):
            rows.extend(pq.read_table(path).to_pylist())
        out[split] = rows
    return out


def expected_question(row: dict, report: dict, pixel_mm: float, inverted: bool) -> str:
    """The prompt from the report's template, with the keypoint lines written here."""
    lines = []
    for name in NAMES:
        if name == "C2-CEN":
            text = (
                "C2 centroid, as marked in this dataset: start at the midpoint of the C2 lower endplate (between "
                "C2-BL and C2-BR) and move 0.75 endplate lengths (the C2-BL to C2-BR distance) perpendicular to the "
                "endplate toward the head, then 0.2 endplate lengths parallel to it toward the posterior corner"
            )
        else:
            level, corner = name.split("-")
            plate = "upper" if corner[0] == "T" else "lower"
            wall, side = ("anterior", "left") if corner[1] == "L" else ("posterior", "right")
            text = f"{level} {plate} endplate, {wall} corner (image {side} in this image)"
        lines.append(f"- {name}: {text}; {TOL_MM[IDX[name]]:g} mm")
    return report["settings"]["question_template"].format(
        width=row["width"],
        height=row["height"],
        facing="left",
        anterior="left",
        posterior="right",
        inverted=" The grey scale is inverted: bone appears dark." if inverted else "",
        pixel_size=f"{pixel_mm:g}",
        keypoints="\n".join(lines),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="~/csxa-build")
    parser.add_argument("--dataset", help="Dataset directory (default: <work-dir>/dataset).")
    parser.add_argument("--quick", action="store_true", help="Compare image bytes of the test split only.")
    args = parser.parse_args()
    work = Path(args.work_dir).expanduser()
    dataset = Path(args.dataset).expanduser() if args.dataset else work / "dataset"
    report = json.loads((dataset / "build_report.json").read_text())
    problems = Problems()
    check = problems.check

    # Pinned inputs.
    listing = json.loads((work / "downloads" / "central_directory.json").read_text())
    lines = sorted(f"{m['name']} {m['crc32']:08x} {m['size']}" for m in listing if not m["name"].endswith("/"))
    check(hashlib.sha256("\n".join(lines).encode()).hexdigest() == MEMBERS_SHA256, "archive: file list changed")
    xlsx = work / "downloads" / "datasets.xlsx"
    check(hashlib.md5(xlsx.read_bytes()).hexdigest() == XLSX_MD5, "datasets.xlsx: MD5 differs")
    sheet = openpyxl.load_workbook(xlsx, read_only=True, data_only=True)["Basic information"]
    meta = {r[0]: r for r in sheet.iter_rows(min_row=3, values_only=True) if isinstance(r[0], int)}
    listing.sort(key=lambda m: m["offset"])
    if report["partial"]:
        n_rows = sum(report["configs"]["strict"][s]["tasks"] for s in SPLITS)
        print(f"partial build ({n_rows} tasks): checks run on the members it read", flush=True)
        listing = listing[: report["counts"]["cases_read"]]

    paths = [work / "downloads" / "members" / (m["name"].replace("/", "__") + ".gz") for m in listing]
    for m, path in zip(listing, paths):
        data = gzip.decompress(path.read_bytes())
        check(zlib.crc32(data) == m["crc32"] and len(data) == m["size"], f"{m['name']}: cache CRC or size differs")
    with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("spawn")) as pool:
        found = list(pool.map(examine, [str(p) for p in paths], chunksize=8))

    # The quality rules, in order.
    expected_reason: dict[str, str] = {}
    candidates: dict[str, dict] = {}
    for m, f in zip(listing, found):
        sid = m["name"].split("/")[-1][:-5]
        row = meta.get(int(sid[:4]))
        p = f["p"]
        f["source_id"], f["member"] = sid, m["name"]
        if row is None or int(row[1]) != int(sid[4]) or abs(int(row[2]) - int(sid[5:7])) > 1:
            expected_reason[sid] = "does not match spreadsheet"
            continue
        if p is None:
            expected_reason[sid] = ""
            continue
        if f["declared"] != f["size"] or "view" not in f:
            expected_reason[sid] = "image size differs"
            continue
        if any(p[IDX[f"{v}-{t}L"], 0] >= p[IDX[f"{v}-{t}R"], 0] for v, t in PLATES):
            expected_reason[sid] = "L corner not left of R corner"
            continue
        heights = [mid(p, v, t)[1] for v, t in PLATES]
        if any(b <= a for a, b in zip(heights, heights[1:])):
            expected_reason[sid] = "not in head-to-foot order"
            continue
        a, b = p[IDX["C2-BL"]], p[IDX["C2-BR"]]
        key_back = "right" if (p[IDX["C2-CEN"]] - (a + b) / 2) @ (b - a) > 0 else "left"
        if key_back != f["image_back"]:
            expected_reason[sid] = "keypoints say posterior is image"
            continue
        pixel_mm = round(10 / float(row[6]), 4)
        widths = [np.hypot(*(p[IDX[f"C{v}-TR"]] - p[IDX[f"C{v}-TL"]])) for v in range(3, 7)]
        f["pixel_mm"], f["width_mm"] = pixel_mm, float(np.median(widths)) * pixel_mm
        f["offset_mm"] = float(np.hypot(*(p[IDX["C2-CEN"]] - construct_centroid(p)))) * pixel_mm
        if not WIDTH_MM[0] <= f["width_mm"] <= WIDTH_MM[1]:
            expected_reason[sid] = "median C3-C6 endplate width"
        elif f["offset_mm"] > CENTROID_MM:
            expected_reason[sid] = "C2 centroid"
        elif f["marks"]:
            expected_reason[sid] = "coloured or transparent pixels near keypoints"
        else:
            candidates[sid] = f | {"row": row}
    check(all(c["image_back"] == "right" for c in candidates.values()), "a kept case does not face left")

    # Repeat images.
    ids = list(candidates)
    views = np.array([candidates[s]["view"] for s in ids])
    corr = views @ views.T / views.shape[1]
    bits = np.array([candidates[s]["bits"] for s in ids]).astype(np.float32)
    hamming = bits.shape[1] - (bits @ bits.T + (1 - bits) @ (1 - bits).T)  # differing bits = n - agreements
    hamming = np.minimum(hamming, bits.shape[1] - hamming)
    dropped: set[int] = set()
    for i in range(len(ids)):
        copy = (corr[i, i + 1 :] >= COPY_CORRELATION) | (hamming[i, i + 1 :] <= COPY_BITS)
        for j in np.flatnonzero(copy) + i + 1:
            if i not in dropped and j not in dropped:
                dropped.add(int(j))
                expected_reason[ids[j]] = f"same radiograph as {ids[i]}"
    group_of = {ids[i]: ids[i] for i in range(len(ids)) if i not in dropped}  # one image per person remains
    kept = {s: candidates[s] for s in group_of}

    # Splits and folds.
    def order(items: list[str], purpose: str) -> list[str]:
        return sorted(items, key=lambda x: hashlib.sha256(f"{SALT}:{purpose}:{x}".encode()).hexdigest())

    groups = order(sorted(set(group_of.values())), "split")
    n_groups = len(groups)
    split_of_group = {}
    for i, g in enumerate(groups):
        split_of_group[g] = "train" if i < 0.7 * n_groups else "validation" if i < 0.8 * n_groups else "test"
    folds = {s: i % 5 for i, s in enumerate(order(sorted(kept), "fold"))}
    check(folds == report["folds"], "folds differ from build_report.json")
    for s, c in kept.items():
        c["size"] = np.array(c["size"], dtype=float)
    check_templates(report, kept, folds, problems)
    for s, c in kept.items():
        c["blind"], c["oracle"] = blind_and_oracle(c, report["blind_templates"][str(folds[s])])
        c["size"] = tuple(int(v) for v in c["size"])
    test_ids = [s for s in kept if split_of_group[group_of[s]] == "test"]
    for name, pool_ids, field in (
        ("blind_best_of_14_all", list(kept), "blind"),
        ("blind_best_of_14_test", test_ids, "blind"),
        ("oracle_all", list(kept), "oracle"),
        ("oracle_test", test_ids, "oracle"),
    ):
        for k in range(1, 24):
            rate = round(float(np.mean([kept[s][field] >= k for s in pool_ids])), 4) if pool_ids else 0.0
            check(abs(rate - report["floors"][name][str(k)]) < 1e-9, f"floors {name} k={k}: {rate}")
    if not report["partial"]:
        lenient = [
            k
            for k in range(1, 23)
            if max(report["floors"]["blind_best_of_14_all"][str(k)], report["floors"]["blind_best_of_14_test"][str(k)])
            <= BLIND_BAR
            and max(report["floors"]["oracle_all"][str(k)], report["floors"]["oracle_test"][str(k)]) <= ORACLE_BAR
        ]
        check(not lenient, f"k = {lenient[:1]} meets the threshold bar, so a `tasks` config should exist")
    for s, c in kept.items():
        if c["blind"] >= K:
            expected_reason[s] = "blind"

    # Every row.
    rows = read_rows(dataset)
    seen: dict[str, str] = {}
    for split in SPLITS:
        order_ids = order(
            [hashlib.sha1(f"{SALT}:{r['source_id']}".encode()).hexdigest()[:12] for r in rows[split]], "rank"
        )
        check([r["task_id"] for r in rows[split]] == order_ids, f"{split}: rows are not in rank order")
        for rank, row in enumerate(rows[split]):
            sid, tid = row["source_id"], row["task_id"]
            check(sid not in seen, f"{tid}: {sid} appears twice")
            seen[sid] = split
            c = kept.get(sid)
            if c is None:
                check(False, f"{tid}: {sid} should not be a task ({expected_reason.get(sid, 'unknown')})")
                continue
            check(c["blind"] < K, f"{tid}: a blind shape passes this case")
            check(tid == hashlib.sha1(f"{SALT}:{sid}".encode()).hexdigest()[:12], f"{tid}: task_id is not the hash")
            check(row["rank"] == rank, f"{tid}: rank {row['rank']} at position {rank}")
            check(row["case_id"] == sid and row["group_id"] == group_of[sid], f"{tid}: case or group id differs")
            check(
                split_of_group[group_of[sid]] == split, f"{tid}: in {split}, expected {split_of_group[group_of[sid]]}"
            )
            key = np.array(row["key_px"])
            check(row["names"] == NAMES and np.allclose(key, c["p"], atol=1e-9), f"{tid}: key differs from the source")
            check(row["pixel_size_mm"] == c["pixel_mm"], f"{tid}: pixel size differs")
            check(list(row["tolerance_mm"]) == list(TOL_MM), f"{tid}: tolerances differ")
            check(np.allclose(row["tolerance_px"], TOL_MM / c["pixel_mm"]), f"{tid}: pixel tolerances differ")
            check(row["k_required"] == K, f"{tid}: k_required differs")
            want = {n: [round(x, 1), round(y, 1)] for n, (x, y) in zip(NAMES, c["p"])}
            check(json.loads(row["answer"]) == want, f"{tid}: answer does not match the key")
            check(row["width"] == c["size"][0] and row["height"] == c["size"][1], f"{tid}: size differs")
            check(row["facing"] == "left", f"{tid}: facing {row['facing']}")
            check(row["inverted"] == (c["sign"] < 0), f"{tid}: inverted flag differs")
            check(
                np.allclose(row["c2_centroid_defined_px"], construct_centroid(c["p"])), f"{tid}: centroid construction"
            )
            check(abs(row["c2_centroid_offset_mm"] - c["offset_mm"]) < 1e-6, f"{tid}: centroid offset differs")
            check(abs(row["body_width_mm"] - c["width_mm"]) < 1e-6, f"{tid}: body width differs")
            check(row["blind_best_n_within"] == c["blind"], f"{tid}: blind score {row['blind_best_n_within']}")
            check(row["oracle_n_within"] == c["oracle"], f"{tid}: oracle score {row['oracle_n_within']}")
            meta_row = c["row"]
            check(row["sex"] == ("female" if int(meta_row[1]) == 1 else "male"), f"{tid}: sex differs")
            check(row["age"] == int(meta_row[2]), f"{tid}: age differs")
            check(row["pixel_equivalent_px_per_cm"] == float(meta_row[6]), f"{tid}: pixel equivalent differs")
            check(row["source_member"] == c["member"] and row["source_sha256"] == c["sha_json"], f"{tid}: provenance")
            check(row["png_sha256"] == c["sha_png"], f"{tid}: PNG hash differs")
            question = expected_question(row, report, c["pixel_mm"], c["sign"] < 0)
            check(row["question"] == question, f"{tid}: question differs from the template")
            check("all 23 keypoints are correct" in row["question"], f"{tid}: the prompt does not state the pass rule")
            coordinates = {f"{v:.1f}" for p in want.values() for v in p if v >= 100}
            check(not any(x in row["question"] for x in coordinates), f"{tid}: the prompt contains a key coordinate")
            image = row["image"]["bytes"]
            check(row["jpeg_sha256"] == hashlib.sha256(image).hexdigest(), f"{tid}: jpeg_sha256 differs")
            markers = jpeg_markers(image)
            check(0xC0 in markers and 0xC2 not in markers, f"{tid}: JPEG is not baseline")
            check(0xE1 not in markers and 0xFE not in markers, f"{tid}: JPEG carries EXIF or a comment")
            decoded = Image.open(io.BytesIO(image))
            check(decoded.mode == "L" and decoded.size == c["size"], f"{tid}: image mode or size differs")
            if split == "test" or not args.quick:
                check(image == c["jpeg"], f"{tid}: image differs from a fresh render of the source")
            check(abs(row["colour_share"] - c["colour"]) < 1e-9, f"{tid}: colour share differs")
            check_scorer(row, problems)

    # Every missing file has the expected reason, and the report's list agrees.
    excluded = {e["source_id"]: e["reasons"] for e in report["excluded"]}
    for m in listing:
        sid = m["name"].split("/")[-1][:-5]
        if sid in seen:
            check(sid not in excluded, f"{sid}: a task listed as excluded")
            continue
        check(sid in expected_reason, f"{sid}: missing from the dataset without a reason")
        check(
            sid in excluded and expected_reason.get(sid, "?") in excluded[sid][0],
            f"{sid}: excluded for {excluded.get(sid)}, expected '{expected_reason.get(sid)}'",
        )
    groups_by_split = {split: sorted({r["group_id"] for r in rows[split]}) for split in SPLITS}
    check(groups_by_split == report["splits"], "build_report.json split membership differs")
    check(
        len(set().union(*map(set, groups_by_split.values()))) == sum(map(len, groups_by_split.values())),
        "a group is in two splits",
    )
    counts = Counter(seen.values())
    for split in SPLITS:
        check(report["configs"]["strict"][split]["tasks"] == counts[split], f"{split}: report task count differs")
    images = [r["jpeg_sha256"] for split in SPLITS for r in rows[split]]
    check(len(images) == len(set(images)), "two tasks share an image")

    n_rows = sum(len(v) for v in rows.values())
    if problems.messages:
        for message in problems.messages:
            print("FAIL", message)
        print(f"{len(problems.messages)} problems in {n_rows} rows")
        return 1
    print(f"all checks passed: {n_rows} rows, {len(listing)} source files, {len(dropped)} repeat images dropped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
