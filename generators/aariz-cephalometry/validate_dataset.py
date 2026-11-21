# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy>=2.1",
#     "pillow>=11.0",
#     "pyarrow>=17.0",
# ]
#
# [tool.uv]
# exclude-newer = "2026-11-01T00:00:00Z"
# ///
"""Validate a built ``aariz-cephalometry`` dataset against the cached Aariz sources.

It does not import ``build_dataset.py``. From the cached archive members it rebuilds, with its own code, every key
(the mean of the junior and senior files), the device groups, the copy and same-patient checks (phase correlation and
aligned correlation of every pair of candidate images in a group), the per-group pixel sizes, the landmark tolerances,
the official split and the hash folds of the blind filter. Then it checks every row: ids, split, device facts, the key
and both orthodontist files in task-image pixels, the pixel size, the tolerances, the expected answer, the prompt, the
image (re-rendered from the cached source and compared byte for byte), the JPEG format, the blind-filter columns
(re-scored against the fold shapes in ``build_report.json``, whose mean, median and k-means properties are checked
too) and the human reference columns. No two kept images may be the same radiograph or the same patient, and every
Aariz image missing from the dataset must have a verified reason. Finally the environment's scorer must give the
expected answer 1 under both configs, near answers the right reward and malformed answers 0.

    uv run generators/aariz-cephalometry/validate_dataset.py --work-dir ~/aariz-build

``--quick`` re-renders images only for the test split (the mutation test uses it). Exits non-zero if any check fails.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib.util
import io
import json
import math
import multiprocessing
import re
import sys
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
MEMBERS_SHA256 = "87d16e025207154d816e6a06d7699d36c48eea04cca41ba12d7c051b1a7e22e3"
SALT = "aariz-cephalometry-v1"
SPLITS = ("train", "validation", "test")
MODE_TO_SPLIT = {"Train": "train", "Valid": "validation", "Test": "test"}
REFERENCE_DEVICES = {"ART Plus", "ProMax 2D", "ProMax with ProTouch"}
DISTANCES = ["S-N", "N-Me", "S-Go", "Go-Me", "Ar-Go", "UIT-UIA", "LIT-LIA", "ANS-PNS", "S-Ar", "N-ANS"]
LONG_SIDE = 2048
K = {"tasks": 22, "strict": 29}
REDUCE = 8
SAME_RADIOGRAPH = 0.35
SAME_PATIENT = 0.972


def load_scoring():
    """``environments/aariz-cephalometry/aariz_cephalometry/scoring.py``, which imports only the standard library."""
    path = ROOT / "environments/aariz-cephalometry/aariz_cephalometry/scoring.py"
    spec = importlib.util.spec_from_file_location("aariz_scoring", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["aariz_scoring"] = module
    spec.loader.exec_module(module)
    return module


scoring = load_scoring()
SYMBOLS = list(scoring.SYMBOLS)


class Problems:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def check(self, condition: bool, message: str) -> None:
        if not condition:
            self.messages.append(message)


# --------------------------------------------------------------------------------------
# Sources, rebuilt from the cache
# --------------------------------------------------------------------------------------
def cached(work: Path, name: str) -> Path:
    return work / "downloads" / "members" / (name.replace("/", "__") + ".gz")


def member_bytes(work: Path, name: str) -> bytes:
    return gzip.decompress(cached(work, name).read_bytes())


def check_archive(work: Path, problems: Problems) -> dict[str, dict]:
    listing = json.loads((work / "downloads" / "central_directory.json").read_text())
    lines = sorted(f"{m['name']} {m['crc32']:08x} {m['size']}" for m in listing if not m["name"].endswith("/"))
    problems.check(
        hashlib.sha256("\n".join(lines).encode()).hexdigest() == MEMBERS_SHA256,
        "archive: the cached file list does not match the pinned digest",
    )
    return {m["name"]: m for m in listing}


def points(work: Path, name: str, ceph_id: str) -> np.ndarray:
    data = json.loads(member_bytes(work, name))
    assert data["ceph_id"] == ceph_id, name
    by_symbol = {
        item["symbol"].replace("`", "'"): [item["value"]["x"], item["value"]["y"]] for item in data["landmarks"]
    }
    assert len(by_symbol) == 29 == len(data["landmarks"]), name
    return np.array([by_symbol[s] for s in SYMBOLS], dtype=float)


def sources(work: Path, listing: dict[str, dict], problems: Problems) -> dict[str, dict]:
    table = csv.DictReader(io.StringIO(member_bytes(work, "Aariz/cephalogram_machine_mappings.csv").decode()))
    images = {n.split("/")[-1].split(".")[0]: n for n in listing if "/Cephalograms/" in n and not n.endswith("/")}
    out = {}
    for row in table:
        c, folder = row["cephalogram_id"], row["mode"].lower()
        base = f"Aariz/{folder}/Annotations/Cephalometric Landmarks"
        junior = points(work, f"{base}/Junior Orthodontists/{c}.json", c)
        senior = points(work, f"{base}/Senior Orthodontists/{c}.json", c)
        member = images[c]
        problems.check(
            zlib.crc32(member_bytes(work, f"{base}/Junior Orthodontists/{c}.json"))
            == listing[f"{base}/Junior Orthodontists/{c}.json"]["crc32"],
            f"{c}: cached junior file fails its CRC",
        )
        cvm = json.loads(member_bytes(work, f"Aariz/{folder}/Annotations/CVM Stages/{c}.json"))["cvm_stage"]["value"]
        out[c] = {
            "device": row["machine"],
            "stated": float(row["pixel_size"]),
            "split": MODE_TO_SPLIT[row["mode"]],
            "member": member,
            "junior": junior,
            "senior": senior,
            "key": (junior + senior) / 2,
            "cvm": int(cvm),
        }
    problems.check(len(out) == 1000, f"archive: {len(out)} images in the device table, expected 1000")
    return out


def pixel_size_check(recs: list[dict], reference: list[dict]) -> tuple[float, bool]:
    """The anatomy pixel size of a set of images (median of ten distance-based estimates) and whether it is accepted
    (estimates agree within 3.5%, S-N interquartile range at most 12% of its median)."""

    def px(rec: dict, pair: str) -> float:
        a, b = (SYMBOLS.index(s) for s in pair.split("-"))
        return float(np.hypot(*(rec["key"][a] - rec["key"][b])))

    calibrated = [r for r in reference if r["device"] in REFERENCE_DEVICES]
    estimates = np.array(
        [
            np.median([px(r, p) * r["stated"] for r in calibrated]) / np.median([px(r, p) for r in recs])
            for p in DISTANCES
        ]
    )
    q1, q2, q3 = np.percentile([px(r, "S-N") for r in recs], [25, 50, 75])
    return round(float(np.median(estimates)), 4), estimates.std() / estimates.mean() <= 0.035 and (q3 - q1) / q2 <= 0.12


def device_pixel_sizes(src: dict[str, dict], report: dict, problems: Problems) -> dict[str, float | None]:
    """Each device on its own, over all its images: the stated size (calibrated devices), the anatomy size, or None
    when no single size fits (the device is left out). Compared with the report."""
    groups = defaultdict(list)
    for rec in src.values():
        groups[rec["device"]].append(rec)
    sizes = {}
    for device, recs in groups.items():
        size, ok = pixel_size_check(recs, list(src.values()))
        if device in REFERENCE_DEVICES:
            size = recs[0]["stated"]
        sizes[device] = size if ok or device in REFERENCE_DEVICES else None
        problems.check(report["devices"][device]["pixel_mm"] == sizes[device], f"device {device}: pixel size differs")
    return sizes


def group_pixel_sizes(population: list[dict], group_of: dict[str, str], report: dict, problems: Problems):
    """Per device group, over the kept images: the stated size when all its devices are calibrated, else the anatomy
    size of the pooled images. Compared with the report."""
    groups = defaultdict(list)
    for rec in population:
        groups[group_of[rec["device"]]].append(rec)
    sizes = {}
    for group, recs in groups.items():
        size, ok = pixel_size_check(recs, population)
        if all(r["device"] in REFERENCE_DEVICES for r in recs):
            stated = {r["stated"] for r in recs}
            problems.check(len(stated) == 1, f"group {group}: several stated pixel sizes")
            size, ok = min(stated), True
        problems.check(ok, f"group {group}: no reliable pixel size")
        sizes[group] = size
        problems.check(report["device_groups"][group]["pixel_mm"] == size, f"group {group}: pixel size differs")
    problems.check(sorted(report["device_groups"]) == sorted(groups), "report: device groups differ")
    return sizes


def tolerances(population: list[dict]) -> list[float]:
    recs = [r for r in population if r["device"] in REFERENCE_DEVICES]
    d = np.array([np.hypot(*(r["junior"] - r["senior"]).T) * r["stated"] for r in recs])
    return [max(3.0, math.ceil(np.percentile(d[:, i], 95) * 2 - 1e-9) / 2) for i in range(29)]


def groups_by_size(candidates: dict[str, dict], sizes: dict[str, tuple[int, int]]) -> dict[str, str]:
    """Devices joined when any of their images share a source size; the group is named by its sorted devices."""
    links = defaultdict(set)
    for c, rec in candidates.items():
        links[sizes[c]].add(rec["device"])
    groups = [{d} for d in {rec["device"] for rec in candidates.values()}]
    for devices in links.values():
        merged = [g for g in groups if g & devices]
        groups = [g for g in groups if not g & devices] + [set().union(devices, *merged)]
    return {d: " + ".join(sorted(g)) for g in groups for d in g}


def phase_correlation_peaks(images: list[np.ndarray]) -> np.ndarray:
    """Pairwise maximum of the inverse FFT of the normalised cross-power spectrum (Hann-windowed, zero-padded images)."""
    rows = (max(i.shape[0] for i in images) // 32 + 1) * 32
    cols = (max(i.shape[1] for i in images) // 32 + 1) * 32
    spectra = np.empty((len(images), rows, cols // 2 + 1), dtype=complex)
    for n, image in enumerate(images):
        z = (image - image.mean()) / (image.std() + 1e-9)
        z = z * np.hanning(z.shape[0])[:, None] * np.hanning(z.shape[1])[None, :]
        f = np.fft.rfft2(np.pad(z, ((0, rows - z.shape[0]), (0, cols - z.shape[1]))))
        spectra[n] = f / (np.abs(f) + 1e-6)
    out = np.zeros((len(images), len(images)))
    for n in range(len(images)):
        for m in range(n):
            out[n, m] = out[m, n] = np.fft.irfft2(spectra[n] * np.conj(spectra[m]), s=(rows, cols)).max()
    return out


def aligned_correlation(images: list[np.ndarray], keys: list[np.ndarray]) -> np.ndarray:
    """Pairwise correlation after warping each reduced image onto the mean key shape (least-squares similarity),
    over the mean shape's bounding box plus 10 pixels."""
    mean = np.mean(keys, axis=0)
    lo = np.maximum(np.floor(mean.min(axis=0) - 10).astype(int), 0)
    hi = np.ceil(mean.max(axis=0) + 10).astype(int)
    zm = mean[:, 0] + 1j * mean[:, 1]
    vectors = []
    for image, key in zip(images, keys):
        zk = key[:, 0] + 1j * key[:, 1]
        a = np.vdot(zm - zm.mean(), zk - zk.mean()) / np.vdot(zm - zm.mean(), zm - zm.mean())
        t = zk.mean() - a * zm.mean()
        warped = Image.fromarray(image.astype(np.uint8)).transform(
            (int(hi[0]), int(hi[1])),
            Image.Transform.AFFINE,
            (a.real, -a.imag, t.real, a.imag, a.real, t.imag),
            Image.Resampling.BILINEAR,
        )
        v = np.asarray(warped, dtype=np.float64)[lo[1] : hi[1], lo[0] : hi[0]].ravel()
        vectors.append((v - v.mean()) / (v.std() + 1e-9))
    v = np.array(vectors)
    return v @ v.T / v.shape[1]


def fold_of(ids: list[str]) -> dict[str, int]:
    order = sorted(ids, key=lambda c: hashlib.sha256(f"{SALT}:fold:{c}".encode()).hexdigest())
    return {c: i % 5 for i, c in enumerate(order)}


# --------------------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------------------
def jpeg_markers(data: bytes) -> list[int]:
    found, at = [], 2
    while at + 4 <= len(data) and data[at] == 0xFF:
        marker = data[at + 1]
        found.append(marker)
        if marker == 0xDA:
            break
        at += 2 + int.from_bytes(data[at + 2 : at + 4], "big")
    return found


def patient_text_areas(device: str, image: Image.Image) -> list[list[int]]:
    """Where burnt-in patient text sits: the bottom 125 rows between x = 330 and 1650 on ART Plus images. On Smart3D
    and Veraviewepocs 2D images, the black margin above the white radiograph frame (above the first row in the top 220
    whose middle 80% averages above 150, else above row 110) and the margin below it (below the last such row in the
    lower half, or, without one, below the last row of the lower half averaging above 40)."""
    w, h = image.size
    if device == "ART Plus":
        return [[330, h - 125, 1650, h]]
    if device in ("Smart3D", "Veraviewepocs 2D"):
        means = np.asarray(image, dtype=np.float64)[:, w // 10 : w - w // 10].mean(axis=1)
        above = np.nonzero(means[:220] > 150)[0]
        frame = [y for y in range(h // 2, h) if means[y] > 150]
        content = [y for y in range(h // 2, h) if means[y] > 40]
        bottom = (frame or content)[-1]
        return [[0, 0, w, int(above[0]) if len(above) else 110], [0, bottom + 1, w, h]]
    return []


def fresh_render(path: str, device: str, encode: bool = True):
    """The source image as 8-bit greyscale with the patient text blacked out, Lanczos-downscaled to a long side of at
    most 2048, JPEG quality 95 (or None when ``encode`` is false); also its size, the blacked-out areas and the
    blacked-out image reduced 8 times with a box filter."""
    image = Image.open(io.BytesIO(gzip.decompress(Path(path).read_bytes()))).convert("L")
    areas = patient_text_areas(device, image)
    for area in areas:
        image.paste(0, tuple(area))
    w, h = image.size
    reduced = np.asarray(image.resize((w // REDUCE, h // REDUCE), Image.Resampling.BOX), dtype=np.float64)
    if not encode:
        return None, (w, h), areas, reduced
    if max(w, h) > LONG_SIDE:
        f = LONG_SIDE / max(w, h)
        image = image.resize((round(w * f), round(h * f)), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=95)
    return buffer.getvalue(), (w, h), areas, reduced


def render_job(job: tuple[str, str, str, bool]):
    c, path, device, encode = job
    return (c, *fresh_render(path, device, encode))


# --------------------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------------------
def within(guess: np.ndarray, key: np.ndarray, tol_px: np.ndarray) -> int:
    return int((np.hypot(*(guess - key).T) <= tol_px + 1e-9).sum())


def check_templates(
    report: dict, keys: dict[str, np.ndarray], devices: dict[str, str], folds: dict[str, int], problems
):
    """Mean and median shapes equal the out-of-fold statistics; every k-means centre is the mean of its members."""
    for device, by_fold in report["blind_templates"].items():
        for fold, t in by_fold.items():
            train = np.array([keys[c] for c in keys if devices[c] == device and folds[c] != int(fold)])
            problems.check(np.allclose(train.mean(0), t["mean"], atol=1e-6), f"template {device}/{fold}: mean differs")
            problems.check(
                np.allclose(np.median(train, 0), t["median"], atol=1e-6), f"template {device}/{fold}: median differs"
            )
            centres = np.array(t["kmeans"]).reshape(len(t["kmeans"]), -1)
            flat = train.reshape(len(train), -1)
            nearest = ((flat[:, None] - centres[None]) ** 2).sum(-1).argmin(1)
            for i in range(len(centres)):
                members = flat[nearest == i]
                problems.check(
                    len(members) > 0 and np.allclose(members.mean(0), centres[i], atol=1e-6),
                    f"template {device}/{fold}: k-means centre {i} is not the mean of its members",
                )


def blind_best(case_key: np.ndarray, tol_px: np.ndarray, template: dict) -> int:
    shapes = [template["mean"], template["median"], *template["kmeans"]]
    return max(within(np.array(s), case_key, tol_px) for s in shapes)


def check_scorer(row: dict, problems: Problems) -> None:
    tid, key, ps = row["task_id"], [list(p) for p in row["key_px"]], row["pixel_size_mm"]
    tol_mm, tol_px = row["tolerance_mm"], np.array(row["tolerance_px"])

    def reward(reply: str, config: str) -> float:
        return scoring.score_landmarks(reply, key, tol_mm, ps, K[config]).reward

    def reply(pts) -> str:
        return "Answer: " + json.dumps({s: [float(x), float(y)] for s, (x, y) in zip(SYMBOLS, pts)})

    gold = "I placed the landmarks.\nAnswer: " + row["answer"]
    problems.check(
        reward(gold, "tasks") == 1 and reward(gold, "strict") == 1, f"{tid}: the gold answer does not score 1"
    )
    k = np.array(key)
    for factor, n_moved, expect in ((0.95, 29, (1, 1)), (1.05, 7, (1, 0)), (1.05, 8, (0, 0)), (1.05, 1, (1, 0))):
        moved = k.copy()
        moved[:n_moved, 0] += factor * tol_px[:n_moved]
        got = (reward(reply(moved), "tasks"), reward(reply(moved), "strict"))
        problems.check(got == expect, f"{tid}: {n_moved} landmarks moved {factor} tolerances score {got}, not {expect}")
    junior = scoring.score_landmarks(reply(row["junior_px"]), key, tol_mm, ps, 29).metrics["n_within"]
    problems.check(junior == row["junior_n_within"], f"{tid}: the scorer counts {junior} junior landmarks within")
    payload = {s: list(p) for s, p in zip(SYMBOLS, key)}
    missing = dict(payload)
    del missing["Pog'"]
    problems.check(
        (reward("Answer: " + json.dumps(missing), "tasks"), reward("Answer: " + json.dumps(missing), "strict"))
        == (1, 0),
        f"{tid}: a missing landmark is not counted as a miss",
    )
    duplicated = "Answer: " + json.dumps(payload)[:-1] + ', "S": ' + json.dumps(key[0]) + "}"
    problems.check(reward(duplicated, "strict") == 0, f"{tid}: a duplicated landmark passes strict")
    for bad in ("Answer: " + json.dumps(list(payload.values())), "Answer: S=(1, 2)", "no answer line"):
        problems.check(reward(bad, "tasks") == 0, f"{tid}: a malformed answer scores 1")


def read_split(dataset: Path, split: str) -> list[dict]:
    rows = []
    for path in sorted((dataset / "tasks").glob(f"{split}-*.parquet")):
        rows.extend(pq.read_table(path).to_pylist())
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="~/aariz-build")
    parser.add_argument("--dataset", help="Dataset directory (default: <work-dir>/dataset).")
    parser.add_argument("--quick", action="store_true", help="Re-encode images of the test split only.")
    args = parser.parse_args()
    work = Path(args.work_dir).expanduser()
    dataset = Path(args.dataset).expanduser() if args.dataset else work / "dataset"
    report = json.loads((dataset / "build_report.json").read_text())
    problems = Problems()
    check = problems.check

    listing = check_archive(work, problems)
    src = sources(work, listing, problems)
    device_sizes = device_pixel_sizes(src, report, problems)
    excluded = {e["source_id"]: e for e in report["excluded"]}
    settings = report["settings"]
    template_text = settings["question_template"]
    landmark_text = settings["landmarks"]
    check([x[0] for x in landmark_text] == SYMBOLS, "report: landmark list out of order")
    devices = {c: r["device"] for c, r in src.items()}
    check(not re.search("|".join(map(re.escape, set(devices.values()))), template_text), "prompt names a device")

    rows_by_split = {split: read_split(dataset, split) for split in SPLITS}
    all_rows = [r for split in SPLITS for r in rows_by_split[split]]
    seen = Counter(r["source_id"] for r in all_rows)
    for c, n in seen.items():
        check(n == 1, f"{c}: appears {n} times")
    check(len({r["task_id"] for r in all_rows}) == len(all_rows), "task_id is not unique")
    rows_by_id = {r["source_id"]: r for r in all_rows}

    # Every image of a device with a pixel size is decoded again: its size, text areas and reduced image feed the
    # device groups and the copy and same-patient checks; task images are re-encoded and compared byte for byte.
    candidates = {c: rec for c, rec in src.items() if device_sizes[rec["device"]] is not None}
    jobs = [
        (c, str(cached(work, rec["member"])), rec["device"], c in seen and (not args.quick or rec["split"] == "test"))
        for c, rec in sorted(candidates.items())
    ]
    fresh = {}
    with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("spawn")) as pool:
        for c, jpeg, size, areas, reduced in pool.map(render_job, jobs, chunksize=4):
            fresh[c] = (jpeg, size, areas, reduced)
    group_of = groups_by_size(candidates, {c: f[1] for c, f in fresh.items()})

    # Copies and repeat patients, over every candidate of each device group.
    order = {split: i for i, split in enumerate(SPLITS)}
    blind_dropped = {c for c, e in excluded.items() if any(x.startswith("blind ") for x in e["reasons"])}
    population_ids = sorted(seen.keys() | blind_dropped)
    peak, correlation = {}, {}
    for group in sorted(set(group_of.values())):
        ids = [c for c in sorted(candidates) if group_of[candidates[c]["device"]] == group]
        images = [fresh[c][3] for c in ids]
        keys = []
        for c in ids:
            (sw, sh), (rh, rw) = fresh[c][1], fresh[c][3].shape
            keys.append((src[c]["key"] + 0.5) * np.array([rw / sw, rh / sh]) - 0.5)
        peaks, correlations = phase_correlation_peaks(images), aligned_correlation(images, keys)
        for i, a in enumerate(ids):
            for j, b in enumerate(ids):
                peak[a, b], correlation[a, b] = peaks[i, j], correlations[i, j]
        kept = [c for c in ids if c in population_ids]
        worst_peak = max((peak[a, b] for a in kept for b in kept if a < b), default=0.0)
        worst_corr = max((correlation[a, b] for a in kept for b in kept if a < b), default=0.0)
        print(
            f"{group}: highest phase peak {worst_peak:.3f}, highest aligned correlation {worst_corr:.3f} (kept pairs)"
        )
        for a in kept:
            for b in kept:
                if a < b and peak[a, b] >= SAME_RADIOGRAPH:
                    check(False, f"{a} and {b}: kept twice (same radiograph, phase peak {peak[a, b]:.3f})")
                elif a < b and correlation[a, b] >= SAME_PATIENT:
                    check(False, f"{a} and {b}: kept twice (same patient, aligned correlation {correlation[a, b]:.3f})")
    for c, e in excluded.items():
        for reason in e["reasons"]:
            for prefix, measure, limit in (
                ("same radiograph as ", peak, SAME_RADIOGRAPH),
                ("same patient as ", correlation, SAME_PATIENT),
            ):
                if reason.startswith(prefix):
                    original = reason.split()[3]
                    rec, orig = src[c], src.get(original)
                    check(
                        orig is not None
                        and original in population_ids
                        and c in candidates
                        and original in candidates
                        and group_of[orig["device"]] == group_of[rec["device"]]
                        and (order[orig["split"]], original) < (order[rec["split"]], c)
                        and measure[c, original] >= limit,
                        f"{c}: bad duplicate reason",
                    )

    population = [src[c] for c in population_ids]
    sizes = group_pixel_sizes(population, group_of, report, problems)
    tol_mm = tolerances(population)
    check(
        [report["tolerances"][s]["tolerance_mm"] for s in SYMBOLS] == tol_mm,
        "report: tolerances differ from recomputation",
    )

    # Blind filter: the population is every row plus the cases the filter dropped.
    folds = fold_of(population_ids)
    check({c: report["folds"][c] for c in report["folds"]} == folds, "report: folds differ from the salted hash")
    pop_keys, pop_tol = {}, {}
    for c in population_ids:
        rec = src[c]
        w, h, sw, sh = report_size(c, rows_by_id, rec, work)
        pop_keys[c] = to_task(rec["key"], rec, w, h, sw, sh)
        pop_tol[c] = np.array(tol_mm) / task_pixel(sizes[group_of[rec["device"]]], rec, w, h, sw, sh)
    case_group = {c: group_of[src[c]["device"]] for c in population_ids}
    check_templates(report, pop_keys, case_group, folds, problems)
    for c in blind_dropped:
        t = report["blind_templates"][case_group[c]][str(folds[c])]
        check(
            blind_best(pop_keys[c], pop_tol[c], t) >= K["tasks"], f"{c}: dropped as guessable but no shape reaches 22"
        )

    for c, rec in src.items():
        if c in seen:
            continue
        reasons = excluded.get(c, {}).get("reasons", [])
        if device_sizes[rec["device"]] is None:
            check(any("no reliable pixel size" in x for x in reasons), f"{c}: missing without the device reason")
        else:
            check(bool(reasons), f"{c}: missing from the dataset without a reason")
        check(
            c not in excluded or excluded[c]["device"] == rec["device"], f"{c}: excluded entry names the wrong device"
        )
    for c in seen:
        check(c not in excluded, f"{c}: in the dataset but listed as excluded")

    for split in SPLITS:
        rows = rows_by_split[split]
        check([r["rank"] for r in rows] == list(range(len(rows))), f"{split}: ranks are not 0..n-1 in order")
        rank_order = sorted(rows, key=lambda r: hashlib.sha256(f"{SALT}:rank:{r['task_id']}".encode()).hexdigest())
        check(
            [r["task_id"] for r in rank_order] == [r["task_id"] for r in rows],
            f"{split}: rows not in seeded rank order",
        )
        check(
            sorted(r["group_id"] for r in rows) == report["splits"][split], f"{split}: membership differs from report"
        )
        for row in rows:
            c, tid = row["source_id"], row["task_id"]
            rec = src.get(c)
            if rec is None or c not in fresh:
                check(False, f"{tid}: unknown source_id {c}")
                continue
            check(
                tid == hashlib.sha1(f"{SALT}:{c}".encode()).hexdigest()[:12], f"{tid}: task_id is not the salted hash"
            )
            check(row["group_id"] == c == row["case_id"], f"{tid}: group_id/case_id differ from source_id")
            check(rec["split"] == split == row["official_split"], f"{tid}: split differs from the official Aariz split")
            check(row["device"] == rec["device"], f"{tid}: device differs")
            check(row["device_group"] == group_of[rec["device"]], f"{tid}: device_group differs")
            check(row["stated_pixel_size_mm"] == rec["stated"], f"{tid}: stated pixel size differs")
            group_size = sizes[group_of[rec["device"]]]
            check(row["source_pixel_size_mm"] == group_size, f"{tid}: source pixel size")
            check(
                row["pixel_size_source"] == ("stated" if rec["device"] in REFERENCE_DEVICES else "anatomy"),
                f"{tid}: pixel_size_source",
            )
            check(row["source_member"] == rec["member"], f"{tid}: source member differs")
            check(row["cvm_stage"] == rec["cvm"], f"{tid}: cvm_stage differs")
            raw = member_bytes(work, rec["member"])
            check(
                hashlib.sha256(raw).hexdigest() == row["source_sha256"] == report["source_sha256"][c],
                f"{tid}: source hash",
            )
            w, h = row["width"], row["height"]
            sw, sh = row["source_width"], row["source_height"]
            f = min(1.0, LONG_SIDE / max(sw, sh))
            check((w, h) == ((round(sw * f), round(sh * f)) if f < 1 else (sw, sh)), f"{tid}: image size rule")
            ps = task_pixel(group_size, rec, w, h, sw, sh)
            check(abs(row["pixel_size_mm"] - ps) < 1e-12, f"{tid}: pixel size {row['pixel_size_mm']} != {ps}")
            key = np.array(row["key_px"])
            check(np.allclose(key, to_task(rec["key"], rec, w, h, sw, sh), atol=1e-6), f"{tid}: key point differs")
            check(np.allclose(row["junior_px"], to_task(rec["junior"], rec, w, h, sw, sh), atol=1e-6), f"{tid}: junior")
            check(np.allclose(row["senior_px"], to_task(rec["senior"], rec, w, h, sw, sh), atol=1e-6), f"{tid}: senior")
            check((key >= -0.5).all() and (key[:, 0] < w).all() and (key[:, 1] < h).all(), f"{tid}: key outside image")
            check(key[SYMBOLS.index("N"), 0] > key[SYMBOLS.index("S"), 0], f"{tid}: patient not facing right")
            check(row["symbols"] == SYMBOLS, f"{tid}: symbols column")
            check(row["tolerance_mm"] == tol_mm, f"{tid}: tolerance_mm differs")
            tol_px = np.array(tol_mm) / row["pixel_size_mm"]
            check(np.allclose(row["tolerance_px"], tol_px, rtol=1e-9), f"{tid}: tolerance_px differs")
            check((row["k_required_tasks"], row["k_required_strict"]) == (22, 29), f"{tid}: k_required columns")
            given = json.loads(row["answer"])
            check(
                list(given) == SYMBOLS and np.allclose(np.array(list(given.values())), key, atol=0.051),
                f"{tid}: answer does not match the key",
            )
            lines = "\n".join(
                f"- {s}: {name}, {definition}; {t:g} mm" for (s, name, definition), t in zip(landmark_text, tol_mm)
            )
            expected = template_text.format(width=w, height=h, pixel_size=f"{row['pixel_size_mm']:g}", landmarks=lines)
            check(row["question"] == expected, f"{tid}: question text differs")
            check(within(np.array(row["junior_px"]), key, tol_px) == row["junior_n_within"], f"{tid}: junior_n_within")
            check(within(np.array(row["senior_px"]), key, tol_px) == row["senior_n_within"], f"{tid}: senior_n_within")
            template = report["blind_templates"][group_of[rec["device"]]][str(folds[c])]
            best = blind_best(key, tol_px, template)
            check(
                best == row["blind_best_n_within"], f"{tid}: blind_best_n_within {row['blind_best_n_within']} != {best}"
            )
            check(best < K["tasks"], f"{tid}: a blind shape reaches {best} of 29")
            check_scorer(row, problems)
            image = row["image"]["bytes"]
            markers = jpeg_markers(image)
            check(
                markers[:1] == [0xE0]
                and 0xC0 in markers
                and 0xC2 not in markers
                and 0xE1 not in markers
                and 0xFE not in markers,
                f"{tid}: JPEG is not baseline JFIF without EXIF or comments ({[hex(m) for m in markers]})",
            )
            picture = Image.open(io.BytesIO(image))
            check(picture.mode == "L" and picture.size == (w, h), f"{tid}: image is {picture.mode} {picture.size}")
            check(hashlib.sha256(image).hexdigest() == row["jpeg_sha256"], f"{tid}: jpeg_sha256 differs")
            check(len(image) < 2.5e6, f"{tid}: image is {len(image) / 1e6:.1f} MB")
            jpeg, size, areas, _ = fresh[c]
            check(size == (sw, sh), f"{tid}: source size differs")
            check(row["text_boxes"] == areas, f"{tid}: text_boxes {row['text_boxes']} differ from {areas}")
            if jpeg is not None:
                check(jpeg == image, f"{tid}: image differs from a fresh render of the cached source")
            pts = np.concatenate([rec["key"], rec["junior"], rec["senior"]])
            for box in areas:
                near = (
                    (pts[:, 0] >= box[0] - 20)
                    & (pts[:, 0] < box[2] + 20)
                    & (pts[:, 1] >= box[1] - 20)
                    & (pts[:, 1] < box[3] + 20)
                )
                check(not near.any(), f"{tid}: a landmark lies under the blacked-out text")

    counts = report["counts"]
    check(counts["tasks"] == len(all_rows), "report: task count differs from the parquet rows")
    for config in ("tasks", "strict"):
        for split in SPLITS:
            check(report["configs"][config][split]["tasks"] == len(rows_by_split[split]), f"report: {config}/{split}")
    check((dataset / "README.md").exists(), "dataset card missing")

    encoded = sum(1 for f in fresh.values() if f[0] is not None)
    print(f"checked {len(all_rows)} rows, decoded {len(fresh)} candidate images, re-encoded {encoded}")
    if problems.messages:
        for message in problems.messages:
            print("FAIL", message)
        print(f"{len(problems.messages)} problems")
        return 1
    print("all checks passed")
    return 0


def report_size(c: str, rows: dict[str, dict], rec: dict, work: Path) -> tuple[int, int, int, int]:
    """Task-image and source sizes of a case: from its row, or (for a dropped case) from the cached source header."""
    if c in rows:
        r = rows[c]
        return r["width"], r["height"], r["source_width"], r["source_height"]
    sw, sh = Image.open(io.BytesIO(member_bytes(work, rec["member"]))).size
    f = min(1.0, LONG_SIDE / max(sw, sh))
    w, h = (round(sw * f), round(sh * f)) if f < 1 else (sw, sh)
    return w, h, sw, sh


def to_task(pts: np.ndarray, rec: dict, w: int, h: int, sw: int, sh: int) -> np.ndarray:
    return (pts + 0.5) * np.array([w / sw, h / sh]) - 0.5


def task_pixel(device_size: float, rec: dict, w: int, h: int, sw: int, sh: int) -> float:
    return round(device_size * max(sw, sh) / max(w, h), 4)


if __name__ == "__main__":
    sys.exit(main())
