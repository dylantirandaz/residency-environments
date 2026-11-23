# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "nibabel>=5.2",
#     "numpy>=2.1",
#     "pyarrow>=17.0",
#     "scipy>=1.14",
# ]
#
# [tool.uv]
# exclude-newer = "2026-11-01T00:00:00Z"
# ///
"""Validate a built ``afids-brain-fiducials`` dataset against the cached OpenNeuro sources.

It does not import ``build_dataset.py``. From the cached snapshot files it checks every checksum, then rebuilds with
its own code every subject's key and rater placements (read from the ``.fcsv`` files by fiducial number), the
tolerances (leave-one-rater-out 95th percentiles), each volume's resampling, head mask, crop and grey-level window,
and the near-duplicate check. The placements the released ground truth leaves out (where it is the mean of all raters
but one) are found again and left out of the tolerances and the human reference. Then it checks every row: ids, rank
order, the key and every rater in crop voxels, the left-out placements, the human-reference counts, the tolerances, the
expected answer, the prompt (rendered from the template in ``build_report.json`` with the rebuilt tolerances, its quotes
checked against the pinned AFIDs protocol), the task file (``.npy`` format, re-rendered from the source and compared
voxel by voxel), the head-mask centroids, the split (train and test shards only, each subject in the split the salted-hash
rule gives it, no subject in both) and the guessable-case filter (every blind shape family recomputed with this
script's own k-means from the train subjects, cross-fitted within train: three frames, all train subjects or the same
source, mean, median and k-means shapes over several seeds). Every subject missing from the dataset must have a verified reason. Finally the environment's scorer must give
the expected answer 1, near answers the right reward and malformed answers 0.

    uv run generators/afids-brain-fiducials/validate_dataset.py --work-dir ~/afids-build

Exits non-zero if any check fails.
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
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel
import numpy as np
import pyarrow.parquet as pq
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_SHA256 = "8942c8867db8c725cc90ff06b8aaafd791abdfc7ade9dce7c0c63167fff0b01f"
PROTOCOL_SHA256 = "e45a8fd9230d599d77c443d3ca24570062c0a3dcf80f82d6f2cf77e73d68ff7b"
SALT = "afids-brain-fiducials-v1"
RATERS = {"ds004471": 5, "ds004470": 3}
SHAPE = np.array([150, 200, 160])
K_STRICT = 32
SPLITS = ("train", "test")
KMEANS_KS = (3, 5)
KMEANS_SEEDS = 5
KMEANS_RESTARTS = 4
KMEANS_SEED = 20261121
"""The guessable-case filter as the dataset card describes it: k-means with k-means++ starts from
``numpy.random.default_rng(KMEANS_SEED + 1000 * seed + i)`` (``i``: the case's position, sources in manifest order and
subjects sorted), best of ``KMEANS_RESTARTS`` by inertia, Lloyd's iterations until the assignment stops changing."""
MAX_CHANGED_VOXELS = 0.0005
"""A fresh render may differ from the stored volume by one grey level in this share of voxels (floating-point order
across library builds), and nowhere by more."""


def load_scoring():
    """``environments/afids-brain-fiducials/afids_brain_fiducials/scoring.py``, which imports only the standard
    library."""
    path = ROOT / "environments/afids-brain-fiducials/afids_brain_fiducials/scoring.py"
    spec = importlib.util.spec_from_file_location("afids_scoring", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["afids_scoring"] = module
    spec.loader.exec_module(module)
    return module


scoring = load_scoring()
NAMES = list(scoring.FIDUCIALS)


class Problems:
    def __init__(self) -> None:
        self.items: list[str] = []

    def add(self, message: str) -> None:
        self.items.append(message)
        if len(self.items) <= 200:
            print("FAIL", message, flush=True)


# --------------------------------------------------------------------------------------
# Sources
# --------------------------------------------------------------------------------------
def check_sources(work: Path, problems: Problems) -> dict[str, list[dict]]:
    manifest = json.loads((work / "downloads" / "manifest.json").read_text())
    lines = sorted(f"{d}/{f['path']} {f['size']} {f['id']} {f['url']}" for d, fs in manifest.items() for f in fs)
    if hashlib.sha256("\n".join(lines).encode()).hexdigest() != MANIFEST_SHA256:
        problems.add("manifest: digest differs from the pinned snapshot file lists")
    for dataset, files in manifest.items():
        for f in files:
            data = (work / "downloads" / dataset / f["path"]).read_bytes()
            if f["annexed"]:
                ok = hashlib.sha256(data).hexdigest() == f["id"].split("--")[1].split(".")[0]
            else:
                ok = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == f["id"]
            if not ok or len(data) != f["size"]:
                problems.add(f"{dataset}/{f['path']}: checksum or size differs")
    protocol = (work / "downloads" / "afids-protocol.md").read_bytes()
    if hashlib.sha256(protocol).hexdigest() != PROTOCOL_SHA256:
        problems.add("protocol: checksum differs")
    return manifest


def fcsv_points(path: Path) -> np.ndarray:
    """32 x 3 RAS points by fiducial number; a repeated number described as a left-side fiducial is the next one."""
    rows = [r for r in csv.reader(path.read_text().splitlines()) if r and not r[0].startswith("#")]
    found: dict[int, list[float]] = {}
    for r in rows:
        number = int(r[11])
        if number in found and r[12].strip().lower().startswith("l "):
            number += 1
        assert number not in found, f"{path}: fiducial {number} twice"
        found[number] = [float(v) for v in r[1:4]]
    assert sorted(found) == list(range(1, 33)), f"{path}: numbers {sorted(found)}"
    return np.array([found[i] for i in range(1, 33)])


def subjects(work: Path, manifest: dict[str, list[dict]]) -> dict[str, dict]:
    """source_id -> image path and sha, ground truth and raters (world RAS)."""
    out: dict[str, dict] = defaultdict(lambda: {"raters": {}})
    for dataset, files in manifest.items():
        for f in files:
            p = f["path"]
            if p.endswith("_T1w.nii.gz") and p.startswith("sub-"):
                entry = out[f"{dataset}/{p.split('/')[0]}"]
                entry |= {"image": f"{dataset}/{p}", "sha256": f["id"].split("--")[1].split(".")[0]}
            elif p.endswith("_afids.fcsv"):
                sid = f"{dataset}/{p.split('/')[2]}"
                desc = re.search(r"_desc-([A-Za-z0-9]+)_afids", p).group(1)
                points = fcsv_points(work / "downloads" / dataset / p)
                if desc == "groundtruth":
                    out[sid]["groundtruth"] = points
                else:
                    out[sid]["raters"][desc] = points
    return dict(out)


def left_out(groundtruth: np.ndarray, raters: dict[str, np.ndarray]) -> dict[int, str] | None:
    """Fiducial -> the one rater whose placement the ground truth leaves out of its mean; None if the ground truth is
    neither the mean of all raters nor of all but one at some fiducial."""
    names = sorted(raters)
    found = {}
    for f in range(32):
        if np.linalg.norm(groundtruth[f] - np.mean([raters[n][f] for n in names], 0)) <= 1e-6:
            continue
        fits = [
            n
            for n in names
            if np.linalg.norm(groundtruth[f] - np.mean([raters[m][f] for m in names if m != n], 0)) <= 1e-6
        ]
        if len(fits) != 1:
            return None
        found[f] = fits[0]
    return found


def loo(raters: dict[str, np.ndarray], skip: dict[int, str]) -> dict[str, np.ndarray]:
    """Rater -> 32 distances to the other raters' mean; a skipped placement is nan and not part of any mean."""
    names = sorted(raters)
    out = {n: np.full(32, np.nan) for n in names}
    for f in range(32):
        used = [n for n in names if skip.get(f) != n]
        for n in used:
            out[n][f] = np.linalg.norm(raters[n][f] - np.mean([raters[m][f] for m in used if m != n], 0))
    return out


def kmeans(shapes: np.ndarray, k: int, seed: int) -> np.ndarray:
    flat = shapes.reshape(len(shapes), -1)
    rng = np.random.default_rng(seed)
    best, best_inertia = None, math.inf
    for _ in range(KMEANS_RESTARTS):
        centres = [flat[rng.integers(len(flat))]]
        while len(centres) < k:
            d2 = np.min([((flat - c) ** 2).sum(1) for c in centres], axis=0)
            centres.append(flat[rng.choice(len(flat), p=d2 / d2.sum())])
        centres = np.array(centres)
        labels = None
        for _ in range(1000):
            nearest = ((flat[:, None] - centres[None]) ** 2).sum(-1).argmin(1)
            if labels is not None and np.array_equal(nearest, labels):
                break
            labels = nearest
            centres = np.array([flat[labels == c].mean(0) if (labels == c).any() else centres[c] for c in range(k)])
        inertia = float(((flat - centres[labels]) ** 2).sum())
        if inertia < best_inertia:
            best, best_inertia = centres, inertia
    return best.reshape(k, *shapes.shape[1:])


def blind_shapes(others: np.ndarray, i: int) -> dict[str, np.ndarray]:
    shapes = {"mean": others.mean(0), "median": np.median(others, 0)}
    for k in KMEANS_KS:
        for seed in range(KMEANS_SEEDS):
            for j, c in enumerate(kmeans(others, k, KMEANS_SEED + 1000 * seed + i)):
                shapes[f"km{k}s{seed}_{j}"] = c
    return shapes


def head_centroid_top(volume: np.ndarray) -> np.ndarray:
    """Head-mask centroid of a uint8 volume over its top 120 mm (2 mm Gaussian, 0.2 x p99.5, largest part, filled)."""
    blurred = ndimage.gaussian_filter(volume.astype(np.float32), 2.0)
    labels, _ = ndimage.label(blurred > 0.2 * np.percentile(blurred, 99.5))
    head = ndimage.binary_fill_holes(labels == 1 + int(np.argmax(np.bincount(labels.ravel())[1:])))
    where = np.argwhere(head)
    return where[where[:, 2] > where[:, 2].max() - 120].mean(0)


# --------------------------------------------------------------------------------------
# Volumes
# --------------------------------------------------------------------------------------
def fresh_volume(path: str) -> dict:
    """The crop as the dataset card describes it, written independently of the builder."""
    image = nibabel.load(path)
    data = np.asarray(image.dataobj, dtype=np.float32)
    affine = image.affine
    idx = np.array(np.meshgrid(*[[0, n - 1] for n in data.shape], indexing="ij")).reshape(3, -1)
    world = affine[:3, :3] @ idx + affine[:3, 3:]
    start = np.floor(world.min(1))
    size = (np.ceil(world.max(1)) - start).astype(int) + 1
    inv = np.linalg.inv(affine)
    grid = np.empty(size, np.float32)
    ii, jj = np.meshgrid(start[0] + np.arange(size[0]), start[1] + np.arange(size[1]), indexing="ij")
    for z in range(size[2]):
        pts = np.stack([ii, jj, np.full_like(ii, start[2] + z)], 0).reshape(3, -1)
        grid[:, :, z] = ndimage.map_coordinates(data, inv[:3, :3] @ pts + inv[:3, 3:], order=1, cval=0.0).reshape(
            ii.shape
        )
    blurred = ndimage.gaussian_filter(grid, 2.0)
    labels, count = ndimage.label(blurred > 0.2 * np.percentile(blurred, 99.5))
    largest = 1 + int(np.argmax(np.bincount(labels.ravel())[1:]))
    head = ndimage.binary_fill_holes(labels == largest)
    where = np.argwhere(head)
    top = where[:, 2].max()
    upper = where[where[:, 2] > top - 120]
    cx, cy = upper[:, 0].mean(), upper[:, 1].mean()
    origin = np.array([math.floor(cx + 0.5) - 75, math.floor(cy + 0.5) - 100, top + 10 - 159])
    padded = np.pad(grid, [(300, 300)] * 3)
    mask = np.pad(head, [(300, 300)] * 3)
    box = tuple(slice(o + 300, o + 300 + n) for o, n in zip(origin, SHAPE))
    volume, inside = padded[box], mask[box]
    brain = ndimage.binary_erosion(inside, iterations=12)
    lo, hi = np.percentile(volume[brain], [1.0, 99.0])
    u8 = np.clip(np.round((volume - lo) / (hi - lo) * 255), 0, 255).astype(np.uint8)
    return {
        "u8": u8,
        "origin": start + origin,
        "window": (float(lo), float(hi)),
        "head_centroid": np.argwhere(inside).mean(0),
        "volume_head_centroid": head_centroid_top(u8),
    }


def peaks(volumes: list[np.ndarray]) -> np.ndarray:
    """Phase-correlation peaks of every pair of crops reduced 3 times (Hann window, any shift)."""
    spectra = []
    for v in volumes:
        s = [n // 3 * 3 for n in v.shape]
        r = (
            v[: s[0], : s[1], : s[2]]
            .astype(np.float32)
            .reshape(s[0] // 3, 3, s[1] // 3, 3, s[2] // 3, 3)
            .mean((1, 3, 5))
        )
        w = np.hanning(r.shape[0])[:, None, None] * np.hanning(r.shape[1])[None, :, None]
        spectra.append((np.fft.rfftn((r - r.mean()) * w * np.hanning(r.shape[2])[None, None, :]), r.shape))
    out = np.zeros((len(spectra), len(spectra)))
    for a in range(len(spectra)):
        for b in range(a + 1, len(spectra)):
            x = spectra[a][0] * np.conj(spectra[b][0])
            out[a, b] = out[b, a] = np.fft.irfftn(x / (np.abs(x) + 1e-12), s=spectra[a][1], axes=(0, 1, 2)).max()
    return out


def npy_problem(data: bytes) -> str | None:
    if not data.startswith(b"\x93NUMPY\x01\x00"):
        return "not a version 1.0 .npy file"
    header = data[10 : 10 + int.from_bytes(data[8:10], "little")].decode("latin1")
    if "'descr': '|u1'" not in header or "'fortran_order': False" not in header or "(150, 200, 160)" not in header:
        return f"unexpected .npy header {header.strip()}"
    return None


# --------------------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------------------
def within(guess: np.ndarray, key: np.ndarray, tol: np.ndarray) -> int:
    return int((np.linalg.norm(guess - key, axis=1) <= tol + 1e-9).sum())


def check_scorer(row: dict, problems: Problems) -> None:
    key, tol, tid = row["key_ijk"], row["tolerance_mm"], row["task_id"]
    gold = json.loads(row["answer"])

    def reward(answer_obj: object, prefix: str = "Answer: ") -> float:
        text = answer_obj if isinstance(answer_obj, str) else json.dumps(answer_obj)
        return scoring.score_fiducials(f"Some reasoning.\n{prefix}{text}", key, tol, K_STRICT).reward

    result = scoring.score_fiducials(f"Answer: {row['answer']}", key, tol, K_STRICT)
    if result.reward != 1.0 or result.metrics["n_within"] != 32:
        problems.add(f"{tid}: the expected answer does not score 1 with 32 within tolerance")
    cases = []
    for f in (0, 21, 29):
        name = NAMES[f]
        for offset, expected in ((tol[f] - 0.1, 1.0), (tol[f] + 0.1, 0.0)):
            moved = {n: list(map(float, p)) for n, p in zip(NAMES, key)}
            moved[name][1] += offset
            cases.append((f"{name} moved {offset:.1f} mm", moved, expected))
    dropped = {n: p for n, p in gold.items() if n != "PG"}
    cases.append(("PG missing", dropped, 0.0))
    cases.append(("unknown key added", gold | {"XYZ": [0, 0, 0]}, 1.0))
    cases.append(("two coordinates for AC", gold | {"AC": gold["AC"][:2]}, 0.0))
    cases.append(("AC duplicated", '{"AC": [0, 0, 0], ' + json.dumps(gold)[1:], 0.0))
    cases.append(("list instead of object", json.dumps(list(gold.values())), 0.0))
    cases.append(("fenced json", "```json\n" + json.dumps(gold) + "\n```", 0.0))
    for name, answer_obj, expected in cases:
        if reward(answer_obj) != expected:
            problems.add(f"{tid}: scorer gives the wrong reward for '{name}'")
    if reward(gold, "**Answer:** ") != 1.0:
        problems.add(f"{tid}: scorer rejects a bold Answer prefix")
    if scoring.score_fiducials("No answer here.", key, tol, K_STRICT).reward != 0.0:
        problems.add(f"{tid}: scorer accepts a reply without an answer")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="~/afids-build")
    parser.add_argument("--dataset", help="Dataset directory (default: <work-dir>/dataset).")
    args = parser.parse_args()
    work = Path(args.work_dir).expanduser()
    dataset = Path(args.dataset).expanduser() if args.dataset else work / "dataset"
    problems = Problems()
    report = json.loads((dataset / "build_report.json").read_text())
    if report["partial"]:
        problems.add("report: partial build")

    manifest = check_sources(work, problems)
    protocol = " ".join((work / "downloads" / "afids-protocol.md").read_text().split())
    subs = subjects(work, manifest)
    if sorted(len(s["raters"]) for s in subs.values()) != sorted(RATERS[sid.split("/")[0]] for sid in subs):
        problems.add("sources: rater counts per subject differ from 5 (LHSCPD) and 3 (SNSX)")
    skips = {}
    for sid, s in subs.items():
        found = left_out(s["groundtruth"], s["raters"])
        if found is None:
            problems.add(f"{sid}: ground truth is not a rater mean leaving out at most one rater per fiducial")
        skips[sid] = found or {}
    named = {sid: {NAMES[f]: r for f, r in sorted(k.items())} for sid, k in skips.items() if k}
    if report.get("left_out_placements") != named:
        problems.add("report: left_out_placements differ from the ground truth files")
    if report["counts"].get("rater_placements_left_out") != sum(len(k) for k in skips.values()):
        problems.add("report: rater_placements_left_out differs")
    pairs = np.array([e for sid, s in subs.items() for e in loo(s["raters"], skips[sid]).values()])
    tol = np.maximum(3.0, np.ceil(np.nanpercentile(pairs, 95, axis=0) / 0.5 - 1e-9) * 0.5)
    every = np.array([e for s in subs.values() for e in loo(s["raters"], {}).values()])
    tol_every = np.maximum(3.0, np.ceil(np.percentile(every, 95, axis=0) / 0.5 - 1e-9) * 0.5)
    widened = {NAMES[f]: float(tol_every[f]) for f in range(32) if tol_every[f] != tol[f]}
    if {n: w["tolerance_mm"] for n, w in report.get("tolerances_with_left_out_placements", {}).items()} != widened:
        problems.add(f"report: tolerances with the left-out placements differ from {widened}")

    ids = sorted(subs)
    with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("spawn")) as pool:
        fresh = dict(zip(ids, pool.map(fresh_volume, [str(work / "downloads" / subs[i]["image"]) for i in ids])))
    print(f"re-rendered {len(fresh)} volumes", flush=True)

    files = sorted((dataset / "tasks").glob("*.parquet"))
    if [f.name for f in files] != [f"{split}-00000-of-00001.parquet" for split in sorted(SPLITS)]:
        problems.add(f"dataset: expected one test and one train shard only, found {[f.name for f in files]}")
    rows = []
    for f in files:
        split = f.name.split("-")[0]
        part = [r | {"split": split} for r in pq.read_table(f).to_pylist()]
        expected_order = sorted(part, key=lambda r: hashlib.sha256(f"{SALT}:rank:{r['task_id']}".encode()).hexdigest())
        if [r["rank"] for r in part] != list(range(len(part))) or [r["task_id"] for r in expected_order] != [
            r["task_id"] for r in part
        ]:
            problems.add(f"{split}: ranks are not 0..n-1 in order")
        rows += part
    counts = defaultdict(int)
    for r in rows:
        counts[r["source_id"]] += 1
    for sid, n in counts.items():
        if n > 1:
            problems.add(f"{sid}: appears {n} times")
    for sid in sorted({r["group_id"] for r in rows}):
        in_splits = sorted({r["split"] for r in rows if r["group_id"] == sid})
        if len(in_splits) > 1:
            problems.add(f"{sid}: subject in more than one split ({', '.join(in_splits)})")

    template = report["settings"]["question_template"]
    definitions = report["settings"]["definitions"]
    if [d[0] for d in definitions] != NAMES:
        problems.add("report: definitions are not the 32 fiducials in scorer order")
    for symbol, _, notes in definitions:
        for note in notes:
            if not symbol.startswith("L") and " ".join(note.split()) not in protocol:
                print(f"note  {symbol}: not verbatim in the protocol: {note[:70]}")

    def question(raters: int) -> str:
        lines = "\n".join(
            f"- {s}, {n}. {'. '.join(notes)}. Tolerance {t:g} mm." for (s, n, notes), t in zip(definitions, tol)
        )
        return template.format(raters=raters, fiducials=lines)

    # Guessable-case filter: every blind shape family recomputed, leave one subject out, in the builder's case order.
    reasons = {e["source_id"]: e["reasons"] for e in report["excluded"]}
    order = [sid for dataset in manifest for sid in ids if sid.startswith(dataset + "/")]
    before = [sid for sid in order if not reasons.get(sid, ["blind"])[0].startswith(("a key or rater point", "same "))]
    keys = {sid: subs[sid]["groundtruth"] - fresh[sid]["origin"] for sid in ids}
    stored = {
        r["source_id"]: np.load(io.BytesIO(r["task_file"]), allow_pickle=False)
        for r in rows
        if not npy_problem(r["task_file"])
    }
    volume_head = {
        sid: head_centroid_top(stored[sid]) if sid in stored else fresh[sid]["volume_head_centroid"] for sid in ids
    }
    anchors = {
        "crop": lambda sid: np.zeros(3),
        "head": lambda sid: fresh[sid]["head_centroid"],
        "volume_head": lambda sid: volume_head[sid],
    }
    # The split: per source, the first half of the candidates in salted-hash order is test, the rest train.
    split_of = {}
    for source in RATERS:
        ordered = sorted(
            (sid for sid in before if sid.startswith(source + "/")),
            key=lambda sid: hashlib.sha256(f"{SALT}:split:{sid}".encode()).hexdigest(),
        )
        split_of |= {sid: "test" if n < len(ordered) // 2 else "train" for n, sid in enumerate(ordered)}
    candidates = {split: sorted(s for s in before if split_of[s] == split) for split in SPLITS}
    if report.get("split_candidates") != candidates:
        problems.add("report: split_candidates differ from the split rule")
    # Priors come from the train candidates only; a train case leaves itself out (cross-fitted within train).
    blind_best = {}
    for i, sid in enumerate(before):
        best = (-1, "")
        for anchor, place in anchors.items():
            for pool in ("all", "source"):
                pool_ids = [
                    o
                    for o in before
                    if o != sid and split_of[o] == "train" and (pool == "all" or o.split("/")[0] == sid.split("/")[0])
                ]
                others = np.array([keys[o] - place(o) for o in pool_ids])
                family = anchor if pool == "all" else f"{anchor}_source"
                for name, shape in blind_shapes(others, i).items():
                    best = max(best, (within(shape + place(sid), keys[sid], tol), f"{family}_{name}"))
        blind_best[sid] = best
    print(f"recomputed the guessable-case filter for {len(before)} subjects", flush=True)
    report_best = {sid: (e["n_within"], e["policy"]) for sid, e in report.get("blind_best", {}).items()}
    if report_best != blind_best:
        for sid in sorted(set(report_best) | set(blind_best)):
            if report_best.get(sid) != blind_best.get(sid):
                problems.add(f"{sid}: report blind_best {report_best.get(sid)} differs from {blind_best.get(sid)}")

    kept_ids = [r["source_id"] for r in rows]
    for sid in ids:
        if sid in kept_ids:
            if sid in reasons:
                problems.add(f"{sid}: in the dataset and in the excluded list")
            continue
        if sid not in reasons:
            problems.add(f"{sid}: missing from the dataset without a reason")
        elif reasons[sid][0].startswith("blind"):
            if sid not in blind_best or blind_best[sid][0] < K_STRICT:
                problems.add(f"{sid}: bad blind reason, best blind shape reaches {blind_best.get(sid, (0,))[0]}")
        elif reasons[sid][0].startswith("a key or rater point"):
            points = np.concatenate([subs[sid]["groundtruth"], *subs[sid]["raters"].values()]) - fresh[sid]["origin"]
            if np.min(np.minimum(points, SHAPE - 1 - points)) >= 0:
                problems.add(f"{sid}: bad outside-crop reason, every point lies inside the crop")
        else:
            problems.add(f"{sid}: unverified exclusion reason {reasons[sid][0]}")

    kept_volumes = [fresh[sid]["u8"] for sid in sorted(set(kept_ids) & set(fresh))]
    pk = peaks(kept_volumes)
    for a in range(len(kept_volumes)):
        for b in range(a + 1, len(kept_volumes)):
            if pk[a, b] >= 0.35:
                problems.add(f"pair {a},{b}: kept twice (same scan, phase peak {pk[a, b]:.3f})")
    if abs(pk.max() - report["near_duplicates"]["phase_peak_max"]) > 0.01 and len(kept_volumes) == len(ids) - len(
        reasons
    ):
        print(f"note  phase peak max {pk.max():.4f}, report {report['near_duplicates']['phase_peak_max']}")

    for r in rows:
        tid, sid = r["task_id"], r["source_id"]
        if sid not in subs:
            problems.add(f"{tid}: unknown source_id {sid}")
            continue
        s, f = subs[sid], fresh[sid]
        if tid != hashlib.sha1(f"{SALT}:{sid}".encode()).hexdigest()[:12]:
            problems.add(f"{tid}: task_id is not the salted hash of source_id")
        if r["group_id"] != sid or r["case_id"] != sid:
            problems.add(f"{tid}: group_id or case_id differs from the subject")
        if split_of.get(sid) != r["split"]:
            problems.add(f"{tid}: in {r['split']}, but the split rule puts {sid} in {split_of.get(sid)}")
        dataset_id, subject = sid.split("/")
        if r["source_dataset"] != dataset_id or "sub-" + r["subject"] != subject:
            problems.add(f"{tid}: source_dataset or subject differs")
        if r["source_file"] != s["image"] or r["source_sha256"] != s["sha256"]:
            problems.add(f"{tid}: source file or checksum differs")
        if r["fiducials"] != NAMES:
            problems.add(f"{tid}: fiducial order differs from the scorer")
        key = s["groundtruth"] - f["origin"]
        if not np.allclose(r["crop_origin_ras_mm"], f["origin"], atol=1e-9):
            problems.add(f"{tid}: crop origin differs from a fresh render")
        if np.abs(np.array(r["key_ijk"]) - key).max() > 1e-6:
            problems.add(f"{tid}: key point differs from the ground truth file")
        if json.loads(r["answer"]) != {n: [round(c, 1) for c in p] for n, p in zip(NAMES, r["key_ijk"])}:
            problems.add(f"{tid}: answer does not match the key")
        if not np.allclose(r["tolerance_mm"], tol, atol=1e-9) or r["k_required_strict"] != K_STRICT:
            problems.add(f"{tid}: tolerance_mm differs or k_required_strict is not 32")
        names = sorted(s["raters"])
        if r["rater_ids"] != names:
            problems.add(f"{tid}: rater ids differ")
        elif np.abs(np.array(r["raters_ijk"]) - np.array([s["raters"][n] - f["origin"] for n in names])).max() > 1e-6:
            problems.add(f"{tid}: rater points differ")
        errors = loo(s["raters"], skips[sid])
        if r["rater_loo_n_within"] != [int(((errors[n] <= tol + 1e-9) | np.isnan(errors[n])).sum()) for n in names]:
            problems.add(f"{tid}: rater_loo_n_within differs")
        if r["rater_left_out"] != [f"{rater}:{NAMES[f]}" for f, rater in sorted(skips[sid].items())]:
            problems.add(f"{tid}: rater_left_out differs from the ground truth files")
        if r["rater_key_n_within"] != [within(s["raters"][n] - f["origin"], key, tol) for n in names]:
            problems.add(f"{tid}: rater_key_n_within differs")
        gap = np.linalg.norm(s["groundtruth"] - np.mean(list(s["raters"].values()), 0), axis=1)
        if abs(r["key_rater_mean_max_mm"] - gap.max()) > 1e-9 or len(r["key_differs_from_rater_mean"]) != int(
            (gap > 1e-6).sum()
        ):
            problems.add(f"{tid}: key versus rater-mean columns differ")
        margin = np.min(np.minimum(key, SHAPE - 1 - key))
        if abs(r["min_key_margin_vox"] - margin) > 1e-6 or margin < 0:
            problems.add(f"{tid}: min_key_margin_vox differs or a key lies outside the volume")
        if not np.allclose(r["head_centroid_ijk"], f["head_centroid"], atol=1e-6):
            problems.add(f"{tid}: head centroid differs")
        if not np.allclose(r["volume_head_centroid_ijk"], volume_head[sid], atol=1e-6):
            problems.add(f"{tid}: volume head centroid differs from the stored volume's")
        if not np.allclose(r["intensity_window"], f["window"], rtol=1e-5):
            problems.add(f"{tid}: intensity window differs")
        if r["question"] != question(RATERS[dataset_id]):
            problems.add(f"{tid}: question text differs")
        if r["task_file_name"] != "brain_t1.npy" or list(r["shape"]) != [150, 200, 160]:
            problems.add(f"{tid}: task file name or shape differs")
        if problem := npy_problem(r["task_file"]):
            problems.add(f"{tid}: {problem}")
        else:
            stored = np.load(io.BytesIO(r["task_file"]), allow_pickle=False)
            diff = np.abs(stored.astype(np.int16) - f["u8"].astype(np.int16))
            if diff.max() > 1 or (diff > 0).mean() > MAX_CHANGED_VOXELS:
                problems.add(
                    f"{tid}: task file differs from a fresh render (max {diff.max()}, {(diff > 0).sum()} voxels)"
                )
        if hashlib.sha256(r["task_file"]).hexdigest() != r["task_file_sha256"]:
            problems.add(f"{tid}: task_file_sha256 differs")
        best = blind_best.get(sid, (None, None))
        if (r["blind_best_n_within"], r["blind_best_policy"]) != best:
            problems.add(f"{tid}: blind_best_n_within {r['blind_best_n_within']} differs from {best[0]}")
        if max(r["blind_best_n_within"], best[0] or 0) >= K_STRICT:
            problems.add(f"{tid}: a blind shape passes this task")
        check_scorer(r, problems)

    for split in SPLITS:
        if report["splits"].get(split) != sorted(r["source_id"] for r in rows if r["split"] == split):
            problems.add(f"report: {split} split membership differs from the rows")
    if sorted(report["splits"]) != sorted(SPLITS) or report["counts"]["tasks"] != len(rows):
        problems.add("report: split names or task count differ from the rows")
    if report["source_sha256"] != {r["source_file"]: r["source_sha256"] for r in rows}:
        problems.add("report: source checksums differ from the rows")
    for symbol, t in zip(NAMES, tol):
        if report["tolerances"][symbol]["tolerance_mm"] != t:
            problems.add(f"report: tolerance of {symbol} differs")

    print(f"checked {len(rows)} rows, {len(subs)} subjects")
    if problems.items:
        print(f"{len(problems.items)} problems")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
