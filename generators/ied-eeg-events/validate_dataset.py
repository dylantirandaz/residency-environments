# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "datasets==5.2.0",
#     "numpy==2.5.5",
#     "pillow==12.1.1",
#     "pyarrow==26.0.1",
#     "scipy==1.18.1",
# ]
# ///
"""Validate a built ``ied-eeg-events`` dataset against the vEpiSet source data.

Independent of the builder: nothing is imported from ``build_dataset.py``. This script re-implements the window
rules and their greedy placement, the key-consistency check, the per-patient cap, the blind policies, the patient
split, the three cheap detectors with their tuning, and the seeded order, and recomputes every task from the records
the build staged (``<work-dir>/stage``). ``--spot-check N`` re-reads N MAT files from figshare by range requests and
requires the staged events and samples to equal the source.

Every row of every split is then checked: ids, provenance, the key, the answer, the three task files (exact eeg.npy
bytes, the channel list, a plain grayscale PNG of the expected size), every rule, the flags, the patient-disjoint split
and the order. The set of tasks must be exactly the windows the rules allow, so none is missing. The environment's
scorer (``environments/ied-eeg-events/ied_eeg_events/scoring.py``, ``score_events(reply, key_s, rule)``) must accept
every expected answer under both rules and judge near misses as the rules say (``tasks``: F1 >= 0.8; ``strict``:
every mark paired and at most max(1, k // 4) unpaired times for k marks); until the environment exists the validator's
own reference scorer stands in, and the output says so. ``--scoring FILE`` checks another scorer file instead.

    uv run generators/ied-eeg-events/validate_dataset.py --work-dir ~/ied-eeg-events

``--rebuild DIR`` also compares key columns and task-file hashes with a second build from the same stage.
Exits non-zero if any check fails.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import random
import re
import struct
import sys
import urllib.request
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import scipy.io
from PIL import Image, ImageDraw
from scipy.signal import butter, find_peaks, sosfiltfilt

SEED = "ied-eeg-events-v1"
ENTRY_LIST_SHA256 = "0d88ee168d8c0cc28919af8b699096aae676ff5607a9db7d268c69f840707047"
DOWNLOAD_URL = "https://ndownloader.figshare.com/files/53623010"
USER_AGENT = "ied-eeg-events-validate/1.0 (open-source dataset validation)"
INFO_NAME = "opensource-dataset/MAT_Files/base_info.csv"
SPLITS = ("train", "test")
FS, WIN_S = 500, 60
WIN = FS * WIN_S
COUNT = (2, 15)
EDGE, PAD, SPACING, CAP = 0.5, 2.0, 0.42, 15
HALF, AMP_HALF, ALIGN, EXCLUDE, GAP = 75, 50, 20, 150, 50  # samples: 150, 100, 40, 300, 100 ms
MIN_UV = 40.0
FLOOR = 0.5
TOL = 0.2 + 1e-6
F1_PASS = 0.8
MARKS_PER_EXTRA = 4  # strict: every mark paired, at most max(1, k // 4) unpaired listed times
QUANTILES = (50, 30, 70, 10, 90)
PHASES = (0.1, 0.3, 0.5, 0.7, 0.9)
DETECTORS = ("amplitude", "line_length", "spike_detector")
GRID = tuple(round(float(x), 3) for x in np.geomspace(1.5, 400.0, 160))
NAMES = "Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T3 T4 T5 T6 Fz Cz Pz T1 T2 A1 A2 POL1 POL2 POL3 POL4 POL5 POL6".split()
BIPOLAR = (
    "Fp1-F7 F7-T3 T3-T5 T5-O1 Fp2-F8 F8-T4 T4-T6 T6-O2 Fp1-F3 F3-C3 C3-P3 P3-O1 Fp2-F4 F4-C4 C4-P4 P4-O2 "
    "Fz-Cz Cz-Pz T1-T2"
).split()
PNG_SIZE = (1980, 1386)
QUESTION = (
    "The working directory holds 60 s of clinical scalp EEG from a patient evaluated for epilepsy (long-term "
    "video-EEG, 500 samples per second). eeg.npy is an int16 NumPy array of shape (29, 30000) in microvolts, one row "
    "per channel in the order of channels.txt: rows 0 to 22 are the 10-20 electrodes plus T1, T2, A1 and A2, "
    "recorded against the average of C3 and C4, and rows 23 to 28 (POL1 to POL6) are two ECG and four deltoid EMG "
    "leads in an unknown order. The data were band-pass filtered 0.1 to 70 Hz with a 50 Hz notch, and overview.png "
    "plots the whole window in a bipolar montage. List the time of every interictal epileptiform discharge. Each "
    "discharge is marked once, at its negative peak; a brief burst of spike-and-wave or polyspike complexes usually "
    "carries a single mark rather than one per complex, and no two marks are closer than 0.42 s. The marks include "
    "low-amplitude discharges with the same field as larger ones.\n\n"
    'End your reply with a line of the form "Answer: [t1, t2, ...]" giving the times in seconds from the start of '
    "the window."
)
FLAG_COLUMNS = [f"{d}_solved" for d in DETECTORS] + ["cheap_solved"]
FLAG_COLUMNS += [f"{d}_solved_strict" for d in DETECTORS] + ["cheap_solved_strict"]


class Problems:
    def __init__(self) -> None:
        self.items: list[str] = []

    def add(self, where: str, message: str) -> None:
        self.items.append(f"{where}: {message}")

    def check(self, ok: bool, where: str, message: str) -> None:
        if not ok:
            self.add(where, message)


# --------------------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------------------
def pairs_matched(guess, key) -> int:
    guess, key = sorted(guess), sorted(key)
    n = a = b = 0
    while a < len(guess) and b < len(key):
        d = guess[a] - key[b]
        if abs(d) <= TOL:
            n, a, b = n + 1, a + 1, b + 1
        elif d < 0:
            a += 1
        else:
            b += 1
    return n


def ok(guess, key, rule: str) -> bool:
    m = pairs_matched(guess, key)
    if rule == "strict":
        return m == len(key) and len(guess) - m <= max(1, len(key) // MARKS_PER_EXTRA)
    return 2 * m / (len(guess) + len(key)) >= F1_PASS


class ReferenceScorer:
    """Stands in for the environment's scorer until it exists: parses the last ``Answer: [...]`` line."""

    class Evaluation:
        def __init__(self, reward: float) -> None:
            self.reward = reward

    def score_events(self, reply: str, key_s: list[float], rule: str):
        lines = [x for x in reply.splitlines() if x.strip().startswith("Answer:")]
        times = json.loads(lines[-1].split(":", 1)[1]) if lines else None
        return self.Evaluation(float(times is not None and ok(times, key_s, rule)))


def load_scoring(override: str | None = None):
    path = Path(__file__).resolve().parents[2] / "environments/ied-eeg-events/ied_eeg_events/scoring.py"
    if override:
        path = Path(override).expanduser()
    if not path.exists():
        print(f"note: {path} does not exist yet; the reference scorer stands in", flush=True)
        return ReferenceScorer()
    spec = importlib.util.spec_from_file_location("ied_scoring", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["ied_scoring"] = module
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------------------
# Signals
# --------------------------------------------------------------------------------------
def montage(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    rows = []
    for pair in BIPOLAR:
        a, b = pair.split("-")
        rows.append(x[NAMES.index(a)] - x[NAMES.index(b)])
    return np.array(rows)


def filt(x: np.ndarray, band) -> np.ndarray:
    kind = "highpass" if np.ndim(band) == 0 else "bandpass"
    return sosfiltfilt(butter(3, band, btype=kind, fs=FS, output="sos"), x, axis=-1)


def pearson_track(y: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Correlation of template ``t`` with every same-sized segment of ``y`` (the segment starting at entry i)."""
    c, length = t.shape
    tc = (t - t.mean()).ravel()
    num = np.zeros(y.shape[1] - length + 1)
    size = 1 << int(np.ceil(np.log2(y.shape[1] + length)))
    for ch in range(c):
        spectrum = np.fft.rfft(y[ch], size) * np.conj(np.fft.rfft(tc[ch * length : (ch + 1) * length], size))
        num += np.fft.irfft(spectrum, size)[: len(num)]
    col = y.sum(0)
    csum = np.cumsum(np.r_[0.0, col])
    csq = np.cumsum(np.r_[0.0, (y**2).sum(0)])
    s, q = csum[length:] - csum[:-length], csq[length:] - csq[:-length]
    var = np.maximum(q - s * s / (c * length), 1e-12)
    return num / (np.sqrt(var) * np.linalg.norm(tc))


def consistency(band: np.ndarray, disp: np.ndarray, marks: np.ndarray, start: int) -> dict:
    inside = marks[(marks >= start) & (marks < start + WIN_S)]
    idx = np.rint(inside * FS).astype(int)
    segs = np.array([band[:, i - HALF : i + HALF + 1] for i in idx])
    tmpl = segs.mean(0)
    top = int(np.ptp(tmpl, axis=1).argmax())

    def p2p(i: int, ch: int) -> float:
        return float(disp[ch, i - AMP_HALF : i + AMP_HALF + 1].max() - disp[ch, i - AMP_HALF : i + AMP_HALF + 1].min())

    best = [max(p2p(i, ch) for ch in range(len(BIPOLAR))) for i in idx]
    rm, am = [], []
    for k, i in enumerate(idx):
        loo = (segs.sum(0) - segs[k]) / (len(idx) - 1)
        r = pearson_track(band[:, i - ALIGN - HALF : i + ALIGN + HALF + 1], loo)
        j = int(r.argmax())
        rm.append(float(r[j]))
        am.append(p2p(i - ALIGN + j, top))
    a = max(start * FS, HALF + AMP_HALF)
    b = min((start + WIN_S) * FS, band.shape[1] - HALF - AMP_HALF)
    r = pearson_track(band[:, a - HALF : b + HALF], tmpl)
    peaks = find_peaks(r, distance=GAP)[0]
    cands = []
    for p in peaks:
        i = a + int(p)
        if np.abs(marks * FS - i).min() > EXCLUDE:
            cands.append((float(r[p]), p2p(i, top)))
    dominated = any(rc >= FLOOR and rc >= x and ac >= y for rc, ac in cands for x, y in zip(rm, am))
    literal = not any(rc >= x and ac >= y for rc, ac in cands for x, y in zip(rm, am))
    return {
        "weak": min(best) < MIN_UV,
        "dominated": dominated,
        "literal": literal,
        "min_amp": min(best),
        "min_corr": min(rm),
        "top": max(cands, default=None),
        "channel": BIPOLAR[top],
    }


# --------------------------------------------------------------------------------------
# Windows
# --------------------------------------------------------------------------------------
def runs(events, duration: float) -> list[tuple[float, float]]:
    out, opened, previous = [], None, None
    for t, _, label in sorted(events, key=lambda e: float(e[0])):
        if label not in ("!start", "!end"):
            continue
        if label == "!start":
            opened = float(t)
        else:
            begin = opened if opened is not None else previous if previous is not None else 0.0
            out.append((begin, float(t)))
            opened = None
        previous = float(t)
    return out + ([(opened, duration)] if opened is not None else [])


def basic_rule(marks: np.ndarray, spans, s: int) -> str | None:
    e = s + WIN_S
    if any(a < e + PAD and b > s - PAD for a, b in spans):
        return "run_overlap"
    inside = marks[(marks >= s) & (marks < e)]
    if not COUNT[0] <= len(inside) <= COUNT[1]:
        return "ied_count"
    if (np.abs(marks - s) < EDGE).any() or (np.abs(marks - e) < EDGE).any():
        return "edge_mark"
    if np.diff(inside).min() < SPACING:
        return "mark_spacing"
    return None


def pick_windows(valid: list[int], seed: str) -> list[int]:
    rng, ok_starts, out, free = random.Random(seed), set(valid), [], 0
    for s in valid:
        if s < free:
            continue
        run = [s]
        while run[-1] + 1 in ok_starts and len(run) < WIN_S:
            run.append(run[-1] + 1)
        out.append(rng.choice(run))
        free = out[-1] + WIN_S
    return out


def place(meta: dict, samples: np.ndarray) -> dict:
    n = meta["n_samples"]
    marks = np.array(sorted(float(t) for t, _, label in meta["events"] if label == "!"))
    spans = runs(meta["events"], n / FS)
    bip = montage(samples)
    band, disp = filt(bip, [1.0, 35.0]), filt(bip, 1.0)
    basic_ok, full_ok, tally = [], {}, Counter()
    for s in range(0, n // FS - WIN_S + 1):
        rule = basic_rule(marks, spans, s)
        if rule is None:
            basic_ok.append(s)
            check = consistency(band, disp, marks, s)
            rule = "weak_mark" if check["weak"] else "key_consistency" if check["dominated"] else None
            if rule is None:
                full_ok[s] = check
        tally[rule or "kept"] += 1
    plain = pick_windows(basic_ok, f"{SEED}:place:source:{meta['patient']}")
    full = []
    for s in pick_windows(sorted(full_ok), f"{SEED}:place:full:{meta['patient']}"):
        key = [round(float(t - s), 3) for t in marks[(marks >= s) & (marks < s + WIN_S)]]
        full.append({"patient": meta["patient"], "start": s, "key": key, "check": full_ok[s]})
    return {"plain": plain, "full": full, "tally": tally}


def even(n: int, phase: float = 0.5) -> list[float]:
    return [round(EDGE + (WIN_S - 2 * EDGE) * (k + phase) / n, 3) for k in range(n)]


def common_positions(positions: list[float], n: int) -> list[float]:
    hist = np.histogram(positions, bins=150, range=(0, WIN_S))[0]
    order = sorted(range(150), key=lambda k: (-hist[k], k))
    return [round((k + 0.5) * 0.4, 3) for k in sorted(order[:n])]


def blind(w: dict, others: list[dict]) -> dict[str, list[bool]]:
    n = len(w["key"])
    counts = [len(o["key"]) for o in others]
    positions = [t for o in others for t in o["key"]]
    qcounts = [max(1, round(float(np.percentile(counts, q)))) for q in QUANTILES]
    rng = random.Random(f"{SEED}:uniform:{w['patient']}:{w['start']}")
    uniform = [sorted(round(rng.uniform(EDGE, WIN_S - EDGE), 3) for _ in range(n)) for _ in range(5)]
    prior = common_positions(positions, n)
    prior_extra = common_positions(positions, n + max(1, n // MARKS_PER_EXTRA))
    shifts = (0.0, -0.4, -0.2, 0.2, 0.4)
    guesses = {
        "spaced_quantile_count": [even(c) for c in qcounts],
        "spaced_true_count": [even(n, p) for p in PHASES],
        "uniform_true_count": uniform,
        "position_prior": [common_positions(positions, c) for c in qcounts],
        "position_prior_true_count": [[round(t + d, 3) for t in prior] for d in shifts],
        "position_prior_true_count_plus_allowance": [[round(t + d, 3) for t in prior_extra] for d in shifts],
    }
    return {
        f"{name}/{rule}": [ok(g, w["key"], rule) for g in lists]
        for name, lists in guesses.items()
        for rule in ("tasks", "strict")
    }


def saliency(x: np.ndarray, detector: str) -> np.ndarray:
    y = filt(montage(x), [3.0, 45.0])
    if detector == "amplitude":
        f = np.abs(y)
    elif detector == "line_length":
        d = np.abs(np.diff(y, axis=1, prepend=y[:, :1]))
        f = np.array([np.convolve(row, np.ones(40), "same") for row in d])
    else:
        f = np.zeros_like(y)
        f[:, 1:-1] = np.abs(y[:, 1:-1] ** 2 - y[:, :-2] * y[:, 2:])
    f /= np.maximum(np.median(f, axis=1, keepdims=True), 1e-9)
    return np.convolve(np.sort(f, axis=0)[-3:].mean(0), np.full(10, 0.1), "same")


def peaks_at(score: np.ndarray, threshold: float) -> list[float]:
    return [round(p / FS, 3) for p in find_peaks(score, height=threshold, distance=250)[0]]


def split_patients(counts: dict[str, int]) -> dict[str, str]:
    """Blocks of ten patients by window count, each shuffled and halved (first half to test), then greedy swaps of a
    test and a train patient inside one block toward half the tasks in test."""
    order = sorted(counts, key=lambda p: (-counts[p], hashlib.sha256(f"{SEED}:split:{p}".encode()).hexdigest()))
    rng = random.Random(f"{SEED}:split")
    blocks = [order[k : k + 10] for k in range(0, len(order), 10)]
    out = {}
    for block in blocks:
        rng.shuffle(block)
        out.update({p: ("test" if slot < len(block) // 2 else "train") for slot, p in enumerate(block)})
    target = sum(counts.values()) // 2
    while True:
        gap = abs(sum(counts[p] for p in out if out[p] == "test") - target)
        best = None
        for b, block in enumerate(blocks):
            for i, p in enumerate(block):
                for j, q in enumerate(block):
                    if out[p] != "test" or out[q] != "train":
                        continue
                    new_gap = abs(sum(counts[x] for x in out if out[x] == "test") - counts[p] + counts[q] - target)
                    rank = (new_gap, -i, j, b)
                    if new_gap < gap and (best is None or rank < best[0]):
                        best = (rank, p, q)
        if best is None:
            return out
        out[best[1]], out[best[2]] = "train", "test"


# --------------------------------------------------------------------------------------
# Source and stage
# --------------------------------------------------------------------------------------
def fetch(a: int, b: int) -> bytes:
    req = urllib.request.Request(DOWNLOAD_URL, headers={"User-Agent": USER_AGENT, "Range": f"bytes={a}-{b - 1}"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return r.read()


def spot_check(work: Path, entries: list[dict], metas: list[dict], n: int, problems: Problems) -> None:
    chosen = random.Random(f"{SEED}:spot").sample([m for m in metas if m["has_samples"]], n)
    by_name = {e["name"]: e for e in entries}
    for meta in chosen:
        e = by_name[meta["zip_name"]]
        head = fetch(e["offset"], e["offset"] + 30)
        start = e["offset"] + 30 + sum(struct.unpack("<HH", head[26:30]))
        raw = zlib.decompress(fetch(start, start + e["compressed"]), -15)
        problems.check(zlib.crc32(raw) == e["crc32"], meta["patient"], "spot check: CRC-32 differs from the zip")
        mat = scipy.io.loadmat(io.BytesIO(raw))
        events = [[str(a).strip(), str(b).strip(), str(c).strip()] for a, b, c in mat["events"]]
        problems.check(events == meta["events"], meta["patient"], "spot check: staged events differ from the source")
        staged = np.load(work / "stage" / f"{meta['patient']}.npy")
        problems.check(
            np.array_equal(np.rint(mat["eeg_data"] * 1e6).astype(np.int16), staged),
            meta["patient"],
            "spot check: staged samples differ from the source",
        )
        print(f"spot-checked {meta['patient']} against figshare", flush=True)


def read_stage(work: Path, problems: Problems) -> tuple[list[dict], list[dict]]:
    entries = json.loads((work / "source" / "entries.json").read_text())
    lines = sorted(f"{e['name']} {e['crc32']:08x} {e['compressed']} {e['size']}" for e in entries)
    problems.check(
        hashlib.sha256("\n".join(lines).encode()).hexdigest() == ENTRY_LIST_SHA256, "source", "entry list differs"
    )
    info_bytes = (work / "stage" / "base_info.csv").read_bytes()
    info_crc = next(e["crc32"] for e in entries if e["name"] == INFO_NAME)
    problems.check(zlib.crc32(info_bytes) == info_crc, "source", "base_info.csv differs from the zip")
    info = {r["file_name"]: r for r in csv.DictReader(io.StringIO(info_bytes.decode()))}
    metas = []
    for e in sorted((e for e in entries if e["name"].endswith(".mat")), key=lambda e: e["name"]):
        meta = json.loads((work / "stage" / f"{Path(e['name']).stem}.json").read_text())
        problems.check(meta["crc32"] == e["crc32"], meta["patient"], "staged CRC-32 differs from the zip")
        age = info[meta["patient"]]["age"]
        meta["sex"], meta["age"] = info[meta["patient"]]["sex"], None if age == "None" else int(age)
        metas.append(meta)
    return entries, metas


def samples_of(work: Path, meta: dict) -> np.ndarray:
    x = np.load(work / "stage" / f"{meta['patient']}.npy")
    assert hashlib.sha256(x.tobytes()).hexdigest() == meta["samples_sha256"], f"{meta['patient']}: stage changed"
    return x


def expected(work: Path, metas: list[dict]) -> dict:
    """Every window the rules allow, with its split, blind results and detector outputs."""
    placed, plain, tally = [], 0, Counter()
    for meta in metas:
        if sum(label == "!" for _, _, label in meta["events"]) < COUNT[0]:
            continue
        r = place(meta, samples_of(work, meta))
        plain += len(r["plain"])
        tally.update(r["tally"])
        full = r["full"]
        if len(full) > CAP:
            keep = sorted(random.Random(f"{SEED}:cap:{meta['patient']}").sample(range(len(full)), CAP))
            r["capped"] = [full[k] for k in keep]
        else:
            r["capped"] = full
        placed.append(r)
        print(f"placed {meta['patient']}: {len(full)} windows", flush=True)
    capped = [w for r in placed for w in r["capped"]]
    kept, guessable = [], []
    for w in capped:
        w["blind"] = blind(w, [o for o in capped if o["patient"] != w["patient"]])
        passed_by = ["/".join(reversed(key.rsplit("/", 1))) for key, hits in w["blind"].items() if any(hits)]
        if passed_by:
            guessable.append((f"{w['patient']}/{w['start']:04d}", sorted(passed_by)))
        else:
            kept.append(w)
    split_of = split_patients(dict(Counter(w["patient"] for w in kept)))
    by_id = {m["patient"]: m for m in metas}
    cache: dict = {}
    for w in kept:
        if w["patient"] not in cache:
            cache = {w["patient"]: samples_of(work, by_id[w["patient"]])}
        w["x"] = cache[w["patient"]][:, w["start"] * FS : w["start"] * FS + WIN]
        w["split"] = split_of[w["patient"]]
        w["found"] = {
            d: [peaks_at(score, t) for t in GRID] for d, score in ((d, saliency(w["x"], d)) for d in DETECTORS)
        }
    tuned = {}
    train = [w for w in kept if w["split"] == "train"]
    for d in DETECTORS:
        for rule in ("tasks", "strict"):
            hits = [sum(ok(w["found"][d][k], w["key"], rule) for w in train) for k in range(len(GRID))]
            tuned[d, rule] = (GRID[int(np.argmax(hits))], max(hits))
    for w in kept:
        w["flags"] = {}
        for rule, suffix in (("tasks", ""), ("strict", "_strict")):
            hits = {d: ok(w["found"][d][GRID.index(tuned[d, rule][0])], w["key"], rule) for d in DETECTORS}
            w["flags"].update({f"{d}_solved{suffix}": v for d, v in hits.items()})
            w["flags"][f"cheap_solved{suffix}"] = any(hits.values())
    return {
        "tasks": {f"{w['patient']}/{w['start']:04d}": w for w in kept},
        "plain": plain,
        "placed": sum(len(r["full"]) for r in placed),
        "capped": len(capped),
        "guessable": sorted(guessable),
        "tally": tally,
        "split_of": split_of,
        "tuned": tuned,
    }


def read_split(root: Path, split: str) -> list[dict]:
    files = sorted((root / "tasks").glob(f"{split}-*.parquet"))
    rows = []
    for f in files:
        rows += pq.read_table(f).to_pylist()
    return rows


def state_of(events, s: int) -> str:
    seen = sorted((float(t), label) for t, _, label in events if label in ("Waking", "Sleeping"))
    states = {label for t, label in seen if s < t < s + WIN_S}
    earlier = [label for t, label in seen if t <= s]
    if earlier:
        states.add(earlier[-1])
    return "unknown" if not states else "mixed" if len(states) > 1 else next(iter(states))


def npy_of(x: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, np.ascontiguousarray(x, dtype=np.int16), allow_pickle=False)
    return buf.getvalue()


def render(x: np.ndarray) -> Image.Image:
    """The overview plot as the card describes it: three 20 s rows of the 19 bipolar channels (1 Hz high-pass),
    22 px apart at 3.5 uV per px, negative up, clipped at 44 px, with 1 s gridlines and second labels."""
    y = filt(montage(x), 1.0)
    image = Image.new("L", PNG_SIZE, 255)
    draw = ImageDraw.Draw(image)
    for row in range(3):
        top = 462 * row + 18
        for s in range(21):
            draw.line([(70 + 95 * s, top - 6), (70 + 95 * s, top + 418)], fill=215)
            draw.text((72 + 95 * s, top - 16), str(20 * row + s), fill=0)
        for k, pair in enumerate(BIPOLAR):
            mid = top + 22 * k + 11
            draw.text((4, mid - 6), pair, fill=0)
            trace = np.clip(y[k, 10000 * row : 10000 * (row + 1)] / 3.5, -44, 44)
            draw.line([(70 + i * 95 / FS, mid + float(trace[i])) for i in range(0, 10000, 2)], fill=0)
        draw.text((4, top + 422), "s", fill=0)
    return image


def png_chunks(data: bytes) -> list[str]:
    pos, names = 8, []
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        names.append(data[pos + 4 : pos + 8].decode("latin-1"))
        pos += 12 + length
    return names


def check_row(row: dict, w: dict | None, meta: dict | None, scoring, problems: Problems) -> None:
    tid = row["task_id"]
    if w is None:
        problems.add(tid, f"source_id {row['source_id']} is not a window the rules allow")
        return
    key = w["key"]
    problems.check(re.fullmatch(r"DA[0-9A-Z]{6}/\d{4}", row["source_id"]) is not None, tid, "malformed source_id")
    problems.check(
        tid == hashlib.sha1(f"{SEED}:{row['source_id']}".encode()).hexdigest()[:12],
        tid,
        "task_id is not the seeded hash",
    )
    problems.check(row["group_id"] == row["case_id"] == w["patient"], tid, "group_id or case_id is not the patient")
    problems.check(row["question"] == QUESTION, tid, "question differs from the fixed prompt")
    problems.check(row["answer"] == json.dumps(key), tid, "answer differs from the key")
    problems.check(row["ied_times_s"] == key, tid, "ied_times_s differs from the key")
    problems.check(row["n_ied"] == len(key), tid, "n_ied differs from the key")
    problems.check(row["window_start_s"] == float(w["start"]), tid, "window_start_s differs")
    problems.check(row["task_file_name"] == "eeg.npy", tid, "task_file_name is not eeg.npy")
    problems.check(row["task_file"] == npy_of(w["x"]), tid, "task_file differs from the staged samples")
    header = row["task_file"][:128].decode("latin-1")
    problems.check("'<i2'" in header and "(29, 30000)" in header, tid, "eeg.npy is not int16 of shape (29, 30000)")
    problems.check(row["channels_txt"] == "".join(f"{n}\n" for n in NAMES), tid, "channels_txt differs")
    png = row["overview_png"]
    problems.check(png[:8] == b"\x89PNG\r\n\x1a\n", tid, "overview_png is not a PNG")
    if png[:8] == b"\x89PNG\r\n\x1a\n":
        problems.check(set(png_chunks(png)) <= {"IHDR", "IDAT", "IEND"}, tid, "overview_png carries extra chunks")
        image = Image.open(io.BytesIO(png))
        problems.check(image.mode == "L" and image.size == PNG_SIZE, tid, "overview_png is not the expected plot")
        problems.check(
            np.array_equal(np.asarray(image), np.asarray(render(w["x"]))),
            tid,
            "overview_png differs from a fresh render",
        )
    problems.check(row["state"] == state_of(meta["events"], w["start"]), tid, "state differs")
    problems.check((row["sex"], row["age"]) == (meta["sex"], meta["age"]), tid, "sex or age differs")
    problems.check(
        abs(row["min_mark_amplitude_uv"] - w["check"]["min_amp"]) < 1e-2, tid, "min_mark_amplitude_uv differs"
    )
    problems.check(abs(row["min_mark_corr"] - w["check"]["min_corr"]) < 1e-3, tid, "min_mark_corr differs")
    problems.check(row["template_channel"] == w["check"]["channel"], tid, "template_channel differs")
    top = w["check"]["top"]
    problems.check(
        (row["top_candidate_corr"] is None) == (top is None)
        and (top is None or abs(row["top_candidate_corr"] - top[0]) < 1e-3),
        tid,
        "top_candidate_corr differs",
    )
    problems.check(row["key_check_literal"] is w["check"]["literal"], tid, "key_check_literal differs")
    for column in FLAG_COLUMNS:
        problems.check(row[column] == w["flags"][column], tid, f"{column} flag differs")
    problems.check(row["zip_entry"] == meta["zip_name"], tid, "zip_entry differs")
    problems.check(row["zip_entry_crc32"] == f"{meta['crc32']:08x}", tid, "zip_entry_crc32 differs")

    for rule in ("tasks", "strict"):
        gold = scoring.score_events(f"Answer: {row['answer']}", key, rule).reward
        problems.check(gold == 1.0, tid, f"the scorer rejects the gold answer under {rule}")
        free = [round(0.7 + 0.5 * i, 3) for i in range(110)]
        free = [t for t in free if all(abs(t - k) > 0.45 for k in key)]
        allowed = max(1, len(key) // MARKS_PER_EXTRA)
        near = {
            "all times +0.19 s": [round(t + 0.19, 3) for t in key],
            "all times +0.21 s": [round(t + 0.21, 3) for t in key],
            "one time dropped": key[1:],
            "one extra time": sorted([*key, round((key[0] + key[1]) / 2, 3) if key[1] - key[0] > 0.45 else 59.9]),
            "two extra times": sorted([*key, *free[:2]]),
            "the allowed extras": sorted([*key, *free[:allowed]]),
            "one more than the allowed extras": sorted([*key, *free[: allowed + 1]]),
            "one time dropped, one extra": sorted([*key[1:], free[0]]),
            "a mark listed twice": sorted([*key, key[0]]),
        }
        for what, guess in near.items():
            got = scoring.score_events("Answer: " + json.dumps(guess), key, rule).reward
            problems.check(got == float(ok(guess, key, rule)), tid, f"the scorer misjudges '{what}' under {rule}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="~/ied-eeg-events")
    parser.add_argument("--dataset", help="Dataset directory (default <work-dir>/dataset).")
    parser.add_argument(
        "--spot-check", type=int, default=2, help="MAT files re-read from figshare (default 2, 0 skips)."
    )
    parser.add_argument("--rebuild", help="A second build to compare key columns and task-file hashes with.")
    parser.add_argument("--show", type=int, default=50, help="Problems printed (default 50).")
    parser.add_argument("--scoring", help="Scorer file to check instead of the environment's scoring.py.")
    args = parser.parse_args()
    work = Path(args.work_dir).expanduser()
    root = Path(args.dataset).expanduser() if args.dataset else work / "dataset"
    problems = Problems()
    scoring = load_scoring(args.scoring)
    entries, metas = read_stage(work, problems)
    report = json.loads((root / "build_report.json").read_text())
    for name in ("README.md", "build_report.json"):
        problems.check((root / name).exists(), "dataset", f"{name} is missing")
    for split in SPLITS:
        problems.check(any((root / "tasks").glob(f"{split}-*.parquet")), "dataset", f"no {split} shard")
    problems.check(not (root / "hard").exists(), "dataset", "unexpected hard config")
    for shard in sorted((root / "tasks").glob("*.parquet")):
        split = shard.name.split("-", 1)[0]
        if split not in SPLITS:
            problems.check(False, "dataset", f"{shard.name}: split {split!r} is not train or test")
            for r in pq.read_table(shard, columns=["task_id"]).to_pylist():
                problems.check(False, r["task_id"], f"row in split {split!r}; the dataset has train and test only")
    problems.check(sorted(report.get("splits", {})) == sorted(SPLITS), "report", "splits are not train and test")
    if args.spot_check:
        spot_check(work, entries, metas, args.spot_check, problems)

    facts = expected(work, metas)
    tasks, by_id = facts["tasks"], {m["patient"]: m for m in metas}
    rows = {s: read_split(root, s) for s in SPLITS}
    seen: dict[str, str] = {}
    for split in SPLITS:
        members = rows[split]
        problems.check([r["rank"] for r in members] == list(range(len(members))), split, "rows are not in rank order")
        order = sorted(members, key=lambda r: hashlib.sha256(f"{SEED}:rank:{r['task_id']}".encode()).hexdigest())
        for rank, r in enumerate(order):
            problems.check(r["rank"] == rank, r["task_id"], "rank is not the seeded order")
        for r in members:
            if r["task_id"] in seen:
                problems.add(r["task_id"], f"task_id repeated (also in {seen[r['task_id']]})")
            seen[r["task_id"]] = split
            w = tasks.get(r["source_id"])
            check_row(r, w, by_id.get(r["group_id"]), scoring, problems)
            if w is not None:
                problems.check(
                    facts["split_of"][w["patient"]] == split,
                    r["task_id"],
                    f"patient {w['patient']} belongs to {facts['split_of'][w['patient']]}, not {split}",
                )
    stored = {r["source_id"] for s in SPLITS for r in rows[s]}
    for source in sorted(set(tasks) - stored):
        problems.add("dataset", f"allowed window {source} is missing")
    groups = defaultdict(set)
    for split in SPLITS:
        for r in rows[split]:
            groups[r["group_id"]].add(split)
    for group, splits in groups.items():
        problems.check(len(splits) == 1, group, f"patient appears in several splits: {sorted(splits)}")

    funnel = report["funnel"]
    counted = sum(len(v) for v in rows.values())
    problems.check(funnel["tasks"] == counted == len(tasks), "report", "task count differs from the rules")
    problems.check(funnel["placed"] == facts["placed"], "report", "placed window count differs")
    problems.check(funnel["placed_source_rules_only"] == facts["plain"], "report", "source-rule placement differs")
    problems.check(funnel["capped"] == facts["capped"], "report", "capped window count differs")
    stored_guessable = sorted((g["source_id"], sorted(g["passed_by"])) for g in report.get("guessable", []))
    problems.check(
        funnel["guessable"] == len(facts["guessable"]) and stored_guessable == facts["guessable"],
        "report",
        "guessable windows differ from the blind policies",
    )
    tally = {k: facts["tally"].get(k, 0) for k in funnel["first_failure"]}
    problems.check(funnel["first_failure"] == tally, "report", "first-failure counts differ")
    for (d, rule), (threshold, hits) in facts["tuned"].items():
        stored_tuning = report["detectors"][d][rule]
        problems.check(
            (stored_tuning["threshold"], stored_tuning["train_passes"]) == (threshold, hits),
            "report",
            f"{d} {rule} threshold is not the best on train",
        )
    membership = {s: sorted(p for p, x in facts["split_of"].items() if x == s) for s in SPLITS}
    problems.check(report["split_membership"] == membership, "report", "split membership differs")

    if args.rebuild:
        other = Path(args.rebuild).expanduser()

        def fingerprint(r: dict) -> tuple:
            return (
                r["task_id"],
                r["answer"],
                tuple(r["ied_times_s"]),
                r["rank"],
                hashlib.sha256(r["task_file"]).hexdigest(),
                hashlib.sha256(r["overview_png"]).hexdigest(),
                tuple(r[c] for c in FLAG_COLUMNS),
                r["key_check_literal"],
                r["question"],
            )

        for split in SPLITS:
            same = [fingerprint(r) for r in rows[split]] == [fingerprint(r) for r in read_split(other, split)]
            problems.check(same, f"rebuild/{split}", "key columns or task-file hashes differ from the rebuild")
        a, b = (
            json.loads((root / "build_report.json").read_text()),
            json.loads((other / "build_report.json").read_text()),
        )
        problems.check(a == b, "rebuild", "build_report.json differs from the rebuild")
        print(f"compared with rebuild {other}", flush=True)

    for line in problems.items[: args.show]:
        print(line)
    print(f"rows={counted} problems={len(problems.items)}")
    return 1 if problems.items else 0


if __name__ == "__main__":
    sys.exit(main())
