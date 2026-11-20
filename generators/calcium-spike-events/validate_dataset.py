# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "datasets==5.2.0",
#     "h5py==3.16.0",
#     "numpy==2.5.5",
#     "pyarrow==26.0.1",
#     "remfile==0.1.13",
#     "scipy==1.18.1",
# ]
# ///
"""Validate a built ``calcium-spike-events`` dataset against the DANDI 000168 source data.

Independent of the builder: nothing is imported from ``build_dataset.py``. This script re-implements the event rule,
the window rules and their greedy placement, the key audit, the per-cell SNR and its gate, the blind policies, the
three cheap scripts, the split and the order, and recomputes every task from the source arrays the build staged
(``<work-dir>/stage``). ``--spot-check N`` re-reads N files from the public S3 blobs and requires the staged arrays to
equal the source; for the first movie of each it also re-reads the raw ephys and re-derives the audit peaks.

Every row of every split is then checked: ids, provenance, the key, the answer, the task file (exact bytes, plain
CSV, no extra column), every window rule, the SNR gate, the blind policies, the cheap-script flags, the animal-disjoint
split and the seeded order. The set of tasks must be exactly the windows the rules allow, so none is missing. The
environment's scorer must accept every expected answer and reject near misses.

    uv run generators/calcium-spike-events/validate_dataset.py --work-dir ~/calcium-spike-events

``--rebuild DIR`` also compares key columns and task-file hashes with a second build from the same stage.
Exits non-zero if any check fails.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import percentile_filter, uniform_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt

SEED = "calcium-spike-events-v1"
ASSET_COUNT = 170
ASSET_LIST_SHA256 = "ec687bee76e132b2013adca5731806834d37e686f32f791b9ca0f63b5540bf56"
BLOB_URL = "https://dandiarchive.s3.amazonaws.com/blobs/{a}/{b}/{blob}"
USER_AGENT = "calcium-spike-events-validate/1.0 (open-source dataset validation)"
SPLITS = ("train", "validation", "test")
SHARES = {"test": 0.2, "validation": 0.1}
WINDOW, GUARD, GAP, EDGE, STEP = 30.0, 1.0, 0.1, 0.1, 0.5
EVENTS = (2, 30)
FLAT = 3
AUDIT = {"min_mad": 10.0, "fraction": 0.5, "match_s": 0.003}
TOL = 0.05 + 1e-6
SNR = {"isolation": 0.5, "min_isolated": 5, "pre": 0.25, "peak": 0.3, "quiet": 1.0}
QUANTILES = (10, 30, 50, 70, 90)
STIMULUS_ON = 2.0
QUESTION = (
    "The file trace.csv holds a 30 s two-photon calcium imaging recording of one neuron in layer 2/3 of mouse visual "
    "cortex that expresses a GCaMP-family indicator, at about 120 frames per second. Its columns are time_s (seconds "
    "from the start of the recording), f (raw fluorescence of the neuron's region of interest) and neuropil "
    "(fluorescence of the surrounding neuropil). List the onset time of every spike event: spikes closer than 100 ms "
    "to the previous spike belong to the same event, and an event's time is its first spike.\n\n"
    'End your reply with a line of the form "Answer: [t1, t2, ...]" giving the event times in seconds on the '
    "time_s axis."
)
COLUMNS = {
    "task_id", "source_id", "group_id", "case_id", "rank", "question", "answer", "task_file", "task_file_name",
    "events_s", "n_events", "spikes_s", "n_spikes", "indicator", "cell_snr", "frame_rate_hz", "n_frames",
    "threshold_solved", "derivative_solved", "matched_filter_solved", "cheap_solved", "dandi_asset_id", "dandi_path",
    "movie", "window_index", "window_start_s",
}  # fmt: skip
SCRIPTS = ("threshold", "derivative", "matched_filter")
MAX_FILE_BYTES = 1_000_000


class Problems:
    def __init__(self) -> None:
        self.items: list[str] = []

    def add(self, where: str, message: str) -> None:
        self.items.append(f"{where}: {message}")

    def check(self, ok: bool, where: str, message: str) -> None:
        if not ok:
            self.add(where, message)


def load_scoring():
    """``environments/calcium-spike-events/calcium_spike_events/scoring.py``, which imports only the standard library."""
    path = Path(__file__).resolve().parents[2] / "environments/calcium-spike-events/calcium_spike_events/scoring.py"
    spec = importlib.util.spec_from_file_location("calcium_scoring", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["calcium_scoring"] = module
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------------------
# Core rules, re-implemented
# --------------------------------------------------------------------------------------
def onsets(spikes) -> list[float]:
    out, previous = [], None
    for s in sorted(float(x) for x in spikes):
        if previous is None or s - previous >= GAP:
            out.append(s)
        previous = s
    return out


def exact_match(guess, key) -> bool:
    """One-to-one matching within the tolerance with nothing missing or extra (greedy on sorted lists)."""
    g, k = sorted(float(x) for x in guess), sorted(float(x) for x in key)
    if len(g) != len(k):
        return False
    i = j = n = 0
    while i < len(g) and j < len(k):
        if abs(g[i] - k[j]) <= TOL:
            i, j, n = i + 1, j + 1, n + 1
        elif g[i] < k[j]:
            i += 1
        else:
            j += 1
    return n == len(k)


def csv_bytes(t, f, n) -> bytes:
    body = "".join(f"{a:.4f},{b:.4f},{c:.4f}\n" for a, b, c in zip(t, f, n))
    return ("time_s,f,neuropil\n" + body).encode()


def runs_of_equal(x: np.ndarray) -> int:
    """Length of the longest stretch of identical consecutive values."""
    change = np.flatnonzero(np.diff(x) != 0)
    bounds = np.concatenate([[-1], change, [len(x) - 1]])
    return int(np.diff(bounds).max())


def doubtful(movie: dict) -> tuple[np.ndarray, np.ndarray]:
    a = movie["audit"]
    ap, ap_h = np.asarray(a["ap_s"], float), np.asarray(a["ap_mad"], float)
    pk, pk_h = np.asarray(a["peak_s"], float), np.asarray(a["peak_mad"], float)
    limit = max(AUDIT["min_mad"], AUDIT["fraction"] * float(np.median(ap_h))) if len(ap) else AUDIT["min_mad"]
    lonely = [p for p, h in zip(pk, pk_h) if h >= limit and (len(ap) == 0 or np.min(np.abs(ap - p)) > AUDIT["match_s"])]
    return np.sort(np.concatenate([ap, lonely])), ap[ap_h >= limit]


def window_problem(cell: dict, movie: dict, first: int) -> tuple[str | None, dict]:
    """Why a window starting at frame ``first`` is not allowed (None if it is), and its facts. The checks run cheapest
    first; whether a window is allowed does not depend on their order."""
    m = movie["movie"]
    t = cell["arrays"][f"m{m}_t"]
    ap = cell["sorted_ap"]
    w0 = float(t[first])
    w1 = w0 + WINDOW
    last = int(np.searchsorted(t, w1))
    lo, hi = np.searchsorted(ap, w0), np.searchsorted(ap, w1)
    spikes = [float(s - w0) for s in ap[lo:hi]]
    facts = {"start": w0, "first": first, "last": last, "spikes": spikes, "events": onsets(spikes)}
    ev = facts["events"]
    if not EVENTS[0] <= len(ev) <= EVENTS[1]:
        return "event_count", facts
    if np.searchsorted(ap, w0 - GUARD) < lo:
        return "guard_spike", facts
    if ev[0] < EDGE or ev[-1] > WINDOW - EDGE:
        return "edge_event", facts
    e0 = movie["ephys_start_s"]
    e1 = e0 + movie["ephys_samples"] / movie["ephys_rate_hz"]
    if e0 > w0 - GUARD or e1 < w1 or any(a < w1 and b > w0 - GUARD for a, b in movie["audit"]["gaps_s"]):
        return "ephys_coverage", facts
    for key in ("f", "neuropil"):
        x = cell["arrays"][f"m{m}_{key}"][first:last]
        if not np.isfinite(x).all() or runs_of_equal(x) >= FLAT:
            return "trace_flat_or_nan", facts
    for variant in movie["doubtful"]:
        if np.any((variant >= w0 - GUARD) & (variant < w0)):
            return "key_audit", facts
        if not exact_match(ev, onsets(variant[(variant >= w0) & (variant < w1)] - w0)):
            return "key_audit", facts
    return None, facts


def placements(cell: dict, movie: dict) -> list[dict]:
    """Greedy: walk the 0.5 s grid of starts, take every allowed window that begins after the previous one ends."""
    t = cell["arrays"][f"m{movie['movie']}_t"]
    frame = float(np.median(np.diff(t)))
    out, free = [], -np.inf
    k = 0
    while True:
        first = int(np.searchsorted(t, t[0] + GUARD + k * STEP))
        k += 1
        if first >= len(t) or t[-1] + frame < t[first] + WINDOW:
            return out
        if t[first] < free:
            continue
        problem, facts = window_problem(cell, movie, first)
        if problem is None:
            facts.update(index=len(out), frame=frame)
            out.append(facts)
            free = facts["start"] + WINDOW


def detrend(f, n, frame):
    fc = np.asarray(f, float) - 0.7 * np.asarray(n, float)
    f0 = percentile_filter(fc, 10, size=int(round(15.0 / frame)), mode="nearest")
    return fc - f0, f0


def mad_sd(x) -> float:
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def snr_of(cell: dict) -> tuple[float | None, list[float] | None]:
    ap = np.sort(cell["arrays"]["ap_time"])
    pieces, frames = [], []
    for movie in cell["movies"]:
        m = movie["movie"]
        t = cell["arrays"][f"m{m}_t"]
        frame = float(np.median(np.diff(t)))
        x, _ = detrend(cell["arrays"][f"m{m}_f"], cell["arrays"][f"m{m}_neuropil"], frame)
        inside = ap[(ap >= t[0]) & (ap <= t[-1])]
        far = np.ones(len(t), bool)
        for s in inside:
            far &= np.abs(t - s) > SNR["quiet"]
        if far.sum() < 100:
            continue
        z = x / mad_sd(x[far])
        pre, post = int(round(SNR["pre"] / frame)), int(round(SNR["peak"] / frame))
        for i, s in enumerate(ap):
            if i > 0 and s - ap[i - 1] <= SNR["isolation"]:
                continue
            if i + 1 < len(ap) and ap[i + 1] - s <= SNR["isolation"]:
                continue
            j = int(np.searchsorted(t, s))
            if s < t[0] or j - pre - 1 < 0 or j + post >= len(t):
                continue
            seg = z[j - pre - 1 : j + post + 1]
            pieces.append(seg - seg[:pre].mean())
            frames.append(frame)
    if len(pieces) < SNR["min_isolated"]:
        return None, None
    length = Counter(len(p) for p in pieces).most_common(1)[0][0]
    mean = np.mean([p for p in pieces if len(p) == length], axis=0)
    response = mean[length - 2 - int(round(SNR["peak"] / np.median(frames))) :]
    return float(response.max()), list(response / response.max())


# --------------------------------------------------------------------------------------
# Blind policies and cheap scripts, re-implemented
# --------------------------------------------------------------------------------------
def grating_onsets(cell: dict, movie: int, start: float) -> np.ndarray:
    a = cell["arrays"]
    s = a["trial_start_time"][a["trial_movie_number"] == movie]
    return np.sort(s[(s >= start) & (s < start + WINDOW)] - start)


def learn(pool: list[dict]) -> dict:
    lat = []
    for w in pool:
        for e in w["events"]:
            prior = [o for o in w["onsets"] if o <= e]
            if prior and e - prior[-1] < STIMULUS_ON:
                lat.append(e - prior[-1])
    trains = defaultdict(list)
    for w in pool:
        trains[len(w["events"])].append(sorted(w["events"]))
    return {
        "count": int(np.median([len(w["events"]) for w in pool])),
        "lat": [float(np.percentile(lat, q)) for q in QUANTILES] if lat else [],
        "trains": {n: [np.percentile(np.array(v), q, axis=0) for q in QUANTILES] for n, v in trains.items()},
    }


def blind_hits(w: dict, prior: dict) -> dict[str, list[bool]]:
    n = len(w["events"])
    guesses = {
        "even_median_count": [
            [(i + 0.5) * WINDOW / max(1, prior["count"] + d) for i in range(max(1, prior["count"] + d))]
            for d in (-2, -1, 0, 1, 2)
        ],
        "stimulus_onsets": [list(w["onsets"])],
        "onsets_plus_latency": [list(w["onsets"] + lat) for lat in prior["lat"]],
        "median_train_same_count": [list(g) for g in prior["trains"].get(n, [])],
    }
    return {name: [exact_match(g, w["events"]) for g in gs] for name, gs in guesses.items()}


def zscore_trace(t, f, n) -> np.ndarray:
    frame = float(np.median(np.diff(t)))
    x, f0 = detrend(f, n, frame)
    dff = x / np.abs(f0)
    return dff / (mad_sd(np.diff(dff)) / np.sqrt(2))


def detect(script: str, z: np.ndarray, frame: float, smooth: int, threshold: float, kernel: np.ndarray) -> np.ndarray:
    gap = max(1, int(round(GAP / frame)))
    if script == "threshold":
        s = uniform_filter1d(z, smooth)
        out, last = [], None
        for i in range(1, len(s)):
            if s[i] >= threshold > s[i - 1]:
                if last is None or (i - last) * frame >= GAP:
                    out.append(i)
                last = i
        return np.array(out, int)
    if script == "derivative":
        d = np.diff(uniform_filter1d(z, smooth))
        return find_peaks(d / mad_sd(d), height=threshold, distance=gap)[0] + 1
    k = kernel / np.linalg.norm(kernel)
    c = np.array([np.dot(z[i : i + len(k)], k[: len(z) - i]) for i in range(len(z))])
    baseline = np.array([z[max(0, i - 3) : i].mean() if i else z[0] for i in range(len(z))])
    c = c - baseline * k.sum()
    return find_peaks(c / mad_sd(c), height=threshold, distance=gap)[0] + 1


def solved(script: str, w: dict, p: dict, kernel: np.ndarray) -> bool:
    frames = detect(script, w["z"], w["frame"], p["smooth"], p["threshold"], kernel)
    times = w["t"][np.clip(frames - p["lag"], 0, len(w["t"]) - 1)]
    return exact_match(times, w["events"])


# --------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------
def read_assets(work: Path) -> list[dict]:
    assets = json.loads((work / "source" / "assets.json").read_text())
    lines = sorted(f"{a['asset_id']} {a['path']} {a['size']} {a['sha256']}" for a in assets)
    digest = hashlib.sha256("\n".join(lines).encode()).hexdigest()
    assert len(assets) == ASSET_COUNT and digest == ASSET_LIST_SHA256, "the staged asset listing is not the pinned one"
    for a in assets:
        indicator, rest = a["path"].split("/")
        a["cell"] = rest.removesuffix(".nwb")
        a["indicator"] = indicator
        a["animal"] = "ANM" + rest.split("_ANM")[1].split("_")[0]
    return sorted(assets, key=lambda a: a["path"])


def read_cell(work: Path, cell: str) -> dict:
    folder = work / "stage" / "files"
    entry = json.loads((folder / f"{cell}.json").read_text())
    with np.load(folder / f"{cell}.npz") as z:
        entry["arrays"] = {k: z[k] for k in z.files}
    entry["sorted_ap"] = np.sort(entry["arrays"]["ap_time"])
    for movie in entry["movies"]:
        movie["doubtful"] = doubtful(movie)
    return entry


def read_split(root: Path, split: str) -> list[dict]:
    import pyarrow.parquet as pq

    files = sorted((root / "tasks").glob(f"{split}-*.parquet"))
    rows = []
    for path in files:
        table = pq.read_table(path)
        rows += table.to_pylist()
    return rows


def spot_check(work: Path, assets: list[dict], n: int, problems: Problems) -> None:
    """Re-read ``n`` seeded files from S3 and compare them with the stage."""
    import h5py
    import remfile

    rng = random.Random(f"{SEED}:spot")
    for asset in rng.sample(assets, n):
        url = BLOB_URL.format(a=asset["blob"][:3], b=asset["blob"][3:6], blob=asset["blob"])
        staged = read_cell(work, asset["cell"])
        where = asset["cell"]
        with h5py.File(remfile.File(url), "r") as f:
            problems.check(
                np.array_equal(f["analysis/responses/ap_time"][:], staged["arrays"]["ap_time"]),
                where,
                "ap_time differs from S3",
            )
            problems.check(
                np.array_equal(f["intervals/trials/start_time"][:], staged["arrays"]["trial_start_time"]),
                where,
                "trial starts differ from S3",
            )
            for i, movie in enumerate(staged["movies"]):
                m = movie["movie"]
                g = f[f"processing/ophys of movie {m}"]
                roi = int(np.flatnonzero(g["ImageSegmentation/MovieSegmentation/recorded_with_ephys"][:])[0])
                for key, name in (("f", "RoiResponseSeries"), ("neuropil", "NeuropilResponseSeries")):
                    d = g[f"Fluorescence/{name}/data"]
                    x = d[:] if d.ndim == 1 else d[roi, :]
                    problems.check(
                        np.array_equal(x, staged["arrays"][f"m{m}_{key}"]), where, f"movie {m} {key} differs from S3"
                    )
                t = g["Fluorescence/RoiResponseSeries/timestamps"][:]
                problems.check(np.array_equal(t, staged["arrays"][f"m{m}_t"]), where, f"movie {m} timestamps differ")
                if i == 0:
                    e = f[f"acquisition/loose seal recording for movie {m}/data"][:]
                    rate = float(f[f"acquisition/loose seal recording for movie {m}/starting_time"].attrs["rate"])
                    y = np.abs(
                        sosfiltfilt(butter(3, (300.0, 5000.0), btype="band", fs=rate, output="sos"), np.nan_to_num(e))
                    )
                    mad = float(np.median(y) / 0.6745)
                    pk, pr = find_peaks(y, height=6.0 * mad, distance=int(0.002 * rate))
                    problems.check(
                        abs(mad - movie["audit"]["mad"]) <= 1e-9 * max(1.0, abs(mad)) + 1e-30,
                        where,
                        "audit MAD differs",
                    )
                    problems.check(
                        len(pk) == len(movie["audit"]["peak_s"]),
                        where,
                        f"movie {m} audit peaks differ ({len(pk)} vs {len(movie['audit']['peak_s'])})",
                    )
        print(f"spot-checked {where}", flush=True)


# --------------------------------------------------------------------------------------
# Main check
# --------------------------------------------------------------------------------------
def expected_tasks(work: Path, assets: list[dict], report: dict) -> tuple[dict[str, dict], dict]:
    """Every window the rules allow, by source id, annotated with gate, blind and script results."""
    windows, snr = [], {}
    for asset in assets:
        cell = read_cell(work, asset["cell"])
        value, response = snr_of(cell)
        snr[asset["cell"]] = {"snr": value, "response": response}
        for movie in cell["movies"]:
            for facts in placements(cell, movie):
                t = cell["arrays"][f"m{movie['movie']}_t"]
                sl = slice(facts["first"], facts["last"])
                facts.update(
                    cell=asset["cell"], animal=asset["animal"], indicator=asset["indicator"], asset=asset,
                    movie=movie["movie"], onsets=grating_onsets(cell, movie["movie"], facts["start"]),
                    csv=csv_bytes(t[sl] - facts["start"], cell["arrays"][f"m{movie['movie']}_f"][sl],
                                  cell["arrays"][f"m{movie['movie']}_neuropil"][sl]),
                )  # fmt: skip
                windows.append(facts)
    pool3 = sum(1 for w in windows if (snr[w["cell"]]["snr"] or -np.inf) >= 3.0)
    gate = 3.0 if pool3 >= 300 else 2.0
    gated = [w for w in windows if (snr[w["cell"]]["snr"] or -np.inf) >= gate]
    animals = sorted({w["animal"] for w in gated})
    for animal in animals:
        prior = learn([w for w in gated if w["animal"] != animal])
        for w in gated:
            if w["animal"] == animal:
                w["blind"] = blind_hits(w, prior)
    tasks = [w for w in gated if not any(any(h) for h in w["blind"].values())]
    facts = {"placed": len(windows), "gate": gate, "gated": len(gated), "snr": snr, "tasks": len(tasks)}
    return {f"{w['cell']}/movie{w['movie']}/window{w['index']}": w for w in tasks}, facts


def expected_splits(tasks: dict[str, dict]) -> dict[str, str]:
    by_indicator = defaultdict(set)
    for w in tasks.values():
        by_indicator[w["indicator"]].add(w["animal"])
    rng = random.Random(f"{SEED}:split")
    queues = {}
    for indicator in sorted(by_indicator):
        queue = sorted(by_indicator[indicator])
        rng.shuffle(queue)
        queues[indicator] = queue
    order = []
    while any(queues.values()):
        for indicator in sorted(queues):
            if queues[indicator]:
                order.append(queues[indicator].pop(0))
    n_test, n_val = round(SHARES["test"] * len(order)), round(SHARES["validation"] * len(order))
    return {a: "test" if i < n_test else "validation" if i < n_test + n_val else "train" for i, a in enumerate(order)}


def same_times(a, b) -> bool:
    return len(a) == len(b) and np.allclose(a, b, rtol=0, atol=1e-9)


def check_row(row: dict, split: str, w: dict | None, snr: dict, scoring, problems: Problems) -> None:
    tid = row["task_id"]
    p = problems
    p.check(set(row) == COLUMNS, tid, f"columns differ: {sorted(set(row) ^ COLUMNS)}")
    p.check(
        tid == hashlib.sha1(f"{SEED}:{row['source_id']}".encode()).hexdigest()[:12],
        tid,
        "task_id is not the hash of source_id",
    )
    if w is None:
        p.add(tid, f"source {row['source_id']} is not a window the rules allow")
        return
    p.check(row["group_id"] == w["animal"], tid, "group_id is not the animal")
    p.check(row["case_id"] == w["cell"], tid, "case_id is not the cell")
    p.check(row["indicator"] == w["indicator"], tid, "indicator differs")
    p.check(
        row["dandi_asset_id"] == w["asset"]["asset_id"] and row["dandi_path"] == w["asset"]["path"],
        tid,
        "provenance differs",
    )
    p.check(row["movie"] == w["movie"] and row["window_index"] == w["index"], tid, "movie or window index differs")
    p.check(abs(row["window_start_s"] - w["start"]) < 1e-9, tid, "window_start_s differs")
    p.check(row["question"] == QUESTION, tid, "question differs from the documented prompt")
    p.check(row["task_file_name"] == "trace.csv", tid, "task_file_name is not trace.csv")
    p.check(row["task_file"] == w["csv"], tid, "task_file differs from the staged traces")
    p.check(len(row["task_file"]) < MAX_FILE_BYTES, tid, "task_file is 1 MB or larger")
    lines = row["task_file"].decode().splitlines()
    p.check(
        lines[0] == "time_s,f,neuropil" and all(line.count(",") == 2 for line in lines),
        tid,
        "task_file is not a three-column CSV",
    )
    p.check(row["n_frames"] == len(lines) - 1, tid, "n_frames differs from the file")
    times = np.array([float(line.split(",")[0]) for line in lines[1:]])
    p.check(
        times[0] == 0.0 and np.all(np.diff(times) > 0) and times[-1] <= WINDOW,  # 29.99996 s prints as 30.0000
        tid,
        "file times do not run from 0 upward within 30 s",
    )
    p.check(abs(row["frame_rate_hz"] - round(1.0 / w["frame"], 4)) < 1e-9, tid, "frame_rate_hz differs")
    p.check(
        same_times(row["events_s"], w["events"]),
        tid,
        "events_s differs from the recorded spikes",
    )
    p.check(
        same_times(row["spikes_s"], w["spikes"]),
        tid,
        "spikes_s differs from the recorded spikes",
    )
    p.check(row["n_events"] == len(row["events_s"]) and row["n_spikes"] == len(row["spikes_s"]), tid, "counts differ")
    p.check(row["answer"] == json.dumps([round(e, 3) for e in w["events"]]), tid, "answer differs from the key")
    p.check(abs(row["cell_snr"] - snr[w["cell"]]["snr"]) < 1e-3, tid, "cell_snr differs")
    key = row["events_s"]
    p.check(
        scoring.score_events(f"Answer: {row['answer']}", key).reward == 1.0,
        tid,
        "the scorer rejects the expected answer",
    )
    shifted = [key[0] + 0.06] + key[1:]
    near = {
        "one event 60 ms late": shifted,
        "one event missing": key[1:],
        "one extra event": key + [min(WINDOW - 0.01, max(key) + 0.5) if max(key) + 0.5 < WINDOW else key[0] / 2],
    }
    for what, guess in near.items():
        p.check(
            scoring.score_events("Answer: " + json.dumps(guess), key).reward == 0.0, tid, f"the scorer accepts {what}"
        )
    p.check(
        scoring.score_events("Answer: " + json.dumps([k + 0.045 for k in key]), key).reward == 1.0,
        tid,
        "the scorer rejects every event 45 ms late",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="~/calcium-spike-events")
    parser.add_argument("--dataset", help="Dataset directory (default <work-dir>/dataset).")
    parser.add_argument("--spot-check", type=int, default=2, help="Files re-read from S3 (default 2, 0 skips).")
    parser.add_argument("--rebuild", help="A second build to compare key columns and task-file hashes with.")
    parser.add_argument("--show", type=int, default=50, help="Problems printed (default 50).")
    args = parser.parse_args()
    work = Path(args.work_dir).expanduser()
    root = Path(args.dataset).expanduser() if args.dataset else work / "dataset"
    problems = Problems()
    scoring = load_scoring()
    assets = read_assets(work)
    report = json.loads((root / "build_report.json").read_text())
    for name in ("README.md", "build_report.json", *(f"tasks/{s}-00000-of-00001.parquet" for s in SPLITS)):
        problems.check((root / name).exists(), "dataset", f"{name} is missing")
    problems.check(not (root / "hard").exists(), "dataset", "unexpected hard config")
    if report["partial"]:
        per_indicator: Counter = Counter()
        kept = []
        for a in assets:
            per_indicator[a["indicator"]] += 1
            if per_indicator[a["indicator"]] <= report["limit"]:
                kept.append(a)
        assets = kept
    if args.spot_check:
        spot_check(work, assets, args.spot_check, problems)

    tasks, facts = expected_tasks(work, assets, report)
    print(f"placed={facts['placed']} gate={facts['gate']} gated={facts['gated']} tasks={facts['tasks']}", flush=True)
    problems.check(report["snr_gate"] == facts["gate"], "report", "snr_gate differs")
    split_of = expected_splits(tasks)
    rows = {s: read_split(root, s) for s in SPLITS}
    seen: dict[str, str] = {}
    for split in SPLITS:
        members = rows[split]
        ranks = [r["rank"] for r in members]
        problems.check(ranks == list(range(len(members))), split, "rows are not stored in rank order 0..n-1")
        order = sorted(members, key=lambda r: hashlib.sha256(f"{SEED}:rank:{r['task_id']}".encode()).hexdigest())
        for rank, r in enumerate(order):
            problems.check(r["rank"] == rank, r["task_id"], "rank is not the seeded order")
        for r in members:
            if r["task_id"] in seen:
                problems.add(r["task_id"], f"task_id repeated (also in {seen[r['task_id']]})")
            seen[r["task_id"]] = split
            w = tasks.get(r["source_id"])
            check_row(r, split, w, facts["snr"], scoring, problems)
            if w is not None:
                problems.check(
                    split_of.get(w["animal"]) == split,
                    r["task_id"],
                    f"animal {w['animal']} belongs to {split_of.get(w['animal'])}, not {split}",
                )
    stored = {r["source_id"] for s in SPLITS for r in rows[s]}
    for source in sorted(set(tasks) - stored):
        problems.add("dataset", f"allowed window {source} is missing")
    groups = defaultdict(set)
    for split in SPLITS:
        for r in rows[split]:
            groups[r["group_id"]].add(split)
    for group, splits in groups.items():
        problems.check(len(splits) == 1, group, f"animal appears in several splits: {sorted(splits)}")

    # Cheap-script flags with the tuned parameters; the parameters must be the best on the train split.
    train_cells = sorted({r["case_id"] for r in rows["train"]})
    responses = [facts["snr"][c]["response"] for c in train_cells]
    length = min(len(x) for x in responses)
    kernel = np.mean([x[:length] for x in responses], axis=0)
    problems.check(
        np.allclose(kernel, report["kernel"], atol=1e-5), "report", "matched-filter kernel differs from train cells"
    )
    for split in SPLITS:
        for r in rows[split]:
            w = tasks.get(r["source_id"])
            if w is None:
                continue
            table = np.loadtxt(io.BytesIO(r["task_file"]), delimiter=",", skiprows=1)
            w["t"], w["z"] = table[:, 0], zscore_trace(table[:, 0], table[:, 1], table[:, 2])
            flags = {s: solved(s, w, report["scripts"][s], kernel) for s in SCRIPTS}
            for s in SCRIPTS:
                problems.check(r[f"{s}_solved"] == flags[s], r["task_id"], f"{s}_solved flag differs")
            problems.check(r["cheap_solved"] == any(flags.values()), r["task_id"], "cheap_solved flag differs")
            w["flags"] = flags
    for s in SCRIPTS:
        train_hits = sum(tasks[r["source_id"]]["flags"][s] for r in rows["train"] if r["source_id"] in tasks)
        problems.check(train_hits == report["scripts"][s]["train_passes"], "report", f"{s} train passes differ")

    counted = sum(len(v) for v in rows.values())
    problems.check(report["funnel"]["tasks"] == counted, "report", "funnel task count differs from the rows")
    problems.check(report["funnel"]["placed"] == facts["placed"], "report", "placed window count differs")

    if args.rebuild:
        other = Path(args.rebuild).expanduser()
        for split in SPLITS:
            a = [
                (
                    r["task_id"],
                    r["answer"],
                    tuple(r["events_s"]),
                    r["rank"],
                    hashlib.sha256(r["task_file"]).hexdigest(),
                    r["cheap_solved"],
                )
                for r in rows[split]
            ]
            b = [
                (
                    r["task_id"],
                    r["answer"],
                    tuple(r["events_s"]),
                    r["rank"],
                    hashlib.sha256(r["task_file"]).hexdigest(),
                    r["cheap_solved"],
                )
                for r in read_split(other, split)
            ]
            problems.check(a == b, f"rebuild/{split}", "key columns or task-file hashes differ from the rebuild")
        print(f"compared with rebuild {other}", flush=True)

    for line in problems.items[: args.show]:
        print(line)
    print(f"rows={counted} problems={len(problems.items)}")
    return 1 if problems.items else 0


if __name__ == "__main__":
    sys.exit(main())
