# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "datasets==5.2.0",
#     "h5py==3.16.0",
#     "numpy==2.5.5",
#     "pillow==13.0.0",
#     "pyarrow==26.0.1",
#     "scipy==1.18.1",
# ]
# ///
"""Validate a built ``patchseq-spike-times`` dataset against the DANDI source data.

Independent of the builder: nothing is imported from ``build_dataset.py``. This script re-implements the step parser,
the three spike detectors, every key and image rule, the guess policies, the repeated-train rule, the split and the
order, and recomputes every key from the traces the build staged (``<work-dir>/stage``). ``--spot-check N``
re-downloads N files, verifies their SHA-256 against the DANDI API and re-derives every sweep of them from the raw
NWB: the staged traces must equal the recorded ones and every rejected sweep must have been rejected for the reason
the stage gives.

Every row of every split is then checked: ids, provenance, the key, the answer, the detector statistics, the
guess-policy margins, the ``pixel_solved`` flag (the documented pixel script re-run on the JPEG), the image (a baseline grayscale JPEG without metadata whose drawn trace and current step sit
where the stored geometry puts the recorded ones), the mouse-disjoint split and the seeded order. The environment's
scorer must accept every expected answer and reject near misses.

    uv run generators/patchseq-spike-times/validate_dataset.py --work-dir ~/patchseq-spike-times

``--rebuild DIR`` also compares key columns and image hashes with a second build from the same stage.
Exits non-zero if any check fails.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import math
import sys
import tempfile
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
from scipy.signal import find_peaks

SEED = "patchseq-spike-times-v1"
ASSETS_URL = "https://api.dandiarchive.org/api/dandisets/000008/versions/0.211014.0809/assets/"
BLOB_URL = "https://dandiarchive.s3.amazonaws.com/blobs/{a}/{b}/{blob}"
USER_AGENT = "patchseq-spike-times-validate/1.0 (open-source dataset validation)"
ASSET_COUNT = 1328
TABLE_SHA256 = "5c47ec8c5437bba95d4b75dd66896e33aa67dce294621982a466ad23abcf63d4"
SPLITS = ("train", "validation", "test")
SHARES = {"test": 0.2, "validation": 0.1}
TOLERANCE_MS, ROUNDING_MS = 3.0, 1e-6
QUESTION = (
    "This plot shows one whole-cell current-clamp recording from a mouse motor cortex neuron: membrane potential (mV) "
    "over time (ms), with the injected current step below. List the time of the peak of every action potential, in ms "
    "on the time axis.\n\n"
    'End your reply with a line of the form "Answer: [t1, t2, ...]".'
)
GEOMETRY = {"width": 1440, "height": 560, "x0_px": 70.0, "px_per_ms": 1.5, "y0_px": 168.0, "px_per_mv": 2.2}
"""The image contract for a 900 ms sweep: t = 0 at x = 70 px, 1.5 px/ms; 0 mV at y = 168 px, 2.2 px/mV upwards."""
V_RANGE = (-100.0, 70.0)
CURRENT_ROWS = (465.7, 511.8)
"""Rows of the step plateau and of 0 pA in the current panel (axes 438-528 px, limits -0.35 to 1.6 times the step)."""
PANEL_ROWS = (440, 527)
"""Rows searched in the current panel: inside its axes, clear of the spines."""
DARK = 128
SLACK_PX, OFF_SHARE = 1.5, 0.002
"""The topmost dark pixel of a plot column must lie within ``SLACK_PX`` of the bounds ``trace_bounds`` gives (stroke
half-width plus JPEG blur), in every column around a key spike and in all but ``OFF_SHARE`` of the others. A drawing
shifted by one pixel (0.67 ms) leaves the bounds by tens of pixels on every spike edge."""
COLUMNS = (
    "task_id source_id group_id case_id rank question answer image width height spike_ms n_spikes current_pa "
    "sweep_ms step_onset_ms step_offset_ms sampling_rate_hz x0_px px_per_ms y0_px px_per_mv max_detector_gap_ms "
    "min_isi_ms min_peak_mv even_spacing_err_ms periodic_err_ms library_err_ms anchor_err_ms median_train_err_ms "
    "pixel_solved dandi_asset_id dandi_path sweep_name subject_id cell_id recording_year"
).split()
POLICIES = ("even_spacing", "periodic", "library", "anchor", "median_train")
PIXEL_PROMINENCE_MV = 30.0
"""The documented pixel script behind ``pixel_solved``: topmost pixel darker than ``DARK`` per plot column, then
``find_peaks`` with a peak of at least -10 mV, a prominence of at least this and peaks at least 2 ms apart."""


def load_scoring():
    """``environments/patchseq-spike-times/patchseq_spike_times/scoring.py``, which imports only the standard library."""
    path = Path(__file__).resolve().parents[2] / "environments/patchseq-spike-times/patchseq_spike_times/scoring.py"
    spec = importlib.util.spec_from_file_location("patchseq_scoring", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["patchseq_scoring"] = module
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------------------
# Key: an independent implementation of the rules
# --------------------------------------------------------------------------------------
def step_of(c: np.ndarray) -> tuple[int, int, float, float] | None:
    """A stimulus with exactly two levels whose second level fills one contiguous stretch."""
    levels = np.unique(c)
    if len(levels) != 2:
        return None
    other = levels[0] if levels[1] == c[0] else levels[1]
    where = np.flatnonzero(c == other)
    if where[-1] - where[0] + 1 != len(where):
        return None
    return int(where[0]), int(where[-1]) + 1, float(c[0]), float(other - c[0])


def zero_crossings(v: np.ndarray) -> list[int]:
    """Upward 0 mV crossings, each but the first preceded by a sample below -20 mV since the previous one."""
    ups = np.flatnonzero((v[:-1] < 0) & (v[1:] >= 0)) + 1
    resets = np.flatnonzero(v < -20.0)
    out: list[int] = []
    for k in ups:
        if out:
            i = np.searchsorted(resets, out[-1], side="right")
            if i == len(resets) or resets[i] >= k:
                continue
        out.append(int(k))
    return out


def upstroke_peaks(v: np.ndarray, per_ms: float) -> list[int]:
    """Where dV/dt rises through 20 mV/ms: the highest sample in the next 3 ms, kept if at least -10 mV and at least
    2 ms after the previous kept peak."""
    slope = (v[1:] - v[:-1]) * per_ms
    out: list[int] = []
    for k in np.flatnonzero((slope[1:] >= 20.0) & (slope[:-1] < 20.0)) + 1:
        if out and k - out[-1] < round(2 * per_ms):
            continue
        top = int(k) + int(np.argmax(v[k : k + round(3 * per_ms)]))
        if v[top] >= -10.0:
            out.append(top)
    return out


def longest_outside(v: np.ndarray) -> int:
    """Samples in the longest stretch outside the plotted voltage range."""
    idx = np.flatnonzero((v < V_RANGE[0]) | (v > V_RANGE[1]))
    if len(idx) == 0:
        return 0
    breaks = np.flatnonzero(np.diff(idx) > 1)
    starts = np.concatenate([idx[:1], idx[breaks + 1]])
    ends = np.concatenate([idx[breaks], idx[-1:]])
    return int((ends - starts).max()) + 1


def key_of(v: np.ndarray, c: np.ndarray, rate: float) -> dict:
    """Reason a sweep is rejected, or its key (sample indices) and image-rule outcome."""
    step = step_of(c)
    if step is None:
        return {"reason": "stimulus is not one current step"}
    onset, offset, base, amplitude = step
    out = {"onset": onset, "offset": offset, "current_pa": amplitude}
    if base != 0:
        return out | {"reason": "holding current is not zero"}
    if amplitude <= 0:
        return out | {"reason": "injected current not positive"}
    if not float(amplitude).is_integer():
        return out | {"reason": "step amplitude not a whole pA"}
    if not np.all(np.isfinite(v)):
        return out | {"reason": "voltage has non-finite samples"}
    per_ms = rate / 1000
    cross, up = zero_crossings(v), upstroke_peaks(v, per_ms)
    peaks = find_peaks(v, height=-10.0, prominence=40.0, distance=round(2 * per_ms))[0].tolist()
    out["counts"] = [len(cross), len(up), len(peaks)]
    if len(set(out["counts"])) > 1:
        return out | {"reason": "detectors disagree on the count"}
    if not 3 <= len(peaks) <= 30:
        return out | {"reason": "spike count outside 3-30"}
    gap = max(max(abs(p - q), abs(p - r)) for p, q, r in zip(peaks, cross, up)) / per_ms
    out["gap_ms"] = gap
    if gap > 1.5:
        return out | {"reason": "detectors disagree on timing by more than 1.5 ms"}
    if min(b - a for a, b in zip(peaks, peaks[1:])) / per_ms < 10:
        return out | {"reason": "interval under 10 ms"}
    if any(not onset <= k < offset for k in cross + up + peaks):
        return out | {"reason": "spike outside the current step"}
    liberal = find_peaks(v, height=-35.0, prominence=15.0, distance=round(2 * per_ms))[0]
    lonely = [int(b) for b in liberal if min(abs(int(b) - p) for p in peaks) / per_ms > 1.5]
    if any(v[b] < -10 for b in lonely):
        return out | {"reason": "unkeyed bump between -35 and -10 mV"}
    image = None
    if lonely:
        image = "unkeyed bump at or above -10 mV"
    elif longest_outside(v) / per_ms > 0.5:
        image = "trace outside the plotted range for more than 0.5 ms"
    return out | {"reason": "candidate", "peaks": peaks, "crossings": cross, "dvdt_peaks": up, "image_rule": image}


# --------------------------------------------------------------------------------------
# Guess policies and the task set
# --------------------------------------------------------------------------------------
def worst(guess, train) -> float:
    return float(np.max(np.abs(np.sort(np.asarray(guess, float)) - train)))


def stretch(times: np.ndarray, n: int) -> np.ndarray:
    """A train mapped to [0, 1] between its first and last spike and resampled to ``n`` spikes."""
    unit = (times - times[0]) / (times[-1] - times[0])
    return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(unit)), unit)


def anchor_guess(train: np.ndarray, profile: np.ndarray) -> np.ndarray:
    n = len(train)
    anchors = np.array(sorted({0, 1, n // 2, n - 2, n - 1}))
    guess = train.copy()
    for k in range(n):
        if k in anchors:
            continue
        hi = anchors[np.searchsorted(anchors, k)]
        lo = anchors[np.searchsorted(anchors, k) - 1]
        guess[k] = train[lo] + (train[hi] - train[lo]) * (profile[k] - profile[lo]) / (profile[hi] - profile[lo])
    return guess


def margins(target: dict, population: list[dict], index: dict) -> dict[str, float | None]:
    """The best count-matched largest gap of each guess policy (other mice only), as the dataset card describes."""
    t, mouse, n = target["t"], target["mouse"], len(target["t"])
    on, off = target["onset_ms"], target["offset_ms"]
    found: dict[str, float | None] = {}
    centred = [on + (off - on) * (k + 0.5) / n for k in range(n)]
    split = [on + (off - on) * (k + 1) / (n + 1) for k in range(n)]
    found["even_spacing"] = min(worst(centred, t), worst(split, t))
    found["periodic"] = worst(np.linspace(t[0], t[-1], n), t)
    same = index["by_count"][n]
    other = index["mouse_of"][same] != mouse
    if other.any():
        unit = index["unit_by_count"][n][other]
        aligned = np.min(np.max(np.abs(t[0] + unit * (t[-1] - t[0]) - t), axis=1))
        recorded = np.min(np.max(np.abs(index["train_by_count"][n][other] - t), axis=1))
        found["library"] = float(min(aligned, recorded))
    else:
        found["library"] = None
    found["anchor"] = None
    if n >= 6:
        stretched, owners = index["near"][n]
        pool = stretched[owners != mouse]
        if len(pool) >= 3:
            found["anchor"] = worst(anchor_guess(t, pool.mean(axis=0)), t)
    found["median_train"] = blind(target, population, index)
    return found


def blind(target: dict, population: list[dict], index: dict) -> float | None:
    """Best count-matched largest gap of the blind median-train guesses at the shown (or nearest populated) current."""
    for current in sorted(index["by_current"], key=lambda x: (abs(x - target["current_pa"]), x)):
        others = [population[j] for j in index["by_current"][current] if population[j]["mouse"] != target["mouse"]]
        if others:
            break
    else:
        return None
    counts = Counter(len(p["t"]) for p in others)
    median = int(np.floor(np.median([len(p["t"]) for p in others]) + 0.5))
    top = sorted(counts, key=lambda k: (-counts[k], abs(k - median), k))[:5]
    on, off = target["onset_ms"], target["offset_ms"]
    guesses = [[on + (off - on) * (k + 0.5) / median for k in range(median)]]
    guesses += [np.median(np.stack([p["t"] for p in others if len(p["t"]) == k]), axis=0) for k in top]
    gaps = [worst(g, target["t"]) for g in guesses if len(g) == len(target["t"])]
    return min(gaps) if gaps else None


def copied_cells(population: list[dict], work: Path) -> dict[str, str]:
    """Cells whose recording repeats an earlier cell's (a sweep at the same current with a train within the window and
    a mean voltage difference under 1 mV), mapped to the first original."""
    groups = defaultdict(list)
    for p in population:
        groups[(p["current_pa"], len(p["t"]))].append(p)

    def trace(p: dict) -> np.ndarray:
        with np.load(work / "stage" / "traces" / f"{p['cell_id']}.npz") as arrays:
            return arrays[f"v{p['index']}"]

    links = set()
    for group in groups.values():
        trains = np.stack([p["t"] for p in group])
        for a in group:
            for j in np.flatnonzero(np.max(np.abs(trains - a["t"]), axis=1) <= TOLERANCE_MS + ROUNDING_MS):
                b = group[j]
                if b["cell_id"] > a["cell_id"] and np.mean(np.abs(trace(a) - trace(b))) < 1.0:
                    links.add((a["cell_id"], b["cell_id"]))
    copies: dict[str, str] = {}
    for original, copy in sorted(links):
        copies.setdefault(copy, copies.get(original, original))
    return copies


def expected_tasks(population: list[dict]) -> tuple[dict[tuple[str, str], dict], dict]:
    """The task set the rules give: showable candidates no policy passes, without repeats of a neuron's earlier train."""
    index: dict = {"by_count": defaultdict(list), "by_current": defaultdict(list), "near": {}}
    for j, p in enumerate(population):
        index["by_count"][len(p["t"])].append(j)
        index["by_current"][p["current_pa"]].append(j)
    index["mouse_of"] = np.array([p["mouse"] for p in population])
    index["by_count"] = {n: np.array(js) for n, js in index["by_count"].items()}
    index["unit_by_count"] = {
        n: np.stack([(population[j]["t"] - population[j]["t"][0]) / np.ptp(population[j]["t"]) for j in js])
        for n, js in index["by_count"].items()
    }
    index["train_by_count"] = {n: np.stack([population[j]["t"] for j in js]) for n, js in index["by_count"].items()}
    for n in index["by_count"]:
        if n >= 6:
            near = [p for p in population if abs(len(p["t"]) - n) <= 1]
            index["near"][n] = (np.stack([stretch(p["t"], n) for p in near]), np.array([p["mouse"] for p in near]))
    passed = Counter()
    survivors = []
    for p in population:
        if p["image_rule"]:
            continue
        p["margins"] = margins(p, population, index)
        hits = [name for name, gap in p["margins"].items() if gap is not None and gap <= TOLERANCE_MS + ROUNDING_MS]
        passed.update(hits)
        if not hits:
            survivors.append(p)
    tasks: dict[tuple[str, str], dict] = {}
    kept_by_cell: dict[str, list[np.ndarray]] = defaultdict(list)
    repeats = 0
    for p in sorted(survivors, key=lambda p: (p["cell_id"], int(p["index"]))):
        if any(
            len(q) == len(p["t"]) and np.all(np.abs(q - p["t"]) <= TOLERANCE_MS + ROUNDING_MS)
            for q in kept_by_cell[p["cell_id"]]
        ):
            repeats += 1
            continue
        kept_by_cell[p["cell_id"]].append(p["t"])
        tasks[(p["cell_id"], p["sweep_name"])] = p
    summary = {"guessable": sum(1 for p in population if not p["image_rule"]) - len(survivors), "repeats": repeats}
    return tasks, summary | {"passed": dict(passed)}


# --------------------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------------------
def jpeg_markers(data: bytes) -> list[int]:
    """Marker codes of the segments before the image data."""
    markers, i = [], 2
    while i + 4 <= len(data) and data[i] == 0xFF:
        marker = data[i + 1]
        markers.append(marker)
        if marker == 0xDA:
            break
        i += 2 + int.from_bytes(data[i + 2 : i + 4], "big")
    return markers


def trace_bounds(v: np.ndarray, rate: float, g: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each pixel column j of the plot: the row of the highest point of the polyline through the samples within
    half a pixel of the column (x in [j - 0.5, j + 1.5]), which is as high as an antialiased stroke can darken it, and
    the row of the polyline at the column centre, which the stroke always darkens."""
    x = g["x0_px"] + g["px_per_ms"] * np.arange(len(v)) / (rate / 1000)
    vv = np.clip(v, *V_RANGE)
    first, last = int(np.ceil(x[0])) + 1, int(np.floor(x[-1])) - 1
    halves = np.arange(2 * first - 1, 2 * last + 2)  # half-pixel bins [b/2, (b+1)/2)
    binned = np.interp(halves / 2, x, vv)
    binned = np.maximum(binned, np.interp((halves + 1) / 2, x, vv))
    inside = np.floor(2 * x).astype(int) - halves[0]
    keep = (inside >= 0) & (inside < len(halves))
    np.maximum.at(binned, inside[keep], vv[keep])
    columns = np.arange(first, last)
    window = np.stack([binned[2 * (columns - first) + k] for k in range(4)])  # bins 2j-1 .. 2j+2
    highest = g["y0_px"] - g["px_per_mv"] * window.max(axis=0)
    centre = g["y0_px"] - g["px_per_mv"] * np.interp(columns + 0.5, x, vv)
    return columns, highest, centre


def image_problems(data: bytes, row: dict, v: np.ndarray) -> list[str]:
    """What is wrong with a task image: format, metadata, and where the drawn trace and step are."""
    tid = row["task_id"]
    found = []
    markers = jpeg_markers(data)
    if data[:3] != b"\xff\xd8\xff" or 0xC0 not in markers:
        found.append(f"{tid}: image is not a baseline JPEG")
    if 0xC2 in markers:
        found.append(f"{tid}: image is a progressive JPEG")
    if 0xE1 in markers or 0xFE in markers:
        found.append(f"{tid}: image carries EXIF or a comment")
    picture = Image.open(io.BytesIO(data))
    if picture.mode != "L" or picture.size != (row["width"], row["height"]):
        found.append(f"{tid}: image is {picture.mode} {picture.size}, expected L {(row['width'], row['height'])}")
        return found
    gray = np.asarray(picture, dtype=np.int16)
    g = {k: row[k] for k in ("x0_px", "px_per_ms", "y0_px", "px_per_mv")}
    top_row = round(g["y0_px"] - g["px_per_mv"] * V_RANGE[1])
    bottom_row = round(g["y0_px"] - g["px_per_mv"] * V_RANGE[0])
    columns, highest, centre = trace_bounds(v, row["sampling_rate_hz"], g)
    inner = columns >= g["x0_px"] + 3
    columns, highest, centre = columns[inner], highest[inner], centre[inner]
    region = gray[top_row : bottom_row - 1, columns] < DARK
    drawn = np.where(region.any(axis=0), region.argmax(axis=0) + top_row, -1)
    if (drawn < 0).mean() > 0.01:
        found.append(f"{tid}: the trace is missing in {(drawn < 0).mean():.1%} of the plot columns")
        return found
    outside = (drawn < highest - SLACK_PX) | (drawn > centre + SLACK_PX)
    if outside.mean() > OFF_SHARE:
        found.append(f"{tid}: drawn trace is off the recorded one in {outside.mean():.2%} of the plot columns")
    for t in row["spike_ms"]:
        j = math.floor(g["x0_px"] + g["px_per_ms"] * t)
        if outside[(columns >= j - 2) & (columns <= j + 2)].any():
            found.append(f"{tid}: the spike at {t:.2f} ms is not drawn where the geometry puts it")
            break
    on_px = g["x0_px"] + g["px_per_ms"] * row["step_onset_ms"]
    off_px = g["x0_px"] + g["px_per_ms"] * row["step_offset_ms"]
    panel = gray[PANEL_ROWS[0] : PANEL_ROWS[1]] < DARK
    for x0, x1, want_row in ((g["x0_px"] + 4, on_px - 4, CURRENT_ROWS[1]), (on_px + 4, on_px + 60, CURRENT_ROWS[0])):
        cols = np.arange(math.ceil(x0), math.floor(x1))
        tops = np.where(panel[:, cols].any(axis=0), panel[:, cols].argmax(axis=0) + PANEL_ROWS[0], -1)
        if np.any(np.abs(tops - want_row) > 2):
            found.append(f"{tid}: the current step is not drawn where the step timing puts it")
            break
    cols = np.arange(math.ceil(off_px + 4), math.floor(off_px + 60))
    tops = np.where(panel[:, cols].any(axis=0), panel[:, cols].argmax(axis=0) + PANEL_ROWS[0], -1)
    if np.any(np.abs(tops - CURRENT_ROWS[1]) > 2):
        found.append(f"{tid}: the current step does not end where the step timing puts it")
    return found


def pixel_times(data: bytes, row: dict) -> list[float]:
    """Spike times the documented pixel script reads off the JPEG (re-implemented here, not imported)."""
    gray = np.asarray(Image.open(io.BytesIO(data)).convert("L"), dtype=np.int16)
    x0, px_ms, y0, px_mv = (row[k] for k in ("x0_px", "px_per_ms", "y0_px", "px_per_mv"))
    first, last = math.ceil(x0) + 2, math.floor(x0 + px_ms * row["sweep_ms"])
    top_row, bottom_row = round(y0 - px_mv * V_RANGE[1]), round(y0 - px_mv * V_RANGE[0])
    tops = []
    for j in range(first, last):
        dark = np.flatnonzero(gray[top_row : bottom_row - 1, j] < DARK)
        tops.append(dark[0] + top_row if len(dark) else bottom_row)
    voltage = (y0 - (np.array(tops) + 0.5)) / px_mv
    found, _ = find_peaks(voltage, height=-10.0, prominence=PIXEL_PROMINENCE_MV, distance=max(1, round(2 * px_ms)))
    return [float((first + k + 0.5 - x0) / px_ms) for k in found]


def scorer_problems(scoring, answer: str, key: list[float]) -> list[str]:
    """The environment's scorer must accept the expected answer in any order and within the window, and reject a time
    3.5 ms off, a missing or extra spike and an unreadable answer."""

    def reward(times) -> float:
        return scoring.score_spikes("Answer: " + json.dumps(list(times)), key).reward

    off = list(key)
    off[len(off) // 2] += 3.5
    cases = [
        (scoring.score_spikes(f"Answer: {answer}", key).reward == 1.0, "the scorer rejects the expected answer"),
        (reward(reversed(key)) == 1.0, "the scorer cares about order"),
        (reward(x + 2.9 for x in key) == 1.0, "the scorer rejects times 2.9 ms off"),
        (reward(x - 2.9 for x in key) == 1.0, "the scorer rejects times 2.9 ms early"),
        (reward(off) == 0.0, "the scorer accepts a time 3.5 ms off"),
        (reward(key[1:]) == 0.0, "the scorer accepts a missing spike"),
        (reward(key + [key[-1] + 50.0]) == 0.0, "the scorer accepts an extra spike"),
        (reward(key + key[:1]) == 0.0, "the scorer accepts a repeated spike"),
        (scoring.score_spikes("Answer: none", key).reward == 0.0, "the scorer accepts an unreadable answer"),
    ]
    return [message for ok, message in cases if not ok]


# --------------------------------------------------------------------------------------
# Spot check against the raw files
# --------------------------------------------------------------------------------------
def fetch(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout=300) as r:
        return r.read()


def raw_sweeps(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray, bool, float]]:
    """Every current-clamp sweep with a stimulus: name -> (voltage, current, readable, rate), at full length. A sweep
    is readable when both series share one rate and store values without a conversion factor."""
    out = {}
    with h5py.File(path, "r") as f:
        stimulus = f["stimulus/presentation"]
        for name in f["acquisition"]:
            if not name.startswith("CurrentClampSeries"):
                continue
            partner = "CurrentClampStimulusSeries" + name.removeprefix("CurrentClampSeries")
            if partner not in stimulus:
                continue
            a, s = f["acquisition"][name], stimulus[partner]
            rates = {float(a["starting_time"].attrs["rate"]), float(s["starting_time"].attrs["rate"])}
            conversions = {float(a["data"].attrs["conversion"]), float(s["data"].attrs["conversion"])}
            out[name] = (a["data"][()], s["data"][()], len(rates) == 1 and conversions == {1.0}, rates.pop())
    return out


def spot_check(work: Path, entries: dict[str, dict], cells: list[str], check) -> None:
    for cell in cells:
        entry = entries[cell]
        record = json.loads(fetch(f"{ASSETS_URL}{entry['asset_id']}/"))
        check(record["digest"]["dandi:sha2-256"] == entry["sha256"], f"spot {cell}: staged SHA-256 differs from DANDI")
        check(record["path"] == entry["path"], f"spot {cell}: path differs from DANDI")
        blob = entry["blob"]
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            path = Path(tmp) / "spot.nwb"
            path.write_bytes(fetch(BLOB_URL.format(a=blob[:3], b=blob[3:6], blob=blob)))
            check(
                hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"],
                f"spot {cell}: downloaded bytes differ",
            )
            sweeps = raw_sweeps(path)
        staged = {s["name"]: s for s in entry["sweeps"]}
        check(set(staged) == set(sweeps), f"spot {cell}: staged sweeps {sorted(set(staged) ^ set(sweeps))[:3]} differ")
        traces = work / "stage" / "traces" / f"{cell}.npz"
        arrays = np.load(traces) if traces.exists() else {}
        candidates = 0
        for name, (v, c, readable, rate) in sweeps.items():
            if name not in staged:
                continue
            window = min(len(v), len(c))
            theirs = staged[name]
            if not readable:
                check(
                    theirs["reason"] in ("voltage and stimulus rates differ", "unexpected unit conversion"),
                    f"spot {cell} {name}: an unreadable sweep was judged",
                )
                continue
            ours = key_of(v[:window].astype(np.float64), c[:window].astype(np.float64), rate)
            check(
                ours["reason"] == theirs["reason"],
                f"spot {cell} {name}: reason {theirs['reason']!r}, expected {ours['reason']!r}",
            )
            for key in ("onset", "offset", "counts", "peaks"):
                if key in ours:
                    check(ours[key] == theirs.get(key), f"spot {cell} {name}: {key} differs from the raw file")
            if ours["reason"] == "candidate":
                candidates += 1
                index = name.removeprefix("CurrentClampSeries")
                same = np.array_equal(arrays[f"v{index}"], v[:window]) and np.array_equal(
                    arrays[f"c{index}"], c[:window]
                )
                check(same, f"spot {cell} {name}: staged traces differ from the raw file")
        print(
            f"  spot-check {cell}: {len(sweeps)} sweeps re-derived, {candidates} candidate traces compared", flush=True
        )


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def load_rows(root: Path) -> dict[str, list[dict]]:
    import pyarrow.parquet as pq

    rows = {}
    for split in SPLITS:
        files = sorted((root / "tasks").glob(f"{split}-*.parquet"))
        rows[split] = [r for f in files for r in pq.read_table(f).to_pylist()]
    return rows


def same_float(a, b) -> bool:
    return (a is None and b is None) or (a is not None and b is not None and abs(a - b) <= 1e-6)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="~/patchseq-spike-times")
    parser.add_argument("--dataset", help="Dataset directory (default: <work-dir>/dataset).")
    parser.add_argument("--spot-check", type=int, default=12, help="Files to re-download and re-derive (0 to skip).")
    parser.add_argument("--rebuild", help="A second build from the same stage, to compare keys and image hashes.")
    parser.add_argument("--show", type=int, default=50, help="How many problems to print.")
    args = parser.parse_args()
    work = Path(args.work_dir).expanduser()
    root = Path(args.dataset).expanduser() if args.dataset else work / "dataset"
    report = json.loads((root / "build_report.json").read_text())
    partial = bool(report["partial"])
    scoring = load_scoring()
    problems: list[str] = []

    def check(condition, message: str) -> None:
        if not condition:
            problems.append(message)

    # sources and stage
    assets = json.loads((work / "source" / "assets.json").read_text())
    check(len(assets) == ASSET_COUNT, f"asset listing has {len(assets)} assets, expected {ASSET_COUNT}")
    by_path = {a["path"]: a for a in assets}
    table_bytes = (work / "source" / "m1_patchseq_meta_data.csv").read_bytes()
    check(hashlib.sha256(table_bytes).hexdigest() == TABLE_SHA256, "the authors' table differs from the pinned copy")
    lines = table_bytes.decode().splitlines()
    header = lines[0].split("\t")
    table = {r["Cell"]: r for r in (dict(zip(header, line.split("\t"))) for line in lines[1:] if line)}
    excluded = {cell for cell, r in table.items() if r["Exclusion reasons"].strip()}
    entries = {}
    for path in sorted((work / "stage" / "files").glob("*.json")):
        entry = json.loads(path.read_text())
        asset = by_path.get(entry["path"])
        check(asset is not None and asset["asset_id"] == entry["asset_id"], f"{path.name}: not an asset of the listing")
        mouse = "mouse_" + entry["path"].split("/")[0].removeprefix("sub-mouse-")
        parts = entry["path"].split("_cell-")[1].removesuffix("_icephys.nwb").split("-sample-")
        check(entry["cell_id"] == f"{parts[0]}_sample_{parts[1]}", f"{path.name}: cell id differs from the path")
        check(entry["mouse"] == mouse == entry["nwb_subject_id"], f"{path.name}: mouse differs from the path or file")
        check(entry["nwb_cell_id"] == entry["cell_id"], f"{path.name}: the file holds another cell")
        check(entry["size"] == asset["size"] if asset else False, f"{path.name}: size differs from the listing")
        entries[entry["cell_id"]] = entry
    listed = {a["path"] for a in assets}
    if not partial:
        check(len(entries) == ASSET_COUNT, f"{len(entries)} files staged, expected {ASSET_COUNT}")
    provenance = {a["cell_id"]: a for a in report["provenance"]["assets"]}
    for cell, entry in entries.items():
        listed_asset = provenance.get(cell)
        check(
            listed_asset is not None
            and all(listed_asset[k] == entry[k] for k in ("asset_id", "path", "size", "sha256")),
            f"{cell}: build report provenance differs from the stage",
        )
    check(
        set(report["excluded_by_authors"]) == excluded & set(entries), "excluded files differ from the authors' table"
    )
    print(
        f"{len(entries)} staged files of {len(listed)} assets; {len(excluded & set(entries))} excluded by the authors"
    )

    # every candidate key, recomputed from the staged traces
    population = []
    for cell, entry in entries.items():
        if cell in excluded:
            continue
        traces = work / "stage" / "traces" / f"{cell}.npz"
        arrays = np.load(traces) if traces.exists() else {}
        stored = set(arrays.keys()) if traces.exists() else set()
        wanted = set()
        for sweep in entry["sweeps"]:
            if sweep["reason"] != "candidate":
                continue
            index = sweep["index"]
            wanted |= {f"v{index}", f"c{index}"}
            v, c = arrays[f"v{index}"], arrays[f"c{index}"]
            ours = key_of(v, c, sweep["rate_hz"])
            name = f"{cell}/{sweep['name']}"
            check(ours["reason"] == "candidate", f"{name}: staged as a candidate but breaks {ours['reason']!r}")
            if ours["reason"] != "candidate":
                continue
            for key in ("peaks", "crossings", "dvdt_peaks", "onset", "offset"):
                check(ours[key] == sweep[key], f"{name}: {key} differs from the recomputed key")
            check(abs(ours["current_pa"] - sweep["current_pa"]) < 1e-9, f"{name}: current differs")
            per_ms = sweep["rate_hz"] / 1000
            population.append(
                {
                    "cell_id": cell,
                    "mouse": entry["mouse"],
                    "year": int(entry["date"][:4]),
                    "sweep_name": sweep["name"],
                    "index": index,
                    "rate": sweep["rate_hz"],
                    "window": len(v),
                    "t": np.array(ours["peaks"]) / per_ms,
                    "peaks": ours["peaks"],
                    "peak_mv": v[ours["peaks"]],
                    "gap_ms": ours["gap_ms"],
                    "onset_ms": ours["onset"] / per_ms,
                    "offset_ms": ours["offset"] / per_ms,
                    "current_pa": int(ours["current_pa"]),
                    "image_rule": ours["image_rule"],
                    "asset_id": entry["asset_id"],
                    "path": entry["path"],
                }
            )
        check(stored == wanted, f"{cell}: staged traces {sorted(stored ^ wanted)[:4]} do not match the candidates")
    copies = copied_cells(population, work)
    listed_copies = {cell: v["copy_of"] for cell, v in report["copied_recordings"].items()}
    check(copies == listed_copies, f"copied recordings {copies} differ from the report's {listed_copies}")
    population = [p for p in population if p["cell_id"] not in copies]
    print(f"copied recordings left out: {copies}")
    tasks, summary = expected_tasks(population)
    selection = report["counts"]["selection"]
    check(selection["key_candidates"] == len(population), "report: key candidate count differs")
    check(
        selection["guessable"] == summary["guessable"],
        f"report: guessable {selection['guessable']} vs {summary['guessable']}",
    )
    check(selection["repeated_train"] == summary["repeats"], "report: repeated-train count differs")
    print(
        f"{len(population)} key candidates recomputed; guessable {summary['guessable']} {summary['passed']}; "
        f"repeats {summary['repeats']}; tasks expected {len(tasks)}"
    )

    # rows
    rows = load_rows(root)
    seen_ids: set[str] = set()
    hashes: set[str] = set()
    mice_of = {split: {r["group_id"] for r in rows[split]} for split in SPLITS}
    membership = {split: set(report["split_membership"][split]) for split in SPLITS}
    for a in SPLITS:
        for b in SPLITS:
            if a < b:
                check(not mice_of[a] & mice_of[b], f"mice in both {a} and {b}: {sorted(mice_of[a] & mice_of[b])[:3]}")
                check(not membership[a] & membership[b], f"split manifest shares mice between {a} and {b}")
    all_mice = sorted({p["mouse"] for p in tasks.values()})
    order = sorted(all_mice, key=lambda m: hashlib.sha256(f"{SEED}:split:{m}".encode()).hexdigest())
    n_test, n_val = round(SHARES["test"] * len(order)), round(SHARES["validation"] * len(order))
    expected_split = {
        m: "test" if k < n_test else "validation" if k < n_test + n_val else "train" for k, m in enumerate(order)
    }
    for split in SPLITS:
        check(
            membership[split] == {m for m, s in expected_split.items() if s == split},
            f"{split}: mice differ from the seeded split",
        )
    present = set()
    for split in SPLITS:
        members = rows[split]
        summary_split = report["splits"][split]
        check(
            len(members) == summary_split["tasks"],
            f"{split}: {len(members)} rows, report says {summary_split['tasks']}",
        )
        check(
            len({r["case_id"] for r in members}) == summary_split["neurons"],
            f"{split}: neuron count differs from report",
        )
        check(
            len({r["group_id"] for r in members}) == summary_split["mice"], f"{split}: mouse count differs from report"
        )
        check(
            sum(bool(r["pixel_solved"]) for r in members) == summary_split["pixel_solved"],
            f"{split}: pixel_solved count differs from report",
        )
        if members:
            check(list(members[0].keys()) == COLUMNS, f"{split}: columns {list(members[0].keys())} differ")
        ranked = sorted(members, key=lambda r: hashlib.sha256(f"{SEED}:rank:{r['task_id']}".encode()).hexdigest())
        check(
            [r["rank"] for r in ranked] == list(range(len(members))), f"{split}: ranks are not the seeded order 0..n-1"
        )
    flat = sorted(
        ((split, r) for split in SPLITS for r in rows[split]), key=lambda x: (x[1]["cell_id"], x[1]["sweep_name"])
    )
    arrays, open_cell = None, None
    for done, (split, r) in enumerate(flat, 1):
        if done % 2000 == 0:
            print(f"  rows checked {done}/{len(flat)}", flush=True)
        tid = r["task_id"]
        key = (r["cell_id"], r["sweep_name"])
        check(tid not in seen_ids, f"{tid}: duplicate task_id")
        seen_ids.add(tid)
        expected = tasks.get(key)
        if not expected:
            check(False, f"{tid}: {key} is not a task the rules give")
            continue
        present.add(key)
        check(r["source_id"] == f"{key[0]}/{key[1]}", f"{tid}: source_id")
        check(
            tid == hashlib.sha1(f"{SEED}:{r['source_id']}".encode()).hexdigest()[:12],
            f"{tid}: task_id is not the seeded hash of source_id",
        )
        check(r["group_id"] == r["subject_id"] == expected["mouse"], f"{tid}: group_id/subject_id is not the mouse")
        check(r["case_id"] == r["cell_id"] == expected["cell_id"], f"{tid}: case_id/cell_id is not the neuron")
        check(
            expected_split[expected["mouse"]] == split,
            f"{tid}: mouse {expected['mouse']} belongs to {expected_split[expected['mouse']]}, row is in {split}",
        )
        check(r["question"] == QUESTION, f"{tid}: question differs from the fixed prompt")
        t = expected["t"]
        check(
            len(r["spike_ms"]) == len(t) and np.allclose(r["spike_ms"], t, atol=1e-9, rtol=0),
            f"{tid}: spike_ms differs from the key",
        )
        check(r["n_spikes"] == len(t), f"{tid}: n_spikes {r['n_spikes']} vs {len(t)}")
        check(r["answer"] == "[" + ", ".join(f"{x:.2f}" for x in t) + "]", f"{tid}: answer differs from the key")
        check(r["current_pa"] == expected["current_pa"], f"{tid}: current_pa differs")
        sweep_ms = expected["window"] / (expected["rate"] / 1000)
        check(r["sweep_ms"] == sweep_ms and r["sampling_rate_hz"] == expected["rate"], f"{tid}: sweep length or rate")
        check(
            same_float(r["step_onset_ms"], expected["onset_ms"])
            and same_float(r["step_offset_ms"], expected["offset_ms"]),
            f"{tid}: step timing",
        )
        want_geometry = GEOMETRY if sweep_ms == 900 else None
        check(
            want_geometry is not None and all(r[k] == v for k, v in want_geometry.items()),
            f"{tid}: geometry differs from the image contract",
        )
        check(same_float(r["max_detector_gap_ms"], expected["gap_ms"]), f"{tid}: max_detector_gap_ms")
        check(same_float(r["min_isi_ms"], float(np.diff(t).min())), f"{tid}: min_isi_ms")
        check(same_float(r["min_peak_mv"], float(np.min(expected["peak_mv"]))), f"{tid}: min_peak_mv")
        for name in POLICIES:
            ours, theirs = expected["margins"][name], r[f"{name}_err_ms"]
            check(same_float(ours, theirs), f"{tid}: {name}_err_ms {theirs} vs recomputed {ours}")
            check(theirs is None or theirs > TOLERANCE_MS, f"{tid}: {name} passes this task")
        check(
            r["dandi_asset_id"] == expected["asset_id"] and r["dandi_path"] == expected["path"],
            f"{tid}: DANDI provenance",
        )
        check(r["recording_year"] == expected["year"], f"{tid}: recording_year")
        data = r["image"]["bytes"]
        digest = hashlib.sha256(data).hexdigest()
        check(digest not in hashes, f"{tid}: repeated image")
        hashes.add(digest)
        if open_cell != r["cell_id"]:
            open_cell = r["cell_id"]
            arrays = np.load(work / "stage" / "traces" / f"{open_cell}.npz")
        problems.extend(image_problems(data, r, arrays[f"v{expected['index']}"]))
        solved = scoring.score_spikes("Answer: " + json.dumps(pixel_times(data, r)), [float(x) for x in t]).reward
        check(
            isinstance(r["pixel_solved"], bool) and r["pixel_solved"] == (solved == 1.0),
            f"{tid}: pixel_solved {r['pixel_solved']} vs re-read {solved}",
        )
        for problem in scorer_problems(scoring, r["answer"], [float(x) for x in t]):
            check(False, f"{tid}: {problem}")
    missing = set(tasks) - present
    check(not missing, f"{len(missing)} tasks the rules give are missing, e.g. {sorted(missing)[:3]}")
    check(
        scoring.TOLERANCE_MS == report["settings"]["tolerance_ms"] == TOLERANCE_MS,
        "scorer tolerance differs from the build",
    )
    for split in SPLITS:
        members = rows[split]
        print(
            f"  {split:10s} tasks {len(members):5d}  neurons {len({r['case_id'] for r in members}):4d}  "
            f"mice {len({r['group_id'] for r in members}):3d}"
        )

    if args.spot_check:
        chosen = sorted(entries)[:: max(1, len(entries) // args.spot_check)][: args.spot_check]
        print(f"\nspot-check: {len(chosen)} files re-downloaded and re-derived from the raw NWB")
        spot_check(work, entries, chosen, check)

    if args.rebuild:
        other = load_rows(Path(args.rebuild).expanduser())

        def fingerprint(r: dict) -> tuple:
            keys = ("task_id", "source_id", "answer", "rank", "group_id")
            return (*(r[k] for k in keys), tuple(r["spike_ms"]), hashlib.sha256(r["image"]["bytes"]).hexdigest())

        for split in SPLITS:
            a = sorted(fingerprint(r) for r in rows[split])
            b = sorted(fingerprint(r) for r in other[split])
            check(
                a == b, f"rebuild: {split} differs in keys or image hashes ({sum(x != y for x, y in zip(a, b))} rows)"
            )
        print(f"\nrebuild compared: {sum(len(v) for v in other.values())} rows")

    if problems:
        print(f"\n{len(problems)} PROBLEMS, first {args.show}:")
        for message in problems[: args.show]:
            print("  -", message)
        return 1
    print("\nOK: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
