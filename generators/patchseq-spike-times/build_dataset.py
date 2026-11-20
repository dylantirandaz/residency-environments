# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "datasets==5.2.0",
#     "h5py==3.16.0",
#     "matplotlib==3.11.2",
#     "numpy==2.5.5",
#     "pillow==13.0.0",
#     "pyarrow==26.0.1",
#     "scipy==1.18.1",
# ]
# ///
"""Build the ``patchseq-spike-times`` dataset from DANDI 000008 (Scala et al. 2021, CC BY 4.0).

Source: Scala et al., "Phenotypic variation of transcriptomic cell types in mouse motor cortex", Nature 598, 144-150
(2021), https://doi.org/10.1038/s41586-020-2907-3. Recordings: DANDI dandiset 000008, version 0.211014.0809
(https://doi.org/10.48324/dandi.000008/0.211014.0809), 1,328 NWB files of whole-cell current-clamp recordings, one
mouse motor cortex neuron per file, each a ladder of current steps.

One task is one sweep: an image of the membrane potential with the injected current step below it. The key is the time
of every action-potential peak. Three spike detectors must agree on every spike for a sweep to be used, and sweeps that
a guess can pass (even spacing, a periodic train, real trains of other mice, a learned adaptation profile, the median
train at that current) are dropped. No step uses a model.

1. List the dandiset's assets (DANDI API, pinned version) and fetch the authors' metadata table (pinned SHA-256).
2. For each file: fetch its SHA-256 from the API, download it, read every sweep, find the spikes, keep the traces of
   the sweeps that pass the key rules and delete the file. Finished files are staged under ``<work-dir>/stage``, so an
   interrupted build resumes.
3. Leave out files that copy another file's recording, drop the sweeps the image cannot show, guessable sweeps and
   repeated trains, split the mice into train, validation and test, render one JPEG per sweep and write the dataset.

    uv run generators/patchseq-spike-times/build_dataset.py --work-dir ~/patchseq-spike-times

Output (``<work-dir>/dataset``): ``tasks/{train,validation,test}-*.parquet``, a dataset card and ``build_report.json``.
``--limit N`` stages only the first N files of each recording year and writes ``dataset-partial``, flagged ``partial``.
``--assemble-only`` rebuilds the dataset from the stage without network access; ``--out`` writes it elsewhere.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import platform
import re
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from string import Template

import h5py
import numpy as np
from scipy.signal import find_peaks

DANDISET = "000008"
VERSION = "0.211014.0809"
DANDI_API = "https://api.dandiarchive.org/api"
ASSETS_URL = f"{DANDI_API}/dandisets/{DANDISET}/versions/{VERSION}/assets/"
BLOB_URL = "https://dandiarchive.s3.amazonaws.com/blobs/{a}/{b}/{blob}"
ASSET_COUNT = 1328
TABLE_URL = "https://raw.githubusercontent.com/berenslab/mini-atlas/master/data/m1_patchseq_meta_data.csv"
TABLE_SHA256 = "5c47ec8c5437bba95d4b75dd66896e33aa67dce294621982a466ad23abcf63d4"
"""The authors' metadata table (tab separated). Only its ``Exclusion reasons`` and ``Mouse`` columns are used."""
USER_AGENT = "patchseq-spike-times-build/1.0 (open-source dataset build)"
PATH = re.compile(
    r"^sub-(?P<mouse>mouse-[A-Z0-9]+)/sub-(?P=mouse)_ses-(?P<date>\d{8})-sample-(?P<n>\d+)"
    r"_slice-(?P=date)-slice-(?P<s>\d+)_cell-(?P=date)-sample-(?P=n)_icephys\.nwb$"
)

STAGE_VERSION = 3
"""Bump when the staged per-sweep results change in a way the constants in ``stage_settings`` do not capture."""
CANDIDATE = "candidate"
MIN_SPIKES, MAX_SPIKES = 3, 30
RESET_MV = -20.0
"""The 0 mV crossing detector counts a new crossing only after the potential fell below this since the last one."""
DVDT_MV_PER_MS = 20.0
PEAK_MIN_MV = -10.0
PROMINENCE_MV = 40.0
SPIKE_GAP_MS = 2.0
"""Closest two spikes of one detector may be (dV/dt and ``find_peaks`` detectors)."""
DVDT_PEAK_WINDOW_MS = 3.0
AGREEMENT_MS = 1.5
"""Largest gap between a spike's peak and its 0 mV crossing or dV/dt peak."""
MIN_ISI_MS = 10.0
BUMP_MIN_MV = -35.0
BUMP_PROMINENCE_MV = 15.0
"""A liberal ``find_peaks`` (peak at least -35 mV, prominence at least 15 mV) must find no peak the key lacks."""
V_MIN_MV, V_MAX_MV = -100.0, 70.0
"""The plotted voltage range."""
CLIP_MAX_MS = 0.5
"""Longest stretch the trace may spend outside the plotted range. A spike top a little above +70 mV is cut for a
fraction of a pixel and its peak time stays readable far inside the scoring window; longer excursions hide the trace."""

COPY_MEAN_DIFF_MV = 1.0
"""A file copies an earlier file's recording when one of its sweeps has the same current as a sweep of that file, a
train the scorer accepts for it, and a mean absolute voltage difference below this. Copies in the source differ by
0 to 0.4 mV (some byte-identical, filed under two cell ids); the closest recordings of different neurons, by 1.9 mV."""
TOLERANCE_MS = 3.0
ROUNDING_MS = 1e-6
"""The scorer's window (``scoring.TOLERANCE_MS``) and float slack; the guess policies are judged by the same rule."""
ANCHOR_MIN_SPIKES = 6
"""The learned-anchor oracle reads five spikes; on shorter trains it reads the whole key, so it only runs from six."""
PROFILE_MIN_TRAINS = 3
BLIND_GUESSES = 5

SEED = "patchseq-spike-times-v1"
SPLIT_SHARES = {"test": 0.2, "validation": 0.1}
SPLITS = ("train", "validation", "test")
CONFIG = "tasks"
SHARD_BYTES = 450 * 1024**2

DPI = 100
LAYOUT = {
    "left": 70,
    "right": 20,
    "top": 14,
    "height": 560,
    "px_per_ms": 1.5,
    "px_per_mv": 2.2,
    "current_top": 438,
    "current_height": 90,
}
"""Pixel geometry. Time 0 sits at ``left`` and runs at ``px_per_ms``; +70 mV sits at ``top`` and the voltage axis runs
down at ``px_per_mv`` to -100 mV. The current panel spans ``current_top`` to ``current_top + current_height``."""
JPEG_QUALITY = 95
PIXEL_DARK = 128
PIXEL_PROMINENCE_MV = 30.0
"""The cheap pixel script behind ``pixel_solved``: in each plot column the topmost pixel darker than ``PIXEL_DARK``
gives the voltage, and ``find_peaks`` (peak at least -10 mV, prominence at least this, peaks at least 2 ms apart)
finds the spikes. Its times are judged by the scorer's rule. ``scripts/patchseq-spike-times/baselines.py`` runs the
same solver for the Baselines table and checks it agrees with the column."""

QUESTION = (
    "This plot shows one whole-cell current-clamp recording from a mouse motor cortex neuron: membrane potential (mV) "
    "over time (ms), with the injected current step below. List the time of the peak of every action potential, in ms "
    "on the time axis.\n\n"
    'End your reply with a line of the form "Answer: [t1, t2, ...]".'
)


# --------------------------------------------------------------------------------------
# Network
# --------------------------------------------------------------------------------------
def request(url: str) -> urllib.request.Request:
    return urllib.request.Request(url, headers={"User-Agent": USER_AGENT})


def http_get(url: str, retries: int = 6) -> bytes:
    """GET with exponential backoff on network errors and 429/5xx answers."""
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request(url), timeout=120) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == retries - 1:
                raise
        except OSError:
            if attempt == retries - 1:
                raise
        time.sleep(2**attempt)
    raise AssertionError("unreachable")


def download(url: str, dest: Path, sha256: str, size: int) -> None:
    """Fetch ``url`` to ``dest`` and verify its size and SHA-256; never leaves a partial or corrupt file behind."""
    try:
        for attempt in range(6):
            digest = hashlib.sha256()
            try:
                with urllib.request.urlopen(request(url), timeout=120) as response, dest.open("wb") as out:
                    while chunk := response.read(1 << 20):
                        out.write(chunk)
                        digest.update(chunk)
            except urllib.error.HTTPError as error:
                if error.code == 404 or attempt == 5:
                    raise
                time.sleep(2**attempt)
                continue
            except OSError:
                if attempt == 5:
                    raise
                time.sleep(2**attempt)
                continue
            if digest.hexdigest() == sha256 and dest.stat().st_size == size:
                return
        raise RuntimeError(f"{dest.name}: SHA-256 or size differs from the DANDI record after 6 attempts")
    except BaseException:
        dest.unlink(missing_ok=True)
        raise


# --------------------------------------------------------------------------------------
# Source tables
# --------------------------------------------------------------------------------------
def load_assets(work: Path) -> list[dict]:
    """Every asset of the pinned dandiset version, sorted by path, with the mouse, cell and date parsed from the path."""
    cache = work / "source" / "assets.json"
    if not cache.exists():
        url, assets = f"{ASSETS_URL}?page_size=1000&order=path", []
        while url:
            page = json.loads(http_get(url))
            assets += page["results"]
            url = page["next"]
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(assets, indent=1))
    assets = json.loads(cache.read_text())
    assert len(assets) == ASSET_COUNT, f"expected {ASSET_COUNT} assets, the listing has {len(assets)}"
    for asset in assets:
        found = PATH.match(asset["path"])
        assert found, f"unexpected asset path {asset['path']}"
        asset["mouse"] = found["mouse"].replace("-", "_")
        asset["date"] = found["date"]
        asset["cell_id"] = f"{found['date']}_sample_{found['n']}"
    assets.sort(key=lambda a: a["path"])
    assert len({a["cell_id"] for a in assets}) == len(assets), "two assets share a cell id"
    return assets


def load_table(work: Path) -> dict[str, dict]:
    """The authors' metadata table by cell id, pinned by SHA-256."""
    path = work / "source" / "m1_patchseq_meta_data.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(http_get(TABLE_URL))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == TABLE_SHA256, f"{path} has SHA-256 {digest}, expected {TABLE_SHA256}"
    lines = path.read_text(encoding="utf-8").splitlines()
    header = lines[0].split("\t")
    rows = [dict(zip(header, line.split("\t"), strict=True)) for line in lines[1:] if line]
    return {row["Cell"]: row for row in rows}


def blob_url(blob: str) -> str:
    return BLOB_URL.format(a=blob[:3], b=blob[3:6], blob=blob)


def text(value) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


# --------------------------------------------------------------------------------------
# One recording: sweeps, step, spikes
# --------------------------------------------------------------------------------------
def read_sweeps(path: Path) -> tuple[dict, list[dict]]:
    """File metadata and every sweep with both a voltage and a stimulus series, cut to the samples both cover."""
    with h5py.File(path, "r") as f:
        meta = {
            "nwb_subject_id": text(f["general/subject/subject_id"][()]),
            "nwb_cell_id": text(f["general/DandiIcephysMetadata/cell_id"][()]),
            "session_start_time": text(f["session_start_time"][()]),
        }
        acquisition, stimulus = f["acquisition"], f["stimulus/presentation"]
        voltage = {n.removeprefix("CurrentClampSeries"): n for n in acquisition if n.startswith("CurrentClampSeries")}
        current = {
            n.removeprefix("CurrentClampStimulusSeries"): n
            for n in stimulus
            if n.startswith("CurrentClampStimulusSeries")
        }
        meta["other_series"] = sorted(set(acquisition) - set(voltage.values()) | set(stimulus) - set(current.values()))
        meta["voltage_only"] = sorted(set(voltage) - set(current))
        meta["stimulus_only"] = sorted(set(current) - set(voltage))
        sweeps = []
        for index in sorted(set(voltage) & set(current)):
            v_series, c_series = acquisition[voltage[index]], stimulus[current[index]]
            v, c = v_series["data"][()], c_series["data"][()]
            window = min(len(v), len(c))
            sweeps.append(
                {
                    "name": voltage[index],
                    "index": index,
                    "rate_hz": float(v_series["starting_time"].attrs["rate"]),
                    "stimulus_rate_hz": float(c_series["starting_time"].attrs["rate"]),
                    "conversion": [
                        float(v_series["data"].attrs["conversion"]),
                        float(c_series["data"].attrs["conversion"]),
                    ],
                    "voltage_samples": len(v),
                    "stimulus_samples": len(c),
                    "window": window,
                    "v": np.asarray(v[:window], dtype=np.float64),
                    "c": np.asarray(c[:window], dtype=np.float64),
                }
            )
    return meta, sweeps


def current_step(c: np.ndarray) -> tuple[int, int, float, float] | None:
    """``(onset, offset, baseline, amplitude)`` of a stimulus that holds one level except for one contiguous step."""
    base = c[0]
    away = np.flatnonzero(c != base)
    if len(away) == 0:
        return None
    onset, offset = int(away[0]), int(away[-1]) + 1
    if not np.all(c[onset:offset] == c[onset]):
        return None
    return onset, offset, float(base), float(c[onset] - base)


def crossings(v: np.ndarray) -> np.ndarray:
    """Upward 0 mV crossings; a new one counts only after the potential fell below ``RESET_MV`` since the last one."""
    kept: list[int] = []
    for k in np.flatnonzero((v[:-1] < 0) & (v[1:] >= 0)) + 1:
        if not kept or v[kept[-1] : k].min() < RESET_MV:
            kept.append(int(k))
    return np.array(kept, dtype=np.int64)


def dvdt_peaks(v: np.ndarray, per_ms: float) -> np.ndarray:
    """Peaks of upstrokes: dV/dt rises through 20 mV/ms, the peak within 3 ms after it reaches at least -10 mV."""
    slope = np.diff(v) * per_ms
    window, gap = round(DVDT_PEAK_WINDOW_MS * per_ms), round(SPIKE_GAP_MS * per_ms)
    peaks: list[int] = []
    for k in np.flatnonzero((slope[:-1] < DVDT_MV_PER_MS) & (slope[1:] >= DVDT_MV_PER_MS)) + 1:
        if peaks and k - peaks[-1] < gap:
            continue
        peak = int(k + np.argmax(v[k : k + window]))
        if v[peak] >= PEAK_MIN_MV:
            peaks.append(peak)
    return np.array(peaks, dtype=np.int64)


def prominent_peaks(v: np.ndarray, per_ms: float) -> np.ndarray:
    """``find_peaks`` with a peak of at least -10 mV and a prominence of at least 40 mV."""
    return find_peaks(v, height=PEAK_MIN_MV, prominence=PROMINENCE_MV, distance=round(SPIKE_GAP_MS * per_ms))[0]


def judge_sweep(v: np.ndarray, c: np.ndarray, rate: float) -> dict:
    """The key of one sweep, or the first rule it breaks (``reason``). Spike positions are sample indices."""
    step = current_step(c)
    if step is None:
        return {"reason": "stimulus is not one current step"}
    onset, offset, base, amplitude = step
    verdict: dict = {"onset": onset, "offset": offset, "baseline_pa": base, "current_pa": amplitude}
    if base != 0:
        return verdict | {"reason": "holding current is not zero"}
    if amplitude <= 0:
        return verdict | {"reason": "injected current not positive"}
    if amplitude != round(amplitude):
        return verdict | {"reason": "step amplitude not a whole pA"}
    if not np.isfinite(v).all():
        return verdict | {"reason": "voltage has non-finite samples"}
    per_ms = rate / 1000.0
    cross, upstroke, peaks = crossings(v), dvdt_peaks(v, per_ms), prominent_peaks(v, per_ms)
    verdict["counts"] = [len(cross), len(upstroke), len(peaks)]
    if not len(cross) == len(upstroke) == len(peaks):
        return verdict | {"reason": "detectors disagree on the count"}
    if not MIN_SPIKES <= len(peaks) <= MAX_SPIKES:
        return verdict | {"reason": f"spike count outside {MIN_SPIKES}-{MAX_SPIKES}"}
    gap = max(np.abs(peaks - cross).max(), np.abs(peaks - upstroke).max()) / per_ms
    verdict["max_detector_gap_ms"] = float(gap)
    if gap > AGREEMENT_MS:
        return verdict | {"reason": f"detectors disagree on timing by more than {AGREEMENT_MS} ms"}
    if np.diff(peaks).min() / per_ms < MIN_ISI_MS:
        return verdict | {"reason": f"interval under {MIN_ISI_MS:g} ms"}
    events = np.concatenate([cross, upstroke, peaks])
    if events.min() < onset or events.max() >= offset:
        return verdict | {"reason": "spike outside the current step"}
    bumps = find_peaks(v, height=BUMP_MIN_MV, prominence=BUMP_PROMINENCE_MV, distance=round(SPIKE_GAP_MS * per_ms))[0]
    unkeyed = [int(b) for b in bumps if np.abs(peaks - b).min() / per_ms > AGREEMENT_MS]
    if any(v[b] < PEAK_MIN_MV for b in unkeyed):
        return verdict | {"reason": "unkeyed bump between -35 and -10 mV"}
    # Candidates pass every rule of the key; the two image rules below (see ``image_rule``) are applied at assembly.
    return verdict | {
        "reason": CANDIDATE,
        "peaks": peaks.tolist(),
        "crossings": cross.tolist(),
        "dvdt_peaks": upstroke.tolist(),
        "high_bumps": unkeyed,
        "v_min_mv": float(v.min()),
        "v_max_mv": float(v.max()),
        "outside_range_ms": longest_run((v < V_MIN_MV) | (v > V_MAX_MV)) / per_ms,
    }


def longest_run(mask: np.ndarray) -> int:
    """Length of the longest run of True values."""
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return int((np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)).max(initial=0))


def image_rule(sweep: dict) -> str | None:
    """The first rule beyond the key's that a candidate breaks: the image must show every bump the key could be
    confused with, and the trace may leave the plotted range only briefly."""
    if sweep["high_bumps"]:
        return "unkeyed bump at or above -10 mV"
    if sweep["outside_range_ms"] > CLIP_MAX_MS:
        return f"trace outside the plotted range for more than {CLIP_MAX_MS} ms"
    return None


def process_file(work: Path, asset: dict) -> dict:
    """Download one NWB file, judge every sweep, stage the candidate sweeps' traces and delete the file."""
    marker = work / "stage" / "files" / f"{asset['cell_id']}.json"
    if marker.exists():
        return json.loads(marker.read_text())
    sha256 = json.loads(http_get(f"{ASSETS_URL}{asset['asset_id']}/"))["digest"]["dandi:sha2-256"]
    (work / "tmp").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work / "tmp") as tmp:
        path = Path(tmp) / "recording.nwb"
        download(blob_url(asset["blob"]), path, sha256, asset["size"])
        meta, sweeps = read_sweeps(path)
    rows, traces = [], {}
    for sweep in sweeps:
        row = {key: value for key, value in sweep.items() if key not in ("v", "c")}
        if sweep["rate_hz"] != sweep["stimulus_rate_hz"]:
            row["reason"] = "voltage and stimulus rates differ"
        elif sweep["conversion"] != [1.0, 1.0]:
            row["reason"] = "unexpected unit conversion"
        else:
            row |= judge_sweep(sweep["v"], sweep["c"], sweep["rate_hz"])
        if row["reason"] == CANDIDATE:
            traces[f"v{sweep['index']}"] = sweep["v"]
            traces[f"c{sweep['index']}"] = sweep["c"]
        rows.append(row)
    entry = {
        "stage": STAGE_VERSION,
        "cell_id": asset["cell_id"],
        "mouse": asset["mouse"],
        "date": asset["date"],
        "asset_id": asset["asset_id"],
        "blob": asset["blob"],
        "path": asset["path"],
        "size": asset["size"],
        "sha256": sha256,
        **meta,
        "sweeps": rows,
    }
    if traces:
        (work / "stage" / "traces").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(work / "stage" / "traces" / f"{asset['cell_id']}.npz", **traces)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.with_suffix(".tmp").write_text(json.dumps(entry))
    marker.with_suffix(".tmp").replace(marker)
    return entry


def stage_settings() -> dict:
    """Constants that shape staged results. A stage built with other values must not be mixed with this code."""
    return {
        "stage_version": STAGE_VERSION,
        "dandiset": DANDISET,
        "version": VERSION,
        "min_spikes": MIN_SPIKES,
        "max_spikes": MAX_SPIKES,
        "reset_mv": RESET_MV,
        "dvdt_mv_per_ms": DVDT_MV_PER_MS,
        "peak_min_mv": PEAK_MIN_MV,
        "prominence_mv": PROMINENCE_MV,
        "spike_gap_ms": SPIKE_GAP_MS,
        "dvdt_peak_window_ms": DVDT_PEAK_WINDOW_MS,
        "agreement_ms": AGREEMENT_MS,
        "min_isi_ms": MIN_ISI_MS,
        "bump_min_mv": BUMP_MIN_MV,
        "bump_prominence_mv": BUMP_PROMINENCE_MV,
        "v_range_mv": [V_MIN_MV, V_MAX_MV],
    }


def stage_files(work: Path, assets: list[dict], workers: int) -> dict[str, dict]:
    """Stage every asset (``workers`` downloads at a time); returns the staged entries by cell id."""
    stage = work / "stage"
    stage.mkdir(parents=True, exist_ok=True)
    marker = stage / "settings.json"
    if marker.exists() and json.loads(marker.read_text()) != stage_settings():
        raise SystemExit(f"{stage} holds files staged with different settings; delete it or use another --work-dir")
    marker.write_text(json.dumps(stage_settings(), indent=1, sort_keys=True))
    pending = [a for a in assets if not (stage / "files" / f"{a['cell_id']}.json").exists()]
    print(f"files={len(assets)} pending={len(pending)}", flush=True)
    started = time.time()
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(process_file, work, asset) for asset in pending]
        try:
            for done, future in enumerate(as_completed(futures), 1):
                future.result()
                if done % 25 == 0 or done == len(futures):
                    rate = done / (time.time() - started)
                    print(f"staged {done}/{len(futures)} eta={(len(futures) - done) / rate / 60:.1f}min", flush=True)
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    return {a["cell_id"]: json.loads((stage / "files" / f"{a['cell_id']}.json").read_text()) for a in assets}


# --------------------------------------------------------------------------------------
# Guess policies: a sweep is dropped if any of them passes it
# --------------------------------------------------------------------------------------
def max_error(guess: np.ndarray, train: np.ndarray) -> float:
    """Largest gap between the sorted guess and the sorted train (both of one length)."""
    return float(np.abs(np.sort(guess) - train).max())


def even_spacing(n: int, onset_ms: float, offset_ms: float) -> list[np.ndarray]:
    """``n`` evenly spaced times over the step: centred in ``n`` equal parts, and splitting it into ``n + 1`` parts."""
    span = offset_ms - onset_ms
    return [onset_ms + span * (np.arange(n) + 0.5) / n, onset_ms + span * np.arange(1, n + 1) / (n + 1)]


def resample(shape: np.ndarray, n: int) -> np.ndarray:
    """A normalized train (0 at the first spike, 1 at the last) stretched to ``n`` spikes by linear interpolation."""
    return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(shape)), shape)


def anchor_fill(train: np.ndarray, profile: np.ndarray) -> np.ndarray:
    """The learned-anchor guess: the first, second, middle, penultimate and last spike read exactly, every other spike
    placed between its neighbouring anchors in proportion to the mean profile."""
    n = len(train)
    anchors = sorted({0, 1, n // 2, n - 2, n - 1})
    guess = train.copy()
    for lo, hi in zip(anchors[:-1], anchors[1:]):
        for k in range(lo + 1, hi):
            guess[k] = train[lo] + (profile[k] - profile[lo]) / (profile[hi] - profile[lo]) * (train[hi] - train[lo])
    return guess


def policy_errors(targets: list[dict], population: list[dict]) -> list[dict[str, float | None]]:
    """For every target, the smallest largest-gap each policy reaches with the right count (None: no such guess).

    ``population`` is every candidate train; a policy only uses the trains of other mice than the target's.
    ``even_spacing`` is told the count, ``periodic`` the count and the first and last spike, ``library`` tries every
    train with the same count as recorded and aligned and scaled on the first and last spike, ``anchor`` reads five
    spikes and fills the rest from the mean profile of trains with one spike more, the same or one fewer, and
    ``median_train`` is blind: the median count at that current evenly spread over the step, plus the element-wise
    median train of each of the five most common counts at that current.
    """
    trains = [np.asarray(p["spike_ms"]) for p in population]
    mice = np.array([p["mouse"] for p in population])
    counts = np.array([len(t) for t in trains])
    shapes = [(t - t[0]) / (t[-1] - t[0]) for t in trains]
    members = {n: np.flatnonzero(counts == n) for n in np.unique(counts)}
    libraries = {n: np.array([shapes[j] for j in idx]) for n, idx in members.items()}
    recorded = {n: np.array([trains[j] for j in idx]) for n, idx in members.items()}
    profiles: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    by_current = defaultdict(list)
    for j, p in enumerate(population):
        by_current[p["current_pa"]].append(j)
    out: list[dict[str, float | None]] = []
    for target in targets:
        t, mouse = np.asarray(target["spike_ms"]), target["mouse"]
        n = len(t)
        errors: dict[str, float | None] = {
            "even_spacing": min(max_error(g, t) for g in even_spacing(n, target["onset_ms"], target["offset_ms"])),
            "periodic": max_error(np.linspace(t[0], t[-1], n), t),
            "library": None,
            "anchor": None,
        }
        others = mice[members[n]] != mouse
        if others.any():
            aligned = t[0] + libraries[n][others] * (t[-1] - t[0])
            errors["library"] = float(
                min(np.abs(aligned - t).max(axis=1).min(), np.abs(recorded[n][others] - t).max(axis=1).min())
            )
        if n >= ANCHOR_MIN_SPIKES:
            if n not in profiles:
                near = np.flatnonzero(np.abs(counts - n) <= 1)
                profiles[n] = (np.array([resample(shapes[j], n) for j in near]), mice[near])
            stretched, owners = profiles[n]
            pool = stretched[owners != mouse]
            if len(pool) >= PROFILE_MIN_TRAINS:
                errors["anchor"] = max_error(anchor_fill(t, pool.mean(axis=0)), t)
        errors["median_train"] = blind_error(target, t, population, trains, by_current)
        out.append(errors)
    return out


def blind_error(
    target: dict, train: np.ndarray, population: list[dict], trains: list, by_current: dict
) -> float | None:
    """Best largest-gap of the blind median-train guesses at the shown current, or the nearest current that other mice
    have trains at."""
    currents = sorted(by_current, key=lambda x: (abs(x - target["current_pa"]), x))
    for x in currents:
        pool = [j for j in by_current[x] if population[j]["mouse"] != target["mouse"]]
        if pool:
            break
    else:
        return None
    counts = [len(trains[j]) for j in pool]
    median = math.floor(float(np.median(counts)) + 0.5)
    frequency = Counter(counts)
    ranked = sorted(frequency, key=lambda k: (-frequency[k], abs(k - median), k))[:BLIND_GUESSES]
    guesses = [even_spacing(median, target["onset_ms"], target["offset_ms"])[0]]
    guesses += [np.median([trains[j] for j in pool if len(trains[j]) == k], axis=0) for k in ranked]
    errors = [max_error(g, train) for g in guesses if len(g) == len(train)]
    return min(errors, default=None)


def same_train(a: list[float], b: list[float]) -> bool:
    """Whether the scorer would accept one train as the answer for the other."""
    return len(a) == len(b) and bool(np.all(np.abs(np.sort(a) - np.sort(b)) <= TOLERANCE_MS + ROUNDING_MS))


# --------------------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------------------
def geometry(sweep_ms: float) -> dict:
    """Image size and the pixel position of t = 0 ms and 0 mV (pixel column j covers x in [j, j + 1))."""
    L = LAYOUT
    width = L["left"] + round(sweep_ms * L["px_per_ms"]) + L["right"]
    return {
        "width": width,
        "height": L["height"],
        "x0_px": float(L["left"]),
        "px_per_ms": L["px_per_ms"],
        "y0_px": L["top"] + V_MAX_MV * L["px_per_mv"],
        "px_per_mv": L["px_per_mv"],
    }


def render(v: np.ndarray, c: np.ndarray, rate: float, current_pa: int, onset: int, offset: int) -> bytes:
    """One grayscale JPEG: the voltage trace on fixed axes and the current step below it, labelled with its amplitude."""
    from matplotlib import rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from PIL import Image

    L = LAYOUT
    t = np.arange(len(v)) / (rate / 1000.0)
    sweep_ms = len(v) / (rate / 1000.0)
    g = geometry(sweep_ms)
    width, height = g["width"], g["height"]
    plot_w = sweep_ms * L["px_per_ms"]
    v_h = (V_MAX_MV - V_MIN_MV) * L["px_per_mv"]
    style = {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.linewidth": 0.8,
        "path.simplify": False,
        "xtick.major.size": 4,
        "ytick.major.size": 4,
    }
    with rc_context(style):
        figure = Figure(figsize=(width / DPI, height / DPI), dpi=DPI, facecolor="white")
        canvas = FigureCanvasAgg(figure)
        ax = figure.add_axes((L["left"] / width, 1 - (L["top"] + v_h) / height, plot_w / width, v_h / height))
        ax.plot(t, v, color="black", lw=0.8)
        ax.set_xlim(0, sweep_ms)
        ax.set_ylim(V_MIN_MV, V_MAX_MV)
        ax.set_xticks(np.arange(0, sweep_ms + 1e-9, 100))
        ax.set_yticks([-100, -50, 0, 50])
        ax.set_xlabel("time (ms)", labelpad=2)
        ax.set_ylabel("membrane potential (mV)")
        ax.spines[["top", "right"]].set_visible(False)
        bottom = 1 - (L["current_top"] + L["current_height"]) / height
        cx = figure.add_axes((L["left"] / width, bottom, plot_w / width, L["current_height"] / height))
        cx.plot(t, c, color="black", lw=0.8)
        cx.set_xlim(0, sweep_ms)
        cx.set_ylim(-0.35 * current_pa, 1.6 * current_pa)
        cx.set_xticks(np.arange(0, sweep_ms + 1e-9, 100))
        cx.tick_params(labelbottom=False)
        cx.set_yticks([])
        cx.set_ylabel("current", labelpad=6)
        cx.spines[["top", "right"]].set_visible(False)
        middle = (onset + offset) / 2 / (rate / 1000.0)
        cx.annotate(
            f"{current_pa:+d} pA",
            (middle, current_pa),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
        )
        canvas.draw()
        pixels = np.asarray(canvas.buffer_rgba())[..., :3]
    image = Image.fromarray(pixels.copy()).convert("L")
    assert image.size == (width, height), image.size
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=JPEG_QUALITY, optimize=True, progressive=False)
    return buffer.getvalue()


def pixel_read(data: bytes, row: dict) -> list[float]:
    """Spike times read off a task JPEG by the cheap pixel script (``PIXEL_DARK``), using the row's plot geometry."""
    from PIL import Image

    gray = np.asarray(Image.open(io.BytesIO(data)).convert("L"))
    x0, px_ms, y0, px_mv = row["x0_px"], row["px_per_ms"], row["y0_px"], row["px_per_mv"]
    top, bottom = round(y0 - V_MAX_MV * px_mv), round(y0 - V_MIN_MV * px_mv)
    columns = np.arange(math.ceil(x0) + 2, math.floor(x0 + px_ms * row["sweep_ms"]))
    dark = gray[top : bottom - 1, columns] < PIXEL_DARK
    rows = np.where(dark.any(axis=0), dark.argmax(axis=0) + top, bottom)
    voltage = (y0 - (rows + 0.5)) / px_mv
    peaks = find_peaks(voltage, height=PEAK_MIN_MV, prominence=PIXEL_PROMINENCE_MV, distance=max(1, round(2 * px_ms)))
    return [float((columns[k] + 0.5 - x0) / px_ms) for k in peaks[0]]


def pixel_solved(data: bytes, row: dict) -> bool:
    """Whether the pixel script's reading passes the scorer's rule: the same count, and every sorted time within
    ``TOLERANCE_MS`` of its key spike."""
    times = pixel_read(data, row)
    return len(times) == len(row["spike_ms"]) and max_error(np.array(times), np.array(row["spike_ms"])) <= (
        TOLERANCE_MS + ROUNDING_MS
    )


def render_job(job: tuple[str, str, float, int, int, int]) -> bytes:
    """Render one staged sweep; the worker reads the traces itself so only file names cross process boundaries."""
    traces, index, rate, current_pa, onset, offset = job
    with np.load(traces) as arrays:
        v, c = arrays[f"v{index}"], arrays[f"c{index}"]
    return render(v, c, rate, current_pa, onset, offset)


# --------------------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------------------
def task_id(source_id: str) -> str:
    return hashlib.sha1(f"{SEED}:{source_id}".encode()).hexdigest()[:12]


def assign_splits(mice: list[str]) -> dict[str, str]:
    """Mice in seeded hash order: the first 20% go to test, the next 10% to validation, the rest to train."""
    order = sorted(mice, key=lambda m: hashlib.sha256(f"{SEED}:split:{m}".encode()).hexdigest())
    n_test = round(SPLIT_SHARES["test"] * len(order))
    n_validation = round(SPLIT_SHARES["validation"] * len(order))
    return {
        mouse: "test" if k < n_test else "validation" if k < n_test + n_validation else "train"
        for k, mouse in enumerate(order)
    }


def candidates_of(entries: dict[str, dict], excluded: set[str]) -> tuple[list[dict], dict]:
    """Every candidate sweep of the files the authors did not exclude (its ``image_rule`` says whether it can be shown),
    and the per-sweep funnel by the first rule broken."""
    funnel: Counter = Counter()
    cands = []
    for cell, entry in entries.items():
        if cell in excluded:
            continue
        for sweep in entry["sweeps"]:
            rule = image_rule(sweep) if sweep["reason"] == CANDIDATE else None
            funnel[rule or sweep["reason"]] += 1
            if sweep["reason"] != CANDIDATE:
                continue
            per_ms = sweep["rate_hz"] / 1000.0
            cands.append(
                {
                    "cell_id": cell,
                    "mouse": entry["mouse"],
                    "year": int(entry["date"][:4]),
                    "asset_id": entry["asset_id"],
                    "path": entry["path"],
                    "sweep_name": sweep["name"],
                    "index": sweep["index"],
                    "rate_hz": sweep["rate_hz"],
                    "window": sweep["window"],
                    "onset": sweep["onset"],
                    "offset": sweep["offset"],
                    "onset_ms": sweep["onset"] / per_ms,
                    "offset_ms": sweep["offset"] / per_ms,
                    "current_pa": int(sweep["current_pa"]),
                    "peaks": sweep["peaks"],
                    "spike_ms": [k / per_ms for k in sweep["peaks"]],
                    "max_detector_gap_ms": sweep["max_detector_gap_ms"],
                    "image_rule": rule,
                }
            )
    return cands, funnel


def copied_files(cands: list[dict], work: Path) -> dict[str, dict]:
    """Files that copy an earlier file's recording (by cell id), with the original and the evidence (see
    ``COPY_MEAN_DIFF_MV``). A copy of a copy names the first original."""
    groups = defaultdict(list)
    for c in cands:
        groups[(c["current_pa"], len(c["spike_ms"]))].append(c)
    evidence: dict[tuple[str, str], list[float]] = defaultdict(list)
    for group in groups.values():
        group.sort(key=lambda c: (c["cell_id"], c["index"]))
        for i, a in enumerate(group):
            for b in group[i + 1 :]:
                if a["cell_id"] != b["cell_id"] and same_train(a["spike_ms"], b["spike_ms"]):
                    with np.load(work / "stage" / "traces" / f"{a['cell_id']}.npz") as x:
                        va = x[f"v{a['index']}"]
                    with np.load(work / "stage" / "traces" / f"{b['cell_id']}.npz") as y:
                        vb = y[f"v{b['index']}"]
                    evidence[(a["cell_id"], b["cell_id"])].append(float(np.mean(np.abs(va - vb))))
    copies: dict[str, dict] = {}
    for (original, copy), diffs in sorted(evidence.items()):
        close = [d for d in diffs if d < COPY_MEAN_DIFF_MV]
        if close and copy not in copies:
            root = copies[original]["copy_of"] if original in copies else original
            copies[copy] = {"copy_of": root, "matching_sweeps": len(close), "mean_abs_diff_mv": max(close)}
    return copies


def select_tasks(population: list[dict]) -> tuple[list[dict], dict]:
    """Drop the candidates the image cannot show, then guessable ones (judged against every candidate train), then
    repeated trains within a neuron; returns the tasks and the removal counts."""
    cands = [c for c in population if c["image_rule"] is None]
    errors = policy_errors(cands, population)
    policies = ("even_spacing", "periodic", "library", "anchor", "median_train")
    passes = [{p for p in policies if e[p] is not None and e[p] <= TOLERANCE_MS + ROUNDING_MS} for e in errors]
    removal = {
        "key_candidates": len(population),
        "image_rule_failures": dict(Counter(c["image_rule"] for c in population if c["image_rule"])),
        "candidates": len(cands),
        "passed_by_policy": {p: sum(p in s for s in passes) for p in policies},
        "passed_only_by_policy": {p: sum(s == {p} for s in passes) for p in policies},
        "guessable": sum(bool(s) for s in passes),
        "short_trains_not_given_to_anchor": sum(len(c["spike_ms"]) < ANCHOR_MIN_SPIKES for c in cands),
        "short_trains_kept_that_a_full_read_anchor_would_drop": sum(
            len(c["spike_ms"]) < ANCHOR_MIN_SPIKES and not s for c, s in zip(cands, passes)
        ),
    }
    survivors = [c | {"errors": e} for c, e, s in zip(cands, errors, passes) if not s]
    kept, repeated = [], 0
    by_cell: dict[str, list[dict]] = defaultdict(list)
    for c in sorted(survivors, key=lambda c: (c["cell_id"], c["index"])):
        if any(same_train(c["spike_ms"], k["spike_ms"]) for k in by_cell[c["cell_id"]]):
            repeated += 1
            continue
        by_cell[c["cell_id"]].append(c)
        kept.append(c)
    removal["repeated_train"] = repeated
    removal["tasks"] = len(kept)
    return kept, removal


def task_row(c: dict, split_of: dict[str, str]) -> dict:
    source_id = f"{c['cell_id']}/{c['sweep_name']}"
    t = np.asarray(c["spike_ms"])
    v_peaks = c["peak_mv"]
    sweep_ms = c["window"] / (c["rate_hz"] / 1000.0)
    return {
        "task_id": task_id(source_id),
        "source_id": source_id,
        "group_id": c["mouse"],
        "case_id": c["cell_id"],
        "split": split_of[c["mouse"]],
        "question": QUESTION,
        "answer": "[" + ", ".join(f"{x:.2f}" for x in t) + "]",
        **geometry(sweep_ms),
        "spike_ms": [float(x) for x in t],
        "n_spikes": len(t),
        "current_pa": c["current_pa"],
        "sweep_ms": sweep_ms,
        "step_onset_ms": c["onset_ms"],
        "step_offset_ms": c["offset_ms"],
        "sampling_rate_hz": c["rate_hz"],
        "max_detector_gap_ms": c["max_detector_gap_ms"],
        "min_isi_ms": float(np.diff(t).min()),
        "min_peak_mv": float(min(v_peaks)),
        **{f"{p}_err_ms": c["errors"][p] for p in ("even_spacing", "periodic", "library", "anchor", "median_train")},
        "dandi_asset_id": c["asset_id"],
        "dandi_path": c["path"],
        "sweep_name": c["sweep_name"],
        "subject_id": c["mouse"],
        "cell_id": c["cell_id"],
        "recording_year": c["year"],
    }


def features():
    from datasets import Features, List, Value
    from datasets import Image as HFImage

    floats = (
        "sweep_ms step_onset_ms step_offset_ms sampling_rate_hz x0_px px_per_ms y0_px px_per_mv max_detector_gap_ms "
        "min_isi_ms min_peak_mv even_spacing_err_ms periodic_err_ms library_err_ms anchor_err_ms median_train_err_ms"
    ).split()
    columns = {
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
        "spike_ms": List(Value("float64")),
        "n_spikes": Value("int32"),
        "current_pa": Value("int32"),
        **{name: Value("float64") for name in floats},
        "pixel_solved": Value("bool"),
        "dandi_asset_id": Value("string"),
        "dandi_path": Value("string"),
        "sweep_name": Value("string"),
        "subject_id": Value("string"),
        "cell_id": Value("string"),
        "recording_year": Value("int32"),
    }
    return Features(columns)


def assemble(work: Path, out: Path, assets: list[dict], entries: dict[str, dict], partial: bool, workers: int) -> None:
    """Select the tasks from the staged files, render them and write the dataset, its report and its card."""
    table = load_table(work)
    excluded = {cell for cell, row in table.items() if row["Exclusion reasons"].strip()}
    for cell, entry in entries.items():
        assert entry["nwb_cell_id"] == cell, f"{cell}: the file says it holds {entry['nwb_cell_id']}"
        assert entry["nwb_subject_id"] == entry["mouse"], f"{cell}: path and file disagree on the mouse"
        if cell in table:
            assert table[cell]["Mouse"] == entry["mouse"], f"{cell}: the authors' table names another mouse"
    cands, sweep_funnel = candidates_of(entries, excluded)
    by_cell = defaultdict(list)
    for c in cands:
        by_cell[c["cell_id"]].append(c)
    for cell, members in by_cell.items():
        with np.load(work / "stage" / "traces" / f"{cell}.npz") as arrays:
            for c in members:
                c["peak_mv"] = arrays[f"v{c['index']}"][c["peaks"]].tolist()
    copies = copied_files(cands, work)
    for c in cands:
        if c["cell_id"] in copies:
            sweep_funnel[c["image_rule"] or CANDIDATE] -= 1
            sweep_funnel["the file copies another file's recording"] += 1
    cands = [c for c in cands if c["cell_id"] not in copies]
    tasks, removal = select_tasks(cands)
    split_of = assign_splits(sorted({c["mouse"] for c in tasks}))
    rows = [task_row(c, split_of) for c in tasks]
    for split in SPLITS:
        members = sorted(
            (r for r in rows if r["split"] == split),
            key=lambda r: hashlib.sha256(f"{SEED}:rank:{r['task_id']}".encode()).hexdigest(),
        )
        for rank, row in enumerate(members):
            row["rank"] = rank
    images = render_tasks(work, tasks, rows, workers)
    for row in rows:
        row["pixel_solved"] = pixel_solved(images[row["task_id"]], row)
    summary = write_splits(out, rows, images)
    report = {
        "partial": partial,
        "config": CONFIG,
        "splits": summary,
        "counts": counts(assets, entries, excluded, cands, rows, sweep_funnel) | {"selection": removal},
        "split_membership": {split: sorted(m for m, s in split_of.items() if s == split) for split in SPLITS},
        "excluded_by_authors": sorted(excluded & set(entries)),
        "copied_recordings": copies,
        "provenance": provenance(assets, entries),
        "settings": settings(),
    }
    (out / "build_report.json").write_text(json.dumps(report, indent=1, sort_keys=True))
    (out / "README.md").write_text(dataset_card(report, None))
    print(json.dumps({k: report[k] for k in ("splits", "counts")}, indent=1)[:4000], flush=True)


def render_tasks(work: Path, tasks: list[dict], rows: list[dict], workers: int) -> dict[str, bytes]:
    """The JPEG of every task by task id, rendered by ``workers`` processes."""
    staged = {(c["cell_id"], c["sweep_name"]): c for c in tasks}
    jobs = {}
    for r in rows:
        c = staged[(r["cell_id"], r["sweep_name"])]
        traces = str(work / "stage" / "traces" / f"{r['cell_id']}.npz")
        jobs[r["task_id"]] = (traces, c["index"], r["sampling_rate_hz"], r["current_pa"], c["onset"], c["offset"])
    print(f"tasks={len(rows)} rendering with {workers} processes", flush=True)
    started = time.time()
    images: dict[str, bytes] = {}
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(render_job, job): tid for tid, job in jobs.items()}
        for done, future in enumerate(as_completed(futures), 1):
            images[futures[future]] = future.result()
            if done % 500 == 0 or done == len(futures):
                print(f"rendered {done}/{len(futures)} ({time.time() - started:.0f}s)", flush=True)
    return images


def write_splits(out: Path, rows: list[dict], images: dict[str, bytes]) -> dict:
    """Write each split's parquet shards (in rank order) and return the per-split summary."""
    from datasets import Dataset

    if out.exists():
        shutil.rmtree(out)
    (out / CONFIG).mkdir(parents=True)
    columns = features()
    summary = {}
    for split in SPLITS:
        members = sorted((r for r in rows if r["split"] == split), key=lambda r: r["rank"])
        records = {
            key: [{"bytes": images[r["task_id"]], "path": None} if key == "image" else r[key] for r in members]
            for key in columns
        }
        dataset = Dataset.from_dict(records, features=columns)
        nbytes = sum(len(images[r["task_id"]]) for r in members)
        shards = max(1, -(-nbytes // SHARD_BYTES))
        for i in range(shards):
            dataset.shard(num_shards=shards, index=i, contiguous=True).to_parquet(
                out / CONFIG / f"{split}-{i:05d}-of-{shards:05d}.parquet"
            )
        summary[split] = {
            "tasks": len(members),
            "neurons": len({r["case_id"] for r in members}),
            "mice": len({r["group_id"] for r in members}),
            "shards": shards,
            "image_bytes": nbytes,
            "pixel_solved": sum(r["pixel_solved"] for r in members),
            "by_year": dict(sorted(Counter(str(r["recording_year"]) for r in members).items())),
            "spikes": {
                "min": min((r["n_spikes"] for r in members), default=0),
                "median": float(np.median([r["n_spikes"] for r in members])) if members else 0.0,
                "max": max((r["n_spikes"] for r in members), default=0),
            },
        }
        print(f"{split}: {summary[split]}", flush=True)
    return summary


def counts(assets, entries, excluded, cands, rows, sweep_funnel) -> dict:
    """Files per recording year, sweeps by the first rule they break, sweep lengths, rates and step timing."""
    staged_files = [entries[a["cell_id"]] for a in assets if a["cell_id"] in entries]
    files = {
        year: {
            "files": sum(a["date"][:4] == year for a in assets),
            "staged": sum(e["date"][:4] == year for e in staged_files),
            "excluded_by_authors": sum(e["date"][:4] == year and e["cell_id"] in excluded for e in staged_files),
            "with_candidates": len({c["cell_id"] for c in cands if str(c["year"]) == year}),
            "with_tasks": len({r["case_id"] for r in rows if str(r["recording_year"]) == year}),
            "candidates": sum(str(c["year"]) == year for c in cands),
            "tasks": sum(str(r["recording_year"]) == year for r in rows),
        }
        for year in sorted({a["date"][:4] for a in assets})
    }
    sweeps_seen = [s for e in staged_files if e["cell_id"] not in excluded for s in e["sweeps"]]
    return {
        "files": files,
        "sweeps": {
            "readable_sweeps_in_kept_files": len(sweeps_seen),
            "by_reason": dict(sweep_funnel.most_common()),
            "voltage_only_series": sum(len(e["voltage_only"]) for e in staged_files),
            "stimulus_only_series": sum(len(e["stimulus_only"]) for e in staged_files),
            "other_series": sum(len(e["other_series"]) for e in staged_files),
            "sweep_samples_voltage_stimulus_plotted": length_table(staged_files),
            "sampling_rates_hz": dict(Counter(str(s["rate_hz"]) for s in sweeps_seen)),
            "step_timing_ms": step_table(sweeps_seen),
        },
        "task_sweep_ms": dict(Counter(f"{r['sweep_ms']:g}" for r in rows)),
        "task_image_sizes": dict(Counter(f"{r['width']}x{r['height']}" for r in rows)),
    }


def provenance(assets: list[dict], entries: dict[str, dict]) -> dict:
    """Pinned inputs: the dandiset version, the authors' table, every file's DANDI record, the library versions."""
    import datasets
    import matplotlib
    import PIL
    import scipy

    return {
        "dandiset": DANDISET,
        "version": VERSION,
        "doi": f"10.48324/dandi.{DANDISET}/{VERSION}",
        "table_url": TABLE_URL,
        "table_sha256": TABLE_SHA256,
        "assets": [
            {key: entries[a["cell_id"]][key] for key in ("cell_id", "asset_id", "path", "size", "sha256")}
            for a in assets
            if a["cell_id"] in entries
        ],
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "h5py": h5py.__version__,
            "matplotlib": matplotlib.__version__,
            "pillow": PIL.__version__,
            "datasets": datasets.__version__,
        },
    }


def settings() -> dict:
    """Every constant that shapes the dataset."""
    return stage_settings() | {
        "seed": SEED,
        "clip_max_ms": CLIP_MAX_MS,
        "copy_mean_diff_mv": COPY_MEAN_DIFF_MV,
        "split_shares": SPLIT_SHARES,
        "tolerance_ms": TOLERANCE_MS,
        "rounding_ms": ROUNDING_MS,
        "anchor_min_spikes": ANCHOR_MIN_SPIKES,
        "profile_min_trains": PROFILE_MIN_TRAINS,
        "blind_guesses": BLIND_GUESSES,
        "layout": LAYOUT,
        "dpi": DPI,
        "jpeg_quality": JPEG_QUALITY,
        "pixel_solver": {"dark": PIXEL_DARK, "prominence_mv": PIXEL_PROMINENCE_MV, "peak_min_mv": PEAK_MIN_MV},
        "question": QUESTION,
    }


def length_table(files: list[dict]) -> dict:
    """Sweeps by recording year and (voltage samples, stimulus samples, plotted samples)."""
    table: dict[str, Counter] = defaultdict(Counter)
    for e in files:
        for s in e["sweeps"]:
            table[e["date"][:4]][f"{s['voltage_samples']}/{s['stimulus_samples']}/{s['window']}"] += 1
    return {year: dict(c) for year, c in sorted(table.items())}


def step_table(sweeps: list[dict]) -> dict:
    """Step onset and offset (ms) over all sweeps with a readable step."""
    timing = Counter(
        f"{s['onset'] / s['rate_hz'] * 1000:g}-{s['offset'] / s['rate_hz'] * 1000:g}" for s in sweeps if "onset" in s
    )
    return dict(timing.most_common(10))


# --------------------------------------------------------------------------------------
# Dataset card
# --------------------------------------------------------------------------------------
CARD = Template("""---
license: cc-by-4.0
language:
- en
pretty_name: patchseq-spike-times
size_categories:
- $size_category
task_categories:
- visual-question-answering
tags:
- neuroscience
- electrophysiology
- patch-clamp
- action-potential
- spike-detection
- plot-digitizing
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
---

# patchseq-spike-times

Each row is one image of one whole-cell current-clamp sweep from a mouse motor cortex neuron: the membrane potential
over time, with the injected current step below it. The task is to list the time of every action-potential peak, in ms
on the plot's time axis. The answer counts if it has as many times as the key and, after sorting both, every time is
within 3 ms of its key spike. It is what the `patchseq-spike-times`
[Verifiers](https://github.com/PrimeIntellect-ai/verifiers) environment serves.

## Source and licence

The recordings are DANDI dandiset 000008, version 0.211014.0809
([10.48324/dandi.000008/0.211014.0809](https://doi.org/10.48324/dandi.000008/0.211014.0809)), released under
CC BY 4.0. This derivative is released under CC BY 4.0 with attribution. Please cite the original work:

> Scala, F., Kobak, D., Bernabucci, M., Bernaerts, Y., Cadwell, C. R., Castro, J. R., Hartmanis, L., Jiang, X.,
> Laturnus, S., Miranda, E., Mulherkar, S., Tan, Z. H., Yao, Z., Zeng, H., Sandberg, R., Berens, P., & Tolias, A. S.
> (2021). Phenotypic variation of transcriptomic cell types in mouse motor cortex. *Nature*, 598, 144-150.
> [10.1038/s41586-020-2907-3](https://doi.org/10.1038/s41586-020-2907-3)

The authors' metadata table ([berenslab/mini-atlas](https://github.com/berenslab/mini-atlas),
`data/m1_patchseq_meta_data.csv`, SHA-256 pinned) is used only for its exclusion flags: the $excluded files it flags
are left out. The RNA data plays no part. $copies

**Changes made:** each sweep is cut to the samples that both its voltage and its stimulus series cover
($sweep_lengths), drawn as a $image_sizes grayscale JPEG (quality $jpeg), and its spike peaks are found by three
detectors. The recorded values were not altered.

## How the key is made

No human labelled the spikes. Three detectors set the key and must agree:

1. upward 0 mV crossings, re-armed after the potential falls below -20 mV;
2. dV/dt rising through 20 mV/ms, with the peak in the next 3 ms at -10 mV or higher;
3. `scipy.signal.find_peaks` with a peak of at least -10 mV and a prominence of at least 40 mV.

The key is the time of each `find_peaks` peak, in ms from the left edge of the plotted sweep. A sweep is used only if
the injected current is positive, all three detectors find the same number of spikes (3 to 30), every spike's peak lies
within 1.5 ms of its 0 mV crossing and of its dV/dt peak, every interval is at least 10 ms, no spike falls outside the
current step, a liberal `find_peaks` (peak at least -35 mV, prominence at least 15 mV) finds no peak the key lacks,
and the trace leaves the plotted range of -100 to +70 mV for at most 0.5 ms at a stretch (a spike top a few mV above
+70 mV is cut for a fraction of a pixel).

Then sweeps that a guess passes at 3 ms are dropped (population statistics always come from other mice):

- even spacing over the current step, told the true count;
- a periodic train, told the count and the first and last spike;
- every real train of another mouse with the same count, as recorded and aligned and scaled on the first and last
  spike;
- a learned-anchor oracle that reads the first, second, middle, penultimate and last spike exactly and fills the rest
  from the mean adaptation profile of other mice (only for trains of six or more spikes: on shorter trains it reads
  the whole key);
- blind guesses at the shown current: the median count evenly spread over the step, and the element-wise median train
  of each of the five most common counts.

Finally, a sweep whose train the scorer would accept as the answer for an earlier kept sweep of the same neuron is
dropped. Several tasks come from one neuron (different current steps).

## Counts

$file_table

$sweep_table

$selection_table

## Splits

Split by mouse, seeded: 20% of the mice with a task go to test, 10% to validation and the rest to train. Every kept
sweep of a test mouse is a test task. `build_report.json` lists the mice of each split.

$split_table

## Columns

$column_table

## Usage

```python
from datasets import load_dataset

tasks = load_dataset("__REPO_ID__", "tasks", split="test")
row = tasks[0]  # row["image"], row["question"], row["answer"], row["spike_ms"]
```

## Baselines

$baselines

## Limitations

- An algorithm sets the key. Kept sweeps are a cleaner subset of the recordings than the raw data.
- The task tests reading a plot and detecting events, not neurobiology.
- A short script that reads the pixels solves $pixel_solved of the $tasks tasks (column `pixel_solved`; the pixel
  solver in Baselines), so the tasks stay in one config and there is no `hard` config. Reading by eye needs an error
  near 1 ms per spike.
- The 3 ms window is tight on purpose: at 5 and 10 ms, real trains of other mice pass a large share of the tasks (see
  Baselines).
- Several tasks come from one neuron ($tasks tasks from $neurons neurons), so report intervals clustered by `case_id`.
- No model has been run on these tasks.

Built by `generators/patchseq-spike-times/build_dataset.py` (seed `$seed`). `build_report.json` records the settings,
the DANDI asset id, path, size and SHA-256 of every file, the split of every mouse and the library versions.
""")


RULE_ORDER = [
    "stimulus is not one current step",
    "holding current is not zero",
    "injected current not positive",
    "step amplitude not a whole pA",
    "voltage has non-finite samples",
    "voltage and stimulus rates differ",
    "unexpected unit conversion",
    "detectors disagree on the count",
    f"spike count outside {MIN_SPIKES}-{MAX_SPIKES}",
    f"detectors disagree on timing by more than {AGREEMENT_MS} ms",
    f"interval under {MIN_ISI_MS:g} ms",
    "spike outside the current step",
    "unkeyed bump between -35 and -10 mV",
    "the file copies another file's recording",
    "unkeyed bump at or above -10 mV",
    f"trace outside the plotted range for more than {CLIP_MAX_MS} ms",
    CANDIDATE,
]
"""The order in which the rules are checked, for the card's funnel."""

COLUMN_DOCS = [
    ("`task_id`", "opaque id: first 12 hex digits of SHA-1 of the build seed and `source_id`"),
    ("`source_id`", "`<cell id>/<sweep name>`"),
    ("`group_id`, `subject_id`", "the mouse (no mouse is in two splits)"),
    ("`case_id`, `cell_id`", "the neuron; use it to cluster intervals"),
    ("`rank`", "position in the split's seeded order"),
    ("`question`", "the exact prompt text"),
    ("`answer`", "the content of the expected `Answer:` line: the key times, 2 decimals"),
    ("`image`", "the JPEG the model sees"),
    ("`width`, `height`", "image size in px"),
    ("`spike_ms`, `n_spikes`", "the key: spike peak times (ms on the plot's axis) and their number"),
    ("`current_pa`", "the injected current step (pA), as labelled in the image"),
    ("`sweep_ms`, `step_onset_ms`, `step_offset_ms`, `sampling_rate_hz`", "plotted sweep length and step timing"),
    (
        "`x0_px`, `px_per_ms`, `y0_px`, `px_per_mv`",
        "pixel x of 0 ms, px per ms, pixel y of 0 mV (from the top), px per mV",
    ),
    ("`max_detector_gap_ms`, `min_isi_ms`, `min_peak_mv`", "detector agreement and spike-train statistics"),
    (
        "`even_spacing_err_ms`, `periodic_err_ms`, `library_err_ms`, `anchor_err_ms`, `median_train_err_ms`",
        "largest gap (ms) of each guess policy's best count-matched guess; empty when it has none. All exceed 3 ms",
    ),
    (
        "`pixel_solved`",
        "true when a cheap pixel script (topmost dark pixel per column, then `find_peaks`) reading this JPEG passes "
        "the scorer",
    ),
    ("`dandi_asset_id`, `dandi_path`, `sweep_name`, `recording_year`", "provenance"),
]
"""The dataset card's description of every column."""


def markdown_table(header: list[str], rows: list[list]) -> str:
    """A table with padded columns (text left-aligned, numbers right-aligned)."""
    cells = [[str(x) for x in row] for row in [header, *rows]]
    numeric = [all(isinstance(row[k], (int, float)) for row in rows) for k in range(len(header))]
    widths = [max(3, *(len(row[k]) for row in cells)) for k in range(len(header))]

    def line(row: list[str]) -> str:
        return "| " + " | ".join(c.rjust(w) if n else c.ljust(w) for c, w, n in zip(row, widths, numeric)) + " |"

    rule = "| " + " | ".join("-" * (w - 1) + ":" if n else "-" * w for w, n in zip(widths, numeric)) + " |"
    return "\n".join([line(cells[0]), rule, *(line(row) for row in cells[1:])])


def dataset_card(report: dict, baselines: dict | None) -> str:
    files = report["counts"]["files"]
    file_rows = [
        [year, f["files"], f["excluded_by_authors"], f["with_candidates"], f["with_tasks"], f["candidates"], f["tasks"]]
        for year, f in files.items()
    ]
    total = [sum(row[k] for row in file_rows) for k in range(1, 7)]
    file_table = markdown_table(
        [
            "year",
            "files",
            "excluded by authors",
            "files with key candidates",
            "files with tasks",
            "key candidates",
            "tasks",
        ],
        file_rows + [["all", *total]],
    )
    sweeps = report["counts"]["sweeps"]
    reasons = sorted(sweeps["by_reason"], key=lambda r: RULE_ORDER.index(r) if r in RULE_ORDER else len(RULE_ORDER))
    sweep_table = markdown_table(
        ["sweeps of the files the authors kept, by the first rule they break", "sweeps"],
        [["passes every rule (candidate)" if r == CANDIDATE else r, sweeps["by_reason"][r]] for r in reasons],
    )
    sel = report["counts"]["selection"]
    labels = {
        "even_spacing": "even spacing, told the count",
        "periodic": "periodic train, told count, first and last",
        "library": "real trains of other mice, as recorded or aligned on first and last",
        "anchor": "learned-anchor oracle (6+ spikes)",
        "median_train": "blind median train at the shown current",
    }
    selection_rows = [["key candidates (pass the key rules, copied files left out)", sel["key_candidates"], ""]]
    selection_rows += [[f"dropped: {rule}", n, ""] for rule, n in sel["image_rule_failures"].items()]
    selection_rows += [["candidates the image can show", sel["candidates"], ""]]
    selection_rows += [
        [f"passed by {labels[p]}", sel["passed_by_policy"][p], sel["passed_only_by_policy"][p]] for p in labels
    ]
    selection_rows += [
        ["dropped as guessable (any policy)", sel["guessable"], ""],
        ["dropped as a repeat of an earlier train of the neuron", sel["repeated_train"], ""],
        ["tasks", sel["tasks"], ""],
    ]
    selection_table = markdown_table(["selection step", "sweeps", "passed only by this policy"], selection_rows)
    split_rows = [[s, v["tasks"], v["neurons"], v["mice"]] for s, v in report["splits"].items()]
    split_table = markdown_table(["split", "tasks", "neurons", "mice"], split_rows)
    tasks = sel["tasks"]
    settings = report["settings"]
    copies = report["copied_recordings"]
    copy_text = (
        f"{len(copies)} files repeat the recording of another file under a different cell id "
        f"({', '.join(f'{c} copies {v["copy_of"]}' for c, v in sorted(copies.items()))}; mean voltage differences up "
        f"to {max(v['mean_abs_diff_mv'] for v in copies.values()):.2f} mV), so they are left out."
        if copies
        else ""
    )
    return CARD.substitute(
        size_category="1K<n<10K" if tasks < 10_000 else "10K<n<100K",
        excluded=len(report["excluded_by_authors"]),
        copies=copy_text,
        sweep_lengths=" and ".join(f"{ms} ms" for ms in sorted(report["counts"]["task_sweep_ms"])),
        image_sizes=" and ".join(f"{size} px" for size in sorted(report["counts"]["task_image_sizes"])),
        jpeg=settings["jpeg_quality"],
        file_table=file_table,
        sweep_table=sweep_table,
        selection_table=selection_table,
        split_table=split_table,
        column_table=markdown_table(["column", "meaning"], [list(row) for row in COLUMN_DOCS]),
        baselines=baselines_markdown(baselines),
        tasks=f"{tasks:,}",
        pixel_solved=f"{sum(v['pixel_solved'] for v in report['splits'].values()):,}",
        neurons=f"{sum(v['neurons'] for v in report['splits'].values()):,}",
        seed=settings["seed"],
    )


def baselines_markdown(baselines: dict | None) -> str:
    if baselines is None:
        return (
            "Not yet measured: run `scripts/patchseq-spike-times/baselines.py` and rebuild the card with `--card-only`."
        )
    return baselines["markdown"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="~/patchseq-spike-times", help="Source cache, stage and output root.")
    parser.add_argument("--limit", type=int, help="Smoke test: stage only the first N files of each recording year.")
    parser.add_argument("--downloads", type=int, default=4, help="Files downloaded and judged at a time.")
    parser.add_argument("--workers", type=int, default=2, help="Rendering processes.")
    parser.add_argument("--assemble-only", action="store_true", help="Rebuild the dataset from the stage (no network).")
    parser.add_argument("--out", help="Output directory (default <work-dir>/dataset or dataset-partial).")
    parser.add_argument("--card-only", action="store_true", help="Re-render the dataset card from an existing build.")
    parser.add_argument(
        "--baselines", help="baselines.json from scripts/patchseq-spike-times/baselines.py, for the card."
    )
    args = parser.parse_args()
    work = Path(args.work_dir).expanduser()
    partial = bool(args.limit)
    out = Path(args.out).expanduser() if args.out else work / ("dataset-partial" if partial else "dataset")
    if args.card_only:
        report = json.loads((out / "build_report.json").read_text())
        baselines = json.loads(Path(args.baselines).read_text()) if args.baselines else None
        (out / "README.md").write_text(dataset_card(report, baselines))
        return
    assets = load_assets(work)
    load_table(work)
    if partial:
        by_year: dict[str, list[dict]] = defaultdict(list)
        for asset in assets:
            by_year[asset["date"][:4]].append(asset)
        assets = [a for year in sorted(by_year) for a in by_year[year][: args.limit]]
    if args.assemble_only:
        stage = work / "stage" / "files"
        if json.loads((work / "stage" / "settings.json").read_text()) != stage_settings():
            raise SystemExit("the stage was built with different settings")
        entries = {a["cell_id"]: json.loads((stage / f"{a['cell_id']}.json").read_text()) for a in assets}
    else:
        entries = stage_files(work, assets, args.downloads)
    assemble(work, out, assets, entries, partial, args.workers)


if __name__ == "__main__":
    sys.exit(main())
