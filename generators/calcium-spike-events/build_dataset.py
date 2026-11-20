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
"""Build the ``calcium-spike-events`` dataset from DANDI 000168 (GENIE project, Janelia; CC BY 4.0).

Source: simultaneous loose-seal cell-attached recordings and two-photon imaging of mouse V1 layer 2/3 neurons that
express jGCaMP8f, jGCaMP8m, jGCaMP8s, jGCaMP7f or XCaMP-Gf, during drifting-grating stimulation. DANDI dandiset 000168
(draft; https://dandiarchive.org/dandiset/000168), 170 NWB files, one patched neuron per file, each with 1 to 12 movies
of about 160 s at 120 or 122 Hz. Zhang et al., "Fast and sensitive GCaMP calcium indicators for imaging neural
populations", Nature 615, 884-891 (2023), https://doi.org/10.1038/s41586-023-05828-9.

One task is one 30 s window of one movie: the fluorescence trace of the patched neuron's ROI and its neuropil, as a
CSV file. The key is the onset of every spike event, from the spikes the cell-attached electrode recorded
(``analysis/responses/ap_time``); spikes closer than 100 ms to the previous spike join its event. No human labelled
anything and no step uses a model.

1. List the dandiset's assets (DANDI API; the listing is pinned by SHA-256) and check each S3 blob's ETag.
2. For each file, read by HTTP range requests only what the task needs: the spike times and SNRs, the trial table,
   and per movie the frame timestamps, the ROI and neuropil traces of the ROI flagged ``recorded_with_ephys`` and the
   raw 50 kHz electrophysiology, which is band-passed to audit the key and never stored. The NWB files (0.9 to 23 GB,
   mostly raw movie) are never downloaded whole. Finished files are staged under ``<work-dir>/stage``, so an
   interrupted build resumes.
3. Cut every movie into 30 s windows, apply the key and trace rules, the per-cell SNR gate and the guessable-case
   filter, flag the windows three cheap scripts solve, split the animals into train, validation and test and write the
   dataset.

    uv run generators/calcium-spike-events/build_dataset.py --work-dir ~/calcium-spike-events

Output (``<work-dir>/dataset``): ``tasks/{train,validation,test}-*.parquet``, a dataset card and ``build_report.json``.
``--limit N`` stages only the first N files of each indicator and writes ``dataset-partial``, flagged ``partial``.
``--assemble-only`` rebuilds the dataset from the stage without network access; ``--out`` writes it elsewhere.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import random
import re
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from string import Template

import h5py
import numpy as np
import remfile
from scipy.ndimage import percentile_filter, uniform_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt

DANDISET = "000168"
VERSION = "draft"
DANDI_API = "https://api.dandiarchive.org/api"
ASSETS_URL = f"{DANDI_API}/dandisets/{DANDISET}/versions/{VERSION}/assets/"
BLOB_URL = "https://dandiarchive.s3.amazonaws.com/blobs/{a}/{b}/{blob}"
ASSET_COUNT = 170
ASSET_LIST_SHA256 = "ec687bee76e132b2013adca5731806834d37e686f32f791b9ca0f63b5540bf56"
"""SHA-256 of the sorted ``asset_id path size sha256`` lines of the draft listing read for this build. The dandiset has
no published version, so this pin is what makes a rebuild refuse a changed draft."""
USER_AGENT = "calcium-spike-events-build/1.0 (open-source dataset build)"
PATH = re.compile(
    r"^(?P<indicator>jGCaMP8[fms]|jGCaMP7f|XCaMPgf)/(?P=indicator)_ANM(?P<animal>\d+)_cell(?P<cell>\d+)\.nwb$"
)

STAGE_VERSION = 1
"""Bump when staged per-file results change in a way the constants in ``stage_settings`` do not capture."""
EPHYS_BAND_HZ = (300.0, 5000.0)
EPHYS_PEAK_MAD = 6.0
"""The ephys audit band-passes the raw recording (3rd-order Butterworth, zero phase) and stages every peak of its
absolute value above this many MADs (at least 2 ms apart), so window rules can be set without re-reading the ephys."""
FLAT_RUN_S = 0.001
"""Raw ephys stretches this long or longer with identical consecutive samples (or NaN) are staged as gaps."""

WINDOW_S = 30.0
PLACEMENT_STEP_S = 0.5
"""Windows may start on a grid of this step (see ``Movie.placed``)."""
GUARD_S = 1.0
"""No spike may lie this long before a window, so no event is half visible at its start. Windows tile each movie from
``GUARD_S`` after its first frame, so this guard second is always recorded."""
EVENT_GAP_S = 0.1
"""A spike closer than this to the previous spike belongs to that spike's event; the event time is its first spike."""
MIN_EVENTS, MAX_EVENTS = 2, 30
EDGE_S = 0.1
"""No event may start within this of either window edge: an event in the first 100 ms has no visible baseline before
it and one in the last 100 ms shows fewer than 13 frames of response."""
FLAT_FRAMES = 3
"""A window is dropped if F or neuropil holds this many identical consecutive values (saturation or dropout)."""
AUDIT_MIN_MAD = 10.0
AUDIT_FRACTION = 0.5
"""Key audit on the band-passed ephys. In each movie the threshold is the larger of ``AUDIT_MIN_MAD`` MADs and
``AUDIT_FRACTION`` of the median annotated spike's height. Unannotated peaks above it (more than ``AUDIT_MATCH_S``
from any annotated spike) may be missed spikes; annotated spikes below it may be false ones. A window is kept only if
its key still passes the scorer when every such peak is added, and again when every such spike is removed, and
neither change puts a spike in the guard second."""
AUDIT_MATCH_S = 0.003

NEUROPIL_R = 0.7
BASELINE_S = 15.0
BASELINE_PCT = 10
"""dF/F as the cheap scripts and the SNR measure compute it: ``Fc = f - 0.7 * neuropil``, ``F0`` = running 10th
percentile of ``Fc`` over 15 s, ``dF/F = (Fc - F0) / |F0|``."""
ISOLATION_S = 0.5
MIN_ISOLATED = 5
"""Per-cell SNR uses spikes with no other spike within ``ISOLATION_S`` before or after; a cell needs this many."""
SNR_PRE_S = 0.25
SNR_PEAK_S = 0.3
SNR_QUIET_S = 1.0
"""SNR: in each movie the trace ``Fc - F0`` is divided by its noise SD (1.4826 MAD over frames more than
``SNR_QUIET_S`` from any spike). Segments around isolated spikes, minus their mean over the ``SNR_PRE_S`` before the
spike frame, are averaged over all of the cell's movies; the SNR is the peak of that mean response from one frame
before the spike frame to ``SNR_PEAK_S`` after it."""
SNR_THRESHOLDS = (2.0, 3.0, 4.0)
SNR_GATE = 3.0
SNR_FALLBACK = 2.0
MIN_GATED_WINDOWS = 300
"""Cells at or above ``SNR_GATE`` are kept unless that leaves fewer than ``MIN_GATED_WINDOWS``; then ``SNR_FALLBACK``."""

TOLERANCE_S = 0.05
ROUNDING_S = 1e-6
"""The scorer's window (``scoring.TOLERANCE_S``) and float slack; guesses and scripts are judged by the same rule."""
QUANTILES = (10, 30, 50, 70, 90)
"""Pass@5 variants of the blind policies take these percentiles of what they learn; the median is the pass@1 guess."""
STIMULUS_ON_S = 2.0

SCRIPT_THRESHOLDS = tuple(round(x, 2) for x in np.arange(1.5, 12.01, 0.25))
SCRIPT_SMOOTH = (1, 3, 5)
SCRIPT_LAGS = tuple(range(-2, 4))
"""Grid the cheap scripts are tuned over on train animals: threshold in noise SDs, boxcar width in frames, and the
number of frames subtracted from each detection to give the onset."""
MATCH_BASELINE = 3
"""Frames before each position whose mean the matched filter subtracts, so a spike on a decaying tail still scores."""

SEED = "calcium-spike-events-v1"
SPLIT_SHARES = {"test": 0.2, "validation": 0.1}
SPLITS = ("train", "validation", "test")
CONFIG = "tasks"
TASK_FILE = "trace.csv"
QUESTION = (
    "The file trace.csv holds a 30 s two-photon calcium imaging recording of one neuron in layer 2/3 of mouse visual "
    "cortex that expresses a GCaMP-family indicator, at about 120 frames per second. Its columns are time_s (seconds "
    "from the start of the recording), f (raw fluorescence of the neuron's region of interest) and neuropil "
    "(fluorescence of the surrounding neuropil). List the onset time of every spike event: spikes closer than 100 ms "
    "to the previous spike belong to the same event, and an event's time is its first spike.\n\n"
    'End your reply with a line of the form "Answer: [t1, t2, ...]" giving the event times in seconds on the '
    "time_s axis."
)


# --------------------------------------------------------------------------------------
# Network and source listing
# --------------------------------------------------------------------------------------
def request(url: str, headers: dict | None = None, method: str = "GET") -> urllib.request.Request:
    return urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})}, method=method)


def http(url: str, headers: dict | None = None, method: str = "GET", retries: int = 6) -> tuple[bytes, dict]:
    """GET or HEAD with exponential backoff on network errors and 429/5xx answers; returns the body and headers."""
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request(url, headers, method), timeout=300) as response:
                return response.read(), dict(response.headers)
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == retries - 1:
                raise
        except OSError:
            if attempt == retries - 1:
                raise
        time.sleep(2**attempt)
    raise AssertionError("unreachable")


def blob_url(blob: str) -> str:
    return BLOB_URL.format(a=blob[:3], b=blob[3:6], blob=blob)


def listing_digest(assets: list[dict]) -> str:
    lines = sorted(f"{a['asset_id']} {a['path']} {a['size']} {a['sha256']}" for a in assets)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def load_assets(work: Path) -> list[dict]:
    """Every asset of the draft, sorted by path, with the indicator, animal and cell parsed from the path."""
    cache = work / "source" / "assets.json"
    if not cache.exists():
        url, raw = f"{ASSETS_URL}?page_size=200&order=path&metadata=1", []
        while url:
            page = json.loads(http(url)[0])
            raw += page["results"]
            url = page["next"]
        assets = [
            {
                "asset_id": a["asset_id"],
                "path": a["path"],
                "size": a["size"],
                "blob": a["blob"],
                "modified": a["modified"],
                "sha256": a["metadata"]["digest"]["dandi:sha2-256"],
                "etag": a["metadata"]["digest"]["dandi:dandi-etag"],
                "subject": a["metadata"]["wasAttributedTo"][0]["identifier"],
            }
            for a in raw
        ]
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(assets, indent=1))
    assets = json.loads(cache.read_text())
    assert len(assets) == ASSET_COUNT, f"expected {ASSET_COUNT} assets, the listing has {len(assets)}"
    digest = listing_digest(assets)
    assert digest == ASSET_LIST_SHA256, f"the draft listing changed: SHA-256 {digest}, pinned {ASSET_LIST_SHA256}"
    for asset in assets:
        found = PATH.match(asset["path"])
        assert found, f"unexpected asset path {asset['path']}"
        assert found["animal"] == asset["subject"], f"{asset['path']}: path and DANDI subject disagree"
        asset["indicator"] = found["indicator"]
        asset["animal"] = f"ANM{found['animal']}"
        asset["cell"] = f"{found['indicator']}_ANM{found['animal']}_cell{found['cell']}"
    assets.sort(key=lambda a: a["path"])
    return assets


# --------------------------------------------------------------------------------------
# Stage: one NWB file read by range requests
# --------------------------------------------------------------------------------------
def text(value) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def read_contiguous(url: str, dataset: h5py.Dataset) -> np.ndarray:
    """A whole contiguous, uncompressed dataset in one range request (h5py through remfile is slower for 65 MB)."""
    assert dataset.chunks is None and dataset.compression is None, f"{dataset.name} is chunked or compressed"
    offset, size = dataset.id.get_offset(), dataset.id.get_storage_size()
    body, _ = http(url, {"Range": f"bytes={offset}-{offset + size - 1}"})
    assert len(body) == size, f"{dataset.name}: got {len(body)} of {size} bytes"
    return np.frombuffer(body, dtype=dataset.dtype).reshape(dataset.shape)


def flat_runs(x: np.ndarray, rate: float) -> list[list[float]]:
    """``[start, stop]`` in seconds from the series start of every NaN run or run of identical samples of at least
    ``FLAT_RUN_S``."""
    bad = np.isnan(x)
    bad[1:] |= x[1:] == x[:-1]
    edges = np.flatnonzero(np.diff(np.concatenate([[0], bad.astype(np.int8), [0]])))
    runs = edges.reshape(-1, 2)
    return [[s / rate, e / rate] for s, e in runs if e - s >= FLAT_RUN_S * rate]


def ephys_audit(x: np.ndarray, rate: float, start: float, ap: np.ndarray) -> dict:
    """Band-passed peaks of the raw loose-seal recording, for checking that the annotated spike list is complete."""
    sos = butter(3, EPHYS_BAND_HZ, btype="band", fs=rate, output="sos")
    y = np.abs(sosfiltfilt(sos, np.nan_to_num(x)))
    mad = float(np.median(y) / 0.6745)
    peaks, props = find_peaks(y, height=EPHYS_PEAK_MAD * mad, distance=int(0.002 * rate))
    inside = ap[(ap >= start) & (ap < start + len(x) / rate)]
    at = np.clip(np.round((inside - start) * rate).astype(int), 0, len(y) - 1)
    half = int(0.001 * rate)
    ap_height = [float(y[max(0, i - half) : i + half + 1].max() / mad) for i in at]
    return {
        "mad": mad,
        "peak_s": (start + peaks / rate).tolist(),
        "peak_mad": (props["peak_heights"] / mad).tolist(),
        "ap_s": inside.tolist(),
        "ap_mad": ap_height,
        "gaps_s": [[start + a, start + b] for a, b in flat_runs(x, rate)],
    }


def stage_file(work: Path, asset: dict) -> dict:
    """Read one file's spikes, trials, traces and ephys audit into ``stage/files/<cell>.{npz,json}``."""
    url = blob_url(asset["blob"])
    _, headers = http(url, method="HEAD")
    assert headers["ETag"].strip('"') == asset["etag"], f"{asset['path']}: S3 ETag differs from the DANDI record"
    arrays, movies = {}, []
    with h5py.File(remfile.File(url), "r") as f:
        ap = f["analysis/responses/ap_time"][:]
        arrays["ap_time"], arrays["ap_snr"] = ap, f["analysis/responses/ap_snr"][:]
        trials = f["intervals/trials"]
        for name in ("start_time", "stop_time", "movie_number"):
            arrays[f"trial_{name}"] = trials[name][:]
        numbers = sorted(int(k.rsplit(" ", 1)[1]) for k in f["acquisition"] if k.startswith("loose seal recording"))
        for m in numbers:
            ophys = f[f"processing/ophys of movie {m}"]
            segmentation = ophys["ImageSegmentation/MovieSegmentation"]
            flagged = np.flatnonzero(segmentation["recorded_with_ephys"][:])
            assert len(flagged) == 1, f"{asset['path']} movie {m}: {len(flagged)} ROIs flagged recorded_with_ephys"
            roi, n_rois = int(flagged[0]), len(segmentation["id"])
            series = {}
            for key, name in (("f", "RoiResponseSeries"), ("neuropil", "NeuropilResponseSeries")):
                data = ophys[f"Fluorescence/{name}/data"]
                stamps = ophys[f"Fluorescence/{name}/timestamps"][:]
                # A movie with a single ROI stores its trace as a vector.
                expected = (len(stamps),) if n_rois == 1 else (n_rois, len(stamps))
                assert data.shape == expected, f"{asset['path']} movie {m}: {name} shape {data.shape}, {n_rois} ROIs"
                series[key], series[f"{key}_t"] = (data[:] if n_rois == 1 else data[roi, :]), stamps
            assert np.array_equal(series["f_t"], series["neuropil_t"]), f"{asset['path']} movie {m}: clocks differ"
            ephys = f[f"acquisition/loose seal recording for movie {m}"]
            rate = float(ephys["starting_time"].attrs["rate"])
            start = float(ephys["starting_time"][()])
            raw = read_contiguous(url, ephys["data"])
            arrays[f"m{m}_t"], arrays[f"m{m}_f"], arrays[f"m{m}_neuropil"] = (
                series["f_t"],
                series["f"],
                series["neuropil"],
            )
            movies.append(
                {
                    "movie": m,
                    "roi": roi,
                    "n_rois": n_rois,
                    "indicator": text(ophys["ImageSegmentation/MovieSegmentation/imaging_plane/indicator"][()]),
                    "imaging_rate_hz": float(
                        ophys["ImageSegmentation/MovieSegmentation/imaging_plane/imaging_rate"][()]
                    ),
                    "ephys_start_s": start,
                    "ephys_rate_hz": rate,
                    "ephys_samples": int(raw.shape[0]),
                    "ephys_unit": text(ephys["data"].attrs["unit"]),
                    "audit": ephys_audit(raw, rate, start, ap),
                }
            )
            del raw
        meta = {
            "session_id": text(f["general/session_id"][()]),
            "subject_id": text(f["general/subject/subject_id"][()]),
            "related_publications": [text(p) for p in f["general/related_publications"][:]],
        }
    entry = {
        "cell": asset["cell"],
        "asset_id": asset["asset_id"],
        "path": asset["path"],
        "indicator": asset["indicator"],
        "animal": asset["animal"],
        **meta,
        "movies": movies,
    }
    out = work / "stage" / "files"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{asset['cell']}.tmp.npz", **arrays)
    (out / f"{asset['cell']}.tmp.npz").replace(out / f"{asset['cell']}.npz")
    (out / f"{asset['cell']}.tmp").write_text(json.dumps(entry))
    (out / f"{asset['cell']}.tmp").replace(out / f"{asset['cell']}.json")
    return entry


def stage_settings() -> dict:
    """Constants that shape staged results. A stage built with other values must not be mixed with this code."""
    return {
        "stage_version": STAGE_VERSION,
        "dandiset": DANDISET,
        "asset_list_sha256": ASSET_LIST_SHA256,
        "ephys_band_hz": list(EPHYS_BAND_HZ),
        "ephys_peak_mad": EPHYS_PEAK_MAD,
        "flat_run_s": FLAT_RUN_S,
    }


def stage_files(work: Path, assets: list[dict], workers: int) -> None:
    """Stage every asset, ``workers`` files at a time (each file's ephys is one request, so at most that many)."""
    stage = work / "stage"
    stage.mkdir(parents=True, exist_ok=True)
    marker = stage / "settings.json"
    if marker.exists() and json.loads(marker.read_text()) != stage_settings():
        raise SystemExit(f"{stage} holds files staged with different settings; delete it or use another --work-dir")
    marker.write_text(json.dumps(stage_settings(), indent=1, sort_keys=True))
    pending = [a for a in assets if not (stage / "files" / f"{a['cell']}.json").exists()]
    print(f"files={len(assets)} pending={len(pending)}", flush=True)
    started = time.time()
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(stage_file, work, asset): asset for asset in pending}
        try:
            for done, future in enumerate(as_completed(futures), 1):
                future.result()
                if done % 10 == 0 or done == len(futures):
                    rate = done / (time.time() - started)
                    print(f"staged {done}/{len(futures)} eta={(len(futures) - done) / rate / 60:.1f}min", flush=True)
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise


def load_stage(work: Path, assets: list[dict]) -> list[dict]:
    """Staged entries with their arrays, in asset order."""
    cells = []
    for asset in assets:
        base = work / "stage" / "files" / asset["cell"]
        entry = json.loads(base.with_suffix(".json").read_text())
        with np.load(base.with_suffix(".npz")) as z:
            entry["arrays"] = {k: z[k] for k in z.files}
        cells.append(entry)
    return cells


# --------------------------------------------------------------------------------------
# Events, matching and windows
# --------------------------------------------------------------------------------------
def events_of(spikes: np.ndarray) -> np.ndarray:
    """Event onsets: a spike starts a new event unless it is closer than ``EVENT_GAP_S`` to the previous spike."""
    spikes = np.sort(np.asarray(spikes, dtype=float))
    if len(spikes) == 0:
        return spikes
    starts = np.concatenate([[True], np.diff(spikes) >= EVENT_GAP_S])
    return spikes[starts]


def matched(predicted, key, tolerance: float = TOLERANCE_S + ROUNDING_S) -> int:
    """Largest one-to-one matching with every pair within ``tolerance`` (greedy over sorted lists is optimal on a line)."""
    p, k = np.sort(np.asarray(predicted, dtype=float)), np.sort(np.asarray(key, dtype=float))
    i = j = pairs = 0
    while i < len(p) and j < len(k):
        if abs(p[i] - k[j]) <= tolerance:
            pairs, i, j = pairs + 1, i + 1, j + 1
        elif p[i] < k[j]:
            i += 1
        else:
            j += 1
    return pairs


def passes(predicted, key) -> bool:
    """The scorer's rule: every key event matched within 50 ms, none missing and none extra."""
    return len(predicted) == len(key) and matched(predicted, key) == len(key)


def audit_spikes(movie: dict) -> tuple[np.ndarray, np.ndarray]:
    """The movie's spike list with the audit's doubtful peaks added, and with its doubtful spikes removed."""
    audit = movie["audit"]
    ap, ap_mad = np.array(audit["ap_s"]), np.array(audit["ap_mad"])
    peaks, peak_mad = np.array(audit["peak_s"]), np.array(audit["peak_mad"])
    threshold = max(AUDIT_MIN_MAD, AUDIT_FRACTION * float(np.median(ap_mad))) if len(ap) else AUDIT_MIN_MAD
    if len(ap):
        gap = np.abs(peaks[:, None] - ap[None, :]).min(axis=1) if len(peaks) else np.zeros(0)
        missed = peaks[(gap > AUDIT_MATCH_S) & (peak_mad >= threshold)]
    else:
        missed = peaks[peak_mad >= threshold]
    return np.sort(np.concatenate([ap, missed])), ap[ap_mad >= threshold]


def longest_flat(x: np.ndarray) -> int:
    """Longest run of identical consecutive values."""
    same = np.concatenate([[0], (np.diff(x) == 0).astype(np.int8), [0]])
    edges = np.flatnonzero(np.diff(same))
    return int((edges[1::2] - edges[::2]).max() + 1) if len(edges) else 1


RULES = ("ephys_coverage", "trace_flat_or_nan", "event_count", "guard_spike", "edge_event", "key_audit")


class Movie:
    """One movie of one cell, with what the window rules need precomputed."""

    def __init__(self, cell: dict, movie: dict):
        arrays = cell["arrays"]
        m = movie["movie"]
        self.cell, self.number = cell, m
        self.t, self.f, self.neuropil = arrays[f"m{m}_t"], arrays[f"m{m}_f"], arrays[f"m{m}_neuropil"]
        self.frame_s = float(np.median(np.diff(self.t)))
        self.ap = np.sort(arrays["ap_time"])
        self.ephys = (movie["ephys_start_s"], movie["ephys_start_s"] + movie["ephys_samples"] / movie["ephys_rate_hz"])
        self.gaps = movie["audit"]["gaps_s"]
        self.variants = audit_spikes(movie)

    def starts(self, step: float) -> list[int]:
        """First frames of the windows that start ``GUARD_S`` after the first frame plus a multiple of ``step``."""
        out, k = [], 0
        while True:
            first = int(np.searchsorted(self.t, self.t[0] + GUARD_S + k * step))
            if first >= len(self.t) or self.t[-1] + self.frame_s < self.t[first] + WINDOW_S:
                return out
            out.append(first)
            k += 1

    def window(self, first: int) -> dict:
        w0 = float(self.t[first])
        last = int(np.searchsorted(self.t, w0 + WINDOW_S))
        spikes = self.ap[(self.ap >= w0) & (self.ap < w0 + WINDOW_S)] - w0
        return {
            "cell": self.cell["cell"],
            "movie": self.number,
            "first": first,
            "last": last,
            "start_s": w0,
            "frame_s": self.frame_s,
            "spikes": spikes,
        }

    def rule(self, w: dict) -> str | None:
        """The first rule the window breaks, or None. Rules run in ``RULES`` order."""
        w0, w1 = w["start_s"], w["start_s"] + WINDOW_S
        if self.ephys[0] > w0 - GUARD_S or self.ephys[1] < w1 or any(a < w1 and b > w0 - GUARD_S for a, b in self.gaps):
            return "ephys_coverage"
        for x in (self.f[w["first"] : w["last"]], self.neuropil[w["first"] : w["last"]]):
            if not np.all(np.isfinite(x)) or longest_flat(x) >= FLAT_FRAMES:
                return "trace_flat_or_nan"
        events = events_of(w["spikes"])
        if not MIN_EVENTS <= len(events) <= MAX_EVENTS:
            return "event_count"
        if np.any((self.ap >= w0 - GUARD_S) & (self.ap < w0)):
            return "guard_spike"
        if events[0] < EDGE_S or events[-1] > WINDOW_S - EDGE_S:
            return "edge_event"
        for spikes in self.variants:
            inside = spikes[(spikes >= w0) & (spikes < w1)] - w0
            if np.any((spikes >= w0 - GUARD_S) & (spikes < w0)) or not passes(events, events_of(inside)):
                return "key_audit"
        return None

    def placed(self) -> list[dict]:
        """Greedy placement on the ``PLACEMENT_STEP_S`` grid: the earliest valid window, then the earliest valid one
        starting at or after its end, and so on. For windows of one length this places as many as possible."""
        out, free_from = [], -np.inf
        for first in self.starts(PLACEMENT_STEP_S):
            if self.t[first] < free_from:
                continue
            w = self.window(first)
            if self.rule(w) is None:
                w["window"] = len(out)
                out.append(w)
                free_from = w["start_s"] + WINDOW_S
        return out


# --------------------------------------------------------------------------------------
# Per-cell SNR and onset lag
# --------------------------------------------------------------------------------------
def detrended(f: np.ndarray, neuropil: np.ndarray, frame_s: float) -> tuple[np.ndarray, np.ndarray]:
    """``Fc - F0`` and ``F0``, with ``Fc = f - NEUROPIL_R * neuropil`` and ``F0`` its running percentile."""
    fc = f.astype(float) - NEUROPIL_R * neuropil.astype(float)
    f0 = percentile_filter(fc, BASELINE_PCT, size=int(round(BASELINE_S / frame_s)), mode="nearest")
    return fc - f0, f0


def robust_sd(x: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def cell_response(cell: dict) -> dict:
    """Mean noise-normalised response to isolated spikes over all movies, its SNR and its half-rise lag."""
    arrays, ap = cell["arrays"], np.sort(cell["arrays"]["ap_time"])
    segments, frame_list = [], []
    for movie in cell["movies"]:
        m = movie["movie"]
        t = arrays[f"m{m}_t"]
        frame_s = float(np.median(np.diff(t)))
        x, _ = detrended(arrays[f"m{m}_f"], arrays[f"m{m}_neuropil"], frame_s)
        inside = ap[(ap >= t[0]) & (ap <= t[-1])]
        nearest = np.abs(t[:, None] - inside[None, :]).min(axis=1) if len(inside) else np.full(len(t), np.inf)
        quiet = x[nearest > SNR_QUIET_S]
        if len(quiet) < 100:
            continue
        z = x / robust_sd(quiet)
        pre, post = int(round(SNR_PRE_S / frame_s)), int(round(SNR_PEAK_S / frame_s))
        for i, spike in enumerate(ap):
            before = ap[i - 1] if i else -np.inf
            after = ap[i + 1] if i + 1 < len(ap) else np.inf
            if spike - before <= ISOLATION_S or after - spike <= ISOLATION_S:
                continue
            frame = int(np.searchsorted(t, spike))
            if t[0] <= spike and frame - pre - 1 >= 0 and frame + post < len(t):
                seg = z[frame - pre - 1 : frame + post + 1]
                segments.append(seg - seg[:pre].mean())
                frame_list.append(frame_s)
    if len(segments) < MIN_ISOLATED:
        return {"n_isolated": len(segments), "snr": None, "half_rise_s": None}
    lengths = Counter(len(s) for s in segments)
    length = lengths.most_common(1)[0][0]
    mean = np.mean([s for s in segments if len(s) == length], axis=0)
    pre = length - 2 - int(round(SNR_PEAK_S / np.median(frame_list)))
    response = mean[pre:]  # from one frame before the spike frame
    peak = float(response.max())
    frame_s = float(np.median(frame_list))
    # Half-rise lag: where the mean response first reaches half its peak, linearly interpolated, relative to the
    # spike frame's timestamp minus half a frame (the spike falls on average half a frame before that timestamp).
    above = int(np.argmax(response >= 0.5 * peak))
    if above == 0:
        crossing = 0.0
    else:
        lo, hi = response[above - 1], response[above]
        crossing = above - 1 + (0.5 * peak - lo) / (hi - lo)
    half_rise = (crossing - 1) * frame_s + 0.5 * frame_s
    return {
        "n_isolated": len(segments),
        "snr": round(peak, 4),
        "half_rise_s": round(float(half_rise), 4),
        "response": (response / peak).tolist(),
    }


# --------------------------------------------------------------------------------------
# Blind policies: a window is dropped if any of them passes it
# --------------------------------------------------------------------------------------
def stimulus_onsets(cell: dict, window: dict) -> np.ndarray:
    """Grating onsets inside the window, relative to its start (never shown to the agent)."""
    arrays = cell["arrays"]
    starts = arrays["trial_start_time"][arrays["trial_movie_number"] == window["movie"]]
    w0 = window["start_s"]
    return np.sort(starts[(starts >= w0) & (starts < w0 + WINDOW_S)] - w0)


def latencies(window: dict) -> list[float]:
    """Delay from the latest grating onset to each event that falls while that grating is on."""
    out = []
    for event in window["events"]:
        before = window["onsets"][window["onsets"] <= event]
        if len(before) and event - before[-1] < STIMULUS_ON_S:
            out.append(float(event - before[-1]))
    return out


def even_train(n: int) -> np.ndarray:
    return (np.arange(n) + 0.5) * WINDOW_S / n


def priors(population: list[dict]) -> dict:
    """What the blind policies learn from a set of windows: counts, latencies and trains by count."""
    counts = [len(w["events"]) for w in population]
    lat = [x for w in population for x in latencies(w)]
    by_count = defaultdict(list)
    for w in population:
        by_count[len(w["events"])].append(np.sort(w["events"]))
    return {
        "median_count": int(np.median(counts)),
        "latency_s": [float(np.percentile(lat, q)) for q in QUANTILES] if lat else [],
        "trains": {n: np.percentile(np.stack(v), QUANTILES, axis=0) for n, v in by_count.items()},
    }


def blind_guesses(window: dict, prior: dict) -> dict[str, list[np.ndarray]]:
    """Each policy's five guesses for one window; index ``QUANTILES.index(50)`` is its pass@1 guess."""
    n0 = prior["median_count"]
    guesses = {
        "even_median_count": [even_train(max(1, n0 + d)) for d in (-2, -1, 0, 1, 2)],  # median count in the middle
        "stimulus_onsets": [window["onsets"]] * len(QUANTILES),
        "onsets_plus_latency": [window["onsets"] + lat for lat in prior["latency_s"]],
        "median_train_same_count": list(prior["trains"].get(len(window["events"]), [])),
    }
    return guesses


PASS1_INDEX = QUANTILES.index(50)


def blind_results(windows: list[dict]) -> None:
    """Annotate every window with which blind policies pass it at pass@1 and pass@5, learning on other animals."""
    by_animal = defaultdict(list)
    for w in windows:
        by_animal[w["animal"]].append(w)
    for animal, own in by_animal.items():
        prior = priors([w for w in windows if w["animal"] != animal])
        for w in own:
            w["blind"] = {}
            for name, guesses in blind_guesses(w, prior).items():
                hits = [passes(g, w["events"]) for g in guesses]
                w["blind"][name] = {"pass1": bool(hits[PASS1_INDEX]) if hits else False, "pass5": any(hits)}


# --------------------------------------------------------------------------------------
# Cheap scripts: flags, tuned on train animals
# --------------------------------------------------------------------------------------
def script_trace(t: np.ndarray, f: np.ndarray, neuropil: np.ndarray) -> np.ndarray:
    """dF/F of the file's columns in units of its frame-to-frame noise SD, as a short script would compute it."""
    frame_s = float(np.median(np.diff(t)))
    x, f0 = detrended(f, neuropil, frame_s)
    dff = x / np.abs(f0)
    return dff / (robust_sd(np.diff(dff)) / np.sqrt(2))


def threshold_detect(z: np.ndarray, frame_s: float, smooth: int, threshold: float) -> np.ndarray:
    """Frames where the smoothed trace rises through ``threshold``; a rise within 100 ms of the previous one merges."""
    s = uniform_filter1d(z, smooth)
    up = np.flatnonzero((s[1:] >= threshold) & (s[:-1] < threshold)) + 1
    keep, last = [], -np.inf
    for i in up:
        if (i - last) * frame_s >= EVENT_GAP_S:
            keep.append(i)
        last = i
    return np.array(keep, dtype=int)


def derivative_detect(z: np.ndarray, frame_s: float, smooth: int, threshold: float) -> np.ndarray:
    """Peaks of the first difference of the smoothed trace (in its own noise SDs) above ``threshold``, 100 ms apart."""
    d = np.diff(uniform_filter1d(z, smooth))
    d = d / robust_sd(d)
    peaks, _ = find_peaks(d, height=threshold, distance=max(1, int(round(EVENT_GAP_S / frame_s))))
    return peaks + 1


def matched_detect(z: np.ndarray, frame_s: float, kernel: np.ndarray, threshold: float) -> np.ndarray:
    """Peaks above ``threshold`` (in the output's noise SDs) of the template match against the learned kernel,
    referenced to the mean of the ``MATCH_BASELINE`` frames before each position, at least 100 ms apart.

    The kernel starts one frame before the spike frame, so output index i points at spike frame i + 1."""
    k = kernel / np.linalg.norm(kernel)
    c = np.correlate(z, k, mode="full")[len(k) - 1 :]
    sums = np.concatenate([[0.0], np.cumsum(z)])
    i = np.arange(len(z))
    lo = np.maximum(i - MATCH_BASELINE, 0)
    pre = np.where(i > 0, (sums[i] - sums[lo]) / np.maximum(i - lo, 1), z[0])
    c = c - pre * k.sum()
    c = c / robust_sd(c)
    peaks, _ = find_peaks(c, height=threshold, distance=max(1, int(round(EVENT_GAP_S / frame_s))))
    return peaks + 1


SCRIPTS = ("threshold", "derivative", "matched_filter")


def detections(script: str, z: np.ndarray, frame_s: float, smooth: int, threshold: float, kernel) -> np.ndarray:
    if script == "threshold":
        return threshold_detect(z, frame_s, smooth, threshold)
    if script == "derivative":
        return derivative_detect(z, frame_s, smooth, threshold)
    return matched_detect(z, frame_s, kernel, threshold)


def script_times(t: np.ndarray, frames: np.ndarray, lag: int) -> np.ndarray:
    return t[np.clip(frames - lag, 0, len(t) - 1)]


def learned_kernel(responses: list[list[float]]) -> np.ndarray:
    """Mean of the train cells' peak-normalised isolated-spike responses, cut to the shortest."""
    n = min(len(r) for r in responses)
    return np.mean([r[:n] for r in responses], axis=0)


def tune_script(script: str, windows: list[dict], kernel: np.ndarray) -> dict:
    """The (smooth, threshold, lag) on the grid that passes most of ``windows``; ties go to the first in grid order."""
    smooths = (1,) if script == "matched_filter" else SCRIPT_SMOOTH
    best = None
    for smooth in smooths:
        for threshold in SCRIPT_THRESHOLDS:
            found = [detections(script, w["z"], w["frame_s"], smooth, threshold, kernel) for w in windows]
            for lag in SCRIPT_LAGS:
                hits = sum(passes(script_times(w["t"], fr, lag), w["events"]) for w, fr in zip(windows, found))
                if best is None or hits > best["train_passes"]:
                    best = {"smooth": smooth, "threshold": threshold, "lag": lag, "train_passes": hits}
    best["train_windows"] = len(windows)
    return best


def script_solves(script: str, window: dict, params: dict, kernel: np.ndarray) -> bool:
    found = detections(script, window["z"], window["frame_s"], params["smooth"], params["threshold"], kernel)
    return passes(script_times(window["t"], found, params["lag"]), window["events"])


# --------------------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------------------
def trace_csv(t: np.ndarray, f: np.ndarray, neuropil: np.ndarray) -> bytes:
    """The task file: one header line, then one row per frame in time order."""
    lines = ["time_s,f,neuropil"] + [f"{a:.4f},{b:.4f},{c:.4f}" for a, b, c in zip(t, f, neuropil)]
    return ("\n".join(lines) + "\n").encode()


def parse_csv(data: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    table = np.loadtxt(io.BytesIO(data), delimiter=",", skiprows=1)
    return table[:, 0], table[:, 1], table[:, 2]


def candidate_windows(cells: list[dict]) -> tuple[list[dict], dict, dict]:
    """Windows that pass every window rule, the funnel and each cell's SNR record.

    The funnel counts, on the plain tiling of each movie into 30 s windows, the windows each rule removes first. The
    placed windows come from ``Movie.placed`` and are what the later steps use."""
    tiling: Counter = Counter()
    kept, snr = [], {}
    for cell in cells:
        snr[cell["cell"]] = cell_response(cell)
        for record in cell["movies"]:
            movie = Movie(cell, record)
            for first in movie.starts(WINDOW_S):
                tiling["windows"] += 1
                tiling[movie.rule(movie.window(first)) or "kept"] += 1
            for w in movie.placed():
                sl = slice(w["first"], w["last"])
                w.update(
                    animal=cell["animal"],
                    indicator=cell["indicator"],
                    asset_id=cell["asset_id"],
                    path=cell["path"],
                    events=events_of(w["spikes"]),
                    onsets=stimulus_onsets(cell, w),
                    csv=trace_csv(movie.t[sl] - w["start_s"], movie.f[sl], movie.neuropil[sl]),
                    n_frames=w["last"] - w["first"],
                )
                kept.append(w)
    return kept, {"tiling": dict(tiling), "placed": len(kept)}, snr


def snr_gate(windows: list[dict], snr: dict) -> tuple[float, dict]:
    """The SNR threshold used and the pool at every reported threshold."""

    def pool(threshold: float) -> dict:
        members = [w for w in windows if (snr[w["cell"]]["snr"] or -np.inf) >= threshold]
        return {
            "windows": len(members),
            "cells": len({w["cell"] for w in members}),
            "animals": len({w["animal"] for w in members}),
            "by_indicator": dict(sorted(Counter(w["indicator"] for w in members).items())),
        }

    table = {f"{t:g}": pool(t) for t in SNR_THRESHOLDS}
    gate = SNR_GATE if table[f"{SNR_GATE:g}"]["windows"] >= MIN_GATED_WINDOWS else SNR_FALLBACK
    return gate, table


def assign_splits(animals_by_indicator: dict[str, list[str]]) -> dict[str, str]:
    """Animals in a seeded order that interleaves the indicators: the first 20% go to test, the next 10% to
    validation, the rest to train, so each split holds animals of as many indicators as its size allows."""
    rng = random.Random(f"{SEED}:split")
    queues = {ind: sorted(animals) for ind, animals in sorted(animals_by_indicator.items())}
    for animals in queues.values():
        rng.shuffle(animals)
    order = []
    while any(queues.values()):
        for ind in sorted(queues):
            if queues[ind]:
                order.append(queues[ind].pop(0))
    n_test = round(SPLIT_SHARES["test"] * len(order))
    n_validation = round(SPLIT_SHARES["validation"] * len(order))
    return {
        a: "test" if k < n_test else "validation" if k < n_test + n_validation else "train" for k, a in enumerate(order)
    }


def task_id(source_id: str) -> str:
    return hashlib.sha1(f"{SEED}:{source_id}".encode()).hexdigest()[:12]


def select(cells: list[dict]) -> dict:
    """Every step from staged cells to task rows, with the counts removed at each step."""
    windows, funnel, snr = candidate_windows(cells)
    gate, snr_pool = snr_gate(windows, snr)
    gated = [w for w in windows if (snr[w["cell"]]["snr"] or -np.inf) >= gate]
    funnel["snr_gate"] = len(windows) - len(gated)
    blind_results(gated)
    blind_removed = {name: sum(w["blind"][name]["pass5"] for w in gated) for name in gated[0]["blind"]}
    tasks = [w for w in gated if not any(r["pass5"] for r in w["blind"].values())]
    funnel["guessable"] = len(gated) - len(tasks)
    animals = defaultdict(set)
    for w in tasks:
        animals[w["indicator"]].add(w["animal"])
    split_of = assign_splits({k: sorted(v) for k, v in animals.items()})
    for w in tasks:
        w["split"] = split_of[w["animal"]]
        w["t"], f, neuropil = parse_csv(w["csv"])
        w["z"] = script_trace(w["t"], f, neuropil)
    train_cells = sorted({w["cell"] for w in tasks if w["split"] == "train"})
    kernel = learned_kernel([snr[c]["response"] for c in train_cells])
    train = [w for w in tasks if w["split"] == "train"]
    tuned = {script: tune_script(script, train, kernel) for script in SCRIPTS}
    for w in tasks:
        w["solved"] = {script: script_solves(script, w, tuned[script], kernel) for script in SCRIPTS}
    return {
        "tasks": tasks,
        "funnel": funnel,
        "snr": snr,
        "snr_gate": gate,
        "snr_pool": snr_pool,
        "blind_removed_pass5": blind_removed,
        "blind_removed_pass1": {name: sum(w["blind"][name]["pass1"] for w in gated) for name in blind_removed},
        "gated_pool": len(gated),
        "split_of": split_of,
        "kernel": [round(float(x), 6) for x in kernel],
        "tuned": tuned,
    }


def task_row(w: dict, snr: dict) -> dict:
    source_id = f"{w['cell']}/movie{w['movie']}/window{w['window']}"
    events = [float(x) for x in w["events"]]
    return {
        "task_id": task_id(source_id),
        "source_id": source_id,
        "group_id": w["animal"],
        "case_id": w["cell"],
        "split": w["split"],
        "question": QUESTION,
        "answer": json.dumps([round(x, 3) for x in events]),
        "task_file": w["csv"],
        "task_file_name": TASK_FILE,
        "events_s": events,
        "n_events": len(events),
        "spikes_s": [float(x) for x in w["spikes"]],
        "n_spikes": len(w["spikes"]),
        "indicator": w["indicator"],
        "cell_snr": float(snr[w["cell"]]["snr"]),
        "frame_rate_hz": round(1.0 / w["frame_s"], 4),
        "n_frames": int(w["n_frames"]),
        "threshold_solved": w["solved"]["threshold"],
        "derivative_solved": w["solved"]["derivative"],
        "matched_filter_solved": w["solved"]["matched_filter"],
        "cheap_solved": any(w["solved"].values()),
        "dandi_asset_id": w["asset_id"],
        "dandi_path": w["path"],
        "movie": int(w["movie"]),
        "window_index": int(w["window"]),
        "window_start_s": float(w["start_s"]),
    }


# --------------------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------------------
def features():
    from datasets import Features, List, Value

    columns = {
        "task_id": Value("string"),
        "source_id": Value("string"),
        "group_id": Value("string"),
        "case_id": Value("string"),
        "rank": Value("int32"),
        "question": Value("string"),
        "answer": Value("string"),
        "task_file": Value("binary"),
        "task_file_name": Value("string"),
        "events_s": List(Value("float64")),
        "n_events": Value("int32"),
        "spikes_s": List(Value("float64")),
        "n_spikes": Value("int32"),
        "indicator": Value("string"),
        "cell_snr": Value("float64"),
        "frame_rate_hz": Value("float64"),
        "n_frames": Value("int32"),
        "threshold_solved": Value("bool"),
        "derivative_solved": Value("bool"),
        "matched_filter_solved": Value("bool"),
        "cheap_solved": Value("bool"),
        "dandi_asset_id": Value("string"),
        "dandi_path": Value("string"),
        "movie": Value("int32"),
        "window_index": Value("int32"),
        "window_start_s": Value("float64"),
    }
    return Features(columns)


def rank_rows(rows: list[dict]) -> None:
    for split in SPLITS:
        members = sorted(
            (r for r in rows if r["split"] == split),
            key=lambda r: hashlib.sha256(f"{SEED}:rank:{r['task_id']}".encode()).hexdigest(),
        )
        for rank, row in enumerate(members):
            row["rank"] = rank


def write_splits(out: Path, rows: list[dict]) -> dict:
    """Write each split's parquet file (in rank order) and return the per-split summary."""
    from datasets import Dataset

    columns = features()
    (out / CONFIG).mkdir(parents=True)
    summary = {}
    for split in SPLITS:
        members = sorted((r for r in rows if r["split"] == split), key=lambda r: r["rank"])
        Dataset.from_dict({key: [r[key] for r in members] for key in columns}, features=columns).to_parquet(
            out / CONFIG / f"{split}-00000-of-00001.parquet"
        )
        summary[split] = {
            "tasks": len(members),
            "cells": len({r["case_id"] for r in members}),
            "cell_ids": sorted({r["case_id"] for r in members}),
            "animals": len({r["group_id"] for r in members}),
            "by_indicator": dict(sorted(Counter(r["indicator"] for r in members).items())),
            "events": {
                "min": min((r["n_events"] for r in members), default=0),
                "median": float(np.median([r["n_events"] for r in members])) if members else 0.0,
                "max": max((r["n_events"] for r in members), default=0),
            },
            "file_bytes": {
                "max": max((len(r["task_file"]) for r in members), default=0),
                "total": sum(len(r["task_file"]) for r in members),
            },
            **{f"{name}_solved": sum(r[f"{name}_solved"] for r in members) for name in (*SCRIPTS, "cheap")},
        }
        print(f"{split}: {summary[split]}", flush=True)
    return summary


def settings() -> dict:
    return {
        "seed": SEED,
        "window_s": WINDOW_S,
        "guard_s": GUARD_S,
        "event_gap_s": EVENT_GAP_S,
        "events": [MIN_EVENTS, MAX_EVENTS],
        "edge_s": EDGE_S,
        "flat_frames": FLAT_FRAMES,
        "audit": {"min_mad": AUDIT_MIN_MAD, "fraction": AUDIT_FRACTION, "match_s": AUDIT_MATCH_S},
        "dff": {"neuropil_r": NEUROPIL_R, "baseline_s": BASELINE_S, "baseline_pct": BASELINE_PCT},
        "snr": {
            "isolation_s": ISOLATION_S,
            "min_isolated": MIN_ISOLATED,
            "pre_s": SNR_PRE_S,
            "peak_s": SNR_PEAK_S,
            "quiet_s": SNR_QUIET_S,
            "thresholds": list(SNR_THRESHOLDS),
            "gate": SNR_GATE,
            "fallback": SNR_FALLBACK,
            "min_gated_windows": MIN_GATED_WINDOWS,
        },
        "tolerance_s": TOLERANCE_S,
        "quantiles": list(QUANTILES),
        "stimulus_on_s": STIMULUS_ON_S,
        "script_grid": {
            "thresholds": list(SCRIPT_THRESHOLDS),
            "smooth": list(SCRIPT_SMOOTH),
            "lags": list(SCRIPT_LAGS),
            "match_baseline_frames": MATCH_BASELINE,
        },
        "split_shares": SPLIT_SHARES,
        "stage": stage_settings(),
    }


def provenance(assets: list[dict], cells: list[dict]) -> dict:
    return {
        "dandiset": DANDISET,
        "version": VERSION,
        "asset_list_sha256": ASSET_LIST_SHA256,
        "datasets_read": [
            "analysis/responses/ap_time",
            "analysis/responses/ap_snr",
            "intervals/trials/{start_time,stop_time,movie_number}",
            "processing/ophys of movie <m>/ImageSegmentation/MovieSegmentation/{id,recorded_with_ephys}",
            "processing/ophys of movie <m>/ImageSegmentation/MovieSegmentation/imaging_plane/{indicator,imaging_rate}",
            "processing/ophys of movie <m>/Fluorescence/{RoiResponseSeries,NeuropilResponseSeries}/{data,timestamps}",
            "acquisition/loose seal recording for movie <m>/{data,starting_time}",
            "general/{session_id,subject/subject_id,related_publications}",
        ],
        "assets": [
            {k: a[k] for k in ("asset_id", "path", "size", "blob", "modified", "sha256", "etag", "subject")}
            for a in assets
        ],
        "related_publications": sorted({p for c in cells for p in c["related_publications"]}),
        "python": platform.python_version(),
    }


def assemble(work: Path, out: Path, assets: list[dict], limit: int | None) -> dict:
    """Select the tasks from the stage and write the dataset and its report."""
    if out.exists():
        raise SystemExit(f"{out} exists; remove it or pass another --out")
    cells = load_stage(work, assets)
    for cell, asset in zip(cells, assets):
        assert cell["subject_id"] == asset["subject"], f"{cell['cell']}: file and DANDI disagree on the animal"
        indicators = {m["indicator"] for m in cell["movies"]}
        assert indicators == {asset["indicator"]}, f"{cell['cell']}: the file names indicator {indicators}"
    chosen = select(cells)
    rows = [task_row(w, chosen["snr"]) for w in chosen["tasks"]]
    rank_rows(rows)
    out.mkdir(parents=True)
    summary = write_splits(out, rows)
    snr = chosen["snr"]
    report = {
        "partial": limit is not None,
        "limit": limit,
        "config": CONFIG,
        "splits": summary,
        "funnel": chosen["funnel"] | {"tasks": len(rows)},
        "rule_order": list(RULES),
        "snr_gate": chosen["snr_gate"],
        "snr_pool": chosen["snr_pool"],
        "gated_pool": chosen["gated_pool"],
        "blind_removed": {"pass1": chosen["blind_removed_pass1"], "pass5": chosen["blind_removed_pass5"]},
        "cells": {
            c["cell"]: {
                "animal": c["animal"],
                "indicator": c["indicator"],
                "movies": len(c["movies"]),
                "spikes": int(len(c["arrays"]["ap_time"])),
                **{k: v for k, v in snr[c["cell"]].items() if k != "response"},
            }
            for c in cells
        },
        "split_membership": {s: sorted(a for a, x in chosen["split_of"].items() if x == s) for s in SPLITS},
        "kernel": chosen["kernel"],
        "scripts": chosen["tuned"],
        "provenance": provenance(assets, cells),
        "settings": settings(),
    }
    (out / "build_report.json").write_text(json.dumps(report, indent=1, sort_keys=True))
    return report


CARD = Template("""---
license: cc-by-4.0
language:
- en
pretty_name: calcium-spike-events
size_categories:
- $size_category
task_categories:
- time-series-classification
tags:
- neuroscience
- calcium-imaging
- two-photon
- spike-inference
- gcamp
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

# calcium-spike-events

Each row is one 30 s two-photon fluorescence trace of one mouse V1 layer 2/3 neuron, given as a small CSV file
(`trace.csv`: `time_s,f,neuropil`, about 120 frames per second). The task is to list the onset time of every spike
event, where spikes closer than 100 ms to the previous spike belong to one event and the event time is its first
spike. The answer counts if the listed times and the key events pair one-to-one within 50 ms, with none missing and
none extra. It is what the `calcium-spike-events` [Verifiers](https://github.com/PrimeIntellect-ai/verifiers)
environment serves.

The key is not a human label. It comes from the loose-seal cell-attached electrical recording of the same neuron, made
while it was imaged.

## Source and licence

The recordings are DANDI dandiset 000168, "Simultaneous loose seal cell-attached recordings and two-photon imaging of
GCaMP8 expressing mouse V1 neurons with drifting gratings visual stimuli" (GENIE project and Svoboda lab, HHMI Janelia
Research Campus; [dandiarchive.org/dandiset/000168](https://dandiarchive.org/dandiset/000168)), released under
CC BY 4.0. The dandiset has only a draft version and no DOI; this build read the draft as listed on 2026-11-19 (170
assets; `build_report.json` records every asset id, path, size, SHA-256 and S3 ETag). The listing's SHA-256 is
`$listing`.
This derivative is released under CC BY 4.0 with attribution. Please cite:

> Zhang, Y., Rozsa, M., Liang, Y., Bushey, D., Wei, Z., Zheng, J., Reep, D., Broussard, G. J., Tsang, A., Tsegaye, G.,
> Narayan, S., Obara, C. J., Lim, J.-X., Patel, R., Zhang, R., Ahrens, M. B., Turner, G. C., Wang, S. S.-H., Korff,
> W. L., Schreiter, E. R., Svoboda, K., Hasseman, J. P., Kolb, I., & Looger, L. L. (2023). Fast and sensitive GCaMP
> calcium indicators for imaging neural populations. *Nature*, 615, 884-891.
> [10.1038/s41586-023-05828-9](https://doi.org/10.1038/s41586-023-05828-9)

The NWB files name two related records: $publications.

**Changes made:** only the datasets the task needs were read, by HTTP range requests (the files are 0.9 to 23 GB,
mostly raw movie): the spike times, the trial table, and per movie the frame timestamps, the ROI and neuropil traces
of the ROI flagged `recorded_with_ephys`, and the raw 50 kHz electrophysiology (band-passed for the key audit and not
redistributed). Each task file holds 30 s of the ROI and neuropil traces as recorded, written to 4 decimals, with time
counted from the window's first frame. No trace value was altered.

## How the key is made

`analysis/responses/ap_time` holds the peak time of every spike the authors detected in the cell-attached recording,
on the same clock as the frame timestamps. The mean fluorescence response to isolated spikes starts in the frame that
contains the spike and reaches half its peak within one frame of it (half-rise lag, per cell: median $lag_median ms,
5th to 95th percentile $lag_low to $lag_high ms over the $lag_cells cells with tasks; one frame is about 8.2 ms), which
confirms the shared clock and is why 50 ms is a fair window. Spikes are grouped into events (a spike less than 100 ms
after the previous spike joins its event), and the key is each event's first spike, in seconds from the window start.

**Key audit.** Every window's key is checked against the raw electrophysiology: the recording is band-passed (300 to
5,000 Hz) and every peak of its absolute value above 6 MADs is found. In each movie, peaks at least
max(10 MADs, half the median annotated spike's height) that lie more than 3 ms from every annotated spike may be missed
spikes, and annotated spikes below that height may be false ones. A window is kept only if its key still passes the
scorer when all such peaks are added, and again when all such spikes are removed, and neither change puts a spike in
the guard second before the window.

## Windows and rules

Windows are 30 s long and do not overlap. In each movie they are placed greedily on a 0.5 s grid of start times
beginning 1 s after the first frame: the earliest window that passes every rule, then the earliest one that starts at
or after its end, and so on, which places as many as possible. A window must pass, in this order:

1. the electrophysiology covers the window and the second before it, with no NaN or flat stretch of 1 ms or more;
1. the ROI and neuropil traces have no NaN and no 3 identical consecutive values (saturation or dropout);
1. it holds $min_events to $max_events events;
1. no spike lies in the second before it, so no event is half visible at the start;
1. no event starts within 0.1 s of either edge;
1. the key audit above passes.

Then a per-cell SNR gate applies: the trace `Fc - F0` (`Fc = f - 0.7 * neuropil`, `F0` its running 10th percentile over
15 s) is divided by its noise SD (1.4826 MAD over frames more than 1 s from any spike); the response to spikes with no
other spike within 0.5 s before or after is averaged over the cell's movies; the SNR is the peak of that mean response
from one frame before the spike frame to 0.3 s after it. A cell needs at least 5 such spikes. Cells at or above SNR 3
are kept unless that leaves fewer than 300 windows (then 2). This build used **SNR $gate**.

$snr_table

The pool before the gate at each threshold counts placed windows. The cell's SNR and indicator are in the columns
`cell_snr` and `indicator`.

## Guessable windows are dropped

A window is dropped if any of these blind policies passes it at 50 ms, at pass@1 or with any of five guesses. Each
learns only from other animals' gated windows.

- even spacing at the median event count (five guesses: the median count minus 2 to plus 2);
- an event at every grating onset in the window (told the stimulus schedule; the cell responds to drifting gratings,
  2 s on every 4 s, and the schedule is never shown to the agent);
- the grating onsets plus the latency from onset to event (the median; five guesses: its 10th, 30th, 50th, 70th and
  90th percentiles);
- the element-wise median train of windows with the same event count (told the count; five guesses: percentiles).

## Cheap-script flags

Three short scripts read each task file as an agent would (dF/F from the file's columns as above, divided by its
frame-to-frame noise SD), with settings tuned on train animals over a grid of thresholds (1.5 to 12 SDs), boxcar
widths (1, 3, 5 frames) and onset offsets (-2 to 3 frames). `threshold_solved`: a rise of the smoothed dF/F through a
threshold, with rises closer than 100 ms merged. `derivative_solved`: peaks of its first difference above a
threshold, 100 ms apart. `matched_filter_solved`: peaks of a template match against the mean single-spike response of
the train cells, referenced to the 3 frames before each position. `cheap_solved` is their union. The flagged tasks
stay in `tasks`; there is no `hard` config.

$script_table

## Counts

Plain tiling of every movie into 30 s windows from 1 s after its first frame, by the first rule each window breaks
(for reference; the greedy placement above places more windows):

$tiling_table

$funnel_table

$size_line

## Splits

Split by animal, seeded: the animals with a task are put in an order that interleaves the indicators, the first 20%
go to test, the next 10% to validation and the rest to train. Several windows come from one cell and several cells
from one animal. `build_report.json` lists the animals of each split.

$split_table

## Columns

$column_table

## Usage

```python
from datasets import load_dataset

tasks = load_dataset("__REPO_ID__", "tasks", split="test")
row = tasks[0]  # row["task_file"] (CSV bytes), row["question"], row["answer"], row["events_s"]
```

## Baselines

All rates are judged by the environment's scorer, with 95% intervals from a bootstrap over cells. No model has been
run on these tasks.

$baselines

## Limitations

- The key is the cell-attached recording, which detects spikes far better than imaging; some kept windows may still
  be beyond what the fluorescence shows. The SNR gate and the 50 ms window are the only fairness measures.
- Several windows come from one cell ($tasks tasks from $cells cells and $animals animals), so report intervals
  clustered by `case_id`.
- The indicators differ in speed and brightness, and the prompt does not name the indicator.
- The dandiset is a draft without a DOI; the listing pin makes a rebuild refuse a changed draft.
- The visual stimulus drives the cells. Its schedule is not in the file, and policies that use it were filtered out,
  but a model could still learn the rhythm from the trace.
- No model has been run on these tasks.

Built by `generators/calcium-spike-events/build_dataset.py` (seed `$seed`). `build_report.json`
records the settings, every cell's SNR, the funnel, the split of every animal, the tuned script settings and the
source pins.
""")


COLUMN_DOCS = [
    ("`task_id`", "opaque id: first 12 hex digits of SHA-1 of the build seed and `source_id`"),
    ("`source_id`", "`<cell>/movie<m>/window<k>`"),
    ("`group_id`", "the animal (no animal is in two splits)"),
    ("`case_id`", "the cell; use it to cluster intervals"),
    ("`rank`", "position in the split's seeded order"),
    ("`question`", "the exact prompt text"),
    ("`answer`", "the content of the expected `Answer:` line: the key event times in s, 3 decimals"),
    ("`task_file`, `task_file_name`", "the CSV bytes the agent gets, and its name (`trace.csv`)"),
    ("`events_s`, `n_events`", "the key: event onsets (s from the window start) and their number"),
    ("`spikes_s`, `n_spikes`", "every recorded spike in the window (s from the window start)"),
    ("`indicator`, `cell_snr`", "the cell's indicator and its single-spike SNR (see the SNR gate)"),
    ("`frame_rate_hz`, `n_frames`", "the movie's frame rate and the rows in the file"),
    ("`threshold_solved`, `derivative_solved`, `matched_filter_solved`, `cheap_solved`", "cheap-script flags"),
    (
        "`dandi_asset_id`, `dandi_path`, `movie`, `window_index`, `window_start_s`",
        "provenance (start on the NWB clock)",
    ),
]


def markdown_table(header: list[str], rows: list[list]) -> str:
    """A table with padded columns (text left-aligned, numbers right-aligned)."""
    cells = [[str(x) for x in row] for row in [header, *rows]]
    numeric = [all(isinstance(row[k], (int, float)) for row in rows) for k in range(len(header))]
    widths = [max(3, *(len(row[k]) for row in cells)) for k in range(len(header))]

    def line(row: list[str]) -> str:
        return "| " + " | ".join(c.rjust(w) if n else c.ljust(w) for c, w, n in zip(row, widths, numeric)) + " |"

    rule = "| " + " | ".join("-" * (w - 1) + ":" if n else "-" * w for w, n in zip(widths, numeric)) + " |"
    return "\n".join([line(cells[0]), rule, *(line(row) for row in cells[1:])])


RULE_LABELS = {
    "ephys_coverage": "1. ephys does not cover the window and its guard second",
    "trace_flat_or_nan": "2. NaN or flat stretch in the traces",
    "event_count": f"3. fewer than {MIN_EVENTS} or more than {MAX_EVENTS} events",
    "guard_spike": "4. spike in the second before the window",
    "edge_event": "5. event within 0.1 s of an edge",
    "key_audit": "6. key audit fails",
    "kept": "passes every rule",
}


def size_line(report: dict, out: Path) -> str:
    """One sentence with the parquet size of each split and the total size of the CSV task files (1 MB = 10^6 bytes)."""
    parquet = {s: sum(f.stat().st_size for f in (out / CONFIG).glob(f"{s}-*.parquet")) for s in SPLITS}
    csv = {s: report["splits"][s]["file_bytes"]["total"] for s in SPLITS}

    def mb(n: int) -> str:
        return f"{n / 1e6:.1f} MB"

    return (
        f"The dataset is {mb(sum(parquet.values()))} of parquet ("
        + ", ".join(f"{s} {mb(parquet[s])}" for s in SPLITS)
        + f").\nThe task files inside it total {mb(sum(csv.values()))} of CSV ("
        + ", ".join(f"{s} {mb(csv[s])}" for s in SPLITS)
        + "; 1 MB = 10^6 bytes)."
    )


def dataset_card(report: dict, baselines: dict | None, out: Path) -> str:
    cells = report["cells"]
    task_cells = {c for split in report["splits"].values() for c in split.get("cell_ids", [])}
    lags = sorted(1000 * cells[c]["half_rise_s"] for c in task_cells if cells[c]["half_rise_s"] is not None)
    tiling = report["funnel"]["tiling"]
    tiling_table = markdown_table(
        ["30 s tiles", "windows"],
        [["all tiles", tiling["windows"]]] + [[RULE_LABELS[r], tiling.get(r, 0)] for r in (*RULES, "kept")],
    )
    funnel = report["funnel"]
    blind = report["blind_removed"]
    names = {
        "even_median_count": "even spacing at the median count",
        "stimulus_onsets": "an event at every grating onset",
        "onsets_plus_latency": "grating onsets plus the latency",
        "median_train_same_count": "median train of the same count",
    }
    funnel_rows = [
        ["windows placed (pass rules 1 to 6)", funnel["placed"]],
        [
            f"dropped by the SNR gate (cells below {report['snr_gate']:g} or without 5 isolated spikes)",
            funnel["snr_gate"],
        ],
        ["gated pool", report["gated_pool"]],
    ]
    funnel_rows += [
        [f"passed by {names[k]} (pass@1 / any of 5)", f"{blind['pass1'][k]} / {blind['pass5'][k]}"] for k in names
    ]
    funnel_rows += [["dropped as guessable (any policy, any guess)", funnel["guessable"]], ["tasks", funnel["tasks"]]]
    funnel_table = markdown_table(["selection step", "windows"], funnel_rows)
    snr_rows = [
        [
            f"SNR >= {t}",
            v["windows"],
            v["cells"],
            v["animals"],
            ", ".join(f"{k} {n}" for k, n in v["by_indicator"].items()),
        ]
        for t, v in report["snr_pool"].items()
    ]
    snr_table = markdown_table(["gate", "windows", "cells", "animals", "windows by indicator"], snr_rows)
    split_rows = [
        [s, v["tasks"], v["cells"], v["animals"], ", ".join(f"{k} {n}" for k, n in v["by_indicator"].items())]
        for s, v in ((s, report["splits"][s]) for s in SPLITS)
    ]
    split_table = markdown_table(["split", "tasks", "cells", "animals", "tasks by indicator"], split_rows)
    script_rows = []
    for name in SCRIPTS:
        p = report["scripts"][name]
        solved = {s: v[f"{name}_solved"] for s, v in report["splits"].items()}
        script_rows.append(
            [name.replace("_", " "), p["threshold"], p["smooth"], p["lag"], *(solved[s] for s in SPLITS)]
        )
    script_rows.append(["any (`cheap_solved`)", "", "", "", *(report["splits"][s]["cheap_solved"] for s in SPLITS)])
    script_table = markdown_table(
        ["script", "threshold (SD)", "boxcar", "offset (frames)", "train solved", "validation solved", "test solved"],
        script_rows,
    )
    totals = {k: sum(v[k] for v in report["splits"].values()) for k in ("tasks", "cells", "animals")}
    return CARD.substitute(
        size_category="1K<n<10K" if totals["tasks"] >= 1000 else "n<1K",
        listing=report["provenance"]["asset_list_sha256"],
        publications=", ".join(report["provenance"]["related_publications"]),
        lag_median=f"{np.median(lags):.1f}" if lags else "n/a",
        lag_low=f"{np.percentile(lags, 5):.1f}" if lags else "n/a",
        lag_high=f"{np.percentile(lags, 95):.1f}" if lags else "n/a",
        lag_cells=len(lags),
        min_events=MIN_EVENTS,
        max_events=MAX_EVENTS,
        gate=f"{report['snr_gate']:g}",
        snr_table=snr_table,
        script_table=script_table,
        tiling_table=tiling_table,
        funnel_table=funnel_table,
        split_table=split_table,
        column_table=markdown_table(["column", "meaning"], [list(row) for row in COLUMN_DOCS]),
        baselines=baselines["markdown"]
        if baselines
        else "Not yet measured: run `scripts/calcium-spike-events/baselines.py` and rebuild the card with `--card-only`.",
        tasks=f"{totals['tasks']:,}",
        cells=totals["cells"],
        animals=totals["animals"],
        seed=SEED,
        size_line=size_line(report, out),
    )


def limited(assets: list[dict], limit: int | None) -> list[dict]:
    """The first ``limit`` files of each indicator (all files when ``limit`` is None)."""
    if limit is None:
        return assets
    seen: Counter = Counter()
    keep = []
    for asset in assets:
        seen[asset["indicator"]] += 1
        if seen[asset["indicator"]] <= limit:
            keep.append(asset)
    return keep


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="~/calcium-spike-events")
    parser.add_argument("--limit", type=int, help="Stage only the first N files of each indicator (partial build).")
    parser.add_argument("--workers", type=int, default=2, help="Files staged at a time (default 2).")
    parser.add_argument("--stage-only", action="store_true", help="Stage the source files and stop.")
    parser.add_argument("--assemble-only", action="store_true", help="Build from the stage without network access.")
    parser.add_argument("--out", help="Output directory (default <work-dir>/dataset, or dataset-partial).")
    parser.add_argument("--card-only", action="store_true", help="Rewrite the dataset card from build_report.json.")
    parser.add_argument("--baselines", help="baselines.json from scripts/calcium-spike-events/baselines.py.")
    args = parser.parse_args()
    work = Path(args.work_dir).expanduser()
    if args.card_only:
        out = Path(args.out).expanduser() if args.out else work / "dataset"
        report = json.loads((out / "build_report.json").read_text())
        baselines = json.loads(Path(args.baselines).read_text()) if args.baselines else None
        (out / "README.md").write_text(dataset_card(report, baselines, out))
        return
    assets = limited(load_assets(work), args.limit)
    if not args.assemble_only:
        stage_files(work, assets, args.workers)
    if args.stage_only:
        return
    partial = args.limit is not None
    out = Path(args.out).expanduser() if args.out else work / ("dataset-partial" if partial else "dataset")
    report = assemble(work, out, assets, args.limit)
    (out / "README.md").write_text(dataset_card(report, None, out))
    print(json.dumps({k: report[k] for k in ("funnel", "snr_gate", "blind_removed")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
