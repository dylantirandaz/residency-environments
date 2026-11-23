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
"""Build the ``ied-eeg-events`` dataset from the vEpiSet interictal discharge EEG set (Lin et al. 2025; CC BY 4.0).

Source: "An EEG dataset for interictal epileptiform discharge with spatial distribution information", figshare
10.6084/m9.figshare.28069568, version 2 (https://doi.org/10.6084/m9.figshare.28069568.v2): 20 minutes of clinical
scalp EEG from each of 84 patients (Peking Union Medical College Hospital; 29 channels at 500 Hz, band-passed
0.1-70 Hz with a 50 Hz notch), with every interictal epileptiform discharge (IED) marked. An expert's clinical marks
were reassessed independently by an epilepsy specialist and an EEG technologist, and a third expert decided their
disagreements. Lin, N. et al., Scientific Data 12, 229 (2025), https://doi.org/10.1038/s41597-025-04572-1.

One task is one 60 s window of one patient's recording, given as ``eeg.npy`` (int16 microvolts, 29 x 30000),
``channels.txt`` and ``overview.png`` (a bipolar plot of the window). The key is the time of every marked IED in the
window. No step uses a model.

1. Read the figshare record (version, size and MD5 pinned) and the zip's central directory by HTTP range requests
   (the CRC-32 and sizes of the 84 MAT files are pinned by SHA-256).
2. For each patient, fetch the MAT entry's compressed bytes with one range request, inflate it, check its CRC-32 and
   stage the events and the samples as int16 microvolts under ``<work-dir>/stage``. The 16.9 GB zip is never
   downloaded whole; an interrupted stage resumes.
3. Place 60 s windows under the source rules and the key-consistency filter, cap each patient, drop guessable
   windows, split the patients into train and test, flag the windows three cheap detectors solve and
   write the dataset.

    uv run generators/ied-eeg-events/build_dataset.py --work-dir ~/ied-eeg-events

Output (``<work-dir>/dataset``): ``tasks/{train,test}-*.parquet``, a dataset card and ``build_report.json``.
``--assemble-only`` rebuilds from the stage without network access, ``--out DIR`` writes elsewhere, and
``--card-only --baselines baselines.json`` rewrites the card from ``build_report.json``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import platform
import random
import struct
import time
import urllib.error
import urllib.request
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from string import Template

import numpy as np
import scipy.io
from PIL import Image, ImageDraw
from scipy.signal import butter, correlate, find_peaks, sosfiltfilt

# --------------------------------------------------------------------------------------
# Pinned source
# --------------------------------------------------------------------------------------
ARTICLE_ID = 28069568
ARTICLE_VERSION = 2
ARTICLE_URL = f"https://api.figshare.com/v2/articles/{ARTICLE_ID}/versions/{ARTICLE_VERSION}"
FILE_ID = 53623010
FILE_NAME = "vepiset-dataset.zip"
FILE_SIZE = 16_917_002_806
FILE_MD5 = "3b46ecbce87f07c438ea27be7c44b99d"
DOWNLOAD_URL = f"https://ndownloader.figshare.com/files/{FILE_ID}"
MAT_DIR = "opensource-dataset/MAT_Files/"
INFO_NAME = MAT_DIR + "base_info.csv"
MAT_COUNT = 84
# SHA-256 of the sorted lines "<name> <crc32 hex> <compressed size> <size>" of the 84 MAT files and base_info.csv.
ENTRY_LIST_SHA256 = "0d88ee168d8c0cc28919af8b699096aae676ff5607a9db7d268c69f840707047"
USER_AGENT = "ied-eeg-events-build/1.0 (open-source dataset build)"
STAGE_VERSION = 1

# --------------------------------------------------------------------------------------
# Recording layout (verified by neighbour correlation; the paper lists another order)
# --------------------------------------------------------------------------------------
FS = 500
SCALP = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz"]
SCALP += ["Pz", "T1", "T2", "A1", "A2"]
# Two ECG and four deltoid EMG leads; the source does not say which row is which.
POLYGRAPHIC = ["POL1", "POL2", "POL3", "POL4", "POL5", "POL6"]
CHANNELS = SCALP + POLYGRAPHIC
INDEX = {name: k for k, name in enumerate(CHANNELS)}
# Double banana plus the midline chain and T1-T2 (anterior temporal), as in the overview plot.
PAIRS = [
    ("Fp1", "F7"), ("F7", "T3"), ("T3", "T5"), ("T5", "O1"),
    ("Fp2", "F8"), ("F8", "T4"), ("T4", "T6"), ("T6", "O2"),
    ("Fp1", "F3"), ("F3", "C3"), ("C3", "P3"), ("P3", "O1"),
    ("Fp2", "F4"), ("F4", "C4"), ("C4", "P4"), ("P4", "O2"),
    ("Fz", "Cz"), ("Cz", "Pz"), ("T1", "T2"),
]  # fmt: skip

# --------------------------------------------------------------------------------------
# Window rules
# --------------------------------------------------------------------------------------
WINDOW_S = 60
WINDOW = WINDOW_S * FS
START_STEP_S = 1  # candidate window starts lie on a 1 s grid
MIN_IED, MAX_IED = 2, 15
EDGE_S = 0.5  # no mark within 0.5 s of either window edge, inside or outside the window
RUN_PAD_S = 2.0  # periodic runs ('!start'..'!end') carry no per-discharge marks: keep 2 s away from them
MIN_SPACING_S = 0.42  # no time lies within 0.2 s of two marks when marks are more than 0.4 s apart
CAP_PER_PATIENT = 15

# Key-consistency filter (see ``key_check``).
CORR_BAND_HZ = (1.0, 35.0)  # template correlation
DISPLAY_HP_HZ = 1.0  # amplitudes and the overview plot
HALF_S = 0.15  # template half-length: a discharge (20-200 ms) and the start of its after-going wave
AMP_HALF_S = 0.1  # peak-to-peak amplitude window around a mark
ALIGN_S = 0.04  # a mark's template correlation is the best within +/-40 ms of the mark
EXCLUDE_S = 0.3  # a candidate peak this close to any mark belongs to that discharge
CANDIDATE_GAP_S = 0.1
# A candidate counts as a look-alike only at template correlation >= 0.5: the upper quartile of the marks' own
# leave-one-out correlation (median 0.39) and above 98% of unmarked peaks (99th percentile 0.57) in the
# source-rule windows. Without the floor, a window whose marks differ in shape loses to background peaks.
CORR_FLOOR = 0.5
MIN_AMPLITUDE_UV = 40.0

# Scoring, as in the environment: one-to-one matching within 0.2 s; ``tasks`` passes at F1 >= 0.8, ``strict`` when
# every mark is paired and at most max(1, k // 4) listed times are unpaired (k marks; the key misses about 0.2 to 0.35
# real discharges per window, see scoring.py). The key times have 2 ms resolution, so 1e-6 s absorbs float rounding.
TOLERANCE_S = 0.2
ROUNDING_S = 1e-6
F1_PASS = 0.8
STRICT_MARKS_PER_EXTRA = 4
RULES_SCORED = ("tasks", "strict")

# Blind policies (``blind_lists``) and cheap detectors (``detector_score``).
QUANTILES = (50, 30, 70, 10, 90)  # the first guess of a five-guess policy is the median
PRIOR_BINS = 150
PHASES = (0.1, 0.3, 0.5, 0.7, 0.9)
SHIFTS = (0.0, -0.4, -0.2, 0.2, 0.4)  # the position-prior lists: as found, then shifted by these seconds
DETECTORS = ("amplitude", "line_length", "spike_detector")
DETECTOR_BAND_HZ = (3.0, 45.0)
DETECTOR_GAP_S = 0.5
THRESHOLDS = tuple(round(float(x), 3) for x in np.geomspace(1.5, 400.0, 160))

SEED = "ied-eeg-events-v1"
SPLITS = ("train", "test")
SPLIT_BLOCK = 10
CONFIG = "tasks"
SHARD_BYTES = 450_000_000
TASK_FILE = "eeg.npy"
CHANNELS_TXT = "".join(f"{name}\n" for name in CHANNELS)

# Overview plot: three 20 s rows of the 19 bipolar channels, grayscale.
PLOT_ROW_S = 20
PLOT_PX_PER_S = 95
PLOT_LEFT = 70
PLOT_TRACE_GAP = 22
PLOT_UV_PER_PX = 3.5
PLOT_TOP = 18
PLOT_ROW_GAP = 26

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


# --------------------------------------------------------------------------------------
# Network: the figshare record and range requests into the zip
# --------------------------------------------------------------------------------------
def request(url: str, headers: dict | None = None) -> urllib.request.Request:
    return urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})


def http_open(url: str, headers: dict | None = None, retries: int = 6):
    """urlopen with exponential backoff on network errors and 429/5xx answers."""
    for attempt in range(retries):
        try:
            return urllib.request.urlopen(request(url, headers), timeout=600)
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == retries - 1:
                raise
        except OSError:
            if attempt == retries - 1:
                raise
        time.sleep(2**attempt)
    raise AssertionError("unreachable")


def zip_range(start: int, end: int) -> bytes:
    """Bytes [start, end) of the zip."""
    with http_open(DOWNLOAD_URL, {"Range": f"bytes={start}-{end - 1}"}) as response:
        data = response.read()
    assert len(data) == end - start, f"range {start}-{end} returned {len(data)} bytes"
    return data


def load_article(work: Path) -> dict:
    cache = work / "source" / "article.json"
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        with http_open(ARTICLE_URL) as response:
            cache.write_bytes(response.read())
    article = json.loads(cache.read_text())
    assert article["version"] == ARTICLE_VERSION, f"figshare version {article['version']}"
    assert article["license"]["name"] == "CC BY", f"licence {article['license']}"
    (entry,) = article["files"]
    assert (entry["id"], entry["name"], entry["size"]) == (FILE_ID, FILE_NAME, FILE_SIZE), f"zip changed: {entry}"
    assert entry["computed_md5"] == FILE_MD5, f"zip MD5 {entry['computed_md5']}"
    return article


def entry_digest(entries: list[dict]) -> str:
    lines = sorted(f"{e['name']} {e['crc32']:08x} {e['compressed']} {e['size']}" for e in entries)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def parse_zip64_extra(extra: bytes, fields: dict) -> None:
    """Replace the 0xFFFFFFFF placeholders in ``fields`` with the zip64 extra field's 8-byte values (in order)."""
    pos = 0
    while pos < len(extra):
        tag, length = struct.unpack("<HH", extra[pos : pos + 4])
        if tag == 1:
            values = extra[pos + 4 : pos + 4 + length]
            k = 0
            for key in ("size", "compressed", "offset"):
                if fields[key] == 0xFFFFFFFF:
                    (fields[key],) = struct.unpack("<Q", values[k : k + 8])
                    k += 8
        pos += 4 + length


def load_entries(work: Path) -> list[dict]:
    """The MAT files and base_info.csv from the zip's central directory, checked against the pinned digest."""
    cache = work / "source" / "entries.json"
    if not cache.exists():
        tail = zip_range(FILE_SIZE - 65_558, FILE_SIZE)
        locator = tail.rfind(b"PK\x06\x07")
        (eocd64,) = struct.unpack("<Q", tail[locator + 8 : locator + 16])
        record = zip_range(eocd64, eocd64 + 56)
        assert record[:4] == b"PK\x06\x06", "no zip64 end of central directory"
        count, size, offset = struct.unpack("<QQQ", record[32:56])
        directory = zip_range(offset, offset + size)
        entries, pos = [], 0
        for _ in range(count):
            assert directory[pos : pos + 4] == b"PK\x01\x02", f"bad central directory record at {pos}"
            method = struct.unpack("<H", directory[pos + 10 : pos + 12])[0]
            crc, compressed, uncompressed = struct.unpack("<III", directory[pos + 16 : pos + 28])
            name_len, extra_len, comment_len = struct.unpack("<HHH", directory[pos + 28 : pos + 34])
            (header,) = struct.unpack("<I", directory[pos + 42 : pos + 46])
            name = directory[pos + 46 : pos + 46 + name_len].decode()
            fields = {"size": uncompressed, "compressed": compressed, "offset": header}
            parse_zip64_extra(directory[pos + 46 + name_len : pos + 46 + name_len + extra_len], fields)
            if name.startswith(MAT_DIR) and name.endswith((".mat", ".csv")):
                entries.append({"name": name, "method": method, "crc32": crc, **fields})
            pos += 46 + name_len + extra_len + comment_len
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(sorted(entries, key=lambda e: e["name"]), indent=1))
    entries = json.loads(cache.read_text())
    digest = entry_digest(entries)
    assert digest == ENTRY_LIST_SHA256, f"zip entries changed: SHA-256 {digest}, pinned {ENTRY_LIST_SHA256}"
    assert sum(e["name"].endswith(".mat") for e in entries) == MAT_COUNT
    assert all(e["method"] == 8 for e in entries), "every entry should be deflated"
    return entries


def inflate_entry(entry: dict, dest: Path) -> None:
    """Fetch one deflated zip entry with a single range request, inflate it to ``dest`` and check size and CRC-32."""
    local = zip_range(entry["offset"], entry["offset"] + 30)
    assert local[:4] == b"PK\x03\x04", f"{entry['name']}: no local header"
    name_len, extra_len = struct.unpack("<HH", local[26:30])
    start = entry["offset"] + 30 + name_len + extra_len
    inflater, crc, size = zlib.decompressobj(-15), 0, 0
    with http_open(DOWNLOAD_URL, {"Range": f"bytes={start}-{start + entry['compressed'] - 1}"}) as response:
        with dest.open("wb") as out:
            while chunk := response.read(1 << 22):
                data = inflater.decompress(chunk)
                crc, size = zlib.crc32(data, crc), size + len(data)
                out.write(data)
            data = inflater.flush()
            crc, size = zlib.crc32(data, crc), size + len(data)
            out.write(data)
    assert size == entry["size"], f"{entry['name']}: inflated {size} bytes, expected {entry['size']}"
    assert crc == entry["crc32"], f"{entry['name']}: CRC-32 {crc:08x}, expected {entry['crc32']:08x}"


# --------------------------------------------------------------------------------------
# Stage: one patient per MAT file
# --------------------------------------------------------------------------------------
def stage_settings() -> dict:
    return {"version": STAGE_VERSION, "units": "int16 microvolts (rounded half to even)", "min_marks": MIN_IED}


def parse_events(raw: np.ndarray) -> list[list[str]]:
    return [[str(a).strip(), str(b).strip(), str(c).strip()] for a, b, c in raw]


def stage_patient(work: Path, entry: dict) -> dict:
    """Stage one MAT file: its events always, its samples (int16 uV) only when it has at least MIN_IED marks."""
    patient = Path(entry["name"]).stem
    meta_path = work / "stage" / f"{patient}.json"
    if meta_path.exists():
        return json.loads(meta_path.read_text())
    download = work / "download"
    download.mkdir(parents=True, exist_ok=True)
    mat_path = download / f"{patient}.mat"
    inflate_entry(entry, mat_path)
    mat = scipy.io.loadmat(mat_path)
    mat_path.unlink()
    volts = mat["eeg_data"]
    assert volts.dtype == np.float64 and volts.shape[0] == len(CHANNELS), f"{patient}: eeg_data {volts.shape}"
    events = parse_events(mat["events"])
    microvolts = np.rint(volts * 1e6)
    peak = float(np.abs(microvolts).max())
    assert peak <= 32767, f"{patient}: {peak} uV does not fit int16"
    samples = microvolts.astype(np.int16)
    marks = sum(label == "!" for _, _, label in events)
    meta = {
        "patient": patient,
        "zip_name": entry["name"],
        "crc32": entry["crc32"],
        "n_samples": int(samples.shape[1]),
        "events": events,
        "marks": marks,
        "max_abs_uv": peak,
        "has_samples": marks >= MIN_IED,
        "samples_sha256": hashlib.sha256(samples.tobytes()).hexdigest(),
        "stage": stage_settings(),
    }
    if meta["has_samples"]:
        np.save(work / "stage" / f"{patient}.npy", samples)
    meta_path.write_text(json.dumps(meta))
    return meta


def stage_all(work: Path, entries: list[dict], workers: int) -> None:
    stage = work / "stage"
    stage.mkdir(parents=True, exist_ok=True)
    settings_path = stage / "settings.json"
    if settings_path.exists():
        found = json.loads(settings_path.read_text())
        assert found == stage_settings(), f"the stage was built with {found}; use another work directory"
    settings_path.write_text(json.dumps(stage_settings()))
    info = next(e for e in entries if e["name"] == INFO_NAME)
    if not (stage / "base_info.csv").exists():
        inflate_entry(info, stage / "base_info.csv")
    mats = [e for e in entries if e["name"].endswith(".mat")]
    todo = [e for e in mats if not (stage / f"{Path(e['name']).stem}.json").exists()]
    print(f"stage: {len(mats) - len(todo)} of {len(mats)} patients staged", flush=True)
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(stage_patient, work, e): e["name"] for e in todo}
        for k, future in enumerate(as_completed(futures), 1):
            meta = future.result()
            print(f"staged {k}/{len(todo)} {meta['patient']} marks={meta['marks']}", flush=True)


def age_of(text: str) -> int | None:
    """base_info.csv gives one patient's age as 'None'."""
    return None if text == "None" else int(text)


def load_stage(work: Path, entries: list[dict]) -> list[dict]:
    """Every staged patient, sorted by id, with sex and age from base_info.csv."""
    stage = work / "stage"
    info_entry = next(e for e in entries if e["name"] == INFO_NAME)
    info_bytes = (stage / "base_info.csv").read_bytes()
    assert zlib.crc32(info_bytes) == info_entry["crc32"], "base_info.csv differs from the zip"
    info = {row["file_name"]: row for row in csv.DictReader(io.StringIO(info_bytes.decode()))}
    patients = []
    for entry in sorted((e for e in entries if e["name"].endswith(".mat")), key=lambda e: e["name"]):
        meta = json.loads((stage / f"{Path(entry['name']).stem}.json").read_text())
        assert meta["stage"] == stage_settings() and meta["crc32"] == entry["crc32"], f"{meta['patient']}: stale stage"
        meta["sex"], meta["age"] = info[meta["patient"]]["sex"], age_of(info[meta["patient"]]["age"])
        patients.append(meta)
    return patients


def load_samples(work: Path, patient: dict) -> np.ndarray:
    samples = np.load(work / "stage" / f"{patient['patient']}.npy")
    assert hashlib.sha256(samples.tobytes()).hexdigest() == patient["samples_sha256"], f"{patient['patient']} changed"
    return samples


# --------------------------------------------------------------------------------------
# Events and window rules
# --------------------------------------------------------------------------------------
def marks_of(events: list[list[str]]) -> np.ndarray:
    return np.array(sorted(float(t) for t, _, label in events if label == "!"))


def runs_of(events: list[list[str]], duration: float) -> list[tuple[float, float]]:
    """Periodic-run intervals from the '!start' and '!end' markers. A '!start' opens a run and the next '!end' closes
    it. Two records hold '!end' markers with no '!start' between them: such a run is taken to continue from the
    previous run marker (or from 0 s if there is none), and a run left open continues to the end of the record."""
    runs, opened, last = [], None, None
    for t, _, label in sorted(events, key=lambda e: float(e[0])):
        if label == "!start":
            assert opened is None, "two '!start' markers in a row"
            opened = float(t)
        elif label == "!end":
            if opened is not None:
                runs.append((opened, float(t)))
            else:
                runs.append((0.0 if last is None else last, float(t)))
            opened = None
        else:
            continue
        last = float(t)
    if opened is not None:
        runs.append((opened, duration))
    return runs


def state_at(events: list[list[str]], start: float) -> str:
    """'Waking', 'Sleeping' or 'mixed' over [start, start + 60 s): the last state mark before the window and any
    inside it. 'unknown' when no state mark precedes the window and none falls inside it."""
    marks = sorted((float(t), label) for t, _, label in events if label in ("Waking", "Sleeping"))
    before = [label for t, label in marks if t <= start]
    inside = {label for t, label in marks if start < t < start + WINDOW_S}
    states = inside | ({before[-1]} if before else set())
    return "mixed" if len(states) > 1 else states.pop() if states else "unknown"


SOURCE_RULES = ("run_overlap", "ied_count", "edge_mark", "mark_spacing")
KEY_RULES = ("weak_mark", "key_consistency")
RULES = SOURCE_RULES + KEY_RULES


def source_rule(marks: np.ndarray, runs: list[tuple[float, float]], start: int) -> str | None:
    """The first source rule the window [start, start + 60 s) breaks, or None."""
    end = start + WINDOW_S
    if any(a - RUN_PAD_S < end and b + RUN_PAD_S > start for a, b in runs):
        return "run_overlap"
    inside = marks[(marks >= start) & (marks < end)]
    if not MIN_IED <= len(inside) <= MAX_IED:
        return "ied_count"
    if np.any(np.abs(marks - start) < EDGE_S) or np.any(np.abs(marks - end) < EDGE_S):
        return "edge_mark"
    if np.min(np.diff(inside)) < MIN_SPACING_S:
        return "mark_spacing"
    return None


# --------------------------------------------------------------------------------------
# Signals and the key-consistency filter
# --------------------------------------------------------------------------------------
def bipolar(samples: np.ndarray) -> np.ndarray:
    x = samples.astype(np.float64)
    return np.stack([x[INDEX[a]] - x[INDEX[b]] for a, b in PAIRS])


def bandpass(x: np.ndarray, low: float, high: float | None) -> np.ndarray:
    if high is None:
        sos = butter(3, low, btype="highpass", fs=FS, output="sos")
    else:
        sos = butter(3, [low, high], btype="bandpass", fs=FS, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def sliding_corr(y: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Pearson correlation of ``template`` (channels x L, L odd) with every channels x L segment of ``y``; entry i
    is centred on sample i + L // 2 of ``y``."""
    length = template.shape[1]
    t0 = template - template.mean()
    numerator = sum(correlate(y[c], t0[c], mode="valid", method="fft") for c in range(y.shape[0]))
    n = y.shape[0] * length
    s1 = np.concatenate([[0.0], np.cumsum(y.sum(0))])
    s2 = np.concatenate([[0.0], np.cumsum((y**2).sum(0))])
    window_sum, window_sq = s1[length:] - s1[:-length], s2[length:] - s2[:-length]
    spread = np.sqrt(np.maximum(window_sq - window_sum**2 / n, 1e-12))
    return numerator / (spread * np.linalg.norm(t0))


def key_check(band: np.ndarray, display: np.ndarray, marks_all: np.ndarray, start: int) -> dict:
    """The key-consistency measures of the window [start, start + 60 s).

    ``band`` (1-35 Hz) and ``display`` (1 Hz high-pass) are the patient's whole bipolar record. The template is the
    mean ``band`` segment (19 channels, +/-150 ms) at the window's marks. A mark scores its correlation with the
    template of the other marks (best within +/-40 ms) and its peak-to-peak ``display`` amplitude (+/-100 ms) on the
    template's largest channel. Every local maximum of the template correlation in the window that lies more than
    0.3 s from every mark is an unmarked candidate, scored the same way against the full template. The window fails
    when its weakest mark is under 40 uV peak-to-peak on its own best channel (``weak_mark``), or when a candidate
    with correlation at least CORR_FLOOR scores at or above some mark on both correlation and amplitude
    (``key_consistency``). ``literal`` is the same test with no floor (the rule as first written): True when no
    candidate, whatever its correlation, scores at or above some mark on both measures.
    """
    half, amp_half, align = round(HALF_S * FS), round(AMP_HALF_S * FS), round(ALIGN_S * FS)
    marks = marks_all[(marks_all >= start) & (marks_all < start + WINDOW_S)]
    centres = np.rint(marks * FS).astype(int)
    segments = np.stack([band[:, c - half : c + half + 1] for c in centres])
    template = segments.mean(0)
    channel = int(np.argmax(np.ptp(template, axis=1)))

    def amplitude(c: int, ch: int) -> float:
        return float(np.ptp(display[ch, c - amp_half : c + amp_half + 1]))

    best = [max(amplitude(c, ch) for ch in range(display.shape[0])) for c in centres]
    mark_corr, mark_amp = [], []
    for k, c in enumerate(centres):
        others = np.delete(segments, k, axis=0).mean(0)
        r = sliding_corr(band[:, c - align - half : c + align + half + 1], others)
        lag = int(np.argmax(r))
        mark_corr.append(float(r[lag]))
        mark_amp.append(amplitude(c - align + lag, channel))

    lo, hi = start * FS, (start + WINDOW_S) * FS
    first = max(lo, half + amp_half)
    last = min(hi, band.shape[1] - half - amp_half)
    r = sliding_corr(band[:, first - half : last + half], template)
    peaks, _ = find_peaks(r, distance=round(CANDIDATE_GAP_S * FS))
    candidates = []
    for p in peaks:
        c = first + int(p)
        if np.min(np.abs(marks_all * FS - c)) <= EXCLUDE_S * FS:
            continue
        candidates.append((float(r[p]), amplitude(c, channel), c / FS - start))
    dominating = [
        (rc, ac, tc)
        for rc, ac, tc in candidates
        if rc >= CORR_FLOOR and any(rc >= rm and ac >= am for rm, am in zip(mark_corr, mark_amp))
    ]
    literal = not any(rc >= rm and ac >= am for rc, ac, _ in candidates for rm, am in zip(mark_corr, mark_amp))
    strongest = max(candidates, key=lambda x: (x[0], x[1]), default=None)
    return {
        "template_channel": f"{PAIRS[channel][0]}-{PAIRS[channel][1]}",
        "best_amplitudes_uv": [round(a, 3) for a in best],
        "mark_corr": [round(x, 4) for x in mark_corr],
        "mark_amp_uv": [round(x, 3) for x in mark_amp],
        "n_candidates": len(candidates),
        "n_dominating": len(dominating),
        "top_candidate": None if strongest is None else [round(x, 4) for x in strongest],
        "candidates": candidates,
        "weak_mark": min(best) < MIN_AMPLITUDE_UV,
        "key_consistency": bool(dominating),
        "literal": literal,
    }


def choose_starts(valid: list[int], seed: str) -> list[int]:
    """Non-overlapping windows from the valid starts (sorted). Scanning forward, take the first valid start not yet
    covered, find the run of consecutive valid starts that begins there (at most 60 s of it), and place the window
    at a seeded uniform start within that run. Taking the earliest start itself would place the most windows, but
    then the mark that made the window valid sits just inside its end (half the windows had a mark in their last
    2 s); the random start inside the run spreads the marks over the window."""
    rng = random.Random(seed)
    allowed = set(valid)
    chosen, free = [], 0
    for start in valid:
        if start < free:
            continue
        run = [start]
        while run[-1] + START_STEP_S in allowed and len(run) < WINDOW_S // START_STEP_S:
            run.append(run[-1] + START_STEP_S)
        pick = rng.choice(run)
        chosen.append(pick)
        free = pick + WINDOW_S
    return chosen


def place_windows(patient: dict, band: np.ndarray | None, display: np.ndarray | None) -> dict:
    """Every start on the 1 s grid is checked against the rules, and windows are placed among the valid starts by
    ``choose_starts``. ``band`` None checks the source rules only (the reference count of what the key rules cost)."""
    duration = patient["n_samples"] / FS
    marks = marks_of(patient["events"])
    runs = runs_of(patient["events"], duration)
    first_failure: Counter = Counter()
    checks = {}
    for start in range(0, int(duration) - WINDOW_S + 1, START_STEP_S):
        rule = source_rule(marks, runs, start)
        check = None
        if rule is None and band is not None:
            check = key_check(band, display, marks, start)
            rule = next((k for k in KEY_RULES if check[k]), None)
        first_failure[rule or "kept"] += 1
        if rule is None:
            checks[start] = check
    tag = "source" if band is None else "full"
    placed = []
    for start in choose_starts(sorted(checks), f"{SEED}:place:{tag}:{patient['patient']}"):
        inside = marks[(marks >= start) & (marks < start + WINDOW_S)]
        placed.append({"start": start, "marks": [round(float(t - start), 3) for t in inside], "check": checks[start]})
    return {"placed": placed, "first_failure": dict(first_failure), "runs": runs}


def patient_windows(work: Path, patient: dict) -> dict:
    """Both placements of one patient (source rules only, and all rules)."""
    if not patient["has_samples"]:
        return {"source_only": [], "placed": [], "first_failure": {}, "runs": []}
    samples = load_samples(work, patient)
    bip = bipolar(samples)
    band = bandpass(bip, *CORR_BAND_HZ)
    display = bandpass(bip, DISPLAY_HP_HZ, None)
    source_only = place_windows(patient, None, None)["placed"]
    full = place_windows(patient, band, display)
    return {"source_only": source_only, **full}


# --------------------------------------------------------------------------------------
# Scoring, blind policies and cheap detectors
# --------------------------------------------------------------------------------------
def matches(predicted, key, tolerance: float = TOLERANCE_S + ROUNDING_S) -> int:
    """Size of the maximum one-to-one matching within ``tolerance``; on a line, the two-pointer greedy is optimal."""
    p, k = sorted(predicted), sorted(key)
    i = j = n = 0
    while i < len(p) and j < len(k):
        if abs(p[i] - k[j]) <= tolerance:
            n, i, j = n + 1, i + 1, j + 1
        elif p[i] < k[j]:
            i += 1
        else:
            j += 1
    return n


def f1_of(predicted, key) -> float:
    total = len(predicted) + len(key)
    return 2 * matches(predicted, key) / total if total else 1.0


def passes(predicted, key, rule: str) -> bool:
    if rule == "tasks":
        return f1_of(predicted, key) >= F1_PASS
    pairs = matches(predicted, key)
    return pairs == len(key) and len(predicted) - pairs <= max(1, len(key) // STRICT_MARKS_PER_EXTRA)


def spaced(n: int, phase: float = 0.5) -> list[float]:
    """``n`` evenly spaced times over [EDGE_S, 60 - EDGE_S], at ``phase`` of each slot."""
    span = WINDOW_S - 2 * EDGE_S
    return [round(EDGE_S + span * (k + phase) / n, 3) for k in range(n)]


BLIND = (
    "spaced_quantile_count",
    "spaced_true_count",
    "uniform_true_count",
    "position_prior",
    "position_prior_true_count",
    "position_prior_true_count_plus_allowance",
)


def position_prior(positions: list[float], n: int) -> list[float]:
    """The centres of the ``n`` most frequent 0.4 s bins of ``positions`` (ties: the earlier bin), sorted."""
    counts = np.histogram(positions, bins=PRIOR_BINS, range=(0, WINDOW_S))[0]
    top = sorted(sorted(range(PRIOR_BINS), key=lambda k: (-counts[k], k))[:n])
    width = WINDOW_S / PRIOR_BINS
    return [round((k + 0.5) * width, 3) for k in top]


def blind_lists(window: dict, counts: list[int], positions: list[float]) -> dict[str, list[list[float]]]:
    """Five guesses per blind policy; the first is the pass@1 guess. ``counts`` and ``positions`` are the mark counts
    and mark times of other patients' windows.

    - spaced_quantile_count: even spacing at the 50/30/70/10/90th percentile count;
    - spaced_true_count: told the count, even spacing at five phases;
    - uniform_true_count: told the count, five seeded uniform lists;
    - position_prior: the most frequent mark positions, at the five percentile counts;
    - position_prior_true_count: told the count, the most frequent positions, then four lists each shifted by
      -0.4, -0.2, +0.2 and +0.4 s;
    - position_prior_true_count_plus_allowance: told the count, the most frequent positions for the count plus the
      strict rule's allowance of unpaired times (max(1, n // 4)), then the same four shifts."""
    n = len(window["marks"])
    quantile_counts = [max(1, round(float(np.percentile(counts, q)))) for q in QUANTILES]
    rng = random.Random(f"{SEED}:uniform:{window['patient']}:{window['start']}")
    uniform = [sorted(round(rng.uniform(EDGE_S, WINDOW_S - EDGE_S), 3) for _ in range(n)) for _ in range(5)]
    prior = position_prior(positions, n)
    prior_extra = position_prior(positions, n + max(1, n // STRICT_MARKS_PER_EXTRA))
    return {
        "spaced_quantile_count": [spaced(c) for c in quantile_counts],
        "spaced_true_count": [spaced(n, phase) for phase in PHASES],
        "uniform_true_count": uniform,
        "position_prior": [position_prior(positions, c) for c in quantile_counts],
        "position_prior_true_count": [[round(t + d, 3) for t in prior] for d in SHIFTS],
        "position_prior_true_count_plus_allowance": [[round(t + d, 3) for t in prior_extra] for d in SHIFTS],
    }


def detector_score(samples: np.ndarray, detector: str) -> np.ndarray:
    """A per-sample saliency series for the 60 s window: each bipolar channel (3-45 Hz) is turned into a feature,
    divided by its median, and the three largest channels are averaged and smoothed over 20 ms."""
    y = bandpass(bipolar(samples), *DETECTOR_BAND_HZ)
    if detector == "amplitude":
        feature = np.abs(y)
    elif detector == "line_length":
        steps = np.abs(np.diff(y, axis=1, prepend=y[:, :1]))
        kernel = np.ones(round(0.08 * FS))
        feature = np.stack([np.convolve(s, kernel, mode="same") for s in steps])
    else:  # nonlinear energy (Teager-Kaiser) operator, a template-free spike detector
        feature = np.zeros_like(y)
        feature[:, 1:-1] = np.abs(y[:, 1:-1] ** 2 - y[:, :-2] * y[:, 2:])
    feature = feature / np.maximum(np.median(feature, axis=1, keepdims=True), 1e-9)
    top = np.sort(feature, axis=0)[-3:].mean(0)
    return np.convolve(top, np.ones(10) / 10, mode="same")


def detect(score: np.ndarray, threshold: float) -> list[float]:
    peaks, _ = find_peaks(score, height=threshold, distance=round(DETECTOR_GAP_S * FS))
    return [round(p / FS, 3) for p in peaks]


def tune_detectors(windows: list[dict]) -> dict:
    """Per detector and rule, the threshold with the most passes on ``windows`` (ties: the lowest threshold)."""
    tuned = {}
    for detector in DETECTORS:
        tuned[detector] = {}
        for rule in RULES_SCORED:
            hits = [
                sum(passes(w["detections"][detector][k], w["marks"], rule) for w in windows)
                for k in range(len(THRESHOLDS))
            ]
            k = int(np.argmax(hits))
            tuned[detector][rule] = {"threshold": THRESHOLDS[k], "train_passes": int(hits[k])}
    return tuned


# --------------------------------------------------------------------------------------
# Overview plot
# --------------------------------------------------------------------------------------
def overview_png(samples: np.ndarray) -> bytes:
    """Grayscale PNG: three stacked 20 s rows, each the 19 bipolar channels (1 Hz high-pass) at 3.5 uV per pixel,
    with 1 s gridlines and second labels. Nothing in it depends on the key."""
    y = bandpass(bipolar(samples), DISPLAY_HP_HZ, None)
    rows = WINDOW_S // PLOT_ROW_S
    row_h = PLOT_TOP + PLOT_TRACE_GAP * len(PAIRS) + PLOT_ROW_GAP
    width = PLOT_LEFT + PLOT_ROW_S * PLOT_PX_PER_S + 10
    image = Image.new("L", (width, rows * row_h), 255)
    draw = ImageDraw.Draw(image)
    for row in range(rows):
        top = row * row_h + PLOT_TOP
        bottom = top + PLOT_TRACE_GAP * len(PAIRS)
        for s in range(PLOT_ROW_S + 1):
            x = PLOT_LEFT + s * PLOT_PX_PER_S
            draw.line([(x, top - 6), (x, bottom)], fill=215)
            draw.text((x + 2, top - 16), f"{row * PLOT_ROW_S + s}", fill=0)
        for k, (a, b) in enumerate(PAIRS):
            base = top + PLOT_TRACE_GAP * k + PLOT_TRACE_GAP // 2
            draw.text((4, base - 6), f"{a}-{b}", fill=0)
            seg = y[k, row * PLOT_ROW_S * FS : (row + 1) * PLOT_ROW_S * FS]
            limit = 2 * PLOT_TRACE_GAP
            # Negative up, as in clinical EEG display.
            offsets = np.clip(seg / PLOT_UV_PER_PX, -limit, limit)
            points = [(PLOT_LEFT + i * PLOT_PX_PER_S / FS, base + float(offsets[i])) for i in range(0, len(seg), 2)]
            draw.line(points, fill=0)
        draw.text((4, bottom + 4), "s", fill=0)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=False)
    return buffer.getvalue()


def npy_bytes(samples: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, np.ascontiguousarray(samples, dtype=np.int16), allow_pickle=False)
    return buffer.getvalue()


# --------------------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------------------
def cap(windows: list[dict], patient: str) -> list[dict]:
    """A seeded sample of at most CAP_PER_PATIENT windows, kept in time order."""
    if len(windows) <= CAP_PER_PATIENT:
        return windows
    keep = sorted(random.Random(f"{SEED}:cap:{patient}").sample(range(len(windows)), CAP_PER_PATIENT))
    return [windows[k] for k in keep]


def assign_splits(windows_per_patient: dict[str, int]) -> dict[str, str]:
    """Patients ordered by window count (most first; ties in seeded order) and cut into blocks of ten; each block,
    shuffled with the seed, gives its first half to test and the rest to train, so both splits get patients with many
    and with few windows. While swapping one test and one train patient of the same block brings the test split closer
    to half the tasks (rounded down), the best such swap is made: the one that comes closest, then the one whose test
    patient sits latest in its shuffled block, then the one whose train patient sits earliest, then the earliest block."""

    def tie(p: str) -> str:
        return hashlib.sha256(f"{SEED}:split:{p}".encode()).hexdigest()

    order = sorted(windows_per_patient, key=lambda p: (-windows_per_patient[p], tie(p)))
    rng = random.Random(f"{SEED}:split")
    blocks = []
    for b in range(0, len(order), SPLIT_BLOCK):
        block = order[b : b + SPLIT_BLOCK]
        rng.shuffle(block)
        blocks.append(block)
    split_of = {p: "test" if k < len(block) // 2 else "train" for block in blocks for k, p in enumerate(block)}
    half = sum(windows_per_patient.values()) // 2
    while True:
        test = sum(n for p, n in windows_per_patient.items() if split_of[p] == "test")
        swaps = [
            (abs(test - windows_per_patient[p] + windows_per_patient[q] - half), -i, j, b, p, q)
            for b, block in enumerate(blocks)
            for i, p in enumerate(block)
            for j, q in enumerate(block)
            if split_of[p] == "test" and split_of[q] == "train"
        ]
        best = min(swaps, default=None)
        if best is None or best[0] >= abs(test - half):
            return split_of
        split_of[best[4]], split_of[best[5]] = "train", "test"


def task_id(source_id: str) -> str:
    return hashlib.sha1(f"{SEED}:{source_id}".encode()).hexdigest()[:12]


def select(work: Path, patients: list[dict], workers: int) -> dict:
    """Every step from the staged patients to task rows, with the counts removed at each step."""
    with ThreadPoolExecutor(workers) as pool:
        placements = dict(zip([p["patient"] for p in patients], pool.map(lambda p: patient_windows(work, p), patients)))
    by_id = {p["patient"]: p for p in patients}
    first_failure: Counter = Counter()
    for placement in placements.values():
        first_failure.update(placement["first_failure"])
    source_only = sum(len(v["source_only"]) for v in placements.values())
    placed = []
    for pid in sorted(placements):
        for w in placements[pid]["placed"]:
            placed.append({"patient": pid, **w})
    capped = []
    for pid in sorted(placements):
        capped += cap([w for w in placed if w["patient"] == pid], pid)

    blind_hits = {rule: {name: {"pass1": 0, "pass5": 0} for name in BLIND} for rule in RULES_SCORED}
    kept, guessable = [], []
    for w in capped:
        others = [o for o in capped if o["patient"] != w["patient"]]
        guesses = blind_lists(w, [len(o["marks"]) for o in others], [t for o in others for t in o["marks"]])
        passed_by = []
        for rule in RULES_SCORED:
            for name, lists in guesses.items():
                hits = [passes(g, w["marks"], rule) for g in lists]
                blind_hits[rule][name]["pass1"] += hits[0]
                blind_hits[rule][name]["pass5"] += any(hits)
                if any(hits):
                    passed_by.append(f"{rule}/{name}")
        if passed_by:
            guessable.append(
                {"source_id": f"{w['patient']}/{w['start']:04d}", "marks": w["marks"], "passed_by": passed_by}
            )
        else:
            kept.append(w)

    windows_per_patient = Counter(w["patient"] for w in kept)
    split_of = assign_splits(dict(windows_per_patient))
    samples_cache: dict[str, np.ndarray] = {}
    for w in kept:
        if w["patient"] not in samples_cache:
            samples_cache = {w["patient"]: load_samples(work, by_id[w["patient"]])}
        a = w["start"] * FS
        w["samples"] = samples_cache[w["patient"]][:, a : a + WINDOW]
        w["split"] = split_of[w["patient"]]
        scores = {d: detector_score(w["samples"], d) for d in DETECTORS}
        w["detections"] = {d: [detect(scores[d], t) for t in THRESHOLDS] for d in DETECTORS}
    tuned = tune_detectors([w for w in kept if w["split"] == "train"])
    for w in kept:
        w["solved"] = {
            rule: {
                d: passes(w["detections"][d][THRESHOLDS.index(tuned[d][rule]["threshold"])], w["marks"], rule)
                for d in DETECTORS
            }
            for rule in RULES_SCORED
        }
    funnel = {
        "grid_starts": sum(first_failure.values()),
        "first_failure": {r: first_failure.get(r, 0) for r in (*RULES, "kept")},
        "patients": len(patients),
        "patients_with_samples": sum(p["has_samples"] for p in patients),
        "placed_source_rules_only": source_only,
        "placed": len(placed),
        "cap": len(placed) - len(capped),
        "capped": len(capped),
        "guessable": len(capped) - len(kept),
        "tasks": len(kept),
    }
    return {
        "tasks": kept,
        "funnel": funnel,
        "blind_hits": blind_hits,
        "guessable": guessable,
        "tuned": tuned,
        "split_of": split_of,
        "placements": {
            pid: {
                "source_only_starts": [w["start"] for w in v["source_only"]],
                "placed_starts": [w["start"] for w in v["placed"]],
                "first_failure": v["first_failure"],
                "runs": v["runs"],
            }
            for pid, v in placements.items()
        },
    }


def task_row(w: dict, patient: dict) -> dict:
    source_id = f"{w['patient']}/{w['start']:04d}"
    check = w["check"]
    return {
        "task_id": task_id(source_id),
        "source_id": source_id,
        "group_id": w["patient"],
        "case_id": w["patient"],
        "split": w["split"],
        "question": QUESTION,
        "answer": json.dumps(w["marks"]),
        "task_file": npy_bytes(w["samples"]),
        "task_file_name": TASK_FILE,
        "channels_txt": CHANNELS_TXT,
        "overview_png": overview_png(w["samples"]),
        "ied_times_s": w["marks"],
        "n_ied": len(w["marks"]),
        "window_start_s": float(w["start"]),
        "state": state_at(patient["events"], w["start"]),
        "sex": patient["sex"],
        "age": patient["age"],
        "min_mark_amplitude_uv": float(min(check["best_amplitudes_uv"])),
        "template_channel": check["template_channel"],
        "min_mark_corr": float(min(check["mark_corr"])),
        "top_candidate_corr": None if check["top_candidate"] is None else float(check["top_candidate"][0]),
        "key_check_literal": bool(check["literal"]),
        **{f"{d}_solved": w["solved"]["tasks"][d] for d in DETECTORS},
        "cheap_solved": any(w["solved"]["tasks"].values()),
        **{f"{d}_solved_strict": w["solved"]["strict"][d] for d in DETECTORS},
        "cheap_solved_strict": any(w["solved"]["strict"].values()),
        "zip_entry": patient["zip_name"],
        "zip_entry_crc32": f"{patient['crc32']:08x}",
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
        "channels_txt": Value("string"),
        "overview_png": Value("binary"),
        "ied_times_s": List(Value("float64")),
        "n_ied": Value("int32"),
        "window_start_s": Value("float64"),
        "state": Value("string"),
        "sex": Value("string"),
        "age": Value("int32"),
        "min_mark_amplitude_uv": Value("float64"),
        "template_channel": Value("string"),
        "min_mark_corr": Value("float64"),
        "top_candidate_corr": Value("float64"),
        "key_check_literal": Value("bool"),
        **{f"{d}_solved": Value("bool") for d in DETECTORS},
        "cheap_solved": Value("bool"),
        **{f"{d}_solved_strict": Value("bool") for d in DETECTORS},
        "cheap_solved_strict": Value("bool"),
        "zip_entry": Value("string"),
        "zip_entry_crc32": Value("string"),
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
    """Write each split in rank order, in shards of at most about 450 MB of task files, and summarise it."""
    from datasets import Dataset

    columns = features()
    (out / CONFIG).mkdir(parents=True)
    summary = {}
    for split in SPLITS:
        members = sorted((r for r in rows if r["split"] == split), key=lambda r: r["rank"])
        size = sum(len(r["task_file"]) + len(r["overview_png"]) for r in members)
        shards = max(1, math.ceil(size / SHARD_BYTES))
        per = math.ceil(len(members) / shards)
        for k in range(shards):
            part = members[k * per : (k + 1) * per]
            Dataset.from_dict({key: [r[key] for r in part] for key in columns}, features=columns).to_parquet(
                out / CONFIG / f"{split}-{k:05d}-of-{shards:05d}.parquet"
            )
        counts = [r["n_ied"] for r in members]
        summary[split] = {
            "tasks": len(members),
            "patients": len({r["group_id"] for r in members}),
            "patient_ids": sorted({r["group_id"] for r in members}),
            "shards": shards,
            "ied": {"total": sum(counts), "min": min(counts), "median": float(np.median(counts)), "max": max(counts)},
            "by_state": dict(sorted(Counter(r["state"] for r in members).items())),
            "file_bytes": {
                "eeg_npy_max": max(len(r["task_file"]) for r in members),
                "overview_png_max": max(len(r["overview_png"]) for r in members),
                "total": size,
            },
            "key_check_literal": sum(r["key_check_literal"] for r in members),
            **{f"{d}_solved": sum(r[f"{d}_solved"] for r in members) for d in (*DETECTORS, "cheap")},
            **{f"{d}_solved_strict": sum(r[f"{d}_solved_strict"] for r in members) for d in (*DETECTORS, "cheap")},
        }
        print(f"{split}: { ({k: v for k, v in summary[split].items() if k != 'patient_ids'}) }", flush=True)
    return summary


def settings() -> dict:
    return {
        "seed": SEED,
        "fs": FS,
        "channels": CHANNELS,
        "pairs": [f"{a}-{b}" for a, b in PAIRS],
        "window_s": WINDOW_S,
        "start_step_s": START_STEP_S,
        "ied": [MIN_IED, MAX_IED],
        "edge_s": EDGE_S,
        "run_pad_s": RUN_PAD_S,
        "min_spacing_s": MIN_SPACING_S,
        "cap_per_patient": CAP_PER_PATIENT,
        "key_check": {
            "corr_band_hz": list(CORR_BAND_HZ),
            "display_highpass_hz": DISPLAY_HP_HZ,
            "half_s": HALF_S,
            "amp_half_s": AMP_HALF_S,
            "align_s": ALIGN_S,
            "exclude_s": EXCLUDE_S,
            "candidate_gap_s": CANDIDATE_GAP_S,
            "corr_floor": CORR_FLOOR,
            "min_amplitude_uv": MIN_AMPLITUDE_UV,
        },
        "scoring": {
            "tolerance_s": TOLERANCE_S,
            "rounding_s": ROUNDING_S,
            "f1_pass": F1_PASS,
            "strict_marks_per_extra": STRICT_MARKS_PER_EXTRA,
        },
        "blind": {
            "policies": list(BLIND),
            "quantiles": list(QUANTILES),
            "phases": list(PHASES),
            "prior_bins": PRIOR_BINS,
            "prior_shifts_s": list(SHIFTS),
        },
        "detectors": {"band_hz": list(DETECTOR_BAND_HZ), "gap_s": DETECTOR_GAP_S, "thresholds": list(THRESHOLDS)},
        "split_block": SPLIT_BLOCK,
        "stage": stage_settings(),
    }


def provenance(article: dict, entries: list[dict]) -> dict:
    return {
        "figshare_article": ARTICLE_ID,
        "figshare_version": ARTICLE_VERSION,
        "doi": article["doi"],
        "licence": article["license"],
        "published": article["published_date"],
        "file": {"id": FILE_ID, "name": FILE_NAME, "size": FILE_SIZE, "md5": FILE_MD5},
        "entry_list_sha256": ENTRY_LIST_SHA256,
        "entries": [{k: e[k] for k in ("name", "crc32", "compressed", "size")} for e in entries],
        "paper": "https://doi.org/10.1038/s41597-025-04572-1",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }


def assemble(work: Path, out: Path, article: dict, entries: list[dict], workers: int) -> dict:
    if out.exists():
        raise SystemExit(f"{out} exists; remove it or pass another --out")
    patients = load_stage(work, entries)
    chosen = select(work, patients, workers)
    by_id = {p["patient"]: p for p in patients}
    rows = [task_row(w, by_id[w["patient"]]) for w in chosen["tasks"]]
    rank_rows(rows)
    out.mkdir(parents=True)
    summary = write_splits(out, rows)
    report = {
        "config": CONFIG,
        "splits": summary,
        "funnel": chosen["funnel"],
        "rule_order": list(RULES),
        "blind_hits": chosen["blind_hits"],
        "guessable": chosen["guessable"],
        "detectors": chosen["tuned"],
        "split_membership": {s: sorted(p for p, x in chosen["split_of"].items() if x == s) for s in SPLITS},
        "patients": {
            p["patient"]: {
                "sex": p["sex"],
                "age": p["age"],
                "marks": p["marks"],
                "max_abs_uv": p["max_abs_uv"],
                "n_samples": p["n_samples"],
                "samples_sha256": p["samples_sha256"],
                **chosen["placements"][p["patient"]],
                "tasks": sum(r["group_id"] == p["patient"] for r in rows),
            }
            for p in patients
        },
        "provenance": provenance(article, entries),
        "settings": settings(),
    }
    (out / "build_report.json").write_text(json.dumps(report, indent=1, sort_keys=True))
    return report


# --------------------------------------------------------------------------------------
# Dataset card
# --------------------------------------------------------------------------------------
CARD = Template("""---
license: cc-by-4.0
language:
- en
pretty_name: ied-eeg-events
size_categories:
- n<1K
task_categories:
- time-series-classification
tags:
- eeg
- epilepsy
- interictal-epileptiform-discharges
- spike-detection
- verifiers
configs:
- config_name: tasks
  data_files:
  - split: train
    path: tasks/train-*.parquet
  - split: test
    path: tasks/test-*.parquet
---

# ied-eeg-events

Each row is one 60 s window of clinical scalp EEG from a patient evaluated for epilepsy. The agent gets three files:
`eeg.npy` (int16 microvolts, 29 channels by 30,000 samples at 500 Hz), `channels.txt` (the row names) and
`overview.png` (a grayscale plot of the window in a bipolar montage, with no marks). The task is to list the time of
every interictal epileptiform discharge (IED) in the window. The key is the set of IEDs that the source's experts
marked. It is what the `ied-eeg-events` [Verifiers](https://github.com/PrimeIntellect-ai/verifiers) environment
serves, under two pass rules over the same rows: `tasks` passes when the listed times and the key pair one-to-one
within 0.2 s with F1 >= 0.8, and `strict` passes when every mark is paired and at most max(1, floor(k / 4)) listed
times are left unpaired, for k marks in the window (1 for k up to 7, 2 for 8 to 11, 3 for 12 to 15).

$tasks tasks from $patients patients: $split_line.

## Source and licence

The recordings are the vEpiSet dataset: Lin, N. et al., "An EEG dataset for interictal epileptiform discharge with
spatial distribution information", figshare,
[10.6084/m9.figshare.28069568.v2](https://doi.org/10.6084/m9.figshare.28069568.v2) (version 2, published
$published), released under CC BY 4.0. The data descriptor is Lin, N., Zheng, M., Li, L., et al., *Scientific Data*
12, 229 (2025), [10.1038/s41597-025-04572-1](https://doi.org/10.1038/s41597-025-04572-1). 84 patients of Peking
Union Medical College Hospital each contribute 20 minutes of continuous long-term video-EEG (Nihon Kohden, 19 10-20
electrodes plus T1, T2, A1, A2, two ECG and four deltoid EMG leads, 500 Hz). The authors band-passed the data
0.1-70 Hz with a 50 Hz notch. This derivative is released under CC BY 4.0 with attribution; please cite both works.

The figshare file is one zip (`$file_name`, $file_size bytes, MD5 `$file_md5`). The build reads its central
directory and each patient's MAT file with HTTP range requests, and checks each file's CRC-32 against the directory;
the list of entries is pinned by SHA-256 (`$entry_sha`).

**Changes made:** the samples were converted from volts to microvolts, rounded to the nearest integer and stored as
int16 (the rounding error is at most 0.5 uV; the largest absolute value in the 84 source records is $max_uv uV). Each
task holds one 60 s slice of the 29 channels, unfiltered beyond the authors' preprocessing. The overview plot shows
the 19 bipolar channels high-passed at 1 Hz. Times are in seconds from the window start. Each `eeg.npy` is
$npy_bytes bytes: 60 s of 29 channels at 500 Hz in int16 cannot be smaller, so it exceeds the 1 MB that the build
guidelines set for a task file (dropping the six polygraphic rows would give 1.38 MB; they were kept).

## How the key is made

The MAT files hold the marks of version 2 of the dataset: an expert's initial clinical marks, which an epilepsy
specialist and an EEG technologist then reassessed independently, with a third EEG expert deciding disagreements
(paper, "EEG annotation"). Version 2 deleted 31 atypical marks and changed 6 annotations (one mark moved by 0.1 s
and five run-end markers moved by 1 to 2 s). Each mark ('!') is one spike, sharp wave
or spike-and-wave complex at 2 ms resolution. Periodic or continuous discharges faster than 1 Hz carry no
per-discharge marks, only a '!start' and a '!end'. The key of a window is every '!' mark inside it, in seconds from the
window start.

The paper lists the channels in another order than the MAT rows. The rows follow the Nihon Kohden order (Fp1 Fp2 F3
F4 C3 C4 P3 P4 O1 O2 F7 F8 T3 T4 T5 T6 Fz Cz Pz T1 T2 A1 A2): every channel correlates most with its 10-20
neighbours, T1 with A1 and T2 with A2, and C3 + C4 is near zero (median absolute value about 1 uV, against tens of
uV in C3), so the recording reference is the C3/C4 average. The last six rows all carry the cardiac rhythm, and
which of them are ECG and which EMG could not be checked, so they are named POL1 to POL6.

## Windows and rules

Windows are 60 s long, start on whole seconds and do not overlap. Every whole-second start of each record is checked
against the rules below. The record is then scanned forward: at the first valid start not covered by a placed window,
the run of consecutive valid starts beginning there (at most 60 of them) is found and the window starts at a seeded
uniform choice within it. Always taking the earliest valid start would place a few more windows, but the mark that
makes such a window valid then sits just inside its end (half of the windows had a mark in their last 2 s, a position
a blind guess could learn). A window must pass, in this order:

1. it lies more than 2 s from every periodic run ('!start' to '!end'), whose discharges are not marked one by one;
1. it holds $min_ied to $max_ied marks;
1. no mark lies within 0.5 s of either edge, inside or outside the window;
1. its marks are at least 0.42 s apart, so no time lies within 0.2 s of two marks;
1. its weakest mark is at least 40 uV peak-to-peak (within 100 ms, 1 Hz high-pass) on its best bipolar channel;
1. the key-consistency check passes.

**Key-consistency check.** The 19 bipolar channels are band-passed 1-35 Hz. The template is the mean 300 ms
multichannel segment centred on the window's marks. Each mark scores its correlation with the template of the
window's other marks (best within 40 ms) and its peak-to-peak amplitude on the template's largest channel. Every
local maximum of the sliding template correlation more than 0.3 s from every mark is an unmarked candidate, scored
the same way against the full template. The window is dropped when some candidate with a correlation of at least 0.5
scores at or above some mark on both correlation and amplitude: then the window holds an unmarked event that looks at
least as much like the marked discharges as one of them does, and the key cannot be told apart from a reading
threshold. The 0.5 floor is the upper quartile of the marks' own correlation with their window's other marks (median
0.39) and lies above 98% of unmarked peaks; without it, a window whose marks differ in shape loses to background
peaks, which dropped two thirds of the windows and most windows with more than two marks.

The floor relaxes the rule as first written, which drops a window when any unmarked candidate, whatever its
correlation, scores at or above some mark on both measures. The column `key_check_literal` is True for the tasks that
also pass that literal rule: $literal_line. Filter on it to use the literal-rule
subset.

Each patient keeps at most $cap windows (a seeded sample when more are placed).

## Guessable windows are dropped

A window is dropped if a blind policy passes it under either rule at pass@1 or with any of five guesses. Each
policy learns only from other patients' windows: even spacing at the 50th, 30th, 70th, 10th and 90th percentile mark
count; told the true count, even spacing at five phases; told the true count, five seeded uniform lists; the most
frequent mark positions (0.4 s bins) at the five percentile counts; told the true count, the most frequent positions
and the same list shifted by -0.4, -0.2, +0.2 and +0.4 s; told the true count, the most frequent positions for the
count plus the `strict` allowance of max(1, floor(k / 4)) unpaired times, with the same shifts. $blind_line $guessable_line

## Cheap-detector flags

Three short detectors read each task's `eeg.npy` as an agent would: the 19 bipolar channels band-passed 3-45 Hz, a
per-channel feature divided by its median, the mean of the three largest channels, smoothed over 20 ms, and peaks
above a threshold at least 0.5 s apart. The features are the absolute amplitude (`amplitude_solved`), the line length
over 80 ms (`line_length_solved`) and the nonlinear (Teager-Kaiser) energy (`spike_detector_solved`). Each threshold
is tuned on the train split, separately for the `tasks` rule (`*_solved`) and the `strict` rule (`*_solved_strict`).
`cheap_solved` and `cheap_solved_strict` are the unions. Flagged tasks stay in `tasks`.

$detector_table

## Counts

Every 1 s grid start of every record, by the first rule it breaks:

$grid_table

$funnel_table

$size_line

## Splits

Split by patient, seeded, train and test only, with half the tasks (rounded down) in test as near as whole patients
allow: the patients are ordered by window count and cut into blocks of ten, each shuffled block gives its first half to
test and the rest to train, and then single swaps of a test and a train patient within a block are made while one
brings the test split closer to half. Both splits hold patients with many and with few windows. There is no
validation split. `build_report.json` lists the patients of each split. Several windows come from one patient, so
`case_id` is the patient.

$split_table

## Columns

$column_table

## Usage

```python
from datasets import load_dataset

tasks = load_dataset("__REPO_ID__", "tasks", split="test")
row = tasks[0]  # row["task_file"] (eeg.npy bytes), row["channels_txt"], row["overview_png"], row["answer"]
```

## Baselines

No full model evaluation has been run on these tasks; three pilot runs covered 12 test tasks (see the environment
README). Rates below are from fixed policies and scripts.

$baselines

## Limitations

- Agreement between experts on IEDs is modest. The key is one adjudicated reading; the consistency check removes the
  windows where an unmarked look-alike scores above a marked discharge, but it cannot find every missing or doubtful
  mark. A blinded audit of 12 windows by three reviewers confirmed 2 unmarked discharges against 29 marks, and
  about 0.2 to 0.35 real discharges per window are likely unmarked; that is why `strict` allows max(1, floor(k / 4))
  unpaired times instead of an exact list. Under an exact match a reader who listed every mark plus the two confirmed
  discharges would fail 2 of those 12 windows; under `strict` that reader passes all 12.
- The check uses a template from the window's own marks, so windows with discharges of several shapes or fields are
  more often dropped, and the kept windows lean toward stereotyped foci.
- Several windows come from one patient ($tasks tasks from $patients patients), so report intervals clustered by
  `case_id`.
- The source marks a brief spike-and-wave or polyspike burst once, not complex by complex (reviewed test windows
  `DA00100W/1250`, `DA00103N/0836` and `DA00103A/0397`), and gives periodic runs faster than 1 Hz only a '!start'
  and '!end'. Where annotators did mark complexes 0.42 s apart or closer, rule 4 dropped the window. The prompt says
  so: a brief burst usually carries one mark and no two marks are closer than 0.42 s. Some kept windows have marks
  0.43 to 0.56 s apart, so a burst marked complex by complex is not ruled out. Which complex carries the mark is not
  fixed: an automatic measure over all marks puts it on the first complex in about half and on the largest in about
  half of the single-mark bursts, so the prompt names no convention.
- Mark positions are close to uniform over the window but not exactly: the first 6 s hold about 16% of the marks.
  Blind policies built on the most frequent positions of other patients pass no kept window (the guess filter drops
  the one they pass); the in-sample train position prior passes one train window under `tasks`.
- Which polygraphic row is ECG and which EMG is unknown.
- No full model evaluation has been run; three pilot runs covered 12 test tasks.

Built by `generators/ied-eeg-events/build_dataset.py` (seed `$seed`). `build_report.json` records the settings, the
funnel, every patient's placed windows, the split of every patient, the tuned detector thresholds and the source pins.
""")

COLUMN_DOCS = [
    ("`task_id`", "opaque id: first 12 hex digits of SHA-1 of the build seed and `source_id`"),
    ("`source_id`", "`<patient>/<window start in s, 4 digits>`"),
    ("`group_id`, `case_id`", "the patient (no patient is in two splits; cluster intervals by `case_id`)"),
    ("`rank`", "position in the split's seeded order"),
    ("`question`", "the prompt text; the environment appends the chosen rule's pass rule and a workspace note"),
    ("`answer`", "the content of the expected `Answer:` line: the key times in s, 3 decimals"),
    ("`task_file`, `task_file_name`", "the `eeg.npy` bytes (int16 uV, shape (29, 30000)) and its name"),
    ("`channels_txt`", "the text of `channels.txt`, one channel name per line in row order"),
    ("`overview_png`", "the bytes of `overview.png`"),
    ("`ied_times_s`, `n_ied`", "the key: IED times (s from the window start) and their number"),
    ("`window_start_s`", "window start in the patient's 20 min record"),
    ("`state`", "the source's wake/sleep state over the window (`Waking`, `Sleeping`, `mixed` or `unknown`)"),
    ("`sex`, `age`", "from the source's `base_info.csv`"),
    ("`min_mark_amplitude_uv`", "the weakest mark's peak-to-peak amplitude on its best bipolar channel"),
    ("`template_channel`, `min_mark_corr`, `top_candidate_corr`", "key-consistency check measures"),
    ("`key_check_literal`", "True when the window also passes the key-consistency check with no correlation floor"),
    ("`amplitude_solved`, `line_length_solved`, `spike_detector_solved`, `cheap_solved`", "detector flags, `tasks`"),
    ("`*_solved_strict`, `cheap_solved_strict`", "detector flags, `strict`"),
    ("`zip_entry`, `zip_entry_crc32`", "provenance: the MAT file in the figshare zip and its CRC-32"),
]

RULE_LABELS = {
    "run_overlap": "1. within 2 s of a periodic run",
    "ied_count": f"2. fewer than {MIN_IED} or more than {MAX_IED} marks",
    "edge_mark": "3. a mark within 0.5 s of an edge",
    "mark_spacing": "4. two marks closer than 0.42 s",
    "weak_mark": "5. weakest mark under 40 uV",
    "key_consistency": "6. key-consistency check fails",
    "kept": "passes every rule",
}


def markdown_table(header: list[str], rows: list[list]) -> str:
    """A table with padded columns (text left-aligned, numbers right-aligned)."""
    cells = [[str(x) for x in row] for row in [header, *rows]]
    numeric = [all(isinstance(row[k], (int, float)) for row in rows) for k in range(len(header))]
    widths = [max(3, *(len(row[k]) for row in cells)) for k in range(len(header))]

    def line(row: list[str]) -> str:
        return "| " + " | ".join(c.rjust(w) if n else c.ljust(w) for c, w, n in zip(row, widths, numeric)) + " |"

    rule = "| " + " | ".join("-" * (w - 1) + ":" if n else "-" * w for w, n in zip(widths, numeric)) + " |"
    return "\n".join([line(cells[0]), rule, *(line(row) for row in cells[1:])])


def size_line(report: dict, out: Path) -> str:
    parquet = {s: sum(f.stat().st_size for f in (out / CONFIG).glob(f"{s}-*.parquet")) for s in SPLITS}

    def mb(n: int) -> str:
        return f"{n / 1e6:.0f} MB"

    files = sum(report["splits"][s]["file_bytes"]["total"] for s in SPLITS)
    return (
        f"The dataset is {mb(sum(parquet.values()))} of parquet ("
        + ", ".join(f"{s} {mb(parquet[s])}" for s in SPLITS)
        + f"); the task files inside it total {mb(files)} (1 MB = 10^6 bytes)."
    )


def dataset_card(report: dict, baselines: dict | None, out: Path) -> str:
    funnel, splits = report["funnel"], report["splits"]
    grid_table = markdown_table(
        ["1 s grid starts", "starts"],
        [["all starts", funnel["grid_starts"]]]
        + [[RULE_LABELS[r], funnel["first_failure"][r]] for r in (*RULES, "kept")],
    )
    funnel_table = markdown_table(
        ["selection step", "windows"],
        [
            ["patients / with at least 2 marks", f"{funnel['patients']} / {funnel['patients_with_samples']}"],
            ["windows placed under rules 1 to 4 only (reference)", funnel["placed_source_rules_only"]],
            ["windows placed under rules 1 to 6", funnel["placed"]],
            [f"over the cap of {CAP_PER_PATIENT} per patient", funnel["cap"]],
            ["dropped as guessable", funnel["guessable"]],
            ["tasks", funnel["tasks"]],
        ],
    )
    detector_rows = []
    for d in DETECTORS:
        tuned = report["detectors"][d]
        detector_rows.append(
            [
                d.replace("_", " "),
                tuned["tasks"]["threshold"],
                *(splits[s][f"{d}_solved"] for s in SPLITS),
                tuned["strict"]["threshold"],
                *(splits[s][f"{d}_solved_strict"] for s in SPLITS),
            ]
        )
    detector_rows.append(
        [
            "any",
            "",
            *(splits[s]["cheap_solved"] for s in SPLITS),
            "",
            *(splits[s]["cheap_solved_strict"] for s in SPLITS),
        ]
    )
    detector_table = markdown_table(
        ["detector", "threshold", "train", "test", "strict threshold", "train", "test"],
        detector_rows,
    )
    split_table = markdown_table(
        ["split", "tasks", "patients", "IEDs", "IEDs per task (min / median / max)", "states"],
        [
            [
                s,
                splits[s]["tasks"],
                splits[s]["patients"],
                splits[s]["ied"]["total"],
                f"{splits[s]['ied']['min']} / {splits[s]['ied']['median']:g} / {splits[s]['ied']['max']}",
                ", ".join(f"{k} {n}" for k, n in splits[s]["by_state"].items()),
            ]
            for s in SPLITS
        ],
    )
    blind_line = " ".join(
        f"Passes among the capped windows under `{rule}` (pass@1 / any of five): "
        + "; ".join(f"{name.replace('_', ' ')} {v['pass1']} / {v['pass5']}" for name, v in hits.items())
        + "."
        for rule, hits in report["blind_hits"].items()
    )
    dropped = report["guessable"]
    guessable_line = (
        "Dropped: " + "; ".join(f"`{g['source_id']}` ({', '.join(g['passed_by'])})" for g in dropped) + "."
        if dropped
        else "No window was dropped."
    )
    provenance = report["provenance"]
    totals = {k: sum(v[k] for v in splits.values()) for k in ("tasks", "patients")}
    return CARD.substitute(
        tasks=totals["tasks"],
        patients=totals["patients"],
        split_line=", ".join(f"{s} {splits[s]['tasks']} tasks from {splits[s]['patients']} patients" for s in SPLITS),
        published=provenance["published"][:10],
        file_name=provenance["file"]["name"],
        file_size=f"{provenance['file']['size']:,}",
        file_md5=provenance["file"]["md5"],
        entry_sha=provenance["entry_list_sha256"],
        max_uv=f"{max(p['max_abs_uv'] for p in report['patients'].values()):,.0f}",
        min_ied=MIN_IED,
        max_ied=MAX_IED,
        cap=CAP_PER_PATIENT,
        blind_line=blind_line,
        guessable_line=guessable_line,
        detector_table=detector_table,
        grid_table=grid_table,
        funnel_table=funnel_table,
        size_line=size_line(report, out),
        split_table=split_table,
        column_table=markdown_table(["column", "meaning"], [list(row) for row in COLUMN_DOCS]),
        baselines=baselines["markdown"]
        if baselines
        else "Not yet measured: run `scripts/ied-eeg-events/baselines.py` and rebuild the card with `--card-only`.",
        literal_line=", ".join(f"{s} {splits[s]['key_check_literal']} of {splits[s]['tasks']}" for s in SPLITS),
        npy_bytes=f"{max(splits[s]['file_bytes']['eeg_npy_max'] for s in SPLITS):,}",
        seed=SEED,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="~/ied-eeg-events")
    parser.add_argument("--workers", type=int, default=2, help="Patients processed at a time (default 2).")
    parser.add_argument("--stage-only", action="store_true", help="Stage the source files and stop.")
    parser.add_argument("--assemble-only", action="store_true", help="Build from the stage without network access.")
    parser.add_argument("--out", help="Output directory (default <work-dir>/dataset).")
    parser.add_argument("--card-only", action="store_true", help="Rewrite the dataset card from build_report.json.")
    parser.add_argument("--baselines", help="baselines.json from scripts/ied-eeg-events/baselines.py.")
    args = parser.parse_args()
    work = Path(args.work_dir).expanduser()
    out = Path(args.out).expanduser() if args.out else work / "dataset"
    if args.card_only:
        report = json.loads((out / "build_report.json").read_text())
        baselines = json.loads(Path(args.baselines).read_text()) if args.baselines else None
        (out / "README.md").write_text(dataset_card(report, baselines, out))
        return
    article = load_article(work)
    entries = load_entries(work)
    if not args.assemble_only:
        stage_all(work, entries, args.workers)
    if args.stage_only:
        return
    report = assemble(work, out, article, entries, args.workers)
    (out / "README.md").write_text(dataset_card(report, None, out))
    print(json.dumps({k: report[k] for k in ("funnel", "blind_hits", "detectors")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
