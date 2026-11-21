# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "datasets>=4.0",
#     "numpy>=2.1",
#     "pillow>=11.0",
#     "pyarrow>=17.0",
# ]
#
# [tool.uv]
# exclude-newer = "2026-11-01T00:00:00Z"
# ///
"""Build the ``aariz-cephalometry`` dataset from the Aariz cephalometric dataset (figshare, CC BY 4.0).

A task is one lateral cephalometric radiograph. The answer is the position of all 29 Aariz landmarks in pixels of the
task image; the key is the official Aariz ground truth, the mean of the junior and the senior orthodontists' files.
The only input is ``Aariz.zip`` on figshare (2.1 GB), read member by member with HTTP range requests; its central
directory is checksum-pinned and every member is checked against its CRC-32. No login is needed.

    uv run generators/aariz-cephalometry/build_dataset.py --work-dir ~/aariz-build

Members are cached gzip-wrapped in ``<work-dir>/downloads``, so an interrupted build resumes and a rebuild needs no
network. The dataset goes to ``<work-dir>/dataset`` (or ``--out``): the task rows as parquet under ``tasks/`` (the
``tasks`` and ``strict`` configs share them and differ only in the pass threshold), the dataset card and
``build_report.json``. ``--limit N`` builds a small partial dataset (``dataset-partial``) from N images of each split.
``--baselines FILE`` puts the table written by ``scripts/aariz-cephalometry/baselines.py`` into the card, and
``--card-only`` re-renders the card of an existing build.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import multiprocessing
import platform
import shutil
import statistics
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import datasets
import numpy as np
import PIL
import pyarrow
import pyarrow.parquet
from PIL import Image

ARTICLE = "https://api.figshare.com/v2/articles/27986417"
ZIP_URL = "https://ndownloader.figshare.com/files/51041642"
"""figshare redirects every request to a signed storage URL that expires after seconds, so each range request goes
through this address again."""
ZIP_BYTES = 2_098_209_792
ZIP_MD5 = "e0bd645bca6759abdae4f199d841bda6"
"""figshare's computed MD5 of the whole archive (recorded; the build never downloads the whole archive)."""
MEMBERS_SHA256 = "87d16e025207154d816e6a06d7699d36c48eea04cca41ba12d7c051b1a7e22e3"
"""SHA-256 of the sorted ``<name> <crc32> <size>`` lines of every file in the archive's central directory. With the
CRC-32 check of each member, this pins the contents of every file the build reads."""
USER_AGENT = "curl/8.5"  # figshare answers a browser-like client with a bot challenge
FETCH_WORKERS = 4
RUN_GAP = 64 * 1024
RUN_BYTES = 16 * 1024**2
"""Members closer than ``RUN_GAP`` bytes are fetched together, up to ``RUN_BYTES`` per request."""
LOCAL_HEADER_SLACK = 1024
WORKERS = 2
SPAWN = multiprocessing.get_context("spawn")

SALT = "aariz-cephalometry-v1"
SKELETAL = ("S", "N", "Or", "Po", "Co", "Ar", "R", "Go", "Me", "Gn", "Pog", "B", "A", "ANS", "PNS")
DENTAL = ("UIT", "UIA", "LIT", "LIA", "UPM", "LPM", "UMT", "LMT")
SOFT_TISSUE = ("N'", "Pn", "Sn", "Ls", "Li", "Pog'")
SYMBOLS = SKELETAL + DENTAL + SOFT_TISSUE
SOURCE_SYMBOL = {"N'": "N`", "Pog'": "Pog`"}
"""The Aariz files write the soft-tissue primes as backticks; the task uses ASCII apostrophes."""
K_REQUIRED = {"tasks": 22, "strict": 29}
CONFIGS = ("tasks", "strict")
SPLITS = ("train", "validation", "test")
OFFICIAL_SPLIT = {"Train": "train", "Valid": "validation", "Test": "test"}

CALIBRATED = ("ART Plus", "ProMax 2D", "ProMax with ProTouch")
"""Devices whose stated pixel size gives anatomically plausible distances (median S-N 71-73 mm)."""
ANATOMY_PAIRS = (
    ("S", "N"),
    ("N", "Me"),
    ("S", "Go"),
    ("Go", "Me"),
    ("Ar", "Go"),
    ("UIT", "UIA"),
    ("LIT", "LIA"),
    ("ANS", "PNS"),
    ("S", "Ar"),
    ("N", "ANS"),
)
"""Distances whose medians on a unit, compared with the calibrated devices, give that unit's pixel size."""
MAX_PAIR_SPREAD = 0.035
"""A correction is accepted when the ten distances agree on it: coefficient of variation of the ten pixel-size
estimates at most 3.5% (the calibrated devices themselves show 0.5% to 2.0%)."""
MAX_SN_IQR = 0.12
"""...and when one scale fits every image: interquartile range of S-N in pixels at most 12% of its median
(calibrated devices: 6.7% to 9.4%). A device whose images were cropped and resized one by one fails this."""
MIN_TOLERANCE_MM = 3.0
TOLERANCE_PERCENTILE = 95
TOLERANCE_STEP_MM = 0.5
MAX_SIDE = 2048
JPEG_QUALITY = 95
MAX_CHANNEL_DIFFERENCE = 8
MAX_COLOUR_SHARE = 0.005
"""An image counts as colour (and is dropped, since colour marks could encode a key) when more than 0.5% of its pixels
have colour channels more than 8 levels apart. A small coloured clinic logo in a corner stays."""
ART_PLUS_TEXT_X = (330, 1650)
ART_PLUS_TEXT_ROWS = 125
FRAMED_DEVICES = ("Smart3D", "Veraviewepocs 2D")
FRAME_SEARCH_ROWS = 220
FRAME_ROW_LEVEL = 150
FRAME_FALLBACK_ROW = 110
FRAME_CONTENT_LEVEL = 40
"""Framed images: the top edge is the first row in the top ``FRAME_SEARCH_ROWS`` whose middle 80% averages above
``FRAME_ROW_LEVEL`` (else row ``FRAME_FALLBACK_ROW``); the bottom edge is the last such row in the lower half, or, in
the few images without a bottom frame line, the last row of the lower half whose middle 80% averages above
``FRAME_CONTENT_LEVEL`` (the end of the radiograph). Everything above the top edge and below the bottom edge is
blacked out."""
TEXT_BOX_MARGIN = 20
"""A case is dropped when a key, junior or senior landmark lies within this many source pixels of the blacked-out
text area."""
SMALL_SCALE = 8
"""Copy and same-patient checks work on the blacked-out source image reduced 8 times (box filter)."""
SAME_RADIOGRAPH_PEAK = 0.35
"""Two images of one device group are the same radiograph when the peak of their phase correlation (Hann window,
zero-padded to the group's largest reduced size rounded up to the next multiple of 32 above it) reaches this. It
finds copies at any shift: exact and re-encoded copies peak at 0.98 to 1.0, the same radiograph shifted by tens of
pixels under another device label at 0.48 to 0.74, and every other pair of the 857 candidates at 0.18 or less."""
SAME_PATIENT_CORRELATION = 0.972
"""Two images of one device group show the same patient (another exposure) when, after each is warped onto the
group's mean landmark shape with the similarity transform fitted to its own key, they correlate at least this much
inside the landmarks' bounding box (plus ``CANONICAL_MARGIN`` reduced pixels). Three ART Plus pairs reach 0.979 to
0.982 and look like one patient on two exposures; every pair of different patients stays at or below 0.964."""
CANONICAL_MARGIN = 10
PHASE_PAD = 32
FOLDS = 5
KMEANS_K = 5
KMEANS_RESTARTS = 4
KMEANS_SEED = 20261121
SHARD_BYTES = 500 * 1024**2

LANDMARKS = (
    ("S", "Sella", "the midpoint of the cavity of the sella turcica"),
    ("N", "Nasion", "the most anterior point of the frontonasal suture, where the nasal and frontal bones meet"),
    ("Or", "Orbitale", "the lowest point on the inferior margin of the orbit"),
    ("Po", "Porion", "the midpoint of the upper contour of the external auditory canal (anatomic porion)"),
    ("Co", "Condylion", "the most posterior and superior point on the condyle of the mandible"),
    (
        "Ar",
        "Articulare",
        "the intersection of the shadow of the zygomatic arch and the posterior border of the mandibular ramus",
    ),
    ("R", "Ramus", "the most convex point on the posterior border of the mandibular ramus"),
    ("Go", "Gonion", "the midpoint of the curved contour connecting the ramus and the body of the mandible"),
    ("Me", "Menton", "the lowest point on the mandibular symphysis"),
    ("Gn", "Gnathion", "the point on the contour of the symphysis midway between pogonion and menton"),
    ("Pog", "Pogonion", "the most anterior point on the contour of the bony chin"),
    (
        "B",
        "B-point (supramentale)",
        "the deepest point on the anterior contour of the mandible between the lower incisor and the bony chin",
    ),
    (
        "A",
        "A-point (subspinale)",
        "the deepest point on the anterior contour of the premaxilla between the anterior nasal spine and the upper "
        "incisor",
    ),
    ("ANS", "Anterior nasal spine", "the tip of the anterior nasal spine, the most anterior point of the maxilla"),
    (
        "PNS",
        "Posterior nasal spine",
        "the tip of the posterior spine of the palatine bone, at the junction of the hard and soft palate",
    ),
    ("UIT", "Upper incisor tip", "the incisal edge of the upper central incisor"),
    ("UIA", "Upper incisor apex", "the root apex of the upper central incisor"),
    ("LIT", "Lower incisor tip", "the incisal edge of the lower central incisor"),
    ("LIA", "Lower incisor apex", "the root apex of the lower central incisor"),
    ("UPM", "Upper premolar", "the buccal cusp tip of the upper second premolar"),
    ("LPM", "Lower premolar", "the buccal cusp tip of the lower second premolar"),
    (
        "UMT",
        "Upper molar",
        "the mesio-buccal cusp tip of the upper first permanent molar, the first molar behind the second premolar",
    ),
    (
        "LMT",
        "Lower molar",
        "the mesio-buccal cusp tip of the lower first permanent molar, the first two-rooted tooth behind the second "
        "premolar",
    ),
    ("N'", "Soft-tissue nasion", "the point on the soft-tissue profile at the level of nasion"),
    ("Pn", "Pronasale", "the tip of the nose"),
    ("Sn", "Subnasale", "the point where the base of the columella meets the upper lip"),
    ("Ls", "Labrale superius", "the most prominent point of the upper lip vermilion"),
    ("Li", "Labrale inferius", "the most prominent point of the lower lip vermilion"),
    ("Pog'", "Soft-tissue pogonion", "the most prominent point of the soft-tissue chin"),
)
"""Symbol, name and definition of each landmark, from Table 4 of the Aariz paper; N', UMT and LMT are worded more
tightly, as the pilot review suggested."""
assert tuple(s for s, _, _ in LANDMARKS) == SYMBOLS

QUESTION = """This is a lateral cephalometric radiograph, {width} x {height} pixels, with the patient facing right; \
one pixel is {pixel_size} mm. Give the position of each of the 29 landmarks below in pixel coordinates of this image \
(x to the right, y down, origin at the top-left corner); a landmark counts as correct when it lies within its \
tolerance of the reference position, the mean of the junior and senior orthodontists' markings.

Landmarks (symbol: name, definition; tolerance):
{landmarks}

End your reply with one line that gives every symbol above exactly once, written as shown:
Answer: {{"S": [x, y], "N": [x, y], ..., "Pog'": [x, y]}}"""


# --------------------------------------------------------------------------------------
# The remote zip
# --------------------------------------------------------------------------------------
def http_range(start: int, end: int, attempts: int = 8) -> bytes:
    """Bytes ``start`` to ``end`` (inclusive) of the archive, retried with backoff."""
    request = urllib.request.Request(ZIP_URL, headers={"Range": f"bytes={start}-{end}", "User-Agent": USER_AGENT})
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                if response.status != 206:
                    raise RuntimeError(f"range request answered with HTTP {response.status}")
                data = response.read()
            if len(data) != end - start + 1:
                raise RuntimeError(f"short read: {len(data)} of {end - start + 1} bytes")
            return data
        except (urllib.error.URLError, TimeoutError, ConnectionError, RuntimeError) as error:
            if attempt == attempts - 1:
                raise
            print(f"retrying bytes {start}-{end}: {error}", flush=True)
            time.sleep(2 + 3 * attempt)
    raise AssertionError("unreachable")


@dataclass(frozen=True)
class Member:
    name: str
    method: int
    crc32: int
    compressed: int
    size: int
    offset: int


def parse_central_directory(data: bytes) -> list[Member]:
    members, p = [], 0
    while p + 46 <= len(data) and data[p : p + 4] == b"PK\x01\x02":
        fields = struct.unpack("<IHHHHHHIIIHHHHHII", data[p : p + 46])
        method, crc, compressed, size = fields[4], fields[7], fields[8], fields[9]
        name_len, extra_len, comment_len, offset = fields[10], fields[11], fields[12], fields[16]
        name = data[p + 46 : p + 46 + name_len].decode("utf-8")
        extra = data[p + 46 + name_len : p + 46 + name_len + extra_len]
        q = 0
        while q + 4 <= len(extra):
            tag, length = struct.unpack("<HH", extra[q : q + 4])
            if tag == 1:  # ZIP64: 8-byte values for the fields saturated at 0xFFFFFFFF, in this order
                values = iter(struct.unpack(f"<{length // 8}Q", extra[q + 4 : q + 4 + length // 8 * 8]))
                size = next(values) if size == 0xFFFFFFFF else size
                compressed = next(values) if compressed == 0xFFFFFFFF else compressed
                offset = next(values) if offset == 0xFFFFFFFF else offset
            q += 4 + length
        members.append(Member(name, method, crc, compressed, size, offset))
        p += 46 + name_len + extra_len + comment_len
    return members


def members_digest(members: list[Member]) -> str:
    lines = sorted(f"{m.name} {m.crc32:08x} {m.size}" for m in members if not m.name.endswith("/"))
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def central_directory(work: Path) -> dict[str, Member]:
    """The archive's file list (cached), checked against the pinned digest."""
    cache = work / "downloads" / "central_directory.json"
    if not cache.exists():
        tail = http_range(ZIP_BYTES - 65558, ZIP_BYTES - 1)
        eocd = tail.rfind(b"PK\x05\x06")
        entries, cd_size, cd_offset = struct.unpack("<HII", tail[eocd + 10 : eocd + 20])
        if 0xFFFFFFFF in (cd_size, cd_offset) or entries == 0xFFFF:
            locator = tail.rfind(b"PK\x06\x07")
            record_offset = struct.unpack("<Q", tail[locator + 8 : locator + 16])[0]
            record = http_range(record_offset, record_offset + 55)
            cd_size, cd_offset = struct.unpack("<QQ", record[40:56])
        members = parse_central_directory(http_range(cd_offset, cd_offset + cd_size - 1))
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps([m.__dict__ for m in members], indent=0))
    members = [Member(**m) for m in json.loads(cache.read_text())]
    digest = members_digest(members)
    if digest != MEMBERS_SHA256:
        raise RuntimeError(f"the archive's file list changed: {digest} != {MEMBERS_SHA256}")
    return {m.name: m for m in members}


def member_path(work: Path, name: str) -> Path:
    return work / "downloads" / "members" / (name.replace("/", "__") + ".gz")


def gzip_wrap(member: Member, data: bytes) -> bytes:
    """A gzip file holding the member, made from its raw deflate stream without recompressing."""
    if member.method == 0:
        return gzip.compress(data, mtime=0)
    if member.method != 8:
        raise RuntimeError(f"{member.name}: compression method {member.method}")
    header = b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\xff"
    return header + data + struct.pack("<II", member.crc32, member.size & 0xFFFFFFFF)


def store(work: Path, member: Member, raw: bytes) -> None:
    """Check one member's compressed bytes against its size and CRC-32 and write it to the cache."""
    wrapped = gzip_wrap(member, raw)
    data = gzip.decompress(wrapped)
    if len(data) != member.size or zlib.crc32(data) != member.crc32:
        raise RuntimeError(f"{member.name}: size or CRC-32 mismatch")
    path = member_path(work, member.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    partial.write_bytes(wrapped)
    partial.rename(path)


def fetch_run(work: Path, run: list[Member]) -> int:
    """Download members that sit next to each other in the archive with one range request."""
    end = min(ZIP_BYTES - 1, run[-1].offset + 30 + LOCAL_HEADER_SLACK + run[-1].compressed)
    blob = http_range(run[0].offset, end)
    for member in run:
        at = member.offset - run[0].offset
        if blob[at : at + 4] != b"PK\x03\x04":
            raise RuntimeError(f"{member.name}: bad local header")
        name_len, extra_len = struct.unpack("<HH", blob[at + 26 : at + 30])
        start = at + 30 + name_len + extra_len
        if start + member.compressed > len(blob):
            raise RuntimeError(f"{member.name}: local header longer than {LOCAL_HEADER_SLACK} bytes")
        store(work, member, blob[start : start + member.compressed])
    return len(run)


def fetch_all(work: Path, members: list[Member]) -> None:
    missing = sorted((m for m in members if not member_path(work, m.name).exists()), key=lambda m: m.offset)
    if not missing:
        return
    print(f"downloading {len(missing)} members ({sum(m.compressed for m in missing) / 1e9:.2f} GB)", flush=True)
    runs: list[list[Member]] = []
    for m in missing:
        last = runs[-1][-1] if runs else None
        if (
            last is not None
            and m.offset - (last.offset + last.compressed) <= RUN_GAP
            and m.offset + m.compressed - runs[-1][0].offset <= RUN_BYTES
        ):
            runs[-1].append(m)
        else:
            runs.append([m])
    done = 0
    with ThreadPoolExecutor(FETCH_WORKERS) as pool:
        for n in pool.map(lambda run: fetch_run(work, run), runs):
            done += n
            if done // 100 != (done - n) // 100:
                print(f"  {done}/{len(missing)}", flush=True)


def read_member(work: Path, name: str) -> bytes:
    return gzip.decompress(member_path(work, name).read_bytes())


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --------------------------------------------------------------------------------------
# Source records
# --------------------------------------------------------------------------------------
@dataclass
class Record:
    """One Aariz image with its annotations, in source pixels."""

    ceph_id: str
    device: str
    stated_pixel_mm: float
    official_split: str
    image_member: str
    junior: np.ndarray  # (29, 2), SYMBOLS order
    senior: np.ndarray
    cvm_stage: int

    @property
    def key(self) -> np.ndarray:
        """The official Aariz ground truth: the mean of the junior and senior files."""
        return (self.junior + self.senior) / 2


def landmark_file(data: bytes, ceph_id: str) -> np.ndarray:
    record = json.loads(data)
    if record["ceph_id"] != ceph_id:
        raise RuntimeError(f"{ceph_id}: annotation file names {record['ceph_id']}")
    points = {item["symbol"]: (item["value"]["x"], item["value"]["y"]) for item in record["landmarks"]}
    if len(record["landmarks"]) != 29 or len(points) != 29:
        raise RuntimeError(f"{ceph_id}: expected 29 distinct landmarks")
    return np.array([points[SOURCE_SYMBOL.get(s, s)] for s in SYMBOLS], dtype=float)


def load_records(work: Path, members: dict[str, Member], counts: Counter) -> list[Record]:
    small = [m for m in members.values() if m.name.endswith((".json", ".csv", ".txt"))]
    fetch_all(work, small)
    table = list(csv.DictReader(io.StringIO(read_member(work, "Aariz/cephalogram_machine_mappings.csv").decode())))
    images = {
        name.rsplit("/", 1)[1].rsplit(".", 1)[0]: name
        for name in members
        if "/Cephalograms/" in name and not name.endswith("/")
    }
    records = []
    for row in table:
        ceph_id, folder = row["cephalogram_id"], row["mode"].lower()
        base = f"Aariz/{folder}/Annotations"
        image = images[ceph_id]
        if not image.startswith(f"Aariz/{folder}/") or not image.endswith("." + row["image_format"]):
            raise RuntimeError(f"{ceph_id}: image {image} disagrees with the table")
        cvm = json.loads(read_member(work, f"{base}/CVM Stages/{ceph_id}.json"))
        records.append(
            Record(
                ceph_id=ceph_id,
                device=row["machine"],
                stated_pixel_mm=float(row["pixel_size"]),
                official_split=OFFICIAL_SPLIT[row["mode"]],
                image_member=image,
                junior=landmark_file(
                    read_member(work, f"{base}/Cephalometric Landmarks/Junior Orthodontists/{ceph_id}.json"), ceph_id
                ),
                senior=landmark_file(
                    read_member(work, f"{base}/Cephalometric Landmarks/Senior Orthodontists/{ceph_id}.json"), ceph_id
                ),
                cvm_stage=int(cvm["cvm_stage"]["value"]),
            )
        )
    if len({r.ceph_id for r in records}) != len(records) or len(records) != len(images):
        raise RuntimeError("the device table and the image folders disagree")
    counts["images_in_archive"] = len(records)
    return sorted(records, key=lambda r: r.ceph_id)


# --------------------------------------------------------------------------------------
# Pixel sizes and tolerances
# --------------------------------------------------------------------------------------
def pair_distances_px(records: list[Record], a: str, b: str) -> np.ndarray:
    i, j = SYMBOLS.index(a), SYMBOLS.index(b)
    return np.array([np.linalg.norm(r.key[i] - r.key[j]) for r in records])


def calibrate(units: dict[str, list[Record]], reference: list[Record]) -> dict[str, dict]:
    """Per unit (one device, or a group of devices): the pixel size the build uses, or the reason it is left out.

    Units made only of calibrated devices keep their stated pixel size. For the others, each anatomical distance gives
    a pixel-size estimate (its median in mm on the ``reference`` images of the calibrated devices over its median in
    pixels on this unit); the unit's size is the median estimate, accepted only when the estimates agree and one scale
    fits all of the unit's images.
    """
    calibrated = [r for r in reference if r.device in CALIBRATED]
    reference_mm = {
        pair: float(np.median(pair_distances_px(calibrated, *pair) * [r.stated_pixel_mm for r in calibrated]))
        for pair in ANATOMY_PAIRS
    }
    out = {}
    for name, group in sorted(units.items()):
        devices = sorted({r.device for r in group})
        stated = sorted({r.stated_pixel_mm for r in group})
        estimates = [reference_mm[pair] / float(np.median(pair_distances_px(group, *pair))) for pair in ANATOMY_PAIRS]
        q1, q2, q3 = np.percentile(pair_distances_px(group, "S", "N"), [25, 50, 75])
        entry = {
            "devices": devices,
            "images": len(group),
            "stated_pixel_mm": stated,
            "pixel_mm_estimates": {f"{a}-{b}": round(x, 5) for (a, b), x in zip(ANATOMY_PAIRS, estimates)},
            "anatomy_pixel_mm": round(float(np.median(estimates)), 4),
            "estimate_spread": round(float(np.std(estimates) / np.mean(estimates)), 4),
            "sn_px_relative_iqr": round(float((q3 - q1) / q2), 4),
        }
        if all(d in CALIBRATED for d in devices):
            if len(stated) != 1:
                raise RuntimeError(f"{name}: calibrated devices with different stated pixel sizes")
            entry |= {"pixel_mm": stated[0], "source": "stated"}
        elif any(d in CALIBRATED for d in devices):
            raise RuntimeError(f"{name}: mixes calibrated and uncalibrated devices")
        elif entry["estimate_spread"] <= MAX_PAIR_SPREAD and entry["sn_px_relative_iqr"] <= MAX_SN_IQR:
            entry |= {"pixel_mm": entry["anatomy_pixel_mm"], "source": "anatomy"}
        else:
            entry |= {"pixel_mm": None, "source": "excluded"}
        out[name] = entry
    return out


def device_groups(records: list[Record], sizes: dict[str, tuple[int, int]]) -> dict[str, str]:
    """Each device's group: devices that share a source image size are one group, since a model (or a blind policy)
    cannot tell their images apart by size, and a copy of a radiograph can sit under either device label."""
    parent: dict = {}

    def root(x):
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x

    for r in records:
        parent[root(("size", sizes[r.ceph_id]))] = root(("device", r.device))
    members = defaultdict(set)
    for r in records:
        members[root(("device", r.device))].add(r.device)
    return {d: " + ".join(sorted(ds)) for ds in members.values() for d in ds}


def tolerances(records: list[Record]) -> tuple[list[float], list[float]]:
    """Per landmark: max(3 mm, the 95th percentile of the junior-senior distance on the calibrated devices' images in
    ``records``), rounded up to 0.5 mm. Returns the tolerances and the percentiles."""
    calibrated = [r for r in records if r.device in CALIBRATED]
    distances = np.array([np.linalg.norm(r.junior - r.senior, axis=1) * r.stated_pixel_mm for r in calibrated])
    p95 = np.percentile(distances, TOLERANCE_PERCENTILE, axis=0)
    tol = [max(MIN_TOLERANCE_MM, math.ceil(p / TOLERANCE_STEP_MM - 1e-9) * TOLERANCE_STEP_MM) for p in p95]
    return tol, [round(float(p), 3) for p in p95]


# --------------------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------------------
def output_size(width: int, height: int) -> tuple[int, int]:
    scale = min(1.0, MAX_SIDE / max(width, height))
    return (round(width * scale), round(height * scale)) if scale < 1 else (width, height)


def text_boxes(device: str, grey: Image.Image) -> list[list[int]]:
    """The burnt-in patient-text areas to black out, each ``[x0, y0, x1, y1]`` in source pixels.

    ART Plus images carry the patient's name, age and exam date along the bottom edge, and Smart3D and Veraviewepocs
    images carry them in the black margins above and below the radiograph frame. The Aariz authors blurred this text,
    but much of it stays legible, so the build blacks these areas out.
    """
    width, height = grey.size
    if device == "ART Plus":
        return [[ART_PLUS_TEXT_X[0], height - ART_PLUS_TEXT_ROWS, ART_PLUS_TEXT_X[1], height]]
    if device in FRAMED_DEVICES:
        rows = np.asarray(grey, dtype=np.float64)[:, width // 10 : width - width // 10].mean(1)
        top = np.flatnonzero(rows[:FRAME_SEARCH_ROWS] > FRAME_ROW_LEVEL)
        lower = rows[height // 2 :]
        frame, content = np.flatnonzero(lower > FRAME_ROW_LEVEL), np.flatnonzero(lower > FRAME_CONTENT_LEVEL)
        bottom = height // 2 + int(frame[-1] if frame.size else content[-1])
        return [[0, 0, width, int(top[0]) if top.size else FRAME_FALLBACK_ROW], [0, bottom + 1, width, height]]
    return []


def render(job: tuple[str, str]) -> dict:
    """Decode one cached source image, check it is greyscale, black out burnt-in patient text, downscale it so its
    long side is at most ``MAX_SIDE`` and encode it as a baseline greyscale JPEG with no metadata. Also returns the
    blacked-out image reduced ``SMALL_SCALE`` times, for the copy and same-patient checks."""
    path, device = job
    raw = gzip.decompress(Path(path).read_bytes())
    source = Image.open(io.BytesIO(raw))
    source.load()
    pixels = np.asarray(source)
    if pixels.dtype != np.uint8:
        raise RuntimeError(f"{path}: {pixels.dtype} pixels")
    colour_share = 0.0
    if pixels.ndim == 3:
        rgb = pixels[..., :3].astype(np.int16)
        spread = np.maximum(np.abs(rgb[..., 0] - rgb[..., 1]), np.abs(rgb[..., 0] - rgb[..., 2]))
        colour_share = float((spread > MAX_CHANNEL_DIFFERENCE).mean())
    grey = source.convert("L")
    boxes = text_boxes(device, grey)
    for box in boxes:
        grey.paste(0, tuple(box))
    width, height = grey.size
    small = np.asarray(grey.resize((width // SMALL_SCALE, height // SMALL_SCALE), Image.Resampling.BOX))
    size = output_size(width, height)
    if size != grey.size:
        grey = grey.resize(size, Image.Resampling.LANCZOS)
    out = io.BytesIO()
    grey.save(out, format="JPEG", quality=JPEG_QUALITY, optimize=False, progressive=False)
    jpeg = out.getvalue()
    return {
        "source_sha256": sha256(raw),
        "source_width": width,
        "source_height": height,
        "width": size[0],
        "height": size[1],
        "colour_share": colour_share,
        "text_boxes": boxes,
        "small": small,
        "jpeg": jpeg,
    }


def image_problems(r: Record, info: dict) -> list[tuple[str, str]]:
    """Reasons (code, text) to drop an image, from its render and its annotations."""
    reasons = []
    if info["colour_share"] > MAX_COLOUR_SHARE:
        reasons.append(("colour_image", f"colour image ({100 * info['colour_share']:.2f}% coloured pixels)"))
    key, w, h = r.key, info["source_width"], info["source_height"]
    if not ((key >= 0).all() and (key[:, 0] < w).all() and (key[:, 1] < h).all()):
        reasons.append(("key_outside_image", "a key landmark lies outside the image"))
    if key[SYMBOLS.index("N"), 0] <= key[SYMBOLS.index("S"), 0]:
        reasons.append(("not_facing_right", "patient not facing right"))
    everything = np.concatenate([key, r.junior, r.senior])
    for box in info["text_boxes"]:
        near = (
            (everything[:, 0] >= box[0] - TEXT_BOX_MARGIN)
            & (everything[:, 0] < box[2] + TEXT_BOX_MARGIN)
            & (everything[:, 1] >= box[1] - TEXT_BOX_MARGIN)
            & (everything[:, 1] < box[3] + TEXT_BOX_MARGIN)
        )
        if near.any():
            reasons.append(("landmark_under_text_box", "a landmark lies under the blacked-out patient text"))
            break
    return reasons


# --------------------------------------------------------------------------------------
# Copies and same-patient images
# --------------------------------------------------------------------------------------
def phase_peaks(smalls: list[np.ndarray]) -> np.ndarray:
    """Pairwise peak of the phase correlation of reduced images (translation-invariant similarity, 1 for copies)."""
    h = max(a.shape[0] for a in smalls) // PHASE_PAD * PHASE_PAD + PHASE_PAD
    w = max(a.shape[1] for a in smalls) // PHASE_PAD * PHASE_PAD + PHASE_PAD
    spectra = []
    for a in smalls:
        x = np.asarray(a, dtype=np.float64)
        x = (x - x.mean()) / (x.std() + 1e-9) * np.outer(np.hanning(x.shape[0]), np.hanning(x.shape[1]))
        padded = np.zeros((h, w))
        padded[: x.shape[0], : x.shape[1]] = x
        f = np.fft.rfft2(padded)
        spectra.append(f / (np.abs(f) + 1e-6))
    spectra = np.array(spectra)
    peaks = np.zeros((len(smalls), len(smalls)))
    for i in range(1, len(smalls)):
        peaks[i, :i] = np.fft.irfft2(spectra[i][None] * np.conj(spectra[:i]), s=(h, w)).max(axis=(1, 2))
    return peaks + peaks.T


def similarity(source: np.ndarray, target: np.ndarray) -> tuple[complex, complex]:
    """The similarity transform ``z -> a z + t`` (complex coordinates) fitted by least squares from source to target."""
    zs, zt = source @ [1, 1j], target @ [1, 1j]
    a = np.vdot(zs - zs.mean(), zt - zt.mean()) / np.vdot(zs - zs.mean(), zs - zs.mean())
    return complex(a), complex(zt.mean() - a * zs.mean())


def reduced_key(r: Record, small: np.ndarray, info: dict) -> np.ndarray:
    scale = np.array([small.shape[1] / info["source_width"], small.shape[0] / info["source_height"]])
    return (r.key + 0.5) * scale - 0.5


def aligned_correlations(items: list[tuple[Record, dict]]) -> np.ndarray:
    """Pairwise correlation of the reduced images after warping each onto the group's mean landmark shape."""
    keys = [reduced_key(r, info["small"], info) for r, info in items]
    mean = np.mean(keys, axis=0)
    x0, y0 = np.maximum(np.floor(mean.min(0) - CANONICAL_MARGIN).astype(int), 0)
    x1, y1 = np.ceil(mean.max(0) + CANONICAL_MARGIN).astype(int)
    vectors = []
    for (r, info), key in zip(items, keys):
        a, t = similarity(mean, key)
        warped = Image.fromarray(info["small"]).transform(
            (int(x1), int(y1)),
            Image.Transform.AFFINE,
            (a.real, -a.imag, t.real, a.imag, a.real, t.imag),
            Image.Resampling.BILINEAR,
        )
        v = np.asarray(warped, dtype=np.float64)[y0:y1, x0:x1].ravel()
        vectors.append((v - v.mean()) / (v.std() + 1e-9))
    vectors = np.array(vectors)
    return vectors @ vectors.T / vectors.shape[1]


def to_output(points: np.ndarray, info: dict) -> np.ndarray:
    """Source pixel coordinates to task-image pixel coordinates (pixel centres stay pixel centres)."""
    scale = np.array([info["width"] / info["source_width"], info["height"] / info["source_height"]])
    return (points + 0.5) * scale - 0.5


def output_pixel_mm(source_pixel_mm: float, info: dict) -> float:
    return round(
        source_pixel_mm * max(info["source_width"], info["source_height"]) / max(info["width"], info["height"]), 4
    )


# --------------------------------------------------------------------------------------
# Blind policies
# --------------------------------------------------------------------------------------
def hashed_order(items: list[str], purpose: str) -> list[str]:
    return sorted(items, key=lambda item: hashlib.sha256(f"{SALT}:{purpose}:{item}".encode()).hexdigest())


def assign_folds(ids: list[str]) -> dict[str, int]:
    return {c: i % FOLDS for i, c in enumerate(hashed_order(sorted(ids), "fold"))}


def kmeans(shapes: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Lloyd's k-means on flattened shapes, k-means++ starts, best of ``KMEANS_RESTARTS``; runs to convergence, so
    every centre is the mean of the shapes nearest to it."""
    flat = shapes.reshape(len(shapes), -1)
    rng = np.random.default_rng(seed)
    best, best_inertia = None, math.inf
    for _ in range(KMEANS_RESTARTS):
        centres = [flat[rng.integers(len(flat))]]
        while len(centres) < k:
            d2 = np.min([((flat - c) ** 2).sum(1) for c in centres], axis=0)
            centres.append(flat[rng.choice(len(flat), p=d2 / d2.sum())])
        centres = np.array(centres)
        assignment = None
        for _ in range(1000):
            new = ((flat[:, None] - centres[None]) ** 2).sum(-1).argmin(1)
            if assignment is not None and np.array_equal(new, assignment):
                break
            assignment = new
            centres = np.array(
                [flat[assignment == c].mean(0) if (assignment == c).any() else centres[c] for c in range(k)]
            )
        inertia = float(((flat - centres[assignment]) ** 2).sum())
        if inertia < best_inertia:
            best, best_inertia = centres, inertia
    return best.reshape(k, *shapes.shape[1:])


def n_within(guess: np.ndarray, key: np.ndarray, tolerance_px: np.ndarray) -> int:
    return int((np.linalg.norm(guess - key, axis=1) <= tolerance_px + 1e-9).sum())


def blind_templates(cases: list[dict], folds: dict[str, int]) -> dict[str, dict[str, dict[str, list]]]:
    """Per device group and fold, the shapes a blind policy learns from the other folds' keys of that group
    (task-image pixels): the mean shape, the median shape and ``KMEANS_K`` k-means shapes. A blind policy can tell
    the groups apart by image and pixel size, but not the devices within a group."""
    templates: dict[str, dict[str, dict[str, list]]] = defaultdict(dict)
    for group in sorted({c["group"] for c in cases}):
        for fold in range(FOLDS):
            train = np.array([c["key_px"] for c in cases if c["group"] == group and folds[c["ceph_id"]] != fold])
            templates[group][str(fold)] = {
                "mean": train.mean(0).tolist(),
                "median": np.median(train, 0).tolist(),
                "kmeans": kmeans(train, KMEANS_K, KMEANS_SEED + fold).tolist(),
            }
    return dict(templates)


def blind_scores(case: dict, template: dict[str, list]) -> dict[str, int]:
    key, tol = np.array(case["key_px"]), np.array(case["tolerance_px"])
    scores = {"mean": n_within(np.array(template["mean"]), key, tol)}
    scores["median"] = n_within(np.array(template["median"]), key, tol)
    for i, shape in enumerate(template["kmeans"]):
        scores[f"kmeans{i}"] = n_within(np.array(shape), key, tol)
    return scores


# --------------------------------------------------------------------------------------
# Tasks
# --------------------------------------------------------------------------------------
def task_id(source_id: str) -> str:
    return hashlib.sha1(f"{SALT}:{source_id}".encode()).hexdigest()[:12]


def question(width: int, height: int, pixel_mm: float, tolerance_mm: list[float]) -> str:
    landmarks = "\n".join(
        f"- {symbol}: {name}, {definition}; {tol:g} mm"
        for (symbol, name, definition), tol in zip(LANDMARKS, tolerance_mm)
    )
    return QUESTION.format(width=width, height=height, pixel_size=f"{pixel_mm:g}", landmarks=landmarks)


def answer(key_px: list[list[float]]) -> str:
    return json.dumps({s: [round(x, 1), round(y, 1)] for s, (x, y) in zip(SYMBOLS, key_px)})


def features() -> datasets.Features:
    from datasets import Features, List, Value
    from datasets import Image as HFImage

    point_list = List(List(Value("float64"), length=2), length=29)
    return Features(
        {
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
            "symbols": List(Value("string"), length=29),
            "key_px": point_list,
            "pixel_size_mm": Value("float64"),
            "tolerance_mm": List(Value("float64"), length=29),
            "tolerance_px": List(Value("float64"), length=29),
            "k_required_tasks": Value("int32"),
            "k_required_strict": Value("int32"),
            "junior_px": point_list,
            "senior_px": point_list,
            "junior_n_within": Value("int32"),
            "senior_n_within": Value("int32"),
            "blind_best_n_within": Value("int32"),
            "blind_best_policy": Value("string"),
            "device": Value("string"),
            "device_group": Value("string"),
            "pixel_size_source": Value("string"),
            "stated_pixel_size_mm": Value("float64"),
            "source_pixel_size_mm": Value("float64"),
            "source_width": Value("int32"),
            "source_height": Value("int32"),
            "text_boxes": List(List(Value("int32"), length=4)),
            "cvm_stage": Value("int32"),
            "official_split": Value("string"),
            "source_member": Value("string"),
            "source_sha256": Value("string"),
            "jpeg_sha256": Value("string"),
        }
    )


class SplitWriter:
    """Streams the rows of one split, in order, into parquet shards of about ``SHARD_BYTES`` of images."""

    def __init__(self, folder: Path, split: str, rows: int, image_bytes: int, schema_features: datasets.Features):
        self.features = schema_features
        self.schema = schema_features.arrow_schema
        shards = max(1, math.ceil(image_bytes / SHARD_BYTES))
        self.paths = [folder / f"{split}-{i:05d}-of-{shards:05d}.parquet" for i in range(shards)]
        self.bounds = [round(rows * (i + 1) / shards) for i in range(shards)]
        self.buffer: list[dict] = []
        self.written, self.shard, self.writer = 0, -1, None

    def add(self, row: dict) -> None:
        self.buffer.append(self.features.encode_example(row))
        if len(self.buffer) >= 32:
            self.flush()

    def flush(self) -> None:
        while self.buffer:
            if self.writer is None or self.written == self.bounds[self.shard]:
                self.open_next()
            room = self.bounds[self.shard] - self.written
            chunk, self.buffer = self.buffer[:room], self.buffer[room:]
            self.writer.write_table(pyarrow.Table.from_pylist(chunk, schema=self.schema))
            self.written += len(chunk)

    def open_next(self) -> None:
        if self.writer is not None:
            self.writer.close()
        self.shard += 1
        self.writer = pyarrow.parquet.ParquetWriter(self.paths[self.shard], self.schema)

    def close(self) -> None:
        self.flush()
        while self.shard < len(self.paths) - 1:  # also writes an empty split as one empty shard
            self.open_next()
        self.writer.close()
        assert self.written == self.bounds[-1], (self.written, self.bounds)


def describe(rows: list[dict]) -> dict:
    if not rows:
        return {"tasks": 0, "cases": 0, "groups": 0}
    return {
        "tasks": len(rows),
        "cases": len({r["case_id"] for r in rows}),
        "groups": len({r["group_id"] for r in rows}),
        "devices": dict(sorted(Counter(r["device"] for r in rows).items())),
        "pixel_size_source": dict(sorted(Counter(r["pixel_size_source"] for r in rows).items())),
        "jpeg_mb_median": round(statistics.median(r["jpeg_bytes"] for r in rows) / 1e6, 3),
        "jpeg_mb_max": round(max(r["jpeg_bytes"] for r in rows) / 1e6, 3),
        "blind_best_n_within_max": max(r["blind_best_n_within"] for r in rows),
        "junior_pass_tasks": round(statistics.fmean(r["junior_n_within"] >= K_REQUIRED["tasks"] for r in rows), 4),
        "junior_pass_strict": round(statistics.fmean(r["junior_n_within"] == 29 for r in rows), 4),
        "senior_pass_tasks": round(statistics.fmean(r["senior_n_within"] >= K_REQUIRED["tasks"] for r in rows), 4),
        "senior_pass_strict": round(statistics.fmean(r["senior_n_within"] == 29 for r in rows), 4),
    }


def settings() -> dict:
    return {
        "salt": SALT,
        "symbols": list(SYMBOLS),
        "k_required": K_REQUIRED,
        "calibrated_devices": list(CALIBRATED),
        "anatomy_pairs": [f"{a}-{b}" for a, b in ANATOMY_PAIRS],
        "max_pair_spread": MAX_PAIR_SPREAD,
        "max_sn_iqr": MAX_SN_IQR,
        "min_tolerance_mm": MIN_TOLERANCE_MM,
        "tolerance_percentile": TOLERANCE_PERCENTILE,
        "tolerance_step_mm": TOLERANCE_STEP_MM,
        "max_side": MAX_SIDE,
        "jpeg_quality": JPEG_QUALITY,
        "max_channel_difference": MAX_CHANNEL_DIFFERENCE,
        "max_colour_share": MAX_COLOUR_SHARE,
        "art_plus_text_x": list(ART_PLUS_TEXT_X),
        "art_plus_text_rows": ART_PLUS_TEXT_ROWS,
        "framed_devices": list(FRAMED_DEVICES),
        "frame_search_rows": FRAME_SEARCH_ROWS,
        "frame_row_level": FRAME_ROW_LEVEL,
        "frame_fallback_row": FRAME_FALLBACK_ROW,
        "frame_content_level": FRAME_CONTENT_LEVEL,
        "text_box_margin": TEXT_BOX_MARGIN,
        "small_scale": SMALL_SCALE,
        "phase_pad": PHASE_PAD,
        "same_radiograph_peak": SAME_RADIOGRAPH_PEAK,
        "same_patient_correlation": SAME_PATIENT_CORRELATION,
        "canonical_margin": CANONICAL_MARGIN,
        "folds": FOLDS,
        "kmeans_k": KMEANS_K,
        "kmeans_restarts": KMEANS_RESTARTS,
        "kmeans_seed": KMEANS_SEED,
        "question_template": QUESTION,
        "landmarks": [list(x) for x in LANDMARKS],
    }


def run_build(work: Path, out: Path, limit: int | None, baselines: str | None) -> None:
    counts: Counter = Counter()
    members = central_directory(work)
    records = load_records(work, members, counts)
    by_device = defaultdict(list)
    for r in records:
        by_device[r.device].append(r)
    devices = calibrate(by_device, records)

    excluded: dict[str, list[str]] = {}
    for r in records:
        if devices[r.device]["source"] == "excluded":
            excluded[r.ceph_id] = [f"device {r.device}: no reliable pixel size"]
    counts["dropped_device_without_pixel_size"] = len(excluded)
    candidates = [r for r in records if r.ceph_id not in excluded]
    if limit:
        keep = {c for split in SPLITS for c in [r.ceph_id for r in candidates if r.official_split == split][:limit]}
        candidates = [r for r in candidates if r.ceph_id in keep]
    fetch_all(work, [members[r.image_member] for r in candidates])

    with ProcessPoolExecutor(WORKERS, mp_context=SPAWN) as pool:
        jobs = [(str(member_path(work, r.image_member)), r.device) for r in candidates]
        renders = dict(zip([r.ceph_id for r in candidates], pool.map(render, jobs, chunksize=4)))
    group_of = device_groups(
        candidates, {c: (info["source_width"], info["source_height"]) for c, info in renders.items()}
    )

    # Pairwise similarity within each device group, over every candidate.
    peaks, correlations, position = {}, {}, {}
    for group in sorted(set(group_of.values())):
        items = [(r, renders[r.ceph_id]) for r in candidates if group_of[r.device] == group]
        position |= {r.ceph_id: i for i, (r, _) in enumerate(items)}
        peaks[group] = phase_peaks([info["small"] for _, info in items])
        correlations[group] = aligned_correlations(items)

    # Of copies of one radiograph, and of images of one patient, the one in the earliest official split is kept, so no
    # validation or test image has a copy in an earlier split and no patient is in two splits.
    kept: dict[str, list[Record]] = defaultdict(list)
    population = []
    for r in sorted(candidates, key=lambda r: (SPLITS.index(r.official_split), r.ceph_id)):
        reasons = image_problems(r, renders[r.ceph_id])
        group, i = group_of[r.device], position[r.ceph_id]
        if not reasons:
            for other in kept[group]:
                peak = peaks[group][i, position[other.ceph_id]]
                if peak >= SAME_RADIOGRAPH_PEAK:
                    reasons.append(("duplicate_image", f"same radiograph as {other.ceph_id} (phase peak {peak:.3f})"))
                    counts["copies_across_official_splits"] += other.official_split != r.official_split
                    counts["copies_across_device_labels"] += other.device != r.device
                    break
        if not reasons:
            for other in kept[group]:
                correlation = correlations[group][i, position[other.ceph_id]]
                if correlation >= SAME_PATIENT_CORRELATION:
                    text = f"same patient as {other.ceph_id} (aligned correlation {correlation:.3f})"
                    reasons.append(("same_patient", text))
                    counts["same_patient_across_official_splits"] += other.official_split != r.official_split
                    break
        if reasons:
            excluded[r.ceph_id] = [text for _, text in reasons]
            counts.update(f"dropped_{code}" for code, _ in reasons)
            continue
        kept[group].append(r)
        population.append(r)

    # Pixel sizes and tolerances come from the images left after removing copies, so no radiograph counts twice.
    units = defaultdict(list)
    for r in population:
        units[group_of[r.device]].append(r)
    groups = calibrate(units, population)
    for name, entry in groups.items():
        if entry["source"] == "excluded":
            raise RuntimeError(f"device group {name} has no reliable pixel size")
        entry["device_pixel_mm"] = {
            d: calibrate({d: [r for r in units[name] if r.device == d]}, population)[d]["anatomy_pixel_mm"]
            for d in entry["devices"]
        }
    tol_mm, p95 = tolerances(population)
    counts["calibrated_images_for_tolerances"] = sum(r.device in CALIBRATED for r in population)

    cases = []
    for r in population:
        info = renders[r.ceph_id]
        source_pixel_mm = groups[group_of[r.device]]["pixel_mm"]
        pixel_mm = output_pixel_mm(source_pixel_mm, info)
        cases.append(
            {
                "record": r,
                "ceph_id": r.ceph_id,
                "device": r.device,
                "group": group_of[r.device],
                "info": info,
                "pixel_mm": pixel_mm,
                "source_pixel_mm": source_pixel_mm,
                "key_px": to_output(r.key, info).tolist(),
                "junior_px": to_output(r.junior, info).tolist(),
                "senior_px": to_output(r.senior, info).tolist(),
                "tolerance_px": [t / pixel_mm for t in tol_mm],
            }
        )
    cases.sort(key=lambda c: c["ceph_id"])
    counts["cases_before_blind_filter"] = len(cases)

    folds = assign_folds([c["ceph_id"] for c in cases])
    templates = blind_templates(cases, folds)
    tasks = []
    for case in cases:
        scores = blind_scores(case, templates[case["group"]][str(folds[case["ceph_id"]])])
        best = max(scores, key=lambda name: (scores[name], name))
        case["blind_best_policy"], case["blind_best_n_within"] = best, scores[best]
        if scores[best] >= K_REQUIRED["tasks"]:
            excluded[case["ceph_id"]] = [f"blind {best} shape reaches {scores[best]} of 29"]
            counts["dropped_blind_guessable"] += 1
        else:
            tasks.append(case)
    counts["tasks"] = len(tasks)

    if out.exists():
        shutil.rmtree(out)
    (out / "tasks").mkdir(parents=True)
    schema = features()
    summary: dict[str, list[dict]] = {}
    for split in SPLITS:
        ordered = sorted(
            (c for c in tasks if c["record"].official_split == split),
            key=lambda c: hashlib.sha256(f"{SALT}:rank:{task_id(c['ceph_id'])}".encode()).hexdigest(),
        )
        writer = SplitWriter(out / "tasks", split, len(ordered), sum(len(c["info"]["jpeg"]) for c in ordered), schema)
        summary[split] = []
        for rank, case in enumerate(ordered):
            row = task_row(case, rank, tol_mm)
            writer.add(row)
            summary[split].append(
                {k: v for k, v in row.items() if k != "image"} | {"jpeg_bytes": len(case["info"]["jpeg"])}
            )
        writer.close()
        print(f"wrote {split}: {len(ordered)} tasks", flush=True)

    split_stats = {split: describe(summary[split]) for split in SPLITS}
    split_stats["all"] = describe([r for split in SPLITS for r in summary[split]])
    report = {
        "partial": bool(limit),
        "settings": settings(),
        "sources": {
            "article": ARTICLE,
            "doi": "10.6084/m9.figshare.27986417.v1",
            "zip_url": ZIP_URL,
            "zip_bytes": ZIP_BYTES,
            "zip_md5": ZIP_MD5,
            "members_sha256": MEMBERS_SHA256,
            "paper_doi": "10.1038/s41597-025-05542-3",
        },
        "counts": dict(sorted(counts.items())),
        "devices": devices,
        "device_groups": groups,
        "tolerances": {s: {"tolerance_mm": t, "junior_senior_p95_mm": p} for s, t, p in zip(SYMBOLS, tol_mm, p95)},
        "configs": {config: split_stats for config in CONFIGS},
        "splits": {split: sorted(r["group_id"] for r in summary[split]) for split in SPLITS},
        "official_split_kept": True,
        "folds": {c: f for c, f in sorted(folds.items())},
        "blind_templates": templates,
        "excluded": [
            {"source_id": c, "device": d, "official_split": s, "reasons": excluded[c]}
            for c, d, s in sorted((r.ceph_id, r.device, r.official_split) for r in records if r.ceph_id in excluded)
        ],
        "source_sha256": {c["ceph_id"]: c["info"]["source_sha256"] for c in sorted(tasks, key=lambda c: c["ceph_id"])},
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pillow": PIL.__version__,
            "datasets": datasets.__version__,
            "pyarrow": pyarrow.__version__,
        },
    }
    (out / "build_report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    (out / "README.md").write_text(dataset_card(report, baselines))
    print(json.dumps({s: split_stats[s]["tasks"] for s in (*SPLITS, "all")}))


def task_row(case: dict, rank: int, tol_mm: list[float]) -> dict:
    r, info = case["record"], case["info"]
    key, tol_px = np.array(case["key_px"]), np.array(case["tolerance_px"])
    return {
        "task_id": task_id(r.ceph_id),
        "source_id": r.ceph_id,
        "group_id": r.ceph_id,
        "case_id": r.ceph_id,
        "rank": rank,
        "question": question(info["width"], info["height"], case["pixel_mm"], tol_mm),
        "answer": answer(case["key_px"]),
        "image": {"bytes": info["jpeg"], "path": None},
        "width": info["width"],
        "height": info["height"],
        "symbols": list(SYMBOLS),
        "key_px": case["key_px"],
        "pixel_size_mm": case["pixel_mm"],
        "tolerance_mm": list(tol_mm),
        "tolerance_px": case["tolerance_px"],
        "k_required_tasks": K_REQUIRED["tasks"],
        "k_required_strict": K_REQUIRED["strict"],
        "junior_px": case["junior_px"],
        "senior_px": case["senior_px"],
        "junior_n_within": n_within(np.array(case["junior_px"]), key, tol_px),
        "senior_n_within": n_within(np.array(case["senior_px"]), key, tol_px),
        "blind_best_n_within": case["blind_best_n_within"],
        "blind_best_policy": case["blind_best_policy"],
        "device": r.device,
        "device_group": case["group"],
        "pixel_size_source": "stated" if r.device in CALIBRATED else "anatomy",
        "stated_pixel_size_mm": r.stated_pixel_mm,
        "source_pixel_size_mm": case["source_pixel_mm"],
        "source_width": info["source_width"],
        "source_height": info["source_height"],
        "text_boxes": info["text_boxes"],
        "cvm_stage": r.cvm_stage,
        "official_split": r.official_split,
        "source_member": r.image_member,
        "source_sha256": info["source_sha256"],
        "jpeg_sha256": sha256(info["jpeg"]),
    }


# --------------------------------------------------------------------------------------
# Dataset card
# --------------------------------------------------------------------------------------
def table(header: list[str], rows: list[list]) -> str:
    """A Markdown table with aligned columns (what mdformat and markdownlint's aligned style expect)."""
    cells = [header] + [
        [f"{v:,}" if isinstance(v, int) and not isinstance(v, bool) else str(v) for v in r] for r in rows
    ]
    widths = [max(3, *(len(row[i]) for row in cells)) for i in range(len(header))]

    def line(row: list[str]) -> str:
        return "| " + " | ".join(value.ljust(width) for value, width in zip(row, widths)) + " |"

    return "\n".join([line(cells[0]), line(["-" * w for w in widths])] + [line(r) for r in cells[1:]])


COLUMN_DOCS = [
    ["`task_id`", "first 12 hex digits of sha1(salt + source_id); says nothing about the key"],
    [
        "`source_id`, `group_id`, `case_id`",
        "the Aariz cephalogram id, used as the patient (Aariz describes one image per patient)",
    ],
    ["`rank`", "seeded order within the split; the environment serves tasks in this order"],
    ["`question`", "the exact prompt"],
    ["`answer`", "content of the expected `Answer:` line: a JSON object of the 29 key positions (0.1 px)"],
    ["`image`, `width`, `height`", "the task image (greyscale JPEG) and its size in pixels"],
    ["`symbols`", "the 29 landmark symbols, in the order of every per-landmark column"],
    ["`key_px`", "the key `[x, y]` of each landmark in task-image pixels: the mean of the junior and senior files"],
    ["`pixel_size_mm`", "mm per task-image pixel, as stated in the prompt and used by the scorer"],
    ["`tolerance_mm`, `tolerance_px`", "each landmark's tolerance, in mm and in task-image pixels"],
    ["`k_required_tasks`, `k_required_strict`", "landmarks needed within tolerance for reward 1 in each config"],
    ["`junior_px`, `senior_px`", "the junior and senior orthodontists' files, mapped to task-image pixels"],
    ["`junior_n_within`, `senior_n_within`", "how many of those landmarks lie within tolerance of the key"],
    [
        "`blind_best_n_within`, `blind_best_policy`",
        "best blind shape (other patients' keys) and its landmarks within tolerance",
    ],
    ["`device`", "the X-ray unit named in the Aariz device table"],
    [
        "`device_group`",
        "the units whose images share a size (and so one pixel size and one set of blind shapes)",
    ],
    ["`pixel_size_source`", "`stated` (the Aariz table) or `anatomy` (group-level correction, see above)"],
    ["`stated_pixel_size_mm`, `source_pixel_size_mm`", "pixel size of the source image: Aariz table, and as used"],
    ["`source_width`, `source_height`", "size of the source image before downscaling"],
    ["`text_boxes`", "the `[x0, y0, x1, y1]` areas (source pixels) blacked out to hide burnt-in patient text"],
    ["`cvm_stage`", "cervical vertebral maturation stage (1 to 6) from the Aariz annotations"],
    ["`official_split`", "the Aariz split the image belongs to (kept as this dataset's split)"],
    ["`source_member`, `source_sha256`", "the image's path in `Aariz.zip` and SHA-256 of its bytes"],
    ["`jpeg_sha256`", "SHA-256 of the task image bytes"],
]

CARD_HEADER = """---
license: cc-by-4.0
language:
- en
pretty_name: aariz-cephalometry
size_categories:
- n<1K
task_categories:
- visual-question-answering
- keypoint-detection
tags:
- medical
- radiology
- cephalometry
- orthodontics
- landmark-detection
- aariz
- verifiers
configs:
- config_name: tasks
  default: true
  data_files:
  - split: train
    path: tasks/train-*.parquet
  - split: validation
    path: tasks/validation-*.parquet
  - split: test
    path: tasks/test-*.parquet
- config_name: strict
  data_files:
  - split: train
    path: tasks/train-*.parquet
  - split: validation
    path: tasks/validation-*.parquet
  - split: test
    path: tasks/test-*.parquet
---
"""


def dataset_card(report: dict, baselines: str | None) -> str:
    c, s, devices, groups = report["counts"], report["settings"], report["devices"], report["device_groups"]
    stats = report["configs"]["tasks"]
    k = s["k_required"]
    device_rows = [
        [
            name,
            d["images"],
            f"{d['stated_pixel_mm'][0]:g}",
            f"{d['anatomy_pixel_mm']:.4f}",
            f"{100 * d['estimate_spread']:.1f}%",
            f"{100 * d['sn_px_relative_iqr']:.1f}%",
            "left out" if d["pixel_mm"] is None else "kept",
        ]
        for name, d in sorted(devices.items(), key=lambda kv: -kv[1]["images"])
    ]
    group_rows = [
        [
            name,
            g["images"],
            f"{g['anatomy_pixel_mm']:.4f}",
            f"{100 * g['estimate_spread']:.1f}%",
            f"{100 * g['sn_px_relative_iqr']:.1f}%",
            f"{g['pixel_mm']:g} ({g['source']})",
            sum(stats["all"].get("devices", {}).get(d, 0) for d in g["devices"]),
        ]
        for name, g in sorted(groups.items(), key=lambda kv: -kv[1]["images"])
    ]
    framed = groups["Smart3D + Veraviewepocs 2D"]
    tolerance_rows = [
        [f"`{sym}`", f"{t['junior_senior_p95_mm']:.2f}", f"{t['tolerance_mm']:g}"]
        for sym, t in report["tolerances"].items()
    ]
    tolerance_rows.sort(key=lambda r: s["symbols"].index(r[0].strip("`")))
    steps = [
        ["Images in `Aariz.zip` (one per patient, 29 landmarks in both files)", "", c["images_in_archive"]],
        ["Device without a reliable pixel size (Hyperion X5)", c["dropped_device_without_pixel_size"], ""],
        ["Colour image", c.get("dropped_colour_image", 0), ""],
        ["A key landmark outside the image", c.get("dropped_key_outside_image", 0), ""],
        ["Patient not facing right", c.get("dropped_not_facing_right", 0), ""],
        ["A landmark under the blacked-out patient text", c.get("dropped_landmark_under_text_box", 0), ""],
        ["Same radiograph as an image kept earlier (copy under another id)", c.get("dropped_duplicate_image", 0), ""],
        ["Same patient as an image kept earlier (another exposure)", c.get("dropped_same_patient", 0), ""],
        ["Cases before the blind filter", "", c["cases_before_blind_filter"]],
        [
            f"A blind shape reaches {k['tasks']} of 29 (dropped from every config)",
            c.get("dropped_blind_guessable", 0),
            "",
        ],
        ["Tasks", "", c["tasks"]],
    ]
    shown = [n for n in sorted(devices) if devices[n]["pixel_mm"]]
    split_rows = []
    for split in (*SPLITS, "all"):
        d = stats[split]
        split_rows.append(
            [split, d["tasks"], d["cases"], d["groups"]] + [d.get("devices", {}).get(n, 0) for n in shown]
        )
    split_header = ["Split", "Tasks", "Cases", "Patients"] + shown
    baseline_text = baselines.strip() if baselines else "Not computed for this build."
    example = question(1000, 1000, 0.1, [report["tolerances"][sym]["tolerance_mm"] for sym in s["symbols"]])
    example = example.replace("1000 x 1000", "<width> x <height>").replace("is 0.1 mm", "is <pixel size> mm")
    anatomy = [n for n, g in groups.items() if g["source"] == "anatomy"]
    anatomy_tasks = sum(r[-1] for r in group_rows if r[0] in anatomy)
    copies, patients = c.get("dropped_duplicate_image", 0), c.get("dropped_same_patient", 0)
    tols = [t["tolerance_mm"] for t in report["tolerances"].values()]
    return f"""{CARD_HEADER}
# aariz-cephalometry

Each task is one lateral cephalometric radiograph (a side-view skull X-ray) from the Aariz dataset. The model gives
the pixel position of all 29 Aariz landmarks (15 skeletal, 8 dental, 6 soft-tissue) as one JSON object on an
`Answer:` line. Each landmark has a tolerance of {min(tols):g} to {max(tols):g} mm, and the prompt states the image's
pixel size. One task
is one image with one answer.

- `tasks` (default): reward 1 when at least {k["tasks"]} of the 29 landmarks lie within tolerance of the key.
- `strict`: reward 1 only when all 29 do.

Both configs read the same parquet files (`tasks/`) and use the same splits; only the pass threshold differs
(`k_required_tasks`, `k_required_strict`). There are {stats["all"]["tasks"]:,} tasks from {stats["all"]["groups"]:,}
patients. The data is what the `aariz-cephalometry` [Verifiers](https://github.com/PrimeIntellect-ai/verifiers)
environment serves: a benchmark (`test` split) and an RL environment (`train`, `validation`). No model has been run on
these tasks; every pass rate below is a fixed policy or a human reference.

## Source and licence

[Aariz](https://doi.org/10.6084/m9.figshare.27986417.v1) holds 1,000 lateral cephalograms, described as one per
patient, of patients aged 12 to 62, taken on 7 X-ray units. Two junior orthodontists marked 29 landmarks on every image
independently (their mean is the junior file); two senior orthodontists then reviewed and corrected the markings
together (the senior file). The paper defines the ground truth as the mean of the two files, and that is the key here.
The data is released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and so is this derivative.
Please cite:

- Khalid, M.A., Zulfiqar, K., Bashir, U. et al. A Benchmark Dataset for Automatic Cephalometric Landmark Detection
  and CVM Stage Classification. Scientific Data 12, 1336 (2025). <https://doi.org/10.1038/s41597-025-05542-3>
- Aariz Cephalometric Dataset, figshare (2025). <https://doi.org/10.6084/m9.figshare.27986417.v1>

Changes made: each image was converted to 8-bit greyscale, downscaled with a Lanczos filter where its long side
exceeded {s["max_side"]} pixels, and saved as a baseline JPEG (quality {s["jpeg_quality"]}, no EXIF, no comments).
The keys and the two orthodontist files were mapped to the task image's pixels. Burnt-in rulers, scale bars and text
from the X-ray software are left as they are, except burnt-in patient text, which is blacked out (see below). Nothing
was drawn on the images.

## The prompt

Every task uses this text with its own image size and pixel size:

```text
{example}
```

## How the tasks are made

1. **Key.** The mean of the junior and the senior file for every landmark, in source pixels (integers in the files,
   so the key falls on half pixels), mapped to the task image as `(x + 0.5) * scale - 0.5`.
1. **Images.** An image is dropped when more than {100 * s["max_colour_share"]:g}% of its pixels are coloured (channels
   more than {s["max_channel_difference"]} levels apart), when a key landmark lies outside it, or when the patient does
   not face right (nasion right of sella). Burnt-in patient text (name, age, exam date), which the Aariz authors
   blurred but which often stays legible, is blacked out: on ART Plus images the bottom {s["art_plus_text_rows"]} rows
   between x = {s["art_plus_text_x"][0]} and {s["art_plus_text_x"][1]}; on Smart3D and Veraviewepocs 2D images the black
   margins above and below the radiograph's white frame (where an image has no bottom frame line, everything below the
   end of the radiograph) (`text_boxes` column). A case is dropped when a key, junior or senior landmark lies within
   {s["text_box_margin"]} pixels of a blacked-out area.
1. **Device groups.** Units whose images share a size form one group: ART Plus; ProMax 2D with ProMax with ProTouch;
   Rotograph EVO; Smart3D with Veraviewepocs 2D. A model or a blind policy can tell the groups apart by image size,
   but not the units within a group. Hyperion X5 is left out before this step (see pixel sizes).
1. **Copies and repeat patients.** Within each group every pair of images is compared on the blacked-out source
   image reduced {s["small_scale"]} times. Same radiograph: the peak of their phase correlation, which finds a copy at
   any shift, is at least {s["same_radiograph_peak"]:g} (copies peak at 0.48 to 1.0, every other pair at 0.18 or
   less). Same patient on another exposure: after each image is warped onto the group's mean landmark shape with a
   similarity transform fitted to its own key, the two correlate at {s["same_patient_correlation"]:g} or more inside
   the landmarks' bounding box (such pairs reach 0.979 to 0.982, different patients at most 0.964; each flagged pair
   was looked at side by side). Of each such pair only the image in the earliest official split (train, then
   validation, then test), then the first id in sorted order, is kept.
1. **Pixel sizes**, from the images left after step 4. Each unit is first checked on its own: the median S-N
   distance on ART Plus, ProMax 2D and ProMax with ProTouch is 71 to 73 mm with their stated pixel sizes, which they
   keep. The stated sizes of the other units give implausible anatomy (Rotograph EVO: S-N 118 mm; Veraviewepocs 2D:
   45 mm; Smart3D: 30 mm; Hyperion X5: 24 mm). For those, ten distances ({", ".join(s["anatomy_pairs"])}) each give a
   pixel-size estimate, their median in mm on the calibrated units over their median in pixels on this unit. A size is
   accepted when the ten estimates agree (coefficient of variation at most {100 * s["max_pair_spread"]:g}%) and one
   scale fits all the images (interquartile range of S-N in pixels at most {100 * s["max_sn_iqr"]:g}% of the median).
   Hyperion X5 fails the second test (its images were cropped and resized one by one, in dozens of sizes) and is left
   out. The correction is then made per device group: {" and ".join(sorted(anatomy))} pass. Smart3D and Veraviewepocs 2D
   share one size because {c.get("copies_across_device_labels", 0)} pairs of identical radiographs carry one label each
   (shifted by tens of pixels) and the two copies of a radiograph must have one pixel size; on their own the two labels
   give {framed["device_pixel_mm"]["Smart3D"]:.4f} and {framed["device_pixel_mm"]["Veraviewepocs 2D"]:.4f} mm, the group
   {framed["pixel_mm"]:g} mm. The rulers and software scale bars in sample images of the corrected units agree with
   their corrections up to the ruler's magnification, which is the same direction and size (2 to 11%) as on the
   calibrated ProMax images (9%).
1. **Tolerances.** For each landmark, the 95th percentile of the distance between the junior and senior files on the
   {c["calibrated_images_for_tolerances"]} images of the three calibrated units left after step 4, rounded up to 0.5 mm,
   with a floor of {s["min_tolerance_mm"]:g} mm.
1. **Splits.** The official Aariz split (train, valid, test) is kept. Aariz describes one image per patient, but
   {copies} images repeat another radiograph under a new id ({c.get("copies_across_official_splits", 0)} of them across
   official splits) and {patients} more show a patient already in the data on another exposure
   ({c.get("same_patient_across_official_splits", 0)} across splits). With these removed as above, no radiograph and no
   patient found by the checks is in two splits, and no validation or test image has a copy among the Aariz training
   images.
1. **Guessable-case filter, every config.** Images are assigned to {s["folds"]} folds by a salted hash. For each device
   group and fold, a blind policy learns shapes from the keys of the other folds in that group, in task-image pixels:
   the mean shape, the median shape and {s["kmeans_k"]} k-means shapes. A case is dropped when any of these 7 shapes
   puts at least {k["tasks"]} landmarks within tolerance.

No model took part in choosing tasks. Selection uses the annotations, the images, fixed seeds and fixed scripts only.

## Counts at every step

{table(["Step", "Removed", "Left"], steps)}

## Pixel sizes

Each unit on its own, over all its images in the archive. Anatomy estimate: the median of the ten pixel-size
estimates; spread: their coefficient of variation; S-N IQR: interquartile range of S-N in pixels over its median.

{table(["Unit", "Images", "Stated mm", "Anatomy estimate (mm)", "Spread", "S-N IQR", "Status"], device_rows)}

Per device group, over the images left after removing copies and repeat patients; this is the pixel size used.

{table(["Device group", "Images", "Anatomy estimate (mm)", "Spread", "S-N IQR", "Pixel size used (mm)", "Tasks"], group_rows)}

Pixel sizes refer to the source image; downscaled task images carry their own `pixel_size_mm`.

## Tolerances

{table(["Landmark", "Junior-senior p95 (mm)", "Tolerance (mm)"], tolerance_rows)}

## Splits

{table(split_header, split_rows)}

Both configs hold the same tasks. The split membership by patient is in `build_report.json`.

## Columns

{table(["Column", "Meaning"], COLUMN_DOCS)}

## Baselines

Pass rates of blind policies, a cheap image-registration script and the human reference under both rules. The
cross-fitted shapes are the ones the filter used, so they pass no `tasks` case by construction. The held-out shapes are
learned from the train and validation keys with a different k-means initialisation and were kept out of the filter, to
show what an unseen blind policy still passes. Recompute with `scripts/aariz-cephalometry/baselines.py`.

{baseline_text}

## Limitations

- No model has been run on these tasks. In a pilot before this build, a frontier agent working on 8 images placed
  12 to 21 of 29 landmarks within tolerance (0 of 8 at {k["tasks"]} or more).
- The key is the mean of two files that are not independent: the seniors corrected the juniors' markings, and more
  than half of the coordinates are identical. The human reference rates below are therefore upper bounds for an
  independent orthodontist.
- {", ".join(sorted(anatomy))} ({anatomy_tasks} tasks) use pixel sizes derived from anatomy per device group, checked
  against rulers on a few images, not measured per image. An error of a few percent changes a 3 mm tolerance by about
  0.1 mm. Smart3D and Veraviewepocs 2D share one size because identical radiographs carry both labels, so the device
  label of those images is not reliable.
- Hyperion X5 images ({devices.get("Hyperion X5", {}).get("images", 0)}) are left out because no single pixel size fits
  them.
- Aariz gives no patient ids. The checks find copies of a radiograph at any shift and repeat exposures of a patient
  whose images still correlate closely after alignment; a patient radiographed years apart, or positioned very
  differently, would not be found.
- The Smart3D and Veraviewepocs 2D images are small (959 x 1198 pixels, about 0.23 mm per pixel), so a 3 mm
  tolerance is about 13 pixels there.
- Bilateral structures (porion, orbitale, gonion, ramus, condyle) are often doubled on the radiograph; the key
  follows the orthodontists' choice.
- Not for clinical use.

Built by `generators/aariz-cephalometry/build_dataset.py`. `build_report.json` records the settings, the pinned
archive, the SHA-256 of every source image, the per-unit and per-group calibration, the tolerances, the blind shapes of
every fold, every excluded image with its reason, and the library versions.

```python
from datasets import load_dataset

test = load_dataset("__REPO_ID__", "tasks", split="test")
strict = load_dataset("__REPO_ID__", "strict", split="test")
```
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="~/aariz-build", help="Download cache and default output root.")
    parser.add_argument("--out", help="Dataset directory (default: <work-dir>/dataset, or dataset-partial).")
    parser.add_argument("--limit", type=int, help="Smoke test: only the first N images of each split.")
    parser.add_argument("--baselines", help="Markdown table from scripts/aariz-cephalometry/baselines.py for the card.")
    parser.add_argument("--card-only", action="store_true", help="Re-render the card of an existing build.")
    args = parser.parse_args()
    work = Path(args.work_dir).expanduser()
    out = Path(args.out).expanduser() if args.out else work / ("dataset-partial" if args.limit else "dataset")
    baselines = Path(args.baselines).read_text() if args.baselines else None
    if args.card_only:
        report = json.loads((out / "build_report.json").read_text())
        (out / "README.md").write_text(dataset_card(report, baselines))
        return 0
    run_build(work, out, args.limit, baselines)
    return 0


if __name__ == "__main__":
    sys.exit(main())
