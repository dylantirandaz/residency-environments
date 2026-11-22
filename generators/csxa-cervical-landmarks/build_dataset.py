# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "datasets>=4.0",
#     "numpy>=2.1",
#     "openpyxl>=3.1",
#     "pillow>=11.0",
#     "pyarrow>=17.0",
# ]
#
# [tool.uv]
# exclude-newer = "2026-11-01T00:00:00Z"
# ///
"""Build the ``csxa-cervical-landmarks`` dataset from the Cervical Spine X-ray Atlas (CSXA V3.0, CC BY 4.0).

A task is one lateral cervical spine radiograph. The answer is the position of the 23 CSXA vertebral keypoints in
pixels of the task image: both corners of the C2 lower endplate, the C2 centroid, and the four body corners of C3 to
C7. The key is the published CSXA annotation (paper Fig. 1C: one surgeon annotated, three checked in sequence, the four
agreed on re-annotated points; Methods: a senior surgeon gave the final review). The inputs are ``datasets-JSON.zip`` (labelme files with the image embedded) and
``datasets.xlsx`` (sex, age, pixel equivalent) on Science Data Bank, read with HTTP range requests; the archive's
central directory is checksum-pinned, every member is checked against its CRC-32 and the spreadsheet against its MD5.
No login is needed. The server is slow (40 to 60 s to first byte, a gateway that often answers 504), so a full
download takes hours; it resumes where it stopped.

    uv run generators/csxa-cervical-landmarks/build_dataset.py --work-dir ~/csxa-build

Members are cached gzip-wrapped in ``<work-dir>/downloads``, so an interrupted build resumes and a rebuild needs no
network. The dataset goes to ``<work-dir>/dataset`` (or ``--out``): the task rows as parquet under ``tasks/`` (served as
the one config, ``strict``), the dataset card and ``build_report.json``. ``--limit N`` builds a partial dataset
(``dataset-partial``) from the first N archive members, ``--baselines FILE`` puts the table written by
``scripts/csxa-cervical-landmarks/baselines.py`` into the card, ``--card-only`` re-renders the card of an existing
build and ``--fetch-only`` only downloads.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import http.client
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
import openpyxl
import PIL
import pyarrow
import pyarrow.parquet
from PIL import Image, ImageDraw, ImageFilter

HOSTS = ("https://download.scidb.cn", "https://china.scidb.cn")
"""Science Data Bank serves the same file ids from both hosts; its gateway often answers 504 after 60 s, so the
attempts alternate between them."""
DATA_DOI = "10.57760/sciencedb.15391"
PAPER_DOI = "10.1038/s41597-024-03383-0"
ZIP_FILE_ID = "5dada884dd8d622531e826f2452e35d7"
ZIP_BYTES = 1_466_370_159
ZIP_MD5 = "bf2e959df985aa5e676302ce92a7ec3c"
"""Science Data Bank's MD5 of the whole archive (recorded; the build never downloads the whole archive)."""
MEMBERS_SHA256 = "26b13c919f9735162cb5934550c3f3e726c20fe115b114388068fe33c241b868"
"""SHA-256 of the sorted ``<name> <crc32> <size>`` lines of every file in the archive's central directory. With the
CRC-32 check of each member, this pins the contents of every file the build reads."""
XLSX_FILE_ID = "4deb4690ce87b3f491be184fb8d3b41f"
XLSX_BYTES = 8_637_658
XLSX_MD5 = "9c6d27010efc62554ffb1f16dc0a8cb3"
USER_AGENT = "Mozilla/5.0"
FETCH_WORKERS = 4
FETCH_ATTEMPTS = 40
RUN_GAP = 64 * 1024
RUN_BYTES = 24 * 1024**2
"""Members closer than ``RUN_GAP`` bytes are fetched together, up to ``RUN_BYTES`` per request (each request costs
about a minute before the first byte)."""
LOCAL_HEADER_SLACK = 1024
WORKERS = 2
SPAWN = multiprocessing.get_context("spawn")

SALT = "csxa-cervical-landmarks-v1"
LEVELS = ("C3", "C4", "C5", "C6", "C7")
CORNERS = ("TL", "TR", "BL", "BR")
NAMES = ("C2-BL", "C2-BR", "C2-CEN") + tuple(f"{level}-{corner}" for level in LEVELS for corner in CORNERS)
SOURCE_LABEL = {"C2-BL": "C2 bottom left", "C2-BR": "C2 bottom right", "C2-CEN": "C2 centroid"} | {
    f"{level}-{t}{s}": f"{level} {'top' if t == 'T' else 'bottom'} {'left' if s == 'L' else 'right'}"
    for level in LEVELS
    for t in "TB"
    for s in "LR"
}
"""The labelme label of each keypoint code in the CSXA files."""
ENDPLATES = (("C2", "B"),) + tuple((level, t) for level in LEVELS for t in "TB")
"""The 11 endplates, from C2's lower to C7's lower, each with an L and an R corner."""
TOLERANCE_MM = {name: 4.0 if name == "C2-CEN" else 3.0 for name in NAMES}
"""3 mm for every corner (about 16% of the vertebral body depth; CSXA publishes no inter-observer error, so this is a
design choice), 4 mm for the C2 centroid, which is defined by construction from the C2 corners (see below)."""
K_REQUIRED = {"strict": 23}
"""Keypoints that must be within tolerance for reward 1: all 23. The threshold rule allows a more lenient ``tasks``
config (at least k of 23) only at a k where blind shapes pass at most ``MAX_BLIND_PASS`` and the two-point oracle at
most ``MAX_ORACLE_PASS`` of the cases. The oracle passes more than that at every k (about 10% even at 23), so only
``strict`` ships; the build recomputes the floors and fails if some k below 23 would meet the bar."""
CONFIGS = ("strict",)
SPLITS = ("train", "validation", "test")
SPLIT_FRACTIONS = (0.7, 0.1, 0.2)
MAX_BLIND_PASS = 0.01
MAX_ORACLE_PASS = 0.05

MAX_POINT_SPREAD_PX = 2.0
"""A few keypoints are labelme polygons of 2 to 4 clicks within about a pixel of each other (double clicks); their
mean is used when the clicks span at most this, otherwise the keypoint does not parse."""
MAX_AGE_DIFFERENCE = 1
"""The file name codes sex and age; it must match the spreadsheet row of the same sequence number (sex exactly, age
within a year: two rows differ by one year)."""
WIDTH_RANGE_MM = (13.0, 26.0)
"""Plausible median width of the C3 to C6 upper endplates (anterior to posterior corner); outside it, the spreadsheet's
pixel equivalent does not fit the image."""
CENTROID_UP = 0.75
CENTROID_BACK = 0.20
"""The C2 centroid as CSXA marks it: from the midpoint of the C2 lower endplate, ``CENTROID_UP`` endplate lengths
perpendicular to the endplate toward the head and ``CENTROID_BACK`` endplate lengths along it toward the posterior
corner. A case is dropped when the key lies farther than its tolerance from this point."""
JPEG_QUALITY = 95
MAX_CHANNEL_DIFFERENCE = 8
OVERLAY_RADIUS_PX = 6
"""A case is dropped when a coloured pixel (channels more than ``MAX_CHANNEL_DIFFERENCE`` levels apart: the red frame,
toolbar and marks of the viewing software) or a transparent pixel (some captures have a transparent edge row or
column, rendered black) lies within this many pixels of a keypoint."""
DHASH_SIZE = 16
GRID = (80, 120)
GRID_AXIS_X = 32
GRID_AXIS_Y = (16, 96)
"""Landmark-aligned view used to find repeat images: the image is mapped so that the midpoints of the C2 and C7 lower
endplates land at ``(GRID_AXIS_X, GRID_AXIS_Y[0])`` and ``(GRID_AXIS_X, GRID_AXIS_Y[1])`` of an ``GRID`` grid (about
1.1 mm per cell), anterior to the left, bone bright, high-passed and normalised."""
GRID_BLUR = 3.0
SAME_RADIOGRAPH_CORRELATION = 0.80
COPY_HASH_BITS = 16
LIST_CORRELATION = 0.6
"""Two images are the same radiograph when their aligned views correlate at least ``SAME_RADIOGRAPH_CORRELATION`` (a
copy with another crop or display), or their 256-bit difference hashes are at most ``COPY_HASH_BITS`` apart (or that
close to each other's complement, for a capture with inverted grey levels: a copy whose two annotations differ aligns
less well); the one with the higher sequence number is dropped. Unrelated pairs reach a correlation of 0.77 and come
within 24 hash bits. A second exposure of one person would also pass the correlation rule; none can be told apart
from a copy, so it is dropped the same way. Every pair at or above ``LIST_CORRELATION``, or with hashes within
``LIST_HASH_BITS``, is listed in the build report."""
LIST_HASH_BITS = 32
FOLDS = 5
KMEANS_K = 5
KMEANS_RESTARTS = 4
KMEANS_SEED = 20261121
SWEEP_K = tuple(range(1, 24))
SHARD_BYTES = 500 * 1024**2

QUESTION = """This is a lateral cervical spine radiograph, {width} x {height} pixels, with the patient facing \
{facing}: anterior is image {anterior} and posterior is image {posterior}.{inverted} One pixel is {pixel_size} mm. The \
image is a screen capture from a viewing workstation; ignore burnt-in overlays such as text, side markers, a coloured \
frame or a software toolbar. Give the position of each of the 23 vertebral keypoints below in pixel coordinates of \
this image (x to the right, y down, origin at the top-left corner). A corner is the point where the endplate cortex \
meets the anterior or posterior wall of the vertebral body. In the codes, T and B mean the upper (top) and lower \
(bottom) endplate, and L and R the image side.

Keypoints (code: definition; tolerance):
{keypoints}

A keypoint counts as correct when it lies within its tolerance of the reference position marked by spine surgeons. \
The answer passes only when all 23 keypoints are correct.

End your reply with one line that gives every code above exactly once, written as shown:
Answer: {{"C2-BL": [x, y], "C2-BR": [x, y], "C2-CEN": [x, y], ..., "C7-BR": [x, y]}}"""
INVERTED = " The grey scale is inverted: bone appears dark."


# --------------------------------------------------------------------------------------
# The remote archive
# --------------------------------------------------------------------------------------
def http_range(file_id: str, start: int, end: int) -> bytes:
    """Bytes ``start`` to ``end`` (inclusive) of a Science Data Bank file, retried with backoff."""
    for attempt in range(FETCH_ATTEMPTS):
        url = f"{HOSTS[attempt % len(HOSTS)]}/download?fileId={file_id}"
        request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                if response.status != 206:
                    raise RuntimeError(f"range request answered with HTTP {response.status}")
                data = response.read()
            if len(data) != end - start + 1:
                raise RuntimeError(f"short read: {len(data)} of {end - start + 1} bytes")
            return data
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError, RuntimeError) as error:
            if attempt == FETCH_ATTEMPTS - 1:
                raise
            print(f"retrying bytes {start}-{end}: {error}", flush=True)
            time.sleep(min(60, 5 + 5 * attempt))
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


def central_directory(work: Path) -> list[Member]:
    """The archive's file list in archive order (cached), checked against the pinned digest."""
    cache = work / "downloads" / "central_directory.json"
    if not cache.exists():
        tail_start = ZIP_BYTES - 65558
        tail = http_range(ZIP_FILE_ID, tail_start, ZIP_BYTES - 1)
        eocd = tail.rfind(b"PK\x05\x06")
        entries, cd_size, cd_offset = struct.unpack("<HII", tail[eocd + 10 : eocd + 20])
        if 0xFFFFFFFF in (cd_size, cd_offset) or entries == 0xFFFF:
            locator = tail.rfind(b"PK\x06\x07")
            record = tail[struct.unpack("<Q", tail[locator + 8 : locator + 16])[0] - tail_start :][:56]
            cd_size, cd_offset = struct.unpack("<QQ", record[40:56])
        members = parse_central_directory(http_range(ZIP_FILE_ID, cd_offset, cd_offset + cd_size - 1))
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps([m.__dict__ for m in members], indent=0))
    members = [Member(**m) for m in json.loads(cache.read_text())]
    digest = members_digest(members)
    if digest != MEMBERS_SHA256:
        raise RuntimeError(f"the archive's file list changed: {digest} != {MEMBERS_SHA256}")
    return sorted((m for m in members if not m.name.endswith("/")), key=lambda m: m.offset)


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
    blob = http_range(ZIP_FILE_ID, run[0].offset, end)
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
            print(f"  {done}/{len(missing)}", flush=True)


def fetch_xlsx(work: Path) -> Path:
    path = work / "downloads" / "datasets.xlsx"
    if not path.exists():
        data = http_range(XLSX_FILE_ID, 0, XLSX_BYTES - 1)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if hashlib.md5(path.read_bytes()).hexdigest() != XLSX_MD5:
        raise RuntimeError("datasets.xlsx: MD5 mismatch")
    return path


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --------------------------------------------------------------------------------------
# Source records
# --------------------------------------------------------------------------------------
def spreadsheet(path: Path) -> dict[int, dict]:
    """Per sequence number: the spreadsheet's sex, age, classes and pixel equivalent."""
    sheet = openpyxl.load_workbook(path, read_only=True, data_only=True)["Basic information"]
    rows = {}
    for r in sheet.iter_rows(min_row=3, values_only=True):
        if not isinstance(r[0], int):
            continue
        rows[r[0]] = {
            "sex": int(r[1]),
            "age": int(r[2]),
            "disease_class": None if r[3] is None else int(r[3]),
            "curvature_class": None if r[4] is None else int(r[4]),
            "linear_scale_cm": float(r[5]),
            "pixel_equivalent": float(r[6]),
            "pixel_distance": float(r[7]),
        }
    return rows


def parse_points(shapes: list[dict]) -> tuple[np.ndarray | None, str | None]:
    """The 23 keypoints in ``NAMES`` order, or None and the reason they do not parse."""
    by_label: dict[str, list] = defaultdict(list)
    for shape in shapes:
        by_label[shape["label"]].append(shape["points"])
    if sorted(by_label) != sorted(SOURCE_LABEL.values()):
        return None, f"labels {sorted(set(by_label) ^ set(SOURCE_LABEL.values()))} missing or unknown"
    points = []
    for name in NAMES:
        clicks = by_label[SOURCE_LABEL[name]]
        if len(clicks) != 1:
            return None, f"{name} given {len(clicks)} times"
        p = np.array(clicks[0], dtype=float).reshape(-1, 2)
        spread = max(float(np.linalg.norm(a - b)) for a in p for b in p)
        if spread > MAX_POINT_SPREAD_PX:
            return None, f"{name} is a shape of {len(p)} points spanning {spread:.1f} px"
        points.append(p.mean(0))
    return np.array(points), None


def centroid_frame(points: np.ndarray, posterior: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Origin (C2 lower endplate midpoint), unit vector toward the posterior corner, unit normal toward the head, and
    the endplate length, all in image pixels."""
    left, right = points[NAMES.index("C2-BL")], points[NAMES.index("C2-BR")]
    back = right - left if posterior == "right" else left - right
    length = float(np.linalg.norm(back))
    u = back / length
    up = np.array([u[1], -u[0]])
    if up[1] > 0:  # y grows downward; the head is up
        up = -up
    return (left + right) / 2, u, up, length


def defined_centroid(points: np.ndarray, posterior: str) -> np.ndarray:
    origin, u, up, length = centroid_frame(points, posterior)
    return origin + length * (CENTROID_UP * up + CENTROID_BACK * u)


def endplate_mid(points: np.ndarray, level: str, t: str) -> np.ndarray:
    return (points[NAMES.index(f"{level}-{t}L")] + points[NAMES.index(f"{level}-{t}R")]) / 2


def body_widths_px(points: np.ndarray) -> list[float]:
    return [float(np.linalg.norm(points[NAMES.index(f"{v}-TL")] - points[NAMES.index(f"{v}-TR")])) for v in LEVELS[:4]]


# --------------------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------------------
def dhash(grey: Image.Image) -> np.ndarray:
    small = np.asarray(grey.resize((DHASH_SIZE + 1, DHASH_SIZE), Image.Resampling.LANCZOS), dtype=np.int16)
    return (small[:, 1:] > small[:, :-1]).ravel()


def image_facing(grey: np.ndarray, points: np.ndarray) -> tuple[int, str]:
    """Polarity (+1 bone bright, -1 inverted) and the posterior side read from the image.

    The C3 to C6 bodies are filled as quadrilaterals; the same mask is shifted one median body width to each side.
    Bodies brighter than the mean of the two shifted masks means bone is bright. With polarity applied, the brighter
    side is posterior (laminae, facets and spinous processes; the anterior side holds the airway and soft tissue).
    """
    mask = Image.new("L", (grey.shape[1], grey.shape[0]), 0)
    draw = ImageDraw.Draw(mask)
    for level in LEVELS[:4]:
        draw.polygon([tuple(points[NAMES.index(f"{level}-{c}")]) for c in ("TL", "TR", "BR", "BL")], fill=1)
    body = np.asarray(mask, dtype=bool)
    shift = max(1, round(float(np.median(body_widths_px(points)))))

    def shifted_mean(dx: int) -> float:
        moved = np.zeros_like(body)
        if dx > 0:
            moved[:, dx:] = body[:, :-dx]
        else:
            moved[:, :dx] = body[:, -dx:]
        return float(grey[moved].mean())

    left, right = shifted_mean(-shift), shifted_mean(shift)
    polarity = 1 if grey[body].mean() >= (left + right) / 2 else -1
    return polarity, "right" if polarity * (right - left) > 0 else "left"


def gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur with edge padding (``ImageFilter.GaussianBlur`` does not take float images)."""
    radius = int(3 * sigma)
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(image, radius, mode="edge")
    rows = np.apply_along_axis(np.convolve, 1, padded, kernel, mode="valid")
    return np.apply_along_axis(np.convolve, 0, rows, kernel, mode="valid")


def aligned_view(grey: Image.Image, points: np.ndarray, polarity: int, posterior: str) -> np.ndarray:
    """The landmark-aligned, high-passed, normalised view used to find repeat images (see ``GRID``)."""
    a, b = endplate_mid(points, "C2", "B"), endplate_mid(points, "C7", "B")
    v = (b - a) / (GRID_AXIS_Y[1] - GRID_AXIS_Y[0])
    ex = np.array([v[1], -v[0]]) * (1 if posterior == "right" else -1)
    ax, ay = GRID_AXIS_X, GRID_AXIS_Y[0]
    coefficients = (ex[0], v[0], a[0] - ax * ex[0] - ay * v[0], ex[1], v[1], a[1] - ax * ex[1] - ay * v[1])
    blurred = grey.filter(ImageFilter.GaussianBlur(float(np.linalg.norm(v)) / 2))
    view = np.asarray(blurred.transform(GRID, Image.Transform.AFFINE, coefficients, Image.Resampling.BILINEAR))
    view = polarity * view.astype(np.float64)
    high = view - gaussian_blur(view, GRID_BLUR)
    return ((high - high.mean()) / (high.std() + 1e-9)).astype(np.float32).ravel()


def process(path: str) -> dict:
    """Parse one cached member: keypoints, image checks, the task JPEG and the descriptors for repeat images."""
    raw = gzip.decompress(Path(path).read_bytes())
    record = json.loads(raw)
    points, point_problem = parse_points(record["shapes"])
    png = base64.b64decode(record["imageData"])
    source = Image.open(io.BytesIO(png))
    source.load()
    rgba = source.convert("RGBA")
    pixels = np.asarray(rgba)
    grey = Image.alpha_composite(Image.new("RGBA", rgba.size, (0, 0, 0, 255)), rgba).convert("L")
    out = io.BytesIO()
    grey.save(out, format="JPEG", quality=JPEG_QUALITY, optimize=False, progressive=False)
    info = {
        "json_sha256": sha256(raw),
        "png_sha256": sha256(png),
        "mode": source.mode,
        "width": grey.width,
        "height": grey.height,
        "json_size": [record["imageWidth"], record["imageHeight"]],
        "transparent_share": float((pixels[..., 3] < 255).mean()),
        "points": None if points is None else points.tolist(),
        "point_problem": point_problem,
        "jpeg": out.getvalue(),
        "dhash": np.packbits(dhash(grey)),
    }
    rgb = pixels[..., :3].astype(np.int16)
    coloured = np.maximum(np.abs(rgb[..., 0] - rgb[..., 1]), np.abs(rgb[..., 0] - rgb[..., 2])) > MAX_CHANNEL_DIFFERENCE
    info["colour_share"] = float(coloured.mean())
    overlay = coloured | (pixels[..., 3] < 255)
    if points is None:
        return info
    inside = bool((points >= 0).all() and (points[:, 0] < grey.width).all() and (points[:, 1] < grey.height).all())
    info["inside"] = inside
    if not inside:
        return info
    near = 0
    for x, y in np.rint(points).astype(int):
        r = OVERLAY_RADIUS_PX
        near += int(overlay[max(0, y - r) : y + r + 1, max(0, x - r) : x + r + 1].sum())
    info["overlay_near_keypoints"] = near
    polarity, posterior = image_facing(np.asarray(grey, dtype=np.float64), points)
    info["polarity"], info["image_posterior"] = polarity, posterior
    info["view"] = aligned_view(grey, points, polarity, posterior)
    return info


# --------------------------------------------------------------------------------------
# Repeat images
# --------------------------------------------------------------------------------------
def hash_distances(hashes: np.ndarray) -> np.ndarray:
    bits = np.unpackbits(hashes, axis=1).astype(np.float32)
    same = bits @ bits.T + (1 - bits) @ (1 - bits).T
    return bits.shape[1] - same


def view_correlations(views: np.ndarray) -> np.ndarray:
    return views @ views.T / views.shape[1]


# --------------------------------------------------------------------------------------
# Blind policies
# --------------------------------------------------------------------------------------
def hashed_order(items: list[str], purpose: str) -> list[str]:
    return sorted(items, key=lambda item: hashlib.sha256(f"{SALT}:{purpose}:{item}".encode()).hexdigest())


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


def normalised(case: dict) -> np.ndarray:
    return np.array(case["key_px"]) / [case["width"], case["height"]]


def centred_mm(case: dict) -> np.ndarray:
    return (np.array(case["key_px"]) - [case["width"] / 2, case["height"] / 2]) * case["pixel_mm"]


def blind_templates(cases: list[dict], folds: dict[str, int]) -> dict[str, dict[str, list]]:
    """Per fold, the shapes a blind policy learns from the other folds' keys: the mean, the median and ``KMEANS_K``
    k-means shapes, each in image-normalised coordinates (x / width, y / height) and in mm from the image centre. A
    blind policy knows the image size and pixel size (the prompt states them) but nothing else about the case."""
    templates = {}
    for fold in range(FOLDS):
        train = [c for c in cases if folds[c["source_id"]] != fold]
        entry = {}
        for space, f in (("norm", normalised), ("mm", centred_mm)):
            shapes = np.array([f(c) for c in train])
            entry[f"mean_{space}"] = shapes.mean(0).tolist()
            entry[f"median_{space}"] = np.median(shapes, 0).tolist()
            entry[f"kmeans_{space}"] = kmeans(shapes, KMEANS_K, KMEANS_SEED + fold).tolist()
        templates[str(fold)] = entry
    return templates


def place(shape: np.ndarray, space: str, case: dict) -> np.ndarray:
    """A template shape in the task image's pixels."""
    if space == "norm":
        return shape * [case["width"], case["height"]]
    return shape / case["pixel_mm"] + [case["width"] / 2, case["height"] / 2]


def n_within(guess: np.ndarray, case: dict) -> int:
    errors = np.linalg.norm(guess - np.array(case["key_px"]), axis=1) * case["pixel_mm"]
    return int((errors <= np.array([TOLERANCE_MM[n] for n in NAMES]) + 1e-9).sum())


def blind_scores(case: dict, template: dict[str, list]) -> dict[str, int]:
    scores = {}
    for space in ("norm", "mm"):
        for kind in ("mean", "median"):
            scores[f"{kind}_{space}"] = n_within(place(np.array(template[f"{kind}_{space}"]), space, case), case)
        for i, shape in enumerate(template[f"kmeans_{space}"]):
            scores[f"kmeans_{space}{i}"] = n_within(place(np.array(shape), space, case), case)
    return scores


def similarity(source: np.ndarray, target: np.ndarray) -> tuple[complex, complex]:
    """The similarity ``z -> a z + t`` (complex coordinates) mapping two source points exactly onto two targets."""
    zs, zt = source @ [1, 1j], target @ [1, 1j]
    a = (zt[1] - zt[0]) / (zs[1] - zs[0])
    return complex(a), complex(zt[0] - a * zs[0])


def oracle_guess(case: dict, template: dict[str, list]) -> np.ndarray:
    """The fold's mean mm shape placed by the similarity that maps its C2 centroid and C7 posterior-inferior corner
    onto the case's true points (not blind: it is given two keypoints)."""
    shape = np.array(template["mean_mm"])
    anchors = [NAMES.index("C2-CEN"), NAMES.index("C7-BR")]
    a, t = similarity(shape[anchors], np.array(case["key_px"])[anchors])
    z = a * (shape @ [1, 1j]) + t
    return np.stack([z.real, z.imag], axis=1)


# --------------------------------------------------------------------------------------
# Tasks
# --------------------------------------------------------------------------------------
def task_id(source_id: str) -> str:
    return hashlib.sha1(f"{SALT}:{source_id}".encode()).hexdigest()[:12]


def definition(name: str, anterior: str, posterior: str) -> str:
    if name == "C2-CEN":
        return (
            "C2 centroid, as marked in this dataset: start at the midpoint of the C2 lower endplate (between C2-BL "
            f"and C2-BR) and move {CENTROID_UP:g} endplate lengths (the C2-BL to C2-BR distance) perpendicular to "
            f"the endplate toward the head, then {CENTROID_BACK:g} endplate lengths parallel to it toward the "
            "posterior corner"
        )
    level, corner = name.split("-")
    endplate = "upper" if corner[0] == "T" else "lower"
    side = anterior if corner[1] == "L" else posterior
    wall = "anterior" if side == anterior else "posterior"
    image_side = "left" if corner[1] == "L" else "right"
    return f"{level} {endplate} endplate, {wall} corner (image {image_side} in this image)"


def question(width: int, height: int, pixel_mm: float, facing: str, inverted: bool) -> str:
    anterior = facing
    posterior = "right" if facing == "left" else "left"
    lines = "\n".join(f"- {name}: {definition(name, anterior, posterior)}; {TOLERANCE_MM[name]:g} mm" for name in NAMES)
    return QUESTION.format(
        width=width,
        height=height,
        facing=facing,
        anterior=anterior,
        posterior=posterior,
        inverted=INVERTED if inverted else "",
        pixel_size=f"{pixel_mm:g}",
        keypoints=lines,
    )


def answer(key_px: list[list[float]]) -> str:
    return json.dumps({n: [round(x, 1), round(y, 1)] for n, (x, y) in zip(NAMES, key_px)})


def features() -> datasets.Features:
    from datasets import Features, List, Value
    from datasets import Image as HFImage

    points = List(List(Value("float64"), length=2), length=len(NAMES))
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
            "names": List(Value("string"), length=len(NAMES)),
            "key_px": points,
            "pixel_size_mm": Value("float64"),
            "tolerance_mm": List(Value("float64"), length=len(NAMES)),
            "tolerance_px": List(Value("float64"), length=len(NAMES)),
            "k_required": Value("int32"),
            "facing": Value("string"),
            "inverted": Value("bool"),
            "c2_centroid_defined_px": List(Value("float64"), length=2),
            "c2_centroid_offset_mm": Value("float64"),
            "body_width_mm": Value("float64"),
            "blind_best_n_within": Value("int32"),
            "blind_best_policy": Value("string"),
            "oracle_n_within": Value("int32"),
            "sex": Value("string"),
            "age": Value("int32"),
            "disease_class": Value("int32"),
            "curvature_class": Value("int32"),
            "pixel_equivalent_px_per_cm": Value("float64"),
            "colour_share": Value("float64"),
            "source_member": Value("string"),
            "source_sha256": Value("string"),
            "png_sha256": Value("string"),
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
        if len(self.buffer) >= 64:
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


# --------------------------------------------------------------------------------------
# The build
# --------------------------------------------------------------------------------------
def case_problems(member: Member, meta: dict[int, dict], info: dict) -> tuple[list[tuple[str, str]], dict]:
    """Reasons (code, text) to drop a case, in the order of the filter steps (the first one counts), and the
    measurements made on the way (pixel size, facing, C2 centroid offset)."""
    stem = member.name.rsplit("/", 1)[1].removesuffix(".json")
    seq, sex, age = int(stem[:4]), int(stem[4]), int(stem[5:7])
    row = meta.get(seq)
    if row is None or row["sex"] != sex or abs(row["age"] - age) > MAX_AGE_DIFFERENCE:
        return [("metadata_mismatch", f"file name {stem} does not match spreadsheet row {seq}")], {}
    if info["point_problem"]:
        return [("points_unparsed", info["point_problem"])], {}
    if info["json_size"] != [info["width"], info["height"]] or not info["inside"]:
        return [("image_mismatch", "image size differs from the file, or a key lies outside the image")], {}
    points = np.array(info["points"])
    swapped = [
        f"{v}-{t}" for v, t in ENDPLATES if points[NAMES.index(f"{v}-{t}L"), 0] >= points[NAMES.index(f"{v}-{t}R"), 0]
    ]
    if swapped:
        return [("corner_order", f"L corner not left of R corner on endplates {swapped}")], {}
    mids = [endplate_mid(points, v, t)[1] for v, t in ENDPLATES]
    if any(b <= a for a, b in zip(mids, mids[1:])):
        return [("level_order", "endplate midpoints not in head-to-foot order")], {}
    _, u, _, _ = centroid_frame(points, "right")
    along = float((points[NAMES.index("C2-CEN")] - endplate_mid(points, "C2", "B")) @ u)
    posterior = "right" if along > 0 else "left"
    if posterior != info["image_posterior"]:
        text = f"keypoints say posterior is image {posterior}, the image says {info['image_posterior']}"
        return [("facing_undetermined", text)], {}
    pixel_mm = round(10 / row["pixel_equivalent"], 4)
    defined = defined_centroid(points, posterior)
    measured = {
        "pixel_mm": pixel_mm,
        "facing": "left" if posterior == "right" else "right",
        "defined_centroid": defined.tolist(),
        "centroid_offset_mm": float(np.linalg.norm(points[NAMES.index("C2-CEN")] - defined) * pixel_mm),
        "body_width_mm": float(np.median(body_widths_px(points)) * pixel_mm),
    }
    reasons = []
    if not WIDTH_RANGE_MM[0] <= measured["body_width_mm"] <= WIDTH_RANGE_MM[1]:
        reasons.append(("implausible_pixel_size", f"median C3-C6 endplate width {measured['body_width_mm']:.1f} mm"))
    if measured["centroid_offset_mm"] > TOLERANCE_MM["C2-CEN"]:
        reasons.append(
            ("centroid_off_definition", f"C2 centroid {measured['centroid_offset_mm']:.1f} mm from its definition")
        )
    if info["overlay_near_keypoints"]:
        text = f"{info['overlay_near_keypoints']} coloured or transparent pixels near keypoints"
        reasons.append(("overlay_near_keypoint", text))
    return reasons, measured


def sweep(cases: list[dict], key: str) -> dict[str, float]:
    return {str(k): round(statistics.fmean(c[key] >= k for c in cases), 4) if cases else 0.0 for k in SWEEP_K}


def lenient_k(floors: dict[str, dict[str, float]]) -> int | None:
    """The most lenient k below 23 at which blind shapes pass at most ``MAX_BLIND_PASS`` and the oracle at most
    ``MAX_ORACLE_PASS``, on the test split and on all cases (the threshold rule), or None."""
    passing = [
        k
        for k in SWEEP_K[:-1]
        if max(floors["blind_best_of_14_all"][str(k)], floors["blind_best_of_14_test"][str(k)]) <= MAX_BLIND_PASS
        and max(floors["oracle_all"][str(k)], floors["oracle_test"][str(k)]) <= MAX_ORACLE_PASS
    ]
    return min(passing) if passing else None


def run_build(work: Path, out: Path, limit: int | None, baselines: str | None) -> None:
    counts: Counter = Counter()
    meta = spreadsheet(fetch_xlsx(work))
    members = central_directory(work)
    counts["files_in_archive"] = len(members)
    counts["spreadsheet_rows"] = len(meta)
    if limit:
        members = members[:limit]
    fetch_all(work, members)

    with ProcessPoolExecutor(WORKERS, mp_context=SPAWN) as pool:
        infos = list(pool.map(process, [str(member_path(work, m.name)) for m in members], chunksize=8))
    counts["cases_read"] = len(members)

    excluded: dict[str, list[str]] = {}
    candidates, offsets = [], []
    for member, info in zip(members, infos):
        source_id = member.name.rsplit("/", 1)[1].removesuffix(".json")
        reasons, measured = case_problems(member, meta, info)
        if "centroid_offset_mm" in measured:
            offsets.append(measured["centroid_offset_mm"])
        if reasons:
            excluded[source_id] = [text for _, text in reasons]
            counts[f"dropped_{reasons[0][0]}"] += 1
            continue
        candidates.append(
            {
                "source_id": source_id,
                "member": member,
                "info": info,
                "row": meta[int(source_id[:4])],
                "key_px": info["points"],
                "width": info["width"],
                "height": info["height"],
                "inverted": info["polarity"] < 0,
            }
            | measured
        )
    counts["cases_after_quality_rules"] = len(candidates)
    if any(c["facing"] != "left" for c in candidates):
        raise NotImplementedError("a right-facing image: blind shapes and the oracle assume anterior is image left")

    # Repeat images over every candidate: copies of one radiograph are dropped (the earlier sequence number stays);
    # different images of one person stay together in one group.
    views = np.array([c["info"]["view"] for c in candidates])
    correlation = view_correlations(views)
    distance = hash_distances(np.array([c["info"]["dhash"] for c in candidates]))
    distance = np.minimum(distance, DHASH_SIZE**2 - distance)  # an inverted capture flips every bit
    n = len(candidates)
    upper = np.triu(np.ones((n, n), dtype=bool), 1)
    same_radiograph = (correlation >= SAME_RADIOGRAPH_CORRELATION) | (distance <= COPY_HASH_BITS)
    copy_pairs = np.argwhere(upper & same_radiograph)
    off_diagonal = correlation[upper]
    listed = np.argwhere(upper & ((correlation >= LIST_CORRELATION) | (distance <= LIST_HASH_BITS)))
    near_pairs = sorted(
        (
            {
                "a": candidates[i]["source_id"],
                "b": candidates[j]["source_id"],
                "correlation": round(float(correlation[i, j]), 4),
                "hash_bits": int(distance[i, j]),
            }
            for i, j in listed
        ),
        key=lambda p: (-p["correlation"], p["a"], p["b"]),
    )
    dropped = set()
    for i, j in copy_pairs:
        if i not in dropped and j not in dropped:
            dropped.add(int(j))
            excluded[candidates[j]["source_id"]] = [
                f"same radiograph as {candidates[i]['source_id']} (aligned correlation {correlation[i, j]:.3f}, "
                f"hash distance {int(distance[i, j])} bits)"
            ]
    counts["dropped_duplicate_image"] = len(dropped)
    cases = [case | {"group_id": case["source_id"]} for i, case in enumerate(candidates) if i not in dropped]
    counts["cases_after_repeat_check"] = len(cases)

    # Splits by group: a salted hash orders the groups; the first 70% go to train, the next 10% to validation.
    groups = hashed_order(sorted({c["group_id"] for c in cases}), "split")
    bounds = np.cumsum(SPLIT_FRACTIONS) * len(groups)
    split_of = {g: SPLITS[int(np.searchsorted(bounds, i, side="right"))] for i, g in enumerate(groups)}

    # Guessable-case filter (every config) and the floors behind the choice of k.
    folds = {c: i % FOLDS for i, c in enumerate(hashed_order(sorted(c["source_id"] for c in cases), "fold"))}
    templates = blind_templates(cases, folds)
    for case in cases:
        template = templates[str(folds[case["source_id"]])]
        scores = blind_scores(case, template)
        best = max(scores, key=lambda name: (scores[name], name))
        case["blind_best_policy"], case["blind_best_n_within"] = best, scores[best]
        case["oracle_n_within"] = n_within(oracle_guess(case, template), case)
        case["split"] = split_of[case["group_id"]]
    floors = {
        "blind_best_of_14_all": sweep(cases, "blind_best_n_within"),
        "blind_best_of_14_test": sweep([c for c in cases if c["split"] == "test"], "blind_best_n_within"),
        "oracle_all": sweep(cases, "oracle_n_within"),
        "oracle_test": sweep([c for c in cases if c["split"] == "test"], "oracle_n_within"),
    }
    if not limit and lenient_k(floors) is not None:
        raise RuntimeError(f"k = {lenient_k(floors)} meets the threshold bar: add a `tasks` config ({floors})")
    tasks = []
    for case in cases:
        if case["blind_best_n_within"] >= K_REQUIRED["strict"]:
            excluded[case["source_id"]] = [f"blind {case['blind_best_policy']} reaches {case['blind_best_n_within']}"]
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
            (c for c in tasks if c["split"] == split),
            key=lambda c: hashlib.sha256(f"{SALT}:rank:{task_id(c['source_id'])}".encode()).hexdigest(),
        )
        image_bytes = sum(len(c["info"]["jpeg"]) for c in ordered)
        writer = SplitWriter(out / "tasks", split, len(ordered), image_bytes, schema)
        summary[split] = []
        for rank, case in enumerate(ordered):
            row = task_row(case, rank)
            writer.add(row)
            summary[split].append(
                {k: v for k, v in row.items() if k != "image"} | {"jpeg_bytes": len(case["info"]["jpeg"])}
            )
        writer.close()
        print(f"wrote {split}: {len(ordered)} tasks", flush=True)

    split_stats = {split: describe(summary[split]) for split in SPLITS}
    split_stats["all"] = describe([r for split in SPLITS for r in summary[split]])
    offsets = np.array(offsets)
    kept = np.array([c["centroid_offset_mm"] for c in tasks])
    report = {
        "partial": bool(limit),
        "settings": settings(),
        "sources": {
            "data_doi": DATA_DOI,
            "paper_doi": PAPER_DOI,
            "hosts": list(HOSTS),
            "zip_file_id": ZIP_FILE_ID,
            "zip_bytes": ZIP_BYTES,
            "zip_md5": ZIP_MD5,
            "members_sha256": MEMBERS_SHA256,
            "xlsx_file_id": XLSX_FILE_ID,
            "xlsx_bytes": XLSX_BYTES,
            "xlsx_md5": XLSX_MD5,
        },
        "counts": dict(sorted(counts.items())),
        "centroid_definition": {
            "cases": len(offsets),
            "offset_mm_percentiles": {
                str(p): round(float(np.percentile(offsets, p)), 3) for p in (5, 25, 50, 75, 90, 95, 99, 100)
            },
            "within_3mm": round(float((offsets <= 3).mean()), 4),
            "within_4mm": round(float((offsets <= 4).mean()), 4),
            "tasks_offset_mm_percentiles": {str(p): round(float(np.percentile(kept, p)), 3) for p in (50, 95, 100)},
        },
        "repeat_check": {
            "aligned_correlation_percentiles": {
                str(p): round(float(np.percentile(off_diagonal, p)), 4) for p in (50, 99, 99.9, 99.99)
            },
            "pairs": near_pairs,
        },
        "floors": floors,
        "configs": {config: split_stats for config in CONFIGS},
        "splits": {split: sorted({r["group_id"] for r in summary[split]}) for split in SPLITS},
        "folds": dict(sorted(folds.items())),
        "blind_templates": templates,
        "excluded": [{"source_id": s, "reasons": r} for s, r in sorted(excluded.items())],
        "source_sha256": {
            c["source_id"]: c["info"]["json_sha256"] for c in sorted(tasks, key=lambda c: c["source_id"])
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pillow": PIL.__version__,
            "openpyxl": openpyxl.__version__,
            "datasets": datasets.__version__,
            "pyarrow": pyarrow.__version__,
        },
    }
    (out / "build_report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    (out / "README.md").write_text(dataset_card(report, baselines))
    print(json.dumps({s: split_stats[s]["tasks"] for s in (*SPLITS, "all")}))


def task_row(case: dict, rank: int) -> dict:
    info, row, pixel_mm = case["info"], case["row"], case["pixel_mm"]
    tol_mm = [TOLERANCE_MM[n] for n in NAMES]
    return {
        "task_id": task_id(case["source_id"]),
        "source_id": case["source_id"],
        "group_id": case["group_id"],
        "case_id": case["source_id"],
        "rank": rank,
        "question": question(info["width"], info["height"], pixel_mm, case["facing"], case["inverted"]),
        "answer": answer(case["key_px"]),
        "image": {"bytes": info["jpeg"], "path": None},
        "width": info["width"],
        "height": info["height"],
        "names": list(NAMES),
        "key_px": case["key_px"],
        "pixel_size_mm": pixel_mm,
        "tolerance_mm": tol_mm,
        "tolerance_px": [t / pixel_mm for t in tol_mm],
        "k_required": K_REQUIRED["strict"],
        "facing": case["facing"],
        "inverted": case["inverted"],
        "c2_centroid_defined_px": case["defined_centroid"],
        "c2_centroid_offset_mm": case["centroid_offset_mm"],
        "body_width_mm": case["body_width_mm"],
        "blind_best_n_within": case["blind_best_n_within"],
        "blind_best_policy": case["blind_best_policy"],
        "oracle_n_within": case["oracle_n_within"],
        "sex": "female" if row["sex"] == 1 else "male",
        "age": row["age"],
        "disease_class": row["disease_class"],
        "curvature_class": row["curvature_class"],
        "pixel_equivalent_px_per_cm": row["pixel_equivalent"],
        "colour_share": info["colour_share"],
        "source_member": case["member"].name,
        "source_sha256": info["json_sha256"],
        "png_sha256": info["png_sha256"],
        "jpeg_sha256": sha256(info["jpeg"]),
    }


def describe(rows: list[dict]) -> dict:
    if not rows:
        return {"tasks": 0, "cases": 0, "groups": 0}
    return {
        "tasks": len(rows),
        "cases": len({r["case_id"] for r in rows}),
        "groups": len({r["group_id"] for r in rows}),
        "inverted": sum(r["inverted"] for r in rows),
        "female": sum(r["sex"] == "female" for r in rows),
        "age_median": statistics.median(r["age"] for r in rows),
        "pixel_size_mm_median": round(statistics.median(r["pixel_size_mm"] for r in rows), 4),
        "pixel_size_mm_range": [min(r["pixel_size_mm"] for r in rows), max(r["pixel_size_mm"] for r in rows)],
        "jpeg_kb_median": round(statistics.median(r["jpeg_bytes"] for r in rows) / 1e3, 1),
        "jpeg_kb_max": round(max(r["jpeg_bytes"] for r in rows) / 1e3, 1),
        "blind_best_n_within_max": max(r["blind_best_n_within"] for r in rows),
        "oracle_n_within_max": max(r["oracle_n_within"] for r in rows),
    }


def settings() -> dict:
    return {
        "salt": SALT,
        "names": list(NAMES),
        "source_labels": SOURCE_LABEL,
        "tolerance_mm": TOLERANCE_MM,
        "k_required": K_REQUIRED,
        "split_fractions": list(SPLIT_FRACTIONS),
        "max_blind_pass": MAX_BLIND_PASS,
        "max_oracle_pass": MAX_ORACLE_PASS,
        "max_point_spread_px": MAX_POINT_SPREAD_PX,
        "max_age_difference": MAX_AGE_DIFFERENCE,
        "width_range_mm": list(WIDTH_RANGE_MM),
        "centroid_up": CENTROID_UP,
        "centroid_back": CENTROID_BACK,
        "jpeg_quality": JPEG_QUALITY,
        "max_channel_difference": MAX_CHANNEL_DIFFERENCE,
        "overlay_radius_px": OVERLAY_RADIUS_PX,
        "dhash_size": DHASH_SIZE,
        "grid": list(GRID),
        "grid_axis_x": GRID_AXIS_X,
        "grid_axis_y": list(GRID_AXIS_Y),
        "grid_blur": GRID_BLUR,
        "same_radiograph_correlation": SAME_RADIOGRAPH_CORRELATION,
        "copy_hash_bits": COPY_HASH_BITS,
        "list_correlation": LIST_CORRELATION,
        "list_hash_bits": LIST_HASH_BITS,
        "folds": FOLDS,
        "kmeans_k": KMEANS_K,
        "kmeans_restarts": KMEANS_RESTARTS,
        "kmeans_seed": KMEANS_SEED,
        "question_template": QUESTION,
        "inverted_sentence": INVERTED,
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


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


COLUMN_DOCS = [
    ["`task_id`", 'first 12 hex digits of sha1(salt + ":" + source_id); says nothing about the key'],
    ["`source_id`, `case_id`", "the CSXA file name (sequence number, sex code, age)"],
    ["`group_id`", "the person (one image each after the repeat check, so equal to `source_id`)"],
    ["`rank`", "seeded order within the split; the environment serves tasks in this order"],
    ["`question`", "the exact prompt"],
    ["`answer`", "content of the expected `Answer:` line: a JSON object of the 23 key positions (0.1 px)"],
    ["`image`, `width`, `height`", "the task image (greyscale JPEG at the source resolution) and its size in pixels"],
    ["`names`", "the 23 keypoint codes, in the order of every per-keypoint column"],
    ["`key_px`", "the key `[x, y]` of each keypoint in image pixels (the CSXA annotation)"],
    [
        "`pixel_size_mm`",
        "mm per pixel, 10 / pixel equivalent (px per cm), as stated in the prompt and used by the scorer",
    ],
    ["`tolerance_mm`, `tolerance_px`", "each keypoint's tolerance, in mm and in image pixels"],
    ["`k_required`", "keypoints needed within tolerance for reward 1 (23)"],
    ["`facing`", "which way the patient faces (anterior side of the image); `left` in every task"],
    ["`inverted`", "the capture shows the radiograph with inverted grey levels (bone dark); the prompt says so"],
    ["`c2_centroid_defined_px`", "the C2 centroid by the prompt's construction from the two C2 corners"],
    ["`c2_centroid_offset_mm`", "distance from that point to the key's C2 centroid"],
    ["`body_width_mm`", "median width of the C3 to C6 upper endplates (anterior to posterior corner)"],
    ["`blind_best_n_within`, `blind_best_policy`", "best cross-fitted blind shape and its keypoints within tolerance"],
    ["`oracle_n_within`", "keypoints within tolerance for the two-point oracle (true C2-CEN and C7-BR given)"],
    ["`sex`, `age`", "from the CSXA spreadsheet (and the file name)"],
    ["`disease_class`", "CSXA class: 1 cervical spondylosis, 2 healthy"],
    ["`curvature_class`", "CSXA class: 1 lordotic, 2 straight, 3 sigmoid 1, 4 sigmoid 2, 5 kyphotic"],
    ["`pixel_equivalent_px_per_cm`", "the spreadsheet's pixel equivalent (from the image's linear scale)"],
    ["`colour_share`", "share of coloured pixels (frame, toolbar) in the source capture"],
    ["`source_member`, `source_sha256`", "the file's path in `datasets-JSON.zip` and SHA-256 of its bytes"],
    ["`png_sha256`, `jpeg_sha256`", "SHA-256 of the embedded source PNG and of the task image"],
]


def card_header(report: dict) -> str:
    n = report["configs"]["strict"]["all"]["tasks"]
    size = "1K<n<10K" if n >= 1000 else "n<1K"
    return f"""---
license: cc-by-4.0
language:
- en
pretty_name: csxa-cervical-landmarks
size_categories:
- {size}
task_categories:
- visual-question-answering
- keypoint-detection
tags:
- medical
- radiology
- cervical-spine
- spine
- landmark-detection
- csxa
- verifiers
configs:
- config_name: strict
  default: true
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
    c, s, stats = report["counts"], report["settings"], report["configs"]["strict"]
    cen, repeat, floors = report["centroid_definition"], report["repeat_check"], report["floors"]
    steps = [
        ["Files in `datasets-JSON.zip` (one image each, 23 keypoints)", "", c["files_in_archive"]],
        ["File name (sex, age) does not match the spreadsheet row", c.get("dropped_metadata_mismatch", 0), ""],
        ["A keypoint missing, repeated or not a single point", c.get("dropped_points_unparsed", 0), ""],
        ["Image size differs from the file, or a keypoint outside the image", c.get("dropped_image_mismatch", 0), ""],
        ["L corner not left of R corner on some endplate", c.get("dropped_corner_order", 0), ""],
        ["Endplates not in head-to-foot order", c.get("dropped_level_order", 0), ""],
        ["Facing from keypoints and from the image disagree", c.get("dropped_facing_undetermined", 0), ""],
        [
            f"Median C3-C6 endplate width outside {s['width_range_mm'][0]:g}-{s['width_range_mm'][1]:g} mm",
            c.get("dropped_implausible_pixel_size", 0),
            "",
        ],
        ["Key C2 centroid more than 4 mm from its definition", c.get("dropped_centroid_off_definition", 0), ""],
        ["Coloured or transparent pixel near a keypoint", c.get("dropped_overlay_near_keypoint", 0), ""],
        ["Cases after the quality rules", "", c["cases_after_quality_rules"]],
        ["Same radiograph as an image kept earlier (copy under another id)", c.get("dropped_duplicate_image", 0), ""],
        ["Cases after the repeat-image check", "", c["cases_after_repeat_check"]],
        ["A blind shape passes (all 23 within tolerance)", c.get("dropped_blind_guessable", 0), ""],
        ["Tasks", "", c["tasks"]],
    ]
    split_rows = [
        [split, stats[split]["tasks"], stats[split]["cases"], stats[split]["groups"], stats[split].get("inverted", 0)]
        for split in (*SPLITS, "all")
    ]
    sweep_rows = [
        [
            k,
            pct(floors["blind_best_of_14_all"][str(k)]),
            pct(floors["blind_best_of_14_test"][str(k)]),
            pct(floors["oracle_all"][str(k)]),
            pct(floors["oracle_test"][str(k)]),
        ]
        for k in range(15, 24)
    ]
    percentiles = cen["offset_mm_percentiles"]
    same = [
        p
        for p in repeat["pairs"]
        if p["correlation"] >= s["same_radiograph_correlation"] or p["hash_bits"] <= s["copy_hash_bits"]
    ]
    below = [p for p in repeat["pairs"] if p not in same][:10]
    closest = max((p["correlation"] for p in repeat["pairs"] if p not in same), default=0.0)
    closest_bits = min((p["hash_bits"] for p in repeat["pairs"] if p not in same), default=256)
    pairs = [[f"`{p['a']}`", f"`{p['b']}`", f"{p['correlation']:.3f}", p["hash_bits"]] for p in below]
    background = repeat["aligned_correlation_percentiles"]
    baseline_text = baselines.strip() if baselines else "Not computed for this build."
    example = question(1000, 1000, 0.1, "left", False)
    example = example.replace("1000 x 1000", "<width> x <height>").replace("is 0.1 mm", "is <pixel size> mm")
    all_stats = stats["all"]
    return f"""{card_header(report)}
# csxa-cervical-landmarks

Each task is one lateral cervical spine radiograph from the Cervical Spine X-ray Atlas (CSXA). The model gives the
pixel position of the 23 CSXA vertebral keypoints (both corners of the C2 lower endplate, the C2 centroid, and the
four body corners of C3 to C7) as one JSON object on an `Answer:` line. Every corner has a tolerance of 3 mm and the C2
centroid 4 mm; the prompt states the image's pixel size. The reward is 1 only when all 23 keypoints lie within
tolerance of the key. One task is one image with one answer.

There are {all_stats["tasks"]:,} tasks from {all_stats["groups"]:,} people in one config, `strict`. The data is what
the `csxa-cervical-landmarks` [Verifiers](https://github.com/PrimeIntellect-ai/verifiers) environment serves: a
benchmark (`test` split) and an RL environment (`train`, `validation`). No model has been run on these tasks; every
pass rate below is a fixed policy.

## Source and licence

[CSXA V3.0](https://doi.org/{DATA_DOI}) (Science Data Bank) holds 4,963 lateral cervical spine radiographs from
Dongzhimen Hospital, Beijing, described as one per person, each with 23 keypoints annotated in labelme, and a
spreadsheet with sex, age, a pixel equivalent measured on the image's linear scale, a disease class and a curvature
class. Fig. 1C of the paper shows one orthopaedic spine surgeon annotating every image and three more checking the
annotations in sequence and re-annotating points; the four then discussed the re-annotated points until they agreed.
The Methods add that the cross-checked labels went to a senior orthopaedic spine surgeon (over 12 years of
experience) for final review. The key is the published annotation. The data is released
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and so is this derivative. Please cite:

- Ran, Y., Qin, W., Qin, C. et al. A high-quality dataset featuring classified and annotated cervical spine X-ray
  atlas. Scientific Data 11, 625 (2024). <https://doi.org/{PAPER_DOI}>
- Cervical Spine X-ray Atlas (CSXA), Science Data Bank. <https://doi.org/{DATA_DOI}>

Changes made: each image (a PNG embedded in its labelme file) was converted to 8-bit greyscale at its own resolution,
with transparent pixels shown black, and saved as a baseline JPEG (quality {s["jpeg_quality"]}, no EXIF, no comments).
The images are screen captures from a viewing workstation; burnt-in text (window and level values), side markers, a
red frame and an input-method toolbar are left as they are. Nothing was drawn on the images.

## The prompt

Every task uses this text with its own image size and pixel size (and, for the {all_stats.get("inverted", 0)} inverted
captures, one more sentence saying so):

```text
{example}
```

## How the tasks are made

1. **Keypoints.** The 23 labelme points of each file, by label. A few points are stored as polygons of 2 to 4 clicks
   within about a pixel (double clicks); their mean is used when they span at most {s["max_point_spread_px"]:g} px.
   CSXA names corners by image side: in every file the L corner of an endplate has the smaller x.
1. **Metadata.** The file name codes sequence number, sex and age; they must match the spreadsheet row (sex exactly,
   age within a year; two rows differ by one year).
1. **Order.** On every endplate the L corner lies left of the R corner, and the 11 endplates (C2 lower to C7 lower) run
   from head to foot.
1. **Facing.** Read twice: from the keypoints (the C2 centroid lies toward the posterior corner of the C2 endplate) and
   from the image (with the grey-scale polarity measured on the vertebral bodies, the strip one body width behind the
   bodies, with the posterior elements, is brighter than the strip in front, with the airway). A case is dropped when
   they disagree. Every task faces left, so L is anterior and R posterior; the prompt says so in anatomical terms and in
   image terms.
1. **Pixel size.** 10 / the spreadsheet's pixel equivalent (px per cm), rounded to 4 decimals. A case is dropped when
   the median C3-C6 upper endplate width is outside {s["width_range_mm"][0]:g} to {s["width_range_mm"][1]:g} mm.
1. **C2 centroid.** CSXA gives no geometric definition of its "C2 centroid", and the obvious reading (the centre of the
   body below the dens) lies 2 to 5 mm below the key. The prompt defines it by construction from the two C2 corners:
   from the midpoint of the C2 lower endplate, {s["centroid_up"]:g} endplate lengths toward the head, perpendicular to
   the endplate, and {s["centroid_back"]:g} endplate lengths toward the posterior corner. Over the {cen["cases"]:,} cases
   that pass the parse, order and facing checks the key lies within 3 mm of the defined point in {pct(cen["within_3mm"])} of cases and within
   4 mm in {pct(cen["within_4mm"])} (median {percentiles["50"]:.2f} mm, 95th percentile {percentiles["95"]:.2f} mm). A
   case is dropped when the key is more than 4 mm (its tolerance) from the defined point, so the stated definition
   locates the key within tolerance in every task.
1. **Overlays.** A case is dropped when a coloured pixel (the software's frame, toolbar or marks) or a transparent
   pixel lies within {s["overlay_radius_px"]} pixels of a keypoint, so no burnt-in mark can point at a key.
1. **Repeat images.** Each image is mapped onto a common frame by its own key (the midpoints of the C2 and C7 lower
   endplates fixed), high-passed, with bone made bright, and every pair is correlated; a 256-bit difference hash of the
   whole image is compared too (a capture with inverted grey levels against the complement). Two images are the same
   radiograph when the aligned views correlate at least {s["same_radiograph_correlation"]:g} (a copy with another crop
   or display) or the hashes are at most {s["copy_hash_bits"]} bits apart (a copy annotated twice, which aligns less
   well); the image with the higher sequence number is dropped. Unrelated pairs correlate at {background["50"]:.2f}
   (median) and {background["99.99"]:.2f} (99.99th percentile); the closest kept pair at {closest:.3f} (looked at:
   different people), and the closest kept hashes {closest_bits} bits apart. A second exposure of one person
   would be dropped the same way, so every group is one image and one person.
1. **Splits.** Groups are ordered by a salted hash; the first 70% go to train, the next 10% to validation and the rest
   to test.
1. **Guessable-case filter.** Cases are assigned to {s["folds"]} folds by a salted hash. For each fold a blind policy
   learns shapes from the other folds' keys: the mean, the median and {s["kmeans_k"]} k-means shapes, in image-
   normalised coordinates and in mm from the image centre (14 shapes). A case is dropped when any of them puts all 23
   keypoints within tolerance.

No model took part in choosing tasks. Selection uses the annotations, the spreadsheet, the images, fixed seeds and
fixed scripts only.

## Counts at every step

{table(["Step", "Removed", "Left"], steps)}

## Repeat images

{len(same)} pairs among the cases that passed the quality rules are the same radiograph under two ids by the rule
above (aligned correlation {min((p["correlation"] for p in same), default=0):.3f} to
{max((p["correlation"] for p in same), default=0):.3f}). The pairs were looked at side by side: copies, sometimes
re-captured with another crop, toolbar or inverted display, and sometimes with ages that differ in the file names. All
pairs are listed in `build_report.json`. The closest pairs below the rule, all kept:

{table(["Image", "Image", "Correlation", "Hash bits"], pairs)}

## Splits

{table(["Split", "Tasks", "Cases", "People", "Inverted"], split_rows)}

The split membership by group is in `build_report.json`.

## Why only `strict`

A more lenient config (pass at k of 23 keypoints) was considered. The rule for choosing k: the most lenient k at which
the blind shapes pass at most {pct(s["max_blind_pass"])} of cases and a two-point oracle at most
{pct(s["max_oracle_pass"])}, on the test split and on all cases. The oracle takes the fold's mean shape (mm) and places
it with the similarity transform that maps its C2 centroid and C7 posterior-inferior corner (`C7-BR`) onto the true
points. Measured over all cases before the blind filter:

{table(["k", "Blind, all", "Blind, test", "Oracle, all", "Oracle, test"], sweep_rows)}

No k meets the oracle bar, not even 23, so only `strict` ships. At 23 the oracle still passes about one case in ten:
for those spines the average shape between C2 and C7 lies within 3 mm of every corner. The oracle is not a blind
policy (it is given two keypoints exactly), so these cases stay. The search before this build put the oracle at 4.9%
at 23; that figure came from its 102-case pilot sample and its own floor script (leave-one-out mean shape), while
this build cross-fits the oracle over every case.

## Columns

{table(["Column", "Meaning"], COLUMN_DOCS)}

## Baselines

Recompute with `scripts/csxa-cervical-landmarks/baselines.py`.

{baseline_text}

## Limitations

- No model has been run on these tasks. In a pilot before this build, a frontier agent working on 8 images placed 83%
  of points within 3 mm (mean error 1.83 mm) but passed 0 of 8 with all 23 required; 12 to 22 of 23 were within
  tolerance. Its prompt defined the C2 centroid as the centre of the body; applying this build's construction to its
  own C2 corners, one pilot case (`csxa-04`) reaches 23 of 23 and another 22.
- CSXA publishes no inter-observer error, and the key is one consensus annotation, so the 3 mm tolerance (about 16% of
  the vertebral body depth) is a design choice, not a measured expert agreement. Reader noise of about 1 mm per corner
  would make a second expert miss one of 23 corners now and then, so the expert pass rate is probably below 100%.
- The C2 centroid follows a construction fitted to the CSXA annotations, not an anatomical landmark; it is graded at
  4 mm.
- Pixel sizes come from the spreadsheet's pixel equivalent, one ruler measurement per image, checked only for plausible
  vertebral widths. An error of a few percent changes a 3 mm tolerance by about 0.1 mm.
- The images are low resolution (median {all_stats.get("pixel_size_mm_median", 0):g} mm per pixel), so 3 mm is about 8
  pixels on most images.
- CSXA gives no person ids. The repeat check finds the same radiograph under another id at any crop or display
  polarity; a person radiographed twice in very different posture might not be found.
- Not for clinical use.

Built by `generators/csxa-cervical-landmarks/build_dataset.py`. `build_report.json` records the settings, the pinned
archive and spreadsheet, the SHA-256 of every source file, the C2 centroid spread, the closest image pairs, the blind
shapes of every fold, the floors, every excluded file with its reason, and the library versions.

```python
from datasets import load_dataset

test = load_dataset("__REPO_ID__", "strict", split="test")
```
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="~/csxa-build", help="Download cache and default output root.")
    parser.add_argument("--out", help="Dataset directory (default: <work-dir>/dataset, or dataset-partial).")
    parser.add_argument("--limit", type=int, help="Partial build from the first N archive members.")
    parser.add_argument("--baselines", help="Markdown table from scripts/csxa-cervical-landmarks/baselines.py.")
    parser.add_argument("--card-only", action="store_true", help="Re-render the card of an existing build.")
    parser.add_argument("--fetch-only", action="store_true", help="Only download the sources into the cache.")
    args = parser.parse_args()
    work = Path(args.work_dir).expanduser()
    out = Path(args.out).expanduser() if args.out else work / ("dataset-partial" if args.limit else "dataset")
    baselines = Path(args.baselines).read_text() if args.baselines else None
    if args.card_only:
        report = json.loads((out / "build_report.json").read_text())
        (out / "README.md").write_text(dataset_card(report, baselines))
        return 0
    if args.fetch_only:
        fetch_xlsx(work)
        fetch_all(work, central_directory(work))
        return 0
    run_build(work, out, args.limit, baselines)
    return 0


if __name__ == "__main__":
    sys.exit(main())
