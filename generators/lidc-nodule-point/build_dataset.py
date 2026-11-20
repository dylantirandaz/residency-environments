# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "datasets>=4.0",
#     "defusedxml>=0.7",
#     "numpy>=2.1",
#     "pillow>=11.0",
#     "pyarrow>=17.0",
#     "pydicom>=3.0",
#     "scipy>=1.14",
# ]
#
# [tool.uv]
# exclude-newer = "2026-11-01T00:00:00Z"
# ///
"""Build the ``lidc-nodule-point`` dataset from LIDC-IDRI (TCIA, CC BY 3.0).

A task is one axial chest CT slice in a lung window on which at least two LIDC-IDRI thoracic radiologists outlined
one nodule of at least 3 mm and nobody marked anything else. The answer is the nodule's centre, the mean of
the readers' contour centroids, on a 0-1000 canvas. Inputs: the LIDC XML read files (one zip from the TCIA website,
checksum-pinned), the NBIA series list (its CT part pinned), and one DICOM slice per task from TCIA's public NBIA API.
No login is needed.

    uv run generators/lidc-nodule-point/build_dataset.py --work-dir ~/lidc-build

Downloads are cached in ``<work-dir>/downloads``, so an interrupted build resumes and a rebuild needs no network. The
dataset goes to ``<work-dir>/dataset`` (or ``--out``): the ``tasks`` and ``hard`` configs as parquet, the dataset card
and ``build_report.json``. ``--patients N`` builds a small partial dataset (``dataset-partial``) from N patients of
each split. ``--baselines FILE`` puts the table written by ``scripts/lidc-nodule-point/baselines.py`` into the card, and
``--card-only`` re-renders the card of an existing build.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import multiprocessing
import platform
import shutil
import statistics
import sys
import textwrap
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import datasets
import detectors
import numpy as np
import PIL
import pyarrow
import pyarrow.parquet
import pydicom
import scipy
from defusedxml import ElementTree
from PIL import Image

SOURCE_XML = "https://www.cancerimagingarchive.net/wp-content/uploads/LIDC-XML-only.zip"
SOURCE_XML_SHA256 = "644557a3aa305602609c718b0cae33a93be762e8901a80bcd9df735b0ec6ab90"
NBIA = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
SERIES_LIST = f"{NBIA}/getSeries?Collection=LIDC-IDRI"
CT_SERIES_SHA256 = "16a534574e1bc617b0159a34d8e67a3baad010401f4a454fc107b8de1060c192"
"""SHA-256 of the sorted ``<SeriesInstanceUID> <PatientID>`` lines of the 1,018 CT series in the NBIA series list. The
list also holds timestamps and segmentation series that change over time, so only the part the build uses is pinned."""
SLICE = NBIA + "/getSingleImage?SeriesInstanceUID={series}&SOPInstanceUID={sop}"
USER_AGENT = "lidc-nodule-point-build/1.0"
FETCH_WORKERS = 4
WORKERS = 2
SPAWN = multiprocessing.get_context("spawn")
"""Render workers start fresh: the build also runs download threads, and forking a threaded process is unsafe."""

CANVAS = detectors.CANVAS
GRID = detectors.GRID
RADIUS = detectors.RADIUS
"""Grading radius in canvas units: 15.4 CT pixels, about 11 mm at 0.7 mm per pixel, 2.5 median nodule radii."""
WINDOW_HU = detectors.WINDOW_HU
JPEG_QUALITY = 95
MAX_SESSIONS = 4
"""LIDC-IDRI had up to four readers per scan; a read file with more sessions may repeat reads and inflate agreement."""
LINK_PX = 15.0
"""Two readers' nodules are one nodule when, on a slice both outlined, their contour centroids are this close
(CT px)."""
MIN_READERS = 2
SPREAD_PX = 8.0
"""On a task slice, every two readers' contour centroids lie within this distance (CT px)."""
MIN_DIAMETER_MM = 3.0
TRAIN_GAP_MM = 3.0
"""Training slices of one nodule lie at least this far apart in z."""
Z_TOLERANCE_MM = 0.05
SALT = "lidc-nodule-point-v1"
SHARES = {"test": 0.2, "validation": 0.1}
"""Shares of patients held out; the rest is training."""
SPLITS = ("train", "validation", "test")
CONFIGS = ("tasks", "hard")
FOLDS = 5
"""Cross-fitting folds (by patient) for the fixed-point guesses of the guessable-case filter."""
LATTICE_STEP = 5.0
FIXED_POINTS = 5
SHARD_BYTES = 500 * 1024**2
QUESTION = (
    "This is one axial slice of a chest CT shown in a lung window. Thoracic radiologists outlined one lung nodule "
    "(at least 3 mm across) on this slice. Give the centre of that nodule. End your reply with a line of the form "
    "Answer: x, y where x and y run from 0 to 1000 across the image width and height, with 0, 0 at the top-left corner."
)
BLIND_POLICIES = ("image_centre", "lung_centre", "best_fixed_point", "five_fixed_points")


# --------------------------------------------------------------------------------------
# Downloads
# --------------------------------------------------------------------------------------
def http_get(url: str, attempts: int = 8) -> bytes | None:
    """GET with backoff. TLS resets and timeouts happen at 4 parallel requests, so network errors are retried. None
    when the server answers 400, 404 or 500 three times: NBIA answers 500 for a slice it does not serve."""
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code in (400, 404, 500) and attempt >= 2:
                return None
            if attempt == attempts - 1:
                raise
        except OSError:
            if attempt == attempts - 1:
                raise
        time.sleep(min(2 ** (attempt + 1), 60))
    raise AssertionError("unreachable")


def download(url: str) -> bytes:
    data = http_get(url)
    if data is None:
        raise SystemExit(f"{url} is not available")
    return data


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def source_files(work: Path) -> tuple[Path, dict[str, str], dict]:
    """The pinned XML zip, the CT series -> patient table, and their checksums."""
    root = work / "downloads" / "source"
    root.mkdir(parents=True, exist_ok=True)
    xml = root / "LIDC-XML-only.zip"
    if not xml.exists():
        xml.write_bytes(download(SOURCE_XML))
    if sha256(xml.read_bytes()) != SOURCE_XML_SHA256:
        raise SystemExit(f"{xml} does not match the pinned SHA-256 {SOURCE_XML_SHA256}")
    listing = root / "series.json"
    if not listing.exists():
        listing.write_bytes(download(SERIES_LIST))
    patients = {
        r["SeriesInstanceUID"]: r["PatientID"] for r in json.loads(listing.read_text()) if r["Modality"] == "CT"
    }
    table = "".join(f"{series} {patient}\n" for series, patient in sorted(patients.items()))
    if sha256(table.encode()) != CT_SERIES_SHA256:
        raise SystemExit(f"the CT series in {listing} differ from the pinned table; delete it to fetch it again")
    sums = {"xml_zip_sha256": SOURCE_XML_SHA256, "ct_series_sha256": CT_SERIES_SHA256}
    return xml, patients, sums | {"series_list_sha256": sha256(listing.read_bytes())}


def slice_path(work: Path, series: str, sop: str) -> Path:
    return work / "downloads" / "slices" / series / f"{sop}.dcm.gz"


def fetch_slice(work: Path, series: str, sop: str) -> Path | None:
    """The cached slice (gzip of the DICOM bytes as served), downloading it first; None when NBIA does not serve it.

    A slice NBIA does not serve leaves a ``.missing`` marker, so a rebuild from the cache never touches the network;
    delete the markers to ask again."""
    path = slice_path(work, series, sop)
    missing = path.with_suffix(".missing")
    if path.exists():
        return path
    if missing.exists():
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    quote = urllib.parse.quote
    data = http_get(SLICE.format(series=quote(series), sop=quote(sop)))
    if data is None or data[128:132] != b"DICM":
        missing.write_text("not served by NBIA getSingleImage\n")
        return None
    partial = path.with_suffix(".part")
    partial.write_bytes(gzip.compress(data, compresslevel=6, mtime=0))
    partial.replace(path)
    return path


@dataclass(frozen=True)
class SliceInfo:
    sha256: str
    spacing_mm: float
    thickness_mm: float


def read_header(path: Path, series: str, sop: str, patient: str, z: float) -> tuple[SliceInfo | None, str]:
    """Header facts of a cached slice, or the reason it cannot be used."""
    raw = gzip.decompress(path.read_bytes())
    ds = pydicom.dcmread(io.BytesIO(raw), stop_before_pixels=True)
    if (ds.SeriesInstanceUID, ds.SOPInstanceUID, ds.PatientID) != (series, sop, patient):
        return None, "slice_mismatch"
    if (ds.Rows, ds.Columns) != (GRID, GRID):
        return None, "not_512"
    row, column = (float(v) for v in ds.PixelSpacing)
    if row != column:
        return None, "non_square_pixels"
    if abs(float(ds.ImagePositionPatient[2]) - z) > Z_TOLERANCE_MM:
        return None, "z_mismatch"
    thickness = float(ds.SliceThickness) if "SliceThickness" in ds else math.nan
    return SliceInfo(sha256(raw), row, thickness), ""


# --------------------------------------------------------------------------------------
# XML reads
# --------------------------------------------------------------------------------------
NS = "{http://www.nih.gov}"


@dataclass
class Roi:
    sop: str
    inclusion: bool
    points: list[tuple[int, int]]


@dataclass
class ReaderNodule:
    reader: int
    nodule_id: str
    rois: list[Roi]
    subtlety: int | None
    malignancy: int | None
    outlines: dict[str, tuple[float, float, float]]
    """Per slice (SOP UID): centroid x, y and area (CT px) of the outlined region, inclusion minus exclusion
    contours. Slices where the reader drew no polygon of three or more points are absent."""


@dataclass
class Read:
    """The read file of one CT series."""

    series_uid: str
    study_uid: str
    xml_file: str
    sessions: int
    nodules: list[ReaderNodule]
    non_nodules: list[tuple[int, str]]
    z: dict[str, float]
    consistent: bool
    """False when the file gives one slice two z positions or two slices one z position."""


def polygon(points: list[tuple[int, int]]) -> tuple[float, float, float]:
    """Area and centroid of a closed polygon (shoelace); zero area for a degenerate one."""
    x = np.array([p[0] for p in points], float)
    y = np.array([p[1] for p in points], float)
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y1 - x1 * y
    signed = cross.sum() / 2
    if abs(signed) < 1e-9:
        return 0.0, 0.0, 0.0
    return abs(signed), float(((x + x1) * cross).sum() / (6 * signed)), float(((y + y1) * cross).sum() / (6 * signed))


def outlines(rois: list[Roi]) -> dict[str, tuple[float, float, float]]:
    sums: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
    for roi in rois:
        if len(roi.points) < 3:
            continue
        area, cx, cy = polygon(roi.points)
        signed = area if roi.inclusion else -area
        total = sums[roi.sop]
        total[0] += signed
        total[1] += signed * cx
        total[2] += signed * cy
    return {sop: (sx / a, sy / a, a) for sop, (a, sx, sy) in sums.items() if a > 0}


def rating(characteristics, name: str) -> int | None:
    text = characteristics.findtext(NS + name) if characteristics is not None else None
    return int(text) if text and text.strip().isdigit() else None


def parse_read(name: str, data: bytes) -> Read | None:
    """One CT read file; None for the chest radiograph reads (``IdriReadMessage``)."""
    root = ElementTree.fromstring(data)
    if root.tag != NS + "LidcReadMessage":
        return None
    header = root.find(NS + "ResponseHeader")
    sessions = root.findall(NS + "readingSession")
    nodules, non_nodules = [], []
    positions = defaultdict(set)

    def place(sop: str, position: float) -> None:
        positions[sop].add(round(position, 3))

    for reader, session in enumerate(sessions):
        for element in session.findall(NS + "unblindedReadNodule"):
            rois = []
            for roi in element.findall(NS + "roi"):
                sop = roi.findtext(NS + "imageSOP_UID").strip()
                place(sop, float(roi.findtext(NS + "imageZposition")))
                points = [
                    (int(e.findtext(NS + "xCoord")), int(e.findtext(NS + "yCoord"))) for e in roi.iter(NS + "edgeMap")
                ]
                rois.append(Roi(sop, roi.findtext(NS + "inclusion").strip().upper() == "TRUE", points))
            characteristics = element.find(NS + "characteristics")
            nodule_id = element.findtext(NS + "noduleID").strip()
            subtlety, malignancy = rating(characteristics, "subtlety"), rating(characteristics, "malignancy")
            nodules.append(ReaderNodule(reader, nodule_id, rois, subtlety, malignancy, outlines(rois)))
        for element in session.findall(NS + "nonNodule"):
            sop = element.findtext(NS + "imageSOP_UID").strip()
            place(sop, float(element.findtext(NS + "imageZposition")))
            non_nodules.append((reader, sop))
    series = header.findtext(NS + "SeriesInstanceUid").strip()
    study = (header.findtext(NS + "StudyInstanceUID") or "").strip()
    z = {sop: min(values) for sop, values in positions.items()}
    # Slice identity must be unambiguous: one z per SOP UID and one SOP UID per z.
    consistent = all(len(v) == 1 for v in positions.values()) and len(set(z.values())) == len(z)
    return Read(series, study, name, len(sessions), nodules, non_nodules, z, consistent)


def load_reads(xml_zip: Path, patients: dict[str, str], counts: Counter) -> list[Read]:
    """CT reads of series that have exactly one read file, with at most ``MAX_SESSIONS`` reading sessions and
    unambiguous slice positions."""
    by_series = defaultdict(list)
    with zipfile.ZipFile(xml_zip) as archive:
        names = sorted(n for n in archive.namelist() if n.lower().endswith(".xml"))
        counts["xml_files"] = len(names)
        for name in names:
            read = parse_read(name, archive.read(name))
            if read is not None:
                by_series[read.series_uid].append(read)
    counts["xml_ct_reads"] = sum(len(v) for v in by_series.values())
    counts["xml_ct_series"] = len(by_series)
    assert set(by_series) <= set(patients), "a CT read file names a series missing from the NBIA list"
    single = {series: reads[0] for series, reads in by_series.items() if len(reads) == 1}
    counts["series_dropped_several_read_files"] = len(by_series) - len(single)
    reads = [read for _, read in sorted(single.items()) if read.sessions <= MAX_SESSIONS]
    counts["series_dropped_too_many_sessions"] = len(single) - len(reads)
    counts["series_dropped_inconsistent_positions"] = sum(not r.consistent for r in reads)
    reads = [read for read in reads if read.consistent]
    counts["series_used"] = len(reads)
    counts["patients_used"] = len({patients[r.series_uid] for r in reads})
    counts["reader_nodules_outlined"] = sum(bool(n.outlines) for r in reads for n in r.nodules)
    counts["reader_nodules_points_only"] = sum(not n.outlines for r in reads for n in r.nodules)
    counts["non_nodule_marks"] = sum(len(r.non_nodules) for r in reads)
    return reads


# --------------------------------------------------------------------------------------
# Nodules, slices and keys
# --------------------------------------------------------------------------------------
@dataclass
class Slice:
    """One slice of a nodule with the outlines of the readers who drew it there."""

    sop: str
    z: float
    readers: list[int]
    centroids: list[tuple[float, float]]
    areas: list[float]
    other_marks: int

    @property
    def spread(self) -> float:
        return max((math.dist(a, b) for a, b in combinations(self.centroids, 2)), default=0.0)

    @property
    def key_ct(self) -> tuple[float, float]:
        return (statistics.fmean(c[0] for c in self.centroids), statistics.fmean(c[1] for c in self.centroids))

    @property
    def key(self) -> tuple[float, float]:
        return detectors.to_canvas(*self.key_ct)

    def diameter_mm(self, spacing_mm: float) -> float:
        return 2 * math.sqrt(statistics.fmean(self.areas) * spacing_mm**2 / math.pi)

    def failure(self, spacing_mm: float | None) -> str | None:
        """The first rule this slice breaks, in the order the card counts them: at least 2 readers outlined the nodule
        here, their centroids lie within ``SPREAD_PX`` of each other, the mean outlined area is a disc of at least
        ``MIN_DIAMETER_MM``, and no reader marked anything else here. Without a pixel spacing the diameter is
        skipped."""
        if len(self.readers) < MIN_READERS:
            return "readers"
        if self.spread > SPREAD_PX:
            return "spread"
        if spacing_mm is not None and self.diameter_mm(spacing_mm) < MIN_DIAMETER_MM:
            return "diameter"
        if self.other_marks:
            return "other_mark"
        return None


@dataclass
class Nodule:
    case_id: str
    patient_id: str
    read: Read
    members: list[ReaderNodule]
    slices: list[Slice]
    qualifying: list[Slice]
    key_slice: Slice | None = None

    @property
    def subtlety(self) -> float:
        """Median subtlety rating of the readers (1 extremely subtle to 5 obvious); NaN when nobody rated it."""
        ratings = [m.subtlety for m in self.members if m.subtlety is not None]
        return float(statistics.median(ratings)) if ratings else math.nan

    @property
    def malignancy(self) -> float:
        """Median malignancy rating of the readers (1 highly unlikely to 5 highly suspicious); NaN when unrated."""
        ratings = [m.malignancy for m in self.members if m.malignancy is not None]
        return float(statistics.median(ratings)) if ratings else math.nan


def cluster(read: Read) -> list[list[int]]:
    """Outlined reader nodules (indices into ``read.nodules``) grouped across readers. Two readers' nodules link when
    on some slice both outlined, their centroids lie within ``LINK_PX``; links chain (union-find)."""
    outlined = [i for i, n in enumerate(read.nodules) if n.outlines]
    parent = {i: i for i in outlined}

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in combinations(outlined, 2):
        a, b = read.nodules[i], read.nodules[j]
        if a.reader != b.reader and any(
            math.dist(a.outlines[s][:2], b.outlines[s][:2]) <= LINK_PX for s in a.outlines.keys() & b.outlines.keys()
        ):
            parent[find(i)] = find(j)
    groups = defaultdict(list)
    for i in outlined:
        groups[find(i)].append(i)
    return sorted(groups.values())


def find_nodules(reads: list[Read], patients: dict[str, str], counts: Counter) -> list[Nodule]:
    """Nodules outlined by two or more readers, each reader at most once, with their slices."""
    found = []
    per_patient: Counter = Counter()
    for read in reads:
        marks = defaultdict(list)
        for index, nodule in enumerate(read.nodules):
            for roi in nodule.rois:
                marks[roi.sop].append(("nodule", index))
        for index, (_, sop) in enumerate(read.non_nodules):
            marks[sop].append(("non_nodule", index))
        groups = cluster(read)
        counts["clusters"] += len(groups)
        for group in sorted(groups, key=lambda g: min(read.z[s] for i in g for s in read.nodules[i].outlines)):
            members = [read.nodules[i] for i in group]
            readers = {m.reader for m in members}
            if len(readers) < MIN_READERS:
                counts["clusters_single_reader"] += 1
                continue
            if len(readers) < len(members):
                counts["clusters_reader_twice"] += 1
                continue
            own = {("nodule", i) for i in group}
            slices = []
            for sop in sorted(set().union(*(m.outlines for m in members)), key=lambda s: (read.z[s], s)):
                drawn = sorted((m.reader, m.outlines[sop]) for m in members if sop in m.outlines)
                others = sum(owner not in own for owner in marks[sop])
                centroids = [(o[0], o[1]) for _, o in drawn]
                slices.append(
                    Slice(sop, read.z[sop], [r for r, _ in drawn], centroids, [o[2] for _, o in drawn], others)
                )
            patient = patients[read.series_uid]
            found.append(Nodule(f"{patient}/n{per_patient[patient]:02d}", patient, read, members, slices, []))
            per_patient[patient] += 1
    counts["nodules_two_or_more_readers"] = len(found)
    return found


def series_spacing(work: Path, nodules: list[Nodule], counts: Counter) -> dict[str, SliceInfo]:
    """Pixel spacing of every series with a slice that passes the spacing-free rules, read from the best such slice
    that NBIA serves (most readers, then largest outlined area). The diameter rule needs it; the XML has no spacing."""
    options = defaultdict(list)
    for nodule in nodules:
        for s in nodule.slices:
            if s.failure(None) is None:
                options[nodule.read.series_uid].append((-len(s.readers), -sum(s.areas), s.z, s.sop, nodule))

    def first_usable(series: str) -> SliceInfo | None:
        for *_, sop, nodule in sorted(options[series], key=lambda o: o[:4]):
            path = fetch_slice(work, series, sop)
            if path is not None:
                info, _ = read_header(path, series, sop, nodule.patient_id, nodule.read.z[sop])
                if info is not None:
                    return info
        return None

    with ThreadPoolExecutor(FETCH_WORKERS) as pool:
        found = dict(zip(sorted(options), pool.map(first_usable, sorted(options))))
    counts["series_with_candidate_slices"] = len(options)
    counts["series_without_usable_slice"] = sum(v is None for v in found.values())
    return {series: info for series, info in found.items() if info is not None}


def qualify(nodules: list[Nodule], spacing: dict[str, SliceInfo], counts: Counter) -> list[Nodule]:
    """Apply the slice rules; key slice = the qualifying slice with the most readers, then the largest outlined area."""
    kept = []
    for nodule in nodules:
        info = spacing.get(nodule.read.series_uid)
        for s in nodule.slices:
            counts["slices_of_nodules"] += 1
            failure = s.failure(info.spacing_mm if info else None)
            if failure is None and info is None:
                failure = "no_usable_slice_in_series"
            if failure:
                counts[f"slices_failing_{failure}"] += 1
            else:
                nodule.qualifying.append(s)
        if nodule.qualifying:
            nodule.key_slice = max(nodule.qualifying, key=lambda s: (len(s.readers), sum(s.areas), -s.z, s.sop))
            kept.append(nodule)
    counts["slices_qualifying"] = sum(len(n.qualifying) for n in kept)
    counts["nodules_qualifying"] = len(kept)
    counts["patients_qualifying"] = len({n.patient_id for n in kept})
    return kept


# --------------------------------------------------------------------------------------
# Splits, guess filter, train slices
# --------------------------------------------------------------------------------------
def hashed_order(items: list[str], purpose: str) -> list[str]:
    return sorted(items, key=lambda item: hashlib.sha256(f"{SALT}:{purpose}:{item}".encode()).hexdigest())


def assign_splits(patients: list[str]) -> dict[str, str]:
    """Seeded patient split: the first 20% in hashed order to test, the next 10% to validation, the rest to train."""
    order = hashed_order(sorted(set(patients)), "split")
    test, validation = round(SHARES["test"] * len(order)), round(SHARES["validation"] * len(order))
    return {p: "test" if i < test else "validation" if i < test + validation else "train" for i, p in enumerate(order)}


def assign_folds(patients: list[str]) -> dict[str, int]:
    return {p: i % FOLDS for i, p in enumerate(hashed_order(sorted(set(patients)), "fold"))}


LATTICE = np.stack(np.meshgrid(*[np.arange(0.0, CANVAS + 1e-9, LATTICE_STEP)] * 2, indexing="ij"), -1).reshape(-1, 2)


def fixed_points(keys: np.ndarray) -> list[tuple[float, float]]:
    """``FIXED_POINTS`` lattice points chosen greedily to cover the most keys within ``RADIUS``. The first one is the
    best single fixed point; together they are the best five blind guesses this greedy search finds."""
    near = np.concatenate(
        [
            ((block[:, None, :] - keys[None, :, :]) ** 2).sum(-1) <= RADIUS**2
            for block in np.array_split(LATTICE, math.ceil(len(LATTICE) / 2048))
        ]
    )
    covered = np.zeros(len(keys), bool)
    chosen = []
    for _ in range(FIXED_POINTS):
        best = int(np.argmax(near[:, ~covered].sum(1)))
        chosen.append((float(LATTICE[best, 0]), float(LATTICE[best, 1])))
        covered |= near[best]
    return chosen


def fold_points(nodules: list[Nodule], folds: dict[str, int]) -> dict[int, list[tuple[float, float]]]:
    """Fixed points per fold, fitted on the key-slice centres of the nodules of every other fold's patients."""
    points = {}
    for fold in range(FOLDS):
        keys = np.array([n.key_slice.key for n in nodules if folds[n.patient_id] != fold])
        points[fold] = fixed_points(keys)
    return points


def blind_hits(
    key: tuple[float, float], points: list[tuple[float, float]], lung_centre: tuple[float, float] | None = None
) -> list[str]:
    """The blind policies (``BLIND_POLICIES``) that land within ``RADIUS`` of ``key``."""
    hits = []
    if math.dist(key, (CANVAS / 2, CANVAS / 2)) <= RADIUS:
        hits.append("image_centre")
    if lung_centre is not None and math.dist(key, lung_centre) <= RADIUS:
        hits.append("lung_centre")
    if math.dist(key, points[0]) <= RADIUS:
        hits.append("best_fixed_point")
    if any(math.dist(key, p) <= RADIUS for p in points):
        hits.append("five_fixed_points")
    return hits


def spaced(slices: list[Slice], key_z: float) -> list[Slice]:
    """Greedy from the key slice outward: keep a slice when it lies ``TRAIN_GAP_MM`` or more from every kept one."""
    kept: list[Slice] = []
    for s in sorted(slices, key=lambda s: (abs(s.z - key_z), s.z, s.sop)):
        if all(abs(s.z - k.z) >= TRAIN_GAP_MM - 1e-6 for k in kept):
            kept.append(s)
    return kept


@dataclass
class Task:
    nodule: Nodule
    slice: Slice
    split: str

    @property
    def source_id(self) -> str:
        return f"{self.nodule.patient_id}/{self.slice.sop}"

    @property
    def task_id(self) -> str:
        return hashlib.sha1(f"{SALT}:{self.source_id}".encode()).hexdigest()[:12]

    @property
    def is_key_slice(self) -> bool:
        return self.slice is self.nodule.key_slice


# --------------------------------------------------------------------------------------
# Images and detectors
# --------------------------------------------------------------------------------------
def render(raw: bytes) -> bytes:
    """DICOM slice -> lung-window greyscale JPEG on the 1000 x 1000 canvas, as stored (radiological convention)."""
    ds = pydicom.dcmread(io.BytesIO(raw))
    stored = ds.pixel_array
    hu = stored.astype(np.float32) * np.float32(ds.RescaleSlope) + np.float32(ds.RescaleIntercept)
    low, high = WINDOW_HU
    grey = np.clip((hu - np.float32(low)) * np.float32(255.0 / (high - low)), 0, 255)
    padding = ds.get("PixelPaddingValue")
    if padding is not None:
        grey[stored == padding] = 0
    size = int(CANVAS)
    big = np.asarray(Image.fromarray(grey).resize((size, size), Image.Resampling.BICUBIC))
    buffer = io.BytesIO()
    Image.fromarray(np.clip(np.rint(big), 0, 255).astype(np.uint8)).save(
        buffer, format="JPEG", quality=JPEG_QUALITY, optimize=True
    )
    return buffer.getvalue()


def evaluate(job: tuple[str, tuple[float, float], float]) -> dict:
    """Render one slice and measure what a pixel script sees: the lung mask, its centre and the detector candidates."""
    path, key, spacing_mm = job
    jpeg = render(gzip.decompress(Path(path).read_bytes()))
    hu = detectors.grid_view(jpeg)
    lung = detectors.lung_mask(hu)
    pleura = detectors.pleura_mm(lung, key, spacing_mm)
    return {
        "jpeg_sha256": sha256(jpeg),
        "jpeg_bytes": len(jpeg),
        "lung_centre": detectors.to_canvas(*detectors.lung_centre(lung)),
        "key_in_lung": pleura > 0,
        "pleura_mm": pleura,
        "candidates": detectors.detect(hu, lung),
    }


def render_path(path: str) -> bytes:
    return render(gzip.decompress(Path(path).read_bytes()))


# --------------------------------------------------------------------------------------
# Plan and build
# --------------------------------------------------------------------------------------
def select(
    work: Path,
    nodules: list[Nodule],
    splits: dict[str, str],
    folds: dict[str, int],
    spacing: dict[str, SliceInfo],
    counts: Counter,
):
    """Candidate tasks, the guessable-case filter and the train slice selection, fetching and rendering slices as
    needed. Train slices dropped after rendering are replaced by re-running the selection until it is stable."""
    points = fold_points(nodules, folds)
    candidates: list[Task] = []
    for nodule in nodules:
        split = splits[nodule.patient_id]
        for s in nodule.qualifying if split == "train" else [nodule.key_slice]:
            candidates.append(Task(nodule, s, split))
    excluded: dict[str, list[str]] = {}
    for task in candidates:
        if hits := blind_hits(task.slice.key, points[folds[task.nodule.patient_id]]):
            excluded[task.source_id] = hits
    infos: dict[str, SliceInfo] = {}
    evaluations: dict[str, dict] = {}

    def chosen() -> list[Task]:
        live = [t for t in candidates if t.source_id not in excluded]
        tasks = [t for t in live if t.split != "train"]
        by_nodule = defaultdict(list)
        for t in live:
            if t.split == "train":
                by_nodule[t.nodule.case_id].append(t)
        for group in by_nodule.values():
            nodule = group[0].nodule
            keep = {id(s) for s in spaced([t.slice for t in group], nodule.key_slice.z)}
            tasks += [t for t in group if id(t.slice) in keep]
        return tasks

    def fetch(task: Task) -> tuple[Task, SliceInfo | None, str]:
        series = task.nodule.read.series_uid
        path = fetch_slice(work, series, task.slice.sop)
        if path is None:
            return task, None, "slice_unavailable"
        info, reason = read_header(path, series, task.slice.sop, task.nodule.patient_id, task.slice.z)
        return task, info, reason

    rounds = 0
    with ProcessPoolExecutor(WORKERS, mp_context=SPAWN) as pool:
        while pending := [t for t in chosen() if t.source_id not in evaluations]:
            rounds += 1
            print(f"selection round {rounds}: {len(pending)} slices to fetch and render", flush=True)
            with ThreadPoolExecutor(FETCH_WORKERS) as threads:
                fetched = list(threads.map(fetch, pending))
            ready = []
            for task, info, reason in fetched:
                if info is None:
                    excluded[task.source_id] = [reason]
                    continue
                series = task.nodule.read.series_uid
                if info.spacing_mm != spacing[series].spacing_mm:
                    raise ValueError(f"{series}: pixel spacing changes between slices")
                infos[task.source_id] = info
                ready.append(task)
            jobs = [
                (
                    str(slice_path(work, t.nodule.read.series_uid, t.slice.sop)),
                    t.slice.key,
                    infos[t.source_id].spacing_mm,
                )
                for t in ready
            ]
            for done, (task, result) in enumerate(zip(ready, pool.map(evaluate, jobs, chunksize=4)), 1):
                evaluations[task.source_id] = result
                if hits := blind_hits(task.slice.key, points[folds[task.nodule.patient_id]], result["lung_centre"]):
                    excluded[task.source_id] = hits
                if done % 500 == 0:
                    print(f"  rendered {done}/{len(ready)}", flush=True)
    tasks = chosen()
    counts["selection_rounds"] = rounds
    record_selection(candidates, tasks, excluded, counts)
    return tasks, candidates, excluded, infos, evaluations, points


def record_selection(candidates: list[Task], tasks: list[Task], excluded: dict[str, list[str]], counts: Counter):
    """Per split: candidates, what each blind policy hits, slices that could not be used, spacing skips, tasks.

    The key-only policies (image centre, fixed points) run before any slice is fetched, so the lung-centre count only
    covers the candidates they left."""
    kept = {t.source_id for t in tasks}
    for split in SPLITS:
        pool = [t.source_id for t in candidates if t.split == split]
        reasons = [excluded.get(source, []) for source in pool]
        counts[f"{split}_candidates"] = len(pool)
        for policy in BLIND_POLICIES:
            counts[f"{split}_hit_{policy}"] = sum(policy in r for r in reasons)
        guessable = sum(bool(set(r) & set(BLIND_POLICIES)) for r in reasons)
        counts[f"{split}_dropped_guessable"] = guessable
        counts[f"{split}_dropped_unusable_slice"] = sum(bool(r) for r in reasons) - guessable
        counts[f"{split}_skipped_spacing"] = sum(not r and s not in kept for s, r in zip(pool, reasons))
        counts[f"{split}_tasks"] = sum(s in kept for s in pool)


def detector_columns(task: Task, evaluation: dict) -> dict:
    key = task.slice.key
    ranks = {f: detectors.first_hit(evaluation["candidates"][f], key) for f in detectors.FAMILIES}
    found = [r for r in ranks.values() if r]
    return {
        "det_top1_hit": any(r == 1 for r in found),
        "det_top3_hit": any(r <= 3 for r in found),
        "det_top5_hit": bool(found),
        **{f"det_rank_{f}": r for f, r in ranks.items()},
        f"det_rank_{detectors.HELD_OUT}": detectors.first_hit(evaluation["candidates"][detectors.HELD_OUT], key),
    }


def task_row(task: Task, info: SliceInfo, evaluation: dict, image: bytes) -> dict:
    """Every column of a task except ``rank``, which depends on the config."""
    s, nodule = task.slice, task.nodule
    key, key_ct = s.key, s.key_ct
    return {
        "task_id": task.task_id,
        "source_id": task.source_id,
        "group_id": nodule.patient_id,
        "case_id": nodule.case_id,
        "question": QUESTION,
        "answer": f"{key[0]:.1f}, {key[1]:.1f}",
        "image": {"bytes": image, "path": None},
        "width": int(CANVAS),
        "height": int(CANVAS),
        "point_px": list(key),
        "point_ct": list(key_ct),
        "readers": len(s.readers),
        "nodule_readers": len(nodule.members),
        "spread_px": s.spread * CANVAS / GRID,
        "diameter_mm": s.diameter_mm(info.spacing_mm),
        "subtlety": nodule.subtlety,
        "malignancy": nodule.malignancy,
        "pixel_spacing_mm": info.spacing_mm,
        "slice_thickness_mm": info.thickness_mm,
        "is_key_slice": task.is_key_slice,
        "key_in_lung": evaluation["key_in_lung"],
        "pleura_mm": evaluation["pleura_mm"],
        **detector_columns(task, evaluation),
        "patient_id": nodule.patient_id,
        "series_uid": nodule.read.series_uid,
        "study_uid": nodule.read.study_uid,
        "sop_uid": s.sop,
        "slice_z_mm": s.z,
        "slice_sha256": info.sha256,
        "xml_file": nodule.read.xml_file,
        "reader_nodule_ids": [f"{m.reader}:{m.nodule_id}" for m in nodule.members],
    }


def features() -> datasets.Features:
    from datasets import Features, List, Value
    from datasets import Image as HFImage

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
            "point_px": List(Value("float64"), length=2),
            "point_ct": List(Value("float64"), length=2),
            "readers": Value("int32"),
            "nodule_readers": Value("int32"),
            "spread_px": Value("float32"),
            "diameter_mm": Value("float32"),
            "subtlety": Value("float32"),
            "malignancy": Value("float32"),
            "pixel_spacing_mm": Value("float32"),
            "slice_thickness_mm": Value("float32"),
            "is_key_slice": Value("bool"),
            "key_in_lung": Value("bool"),
            "pleura_mm": Value("float32"),
            "det_top1_hit": Value("bool"),
            "det_top3_hit": Value("bool"),
            "det_top5_hit": Value("bool"),
            **{f"det_rank_{f}": Value("int32") for f in detectors.FAMILIES + (detectors.HELD_OUT,)},
            "patient_id": Value("string"),
            "series_uid": Value("string"),
            "study_uid": Value("string"),
            "sop_uid": Value("string"),
            "slice_z_mm": Value("float64"),
            "slice_sha256": Value("string"),
            "xml_file": Value("string"),
            "reader_nodule_ids": List(Value("string")),
        }
    )


class SplitWriter:
    """Streams the rows of one config and split, in order, into parquet shards of about ``SHARD_BYTES`` of images."""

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


def rank_order(tasks: list[Task]) -> list[Task]:
    return sorted(tasks, key=lambda t: hashlib.sha256(f"{SALT}:rank:{t.task_id}".encode()).hexdigest())


def write_dataset(
    work: Path, out: Path, tasks: list[Task], infos: dict[str, SliceInfo], evaluations: dict[str, dict]
) -> dict[str, dict[str, list[dict]]]:
    """Write both configs; returns the rows of every config and split without their images."""
    schema = features()
    for config in CONFIGS:
        (out / config).mkdir(parents=True)
    summary: dict[str, dict[str, list[dict]]] = {config: {split: [] for split in SPLITS} for config in CONFIGS}
    with ProcessPoolExecutor(WORKERS, mp_context=SPAWN) as pool:
        for split in SPLITS:
            ordered = rank_order([t for t in tasks if t.split == split])
            hard = [t for t in ordered if not detector_columns(t, evaluations[t.source_id])["det_top5_hit"]]
            size = {t.source_id: evaluations[t.source_id]["jpeg_bytes"] for t in ordered}
            writers = {
                "tasks": SplitWriter(out / "tasks", split, len(ordered), sum(size.values()), schema),
                "hard": SplitWriter(out / "hard", split, len(hard), sum(size[t.source_id] for t in hard), schema),
            }
            paths = [str(slice_path(work, t.nodule.read.series_uid, t.slice.sop)) for t in ordered]
            for task, image in zip(ordered, pool.map(render_path, paths, chunksize=8)):
                evaluation = evaluations[task.source_id]
                if sha256(image) != evaluation["jpeg_sha256"]:
                    raise RuntimeError(f"{task.source_id}: a second render differs from the first")
                row = task_row(task, infos[task.source_id], evaluation, image)
                for config in ("tasks",) if row["det_top5_hit"] else CONFIGS:
                    ranked = row | {"rank": len(summary[config][split])}
                    writers[config].add(ranked)
                    summary[config][split].append({k: v for k, v in ranked.items() if k != "image"})
            for writer in writers.values():
                writer.close()
            print(f"wrote {split}: {len(ordered)} tasks, {len(hard)} hard", flush=True)
    return summary


def describe(rows: list[dict]) -> dict:
    """Counts and key facts of a set of task rows."""
    if not rows:
        return {"tasks": 0, "cases": 0, "groups": 0}
    near_pleura = [r["pleura_mm"] < 3.0 for r in rows]
    return {
        "tasks": len(rows),
        "cases": len({r["case_id"] for r in rows}),
        "groups": len({r["group_id"] for r in rows}),
        "key_slices": sum(r["is_key_slice"] for r in rows),
        "other_slices": sum(not r["is_key_slice"] for r in rows),
        "near_pleura_or_outside_lung_share": round(statistics.fmean(near_pleura), 4),
        "outside_lung_share": round(statistics.fmean(not r["key_in_lung"] for r in rows), 4),
        "diameter_mm_median": round(statistics.median(r["diameter_mm"] for r in rows), 2),
        "subtlety_median": statistics.median(r["subtlety"] for r in rows),
        "subtlety_mean": round(statistics.fmean(r["subtlety"] for r in rows), 3),
        "readers_mean": round(statistics.fmean(r["readers"] for r in rows), 3),
        "readers": dict(sorted(Counter(r["readers"] for r in rows).items())),
        "det_top1_share": round(statistics.fmean(r["det_top1_hit"] for r in rows), 4),
        "det_top5_share": round(statistics.fmean(r["det_top5_hit"] for r in rows), 4),
    }


def settings() -> dict:
    return {
        "salt": SALT,
        "canvas": CANVAS,
        "grid": GRID,
        "radius_canvas": RADIUS,
        "window_hu": list(WINDOW_HU),
        "jpeg_quality": JPEG_QUALITY,
        "max_sessions": MAX_SESSIONS,
        "link_px": LINK_PX,
        "min_readers": MIN_READERS,
        "spread_px": SPREAD_PX,
        "min_diameter_mm": MIN_DIAMETER_MM,
        "train_gap_mm": TRAIN_GAP_MM,
        "z_tolerance_mm": Z_TOLERANCE_MM,
        "shares": SHARES,
        "folds": FOLDS,
        "lattice_step": LATTICE_STEP,
        "fixed_points": FIXED_POINTS,
        "families": list(detectors.FAMILIES),
        "held_out_family": detectors.HELD_OUT,
        "top_k": detectors.TOP_K,
        "question": QUESTION,
    }


def run_build(work: Path, out: Path, limit: int | None, baselines: str | None) -> None:
    counts: Counter = Counter()
    xml, patients, sources = source_files(work)
    reads = load_reads(xml, patients, counts)
    nodules = find_nodules(reads, patients, counts)
    eligible = sorted({n.patient_id for n in nodules if any(s.failure(None) is None for s in n.slices)})
    splits, folds = assign_splits(eligible), assign_folds(eligible)
    counts["patients_split"] = len(eligible)
    members = set(eligible)
    if limit:
        members = {
            p for split in SPLITS for p in [q for q in hashed_order(eligible, "split") if splits[q] == split][:limit]
        }
    nodules = [n for n in nodules if n.patient_id in members]
    spacing = series_spacing(work, nodules, counts)
    nodules = qualify(nodules, spacing, counts)
    tasks, candidates, excluded, infos, evaluations, points = select(work, nodules, splits, folds, spacing, counts)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    rows = write_dataset(work, out, tasks, infos, evaluations)
    assert {t.source_id for t in tasks} == {r["source_id"] for s in SPLITS for r in rows["tasks"][s]}
    configs = {}
    for config in CONFIGS:
        configs[config] = {split: describe(rows[config][split]) for split in SPLITS}
        configs[config]["all"] = describe([r for split in SPLITS for r in rows[config][split]])
    report = {
        "partial": bool(limit),
        "settings": settings(),
        "sources": {
            "xml_zip": SOURCE_XML,
            "series_list": SERIES_LIST,
            "slice_api": SLICE.split("?")[0],
            "collection_doi": "10.7937/K9/TCIA.2015.LO9QL9SX",
            **sources,
        },
        "counts": dict(sorted(counts.items())),
        "configs": configs,
        "splits": {split: sorted(p for p in members if splits[p] == split) for split in SPLITS},
        "fold_points": {str(fold): [list(p) for p in points[fold]] for fold in range(FOLDS)},
        "excluded": [
            {
                "source_id": t.source_id,
                "case_id": t.nodule.case_id,
                "split": t.split,
                "is_key_slice": t.is_key_slice,
                "reasons": excluded[t.source_id],
            }
            for t in sorted(candidates, key=lambda t: t.source_id)
            if t.source_id in excluded
        ],
        "slice_sha256": {t.source_id: infos[t.source_id].sha256 for t in sorted(tasks, key=lambda t: t.source_id)},
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pillow": PIL.__version__,
            "pydicom": pydicom.__version__,
            "datasets": datasets.__version__,
            "pyarrow": pyarrow.__version__,
        },
    }
    (out / "build_report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    (out / "README.md").write_text(dataset_card(report, baselines, card_facts(work, out)))
    print(json.dumps({c: {s: report["configs"][c][s]["tasks"] for s in SPLITS} for c in CONFIGS}))


def table(header: list[str], rows: list[list]) -> str:
    """A Markdown table with aligned columns (what mdformat and markdownlint's aligned style expect)."""
    cells = [header] + [
        [f"{v:,}" if isinstance(v, int) and not isinstance(v, bool) else str(v) for v in r] for r in rows
    ]
    widths = [max(len(row[i]) for row in cells) for i in range(len(header))]

    def line(row: list[str]) -> str:
        return "| " + " | ".join(value.ljust(width) for value, width in zip(row, widths)) + " |"

    return "\n".join([line(cells[0]), line(["-" * w for w in widths])] + [line(r) for r in cells[1:]])


COLUMN_DOCS = [
    ["`task_id`", "first 12 hex digits of sha1(salt + source_id); says nothing about the key"],
    ["`source_id`", "`<patient>/<SOP instance UID>` of the slice"],
    ["`group_id`, `patient_id`", "LIDC-IDRI patient id, the unit of the split"],
    ["`case_id`", "the nodule (`<patient>/n<index>`), for intervals clustered by nodule"],
    ["`rank`", "seeded order within the config and split; the environment serves tasks in this order"],
    ["`question`", "the exact prompt"],
    ["`answer`", "content of the expected `Answer:` line, `x, y` on the canvas"],
    ["`image`, `width`, `height`", "the task image (JPEG) and its size, 1000 x 1000"],
    ["`point_px`", "the key `[x, y]` on the canvas (image pixels)"],
    ["`point_ct`", "the key `[x, y]` in CT pixels (contour coordinates)"],
    ["`readers`", "readers who outlined the nodule on this slice"],
    ["`nodule_readers`", "readers who outlined the nodule on any slice"],
    ["`spread_px`", "largest distance between two readers' centroids on this slice, in image pixels"],
    ["`diameter_mm`", "diameter of a disc with the mean outlined area on this slice"],
    ["`subtlety`, `malignancy`", "median reader ratings of the nodule (1 to 5)"],
    ["`pixel_spacing_mm`, `slice_thickness_mm`", "from the slice's DICOM header"],
    ["`is_key_slice`", "whether this is the nodule's key slice"],
    [
        "`key_in_lung`, `pleura_mm`",
        "whether the key is inside the simple lung mask, and its distance (mm) to the mask edge",
    ],
    [
        "`det_top1_hit`, `det_top3_hit`, `det_top5_hit`",
        "some filtered detector has a candidate within the radius at rank 1, 1-3, 1-5",
    ],
    ["`det_rank_<family>`", "rank (1-5) of the family's first candidate within the radius, 0 for none"],
    ["`series_uid`, `study_uid`, `sop_uid`, `slice_z_mm`", "where the slice comes from"],
    ["`slice_sha256`", "SHA-256 of the DICOM slice as TCIA served it"],
    [
        "`xml_file`, `reader_nodule_ids`",
        "the read file and the readers' nodule ids (`<session>:<noduleID>`)",
    ],
]
"""What each column of the task rows holds, for the dataset card."""


CARD_HEADER = """---
license: cc-by-3.0
language:
- en
pretty_name: lidc-nodule-point
size_categories:
- 1K<n<10K
task_categories:
- visual-question-answering
- object-detection
tags:
- medical
- radiology
- chest-ct
- lung-nodule
- lidc-idri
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
- config_name: hard
  data_files:
  - split: train
    path: hard/train-*.parquet
  - split: validation
    path: hard/validation-*.parquet
  - split: test
    path: hard/test-*.parquet
---
"""


def card_facts(work: Path, out: Path) -> dict:
    """Per config and split, for the card: tasks from prone scans (read from the cached DICOM headers) and tasks whose
    nodule has a median subtlety rating of 2 or less."""
    facts = {}
    for config in CONFIGS:
        facts[config] = {}
        for split in SPLITS:
            prone = subtle = 0
            for path in sorted((out / config).glob(f"{split}-*.parquet")):
                rows = pyarrow.parquet.read_table(path, columns=["series_uid", "sop_uid", "subtlety"]).to_pylist()
                for row in rows:
                    raw = gzip.decompress(slice_path(work, row["series_uid"], row["sop_uid"]).read_bytes())
                    position = pydicom.dcmread(io.BytesIO(raw), stop_before_pixels=True).PatientPosition
                    prone += position in ("HFP", "FFP")
                    subtle += row["subtlety"] <= 2
            facts[config][split] = {"prone": prone, "subtlety_2_or_less": subtle}
    return facts


def dataset_card(report: dict, baselines: str | None, facts: dict) -> str:
    c, configs = report["counts"], report["configs"]
    prone = {split: facts["tasks"][split]["prone"] for split in SPLITS}
    prone_note = textwrap.fill(
        f"{sum(prone.values())} tasks ({prone['test']} in test, {prone['validation']} in validation, "
        f"{prone['train']} in train) come from scans of patients lying prone; shown as stored, they appear upside "
        "down relative to the supine scans, with the spine at the top. The keys follow the image as stored. Reader "
        "contours were reduced to centroids and areas. Nothing was drawn on the images and no read was altered.",
        width=116,
    )
    subtle = {
        config: (facts[config]["test"]["subtlety_2_or_less"], configs[config]["test"]["tasks"]) for config in CONFIGS
    }
    subtlety_note = textwrap.fill(
        f"No subtlety floor was applied: {subtle['tasks'][0]} of the {subtle['tasks'][1]} `tasks` test tasks and "
        f"{subtle['hard'][0]} of the {subtle['hard'][1]} `hard` test tasks have a median subtlety rating of 2 or less "
        "(1 is extremely subtle). The `subtlety` column lets a user filter them.",
        width=116,
        initial_indent="- ",
        subsequent_indent="  ",
    )
    tasks_all, hard_all = configs["tasks"]["all"], configs["hard"]["all"]
    steps = [
        ["CT read files in the XML zip", "", f"{c['xml_ct_reads']:,} files for {c['xml_ct_series']:,} CT series"],
        ["Series with more than one read file", c["series_dropped_several_read_files"], ""],
        ["Series with more than 4 reading sessions", c["series_dropped_too_many_sessions"], ""],
        [
            "Series whose read file gives one slice two positions or one position two slices",
            c["series_dropped_inconsistent_positions"],
            "",
        ],
        ["Series used", "", f"{c['series_used']:,} series of {c['patients_used']:,} patients"],
        ["Readers' outlined nodules (contours of 3 or more points)", "", f"{c['reader_nodules_outlined']:,}"],
        ["Nodules (outlines grouped across readers)", "", f"{c['clusters']:,}"],
        ["Outlined by one reader only", c["clusters_single_reader"], ""],
        ["One reader counted twice in a group", c["clusters_reader_twice"], ""],
        ["Nodules outlined by 2 or more readers", "", f"{c['nodules_two_or_more_readers']:,}"],
        ["Their outlined slices", "", f"{c['slices_of_nodules']:,}"],
        ["Fewer than 2 readers outlined the nodule on the slice", c.get("slices_failing_readers", 0), ""],
        ["Reader centroids more than 8 px apart", c.get("slices_failing_spread", 0), ""],
        ["Mean outline smaller than a 3 mm disc", c.get("slices_failing_diameter", 0), ""],
        [
            "Another mark on the slice (nodule, small-nodule point, non-nodule)",
            c.get("slices_failing_other_mark", 0),
            "",
        ],
        [
            "Slices of a series for which TCIA served no usable slice (pixel spacing unknown)",
            c.get("slices_failing_no_usable_slice_in_series", 0),
            "",
        ],
        [
            "Qualifying slices",
            "",
            f"{c['slices_qualifying']:,} slices of {c['nodules_qualifying']:,} nodules, "
            f"{c['patients_qualifying']:,} patients",
        ],
    ]
    selection_header = ["Step", "train", "validation", "test"]
    selection = [
        ["Candidate slices (train: every qualifying slice; others: key slices)"]
        + [c[f"{s}_candidates"] for s in SPLITS],
        ["Hit by the image centre"] + [c[f"{s}_hit_image_centre"] for s in SPLITS],
        ["Hit by the best fixed point (held-out patients)"] + [c[f"{s}_hit_best_fixed_point"] for s in SPLITS],
        ["Hit by one of five fixed points (held-out patients)"] + [c[f"{s}_hit_five_fixed_points"] for s in SPLITS],
        ["Hit by the lung-mask centre (of those left)"] + [c[f"{s}_hit_lung_centre"] for s in SPLITS],
        ["Dropped as guessable (any of the above)"] + [c[f"{s}_dropped_guessable"] for s in SPLITS],
        ["Dropped: slice not served or header mismatch"] + [c[f"{s}_dropped_unusable_slice"] for s in SPLITS],
        ["Skipped: within 3 mm of a kept slice of the nodule"] + [c[f"{s}_skipped_spacing"] for s in SPLITS],
        ["Tasks (`tasks` config)"] + [c[f"{s}_tasks"] for s in SPLITS],
        ["Detector finds it at top-5 (left out of `hard`)"]
        + [configs["tasks"][s]["tasks"] - configs["hard"][s]["tasks"] for s in SPLITS],
        ["Tasks (`hard` config)"] + [configs["hard"][s]["tasks"] for s in SPLITS],
    ]
    split_rows = []
    for config in CONFIGS:
        for split in (*SPLITS, "all"):
            d = configs[config][split]
            split_rows.append(
                [
                    f"`{config}`",
                    split,
                    d["tasks"],
                    d["cases"],
                    d["groups"],
                    d.get("key_slices", 0),
                    d.get("other_slices", 0),
                ]
            )
    compare = []
    for label, name, scale in (
        ("Key within 3 mm of the lung-mask edge or outside it", "near_pleura_or_outside_lung_share", 100),
        ("Key outside the lung mask", "outside_lung_share", 100),
        ("Median outline diameter on the slice (mm)", "diameter_mm_median", 1),
        ("Median subtlety (1 subtle to 5 obvious)", "subtlety_median", 1),
        ("Mean readers outlining the slice", "readers_mean", 1),
    ):
        values = []
        for config in CONFIGS:
            for split in ("test", "all"):
                v = configs[config][split].get(name, math.nan)
                values.append(f"{v * scale:.1f}%" if scale == 100 else f"{v:g}")
        compare.append([label] + values)
    baseline_text = baselines.strip() if baselines else "Not computed for this build."
    s = report["settings"]
    families, train = len(s["families"]), configs["tasks"]["train"]
    return f"""{CARD_HEADER}
# lidc-nodule-point

Each task is one axial chest CT slice in a lung window, 1000 x 1000 pixels, on which at least two LIDC-IDRI
thoracic radiologists outlined one lung nodule of at least 3 mm and no reader marked anything else. The
model gives the nodule's centre as `Answer: x, y` on a 0-1000 canvas. The reward is 1 when the point lies within
{s["radius_canvas"]:g} canvas units of the key, the mean of the readers' contour centroids on that slice, and 0
otherwise. One task is one image with one answer.

- `tasks` (default): every slice that passes the rules below, {tasks_all["tasks"]:,} tasks from
  {tasks_all["cases"]:,} nodules of {tasks_all["groups"]:,} patients.
- `hard`: the {hard_all["tasks"]:,} tasks of `tasks` on which none of {families} cheap pixel detectors puts any
  of its first five candidates within {s["radius_canvas"]:g} units of the key. Same splits.

The data is what the `lidc-nodule-point` [Verifiers](https://github.com/PrimeIntellect-ai/verifiers) environment
serves: a benchmark (`test` split) and an RL environment (`train`, `validation`). No model has been run on these tasks;
every pass rate below is a fixed policy or a script.

## Source and licence

[LIDC-IDRI](https://www.cancerimagingarchive.net/collection/lidc-idri/) on The Cancer Imaging Archive (TCIA) holds
1,018 thoracic CT scans of 1,010 patients. Up to four thoracic radiologists read each scan, first blinded and then
unblinded to the others' marks, with no forced consensus. They outlined nodules of 3 mm or more, marked the centre
of nodules under 3 mm, and marked non-nodules of 3 mm or more. The images and XML reads are released under
[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), and so is this derivative. Please cite:

- Armato III, S. G., et al. (2015). Data From LIDC-IDRI [Data set]. The Cancer Imaging Archive.
  <https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX>
- Armato SG 3rd, et al. The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI): A
  completed reference database of lung nodules on CT scans. Medical Physics 38: 915-931, 2011.
  <https://doi.org/10.1118/1.3528204>
- Clark K, et al. The Cancer Imaging Archive (TCIA): Maintaining and Operating a Public Information Repository.
  Journal of Digital Imaging 26(6): 1045-1057, 2013. <https://doi.org/10.1007/s10278-013-9622-7>

TCIA asks for this acknowledgement: "The authors acknowledge the National Cancer Institute and the Foundation for the
National Institutes of Health, and their critical role in the creation of the free publicly available LIDC/IDRI
Database used in this study."

Changes made: one DICOM slice per task was converted to Hounsfield units (rescale slope and intercept), clipped to
the window {s["window_hu"][0]:g} to {s["window_hu"][1]:g} HU, with padding pixels set to black, resized from
{s["grid"]} to {s["canvas"]:g} pixels (bicubic) and saved as a greyscale baseline JPEG (quality {s["jpeg_quality"]}, no
EXIF, no comments), in the stored orientation (radiological convention).
{prone_note}

## The prompt

```text
{s["question"]}
```

## How the tasks are made

1. **Reads.** CT series with exactly one XML read file of at most {s["max_sessions"]} reading sessions and an
   unambiguous slice numbering. Each reader's outline of a nodule on a slice is the area inside its inclusion contours
   minus its exclusion contours; contours need 3 or more points.
2. **Nodules.** Two readers' outlines are one nodule when, on a slice both outlined, their centroids lie within
   {s["link_px"]:g} CT pixels; groups chain. A group needs 2 or more readers and no reader twice.
3. **Slice rules.** A slice qualifies when at least {s["min_readers"]} readers outlined the nodule there, every two
   readers' centroids lie within {s["spread_px"]:g} CT pixels of each other, the mean outlined area equals a disc of at
   least {s["min_diameter_mm"]:g} mm (pixel spacing from the slice's DICOM), and no reader made any other mark on the
   slice: no other nodule outline, small-nodule point or non-nodule mark. The key slice of a nodule is its
   qualifying slice with the most readers, then the largest summed outline area.
4. **Key.** The mean of the readers' contour centroids on the slice, in CT pixels, mapped to the canvas as
   `(x + 0.5) * 1000 / 512`.
5. **Splits.** By patient, seeded (salt `{s["salt"]}`): of the {c["patients_split"]:,} patients with a slice that
   passes the rules that need no pixel spacing, 20% go to test, 10% to validation and the rest to train.
6. **Which slices.** Validation and test take the key slice of every nodule. Train takes every qualifying slice,
   keeping slices of one nodule at least {s["train_gap_mm"]:g} mm apart in z, greedily from the key slice outward.
7. **Guessable-case filter, every split.** A slice is dropped when a policy that never looks for the nodule lands
   within {s["radius_canvas"]:g} units of its key: the image centre, the centre of a simple lung mask of the slice,
   the best fixed point, or any of five fixed points chosen greedily on a {s["lattice_step"]:g}-unit lattice. The
   fixed points are learned on the key-slice centres of other patients ({s["folds"]} patient folds, cross-fitted).
   A train slice dropped here is replaced by re-running the spacing rule.
8. **Detector flags and `hard`.** Eight cheap detectors run on the task image itself (box-averaged back to 512 pixels
   and mapped back to HU): brightest smoothed blob inside the lung mask (`blob_lung`) and a difference-of-Gaussians
   blob anywhere in the scan (`blob_free`), largest soft-tissue component in the lung (`component`), multiscale
   Hessian dot filter (`dot_lung`, `dot_free`), multiscale Laplacian of Gaussian (`log_lung`, `log_free`) and the
   brightest point in the lung (`max_hu`). `*_lung` search the lung mask eroded by 3 pixels; `*_free` search
   everywhere except the black padding, which finds nodules on the pleura. Each gives up to 5 candidates at least
   one grading radius apart. A row stores the rank (1-5, 0 for none) of each detector's first candidate within
   {s["radius_canvas"]:g} units, and `hard` keeps the rows where every detector's rank is 0. A ninth family,
   `round_free` (the roundest compact solid components anywhere), is kept out of this filter to show what an unseen
   cheap detector still finds.

No model took part in choosing tasks. Selection uses the reads, fixed seeds and fixed scripts only.

## Counts at every step

{table(["Step", "Removed", "Left"], steps)}

{table(selection_header, selection)}

## Splits

{table(["Config", "Split", "Tasks", "Nodules", "Patients", "Key slices", "Other slices"], split_rows)}

No patient appears in two splits. Train holds {train["tasks"]:,} slices of {train["cases"]:,} nodules (slices of one
nodule at least {s["train_gap_mm"]:g} mm apart); validation and test hold one slice per nodule. The split membership
by patient is in `build_report.json`.

## Columns

{table(["Column", "Meaning"], COLUMN_DOCS)}

## Baselines

Pass rates of fixed policies and scripts (k = attempts; pass@5 means any of five answers within the radius). The
held-out fixed points are learned on the training and validation splits for the test split, and on five patient
folds for the whole dataset. Uniform and random-in-lung rates are exact expectations. In `hard`, the eight filtered
families pass 0% at top-5 by construction; `round_free` was held out of that filter. Recompute with
`scripts/lidc-nodule-point/baselines.py`.

{baseline_text}

## `hard` versus `tasks`

{table(["Measure", "`tasks` test", "`tasks` all", "`hard` test", "`hard` all"], compare)}

## Limitations

- No model has been run on these tasks. Nobody has measured whether a vision-language model can find a nodule of
  about 10 CT pixels on a 1000-pixel slice, so the pass rates above are floors from fixed policies, not difficulty
  estimates.
{subtlety_note}
- The key is the mean of two to four readers' contour centroids on one slice. The readers worked without forced
  consensus, and a reader who did not outline the nodule there may have judged it smaller than 3 mm or not a nodule;
  such slices are dropped only when that reader left a mark on the slice.
- The lung mask is a threshold-and-fill heuristic. It leaves some nodules on the pleura outside the mask and can
  fail on slices near the lung apex or base, which affects the lung-centre guess, the in-lung detectors and the
  `key_in_lung` and `pleura_mm` columns.
- The detectors are cheap and hand-written. A trained detector would find many `hard` nodules; `hard` only removes
  what simple scripts find.
- A visual check of 16 `hard` test tasks of this build found a visible nodule at the key in 13 (3 of them faint).
  In the other 3 the nodule was not clear: a pleural opacity where a fissure meets the pleura, a small opacity
  beside hilar vessels, and a small paravertebral bump. Many `hard` keys sit on the pleura, where a nodule merges
  with the chest wall.
- Train slices of one nodule are at least {s["train_gap_mm"]:g} mm apart but show the same nodule, so they are not
  independent cases.
- Slices are 512 x 512 pixels upsampled to 1000 x 1000. Slice thickness differs between scans
  (`slice_thickness_mm`), and thick slices blur small nodules.
- Not for clinical use.

Built by `generators/lidc-nodule-point/build_dataset.py`. `build_report.json` records the settings, the SHA-256 of
the XML zip and of every slice, every excluded candidate with its reason, the fixed points of each fold, the split
membership by patient and the library versions.

```python
from datasets import load_dataset

test = load_dataset("__REPO_ID__", "tasks", split="test")
hard = load_dataset("__REPO_ID__", "hard", split="test")
```
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="~/lidc-build", help="Download cache and default output root.")
    parser.add_argument("--out", help="Dataset directory (default: <work-dir>/dataset, or dataset-partial).")
    parser.add_argument("--patients", type=int, help="Smoke test: only the first N patients in split order.")
    parser.add_argument("--baselines", help="Markdown table from scripts/lidc-nodule-point/baselines.py for the card.")
    parser.add_argument("--card-only", action="store_true", help="Re-render the card of an existing build.")
    args = parser.parse_args()
    work = Path(args.work_dir).expanduser()
    out = Path(args.out).expanduser() if args.out else work / ("dataset-partial" if args.patients else "dataset")
    baselines = Path(args.baselines).read_text() if args.baselines else None
    if args.card_only:
        report = json.loads((out / "build_report.json").read_text())
        (out / "README.md").write_text(dataset_card(report, baselines, card_facts(work, out)))
        return 0
    run_build(work, out, args.patients, baselines)
    return 0


if __name__ == "__main__":
    sys.exit(main())
