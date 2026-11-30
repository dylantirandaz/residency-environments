# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "defusedxml>=0.7",
#     "numpy>=2.1",
#     "pyarrow>=17.0",
#     "pydicom>=3.0",
#     "scipy>=1.14",
# ]
#
# [tool.uv]
# exclude-newer = "2026-11-01T00:00:00Z"
# ///
"""Build the ``lung-nodule-list`` dataset from NLST501 and LIDC-IDRI reads on NLST and LIDC-IDRI CT scans.

A task is one low-dose chest CT volume. The agent lists every pulmonary nodule that all four radiologists marked, that
measures 4 to 30 mm (the median of their diameters) and that is not calcified, as voxel positions. Other reader marks
and calcified foci are don't-care zones. Inputs, all public and checksum-pinned where they are files:

- NLST501 (LIDC-annot-NLST501, TCIA, CC BY 4.0): the annotation, patient, reader, series and correction tables.
- LIDC-IDRI (TCIA, CC BY 3.0): the XML read files (``LIDC-XML-only.zip``).
- The CT series themselves from the Imaging Data Commons public bucket (``idc-open-data``, no login), found through
  the series index of the ``idc-index-data`` wheel from PyPI (pinned version and SHA-256).

    uv run generators/lung-nodule-list/build_dataset.py --work-dir ~/nodule-build --plan-only
    uv run generators/lung-nodule-list/build_dataset.py --work-dir ~/nodule-build [--split test] [--limit N]

The build streams: it plans every scan from the reads and the DICOM headers (fetched with HTTP range requests, cached
in ``<work-dir>/headers``), then fetches one series at a time into memory, converts it, and keeps only the cropped
volume (``<work-dir>/volumes/<task_id>.npz``) and its record (``<work-dir>/scans/<task_id>.json``). An interrupted
build resumes where it stopped. ``--plan-only`` stops after the plan and writes ``plan_report.json``. ``--split`` and
``--limit N`` (the first N scans of each source in hashed order) build part of the dataset, written to
``<work-dir>/dataset-partial``; a full build goes to ``<work-dir>/dataset``. The build stops cleanly when the disk
has less than ``--min-free-mb`` left.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import http.client
import io
import json
import math
import os
import platform
import re
import shutil
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import detectors
import numpy as np
import pyarrow
import pyarrow.parquet
import pydicom
import scipy
from defusedxml import ElementTree
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[2]
SCORING = ROOT / "environments" / "lung-nodule-list" / "lung_nodule_list" / "scoring.py"

NLST501 = "https://www.cancerimagingarchive.net/wp-content/uploads/LIDC-annot-NLST501-{}.csv"
NLST501_SHA256 = {
    "annotations": "5743f7b5f8b957ef588bda083cff44b659673840f05d30a1291c8f6317f31bc4",
    "patients": "3aca51f0a01337c39a2843f9202a580d2536ebb9f0fd008f47c455be190d2fae",
    "readers": "a09d9555d5a9a1752f6ad3fa84eeaa7c38c2535769d076a578f33180364f0f1d",
    "series": "136909195e747908fcd43149612877528a30b3ffc785feb7ce1764f909a0e5fd",
    "correction": "ef91eb3a1f64a990304efe3eae56b0a48b5539ed4e04507716313e107375a454",
}
LIDC_XML = "https://www.cancerimagingarchive.net/wp-content/uploads/LIDC-XML-only.zip"
LIDC_XML_SHA256 = "644557a3aa305602609c718b0cae33a93be762e8901a80bcd9df735b0ec6ab90"
IDC_WHEEL = (
    "https://files.pythonhosted.org/packages/bd/10/c6391b44d1b2f6c744e1cb4018250cb1a5d80947d47ed945172d9165a3b4/"
    "idc_index_data-25.0.5-py3-none-any.whl"
)
IDC_WHEEL_SHA256 = "1ea4ec812688759b71798249b6488eb2bce7178aabb3dccb00366b7a555de25c"
IDC_INDEX_MEMBER = "idc_index_data/idc_index.parquet"
BUCKET = "https://idc-open-data.s3.amazonaws.com"
USER_AGENT = "lung-nodule-list-build/1.0"
FETCH_WORKERS = 48
SERIES_WORKERS = 4
HEADER_BYTES = (16384, 262144)
"""Range sizes tried for a DICOM header: the first is enough for almost every file."""

SALT = "lung-nodule-list-v1"
SHARES = {"test": 0.2, "validation": 0.1}
SPLITS = ("train", "validation", "test")
CONFIGS = ("tasks", "hard")
SOURCES = ("NLST501", "LIDC-IDRI")
READERS = 4
MIN_DIAMETER_MM = 4.0
MAX_DIAMETER_MM = 30.0
MIN_RADIUS_MM = 8.0
RADIUS_FACTOR = 0.75
LINK_MIN_MM = 5.0
LINK_FACTOR = 0.5
"""Two marks of different readers may belong to one nodule when their centres lie within
``max(LINK_MIN_MM, LINK_FACTOR * larger diameter)``; a cluster needs every pair of its marks to pass this test."""
MAX_SPACING_MM = 3.0
SPACING_TOLERANCE_MM = 0.05
"""Every gap between consecutive slices must lie this close to the median gap (no missing or doubled slices)."""
ORIGIN_TOLERANCE_MM = 0.5
CALCIFIED_HU = 200.0
FOCUS_MIN_DIAMETER_MM = 3.0
CROP_MARGIN_MM = 10.0
HU_RANGE = (-1024, 3071)
MAX_POINTS = 30
LIDC_CALCIFICATION_ABSENT = 6
NLST_CALCIFICATION_ABSENT = "Absent"
UNCOMPRESSED = {"1.2.840.10008.1.2", "1.2.840.10008.1.2.1"}
NO_IV_CONTRAST = ("NONE", "H2O", "ORAL", "ORAL/RECTAL")
"""ContrastBolusAgent values that name no intravenous agent; like an unset field and any ``W/O`` value, they are kept."""
VOLUME_FILE = "ct.npz"
BLIND_POLICIES = ("volume_centre", "lung_centroid")
FOLDS = 5
LATTICE_STEP = 0.05
"""The fixed-point guard: a lattice over the crop in relative coordinates (0 to 1 per axis, this step). For each of
``FOLDS`` patient folds, the lattice point inside the most single-target radii of the other folds' scans is the best
blind single-point answer; a scan it passes is dropped."""

QUESTION = (
    "This is a low-dose screening chest CT scan, saved as ct.npz in the working directory. Its array `hu` holds the "
    "scan in Hounsfield units (int16) with shape {shape} in the axis order (z, y, x): z runs from the feet toward the "
    "head, y from the front of the body to the back, and x from the patient's right side to their left. The voxel "
    "spacing is {dz} mm in z, {dy} mm in y and {dx} mm in x (also stored as `spacing_mm`). The scan is cropped to the "
    "lungs with a margin.\n\n"
    "List every non-calcified pulmonary nodule 4 to 30 mm across. Four radiologists read this scan and each marked "
    "the nodules they found. A nodule is required when all four marked it, the median of their four diameters is 4 "
    "to 30 mm, and it is not calcified. Give one point per nodule, at its centre: a point matches a required nodule "
    "when it lies within 8 mm of the centre the radiologists marked, or within three quarters of the nodule's "
    "diameter if that is larger, and each required nodule needs its own point. Some points are optional, neither "
    "required nor penalised: a point on a calcified nodule, on a nodule fewer than four radiologists marked, on "
    "another finding a radiologist recorded, or on a calcified spot in the lung (denser than 200 HU and at least "
    "3 mm across). The task fails if a required nodule is missed or if any other point is given. Give at most 30 "
    "points.\n\n"
    'End your reply with a line of the form Answer: {{"nodules": [[z, y, x], ...]}} with voxel indices into `hu` '
    "(decimals are allowed)."
)


def load_scoring():
    import importlib.util

    spec = importlib.util.spec_from_file_location("lung_nodule_list_scoring", SCORING)
    module = importlib.util.module_from_spec(spec)
    sys.modules["lung_nodule_list_scoring"] = module
    spec.loader.exec_module(module)
    return module


scoring = load_scoring()
assert (scoring.MIN_RADIUS_MM, scoring.RADIUS_FACTOR, scoring.MAX_POINTS) == (MIN_RADIUS_MM, RADIUS_FACTOR, MAX_POINTS)


# --------------------------------------------------------------------------------------
# Downloads
# --------------------------------------------------------------------------------------
def http_get(url: str, headers: dict | None = None, attempts: int = 8) -> bytes:
    """GET with backoff; network errors and server errors are retried."""
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT} | (headers or {}))
            with urllib.request.urlopen(request, timeout=180) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code in (400, 403, 404) or attempt == attempts - 1:
                raise
        except (OSError, http.client.HTTPException):
            if attempt == attempts - 1:
                raise
        time.sleep(min(2 ** (attempt + 1), 60))
    raise AssertionError("unreachable")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pinned(path: Path, url: str, expected: str) -> bytes:
    """The file at ``path`` (downloaded first if missing), which must match its pinned SHA-256."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(path.suffix + ".part")
        part.write_bytes(http_get(url))
        part.replace(path)
    data = path.read_bytes()
    if sha256(data) != expected:
        raise SystemExit(f"{path} does not match the pinned SHA-256 {expected}; delete it to fetch it again")
    return data


def source_files(work: Path) -> dict:
    """Download and check every pinned input; returns the parsed NLST501 tables, the LIDC zip path and the IDC map."""
    root = work / "downloads" / "source"
    tables = {}
    for name, expected in NLST501_SHA256.items():
        data = pinned(root / f"LIDC-annot-NLST501-{name}.csv", NLST501.format(name), expected)
        tables[name] = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
    xml = root / "LIDC-XML-only.zip"
    pinned(xml, LIDC_XML, LIDC_XML_SHA256)
    idc = idc_series(work, {r["series_uid"] for r in tables["series"]})
    return {"nlst": tables, "lidc_zip": xml, "idc": idc}


def idc_series(work: Path, nlst_series: set[str]) -> dict[str, dict]:
    """IDC facts of every NLST501 series and every LIDC-IDRI CT series, from the pinned ``idc-index-data`` wheel.

    The wheel (79 MB) is fetched to a temporary file, checked, read and deleted; the extract is cached as JSON."""
    cache = work / "downloads" / "source" / "idc_series.json"
    if cache.exists():
        return json.loads(cache.read_text())
    wheel = work / "downloads" / "source" / "idc_index_data.whl"
    data = pinned(wheel, IDC_WHEEL, IDC_WHEEL_SHA256)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        table = pyarrow.parquet.read_table(io.BytesIO(archive.read(IDC_INDEX_MEMBER)))
    del data
    wheel.unlink()
    columns = ["collection_id", "analysis_result_id", "PatientID", "SeriesInstanceUID", "StudyInstanceUID", "Modality"]
    columns += ["crdc_series_uuid", "series_size_MB", "instanceCount", "license_short_name", "source_DOI"]
    rows = table.select(columns).to_pylist()
    out = {}
    for row in rows:
        series = row["SeriesInstanceUID"]
        if series in nlst_series or (row["collection_id"] == "lidc_idri" and row["Modality"] == "CT"):
            out[series] = row
    cache.write_text(json.dumps(out, indent=0, sort_keys=True))
    return out


# --------------------------------------------------------------------------------------
# DICOM headers (range requests) and geometry
# --------------------------------------------------------------------------------------
def list_objects(uuid: str) -> list[tuple[str, int]]:
    keys, token = [], None
    while True:
        query = {"list-type": "2", "prefix": f"{uuid}/"} | ({"continuation-token": token} if token else {})
        text = http_get(f"{BUCKET}/?{urllib.parse.urlencode(query)}").decode()
        keys += [(k, int(s)) for k, s in re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>", text, re.DOTALL)]
        match = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", text)
        if not match:
            return keys
        token = match.group(1)


def header_facts(ds: pydicom.Dataset, key: str) -> dict:
    get = ds.get
    return {
        "key": key,
        "sop": str(ds.SOPInstanceUID),
        "series": str(ds.SeriesInstanceUID),
        "study": str(get("StudyInstanceUID", "")),
        "patient": str(get("PatientID", "")),
        "modality": str(get("Modality", "")),
        "syntax": str(ds.file_meta.TransferSyntaxUID),
        "ipp": [float(v) for v in ds.ImagePositionPatient],
        "iop": [float(v) for v in ds.ImageOrientationPatient],
        "spacing": [float(v) for v in ds.PixelSpacing],
        "rows": int(ds.Rows),
        "cols": int(ds.Columns),
        "position": str(get("PatientPosition", "") or ""),
        "thickness": float(get("SliceThickness") or "nan"),
        "manufacturer": str(get("Manufacturer", "")),
        "kernel": str(get("ConvolutionKernel", "")),
    }


def fetch_header(key: str) -> dict:
    for size in HEADER_BYTES:
        data = http_get(f"{BUCKET}/{key}", {"Range": f"bytes=0-{size - 1}"})
        try:
            ds = pydicom.dcmread(io.BytesIO(data), stop_before_pixels=True)
            return header_facts(ds, key)
        except (EOFError, OSError, ValueError, AttributeError, KeyError):
            continue
    raise RuntimeError(f"cannot read the DICOM header of {key}")


def series_headers(work: Path, series: str, uuid: str, pool: ThreadPoolExecutor) -> list[dict]:
    """The header facts of every instance of a series, cached as gzip JSON."""
    path = work / "headers" / f"{series}.json.gz"
    if path.exists():
        return json.loads(gzip.decompress(path.read_bytes()))
    keys = [k for k, _ in list_objects(uuid)]
    headers = sorted(pool.map(fetch_header, keys), key=lambda h: h["key"])
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_bytes(gzip.compress(json.dumps(headers).encode(), mtime=0))
    part.replace(path)
    return headers


def series_contrast(work: Path, series: str, headers: list[dict]) -> str:
    """The DICOM ContrastBolusAgent (0018,0010) of the series' first instance (by object key), cached; empty when
    unset. The header cache predates this field, so it is fetched separately with one range request."""
    path = work / "headers" / f"{series}.contrast.json"
    if path.exists():
        return json.loads(path.read_text())["agent"]
    key = min(h["key"] for h in headers)
    for size in HEADER_BYTES:
        data = http_get(f"{BUCKET}/{key}", {"Range": f"bytes=0-{size - 1}"})
        try:
            ds = pydicom.dcmread(io.BytesIO(data), stop_before_pixels=True)
            break
        except (EOFError, OSError, ValueError, AttributeError, KeyError):
            continue
    else:
        raise RuntimeError(f"cannot read the DICOM header of {key}")
    agent = str(ds.get("ContrastBolusAgent", "") or "").strip()
    path.write_text(json.dumps({"key": key, "agent": agent}) + "\n")
    return agent


def iv_contrast(agent: str) -> bool:
    """Whether a ContrastBolusAgent value means intravenous contrast: set, not ``W/O ...`` and not a no-IV value."""
    value = agent.strip().upper()
    return bool(value) and not value.startswith("W/O") and value not in NO_IV_CONTRAST


@dataclass
class Geometry:
    shape: tuple[int, int, int]
    spacing: tuple[float, float, float]
    """Voxel size in mm along z (the median slice gap), y and x."""
    z_mm: list[float]
    sops: list[str]
    """SOP instance UID of each slice in ascending z (feet to head)."""
    keys: list[str]
    thickness: float
    manufacturer: str
    kernel: str
    study: str
    patient: str


def geometry(headers: list[dict], series: str) -> tuple[Geometry | None, str]:
    """The volume geometry of a series sorted feet to head, or the reason it cannot be used."""
    if not headers:
        return None, "no_instances"
    if {h["series"] for h in headers} != {series} or {h["modality"] for h in headers} != {"CT"}:
        return None, "not_one_ct_series"
    if len({h["patient"] for h in headers}) != 1 or len({h["sop"] for h in headers}) != len(headers):
        return None, "inconsistent_instances"
    if not {h["syntax"] for h in headers} <= UNCOMPRESSED:
        return None, "compressed_pixels"
    positions = {h["position"] for h in headers} - {""}
    if positions and not positions <= {"HFS", "FFS"}:
        return None, "prone_or_decubitus"
    iop = np.array([h["iop"] for h in headers])
    if np.abs(iop - [1, 0, 0, 0, 1, 0]).max() > 1e-3:
        return None, "prone_or_oblique_orientation"
    if len({(h["rows"], h["cols"]) for h in headers}) != 1 or len({tuple(h["spacing"]) for h in headers}) != 1:
        return None, "varying_slice_grid"
    row, column = headers[0]["spacing"]
    if abs(row - column) > 1e-4:
        return None, "non_square_pixels"
    ordered = sorted(headers, key=lambda h: h["ipp"][2])
    origins = np.array([h["ipp"][:2] for h in ordered])
    if np.abs(origins - origins[0]).max() > ORIGIN_TOLERANCE_MM:
        return None, "shifted_slices"
    z = [h["ipp"][2] for h in ordered]
    if len(z) < 2:
        return None, "too_few_slices"
    gaps = np.diff(z)
    step = float(np.median(gaps))
    if gaps.min() < 1e-3:
        return None, "duplicate_positions"
    if np.abs(gaps - step).max() > SPACING_TOLERANCE_MM:
        return None, "irregular_spacing"
    if step > MAX_SPACING_MM + 1e-6:
        return None, "slice_spacing_over_3mm"
    first = headers[0]
    return (
        Geometry(
            shape=(len(ordered), first["rows"], first["cols"]),
            spacing=(step, row, column),
            z_mm=z,
            sops=[h["sop"] for h in ordered],
            keys=[h["key"] for h in ordered],
            thickness=first["thickness"],
            manufacturer=first["manufacturer"],
            kernel=first["kernel"],
            study=first["study"],
            patient=first["patient"],
        ),
        "",
    )


# --------------------------------------------------------------------------------------
# Reader marks
# --------------------------------------------------------------------------------------
@dataclass
class Mark:
    reader: str
    kind: str
    """``nodule`` (an NLST TL or Mass, or an LIDC nodule outlined at 3 mm or more): these form clusters.
    ``small`` (an LIDC nodule under 3 mm, a point), ``non_nodule`` (an LIDC non-nodule point) and ``ntl`` (an NLST
    non-target lesion) only make don't-care zones."""
    zyx: tuple[float, float, float]
    """Centre in voxels of the full (uncropped) volume, z ascending from the feet."""
    diameter_mm: float | None
    calcified: bool | None
    """The reader's calcification rating: True calcified, False absent, None not rated."""
    label: str
    """Where the mark comes from: the NLST finding type and id, or the LIDC nodule or non-nodule id."""


@dataclass
class Scan:
    source: str
    patient: str
    series: str
    readers: list[str]
    raw: object
    """The source's raw reads: NLST501 annotation rows, or the parsed LIDC read."""
    provenance: str
    marks: list[Mark] = field(default_factory=list)

    @property
    def source_id(self) -> str:
        return f"{self.source}/{self.patient}/{self.series}"

    @property
    def task_id(self) -> str:
        return hashlib.sha1(f"{SALT}:{self.source_id}".encode()).hexdigest()[:12]


def nlst_scans(tables: dict, counts: Counter) -> tuple[list[Scan], dict[str, str]]:
    """One scan per NLST501 series; the second value maps excluded series to a reason."""
    by_series = defaultdict(list)
    for row in tables["annotations"]:
        if row["finding_type"] not in ("TL", "Mass", "NTL"):
            counts["nlst_rows_without_finding_type"] += 1
            continue
        by_series[row["series_uid"]].append(row)
    corrections = {r["series_uid_after_correction"]: r["correction_type"] for r in tables["correction"]}
    patients = {r["series_uid"]: r["pid"] for r in tables["series"]}
    scans, excluded = [], {}
    for series in sorted(patients):
        rows = by_series.get(series, [])
        readers = sorted({r["reader_id"] for r in rows})
        if {r["pid"] for r in rows} - {patients[series]}:
            raise SystemExit(f"{series}: annotation rows name another patient than series.csv")
        scan = Scan("NLST501", patients[series], series, readers, rows, "LIDC-annot-NLST501-annotations.csv")
        if corrections.get(series, "").startswith("Missing slices"):
            excluded[series] = "missing_slices_filled_by_copies"
        elif len(readers) != READERS or len({r["db"] for r in rows}) != READERS:
            excluded[series] = "not_four_readers"
        scans.append(scan)
    counts["nlst_series"] = len(scans)
    counts["nlst_corrected_series"] = sum(s.series in corrections for s in scans)
    return scans, excluded


NS = "{http://www.nih.gov}"


@dataclass
class LidcRoi:
    sop: str
    z_mm: float
    inclusion: bool
    points: list[tuple[float, float]]


@dataclass
class LidcNodule:
    session: int
    nodule_id: str
    rois: list[LidcRoi]
    calcification: int | None


@dataclass
class LidcRead:
    xml_file: str
    sessions: int
    nodules: list[LidcNodule]
    non_nodules: list[tuple[int, str, str, float, tuple[float, float]]]
    """(session, non-nodule id, SOP UID, z mm, (x, y))."""


def parse_lidc(name: str, data: bytes) -> tuple[str, LidcRead] | None:
    root = ElementTree.fromstring(data)
    if root.tag != NS + "LidcReadMessage":
        return None
    series = root.find(NS + "ResponseHeader").findtext(NS + "SeriesInstanceUid").strip()
    sessions = root.findall(NS + "readingSession")
    nodules, non_nodules = [], []
    for index, session in enumerate(sessions):
        for element in session.findall(NS + "unblindedReadNodule"):
            rois = []
            for roi in element.findall(NS + "roi"):
                points = [
                    (float(e.findtext(NS + "xCoord")), float(e.findtext(NS + "yCoord")))
                    for e in roi.iter(NS + "edgeMap")
                ]
                rois.append(
                    LidcRoi(
                        roi.findtext(NS + "imageSOP_UID").strip(),
                        float(roi.findtext(NS + "imageZposition")),
                        roi.findtext(NS + "inclusion").strip().upper() == "TRUE",
                        points,
                    )
                )
            text = element.findtext(f"{NS}characteristics/{NS}calcification")
            calcification = int(text) if text and text.strip().isdigit() else None
            nodules.append(LidcNodule(index, element.findtext(NS + "noduleID").strip(), rois, calcification))
        for element in session.findall(NS + "nonNodule"):
            locus = element.find(NS + "locus")
            non_nodules.append(
                (
                    index,
                    element.findtext(NS + "nonNoduleID").strip(),
                    element.findtext(NS + "imageSOP_UID").strip(),
                    float(element.findtext(NS + "imageZposition")),
                    (float(locus.findtext(NS + "xCoord")), float(locus.findtext(NS + "yCoord"))),
                )
            )
    return series, LidcRead(name, len(sessions), nodules, non_nodules)


def lidc_scans(xml_zip: Path, idc: dict[str, dict], counts: Counter) -> tuple[list[Scan], dict[str, str]]:
    """One scan per LIDC-IDRI CT series with exactly one XML read file of exactly four reading sessions."""
    by_series = defaultdict(list)
    with zipfile.ZipFile(xml_zip) as archive:
        for name in sorted(n for n in archive.namelist() if n.lower().endswith(".xml")):
            parsed = parse_lidc(name, archive.read(name))
            if parsed is not None:
                by_series[parsed[0]].append(parsed[1])
    counts["lidc_ct_series_with_reads"] = len(by_series)
    scans, excluded = [], {}
    for series, reads in sorted(by_series.items()):
        if series not in idc:
            counts["lidc_series_not_in_idc"] += 1
            continue
        read = reads[0]
        scan = Scan("LIDC-IDRI", idc[series]["PatientID"], series, [f"s{i + 1}" for i in range(read.sessions)], read,
                    read.xml_file)  # fmt: skip
        if len(reads) != 1:
            excluded[series] = "several_read_files"
        elif read.sessions != READERS:
            excluded[series] = f"sessions_{read.sessions}"
        scans.append(scan)
    return scans, excluded


def polygon(points: list[tuple[float, float]]) -> tuple[float, float, float]:
    """Area and centroid (x, y) of a closed polygon; zero area for a degenerate one."""
    x = np.array([p[0] for p in points], float)
    y = np.array([p[1] for p in points], float)
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y1 - x1 * y
    signed = cross.sum() / 2
    if abs(signed) < 1e-9:
        return 0.0, 0.0, 0.0
    return abs(signed), float(((x + x1) * cross).sum() / (6 * signed)), float(((y + y1) * cross).sum() / (6 * signed))


def max_chord(points: list[tuple[float, float]]) -> float:
    p = np.array(points, float)
    return float(np.sqrt(((p[:, None, :] - p[None, :, :]) ** 2).sum(-1)).max()) if len(p) > 1 else 0.0


def lidc_marks(read: LidcRead, geo: Geometry) -> tuple[list[Mark], str]:
    """Reader marks in voxels; the reason when a mark names a slice the series does not have."""
    index = {sop: i for i, sop in enumerate(geo.sops)}
    _, dy, dx = geo.spacing
    marks = []
    for nodule in read.nodules:
        if any(roi.sop not in index for roi in nodule.rois):
            return [], "xml_names_missing_slice"
        reader = f"s{nodule.session + 1}"
        outlined = [(roi, polygon(roi.points)) for roi in nodule.rois if roi.inclusion and len(roi.points) >= 3]
        outlined = [(roi, p) for roi, p in outlined if p[0] > 0]
        calcified = None if nodule.calcification is None else nodule.calcification != LIDC_CALCIFICATION_ABSENT
        if outlined:
            area = sum(p[0] for _, p in outlined)
            z = sum(index[roi.sop] * p[0] for roi, p in outlined) / area
            y = sum(p[2] * p[0] for _, p in outlined) / area
            x = sum(p[1] * p[0] for _, p in outlined) / area
            diameter = max(max_chord(roi.points) for roi, _ in outlined) * dx
            marks.append(Mark(reader, "nodule", (z, y, x), diameter, calcified, f"nodule {nodule.nodule_id}"))
        else:
            points = [(index[roi.sop], pt) for roi in nodule.rois for pt in roi.points]
            if not points:
                continue
            z = statistics.fmean(p[0] for p in points)
            y = statistics.fmean(p[1][1] for p in points)
            x = statistics.fmean(p[1][0] for p in points)
            marks.append(Mark(reader, "small", (z, y, x), None, calcified, f"small nodule {nodule.nodule_id}"))
    for session, nid, sop, _, (x, y) in read.non_nodules:
        if sop not in index:
            return [], "xml_names_missing_slice"
        marks.append(Mark(f"s{session + 1}", "non_nodule", (index[sop], y, x), None, None, f"non-nodule {nid}"))
    assert dy == dx
    return marks, ""


def nlst_marks(rows: list[dict], geo: Geometry) -> tuple[list[Mark], str]:
    """Reader marks in voxels. ``location_z`` counts slices from the head end starting at 1 (checked on the images:
    see the README), so the slice index from the feet is ``n_slices - location_z``; x is the column and y the row."""
    nz, ny, nx = geo.shape
    marks = []
    for row in rows:
        z = nz - float(row["location_z"])
        y, x = float(row["location_y"]), float(row["location_x"])
        if not (0 <= z < nz and 0 <= y < ny and 0 <= x < nx):
            return [], "mark_outside_volume"
        rating = row["tl_calcification"]
        calcified = None if not rating else rating != NLST_CALCIFICATION_ABSENT
        measure = float(row["reported_measure"]) if row["reported_measure"] else None
        kind = "ntl" if row["finding_type"] == "NTL" else "nodule"
        label = f"{row['finding_type']} {row['finding_id']}" + (f" ({row['ntl_details']})" if kind == "ntl" else "")
        marks.append(Mark(row["reader_id"], kind, (z, y, x), measure, calcified if kind == "nodule" else None, label))
    return marks, ""


# --------------------------------------------------------------------------------------
# Clusters, targets and zones
# --------------------------------------------------------------------------------------
def mm(zyx, spacing) -> np.ndarray:
    return np.asarray(zyx, float) * np.asarray(spacing, float)


def linked(a: Mark, b: Mark, spacing) -> bool:
    reach = max(LINK_MIN_MM, LINK_FACTOR * max(a.diameter_mm or 0.0, b.diameter_mm or 0.0))
    return a.reader != b.reader and float(np.linalg.norm(mm(a.zyx, spacing) - mm(b.zyx, spacing))) <= reach


def clusters(marks: list[Mark], spacing) -> list[list[int]]:
    """Complete-linkage clusters of the ``nodule`` marks, at most one mark per reader.

    Pairs of linked marks are taken in order of distance (ties by mark index); two clusters merge when every pair of
    their marks is linked, which also keeps the readers distinct."""
    ids = [i for i, m in enumerate(marks) if m.kind == "nodule"]
    pairs = sorted(
        (float(np.linalg.norm(mm(marks[i].zyx, spacing) - mm(marks[j].zyx, spacing))), i, j)
        for n, i in enumerate(ids)
        for j in ids[n + 1 :]
        if linked(marks[i], marks[j], spacing)
    )
    group = {i: [i] for i in ids}
    for _, i, j in pairs:
        a, b = group[i], group[j]
        if a is b or not all(linked(marks[p], marks[q], spacing) for p in a for q in b):
            continue
        merged = sorted(a + b)
        for member in merged:
            group[member] = merged
    unique = {id(g): g for g in group.values()}
    return sorted(unique.values())


@dataclass
class Cluster:
    members: list[int]
    centre: tuple[float, float, float]
    diameter_mm: float
    readers: int
    votes_calcified: int
    votes_rated: int

    @property
    def rated_calcified(self) -> bool:
        return self.votes_rated > 0 and self.votes_calcified * 2 > self.votes_rated

    @property
    def in_size_range(self) -> bool:
        return MIN_DIAMETER_MM <= self.diameter_mm <= MAX_DIAMETER_MM


def summarise(marks: list[Mark], members: list[int]) -> Cluster:
    centre = tuple(float(statistics.fmean(marks[i].zyx[a] for i in members)) for a in range(3))
    diameter = float(statistics.median(marks[i].diameter_mm or 0.0 for i in members))
    rated = [marks[i].calcified for i in members if marks[i].calcified is not None]
    return Cluster(members, centre, diameter, len(members), sum(rated), len(rated))


def radius(diameter_mm: float | None) -> float:
    return scoring.radius_mm(diameter_mm)


@dataclass
class Plan:
    scan: Scan
    geo: Geometry
    clusters: list[Cluster]
    candidates: list[int]
    """Clusters of all four readers, 4-30 mm and not rated calcified by a majority: targets unless the density rule
    calls them calcified."""
    split: str = ""


def plan_scan(scan: Scan, geo: Geometry, counts: Counter) -> Plan | None:
    marks, reason = (nlst_marks if scan.source == "NLST501" else lidc_marks)(scan.raw, geo)
    if reason:
        counts[f"{scan.source}_excluded_{reason}"] += 1
        return None
    scan.marks = marks
    found = [summarise(marks, members) for members in clusters(marks, geo.spacing)]
    four = [c for c in found if c.readers == READERS]
    counts[f"{scan.source}_clusters"] += len(found)
    counts[f"{scan.source}_clusters_4of4"] += len(four)
    counts[f"{scan.source}_clusters_4of4_outside_4_30mm"] += sum(not c.in_size_range for c in four)
    counts[f"{scan.source}_clusters_4of4_rated_calcified"] += sum(c.in_size_range and c.rated_calcified for c in four)
    candidates = [i for i, c in enumerate(found) if c.readers == READERS and c.in_size_range and not c.rated_calcified]
    return Plan(scan, geo, found, candidates)


def hashed_order(items, purpose: str) -> list[str]:
    return sorted(items, key=lambda item: hashlib.sha256(f"{SALT}:{purpose}:{item}".encode()).hexdigest())


def assign_splits(patients: list[str], source: str) -> dict[str, str]:
    """Seeded patient split within one source: the first 20% in hashed order to test, the next 10% to validation."""
    order = hashed_order(sorted(set(patients)), f"split:{source}")
    test, validation = round(SHARES["test"] * len(order)), round(SHARES["validation"] * len(order))
    return {p: "test" if i < test else "validation" if i < test + validation else "train" for i, p in enumerate(order)}


# --------------------------------------------------------------------------------------
# Volumes
# --------------------------------------------------------------------------------------
def disk_free_mb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1024**2


def fetch_volume(geo: Geometry, pool: ThreadPoolExecutor) -> np.ndarray:
    """The series as int16 HU, slices feet to head, fetched into memory; nothing is written to disk."""

    def one(job: tuple[int, str]) -> tuple[int, np.ndarray]:
        index, key = job
        ds = pydicom.dcmread(io.BytesIO(http_get(f"{BUCKET}/{key}")))
        if str(ds.SOPInstanceUID) != geo.sops[index] or abs(float(ds.ImagePositionPatient[2]) - geo.z_mm[index]) > 1e-3:
            raise RuntimeError(f"{key} differs from its cached header")
        hu = ds.pixel_array.astype(np.float64) * float(ds.get("RescaleSlope", 1)) + float(ds.get("RescaleIntercept", 0))
        return index, np.clip(np.rint(hu), *HU_RANGE).astype(np.int16)

    volume = np.empty(geo.shape, np.int16)
    for index, plane in pool.map(one, list(enumerate(geo.keys))):
        volume[index] = plane
    return volume


def crop_box(lung: np.ndarray, spacing) -> tuple[tuple[int, int], ...]:
    box = detectors.bounding_box(lung)
    margin = [math.ceil(CROP_MARGIN_MM / s) for s in spacing]
    return tuple((max(0, lo - m), min(n, hi + m)) for (lo, hi), m, n in zip(box, margin, lung.shape))


def npz_bytes(arrays: dict[str, np.ndarray]) -> bytes:
    """A NumPy ``.npz`` (deflate) with fixed member timestamps, so equal arrays give equal bytes."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, array in arrays.items():
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            buffer = io.BytesIO()
            np.lib.format.write_array(buffer, np.ascontiguousarray(array), allow_pickle=False)
            archive.writestr(info, buffer.getvalue(), compresslevel=6)
    return out.getvalue()


def ball(shape, centre, radius_mm: float, spacing) -> np.ndarray:
    """Indices (k, 3) of the voxels whose centres lie within ``radius_mm`` of ``centre``; the nearest voxel when none
    does."""
    lo = [max(0, math.floor(c - radius_mm / s)) for c, s in zip(centre, spacing)]
    hi = [min(n - 1, math.ceil(c + radius_mm / s)) for c, s, n in zip(centre, spacing, shape)]
    grid = np.stack(np.meshgrid(*[np.arange(a, b + 1) for a, b in zip(lo, hi)], indexing="ij"), -1).reshape(-1, 3)
    dist = np.sqrt((((grid - np.asarray(centre)) * np.asarray(spacing)) ** 2).sum(1))
    inside = grid[dist <= radius_mm]
    if len(inside):
        return inside
    nearest = np.clip(np.rint(centre).astype(int), 0, np.asarray(shape) - 1)
    return nearest[None, :]


def density_hu(hu: np.ndarray, centre, diameter_mm: float, spacing) -> float:
    """Mean HU of the 3 x 3 x 3 neighbourhood (clipped at the faces) of the brightest voxel within half the diameter
    of the centre; ties go to the first voxel in index order."""
    voxels = ball(hu.shape, centre, diameter_mm / 2, spacing)
    values = hu[tuple(voxels.T)]
    z, y, x = voxels[int(np.argmax(values))]
    block = hu[max(z - 1, 0) : z + 2, max(y - 1, 0) : y + 2, max(x - 1, 0) : x + 2]
    return float(block.astype(np.float64).mean())


def calcified_foci(hu: np.ndarray, lung: np.ndarray, spacing) -> list[dict]:
    """Connected components (face connectivity) of voxels above ``CALCIFIED_HU`` inside the lung mask whose
    equivalent sphere diameter is at least ``FOCUS_MIN_DIAMETER_MM``: centroid and diameter of each."""
    labels, count = ndi.label((hu > CALCIFIED_HU) & lung)
    if not count:
        return []
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    voxel = float(np.prod(spacing))
    diameters = np.cbrt(6 * sizes * voxel / math.pi)
    keep = [i for i in range(1, count + 1) if diameters[i] >= FOCUS_MIN_DIAMETER_MM]
    if not keep:
        return []
    centres = ndi.center_of_mass(np.ones(hu.shape, np.int8), labels, keep)
    return [
        {"centre": [float(c) for c in centre], "diameter_mm": float(diameters[i])} for i, centre in zip(keep, centres)
    ]


def rounded(values, digits: int = 3) -> list[float]:
    return [round(float(v), digits) for v in values]


def zone(kind: str, centre, diameter_mm: float | None, detail: str) -> dict:
    return {"kind": kind, "centre": rounded(centre), "diameter_mm": diameter_mm, "radius_mm": radius(diameter_mm),
            "detail": detail}  # fmt: skip


def build_scan(work: Path, plan: Plan, pool: ThreadPoolExecutor) -> dict:
    """Fetch, convert and crop one scan; apply the density rule and the calcified-focus zones; run the detectors and
    the blind guesses. Writes the volume and the scan record; returns the record."""
    scan, geo = plan.scan, plan.geo
    started = time.time()
    full = fetch_volume(geo, pool)
    lung_full = detectors.lung_mask(full, geo.spacing)
    if not lung_full.any():
        return {"task_id": scan.task_id, "source": scan.source, "split": plan.split, "excluded": "no_lung_mask"}
    box = crop_box(lung_full, geo.spacing)
    offset = [lo for lo, _ in box]
    hu = np.ascontiguousarray(full[tuple(slice(lo, hi) for lo, hi in box)])
    del full, lung_full
    lung = detectors.lung_mask(hu, geo.spacing)
    shift = np.asarray(offset, float)

    def local(zyx) -> list[float]:
        return list(np.asarray(zyx, float) - shift)

    targets, zones, calcified_by_density, target_members = [], [], [], set()
    for index, cluster in enumerate(plan.clusters):
        centre = local(cluster.centre)
        density = density_hu(hu, centre, cluster.diameter_mm, geo.spacing) if index in plan.candidates else None
        info = {
            "centre": rounded(centre),
            "diameter_mm": round(cluster.diameter_mm, 3),
            "radius_mm": radius(cluster.diameter_mm),
            "readers": cluster.readers,
            "votes_calcified": cluster.votes_calcified,
            "votes_rated": cluster.votes_rated,
            "density_hu": None if density is None else round(density, 2),
            "marks": [scan.marks[i].label + " / " + scan.marks[i].reader for i in cluster.members],
        }
        if index in plan.candidates and density <= CALCIFIED_HU:
            targets.append(info)
            target_members |= set(cluster.members)
            continue
        if index in plan.candidates:
            calcified_by_density.append(info)
            kind = "calcified_by_density"
        elif cluster.readers < READERS:
            kind = f"cluster_{cluster.readers}_of_4"
        elif not cluster.in_size_range:
            kind = "cluster_4_of_4_outside_4_30mm"
        else:
            kind = "cluster_4_of_4_rated_calcified"
        zones.append(zone(kind, centre, round(cluster.diameter_mm, 3), "; ".join(info["marks"])))
    for i, mark in enumerate(scan.marks):
        if i in target_members:
            continue
        kind = "reader_mark_" + mark.kind
        zones.append(zone(kind, local(mark.zyx), mark.diameter_mm, f"{mark.label} / {mark.reader}"))
    foci = calcified_foci(hu, lung, geo.spacing)
    zones += [zone("calcified_focus", f["centre"], round(f["diameter_mm"], 3), "density rule") for f in foci]
    record = {
        "task_id": scan.task_id,
        "source_id": scan.source_id,
        "source": scan.source,
        "patient": scan.patient,
        "series": scan.series,
        "split": plan.split,
        "excluded": "",
        "shape": list(hu.shape),
        "spacing_mm": rounded(geo.spacing, 6),
        "offset": offset,
        "full_shape": list(geo.shape),
        "targets": targets,
        "zones": zones,
        "calcified_by_density": calcified_by_density,
        "n_foci": len(foci),
        "lung_hu_p999": round(float(np.percentile(hu[lung], 99.9)), 1) if lung.any() else None,
    }
    if any(not 0 <= c <= n - 1 for t in targets for c, n in zip(t["centre"], hu.shape)):
        record["excluded"] = "target_outside_crop"  # the lung mask missed the part of the lung that holds a target
    elif not targets:
        record["excluded"] = "no_target_after_density_rule"
    elif len(targets) > MAX_POINTS:
        record["excluded"] = "more_than_30_targets"
    else:
        record |= evaluate(hu, lung, geo.spacing, targets, zones)
        if any(record["blind"].values()):
            record["excluded"] = "guessable"
    data = npz_bytes({"hu": hu, "spacing_mm": np.asarray(geo.spacing, np.float64), "offset": np.asarray(offset)})
    record["volume_sha256"] = sha256(data)
    record["hu_sha256"] = sha256(hu.tobytes())
    record["volume_bytes"] = len(data)
    record["seconds"] = round(time.time() - started, 1)
    if not record["excluded"]:
        path = work / "volumes" / f"{scan.task_id}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_suffix(".part").write_bytes(data)
        path.with_suffix(".part").replace(path)
    return record


def score(points, targets: list[dict], zones: list[dict], spacing) -> float:
    pairs = [(t["centre"], t["radius_mm"]) for t in targets]
    free = [(z["centre"], z["radius_mm"]) for z in zones]
    return scoring.score_points([tuple(p) for p in points], pairs, free, spacing).reward


def evaluate(hu: np.ndarray, lung: np.ndarray, spacing, targets: list[dict], zones: list[dict]) -> dict:
    """Detector ranks, blind guesses and the empty answer, all scored with the environment's scorer."""
    found = detectors.detect(hu, spacing, lung)
    ranks = {}
    for family, candidates in found.items():
        ranks[family] = next((k for k in detectors.K_VALUES if score(candidates[:k], targets, zones, spacing)), 0)
    centre = [(n - 1) / 2 for n in hu.shape]
    blind = {
        "volume_centre": bool(score([centre], targets, zones, spacing)),
        "lung_centroid": bool(score([detectors.lung_centroid(lung, hu.shape)], targets, zones, spacing)),
    }
    assert not score([], targets, zones, spacing)
    gold = [t["centre"] for t in targets]
    assert score(gold, targets, zones, spacing) == 1.0
    lung_share = float(lung.mean())
    return {
        "det_rank": ranks,
        "det_pass": any(ranks.values()),
        "det_candidates": {f: [list(p) for p in c] for f, c in found.items()},
        "blind": blind,
        "lung_share": round(lung_share, 4),
    }


# --------------------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------------------
LATTICE = np.stack(np.meshgrid(*[np.arange(0.0, 1.0 + 1e-9, LATTICE_STEP)] * 3, indexing="ij"), -1).reshape(-1, 3)


def fold_of(record: dict) -> int:
    return int(hashlib.sha256(f"{SALT}:fold:{record['source']}/{record['patient']}".encode()).hexdigest(), 16) % FOLDS


def lattice_hits(record: dict) -> np.ndarray:
    """Which lattice points, as a one-point answer, pass this scan: only a scan with one target can pass, exactly when
    the point lies within that target's radius."""
    if len(record["targets"]) != 1:
        return np.zeros(len(LATTICE), bool)
    target = record["targets"][0]
    where = LATTICE * (np.asarray(record["shape"]) - 1)
    offset = (where - np.asarray(target["centre"])) * np.asarray(record["spacing_mm"])
    return np.sqrt((offset**2).sum(1)) <= target["radius_mm"] + 1e-9


def fixed_point_guard(kept: list[dict]) -> tuple[dict[int, list[float]], list[str]]:
    """Cross-fitted best fixed point of each fold and the scans it passes."""
    hits = {r["task_id"]: lattice_hits(r) for r in kept}
    points, dropped = {}, []
    for fold in range(FOLDS):
        others = [hits[r["task_id"]] for r in kept if fold_of(r) != fold]
        best = int(np.argmax(np.sum(others, axis=0))) if others else 0
        points[fold] = [round(float(v), 4) for v in LATTICE[best]]
        dropped += [r["task_id"] for r in kept if fold_of(r) == fold and hits[r["task_id"]][best]]
    return points, sorted(dropped)


def question(record: dict) -> str:
    dz, dy, dx = (f"{v:.4g}" for v in record["spacing_mm"])
    return QUESTION.format(shape="(" + ", ".join(str(n) for n in record["shape"]) + ")", dz=dz, dy=dy, dx=dx)


def answer(record: dict) -> str:
    return json.dumps({"nodules": [rounded(t["centre"], 1) for t in record["targets"]]})


ZONE_STRUCT = pyarrow.struct(
    [
        ("kind", pyarrow.string()),
        ("centre_zyx", pyarrow.list_(pyarrow.float64(), 3)),
        ("radius_mm", pyarrow.float64()),
        ("diameter_mm", pyarrow.float64()),
        ("detail", pyarrow.string()),
    ]
)
TARGET_STRUCT = pyarrow.struct(
    [
        ("centre_zyx", pyarrow.list_(pyarrow.float64(), 3)),
        ("radius_mm", pyarrow.float64()),
        ("diameter_mm", pyarrow.float64()),
        ("votes_calcified", pyarrow.int32()),
        ("votes_rated", pyarrow.int32()),
        ("density_hu", pyarrow.float64()),
        ("marks", pyarrow.list_(pyarrow.string())),
    ]
)
SCHEMA = pyarrow.schema(
    [
        ("task_id", pyarrow.string()),
        ("source_id", pyarrow.string()),
        ("group_id", pyarrow.string()),
        ("case_id", pyarrow.string()),
        ("source_name", pyarrow.string()),
        ("gold_protocol", pyarrow.string()),
        ("rank", pyarrow.int32()),
        ("question", pyarrow.string()),
        ("answer", pyarrow.string()),
        ("volume_file", pyarrow.string()),
        ("volume_sha256", pyarrow.string()),
        ("hu_sha256", pyarrow.string()),
        ("volume_bytes", pyarrow.int64()),
        ("shape", pyarrow.list_(pyarrow.int32(), 3)),
        ("spacing_mm", pyarrow.list_(pyarrow.float64(), 3)),
        ("crop_offset", pyarrow.list_(pyarrow.int32(), 3)),
        ("targets", pyarrow.list_(TARGET_STRUCT)),
        ("dont_care", pyarrow.list_(ZONE_STRUCT)),
        ("n_targets", pyarrow.int32()),
        ("n_dont_care", pyarrow.int32()),
        ("n_calcified_foci", pyarrow.int32()),
        ("n_calcified_by_density", pyarrow.int32()),
        ("det_pass", pyarrow.bool_()),
        *[(f"det_rank_{f}", pyarrow.int32()) for f in detectors.FAMILIES],
        ("lung_share", pyarrow.float64()),
        ("lung_hu_p999", pyarrow.float64()),
        ("patient_id", pyarrow.string()),
        ("series_uid", pyarrow.string()),
        ("study_uid", pyarrow.string()),
        ("slice_thickness_mm", pyarrow.float64()),
        ("manufacturer", pyarrow.string()),
        ("kernel", pyarrow.string()),
        ("read_file", pyarrow.string()),
        ("readers", pyarrow.list_(pyarrow.string())),
        ("idc_series_uuid", pyarrow.string()),
        ("licence", pyarrow.string()),
    ]
)
GOLD_PROTOCOL = {
    "NLST501": "four independent blinded reads, no consensus or unblinded phase",
    "LIDC-IDRI": "four blinded reads followed by an unblinded review of the other readers' marks (final reads used)",
}


def task_row(record: dict, plan: Plan, idc: dict) -> dict:
    scan, geo = plan.scan, plan.geo
    return {
        "task_id": record["task_id"],
        "source_id": record["source_id"],
        "group_id": f"{scan.source}/{scan.patient}",
        "case_id": record["source_id"],
        "source_name": scan.source,
        "gold_protocol": GOLD_PROTOCOL[scan.source],
        "question": question(record),
        "answer": answer(record),
        "volume_file": f"volumes/{record['task_id']}.npz",
        "volume_sha256": record["volume_sha256"],
        "hu_sha256": record["hu_sha256"],
        "volume_bytes": record["volume_bytes"],
        "shape": record["shape"],
        "spacing_mm": record["spacing_mm"],
        "crop_offset": record["offset"],
        "targets": [
            {"centre_zyx": t["centre"], **{k: t[k] for k in TARGET_STRUCT.names if k != "centre_zyx"}}
            for t in record["targets"]
        ],
        "dont_care": [
            {"centre_zyx": z["centre"], **{k: z[k] for k in ZONE_STRUCT.names if k != "centre_zyx"}}
            for z in record["zones"]
        ],  # fmt: skip
        "n_targets": len(record["targets"]),
        "n_dont_care": len(record["zones"]),
        "n_calcified_foci": record["n_foci"],
        "n_calcified_by_density": len(record["calcified_by_density"]),
        "det_pass": record["det_pass"],
        **{f"det_rank_{f}": record["det_rank"][f] for f in detectors.FAMILIES},
        "lung_share": record["lung_share"],
        "lung_hu_p999": record["lung_hu_p999"],
        "patient_id": scan.patient,
        "series_uid": scan.series,
        "study_uid": geo.study,
        "slice_thickness_mm": geo.thickness,
        "manufacturer": geo.manufacturer,
        "kernel": geo.kernel,
        "read_file": scan.provenance,
        "readers": scan.readers,
        "idc_series_uuid": idc[scan.series]["crdc_series_uuid"],
        "licence": "CC BY 4.0" if scan.source == "NLST501" else "CC BY 3.0",
    }


def write_dataset(work: Path, out: Path, rows: list[dict]) -> dict[str, dict[str, list[dict]]]:
    """Both configs as one parquet file per split, ranked by salted hash, with hard links to the volumes."""
    if out.exists():
        shutil.rmtree(out)
    for config in CONFIGS:
        (out / config).mkdir(parents=True)
    (out / "volumes").mkdir()
    written = {config: {split: [] for split in SPLITS} for config in CONFIGS}
    for split in SPLITS:
        ordered = hashed_order([r["task_id"] for r in rows if r["split"] == split], "rank")
        by_id = {r["task_id"]: r for r in rows}
        for config in CONFIGS:
            chosen = [by_id[t] for t in ordered if config == "tasks" or not by_id[t]["det_pass"]]
            table = [{k: v for k, v in r.items() if k != "split"} | {"rank": i} for i, r in enumerate(chosen)]
            path = out / config / f"{split}-00000-of-00001.parquet"
            pyarrow.parquet.write_table(pyarrow.Table.from_pylist(table, schema=SCHEMA), path)
            written[config][split] = table
    for row in rows:
        os.link(work / "volumes" / f"{row['task_id']}.npz", out / row["volume_file"])
    return written


def describe(rows: list[dict]) -> dict:
    if not rows:
        return {"tasks": 0}
    targets = [t for r in rows for t in r["targets"]]
    return {
        "tasks": len(rows),
        "patients": len({r["group_id"] for r in rows}),
        "by_source": dict(sorted(Counter(r["source_name"] for r in rows).items())),
        "targets": len(targets),
        "targets_per_task": dict(sorted(Counter(r["n_targets"] for r in rows).items())),
        "target_diameter_mm_median": round(statistics.median(t["diameter_mm"] for t in targets), 2),
        "dont_care_median": statistics.median(r["n_dont_care"] for r in rows),
        "det_pass_share": round(statistics.fmean(r["det_pass"] for r in rows), 4),
        "volume_mb_mean": round(statistics.fmean(r["volume_bytes"] for r in rows) / 1e6, 1),
        "volume_mb_max": round(max(r["volume_bytes"] for r in rows) / 1e6, 1),
    }


def settings() -> dict:
    return {
        "salt": SALT,
        "shares": SHARES,
        "readers": READERS,
        "diameter_mm": [MIN_DIAMETER_MM, MAX_DIAMETER_MM],
        "radius": {"min_mm": MIN_RADIUS_MM, "factor": RADIUS_FACTOR},
        "link": {"min_mm": LINK_MIN_MM, "factor": LINK_FACTOR},
        "max_spacing_mm": MAX_SPACING_MM,
        "spacing_tolerance_mm": SPACING_TOLERANCE_MM,
        "calcified_hu": CALCIFIED_HU,
        "focus_min_diameter_mm": FOCUS_MIN_DIAMETER_MM,
        "crop_margin_mm": CROP_MARGIN_MM,
        "hu_range": list(HU_RANGE),
        "max_points": MAX_POINTS,
        "detector": {
            "families": list(detectors.FAMILIES),
            "k": list(detectors.K_VALUES),
            "sigmas_mm": list(detectors.SIGMAS_MM),
            "suppress_mm": detectors.SUPPRESS_MM,
        },  # fmt: skip
        "question": QUESTION,
    }


# --------------------------------------------------------------------------------------
# Plan
# --------------------------------------------------------------------------------------
def make_plan(work: Path, counts: Counter) -> tuple[dict, list[Plan], dict[str, str], dict]:
    sources = source_files(work)
    idc = sources["idc"]
    scans_n, excluded_n = nlst_scans(sources["nlst"], counts)
    scans_l, excluded_l = lidc_scans(sources["lidc_zip"], idc, counts)
    excluded = excluded_n | excluded_l
    for scan in scans_n + scans_l:
        if scan.series in excluded:
            counts[f"{scan.source}_excluded_{excluded[scan.series]}"] += 1
    todo = [s for s in scans_n + scans_l if s.series not in excluded]
    missing = [s for s in todo if s.series not in idc]
    for scan in missing:
        excluded[scan.series] = "not_in_idc"
        counts[f"{scan.source}_excluded_not_in_idc"] += 1
    todo = [s for s in todo if s.series in idc]
    plans = []
    with ThreadPoolExecutor(FETCH_WORKERS) as pool, ThreadPoolExecutor(SERIES_WORKERS) as outer:

        def headers_of(scan: Scan) -> tuple[list[dict], str]:
            headers = series_headers(work, scan.series, idc[scan.series]["crdc_series_uuid"], pool)
            return headers, series_contrast(work, scan.series, headers) if headers else ""

        for n, (scan, (headers, agent)) in enumerate(zip(todo, outer.map(headers_of, todo))):
            geo, reason = geometry(headers, scan.series)
            if geo is not None and iv_contrast(agent):
                geo, reason = None, "contrast_agent_in_dicom"
            if n % 100 == 0:
                print(f"headers {n}/{len(todo)}", flush=True)
            if geo is None:
                excluded[scan.series] = reason
                counts[f"{scan.source}_excluded_{reason}"] += 1
                continue
            plan = plan_scan(scan, geo, counts)
            if plan is None:
                excluded[scan.series] = "marks"
                continue
            if not plan.candidates:
                excluded[scan.series] = "no_4of4_noncalcified_4_30mm_nodule"
                counts[f"{scan.source}_excluded_no_target"] += 1
                continue
            plans.append(plan)
    for source in SOURCES:
        mine = [p for p in plans if p.scan.source == source]
        splits = assign_splits([p.scan.patient for p in mine], source)
        for plan in mine:
            plan.split = splits[plan.scan.patient]
    return sources, plans, excluded, idc


def plan_summary(plans: list[Plan], counts: Counter) -> dict:
    table = {}
    for source in SOURCES:
        for split in SPLITS + ("all",):
            mine = [p for p in plans if p.scan.source == source and split in ("all", p.split)]
            table[f"{source}/{split}"] = {
                "scans": len(mine),
                "patients": len({p.scan.patient for p in mine}),
                "target_candidates": sum(len(p.candidates) for p in mine),
            }
    for split in SPLITS + ("all",):
        mine = [p for p in plans if split in ("all", p.split)]
        table[f"all/{split}"] = {
            "scans": len(mine),
            "patients": len({(p.scan.source, p.scan.patient) for p in mine}),
            "target_candidates": sum(len(p.candidates) for p in mine),
        }
    return {"counts": dict(sorted(counts.items())), "plan": table}


def run(args) -> int:
    work = Path(args.work_dir).expanduser()
    work.mkdir(parents=True, exist_ok=True)
    counts: Counter = Counter()
    sources, plans, excluded, idc = make_plan(work, counts)
    summary = plan_summary(plans, counts)
    summary["sizes_mb"] = {
        source: round(sum(idc[p.scan.series]["series_size_MB"] for p in plans if p.scan.source == source))
        for source in SOURCES
    }
    summary["excluded"] = dict(sorted(excluded.items()))
    summary["settings"] = settings()
    (work / "plan_report.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    print(json.dumps(summary["plan"], indent=1))
    if args.plan_only:
        return 0
    chosen = [p for p in plans if args.split in (None, p.split)]
    queues = []
    for source in SOURCES:
        mine = {p.scan.task_id: p for p in chosen if p.scan.source == source}
        queues.append([mine[t] for t in hashed_order(mine, "build")])
    records, built = [], []
    with ThreadPoolExecutor(8) as pool:
        for queue in queues:
            kept_here = 0
            for plan in queue:
                if args.limit and kept_here == args.limit:
                    break  # --limit N: the first N kept scans of each source in hashed order
                path = work / "scans" / f"{plan.scan.task_id}.json"
                if path.exists():
                    record = json.loads(path.read_text())
                else:
                    need = idc[plan.scan.series]["series_size_MB"] * 0.6 + args.min_free_mb  # the DICOM stays in memory
                    if disk_free_mb(work) < need:
                        print(f"stopping: {disk_free_mb(work):.0f} MB free, {need:.0f} MB needed for the next scan")
                        return 2
                    record = build_scan(work, plan, pool)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
                    print(f"{plan.scan.source} {plan.split} {record['task_id']} "
                          f"targets {len(record.get('targets', []))} excluded {record['excluded'] or '-'} "
                          f"{record.get('volume_bytes', 0) / 1e6:.1f} MB {record.get('seconds')} s", flush=True)  # fmt: skip
                records.append(record)
                built.append(plan)
                kept_here += not record["excluded"]
    chosen = built
    by_task = {p.scan.task_id: p for p in chosen}
    kept = [r for r in records if not r["excluded"]]
    for record in records:
        if record["excluded"]:
            counts[f"{record['source']}_built_excluded_{record['excluded']}"] += 1
    fold_points, guessed = fixed_point_guard(kept)
    for record in kept:
        if record["task_id"] in guessed:
            counts[f"{record['source']}_built_excluded_fixed_point"] += 1
    guessed_records = [r for r in kept if r["task_id"] in guessed]
    kept = [r for r in kept if r["task_id"] not in guessed]
    rows = [task_row(r, by_task[r["task_id"]], idc) | {"split": r["split"]} for r in kept]
    partial = bool(args.limit or args.split)
    out = Path(args.out).expanduser() if args.out else work / ("dataset-partial" if partial else "dataset")
    written = write_dataset(work, out, rows)
    configs = {
        config: {split: describe(written[config][split]) for split in SPLITS}
        | {"all": describe([r for s in SPLITS for r in written[config][s]])}
        for config in CONFIGS
    }
    report = {
        "partial": partial,
        "selection": {"split": args.split, "limit": args.limit},
        "settings": settings(),
        "sources": {
            "nlst501_tables": {name: NLST501.format(name) for name in NLST501_SHA256},
            "nlst501_sha256": NLST501_SHA256,
            "lidc_xml": LIDC_XML,
            "lidc_xml_sha256": LIDC_XML_SHA256,
            "idc_index_wheel": IDC_WHEEL,
            "idc_index_wheel_sha256": IDC_WHEEL_SHA256,
            "bucket": BUCKET,
        },
        "counts": dict(sorted(counts.items())),
        "plan": summary["plan"],
        "configs": configs,
        "built": sorted(r["task_id"] for r in records),
        "built_excluded": {r["task_id"]: r["excluded"] for r in records if r["excluded"]},
        "fixed_point": {
            "folds": FOLDS,
            "lattice_step": LATTICE_STEP,
            "points": {str(f): p for f, p in fold_points.items()},
            "dropped": {
                r["task_id"]: {k: r[k] for k in ("source", "patient", "shape", "spacing_mm")}
                | {"targets": [{"centre": t["centre"], "radius_mm": t["radius_mm"]} for t in r["targets"]]}
                for r in guessed_records
            },
        },
        "calcified_by_density": {r["task_id"]: r.get("calcified_by_density", []) for r in records},
        "splits": {
            split: sorted({f"{p.scan.source}/{p.scan.patient}" for p in plans if p.split == split}) for split in SPLITS
        },
        "volume_sha256": {r["task_id"]: r["volume_sha256"] for r in kept},
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pydicom": pydicom.__version__,
            "pyarrow": pyarrow.__version__,
        },
    }
    (out / "build_report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    (out / "README.md").write_text(dataset_card(report))
    print(json.dumps({c: {s: configs[c][s]["tasks"] for s in SPLITS} for c in CONFIGS}))
    return 0


def dataset_card(report: dict) -> str:
    import card

    return card.render(report)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="~/nodule-build", help="Cache and default output root.")
    parser.add_argument("--out", help="Dataset directory (default: <work-dir>/dataset, or dataset-partial).")
    parser.add_argument("--plan-only", action="store_true", help="Plan from reads and headers; fetch no volumes.")
    parser.add_argument("--split", choices=SPLITS, help="Build only this split.")
    parser.add_argument("--limit", type=int, help="Build only the first N scans of each source in hashed order.")
    parser.add_argument("--min-free-mb", type=float, default=400.0, help="Stop when less disk than this remains.")
    parser.add_argument("--card-only", action="store_true", help="Re-render the card of an existing build.")
    args = parser.parse_args()
    if args.card_only:
        work = Path(args.work_dir).expanduser()
        out = Path(args.out).expanduser() if args.out else work / "dataset"
        (out / "README.md").write_text(dataset_card(json.loads((out / "build_report.json").read_text())))
        return 0
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
