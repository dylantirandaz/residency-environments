# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "datasets>=4.0",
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
"""Build the ``autopet-lesion-points`` dataset from TCIA FDG-PET-CT-Lesions, defaced release (CC BY 4.0).

A task is one maximum-intensity projection (MIP) of a whole-body FDG PET scan of a patient with melanoma, lung cancer
or lymphoma. The answer lists the centre of every lesion target: the lesions a physician segmented, projected onto the
image, where lesions that overlap, touch or lie within 6.5 mm of each other in the projection form one target (the
prompt says "within about 6 mm" and gives the pixel size). Validation and test hold one front view
(coronal MIP) per study; training adds MIPs viewed from 30, 60, 90, 120 and 150 degrees around the body axis.

Inputs: the NBIA series list (its PT and SEG part pinned), the clinical CSV (pinned), and one PET series and one SEG
series per study from TCIA's public NBIA API. No login is needed.

    uv run generators/autopet-lesion-points/build_dataset.py --work-dir ~/autopet-build

Downloads go to ``<work-dir>/downloads``. SEG zips are kept; each PET zip is reduced to its projections (``cache/``)
and deleted, so the build needs about 1.5 GB of disk at peak, an interrupted build resumes, and a rebuild from the
cache needs no network. The dataset goes to ``<work-dir>/dataset`` (or ``--out``). ``--fetch-only`` stops after the
downloads, ``--patients N`` builds a small partial dataset from N patients per split, ``--baselines FILE`` puts the table
written by ``scripts/autopet-lesion-points/baselines.py`` into the card, and ``--card-only`` re-renders the card.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
import multiprocessing
import platform
import shutil
import statistics
import sys
import time
import urllib.error
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from itertools import combinations
from pathlib import Path

import blind
import card
import datasets
import detectors
import numpy as np
import PIL
import pyarrow
import pyarrow.parquet
import pydicom
import scipy
from PIL import Image
from scipy import ndimage
from scipy.spatial import ConvexHull, cKDTree

NBIA = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
SERIES_LIST = f"{NBIA}/getSeries?Collection=FDG-PET-CT-Lesions"
SERIES_SHA256 = "997f40a9dd341a2f3dc6de9f5fd1953db4bcff27fb835373dcd45b582e8dded7"
"""SHA-256 of the sorted ``<SeriesInstanceUID> <StudyInstanceUID> <PatientID> <Modality>`` lines of the 2,028 PT and SEG
series in the NBIA series list. The list also carries timestamps that change over time, so only this part is pinned."""
CLINICAL_CSV = "https://www.cancerimagingarchive.net/wp-content/uploads/Clinical-Metadata-FDG-PET_CT-Lesions.csv"
CLINICAL_SHA256 = "0c25094925c1cc0596b9449cc2fe66968eaf766e548b8e18707b667a2c3b38cc"
SERIES_ZIP = f"{NBIA}/getImage?SeriesInstanceUID="
COLLECTION_DOI = "10.7937/gkr0-xv29"
USER_AGENT = "autopet-lesion-points-build/1.0"
FETCH_WORKERS = 4
WORKERS = 2
SPAWN = multiprocessing.get_context("spawn")
"""Workers start fresh: the build also runs download threads, and forking a threaded process is unsafe."""

GRID = 400
"""Every PET series is a 400 x 400 matrix (2.036 mm pixels) with 3 mm slices; the build checks this per study."""
ANGLES = (0, 30, 60, 90, 120, 150)
"""Viewing directions around the body axis, in degrees from the front toward the patient's left (90 = left side)."""
EVAL_ANGLE = 0
HEIGHT = 960
"""Every task image is 960 pixels high; the pixel size (isotropic) is the scan length divided by 960."""
SUV_WINDOW = detectors.SUV_WINDOW
JPEG_QUALITY = 95
MAX_TARGETS = 8
MERGE_MM = 6.5
"""Projected lesion masks closer than this (pixel centre to pixel centre) form one target: at most one empty pixel
lies between them, closer than the PET resolution, so the image shows one blob."""
DEPTH_GAP_MM = 20.0
"""A target made of several lesions is ambiguous when their depth ranges along the viewing direction leave a gap
wider than this: separate lesions at clearly different depths that happen to overlap in the image."""
BLANK_MARGIN_MM = 20.0
"""A study is dropped when any lesion voxel lies within this distance of the defacing blank."""
BLANK_MIN_PX = 2000
"""A defacing blank covers at least this many in-plane pixels (8,300 mm^2)."""
BLANK_MIN_SLICES = 10
"""Columns of the blank share a zero run of at least this many slices (30 mm); prisms span 40 slices or more."""
BLANK_SOLIDITY = 0.95
"""The blank's area of equal leading-zero counts fills at least this share of its convex hull (a disk fills 1.0)."""
RING_MM = (5.0, 15.0)
"""The background of a target is the median display SUV in a ring this far outside its mask."""
RING_EXCLUDE_MM = 5.0
"""Ring pixels this close to any lesion mask are left out of the background."""
VISIBILITY_SMOOTH_MM = 2.0
"""Visibility is measured on the MIP smoothed by a Gaussian of this sigma (about one PET pixel), so a single hot voxel
counts only as much as a spot of noise speckle of the same height would."""
MIN_CONTRAST_SUV = 1.0
"""A target is visible when its hottest smoothed display SUV exceeds the ring background by this much (32 grey
levels) ..."""
MIN_RATIO = 1.3
"""... and by this factor. Display SUV is clipped at the window, so a lesion inside saturated uptake fails."""
SALT = "autopet-lesion-points-v1"
SHARES = {"test": 0.2, "validation": 0.1}
SPLITS = ("train", "validation", "test")
CONFIGS = ("tasks", "hard")
FOLDS = 5
"""Cross-fitting folds (by patient) for the blind fixed point sets of the guessable-case filter."""
SHARD_BYTES = 500 * 1024**2

SCORING_PATH = (
    Path(__file__).resolve().parents[2] / "environments/autopet-lesion-points/autopet_lesion_points/scoring.py"
)
_spec = importlib.util.spec_from_file_location("autopet_scoring", SCORING_PATH)
scoring = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = scoring
_spec.loader.exec_module(scoring)

QUESTION = (
    "This is a maximum-intensity projection of a whole-body FDG PET scan of a patient with melanoma, lung cancer or "
    "lymphoma, viewed {view}; darker means more FDG uptake, and image content above the base of the neck may be "
    "blanked out for privacy. Mark the centre of every malignant FDG-avid lesion; lesions that overlap, touch or lie "
    "within about 6 mm of each other in the image count as one (one image pixel is {mm} mm). End your reply with a "
    "line of the form Answer: [[x, y], ...] with one [x, y] per lesion, where x and y run from 0 to 1000 across the "
    "image width and height (0, 0 is the top-left corner)."
)
VIEWS = {0: "from the front"} | {
    a: f"from a direction turned {a} degrees from the front toward the patient's left (90 degrees is a left side view)"
    for a in ANGLES[1:]
}


def question(angle: int, mm_per_px: float) -> str:
    """The prompt of one task; the pixel size is stated so that the merge distance can be read off the image."""
    return QUESTION.format(view=VIEWS[angle], mm=f"{mm_per_px:.2f}")


# --------------------------------------------------------------------------------------
# Downloads
# --------------------------------------------------------------------------------------
def http_get(url: str, attempts: int = 8) -> bytes:
    """GET with exponential backoff; NBIA resets connections now and then at 4 parallel requests."""
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=600) as response:
                return response.read()
        except (urllib.error.URLError, OSError) as error:
            if attempt == attempts - 1:
                raise
            print(f"retry {attempt + 1} for {url[-40:]}: {error!r}", flush=True)
            time.sleep(min(2 ** (attempt + 1), 60))
    raise AssertionError("unreachable")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class Study:
    study_uid: str
    patient_id: str
    diagnosis: str
    age: str
    sex: str
    pet_uid: str
    seg_uid: str
    pet_images: int


def source_files(work: Path) -> tuple[list[Study], dict]:
    """The lesion-positive studies of the pinned series list and clinical CSV, and the checksums."""
    root = work / "downloads" / "meta"
    root.mkdir(parents=True, exist_ok=True)
    listing, clinical = root / "series.json", root / "Clinical-Metadata-FDG-PET_CT-Lesions.csv"
    if not listing.exists():
        listing.write_bytes(http_get(SERIES_LIST))
    if not clinical.exists():
        clinical.write_bytes(http_get(CLINICAL_CSV))
    if sha256(clinical.read_bytes()) != CLINICAL_SHA256:
        raise SystemExit(f"{clinical} does not match the pinned SHA-256 {CLINICAL_SHA256}")
    series = [s for s in json.loads(listing.read_text()) if s["Modality"] in ("PT", "SEG")]
    table = "".join(
        sorted(f"{s['SeriesInstanceUID']} {s['StudyInstanceUID']} {s['PatientID']} {s['Modality']}\n" for s in series)
    )
    if sha256(table.encode()) != SERIES_SHA256:
        raise SystemExit(f"the PT and SEG series in {listing} differ from the pinned table; delete it to fetch again")
    by_study: dict[str, dict[str, dict]] = defaultdict(dict)
    for s in series:
        assert s["Modality"] not in by_study[s["StudyInstanceUID"]], s["StudyInstanceUID"]
        by_study[s["StudyInstanceUID"]][s["Modality"]] = s
    rows = {}
    with clinical.open(newline="") as handle:
        for row in csv.DictReader(handle):
            rows[row["Study UID"]] = row
    studies = []
    for study_uid, parts in sorted(by_study.items()):
        row = rows[study_uid]
        if row["diagnosis"] == "NEGATIVE":
            continue
        pet, seg = parts["PT"], parts["SEG"]
        assert pet["PatientID"] == seg["PatientID"] == row["Subject ID"], study_uid
        studies.append(
            Study(
                study_uid=study_uid,
                patient_id=pet["PatientID"],
                diagnosis=row["diagnosis"],
                age=row["age"],
                sex=row["sex"],
                pet_uid=pet["SeriesInstanceUID"],
                seg_uid=seg["SeriesInstanceUID"],
                pet_images=int(pet["ImageCount"]),
            )
        )
    sums = {"series_sha256": SERIES_SHA256, "clinical_csv_sha256": CLINICAL_SHA256}
    return studies, sums | {"series_list_sha256": sha256(listing.read_bytes())}


def seg_path(work: Path, study: Study) -> Path:
    return work / "downloads" / "seg" / f"{study.seg_uid}.zip"


def pet_zip_path(work: Path, study: Study) -> Path:
    return work / "downloads" / "pet" / f"{study.pet_uid}.zip"


def cache_path(work: Path, study: Study) -> Path:
    return work / "cache" / f"{study.study_uid}.npz"


def fetch(url: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        data = http_get(url)
        if not zipfile.is_zipfile(io.BytesIO(data)):
            raise RuntimeError(f"{url} did not return a zip")
        partial = path.with_suffix(".part")
        partial.write_bytes(data)
        partial.replace(path)
    return path


# --------------------------------------------------------------------------------------
# DICOM: lesion masks and PET volumes on one patient-aligned grid
# --------------------------------------------------------------------------------------
# Both are put on the grid [slice from the head down, row along +y (posterior), column along +x (patient left)].
def dicom_set_sha256(path: Path) -> tuple[str, int]:
    """Pin of a series zip that survives re-downloads: SHA-256 over the sorted SHA-256 values of its ``.dcm`` files,
    one hex value per line, and the number of files. NBIA stamps every zip entry with the download time, so the SHA-256
    of the zip itself changes from one download to the next while the DICOM bytes stay the same."""
    with zipfile.ZipFile(path) as archive:
        digests = sorted(sha256(archive.read(n)) for n in archive.namelist() if n.endswith(".dcm"))
    return sha256("".join(f"{d}\n" for d in digests).encode()), len(digests)


def dicom_files(path: Path) -> list[pydicom.Dataset]:
    with zipfile.ZipFile(path) as archive:
        return [pydicom.dcmread(io.BytesIO(archive.read(n))) for n in sorted(archive.namelist()) if n.endswith(".dcm")]


def axis_signs(orientation) -> tuple[int, int]:
    """The x sign of the row direction and the y sign of the column direction of an axial, axis-aligned plane."""
    rx, ry, rz, cx, cy, cz = (round(float(v), 4) for v in orientation)
    if (abs(rx), ry, rz, cx, abs(cy), cz) != (1, 0, 0, 0, 1, 0):
        raise ValueError(f"not an axis-aligned axial plane: {list(orientation)}")
    return int(rx), int(cy)


@dataclass
class Seg:
    frames: dict[float, np.ndarray]
    """z (mm) -> boolean mask on the patient-aligned in-plane grid, all segments merged."""
    origin: tuple[float, float]
    """Patient (x, y) of the centre of grid pixel (row 0, column 0)."""
    spacing: tuple[float, float]
    """(row, column) spacing in mm."""
    slice_mm: float


def read_seg(path: Path) -> Seg:
    (ds,) = dicom_files(path)
    if ds.SegmentationType != "BINARY":
        raise ValueError(f"{path.name}: {ds.SegmentationType} segmentation")
    shared = ds.SharedFunctionalGroupsSequence[0]
    measures = shared.PixelMeasuresSequence[0]
    dy, dx = (float(v) for v in measures.PixelSpacing)
    sx, sy = axis_signs(shared.PlaneOrientationSequence[0].ImageOrientationPatient)
    pixels = ds.pixel_array.reshape(-1, ds.Rows, ds.Columns) > 0
    frames: dict[float, np.ndarray] = {}
    origins = set()
    for k, group in enumerate(ds.PerFrameFunctionalGroupsSequence):
        x0, y0, z = (float(v) for v in group.PlanePositionSequence[0].ImagePositionPatient)
        mask = pixels[k][:, ::sx][::sy]
        origins.add(
            (
                round(x0 if sx > 0 else x0 - (ds.Columns - 1) * dx, 3),
                round(y0 if sy > 0 else y0 - (ds.Rows - 1) * dy, 3),
            )
        )
        z = round(z, 3)
        frames[z] = frames[z] | mask if z in frames else mask
    (origin,) = origins
    return Seg(frames, origin, (dy, dx), float(measures.SpacingBetweenSlices))


def seg_volume(seg: Seg, z_positions: list[float]) -> np.ndarray:
    """The lesion mask on the slices ``z_positions`` (head first)."""
    index = {round(z, 3): i for i, z in enumerate(z_positions)}
    volume = np.zeros((len(z_positions), GRID, GRID), bool)
    for z, mask in seg.frames.items():
        volume[index[z]] |= mask
    return volume


def seg_grid(seg: Seg) -> list[float]:
    """The slice positions of the SEG frames as a uniform grid, head first (the PET grid when the frames cover it)."""
    top, bottom = max(seg.frames), min(seg.frames)
    count = round((top - bottom) / seg.slice_mm) + 1
    return [round(top - i * seg.slice_mm, 3) for i in range(count)]


def acquisition_seconds(time_text: str) -> float:
    t = datetime.strptime(str(time_text).split(".")[0].zfill(6), "%H%M%S")
    return timedelta(hours=t.hour, minutes=t.minute, seconds=t.second).total_seconds() + float(
        "0." + str(time_text).split(".")[1] if "." in str(time_text) else 0
    )


def suv_factor(ds: pydicom.Dataset) -> tuple[float, dict]:
    """Bq/ml -> body-weight SUV: weight / (injected dose decayed to the series start), the DICOM ``START`` convention."""
    if ds.Units != "BQML" or ds.DecayCorrection != "START":
        raise ValueError(f"unsupported PET units {ds.Units} / decay correction {ds.DecayCorrection}")
    drug = ds.RadiopharmaceuticalInformationSequence[0]
    elapsed = acquisition_seconds(ds.SeriesTime) - acquisition_seconds(drug.RadiopharmaceuticalStartTime)
    if not 0 < elapsed < 6 * 3600:
        raise ValueError(f"injection to scan time {elapsed} s")
    dose = float(drug.RadionuclideTotalDose) * 0.5 ** (elapsed / float(drug.RadionuclideHalfLife))
    weight = float(ds.PatientWeight)
    facts = {
        "weight_kg": weight,
        "injected_mbq": float(drug.RadionuclideTotalDose) / 1e6,
        "uptake_s": elapsed,
        "half_life_s": float(drug.RadionuclideHalfLife),
        "dicom_sex": str(ds.get("PatientSex", "")),
        "dicom_age": str(ds.get("PatientAge", "")),
        "manufacturer": str(ds.Manufacturer),
        "model": str(ds.get("ManufacturerModelName", "")),
    }
    return weight * 1000.0 / dose, facts


def fill_hull(region: np.ndarray) -> np.ndarray:
    """The pixels inside the convex hull of a boolean in-plane region."""
    hull = ConvexHull(np.argwhere(region).astype(float))
    grid = np.stack(np.mgrid[0:GRID, 0:GRID], -1).reshape(-1, 2).astype(float)
    return np.all(grid @ hull.equations[:, :2].T + hull.equations[:, 2] <= 1e-9, axis=1).reshape(GRID, GRID)


def compact_plateau(level: np.ndarray, valid: np.ndarray) -> tuple[int, np.ndarray, np.ndarray] | None:
    """The value of ``level`` whose largest connected area (within ``valid``) is the largest compact one: at least
    ``BLANK_MIN_PX`` pixels filling at least ``BLANK_SOLIDITY`` of its convex hull. Returns (value, piece, hull)."""
    values, counts = np.unique(level[valid], return_counts=True)
    found = None
    for value in values[counts >= BLANK_MIN_PX]:
        labels, count = ndimage.label((level == value) & valid)
        sizes = ndimage.sum_labels(np.ones_like(labels), labels, range(1, count + 1))
        piece = labels == 1 + int(np.argmax(sizes))
        if piece.sum() < max(BLANK_MIN_PX, found[1].sum() if found else 0):
            continue
        inside = fill_hull(piece)
        if piece.sum() >= BLANK_SOLIDITY * inside.sum():
            found = (int(value), piece, inside)
    return found


def find_blank(stored: np.ndarray) -> tuple[int, int, np.ndarray]:
    """The defacing blank: ``(start, stop, cross_section)``, the prism of slices ``start .. stop - 1`` times the in-plane
    boolean ``cross_section``; ``(0, 0, all False)`` when the scan has none.

    TCIA's defacing sets a prism over the head and neck to exactly 0. Air is also 0 in large patches, but noisy, while
    the columns through the prism share one zero run that ends at the prism's lower face. The prism is found as a
    compact area (``compact_plateau``) of equal run ends: first of the leading zero runs (the prism reaches the top
    slice), and otherwise of each column's longest zero run (raised arms show above the prism); then it starts at the
    first slice from which every column of that area is zero. The cross-section is the area's convex hull, which also
    takes in columns where air, not tissue, lies below the prism."""
    zero = stored == 0
    slices = stored.shape[0]
    nonzero_any = (~zero).any(0)
    leading = np.where(nonzero_any, (~zero).argmax(0), slices)
    found = compact_plateau(leading, (leading >= BLANK_MIN_SLICES) & (leading < slices))
    if found is not None and not (~zero[: found[0]][:, found[2]]).any():
        return 0, found[0], found[2]
    run, longest, end = (np.zeros(stored.shape[1:], np.int32) for _ in range(3))
    for k in range(slices):
        run = np.where(zero[k], run + 1, 0)
        longer = run > longest
        longest, end = np.where(longer, run, longest), np.where(longer, k + 1, end)
    found = compact_plateau(end, (longest >= BLANK_MIN_SLICES) & (end < slices))
    if found is None:
        return 0, 0, np.zeros((GRID, GRID), bool)
    stop, piece, inside = found
    start = int((end - longest)[piece].max())
    if (~zero[start:stop][:, inside]).any():
        raise ValueError(f"blank prism over slices {start}-{stop} is not all zero")
    return start, stop, inside


def sampling_grid(angle: int) -> tuple[np.ndarray, np.ndarray]:
    """In-plane (row, column) coordinates sampled for a projection at ``angle``, indexed ``[column j, depth d]``.

    Image column j runs along e_u = (cos a, sin a) in (x, y) and depth d along e_d = (-sin a, cos a), both about the grid
    centre, so angle 0 is the front view (columns along +x, depth from front to back)."""
    radians = math.radians(angle)
    cos, sin = round(math.cos(radians), 12), round(math.sin(radians), 12)
    centre = (GRID - 1) / 2
    j, d = np.meshgrid(np.arange(GRID) - centre, np.arange(GRID) - centre, indexing="ij")
    return centre + j * sin + d * cos, centre + j * cos - d * sin


def projections(suv: np.ndarray) -> np.ndarray:
    """MIPs at every angle in ``ANGLES``: float32 ``(angles, slices, GRID)``, linear interpolation inside the grid."""
    out = np.zeros((len(ANGLES), suv.shape[0], GRID), np.float32)
    for a, angle in enumerate(ANGLES):
        rows, cols = sampling_grid(angle)
        for k in range(suv.shape[0]):
            sampled = ndimage.map_coordinates(suv[k], [rows, cols], order=1, mode="constant", cval=0.0, prefilter=False)
            out[a, k] = sampled.max(axis=1)
    return out


def cache_pet(job: tuple[str, str]) -> dict:
    """Read one PET zip, write its SUV projections and defacing blank to the cache, delete the zip; header facts."""
    zip_name, out_name = job
    zip_file, out = Path(zip_name), Path(out_name)
    raw = zip_file.read_bytes()
    dicom_sha, dicom_count = dicom_set_sha256(zip_file)
    slices = sorted(dicom_files(zip_file), key=lambda ds: -float(ds.ImagePositionPatient[2]))
    first = slices[0]
    factor, facts = suv_factor(first)
    dy, dx = (float(v) for v in first.PixelSpacing)
    if axis_signs(first.ImageOrientationPatient) != (1, 1) or (first.Rows, first.Columns) != (GRID, GRID):
        raise ValueError(f"{zip_file.name}: unexpected PET geometry")
    z = [round(float(ds.ImagePositionPatient[2]), 3) for ds in slices]
    steps = set(np.round(-np.diff(z), 3))
    if (
        len(steps) != 1
        or len({(float(ds.ImagePositionPatient[0]), float(ds.ImagePositionPatient[1])) for ds in slices}) != 1
    ):
        raise ValueError(f"{zip_file.name}: slices are not on one uniform grid")
    if any(float(ds.RescaleIntercept) != 0 for ds in slices):
        raise ValueError(f"{zip_file.name}: non-zero rescale intercept")
    stored = np.stack([ds.pixel_array for ds in slices])
    start, stop, cross = find_blank(stored)
    slopes = np.array([float(ds.RescaleSlope) for ds in slices], np.float64)
    suv = (stored.astype(np.float32) * (slopes * factor).astype(np.float32)[:, None, None]).astype(np.float32)
    mips = projections(suv)
    meta = facts | {
        "pet_zip_sha256": sha256(raw),
        "pet_zip_bytes": len(raw),
        "pet_dicom_sha256": dicom_sha,
        "pet_dicom_files": dicom_count,
        "suv_factor": factor,
        "slices": len(z),
        "slice_mm": float(next(iter(steps))),
        "spacing": [dy, dx],
        "origin": [round(float(first.ImagePositionPatient[0]), 3), round(float(first.ImagePositionPatient[1]), 3)],
        "blank_start": start,
        "blank_stop": stop,
        "blank_area_px": int(cross.sum()),
        "max_suv": float(suv.max()),
    }
    partial = out.with_name(out.stem + ".part.npz")
    np.savez_compressed(
        partial, mips=mips, z=np.array(z), blank=np.packbits(cross), meta=np.array(json.dumps(meta, sort_keys=True))
    )
    partial.replace(out)
    zip_file.unlink()
    return meta


@dataclass
class Cached:
    mips: np.ndarray
    z: list[float]
    blank_start: int
    blank_stop: int
    blank: np.ndarray
    meta: dict


def load_cache(path: Path) -> Cached:
    with np.load(path) as data:
        meta = json.loads(str(data["meta"]))
        blank = np.unpackbits(data["blank"])[: GRID * GRID].reshape(GRID, GRID).astype(bool)
        z = [float(v) for v in data["z"]]
        return Cached(data["mips"], z, meta["blank_start"], meta["blank_stop"], blank, meta)


# --------------------------------------------------------------------------------------
# Lesion targets on a projection
# --------------------------------------------------------------------------------------
@dataclass
class Target:
    mask: np.ndarray
    """Native projection grid (slices x GRID), boolean."""
    members: list[int]
    """3-D lesion component ids (1-based) that make up the target."""
    ambiguous: bool = False


def project_lesions(labels: np.ndarray, count: int, angle: int) -> np.ndarray:
    """Projection of each 3-D component at ``angle`` on the native grid: boolean ``(count, slices, GRID)``.

    Nearest-voxel sampling of the label volume along the same rays as the PET MIP."""
    rows, cols = sampling_grid(angle)
    r, c = np.rint(rows).astype(int), np.rint(cols).astype(int)
    valid = (r >= 0) & (r < GRID) & (c >= 0) & (c < GRID)
    r, c = np.clip(r, 0, GRID - 1), np.clip(c, 0, GRID - 1)
    out = np.zeros((count, labels.shape[0], GRID), bool)
    for k in np.nonzero(labels.reshape(labels.shape[0], -1).any(1))[0]:
        sampled = np.where(valid, labels[k][r, c], 0)
        for label in np.unique(sampled[sampled > 0]):
            out[label - 1, k] = (sampled == label).any(axis=1)
    return out


def depth_ranges(labels: np.ndarray, count: int, angle: int, spacing_mm: float) -> list[tuple[float, float]]:
    """Each component's extent (mm) along the viewing direction e_d = (-sin a, cos a)."""
    radians = math.radians(angle)
    centre = (GRID - 1) / 2
    ranges = []
    for found in ndimage.find_objects(labels, count):
        k, r, c = np.nonzero(labels[found] == len(ranges) + 1)
        r, c = r + found[1].start, c + found[2].start
        depth = (-(c - centre) * math.sin(radians) + (r - centre) * math.cos(radians)) * spacing_mm
        ranges.append((float(depth.min()), float(depth.max())))
    return ranges


def group_targets(projected: np.ndarray, slice_mm: float, column_mm: float) -> list[Target]:
    """Merge projected components that overlap, touch, or lie within ``MERGE_MM``, into targets."""
    union = projected.any(0)
    labels, count = ndimage.label(union, structure=np.ones((3, 3)))
    parent = list(range(count + 1))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for member in projected:  # a lesion seen in two pieces still makes one target
        found = np.unique(labels[member])
        for other in found[1:]:
            parent[root(int(other))] = root(int(found[0]))
    trees = {}
    for label in range(1, count + 1):
        points = np.argwhere(labels == label) * np.array([slice_mm, column_mm])
        trees[label] = cKDTree(points)
    for a, b in combinations(range(1, count + 1), 2):
        if root(a) != root(b) and trees[a].sparse_distance_matrix(trees[b], MERGE_MM).nnz:
            parent[root(b)] = root(a)
    groups: dict[int, list[int]] = defaultdict(list)
    for label in range(1, count + 1):
        groups[root(label)].append(label)
    targets = []
    for labels_in in groups.values():
        mask = np.isin(labels, labels_in)
        members = [i + 1 for i in range(len(projected)) if (projected[i] & mask).any()]
        targets.append(Target(mask, members))
    return sorted(targets, key=lambda t: tuple(np.argwhere(t.mask)[0]))


def is_ambiguous(members: list[int], ranges: list[tuple[float, float]]) -> bool:
    spans = sorted(ranges[m - 1] for m in members)
    end = spans[0][1]
    for start, stop in spans[1:]:
        if start - end > DEPTH_GAP_MM:
            return True
        end = max(end, stop)
    return False


def targets_at(labels: np.ndarray, count: int, angle: int, slice_mm: float, column_mm: float) -> list[Target]:
    targets = group_targets(project_lesions(labels, count, angle), slice_mm, column_mm)
    ranges = depth_ranges(labels, count, angle, column_mm)
    for t in targets:
        t.ambiguous = is_ambiguous(t.members, ranges)
    return targets


def label_lesions(mask: np.ndarray) -> tuple[np.ndarray, int]:
    return ndimage.label(mask, structure=np.ones((3, 3, 3)))


def prescreen(job: tuple[str, str]) -> dict:
    """Targets per angle from the SEG alone (no PET): which studies can give a task at all."""
    study_uid, path = job
    seg = read_seg(Path(path))
    grid = seg_grid(seg)
    labels, count = label_lesions(seg_volume(seg, grid))
    result = {"study_uid": study_uid, "components": count, "frames": len(seg.frames), "angles": {}}
    for angle in ANGLES:
        targets = targets_at(labels, count, angle, seg.slice_mm, seg.spacing[1]) if count else []
        result["angles"][str(angle)] = {"targets": len(targets), "ambiguous": any(t.ambiguous for t in targets)}
    return result


def usable(screen: dict, angle: int) -> bool:
    found = screen["angles"][str(angle)]
    return 1 <= found["targets"] <= MAX_TARGETS and not found["ambiguous"]


# --------------------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------------------
def hashed_order(items, purpose: str) -> list[str]:
    return sorted(items, key=lambda item: hashlib.sha256(f"{SALT}:{purpose}:{item}".encode()).hexdigest())


def assign_splits(patients: list[str]) -> dict[str, str]:
    """Seeded patient split: the first 20% in hashed order to test, the next 10% to validation, the rest to train."""
    order = hashed_order(sorted(set(patients)), "split")
    test, validation = round(SHARES["test"] * len(order)), round(SHARES["validation"] * len(order))
    return {p: "test" if i < test else "validation" if i < test + validation else "train" for i, p in enumerate(order)}


def assign_folds(patients: list[str]) -> dict[str, int]:
    return {p: i % FOLDS for i, p in enumerate(hashed_order(sorted(set(patients)), "fold"))}


def wanted_angles(split: str) -> tuple[int, ...]:
    return ANGLES if split == "train" else (EVAL_ANGLE,)


# --------------------------------------------------------------------------------------
# Candidates: quality rules, image and key per (study, angle)
# --------------------------------------------------------------------------------------
STEPS = ("targets_0", "targets_over_8", "ambiguous_merge", "near_blank", "overlaps_blank", "not_visible")
"""Quality rules in the order they are applied; a candidate is counted at the first rule it fails."""


def blank_distance(labels: np.ndarray, count: int, cached: "Cached", spacing, slice_mm) -> float:
    """The smallest distance (mm) from any lesion voxel to the blank prism (0 inside it); inf without a blank."""
    if cached.blank_stop == 0 or count == 0:
        return math.inf
    in_plane = ndimage.distance_transform_edt(~cached.blank, sampling=spacing)
    k, r, c = np.nonzero(labels)
    dz = np.maximum(np.maximum(k - (cached.blank_stop - 1), cached.blank_start - k), 0) * slice_mm
    return float(np.sqrt(dz**2 + in_plane[r, c] ** 2).min())


def blank_projection(cached: "Cached", angle: int) -> np.ndarray:
    rows, cols = sampling_grid(angle)
    r, c = np.rint(rows).astype(int), np.rint(cols).astype(int)
    valid = (r >= 0) & (r < GRID) & (c >= 0) & (c < GRID)
    covered = (np.where(valid, cached.blank[np.clip(r, 0, GRID - 1), np.clip(c, 0, GRID - 1)], False)).any(axis=1)
    out = np.zeros((len(cached.z), GRID), bool)
    out[cached.blank_start : cached.blank_stop] = covered
    return out


def visibility(mip: np.ndarray, targets: list[Target], slice_mm: float, column_mm: float) -> list[dict]:
    """Peak display SUV, ring background and contrast of each target on the smoothed native MIP."""
    sigma = (VISIBILITY_SMOOTH_MM / slice_mm, VISIBILITY_SMOOTH_MM / column_mm)
    display = np.minimum(ndimage.gaussian_filter(mip, sigma, mode="nearest"), SUV_WINDOW)
    everything = np.any([t.mask for t in targets], axis=0)
    near_any = ndimage.distance_transform_edt(~everything, sampling=(slice_mm, column_mm)) <= RING_EXCLUDE_MM
    out = []
    for t in targets:
        distance = ndimage.distance_transform_edt(~t.mask, sampling=(slice_mm, column_mm))
        ring = (distance > RING_MM[0]) & (distance <= RING_MM[1]) & ~near_any
        peak = float(display[t.mask].max())
        background = float(np.median(display[ring])) if ring.any() else SUV_WINDOW
        visible = peak - background >= MIN_CONTRAST_SUV and peak >= MIN_RATIO * background
        out.append(
            {
                "peak_suv": peak,
                "raw_peak_suv": float(mip[t.mask].max()),
                "background_suv": background,
                "visible": visible,
            }
        )
    return out


def image_geometry(slices: int, slice_mm: float, column_mm: float) -> tuple[float, int, int]:
    """(mm per image pixel, width, height): isotropic pixels, ``HEIGHT`` rows for the whole scan length."""
    mm = slices * slice_mm / HEIGHT
    return mm, round(GRID * column_mm / mm), HEIGHT


def render(mip: np.ndarray, slice_mm: float, column_mm: float) -> bytes:
    """Native MIP -> inverted greyscale JPEG (SUV 0 white, ``SUV_WINDOW`` and above black), linear resampling."""
    mm, width, height = image_geometry(mip.shape[0], slice_mm, column_mm)
    rows = (np.arange(height) + 0.5) * mm / slice_mm - 0.5
    cols = (np.arange(width) + 0.5) * mm / column_mm - 0.5
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    suv = ndimage.map_coordinates(mip, [rr, cc], order=1, mode="nearest", prefilter=False)
    grey = np.rint(255.0 * (1.0 - np.clip(suv / SUV_WINDOW, 0.0, 1.0))).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(grey, mode="L").save(buffer, format="JPEG", quality=JPEG_QUALITY)
    return buffer.getvalue()


def image_mask(mask: np.ndarray, slice_mm: float, column_mm: float) -> np.ndarray:
    """Native projection mask -> image pixels: each image pixel takes the native pixel holding its centre."""
    mm, width, height = image_geometry(mask.shape[0], slice_mm, column_mm)
    rows = np.minimum(((np.arange(height) + 0.5) * mm / slice_mm).astype(int), mask.shape[0] - 1)
    cols = np.minimum(((np.arange(width) + 0.5) * mm / column_mm).astype(int), mask.shape[1] - 1)
    return mask[rows][:, cols]


def runs_of(mask: np.ndarray) -> list[list[int]]:
    runs = []
    for row in np.nonzero(mask.any(1))[0]:
        padded = np.concatenate([[0], mask[row].astype(np.int8), [0]])
        edges = np.nonzero(np.diff(padded))[0]
        runs += [[int(row), int(a), int(b - 1)] for a, b in zip(edges[::2], edges[1::2])]
    return runs


def study_candidates(job: tuple[str, str, str, list[int]]) -> dict:
    """Apply the quality rules to every wanted angle of one study; render the images and keys of the survivors."""
    study_uid, seg_file, cache_file, angles = job
    cached = load_cache(Path(cache_file))
    meta = cached.meta
    seg = read_seg(Path(seg_file))
    slice_mm, (dy, dx) = meta["slice_mm"], meta["spacing"]
    if (
        list(seg.origin) != meta["origin"]
        or seg.spacing != (dy, dx)
        or abs(seg.slice_mm - slice_mm) > 1e-3
        or not set(seg.frames) <= {round(z, 3) for z in cached.z}
    ):
        raise ValueError(f"{study_uid}: SEG and PET grids differ")
    labels, count = label_lesions(seg_volume(seg, cached.z))
    near_blank = blank_distance(labels, count, cached, (dy, dx), slice_mm)
    result = {"study_uid": study_uid, "components": count, "blank_distance_mm": near_blank, "angles": {}}
    for angle in angles:
        targets = targets_at(labels, count, angle, slice_mm, dx) if count else []
        entry: dict = {"targets": len(targets)}
        result["angles"][str(angle)] = entry
        if not targets:
            entry["failed"] = "targets_0"
            continue
        if len(targets) > MAX_TARGETS:
            entry["failed"] = "targets_over_8"
            continue
        if any(t.ambiguous for t in targets):
            entry["failed"] = "ambiguous_merge"
            continue
        if near_blank <= BLANK_MARGIN_MM:
            entry["failed"] = "near_blank"
            continue
        shadow = blank_projection(cached, angle)
        if any((t.mask & shadow).any() for t in targets):
            entry["failed"] = "overlaps_blank"
            continue
        mip = cached.mips[ANGLES.index(angle)]
        seen = visibility(mip, targets, slice_mm, dx)
        entry["visibility"] = seen
        if not all(s["visible"] for s in seen):
            entry["failed"] = "not_visible"
            continue
        mm, width, height = image_geometry(len(cached.z), slice_mm, dx)
        lesions = []
        for t, s in zip(targets, seen):
            pixels = image_mask(t.mask, slice_mm, dx)
            rows, cols = np.nonzero(pixels)
            lesions.append(
                {
                    "centroid_px": [float(cols.mean() + 0.5), float(rows.mean() + 0.5)],
                    "runs": runs_of(pixels),
                    "members": len(t.members),
                    "area_mm2": float(t.mask.sum() * slice_mm * dx),
                    "peak_suv": s["raw_peak_suv"],
                    "background_suv": s["background_suv"],
                }
            )
        jpeg = render(mip, slice_mm, dx)
        entry.update({"jpeg": jpeg, "lesions": lesions, "width": width, "height": height, "mm_per_px": mm})
    return result


# --------------------------------------------------------------------------------------
# Blind fixed point sets (guessable-case filter)
# --------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------
# Tasks
# --------------------------------------------------------------------------------------
@dataclass
class Task:
    study: Study
    angle: int
    split: str
    entry: dict
    flags: dict = field(default_factory=dict)

    @property
    def source_id(self) -> str:
        return f"{self.study.study_uid}:{self.angle}"

    @property
    def task_id(self) -> str:
        return hashlib.sha1(f"{SALT}:{self.source_id}".encode()).hexdigest()[:12]

    @property
    def points(self) -> list[list[float]]:
        e = self.entry
        return [
            [round(x * detectors.CANVAS / e["width"], 1), round(y * detectors.CANVAS / e["height"], 1)]
            for x, y in (lesion["centroid_px"] for lesion in e["lesions"])
        ]


def score(task: Task, points: list[list[float]]) -> bool:
    if len(points) != len(task.entry["lesions"]):
        return False
    e = task.entry
    return (
        scoring.score_points([tuple(p) for p in points], e["lesions"], e["width"], e["height"], e["mm_per_px"]).reward
        == 1.0
    )


def guess_filter(tasks: list[Task], folds: dict[str, int], counts: Counter) -> tuple[list[Task], dict, list[dict]]:
    """Drop tasks that a blind fixed point set of their size passes: the best set or any of the five best, learned on
    the candidates of the other patient folds at the same angle."""
    hits = {
        t.source_id: blind.lattice_hits(
            t.entry["lesions"],
            t.entry["width"],
            t.entry["height"],
            t.entry["mm_per_px"],
            scoring.DILATE_MM,
            scoring.CENTROID_MM,
        )
        for t in tasks
    }
    centroids = {t.source_id: np.array(t.points, float) for t in tasks}
    learned: dict = {}
    removed: dict[str, list[str]] = defaultdict(list)
    for angle in ANGLES:
        for n in range(1, MAX_TARGETS + 1):
            pool = [t for t in tasks if t.angle == angle and len(t.entry["lesions"]) == n]
            for fold in range(FOLDS):
                train = [t for t in pool if folds[t.study.patient_id] != fold]
                test = [t for t in pool if folds[t.study.patient_id] == fold]
                if not train or not test:
                    continue
                matrix = np.stack([hits[t.source_id] for t in train], 1)
                sets = blind.fixed_sets(matrix, n, [centroids[t.source_id] for t in train])
                learned[f"{angle}:{n}:{fold}"] = [[blind.LATTICE[p].tolist() for p in s] for s in sets]
                held = np.stack([hits[t.source_id] for t in test], 1)
                for rank, chosen in enumerate(sets):
                    for t, ok in zip(test, blind.passes(held[chosen])):
                        if ok:
                            removed[t.source_id].append("best_fixed_set" if rank == 0 else f"fixed_set_{rank + 1}")
    excluded = []
    for t in tasks:
        reasons = removed.get(t.source_id, [])
        kind = "eval" if t.angle == EVAL_ANGLE else "extra_angle"
        if reasons:
            counts[f"guess_{kind}_removed"] += 1
            counts[
                f"guess_{kind}_removed_{'best_fixed_set' if 'best_fixed_set' in reasons else 'other_fixed_set'}"
            ] += 1
            excluded.append(
                {"source_id": t.source_id, "split": t.split, "n_lesions": len(t.entry["lesions"]), "reasons": reasons}
            )
    kept = [t for t in tasks if t.source_id not in removed]
    return kept, learned, excluded


def detector_flags(tasks: list[Task]) -> dict:
    """Learn the atlas per angle and each family's settings on the training tasks; set every task's flags."""
    outputs = {}
    false_peaks: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for t in tasks:
        plain = detectors.outputs(t.entry["jpeg"], t.entry["mm_per_px"], None)
        outputs[t.source_id] = plain
        if t.split == "train":
            for x, y, _ in detectors.peaks(
                detectors.smooth(detectors.suv_view(t.entry["jpeg"]), t.entry["mm_per_px"]), t.entry["mm_per_px"]
            ):
                px, py = x * t.entry["width"] / detectors.CANVAS, y * t.entry["height"] / detectors.CANVAS
                if not any(scoring.hits(px, py, lesion, t.entry["mm_per_px"]) for lesion in t.entry["lesions"]):
                    false_peaks[t.angle].append((x, y))
    atlases = {angle: detectors.learn_atlas(false_peaks[angle]) for angle in ANGLES}
    for t in tasks:
        outputs[t.source_id] = detectors.outputs(t.entry["jpeg"], t.entry["mm_per_px"], atlases[t.angle])
    passed = {
        t.source_id: {
            family: {name: score(t, points) for name, points in by_setting.items()}
            for family, by_setting in outputs[t.source_id].items()
        }
        for t in tasks
    }
    train = [t for t in tasks if t.split == "train"]
    chosen = {}
    for family in detectors.FAMILIES:
        table = {
            name: np.array([passed[t.source_id][family][name] for t in train]) for name in detectors.settings(family)
        }
        chosen[family] = detectors.choose(table)
    for t in tasks:
        flags = {}
        for family in detectors.FAMILIES:
            flags[f"det_top1_{family}"] = passed[t.source_id][family][chosen[family][0]]
            flags[f"det_top5_{family}"] = any(passed[t.source_id][family][name] for name in chosen[family])
        flags["det_top1_hit"] = any(flags[f"det_top1_{f}"] for f in detectors.FAMILIES)
        flags["det_top5_hit"] = any(flags[f"det_top5_{f}"] for f in detectors.FAMILIES)
        t.flags = flags
    return {"atlas": {str(a): detectors.atlas_to_rows(atlases[a]) for a in ANGLES}, "settings": chosen}


# --------------------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------------------
def task_row(task: Task) -> dict:
    """Every column of a task except ``rank``, which depends on the config."""
    s, e = task.study, task.entry
    points = task.points
    return {
        "task_id": task.task_id,
        "source_id": task.source_id,
        "group_id": s.patient_id,
        "case_id": s.study_uid,
        "question": question(task.angle, e["mm_per_px"]),
        "answer": json.dumps(points),
        "image": {"bytes": e["jpeg"], "path": None},
        "width": e["width"],
        "height": e["height"],
        "mm_per_px": e["mm_per_px"],
        "angle_deg": task.angle,
        "n_lesions": len(points),
        "points": points,
        "lesions": [
            {
                "centroid_px": lesion["centroid_px"],
                "runs": lesion["runs"],
                "members": lesion["members"],
                "area_mm2": lesion["area_mm2"],
                "peak_suv": lesion["peak_suv"],
                "background_suv": lesion["background_suv"],
            }
            for lesion in e["lesions"]
        ],
        **task.flags,
        "diagnosis": s.diagnosis,
        "age": s.age,
        "sex": s.sex,
        "patient_id": s.patient_id,
        "study_uid": s.study_uid,
        "pet_series_uid": s.pet_uid,
        "seg_series_uid": s.seg_uid,
        "pet_zip_sha256": e["pet_zip_sha256"],
        "seg_zip_sha256": e["seg_zip_sha256"],
        "pet_dicom_sha256": e["pet_dicom_sha256"],
        "seg_dicom_sha256": e["seg_dicom_sha256"],
        "slices": e["slices"],
        "suv_factor": e["suv_factor"],
    }


def features() -> datasets.Features:
    from datasets import Features, List, Value
    from datasets import Image as HFImage

    lesion = {
        "centroid_px": List(Value("float64"), length=2),
        "runs": List(List(Value("int32"), length=3)),
        "members": Value("int32"),
        "area_mm2": Value("float32"),
        "peak_suv": Value("float32"),
        "background_suv": Value("float32"),
    }
    flags = {f"det_top{k}_{f}": Value("bool") for f in detectors.FAMILIES for k in (1, 5)}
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
            "mm_per_px": Value("float64"),
            "angle_deg": Value("int32"),
            "n_lesions": Value("int32"),
            "points": List(List(Value("float64"), length=2)),
            "lesions": List(lesion),
            **flags,
            "det_top1_hit": Value("bool"),
            "det_top5_hit": Value("bool"),
            "diagnosis": Value("string"),
            "age": Value("string"),
            "sex": Value("string"),
            "patient_id": Value("string"),
            "study_uid": Value("string"),
            "pet_series_uid": Value("string"),
            "seg_series_uid": Value("string"),
            "pet_zip_sha256": Value("string"),
            "seg_zip_sha256": Value("string"),
            "pet_dicom_sha256": Value("string"),
            "seg_dicom_sha256": Value("string"),
            "slices": Value("int32"),
            "suv_factor": Value("float64"),
        }
    )


def write_split(folder: Path, split: str, rows: list[dict], schema: datasets.Features) -> None:
    size = sum(len(r["image"]["bytes"]) for r in rows)
    shards = max(1, math.ceil(size / SHARD_BYTES))
    bounds = [round(len(rows) * i / shards) for i in range(shards + 1)]
    for i in range(shards):
        chunk = [schema.encode_example(r) for r in rows[bounds[i] : bounds[i + 1]]]
        table = pyarrow.Table.from_pylist(chunk, schema=schema.arrow_schema)
        pyarrow.parquet.write_table(table, folder / f"{split}-{i:05d}-of-{shards:05d}.parquet")


def rank_order(tasks: list[Task]) -> list[Task]:
    return sorted(tasks, key=lambda t: hashlib.sha256(f"{SALT}:rank:{t.task_id}".encode()).hexdigest())


def blob_count(lesion: dict, width: int, height: int) -> int:
    """Number of 8-connected blobs in the image mask of one target (a merged target can show a gap of a few pixels)."""
    mask = np.zeros((height, width), bool)
    for row, first, last in lesion["runs"]:
        mask[row, first : last + 1] = True
    return int(ndimage.label(mask, structure=np.ones((3, 3), int))[1])


def describe(rows: list[dict]) -> dict:
    if not rows:
        return {"tasks": 0, "cases": 0, "groups": 0}
    split = [[blob_count(t, r["width"], r["height"]) for t in r["lesions"]] for r in rows]
    return {
        "targets": sum(len(b) for b in split),
        "multi_blob_targets": sum(n > 1 for b in split for n in b),
        "tasks_with_multi_blob_target": sum(any(n > 1 for n in b) for b in split),
        "tasks": len(rows),
        "cases": len({r["case_id"] for r in rows}),
        "groups": len({r["group_id"] for r in rows}),
        "tasks_per_case": round(len(rows) / len({r["case_id"] for r in rows}), 3),
        "angles": dict(sorted(Counter(r["angle_deg"] for r in rows).items())),
        "n_lesions": dict(sorted(Counter(r["n_lesions"] for r in rows).items())),
        "diagnosis": dict(sorted(Counter(r["diagnosis"] for r in rows).items())),
        "mm_per_px_median": round(statistics.median(r["mm_per_px"] for r in rows), 3),
        "width_range": [min(r["width"] for r in rows), max(r["width"] for r in rows)],
        "det_top1_share": round(statistics.fmean(r["det_top1_hit"] for r in rows), 4),
        "det_top5_share": round(statistics.fmean(r["det_top5_hit"] for r in rows), 4),
        "jpeg_bytes_median": int(statistics.median(len(r["image"]["bytes"]) for r in rows)),
    }


def settings_report() -> dict:
    return {
        "salt": SALT,
        "angles": list(ANGLES),
        "eval_angle": EVAL_ANGLE,
        "height": HEIGHT,
        "suv_window": SUV_WINDOW,
        "jpeg_quality": JPEG_QUALITY,
        "max_targets": MAX_TARGETS,
        "merge_mm": MERGE_MM,
        "depth_gap_mm": DEPTH_GAP_MM,
        "blank_margin_mm": BLANK_MARGIN_MM,
        "blank_min_px": BLANK_MIN_PX,
        "blank_solidity": BLANK_SOLIDITY,
        "blank_min_slices": BLANK_MIN_SLICES,
        "ring_mm": list(RING_MM),
        "ring_exclude_mm": RING_EXCLUDE_MM,
        "visibility_smooth_mm": VISIBILITY_SMOOTH_MM,
        "min_contrast_suv": MIN_CONTRAST_SUV,
        "min_ratio": MIN_RATIO,
        "dilate_mm": scoring.DILATE_MM,
        "centroid_mm": scoring.CENTROID_MM,
        "shares": SHARES,
        "folds": FOLDS,
        "lattice_step": blind.STEP,
        "fixed_sets": blind.FIXED_SETS,
        "question_template": QUESTION,
        "views": {str(a): VIEWS[a] for a in ANGLES},
        "detector_families": list(detectors.FAMILIES),
    }


# --------------------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------------------
def fetch_all(work: Path, studies: list[Study], screens: dict[str, dict], splits: dict[str, str]) -> list[Study]:
    """Download and cache the PET of every study that can give a task; returns those studies."""
    needed = [
        s
        for s in studies
        if s.patient_id in splits and any(usable(screens[s.study_uid], a) for a in wanted_angles(splits[s.patient_id]))
    ]
    todo = [s for s in needed if not cache_path(work, s).exists()]
    print(f"PET needed for {len(needed)} studies, {len(todo)} not cached", flush=True)
    (work / "cache").mkdir(exist_ok=True)
    with ProcessPoolExecutor(WORKERS, mp_context=SPAWN) as pool, ThreadPoolExecutor(FETCH_WORKERS) as threads:

        def one(study: Study) -> dict:
            zip_file = fetch(SERIES_ZIP + study.pet_uid, pet_zip_path(work, study))
            return pool.submit(cache_pet, (str(zip_file), str(cache_path(work, study)))).result()

        start = time.time()
        for i, meta in enumerate(threads.map(one, todo), 1):
            if i % 10 == 0 or i == len(todo):
                print(f"cached {i}/{len(todo)} PET series, {(time.time() - start) / 60:.1f} min", flush=True)
    return needed


def run_build(work: Path, out: Path, limit: int | None, baselines: str | None, fetch_only: bool) -> None:
    counts: Counter = Counter()
    studies, sources = source_files(work)
    counts["studies_positive"] = len(studies)
    counts["patients_positive"] = len({s.patient_id for s in studies})
    with ThreadPoolExecutor(FETCH_WORKERS) as threads:
        list(threads.map(lambda s: fetch(SERIES_ZIP + s.seg_uid, seg_path(work, s)), studies))
    screen_file = work / "cache" / "prescreen.json"
    screen_file.parent.mkdir(exist_ok=True)
    screens = json.loads(screen_file.read_text()) if screen_file.exists() else {}
    missing = [s for s in studies if s.study_uid not in screens]
    if missing:
        with ProcessPoolExecutor(WORKERS, mp_context=SPAWN) as pool:
            for r in pool.map(prescreen, [(s.study_uid, str(seg_path(work, s))) for s in missing], chunksize=4):
                screens[r["study_uid"]] = r
        screen_file.write_text(json.dumps(screens, sort_keys=True))
    eligible = sorted({s.patient_id for s in studies if usable(screens[s.study_uid], EVAL_ANGLE)})
    counts["patients_split"] = len(eligible)
    splits, folds = assign_splits(eligible), assign_folds(eligible)
    if limit:
        kept = set()
        for split in SPLITS:
            kept |= set(hashed_order(sorted(p for p, v in splits.items() if v == split), "partial")[:limit])
        splits = {p: v for p, v in splits.items() if p in kept}
    needed = fetch_all(work, studies, screens, splits)
    if fetch_only:
        return
    jobs = [
        (s.study_uid, str(seg_path(work, s)), str(cache_path(work, s)), list(wanted_angles(splits[s.patient_id])))
        for s in needed
    ]
    found = {}
    with ProcessPoolExecutor(WORKERS, mp_context=SPAWN) as pool:
        for r in pool.map(study_candidates, jobs, chunksize=2):
            found[r["study_uid"]] = r
    by_uid = {s.study_uid: s for s in studies}
    candidates: list[Task] = []
    quality: dict = {"eval": Counter(), "extra_angle": Counter()}
    for study in studies:
        split = splits.get(study.patient_id)
        if split is None:
            continue
        for angle in wanted_angles(split):
            kind = "eval" if angle == EVAL_ANGLE else "extra_angle"
            quality[kind]["candidates"] += 1
            if study.study_uid not in found:
                screen = screens[study.study_uid]["angles"][str(angle)]
                step = (
                    "targets_0"
                    if screen["targets"] == 0
                    else "targets_over_8"
                    if screen["targets"] > MAX_TARGETS
                    else "ambiguous_merge"
                )
                quality[kind][step] += 1
                continue
            entry = found[study.study_uid]["angles"][str(angle)]
            if "failed" in entry:
                quality[kind][entry["failed"]] += 1
                continue
            quality[kind]["passed"] += 1
            cached_meta = load_cache(cache_path(work, study)).meta
            entry |= {
                "pet_zip_sha256": cached_meta["pet_zip_sha256"],
                "seg_zip_sha256": sha256(seg_path(work, study).read_bytes()),
                "pet_dicom_sha256": cached_meta["pet_dicom_sha256"],
                "seg_dicom_sha256": dicom_set_sha256(seg_path(work, study))[0],
                "slices": cached_meta["slices"],
                "suv_factor": cached_meta["suv_factor"],
            }
            candidates.append(Task(by_uid[study.study_uid], angle, split, entry))
    tasks, fixed, excluded = guess_filter(candidates, folds, counts)
    learned = detector_flags(tasks)
    if out.exists():
        shutil.rmtree(out)
    schema = features()
    summary: dict[str, dict[str, list[dict]]] = {c: {} for c in CONFIGS}
    for config in CONFIGS:
        (out / config).mkdir(parents=True)
    for split in SPLITS:
        ordered = rank_order([t for t in tasks if t.split == split])
        rows = [task_row(t) for t in ordered]
        for config in CONFIGS:
            chosen = rows if config == "tasks" else [r for r in rows if not r["det_top5_hit"]]
            ranked = [r | {"rank": i} for i, r in enumerate(chosen)]
            write_split(out / config, split, ranked, schema)
            summary[config][split] = ranked
        print(f"wrote {split}: {len(rows)} tasks", flush=True)
    configs = {}
    for config in CONFIGS:
        configs[config] = {split: describe(summary[config][split]) for split in SPLITS}
        configs[config]["all"] = describe([r for split in SPLITS for r in summary[config][split]])
    metas = {s.study_uid: load_cache(cache_path(work, s)).meta for s in needed}
    report = {
        "partial": bool(limit),
        "settings": settings_report(),
        "sources": {
            "series_list": SERIES_LIST,
            "clinical_csv": CLINICAL_CSV,
            "series_api": SERIES_ZIP,
            "collection_doi": COLLECTION_DOI,
            **sources,
        },
        "counts": dict(sorted(counts.items())),
        "quality": {kind: dict(sorted(c.items())) for kind, c in quality.items()},
        "prescreen": prescreen_counts(studies, screens, splits),
        "configs": configs,
        "splits": {split: sorted(p for p, v in splits.items() if v == split) for split in SPLITS},
        "fixed_sets": fixed,
        "detectors": learned,
        "excluded_guessable": sorted(excluded, key=lambda e: e["source_id"]),
        "studies": {
            uid: {
                k: metas[uid][k]
                for k in (
                    "pet_zip_sha256",
                    "pet_dicom_sha256",
                    "pet_dicom_files",
                    "suv_factor",
                    "weight_kg",
                    "slices",
                    "blank_start",
                    "blank_stop",
                    "blank_area_px",
                    "dicom_sex",
                    "dicom_age",
                )
            }
            | {
                "seg_zip_sha256": sha256(seg_path(work, by_uid[uid]).read_bytes()),
                "seg_dicom_sha256": dicom_set_sha256(seg_path(work, by_uid[uid]))[0],
                "blank_distance_mm": found[uid]["blank_distance_mm"],
            }
            for uid in sorted(metas)
        },
        "clinical_check": clinical_check(needed, metas),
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
    for kind in report["studies"].values():
        if kind["blank_distance_mm"] == math.inf:
            kind["blank_distance_mm"] = None
    (out / "build_report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    (out / "README.md").write_text(card.dataset_card(report, baselines))
    print(json.dumps({c: {s: configs[c][s]["tasks"] for s in SPLITS} for c in CONFIGS}))


def prescreen_counts(studies: list[Study], screens: dict[str, dict], splits: dict[str, str]) -> dict:
    """SEG-only counts over all positive studies (front view): the pool before any PET-based rule."""
    out: Counter = Counter()
    for s in studies:
        found = screens[s.study_uid]["angles"][str(EVAL_ANGLE)]
        n = found["targets"]
        out["targets_0" if n == 0 else "targets_1_to_8" if n <= MAX_TARGETS else "targets_over_8"] += 1
        if 2 <= n <= MAX_TARGETS:
            out["targets_2_to_8"] += 1
        if 1 <= n <= MAX_TARGETS and found["ambiguous"]:
            out["targets_1_to_8_ambiguous"] += 1
        out[
            f"components_3d_{'0' if screens[s.study_uid]['components'] == 0 else '1_to_8' if screens[s.study_uid]['components'] <= 8 else 'over_8'}"
        ] += 1
    out["studies_positive"] = len(studies)
    out["patients_1_to_8"] = len(
        {
            s.patient_id
            for s in studies
            if 1 <= screens[s.study_uid]["angles"][str(EVAL_ANGLE)]["targets"] <= MAX_TARGETS
        }
    )
    return dict(sorted(out.items()))


def clinical_check(studies: list[Study], metas: dict[str, dict]) -> dict:
    """DICOM sex and age against the clinical CSV, and the spread of SUV inputs."""
    sex = sum(metas[s.study_uid]["dicom_sex"] == s.sex for s in studies)
    age = sum(metas[s.study_uid]["dicom_age"] == s.age for s in studies)
    weights = [metas[s.study_uid]["weight_kg"] for s in studies]
    return {
        "studies": len(studies),
        "sex_matches": sex,
        "age_matches": age,
        "weight_kg_range": [min(weights), max(weights)],
        "uptake_min_range": [
            round(min(metas[s.study_uid]["uptake_s"] for s in studies) / 60, 1),
            round(max(metas[s.study_uid]["uptake_s"] for s in studies) / 60, 1),
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="~/autopet-build", help="Downloads, cache and output live here.")
    parser.add_argument("--out", help="Dataset directory (default: <work-dir>/dataset, or dataset-partial).")
    parser.add_argument("--patients", type=int, help="Build a partial dataset from N patients per split.")
    parser.add_argument("--fetch-only", action="store_true", help="Stop after downloading and caching.")
    parser.add_argument("--baselines", help="Markdown table from scripts/autopet-lesion-points/baselines.py.")
    parser.add_argument("--card-only", action="store_true", help="Re-render README.md of an existing build.")
    args = parser.parse_args()
    work = Path(args.work_dir).expanduser()
    out = Path(args.out).expanduser() if args.out else work / ("dataset-partial" if args.patients else "dataset")
    baselines = Path(args.baselines).read_text() if args.baselines else None
    if args.card_only:
        report = json.loads((out / "build_report.json").read_text())
        (out / "README.md").write_text(card.dataset_card(report, baselines))
        return 0
    run_build(work, out, args.patients, baselines, args.fetch_only)
    return 0


if __name__ == "__main__":
    sys.exit(main())
