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
"""Validate a built ``lung-nodule-list`` dataset against its sources.

It does not import ``build_dataset.py``. With its own code it reads the pinned NLST501 tables and the LIDC XML zip
(checking their SHA-256), the cached DICOM headers of ``<work-dir>/headers``, and the stored volumes, and it rebuilds
for every scan the geometry checks, the reader marks in voxels, the clusters, the calcification votes, the lung mask,
the density rule, the calcified-focus zones, the targets, the don't-care zones, the split and the selection. Every row
must match the rebuild. It also checks the files themselves (an ``.npz`` of exactly ``hu``, ``spacing_mm`` and
``offset`` that loads without pickle, with the stored checksums), the question text, the answer, the ranks, the
``hard`` config and the build report, and it scores the stored answer (1), the empty answer and the blind guesses (0)
with the environment's scorer. Without ``--quick`` it also reruns the detectors of ``detectors.py`` and compares the
stored ranks. Every target must also sit on dense tissue in the stored volume (see ``TISSUE_HU``), which catches a
volume that was flipped or a coordinate convention that went wrong. ``--refetch N`` downloads the DICOM series of N
tasks again from the IDC bucket, converts them with this script's own code and compares the crop voxel for voxel.

    uv run generators/lung-nodule-list/validate_dataset.py --work-dir ~/nodule-build [--dataset DIR] [--quick]
        [--refetch N]

Exit code 0 when every check passes; otherwise it prints ``PROBLEMS`` and one line per failed check.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib.util
import io
import json
import math
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from defusedxml import ElementTree
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

PINS = {
    "LIDC-annot-NLST501-annotations.csv": "5743f7b5f8b957ef588bda083cff44b659673840f05d30a1291c8f6317f31bc4",
    "LIDC-annot-NLST501-patients.csv": "3aca51f0a01337c39a2843f9202a580d2536ebb9f0fd008f47c455be190d2fae",
    "LIDC-annot-NLST501-readers.csv": "a09d9555d5a9a1752f6ad3fa84eeaa7c38c2535769d076a578f33180364f0f1d",
    "LIDC-annot-NLST501-series.csv": "136909195e747908fcd43149612877528a30b3ffc785feb7ce1764f909a0e5fd",
    "LIDC-annot-NLST501-correction.csv": "ef91eb3a1f64a990304efe3eae56b0a48b5539ed4e04507716313e107375a454",
    "LIDC-XML-only.zip": "644557a3aa305602609c718b0cae33a93be762e8901a80bcd9df735b0ec6ab90",
}
SALT = "lung-nodule-list-v1"
SPLITS = ("train", "validation", "test")
NEED_READERS = 4
SIZE_RANGE_MM = (4.0, 30.0)
LINK = (5.0, 0.5)
SPACING_LIMIT_MM = 3.0
GAP_TOLERANCE_MM = 0.05
DENSE_HU = 200.0
FOCUS_MM = 3.0
LUNG_AIR_HU = -400.0
LUNG_SHARE, LUNG_MIN_ML = 0.25, 50.0
TOLERANCE = 2e-3
EXPECTED_MEMBERS = ["hu.npy", "offset.npy", "spacing_mm.npy"]
LIDC_ABSENT = 6
PROTOCOLS = {
    "NLST501": "four independent blinded reads, no consensus or unblinded phase",
    "LIDC-IDRI": "four blinded reads followed by an unblinded review of the other readers' marks (final reads used)",
}
TISSUE_HU = -800.0
TISSUE_SHARE = 0.5
"""At least this share of a scan's targets must have a mean above ``TISSUE_HU`` within ``max(1.5 mm, d / 4)`` of
the centre (lung parenchyma is about -850 HU; ground-glass nodules about -600 HU)."""
BUCKET = "https://idc-open-data.s3.amazonaws.com"

problems: list[str] = []


def check(condition: bool, message: str) -> bool:
    if not condition:
        problems.append(message)
    return condition


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


scoring = load_module("lnl_scoring", ROOT / "environments" / "lung-nodule-list" / "lung_nodule_list" / "scoring.py")


def zone_radius(diameter: float | None) -> float:
    return max(8.0, 0.75 * (diameter or 0.0))


# ----------------------------------------------------------------------------- sources
def read_sources(work: Path) -> tuple[dict, Path]:
    root = work / "downloads" / "source"
    for name, digest in PINS.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{root / name} does not match its pinned SHA-256")
    tables = {}
    for name in ("annotations", "series", "correction"):
        with (root / f"LIDC-annot-NLST501-{name}.csv").open(encoding="utf-8-sig", newline="") as handle:
            tables[name] = list(csv.DictReader(handle))
    return tables, root / "LIDC-XML-only.zip"


def headers_of(work: Path, series: str) -> list[dict] | None:
    path = work / "headers" / f"{series}.json.gz"
    return json.loads(gzip.decompress(path.read_bytes())) if path.exists() else None


def enhanced(work: Path, series: str) -> bool:
    """Whether the cached DICOM ContrastBolusAgent of the series' first instance names an intravenous agent (then the
    series is excluded). Unset, ``W/O ...``, NONE, H2O and oral or rectal only count as unenhanced."""
    agent = json.loads((work / "headers" / f"{series}.contrast.json").read_text())["agent"].strip().upper()
    return agent != "" and not agent.startswith("W/O") and agent not in {"NONE", "H2O", "ORAL", "ORAL/RECTAL"}


def volume_geometry(headers: list[dict], series: str) -> dict | None:
    """Slices feet to head with their SOP UIDs, the shape and the spacing; None when a rule excludes the series."""
    if not headers or any(h["series"] != series or h["modality"] != "CT" for h in headers):
        return None
    if len(set(h["sop"] for h in headers)) < len(headers) or len(set(h["patient"] for h in headers)) > 1:
        return None
    if any(h["syntax"] not in ("1.2.840.10008.1.2", "1.2.840.10008.1.2.1") for h in headers):
        return None
    if any(h["position"] not in ("", "HFS", "FFS") for h in headers):
        return None
    if any(max(abs(a - b) for a, b in zip(h["iop"], (1, 0, 0, 0, 1, 0))) > 1e-3 for h in headers):
        return None
    grids = set((h["rows"], h["cols"], *h["spacing"]) for h in headers)
    if len(grids) != 1:
        return None
    rows, cols, sy, sx = grids.pop()
    if abs(sy - sx) > 1e-4:
        return None
    by_z = sorted(headers, key=lambda h: h["ipp"][2])
    x0, y0 = by_z[0]["ipp"][:2]
    if any(abs(h["ipp"][0] - x0) > 0.5 or abs(h["ipp"][1] - y0) > 0.5 for h in by_z):
        return None
    z = np.array([h["ipp"][2] for h in by_z])
    if len(z) < 2:
        return None
    gaps = z[1:] - z[:-1]
    median = float(np.median(gaps))
    if gaps.min() < 1e-3 or float(np.max(np.abs(gaps - median))) > GAP_TOLERANCE_MM or median > SPACING_LIMIT_MM + 1e-6:
        return None
    return {
        "shape": (len(by_z), rows, cols),
        "spacing": (median, sy, sx),
        "slice_of": {h["sop"]: i for i, h in enumerate(by_z)},
        "study": by_z[0]["study"],
    }


# ----------------------------------------------------------------------------- marks
def nlst_reads(tables: dict) -> dict[str, dict]:
    rows = defaultdict(list)
    for row in tables["annotations"]:
        if row["finding_type"] in ("TL", "Mass", "NTL"):
            rows[row["series_uid"]].append(row)
    filled = {
        r["series_uid_after_correction"] for r in tables["correction"] if "Missing slices" in r["correction_type"]
    }
    out = {}
    for s in tables["series"]:
        mine = rows[s["series_uid"]]
        ok = len({r["reader_id"] for r in mine}) == NEED_READERS and len({r["db"] for r in mine}) == NEED_READERS
        out[s["series_uid"]] = {"patient": s["pid"], "rows": mine, "usable": ok and s["series_uid"] not in filled}
    return out


def nlst_marks(rows: list[dict], geo: dict) -> list[dict] | None:
    nz, ny, nx = geo["shape"]
    marks = []
    for r in rows:
        point = (nz - float(r["location_z"]), float(r["location_y"]), float(r["location_x"]))
        if not all(0 <= c < n for c, n in zip(point, (nz, ny, nx))):
            return None
        nodule = r["finding_type"] != "NTL"
        rating = r["tl_calcification"]
        marks.append(
            {
                "reader": r["reader_id"],
                "nodule": nodule,
                "kind": "nodule" if nodule else "ntl",
                "zyx": point,
                "d": float(r["reported_measure"]) if r["reported_measure"] else None,
                "calc": (rating != "Absent") if (nodule and rating) else None,
            }
        )
    return marks


NS = "{http://www.nih.gov}"


def lidc_reads(xml_zip: Path) -> dict[str, list]:
    found = defaultdict(list)
    with zipfile.ZipFile(xml_zip) as archive:
        for name in archive.namelist():
            if not name.lower().endswith(".xml"):
                continue
            root = ElementTree.fromstring(archive.read(name))
            if root.tag == NS + "LidcReadMessage":
                found[root.find(f"{NS}ResponseHeader/{NS}SeriesInstanceUid").text.strip()].append(root)
    return found


def shoelace(xy: np.ndarray) -> tuple[float, float, float]:
    x, y = xy[:, 0], xy[:, 1]
    xn, yn = np.concatenate([x[1:], x[:1]]), np.concatenate([y[1:], y[:1]])
    c = x * yn - xn * y
    a = c.sum() / 2
    if abs(a) < 1e-9:
        return 0.0, 0.0, 0.0
    return abs(a), float(((x + xn) * c).sum() / (6 * a)), float(((y + yn) * c).sum() / (6 * a))


def lidc_marks(root, geo: dict) -> list[dict] | None:
    slice_of = geo["slice_of"]
    px = geo["spacing"][2]
    marks = []
    for number, session in enumerate(root.findall(NS + "readingSession"), 1):
        reader = f"s{number}"
        for nodule in session.findall(NS + "unblindedReadNodule"):
            text = nodule.findtext(f"{NS}characteristics/{NS}calcification")
            calc = None if not (text and text.strip().isdigit()) else int(text) != LIDC_ABSENT
            weighted, chords, points = [], [], []
            for roi in nodule.findall(NS + "roi"):
                sop = roi.findtext(NS + "imageSOP_UID").strip()
                if sop not in slice_of:
                    return None
                xy = np.array(
                    [
                        [float(e.findtext(NS + "xCoord")), float(e.findtext(NS + "yCoord"))]
                        for e in roi.iter(NS + "edgeMap")
                    ]
                ).reshape(-1, 2)
                points += [(slice_of[sop], p[1], p[0]) for p in xy]
                if roi.findtext(NS + "inclusion").strip().upper() != "TRUE" or len(xy) < 3:
                    continue
                area, cx, cy = shoelace(xy)
                if area > 0:
                    weighted.append((area, slice_of[sop], cy, cx))
                    chords.append(max(math.dist(a, b) for a in xy for b in xy))
            if weighted:
                w = np.array(weighted)
                centre = tuple((w[:, 1:] * w[:, :1]).sum(0) / w[:, 0].sum())
                marks.append({"reader": reader, "nodule": True, "kind": "nodule", "zyx": centre,
                              "d": max(chords) * px, "calc": calc})  # fmt: skip
            elif points:
                centre = tuple(np.mean(np.array(points), axis=0))
                marks.append({"reader": reader, "nodule": False, "kind": "small", "zyx": centre, "d": None,
                              "calc": calc})  # fmt: skip
        for element in session.findall(NS + "nonNodule"):
            sop = element.findtext(NS + "imageSOP_UID").strip()
            if sop not in slice_of:
                return None
            x = float(element.findtext(f"{NS}locus/{NS}xCoord"))
            y = float(element.findtext(f"{NS}locus/{NS}yCoord"))
            marks.append({"reader": reader, "nodule": False, "kind": "non_nodule", "zyx": (slice_of[sop], y, x),
                          "d": None, "calc": None})  # fmt: skip
    return marks


# ----------------------------------------------------------------------------- clusters
def group_marks(marks: list[dict], spacing) -> list[list[int]]:
    """Complete-linkage clusters, one mark per reader, pairs merged in order of distance."""
    scale = np.asarray(spacing)
    nodules = [i for i, m in enumerate(marks) if m["nodule"]]
    where = {i: np.asarray(marks[i]["zyx"]) * scale for i in nodules}

    def near(i: int, j: int) -> bool:
        reach = max(LINK[0], LINK[1] * max(marks[i]["d"] or 0.0, marks[j]["d"] or 0.0))
        return marks[i]["reader"] != marks[j]["reader"] and float(np.linalg.norm(where[i] - where[j])) <= reach

    edges = []
    for a in range(len(nodules)):
        for b in range(a + 1, len(nodules)):
            i, j = nodules[a], nodules[b]
            if near(i, j):
                edges.append((float(np.linalg.norm(where[i] - where[j])), i, j))
    edges.sort()
    owner = {i: frozenset([i]) for i in nodules}
    for _, i, j in edges:
        left, right = owner[i], owner[j]
        if left == right:
            continue
        if all(near(p, q) for p in left for q in right):
            joined = left | right
            for k in joined:
                owner[k] = joined
    return sorted({tuple(sorted(g)) for g in owner.values()})


def cluster_facts(marks: list[dict], group) -> dict:
    zyx = np.mean([marks[i]["zyx"] for i in group], axis=0)
    d = float(np.median([marks[i]["d"] or 0.0 for i in group]))
    votes = [marks[i]["calc"] for i in group if marks[i]["calc"] is not None]
    return {"zyx": zyx, "d": d, "n": len(group), "calcified_votes": 2 * sum(votes) > len(votes) > 0}


def salted(text: str) -> str:
    return hashlib.sha256(f"{SALT}:{text}".encode()).hexdigest()


def split_of(patients: list[str], source: str) -> dict[str, str]:
    order = sorted(set(patients), key=lambda p: salted(f"split:{source}:{p}"))
    n_test, n_val = round(0.2 * len(order)), round(0.1 * len(order))
    return {p: ("test" if k < n_test else "validation" if k < n_test + n_val else "train") for k, p in enumerate(order)}


# ----------------------------------------------------------------------------- volume rules
def lungs(hu: np.ndarray, spacing) -> np.ndarray:
    face = ndi.generate_binary_structure(3, 1)
    labels, n = ndi.label(hu < LUNG_AIR_HU, structure=face)
    if n == 0:
        return np.zeros(hu.shape, bool)
    volume = np.bincount(labels.ravel(), minlength=n + 1)
    border = np.zeros(n + 1, bool)
    for side in (labels[:, 0, :], labels[:, -1, :], labels[:, :, 0], labels[:, :, -1]):
        border[np.unique(side)] = True
    volume[border] = 0
    volume[0] = 0
    ml = volume * (spacing[0] * spacing[1] * spacing[2] / 1000.0)
    chosen = (volume >= LUNG_SHARE * volume.max()) & (ml >= LUNG_MIN_ML)
    mask = chosen[labels]
    out = np.zeros_like(mask)
    for z, plane in enumerate(mask):
        out[z] = ndi.binary_fill_holes(plane) if plane.any() else plane
    return out


def foci(hu: np.ndarray, lung: np.ndarray, spacing) -> list[tuple[tuple[float, float, float], float]]:
    labels, n = ndi.label((hu > DENSE_HU) & lung, structure=ndi.generate_binary_structure(3, 1))
    if n == 0:
        return []
    flat = labels.ravel()
    where = np.flatnonzero(flat)
    owner = flat[where]
    count = np.bincount(owner, minlength=n + 1)
    coords = np.unravel_index(where, hu.shape)
    sums = [np.bincount(owner, weights=coords[a], minlength=n + 1) for a in range(3)]
    out = []
    for k in range(1, n + 1):
        d = (6.0 * count[k] * spacing[0] * spacing[1] * spacing[2] / math.pi) ** (1 / 3)
        if d >= FOCUS_MM:
            out.append((tuple(sums[a][k] / count[k] for a in range(3)), d))
    return out


def brightest_block_mean(hu: np.ndarray, centre, diameter: float, spacing) -> float:
    r = diameter / 2
    best, best_at = None, None
    ranges = [range(max(0, math.floor(c - r / s)), min(n - 1, math.ceil(c + r / s)) + 1)
              for c, s, n in zip(centre, spacing, hu.shape)]  # fmt: skip
    for z in ranges[0]:
        for y in ranges[1]:
            for x in ranges[2]:
                d = math.sqrt(sum(((v - c) * s) ** 2 for v, c, s in zip((z, y, x), centre, spacing)))
                if d <= r and (best is None or hu[z, y, x] > best):
                    best, best_at = hu[z, y, x], (z, y, x)
    if best_at is None:
        best_at = tuple(int(min(max(round(c), 0), n - 1)) for c, n in zip(centre, hu.shape))
    z, y, x = best_at
    return float(hu[max(z - 1, 0) : z + 2, max(y - 1, 0) : y + 2, max(x - 1, 0) : x + 2].mean(dtype=np.float64))


# ----------------------------------------------------------------------------- the rebuild
def rebuild_scan(marks: list[dict], geo: dict, hu: np.ndarray | None, offset) -> dict:
    """Targets and zones of one scan; without ``hu`` only the target candidates (the plan)."""
    spacing = geo["spacing"]
    groups = group_marks(marks, spacing)
    facts = [cluster_facts(marks, g) for g in groups]
    lo, hi = SIZE_RANGE_MM
    candidate = [f["n"] == NEED_READERS and lo <= f["d"] <= hi and not f["calcified_votes"] for f in facts]
    if hu is None:
        return {"candidates": sum(candidate)}
    shift = np.asarray(offset, float)
    targets, zones, used = [], [], set()
    for g, f, c in zip(groups, facts, candidate):
        centre = f["zyx"] - shift
        if c and brightest_block_mean(hu, centre, f["d"], spacing) <= DENSE_HU:
            targets.append((tuple(centre), zone_radius(f["d"]), f["d"]))
            used |= set(g)
            continue
        if c:
            kind = "calcified_by_density"
        elif f["n"] < NEED_READERS:
            kind = f"cluster_{f['n']}_of_4"
        elif not lo <= f["d"] <= hi:
            kind = "cluster_4_of_4_outside_4_30mm"
        else:
            kind = "cluster_4_of_4_rated_calcified"
        zones.append((kind, tuple(centre), zone_radius(f["d"])))
    for i, m in enumerate(marks):
        if i not in used:
            zones.append(("reader_mark_" + m["kind"], tuple(np.asarray(m["zyx"]) - shift), zone_radius(m["d"])))
    lung = lungs(hu, spacing)
    for centre, d in foci(hu, lung, spacing):
        zones.append(("calcified_focus", centre, zone_radius(round(d, 3))))
    return {"targets": targets, "zones": zones, "lung": lung}


def same_points(a: list, b: list, tolerance: float = TOLERANCE) -> bool:
    """Whether two lists of ``(kind, centre, radius)`` match one-to-one within ``tolerance``."""
    if len(a) != len(b):
        return False
    unused = list(b)
    for kind, centre, r in a:
        match = next(
            (
                item
                for item in unused
                if item[0] == kind
                and max(abs(p - q) for p, q in zip(item[1], centre)) <= tolerance
                and abs(item[2] - r) <= tolerance
            ),
            None,
        )
        if match is None:
            return False
        unused.remove(match)
    return True


def core_mean(hu: np.ndarray, centre, diameter: float, spacing) -> float:
    r = max(1.5, diameter / 4)
    grids = np.meshgrid(*[np.arange(max(0, math.floor(c - r / s)), min(n - 1, math.ceil(c + r / s)) + 1)
                          for c, s, n in zip(centre, spacing, hu.shape)], indexing="ij")  # fmt: skip
    near = sum(((g - c) * s) ** 2 for g, c, s in zip(grids, centre, spacing)) <= r * r
    values = hu[grids[0][near], grids[1][near], grids[2][near]]
    if values.size:
        return float(values.mean())
    return float(hu[tuple(int(min(max(round(c), 0), n - 1)) for c, n in zip(centre, hu.shape))])


def refetched_hu(work: Path, series: str, offset, shape) -> np.ndarray:
    """The series downloaded again and converted with this script's own code, cropped like the task."""
    import urllib.request

    import pydicom

    planes = []
    for h in headers_of(work, series):
        request = urllib.request.Request(f"{BUCKET}/{h['key']}", headers={"User-Agent": "lung-nodule-list-check"})
        with urllib.request.urlopen(request, timeout=180) as response:
            ds = pydicom.dcmread(io.BytesIO(response.read()))
        values = ds.pixel_array * float(ds.get("RescaleSlope", 1)) + float(ds.get("RescaleIntercept", 0))
        planes.append((float(ds.ImagePositionPatient[2]), np.clip(np.rint(values), -1024, 3071).astype(np.int16)))
    volume = np.stack([p for _, p in sorted(planes, key=lambda item: item[0])])
    return volume[tuple(slice(o, o + n) for o, n in zip(offset, shape))]


def question_text(template: str, shape, spacing) -> str:
    dz, dy, dx = (f"{v:.4g}" for v in spacing)
    return template.format(shape="(" + ", ".join(str(n) for n in shape) + ")", dz=dz, dy=dy, dx=dx)


def read_npz(data: bytes, task: str) -> dict | None:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            names = sorted(archive.namelist())
        arrays = np.load(io.BytesIO(data), allow_pickle=False)
        out = {k: arrays[k] for k in arrays.files}
    except (ValueError, zipfile.BadZipFile, OSError) as error:
        check(False, f"{task}: volume does not load without pickle ({error})")
        return None
    check(names == EXPECTED_MEMBERS, f"{task}: npz members are {names}, expected {EXPECTED_MEMBERS}")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="~/nodule-build")
    parser.add_argument("--dataset", help="Dataset directory (default: <work-dir>/dataset).")
    parser.add_argument("--quick", action="store_true", help="Skip the detector recomputation.")
    parser.add_argument("--refetch", type=int, default=0, help="Download and compare N series again.")
    args = parser.parse_args()
    work = Path(args.work_dir).expanduser()
    root = Path(args.dataset).expanduser() if args.dataset else work / "dataset"
    report = json.loads((root / "build_report.json").read_text())
    template = report["settings"]["question"]
    tables, xml_zip = read_sources(work)
    nlst = nlst_reads(tables)
    lidc = lidc_reads(xml_zip)
    idc = json.loads((work / "downloads" / "source" / "idc_series.json").read_text())

    # Plan every scan independently of the builder.
    scans = {}
    for series, info in nlst.items():
        if info["usable"]:
            scans[f"NLST501/{info['patient']}/{series}"] = ("NLST501", info["patient"], series, info["rows"])
    for series, roots in lidc.items():
        if len(roots) == 1 and len(roots[0].findall(NS + "readingSession")) == NEED_READERS and series in idc:
            scans[f"LIDC-IDRI/{idc[series]['PatientID']}/{series}"] = ("LIDC-IDRI", idc[series]["PatientID"], series,
                                                                         roots[0])  # fmt: skip
    eligible = {}
    for source_id, (source, patient, series, raw) in sorted(scans.items()):
        geo = volume_geometry(headers_of(work, series), series) if series in idc else None
        if geo is not None and enhanced(work, series):
            geo = None
        if geo is None:
            continue
        marks = (nlst_marks if source == "NLST501" else lidc_marks)(raw, geo)
        if marks is None or not rebuild_scan(marks, geo, None, None)["candidates"]:
            continue
        eligible[source_id] = (source, patient, series, geo, marks)
    splits = {}
    for source in ("NLST501", "LIDC-IDRI"):
        patients = [v[1] for v in eligible.values() if v[0] == source]
        splits |= {f"{source}/{p}": s for p, s in split_of(patients, source).items()}
    for split in SPLITS:
        check(sorted(p for p, s in splits.items() if s == split) == report["splits"][split],
              f"build_report: the {split} patients differ from the rebuild")  # fmt: skip
    task_of = {sid: hashlib.sha1(f"{SALT}:{sid}".encode()).hexdigest()[:12] for sid in eligible}
    selection = report["selection"]
    chosen = [sid for sid in eligible if selection["split"] in (None, splits[f"{eligible[sid][0]}/{eligible[sid][1]}"])]
    if selection["limit"]:
        # The first N kept scans of each source in hashed order; scans the builder excluded do not count.
        keep = []
        for source in ("NLST501", "LIDC-IDRI"):
            mine = sorted((task_of[s] for s in chosen if eligible[s][0] == source), key=lambda t: salted(f"build:{t}"))
            kept = 0
            for task in mine:
                if kept == selection["limit"]:
                    break
                keep.append(task)
                kept += task not in report["built_excluded"]
        chosen = [s for s in chosen if task_of[s] in keep]
    allowed = {"no_target_after_density_rule", "guessable", "more_than_30_targets", "no_lung_mask",
               "target_outside_crop"}  # fmt: skip
    check(set(report["built_excluded"].values()) <= allowed, "build_report: an unknown exclusion reason")
    check(
        sorted(task_of[s] for s in chosen) == report["built"], "build_report: the built scans differ from the rebuild"
    )
    print(f"rebuild: {len(eligible)} eligible scans, {len(chosen)} selected", flush=True)

    detectors = None if args.quick else load_module("lnl_detectors", HERE / "detectors.py")
    by_split = {}
    for config in ("tasks", "hard"):
        for split in SPLITS:
            files = sorted((root / config).glob(f"{split}-*.parquet"))
            by_split[config, split] = [r for f in files for r in pq.read_table(f).to_pylist()]
    for split in SPLITS:
        rows = by_split["tasks", split]
        check([r["rank"] for r in rows] == list(range(len(rows))), f"tasks/{split}: ranks are not 0..n-1")
        order = sorted((r["task_id"] for r in rows), key=lambda t: salted(f"rank:{t}"))
        check([r["task_id"] for r in rows] == order, f"tasks/{split}: rows are not in salted rank order")
        expected = {task_of[s] for s in chosen if splits[f"{eligible[s][0]}/{eligible[s][1]}"] == split}
        expected -= set(report["built_excluded"]) | set(report["fixed_point"]["dropped"])
        have = {r["task_id"] for r in rows}
        check(have == expected, f"{split}: tasks differ from the rebuild: {len(have - expected)} unexpected, "
                                f"{len(expected - have)} missing")  # fmt: skip
        hard = by_split["hard", split]
        want = [r["task_id"] for r in rows if not r["det_pass"]]
        check([r["task_id"] for r in hard] == want, f"hard/{split}: rows differ from the tasks rows without det_pass")
        check([r["rank"] for r in hard] == list(range(len(hard))), f"hard/{split}: ranks are not 0..n-1")
        tasks_by_id = {r["task_id"]: r for r in rows}
        for h in hard:
            other = tasks_by_id.get(h["task_id"])
            if other is not None:
                same = {k: v for k, v in h.items() if k != "rank"} == {k: v for k, v in other.items() if k != "rank"}
                check(same, f"{h['task_id']}: hard row differs from its tasks row")
        check(report["configs"]["tasks"][split]["tasks"] == len(rows), f"build_report: tasks/{split} count")
        check(report["configs"]["hard"][split]["tasks"] == len(hard), f"build_report: hard/{split} count")
        for row in rows:
            validate_row(row, split, root, eligible, splits, task_of, template, detectors, report)
            print(f"checked {split} {row['task_id']}", flush=True)
    refetch = [r for split in SPLITS for r in by_split["tasks", split]][: args.refetch]
    for row in refetch:
        hu = refetched_hu(work, row["series_uid"], row["crop_offset"], row["shape"])
        same = hashlib.sha256(np.ascontiguousarray(hu).tobytes()).hexdigest() == row["hu_sha256"]
        check(same, f"{row['task_id']}: the refetched series differs from the stored volume")
        print(f"refetched {row['task_id']}: {'same' if same else 'DIFFERENT'}", flush=True)
    check_fixed_point(report, [r for split in SPLITS for r in by_split["tasks", split]])
    if problems:
        print(f"\n{len(problems)} PROBLEMS:")
        for message in problems:
            print("  -", message)
        return 1
    print("\nOK: all checks passed")
    return 0


def check_fixed_point(report: dict, rows: list[dict]) -> None:
    """Recompute the cross-fitted fixed points from the rows and the scans dropped for them; no row may pass its
    fold's point, and every dropped scan must."""
    guard = report["fixed_point"]
    step, folds = guard["lattice_step"], guard["folds"]
    axis = np.arange(0.0, 1.0 + 1e-9, step)
    lattice = np.array([(a, b, c) for a in axis for b in axis for c in axis])
    scans = [
        {"id": r["task_id"], "who": f"{r['source_name']}/{r['patient_id']}", "shape": r["shape"],
         "spacing": r["spacing_mm"], "targets": [(t["centre_zyx"], t["radius_mm"]) for t in r["targets"]]}
        for r in rows
    ] + [
        {"id": t, "who": f"{d['source']}/{d['patient']}", "shape": d["shape"], "spacing": d["spacing_mm"],
         "targets": [(x["centre"], x["radius_mm"]) for x in d["targets"]]}
        for t, d in guard["dropped"].items()
    ]  # fmt: skip

    def covered(scan) -> np.ndarray:
        if len(scan["targets"]) != 1:
            return np.zeros(len(lattice), bool)
        ((centre, r),) = scan["targets"]
        mm_offset = (lattice * (np.array(scan["shape"]) - 1) - np.array(centre)) * np.array(scan["spacing"])
        return np.linalg.norm(mm_offset, axis=1) <= r + 1e-9

    fold = {s["id"]: int(salted(f"fold:{s['who']}"), 16) % folds for s in scans}
    cover = {s["id"]: covered(s) for s in scans}
    hit = set()
    for f in range(folds):
        total = sum((cover[s["id"]].astype(int) for s in scans if fold[s["id"]] != f), np.zeros(len(lattice), int))
        best = int(np.argmax(total))
        check(np.allclose(lattice[best], guard["points"][str(f)], atol=1e-6),
              f"fixed point of fold {f} differs from the rebuild")  # fmt: skip
        hit |= {s["id"] for s in scans if fold[s["id"]] == f and cover[s["id"]][best]}
    check(hit == set(guard["dropped"]), f"fixed-point guard: {len(hit - set(guard['dropped']))} rows a fixed point "
          f"passes, {len(set(guard['dropped']) - hit)} dropped scans it does not pass")  # fmt: skip


def validate_row(row, split, root, eligible, splits, task_of, template, detectors, report) -> None:
    task = row["task_id"]
    sid = row["source_id"]
    if not check(sid in eligible, f"{task}: source {sid} is not an eligible scan"):
        return
    source, patient, series, geo, marks = eligible[sid]
    check(task == task_of[sid], f"{task}: task_id is not the salted hash of source_id")
    group = f"{source}/{patient}"
    check(splits[group] == split, f"{task}: patient {group} belongs to {splits[group]}")
    check((row["group_id"], row["patient_id"], row["series_uid"], row["source_name"]) == (group, patient, series, source),
          f"{task}: patient, series or source fields differ from the source")  # fmt: skip
    protocol = PROTOCOLS[source]
    check(row["gold_protocol"] == protocol, f"{task}: gold_protocol does not match the source")
    check(row["volume_file"] == f"volumes/{task}.npz", f"{task}: volume_file is {row['volume_file']}")
    path = root / row["volume_file"]
    if not check(path.exists(), f"{task}: volume file missing"):
        return
    data = path.read_bytes()
    check(hashlib.sha256(data).hexdigest() == row["volume_sha256"], f"{task}: volume sha256 differs from the row")
    check(report["volume_sha256"].get(task) == row["volume_sha256"], f"{task}: volume sha256 differs from the report")
    check(len(data) == row["volume_bytes"], f"{task}: volume_bytes differs")
    arrays = read_npz(data, task)
    if arrays is None:
        return
    hu, spacing, offset = arrays.get("hu"), arrays.get("spacing_mm"), arrays.get("offset")
    if not check(hu is not None and hu.dtype == np.int16 and hu.ndim == 3, f"{task}: hu is not a 3D int16 array"):
        return
    check(hashlib.sha256(hu.tobytes()).hexdigest() == row["hu_sha256"], f"{task}: hu differs from hu_sha256")
    check(list(hu.shape) == list(row["shape"]), f"{task}: shape differs from the row")
    check(spacing is not None and np.allclose(spacing, geo["spacing"], atol=1e-6)
          and np.allclose(row["spacing_mm"], geo["spacing"], atol=1e-5), f"{task}: spacing differs from the DICOM")  # fmt: skip
    check(offset is not None and list(offset) == list(row["crop_offset"]), f"{task}: crop offset differs from the row")
    full = geo["shape"]
    check(all(0 <= o and o + n <= f for o, n, f in zip(row["crop_offset"], hu.shape, full)),
          f"{task}: crop offset and shape leave the scan")  # fmt: skip
    check(int(hu.min()) >= -1024 and int(hu.max()) <= 3071, f"{task}: hu outside -1024..3071")
    check(row["question"] == question_text(template, hu.shape, geo["spacing"]), f"{task}: question text differs")
    built = rebuild_scan(marks, geo, hu, row["crop_offset"])
    p999 = float(np.percentile(hu[built["lung"]], 99.9)) if built["lung"].any() else math.nan
    check(abs(p999 - row["lung_hu_p999"]) <= 0.51, f"{task}: lung_hu_p999 differs from the volume")
    mine_t = [("t", c, r) for c, r, _ in built["targets"]]
    theirs_t = [("t", tuple(t["centre_zyx"]), t["radius_mm"]) for t in row["targets"]]
    check(same_points(mine_t, theirs_t), f"{task}: targets differ from the rebuild")
    check(all(0 <= c <= n - 1 for t in row["targets"] for c, n in zip(t["centre_zyx"], hu.shape)),
          f"{task}: a target lies outside the volume")  # fmt: skip
    dense = [core_mean(hu, c, d, geo["spacing"]) > TISSUE_HU for c, _, d in built["targets"]]
    check(not dense or sum(dense) >= TISSUE_SHARE * len(dense),
          f"{task}: targets do not sit on dense tissue ({sum(dense)} of {len(dense)})")  # fmt: skip
    theirs_z = [(z["kind"], tuple(z["centre_zyx"]), z["radius_mm"]) for z in row["dont_care"]]
    check(same_points(built["zones"], theirs_z), f"{task}: don't-care zones differ from the rebuild")
    check(row["n_targets"] == len(row["targets"]) and row["n_dont_care"] == len(row["dont_care"]),
          f"{task}: n_targets or n_dont_care differs")  # fmt: skip
    check(row["n_calcified_foci"] == sum(z[0] == "calcified_focus" for z in built["zones"]),
          f"{task}: n_calcified_foci differs")  # fmt: skip
    try:
        stored = json.loads(row["answer"])["nodules"]
    except (ValueError, KeyError, TypeError):
        stored = None
    rebuilt = [("t", tuple(c), 0.0) for c, _, _ in built["targets"]]
    check(isinstance(stored, list) and same_points(rebuilt, [("t", tuple(p), 0.0) for p in stored], 0.051),
          f"{task}: answer differs from the rebuilt targets")  # fmt: skip
    pairs = [(t["centre_zyx"], t["radius_mm"]) for t in row["targets"]]
    free = [(z["centre_zyx"], z["radius_mm"]) for z in row["dont_care"]]
    s = row["spacing_mm"]
    check(scoring.score_reply(f"Answer: {row['answer']}", pairs, free, s).reward == 1.0, f"{task}: answer scores 0")
    check(scoring.score_reply('Answer: {"nodules": []}', pairs, free, s).reward == 0.0, f"{task}: empty answer passes")
    centre = [(n - 1) / 2 for n in hu.shape]
    lung_centre = list(ndi.center_of_mass(built["lung"])) if built["lung"].any() else centre
    for name, point in (("volume centre", centre), ("lung centroid", lung_centre)):
        guess = json.dumps({"nodules": [point]})
        check(scoring.score_reply(f"Answer: {guess}", pairs, free, s).reward == 0.0, f"{task}: the {name} passes")
    if detectors is not None:
        found = detectors.detect(hu, tuple(s), built["lung"])
        ranks = {}
        for family, candidates in found.items():
            hits = [k for k in detectors.K_VALUES
                    if scoring.score_points([tuple(p) for p in candidates[:k]], pairs, free, s).reward]  # fmt: skip
            ranks[family] = hits[0] if hits else 0
        stored_ranks = {f: row[f"det_rank_{f}"] for f in detectors.FAMILIES}
        check(ranks == stored_ranks, f"{task}: detector ranks differ ({stored_ranks} stored, {ranks} recomputed)")
        check(row["det_pass"] == any(ranks.values()), f"{task}: det_pass flag disagrees with the detectors")
    else:
        check(row["det_pass"] == any(row[k] for k in row if k.startswith("det_rank_")), f"{task}: det_pass flag "
              "disagrees with the stored ranks")  # fmt: skip


if __name__ == "__main__":
    sys.exit(main())
