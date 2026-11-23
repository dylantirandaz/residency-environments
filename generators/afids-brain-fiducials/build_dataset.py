# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "datasets>=4.0",
#     "mdformat==1.0.0",
#     "mdformat-gfm==1.0.0",
#     "nibabel>=5.2",
#     "numpy>=2.1",
#     "pyarrow>=17.0",
#     "scipy>=1.14",
# ]
#
# [tool.uv]
# exclude-newer = "2026-11-01T00:00:00Z"
# ///
"""Build the ``afids-brain-fiducials`` dataset from the AFIDs-annotated OpenNeuro datasets ds004471 and ds004470.

A task is one T1-weighted brain MRI volume, resampled to 1 mm and cropped to 150 x 200 x 160 voxels. The answer is the
voxel position of all 32 AFIDs fiducials; the key is the released AFIDs ground truth, the mean of the raters'
placements (5 raters on LHSCPD, ds004471; 3 on SNSX, ds004470). The inputs are the two OpenNeuro snapshots (tag
1.0.1, read through OpenNeuro's public GraphQL API and S3 bucket with no login) and the AFIDs protocol text at a pinned
commit. Every file is checked against the checksum its snapshot records.

    uv run generators/afids-brain-fiducials/build_dataset.py --work-dir ~/afids-build

Downloads are cached in ``<work-dir>/downloads``, so an interrupted build resumes and a rebuild needs no network. The
dataset goes to ``<work-dir>/dataset`` (or ``--out``): the task rows as parquet under ``tasks/`` (``train`` and
``test`` splits, half of the subjects of each source in each), the dataset card and ``build_report.json``. ``--limit N`` builds a small partial
dataset (``dataset-partial``) from N subjects of each source. ``--baselines FILE`` puts the table written by
``scripts/afids-brain-fiducials/baselines.py`` into the card, ``--card-only`` re-renders the card of an existing
build, and ``--fetch-only`` stops after the downloads.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import io
import json
import math
import multiprocessing
import platform
import re
import shutil
import statistics
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import datasets
import mdformat
import nibabel
import numpy as np
import pyarrow
import pyarrow.parquet
import scipy
from scipy import ndimage

GRAPHQL = "https://openneuro.org/crn/graphql"
SOURCES = {
    "ds004471": {
        "name": "LHSCPD",
        "title": "London Health Sciences Center Parkinson's Disease Dataset",
        "scan": "1.5 T gadolinium-enhanced T1w",
        "tag": "1.0.1",
        "hexsha": "cdce94676d039b61c2f80be242f4ca06b739680c",
        "doi": "10.18112/openneuro.ds004471.v1.0.1",
        "raters_per_subject": 5,
    },
    "ds004470": {
        "name": "SNSX",
        "title": "Stereotactic Neurosurgery Dataset",
        "scan": "7 T MP2RAGE T1w",
        "tag": "1.0.1",
        "hexsha": "53f2c2caecf346b620971a5dd4672ca538441ede",
        "doi": "10.18112/openneuro.ds004470.v1.0.1",
        "raters_per_subject": 3,
    },
}
MANIFEST_SHA256 = "8942c8867db8c725cc90ff06b8aaafd791abdfc7ade9dce7c0c63167fff0b01f"
"""SHA-256 of the sorted ``path size id url`` lines of every file the build reads, over both snapshots."""
PROTOCOL_COMMIT = "d598f72a0449483dfcab6d810bb7994ce8e6b3ec"
PROTOCOL_URL = f"https://raw.githubusercontent.com/afids/afids/{PROTOCOL_COMMIT}/protocol.md"
PROTOCOL_SHA256 = "e45a8fd9230d599d77c443d3ca24570062c0a3dcf80f82d6f2cf77e73d68ff7b"
FETCH_WORKERS = 4
WORKERS = 2
SPAWN = multiprocessing.get_context("spawn")

SALT = "afids-brain-fiducials-v1"
SPLITS = ("train", "test")
"""Two splits by subject, no validation split. Within each source the subjects are ordered by
sha256(salt + ":split:" + source_id) and the first half (rounded down) goes to ``test``, the rest to ``train``."""
TASK_FILE = "brain_t1.npy"
SHAPE = (150, 200, 160)
"""Crop size in 1 mm voxels: left-right, posterior-anterior, inferior-superior."""
TOP_MARGIN_MM = 10
"""The crop's superior edge sits this far above the highest head-mask voxel (the vertex)."""
HEAD_DEPTH_MM = 120
"""The left-right and anterior-posterior crop centre is the centroid of the head mask in this many mm below the vertex,
so the neck and shoulders, which some volumes include, do not pull it down and back."""
MASK_SMOOTH_MM = 2.0
MASK_LEVEL = 0.2
"""Head mask: the largest connected part of the volume smoothed with a Gaussian of ``MASK_SMOOTH_MM`` that is above
``MASK_LEVEL`` times its 99.5th percentile, holes filled."""
BRAIN_EROSION_MM = 12
WINDOW_PERCENTILES = (1.0, 99.0)
"""Grey levels: the 1st and 99th percentile of the crop inside the head mask eroded by ``BRAIN_EROSION_MM`` (mostly
brain) map to 0 and 255. Scalp fat and enhanced vessels saturate, so grey and white matter keep their contrast."""
MIN_TOLERANCE_MM = 3.0
TOLERANCE_PERCENTILE = 95
TOLERANCE_STEP_MM = 0.5
KEY_MATCH_MM = 1e-6
"""The released ground truth counts as the rater mean where they agree to this distance. Where it does not, it must
equal the mean of all raters but one to this distance; that one placement is "left out" (``left_out_placements``)."""
K_REQUIRED = {"strict": 32}
"""Fiducials within tolerance for reward 1. Only ``strict`` is shipped: under the threshold rule no k below 32 keeps the
oracle-anchored shape prior at or below 5% (see ``k_sweep``), so a ``tasks`` config with a lower k is not offered."""
CONFIGS = tuple(K_REQUIRED)
SWEEP_KS = tuple(range(24, 33))
BLIND_PASS5_MAX = 0.01
ORACLE_PASS_MAX = 0.05
HUMAN_PASS_MIN = 0.5
KMEANS_KS = (3, 5)
KMEANS_SEEDS = 5
"""The guessable-case filter tries k-means shapes for every k here, each with this many seeds."""
KMEANS_RESTARTS = 4
KMEANS_SEED = 20261121
REDUCE = 3
"""Near-duplicate check: crops reduced by this factor in every axis before phase correlation."""
SAME_SCAN_PEAK = 0.35
"""A phase-correlation peak at or above this marks two crops as one scan (any shift)."""
SAME_SHAPE_RMS_MM = 0.5
"""Two subjects whose centred key shapes differ by less than this (RMS) are flagged as one annotation."""
ANSWER_DECIMALS = 1

# Symbol, name and the AFIDs protocol's placement notes (quoted; see ``PROTOCOL_URL``, MIT licence, (c) 2018 JC Lau).
# Left-side entries say "As in N" in the protocol; here they repeat the right-side notes. Slicer navigation steps
# are rewritten as plain references, two typos are corrected, two notes are restated in this array's anatomical terms
# (RVOH's "last visible coronal slice" and PMJ's "ventral"), and five protocol lines are left out (see
# ``VERBATIM_EXCEPTIONS`` and the README).
FIDUCIALS = (
    ("AC", "anterior commissure [midline]", ["Place at the center of the commissure"]),
    ("PC", "posterior commissure [midline]", ["Place at the center of the commissure"]),
    (
        "ICS",
        "infracollicular sulcus [midline]",
        [
            "Inferior part of sulcus of inferior colliculi at the midline junction of inferior colliculi",
            "Inferior most boundary of longitudinal intercollicular sulcus",
        ],
    ),
    (
        "PMJ",
        "pontomesencephalic junction [midline]",
        [
            "At the junction but because the junction tapers off gradually, choose the ventral/inferior/pontine side "
            "of the junction using the sagittal and coronal views (ventral here means inferior: the point lies inside "
            "the brainstem on the midline, not on its anterior surface)"
        ],
    ),
    (
        "SIPF",
        "superior interpeduncular fossa [midline]",
        [
            "Most superior axial slice showing the interpeduncular fossa",
            "Use coronal slice to help optimize location at boundary of 3rd ventricle and surrounding brain",
        ],
    ),
    (
        "RSLMS",
        "right superior lateral mesencephalic sulcus",
        [
            "Localize using axial slices; at boundary of CSF and brain",
            "Use the coronal and sagittal views to optimize the location so that this point is in the angle created "
            "in all views",
        ],
    ),
    (
        "RILMS",
        "right inferior lateral mesencephalic sulcus",
        [
            "Localize at junction between midbrain and pons first using axial slices",
            "Refine positioning using sagittal view (at the change in angle of brainstem at the PMJ)",
        ],
    ),
    (
        "CUL",
        "culmen [midline]",
        [
            "Place using the sagittal view on the mid-sagittal slice",
            "Most superior point of cerebellar vermis; one of the vermian lobules",
        ],
    ),
    (
        "IMS",
        "intermammillary sulcus [midline]",
        [
            "Place using the sagittal view",
            "Midpoint between the mamillary bodies; remember to place at the border of the grey matter",
        ],
    ),
    ("RMB", "right mammillary body", ["Place at the center of the mammillary body"]),
    (
        "PG",
        "pineal gland [midline]",
        [
            "Place in the middle of gland (use all views to correctly place this point)",
            "Occasionally the pineal gland is calcified, which makes it more difficult to find the center of the "
            "gland. Be sure to scroll back and forth in all views to find the true center point regardless of "
            "asymmetry of calcifications",
        ],
    ),
    ("RLVAC", "right lateral aspect of frontal horn on coronal section of AC", ["Defined at same coronal slice as AC"]),
    ("RLVPC", "right lateral aspect of frontal horn on coronal section of PC", ["Defined at same coronal slice as PC"]),
    (
        "GENU",
        "genu of corpus callosum [midline]",
        [
            "Place using sagittal view",
            "Optimize using coronal view as most anterior point of the corpus callosum on coronal slice",
        ],
    ),
    (
        "SPLE",
        "splenium of the corpus callosum [midline]",
        ["Place using sagittal view", "Optimize using axial view as the inferior-most point on axial section"],
    ),
    (
        "RALTH",
        "right anterolateral temporal horn",
        [
            "Place using coronal view as the anterior-most (and lateral) point of temporal horn",
            "Choose a more ventral/inferior point on the coronal view",
            "Place at the boundary of CSF and brain",
        ],
    ),
    (
        "RSAMTH",
        "right superior anteromedial temporal horn = Rhoton's right uncal recess",
        [
            "At the superior hippocampal-amygdalar transition area (HATA)",
            "Rhoton's uncal recess: \"narrow medially projecting space between hippocampal head & ventricular surface "
            'of amygdala located lateral to uncal apex"',
            "Place at the boundary of CSF and brain",
        ],
    ),
    (
        "RIAMTH",
        "right inferior anteromedial temporal horn",
        [
            "Initially place using coronal view",
            "Go to RALTH and scroll to find the most medial (and anterior) showing of the CSF",
            "Optimize using the axial view again to find the most anteromedial showing of the CSF",
        ],
    ),
    (
        "RIGO",
        "right indusium griseum origin",
        [
            "Defined on sagittal slice at takeoff from posterior hippocampus below splenium",
            "Begin on the sagittal view on the right side, scroll back and forth to find the point where the tail of "
            'the hippocampus begins to become pointed and "takeoff"',
        ],
    ),
    (
        "RVOH",
        "right ventral occipital horn",
        [
            "Defined on ventral/inferior portion of the most posterior coronal slice on which the occipital horn is "
            "visible"
        ],
    ),
    (
        "ROSF",
        "right olfactory sulcal fundus",
        [
            "Sulcal fundus = at depth of sulcus and boundary of gray matter-white matter",
            "Posterior and most superior portion visible on axial slice",
        ],
    ),
)
ORDER = (
    "AC PC ICS PMJ SIPF RSLMS LSLMS RILMS LILMS CUL IMS RMB LMB PG RLVAC LLVAC RLVPC LLVPC GENU SPLE RALTH LALTH "
    "RSAMTH LSAMTH RIAMTH LIAMTH RIGO LIGO RVOH LVOH ROSF LOSF"
).split()
"""The 32 AFIDs in protocol order (fiducial numbers 1 to 32), the order of every per-fiducial column."""


def left_side(entry: tuple[str, str, list[str]]) -> tuple[str, str, list[str]]:
    """The left-side twin of a right-side entry: "right" becomes "left" and RALTH becomes LALTH."""

    def swap(text: str) -> str:
        return text.replace("right", "left").replace("RALTH", "LALTH")

    symbol, name, notes = entry
    return "L" + symbol[1:], swap(name), [swap(n) for n in notes]


def all_fiducials() -> list[tuple[str, str, list[str]]]:
    entries = {e[0]: e for e in FIDUCIALS}
    entries |= {left_side(e)[0]: left_side(e) for e in FIDUCIALS if e[0].startswith("R") and e[0] != "RMB"}
    entries["LMB"] = ("LMB", "left mammillary body", ["Place at the center of the mammillary body"])
    return [entries[s] for s in ORDER]


DEFINITIONS = all_fiducials()
VERBATIM_EXCEPTIONS = {
    "Place using the sagittal view on the mid-sagittal slice",
    "Place using the sagittal view",
    "Place in the middle of gland (use all views to correctly place this point)",
    "Place using sagittal view",
    "Go to RALTH and scroll to find the most medial (and anterior) showing of the CSF",
    "Begin on the sagittal view on the right side, scroll back and forth to find the point where the tail of the "
    'hippocampus begins to become pointed and "takeoff"',
    "Rhoton's uncal recess: \"narrow medially projecting space between hippocampal head & ventricular surface of "
    'amygdala located lateral to uncal apex"',
    "At the junction but because the junction tapers off gradually, choose the ventral/inferior/pontine side of the "
    "junction using the sagittal and coronal views (ventral here means inferior: the point lies inside the brainstem "
    "on the midline, not on its anterior surface)",
    "Defined on ventral/inferior portion of the most posterior coronal slice on which the occipital horn is visible",
}
"""Right-side or midline notes that differ from the protocol's words (Slicer steps rewritten, a quote joined to its
label, two typos fixed, and two notes restated in this array's anatomical terms: the protocol's "last visible coronal
slice with occipital horn" is the most posterior one, where every rater placed RVOH and LVOH, and its PMJ
"ventral/inferior/pontine side" means the inferior side, inside the brainstem, where the raters and the protocol's
figure put it); every other right-side or midline note must appear verbatim in the pinned protocol."""

QUESTION = """This is a T1-weighted brain MRI volume, a uint8 array of shape 150 x 200 x 160 resampled to 1 mm \
isotropic voxels on a grid aligned with the scanner axes (the head may be tilted or rotated in it). Index i (axis 0) \
increases towards the patient's right, j (axis 1) towards anterior and k (axis 2) towards superior. Give the position \
of each of the 32 AFIDs anatomical fiducials below as voxel coordinates [i, j, k] of the array (fractional values \
allowed; one voxel is 1 mm). A fiducial counts as correct when it lies within its tolerance (Euclidean distance) of \
the reference position, the mean of {raters} trained raters' placements (in a few cases one outlying placement was \
left out of the mean); the answer passes only when all 32 do.

The raters followed the AFIDs protocol (Lau et al. 2019), whose placement notes are quoted below. They first aligned \
the volume to the line through AC and PC, with the midline plane set by AC, PC and the superior interpeduncular fossa \
(or the intermammillary sulcus), so axial, coronal and sagittal refer to that AC-PC-aligned frame and [midline] \
fiducials lie on its mid-sagittal plane. Every placement was checked in all three views, and fiducials go at the \
boundary or edge of the structure.

Fiducials (abbreviation, name, the protocol's placement notes, tolerance):
{fiducials}

End your reply with one line that gives every abbreviation above exactly once, written as shown:
Answer: {{"AC": [i, j, k], "PC": [i, j, k], ..., "LOSF": [i, j, k]}}"""


# --------------------------------------------------------------------------------------
# Sources
# --------------------------------------------------------------------------------------
def http_get(url: str, data: bytes | None = None, attempts: int = 6) -> bytes:
    """GET (or POST ``data`` as JSON) with retries and backoff."""
    headers = {"content-type": "application/json"} if data else {}
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data, headers), timeout=300) as response:
                return response.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            if attempt == attempts - 1:
                raise
            print(f"retrying {url[:100]}: {error}", flush=True)
            time.sleep(2 + 5 * attempt)
    raise AssertionError("unreachable")


def snapshot_query(dataset: str, fields: str) -> dict:
    tag = SOURCES[dataset]["tag"]
    query = f'{{ snapshot(datasetId: "{dataset}", tag: "{tag}") {{ {fields} }} }}'
    reply = json.loads(http_get(GRAPHQL, json.dumps({"query": query}).encode()))
    if "errors" in reply:
        raise RuntimeError(f"OpenNeuro GraphQL error for {dataset}: {reply['errors'][0]['message']}")
    return reply["data"]["snapshot"]


def wanted(path: str) -> bool:
    """The files the build reads: T1w images, AFIDs files and the snapshot's licence and descriptions."""
    top = {"LICENSE", "README", "CHANGES", "dataset_description.json", "participants.tsv"}
    return path in top or path.endswith(("_T1w.nii.gz", "_afids.fcsv")) or path.endswith("/dataset_description.json")


def walk(dataset: str, tree: str | None = None, prefix: str = "") -> list[dict]:
    """Every wanted file of the snapshot below ``tree`` (the root when None), with its pinned S3 URL."""
    argument = f'(tree: "{tree}")' if tree else ""
    files = snapshot_query(dataset, f"files{argument} {{ id filename size directory annexed urls }}")["files"]
    found = []
    for f in files:
        path = prefix + f["filename"]
        if f["directory"]:
            if not f["filename"].startswith("."):
                found += walk(dataset, f["id"], path + "/")
        elif wanted(path):
            (url,) = f["urls"]
            found.append({"path": path, "size": f["size"], "id": f["id"], "annexed": f["annexed"], "url": url})
    return found


def manifest_digest(manifest: dict[str, list[dict]]) -> str:
    lines = sorted(
        f"{ds}/{f['path']} {f['size']} {f['id']} {f['url']}" for ds, files in manifest.items() for f in files
    )
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def load_manifest(work: Path) -> dict[str, list[dict]]:
    """The file lists of both snapshots (cached), checked against their commit and the pinned digest."""
    cache = work / "downloads" / "manifest.json"
    if not cache.exists():
        manifest = {}
        for dataset, source in SOURCES.items():
            hexsha = snapshot_query(dataset, "hexsha")["hexsha"]
            if hexsha != source["hexsha"]:
                raise RuntimeError(f"{dataset} {source['tag']} is commit {hexsha}, not {source['hexsha']}")
            manifest[dataset] = sorted(walk(dataset), key=lambda f: f["path"])
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(manifest, indent=1))
    manifest = json.loads(cache.read_text())
    digest = manifest_digest(manifest)
    if digest != MANIFEST_SHA256:
        raise RuntimeError(f"the snapshot file lists changed: {digest} != {MANIFEST_SHA256}")
    return manifest


def checksum_problem(entry: dict, data: bytes) -> str | None:
    """Annexed files carry their SHA-256 in the annex key; the others are git blobs named by their SHA-1."""
    if len(data) != entry["size"]:
        return f"{len(data)} bytes, expected {entry['size']}"
    if entry["annexed"]:
        expected = entry["id"].split("--", 1)[1].split(".", 1)[0]
        actual = hashlib.sha256(data).hexdigest()
    else:
        expected = entry["id"]
        actual = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    return None if actual == expected else f"checksum {actual} != {expected}"


def local_path(work: Path, dataset: str, path: str) -> Path:
    return work / "downloads" / dataset / path


def fetch(work: Path, dataset: str, entry: dict) -> int:
    target = local_path(work, dataset, entry["path"])
    if target.exists():
        return 0
    data = http_get(entry["url"])
    if problem := checksum_problem(entry, data):
        raise RuntimeError(f"{dataset}/{entry['path']}: {problem}")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    partial.write_bytes(data)
    partial.rename(target)
    return len(data)


def fetch_all(work: Path, manifest: dict[str, list[dict]]) -> None:
    jobs = [(ds, e) for ds, files in manifest.items() for e in files]
    with ThreadPoolExecutor(FETCH_WORKERS) as pool:
        fetched = sum(pool.map(lambda job: fetch(work, *job), jobs))
    print(f"downloads: {len(jobs)} files, {fetched / 1e6:.0f} MB fetched now", flush=True)


def protocol_text(work: Path) -> str:
    path = work / "downloads" / "afids-protocol.md"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(http_get(PROTOCOL_URL))
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != PROTOCOL_SHA256:
        raise RuntimeError(f"{path} does not match the pinned AFIDs protocol")
    return data.decode()


def check_quotes(protocol: str) -> None:
    """Every right-side or midline note not listed in ``VERBATIM_EXCEPTIONS`` appears word for word in the protocol."""
    flat = " ".join(protocol.split())
    for symbol, _, notes in FIDUCIALS:
        for note in notes:
            if note not in VERBATIM_EXCEPTIONS and " ".join(note.split()) not in flat:
                raise RuntimeError(f"{symbol}: note not found in the AFIDs protocol: {note!r}")


# --------------------------------------------------------------------------------------
# Subjects and fiducial files
# --------------------------------------------------------------------------------------
@dataclass
class Subject:
    dataset: str
    subject: str
    image: str
    """Path of the T1w image inside the snapshot."""
    image_sha256: str
    groundtruth: np.ndarray
    """32 x 3 world RAS (mm), the released ``desc-groundtruth`` file."""
    raters: dict[str, np.ndarray]
    """Rater label -> 32 x 3 world RAS (mm)."""
    fixes: list[str]
    left_out: dict[int, str]
    """Fiducial index -> the rater whose placement the released ground truth leaves out of its mean."""

    @property
    def source_id(self) -> str:
        return f"{self.dataset}/sub-{self.subject}"


def read_fcsv(path: Path) -> tuple[np.ndarray, list[str]]:
    """The 32 points of a Slicer markups file (RAS, ``CoordinateSystem = 0``) ordered by fiducial number.

    The number is the ``label`` column. One SNSX rater file numbers its left olfactory sulcal fundus 31 instead of 32;
    a repeated number whose description names the next fiducial's side is taken as that fiducial and reported.
    """
    lines = path.read_text().splitlines()
    if "# CoordinateSystem = 0" not in lines[:3]:
        raise RuntimeError(f"{path}: not in RAS coordinates")
    points: dict[int, list[float]] = {}
    fixes = []
    for row in csv.reader(line for line in lines if line.strip() and not line.startswith("#")):
        number, description = int(row[11].strip()), row[12].strip()
        if number in points and description.lower().startswith("l ") and number + 1 not in points:
            fixes.append(f"{path.name}: second fiducial {number} ({description}) taken as {number + 1}")
            number += 1
        if number in points:
            raise RuntimeError(f"{path}: fiducial {number} appears twice")
        points[number] = [float(row[1]), float(row[2]), float(row[3])]
    if sorted(points) != list(range(1, 33)):
        raise RuntimeError(f"{path}: fiducial numbers are not 1 to 32")
    return np.array([points[n] for n in range(1, 33)]), fixes


def load_subjects(work: Path, manifest: dict[str, list[dict]]) -> list[Subject]:
    subjects = []
    for dataset, files in manifest.items():
        by_subject: dict[str, dict] = {}
        for f in files:
            if match := re.fullmatch(r"sub-(\w+?)/anat/sub-\1_.*T1w\.nii\.gz", f["path"]):
                entry = by_subject.setdefault(match.group(1), {"raters": {}})
                if "image" in entry:
                    raise RuntimeError(f"{dataset} sub-{match.group(1)} has two T1w images")
                entry["image"] = f
            elif match := re.fullmatch(
                r"derivatives/afids_(\w+)/sub-(\w+?)/anat/.*_desc-(\w+?)_afids\.fcsv", f["path"]
            ):
                kind, subject, desc = match.groups()
                entry = by_subject.setdefault(subject, {"raters": {}})
                if kind == "groundtruth":
                    entry["groundtruth"] = f["path"]
                else:
                    entry["raters"][desc] = f["path"]
        for subject, entry in sorted(by_subject.items()):
            groundtruth, fixes = read_fcsv(local_path(work, dataset, entry["groundtruth"]))
            raters = {}
            for desc, path in sorted(entry["raters"].items()):
                raters[desc], more = read_fcsv(local_path(work, dataset, path))
                fixes += more
            if len(raters) != SOURCES[dataset]["raters_per_subject"]:
                raise RuntimeError(f"{dataset} sub-{subject}: {len(raters)} rater files")
            image = entry["image"]
            sha = image["id"].split("--", 1)[1].split(".", 1)[0]
            left_out = left_out_placements(f"{dataset}/sub-{subject}", groundtruth, raters)
            subjects.append(Subject(dataset, subject, image["path"], sha, groundtruth, raters, fixes, left_out))
    return subjects


def left_out_placements(source_id: str, groundtruth: np.ndarray, raters: dict[str, np.ndarray]) -> dict[int, str]:
    """Where the released ground truth is not the mean of every rater file, it is the mean of all raters but one (the
    dataset authors dropped an outlying placement). Returns fiducial index -> that rater; anything else is an error."""
    names = sorted(raters)
    gap = np.linalg.norm(groundtruth - np.mean([raters[n] for n in names], 0), axis=1)
    found = {}
    for f in np.flatnonzero(gap > KEY_MATCH_MM):
        fits = [
            n
            for n in names
            if np.linalg.norm(groundtruth[f] - np.mean([raters[m][f] for m in names if m != n], 0)) <= KEY_MATCH_MM
        ]
        if len(fits) != 1:
            raise RuntimeError(f"{source_id} {ORDER[f]}: the ground truth is not a rater mean leaving out one rater")
        found[int(f)] = fits[0]
    return found


def tolerances(subjects: list[Subject]) -> tuple[list[float], list[float], np.ndarray]:
    """Per fiducial: the 95th percentile of the distance between one rater and the mean of the subject's other
    raters, over every rater of every subject, rounded up to 0.5 mm with a floor of 3 mm. Placements the released
    ground truth leaves out are left out here too (``nan`` in the returned errors)."""
    errors = np.array([e for s in subjects for e in leave_one_rater_out(s.raters, s.left_out).values()])
    p95 = np.nanpercentile(errors, TOLERANCE_PERCENTILE, axis=0)
    tol = np.maximum(MIN_TOLERANCE_MM, np.ceil(p95 / TOLERANCE_STEP_MM - 1e-9) * TOLERANCE_STEP_MM)
    return tol.tolist(), p95.tolist(), errors


def leave_one_rater_out(raters: dict[str, np.ndarray], left_out: dict[int, str]) -> dict[str, np.ndarray]:
    """Rater -> distance (mm) of each of its 32 points from the mean of the other raters' points. A placement in
    ``left_out`` is not compared (``nan``) and is not part of the other raters' mean."""
    names = sorted(raters)
    errors = {n: np.full(len(ORDER), np.nan) for n in names}
    for f in range(len(ORDER)):
        used = [n for n in names if left_out.get(f) != n]
        for n in used:
            errors[n][f] = np.linalg.norm(raters[n][f] - np.mean([raters[m][f] for m in used if m != n], 0))
    return errors


def loo_n_within(errors: np.ndarray, tol: np.ndarray) -> int:
    """Fiducials of one rater within tolerance of the other raters' mean; a left-out placement is not scored and
    counts as within, so only placements that were compared can fail."""
    return int(((errors <= tol + 1e-9) | np.isnan(errors)).sum())


# --------------------------------------------------------------------------------------
# Volumes
# --------------------------------------------------------------------------------------
def resample_to_mm_grid(data: np.ndarray, affine: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The volume on a 1 mm grid aligned with the world (RAS) axes whose voxel centres sit on whole millimetres and
    which covers the whole field of view; trilinear interpolation, 0 outside. Returns the grid and the world position
    of its voxel [0, 0, 0]."""
    corners = np.array([[i, j, k, 1.0] for i in (0, data.shape[0] - 1) for j in (0, data.shape[1] - 1)
                        for k in (0, data.shape[2] - 1)]) @ affine.T  # fmt: skip
    low = np.floor(corners[:, :3].min(0))
    shape = (np.ceil(corners[:, :3].max(0)) - low).astype(int) + 1
    inverse = np.linalg.inv(affine)
    grid = np.zeros(shape, np.float32)
    i, j = np.meshgrid(np.arange(shape[0]) + low[0], np.arange(shape[1]) + low[1], indexing="ij")
    for k in range(shape[2]):
        world = np.stack([i, j, np.full_like(i, low[2] + k)], 0).reshape(3, -1)
        voxel = inverse[:3, :3] @ world + inverse[:3, 3:]
        grid[:, :, k] = ndimage.map_coordinates(data, voxel, order=1, mode="constant", cval=0.0).reshape(i.shape)
    return grid, low


def head_mask(grid: np.ndarray) -> np.ndarray:
    smooth = ndimage.gaussian_filter(grid, MASK_SMOOTH_MM)
    mask = smooth > MASK_LEVEL * np.percentile(smooth, 99.5)
    labels, n = ndimage.label(mask)
    sizes = ndimage.sum(mask, labels, range(1, n + 1))
    return ndimage.binary_fill_holes(labels == 1 + int(np.argmax(sizes)))


def crop(volume: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """``SHAPE`` voxels of ``volume`` starting at voxel ``origin`` (may lie outside; zero-padded)."""
    out = np.zeros(SHAPE, volume.dtype)
    lo = np.maximum(origin, 0)
    hi = np.minimum(origin + SHAPE, volume.shape)
    if np.all(hi > lo):
        out[tuple(slice(a - o, b - o) for a, b, o in zip(lo, hi, origin))] = volume[
            tuple(slice(a, b) for a, b in zip(lo, hi))
        ]
    return out


def npy_bytes(volume: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, volume, allow_pickle=False)
    return buffer.getvalue()


def render(path: str) -> dict:
    """Resample, crop and window one T1w image. Everything here is computed from the image alone."""
    image = nibabel.load(path)
    qform, sform = image.get_qform(), image.get_sform()
    if not np.allclose(qform, sform, atol=1e-4):
        raise RuntimeError(f"{path}: qform and sform differ")
    grid, low = resample_to_mm_grid(np.asarray(image.dataobj, dtype=np.float32), image.affine)
    mask = head_mask(grid)
    voxels = np.argwhere(mask)
    top = int(voxels[:, 2].max())
    centre = voxels[voxels[:, 2] > top - HEAD_DEPTH_MM][:, :2].mean(0)
    origin = np.array(
        [
            math.floor(centre[0] + 0.5) - SHAPE[0] // 2,
            math.floor(centre[1] + 0.5) - SHAPE[1] // 2,
            top + TOP_MARGIN_MM - (SHAPE[2] - 1),
        ]  # fmt: skip
    )
    volume, inside = crop(grid, origin), crop(mask, origin)
    brain = ndimage.binary_erosion(inside, iterations=BRAIN_EROSION_MM)
    lo, hi = np.percentile(volume[brain], WINDOW_PERCENTILES)
    u8 = np.clip(np.round((volume - lo) / (hi - lo) * 255), 0, 255).astype(np.uint8)
    return {
        "npy": npy_bytes(u8),
        "origin_ras_mm": (low + origin).tolist(),
        "window": [float(lo), float(hi)],
        "head_centroid_ijk": np.argwhere(inside).mean(0).tolist(),
        "volume_head_centroid_ijk": volume_head_centroid(u8),
        "head_voxels_outside_crop": int(mask.sum() - inside.sum()),
        "source_shape": list(image.shape),
        "source_zooms_mm": [float(z) for z in image.header.get_zooms()[:3]],
        "reduced": reduced_volume(u8),
    }


def volume_head_centroid(volume: np.ndarray) -> list[float]:
    """Centroid of the head mask of the stored uint8 volume (what the agent gets) over its top ``HEAD_DEPTH_MM``:
    the crop-centring recipe applied to the task file alone."""
    voxels = np.argwhere(head_mask(volume.astype(np.float32)))
    return voxels[voxels[:, 2] > voxels[:, 2].max() - HEAD_DEPTH_MM].mean(0).tolist()


def reduced_volume(volume: np.ndarray) -> np.ndarray:
    """Mean of ``REDUCE``^3 blocks, as float32."""
    s = [n // REDUCE * REDUCE for n in volume.shape]
    v = volume[: s[0], : s[1], : s[2]].astype(np.float32)
    return v.reshape(s[0] // REDUCE, REDUCE, s[1] // REDUCE, REDUCE, s[2] // REDUCE, REDUCE).mean((1, 3, 5))


def phase_peaks(volumes: list[np.ndarray]) -> np.ndarray:
    """Peak of the normalised cross-power spectrum (phase correlation) for every pair: about 1 for one scan at any
    shift, near 0 for different scans."""
    spectra = []
    for v in volumes:
        z = (v - v.mean()) * np.outer(np.hanning(v.shape[0]), np.hanning(v.shape[1]))[:, :, None]
        spectra.append(np.fft.rfftn(z * np.hanning(v.shape[2])[None, None, :]))
    n = len(spectra)
    peaks = np.zeros((n, n))
    for a in range(n):
        for b in range(a + 1, n):
            cross = spectra[a] * np.conj(spectra[b])
            cross /= np.abs(cross) + 1e-12
            peaks[a, b] = peaks[b, a] = np.fft.irfftn(cross, s=volumes[a].shape, axes=(0, 1, 2)).max()
    return peaks


# --------------------------------------------------------------------------------------
# Blind and oracle shape policies
# --------------------------------------------------------------------------------------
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


def n_within(guess: np.ndarray, key: np.ndarray, tol: np.ndarray) -> int:
    return int((np.linalg.norm(guess - key, axis=1) <= tol + 1e-9).sum())


ANCHORS = {
    "crop": lambda case: np.zeros(3),
    "head": lambda case: np.array(case["head_centroid_ijk"]),
    "volume_head": lambda case: np.array(case["volume_head_centroid_ijk"]),
    "oracle_centroid": lambda case: np.array(case["key_ijk"]).mean(0),
    "oracle_ac": lambda case: np.array(case["key_ijk"][0]),
}
"""Where a shape is placed. ``crop``: the key shape in crop voxels, as learnt (the crop is placed from the image
alone, so this is blind); ``head``: offsets from the head-mask centroid inside the crop (``head_centroid_ijk``);
``volume_head``: offsets from the head-mask centroid of the top ``HEAD_DEPTH_MM`` computed from the stored uint8
volume, which the agent can compute itself. The two oracles are not blind: they place the shape on the case's true
fiducial centroid or its true AC."""
BLIND_ANCHORS = ("crop", "head", "volume_head")
POOLS = ("all", "source")
"""Whose keys a shape is learnt from (``prior_pool``): the train subjects, or the train subjects of the case's source
(the prompt's rater count tells the agent the source)."""
PASS5 = ("mean", "km5s0_0", "km5s0_1", "km5s0_2", "km5s0_3")
"""The five shapes of the pass@5 shape policy: the mean shape and the first four of the first k = 5 k-means run."""


def family_name(anchor: str, pool: str) -> str:
    return anchor if pool == "all" else f"{anchor}_{pool}"


def families() -> list[tuple[str, str]]:
    """(anchor, pool) of every shape family: each blind anchor with each pool, each oracle anchor over all subjects."""
    return [(a, p) for a in BLIND_ANCHORS for p in POOLS] + [(a, "all") for a in ANCHORS if a not in BLIND_ANCHORS]


def candidate_shapes(others: np.ndarray, i: int) -> dict[str, np.ndarray]:
    """The mean shape, the median shape and every k-means shape (``KMEANS_KS`` x ``KMEANS_SEEDS`` runs) of
    ``others``; ``i``, the case's position (sources in ``SOURCES`` order, subjects sorted), enters the seeds."""
    shapes = {"mean": others.mean(0), "median": np.median(others, 0)}
    for k in KMEANS_KS:
        for seed in range(KMEANS_SEEDS):
            centres = kmeans(others, k, KMEANS_SEED + 1000 * seed + i)
            shapes |= {f"km{k}s{seed}_{j}": shape for j, shape in enumerate(centres)}
    return shapes


def assign_splits(cases: list[dict]) -> None:
    """Set ``case["split"]``: per source, the first half of the subjects in salted-hash order to test, the rest to
    train, so both splits hold about half of each source."""
    for ds in SOURCES:
        ids = sorted(
            (c for c in cases if c["subject"].dataset == ds),
            key=lambda c: hashlib.sha256(f"{SALT}:split:{c['subject'].source_id}".encode()).hexdigest(),
        )
        for n, case in enumerate(ids):
            case["split"] = "test" if n < len(ids) // 2 else "train"


def prior_pool(cases: list[dict], i: int, pool: str) -> list[int]:
    """The subjects whose keys a shape prior for case ``i`` is learnt from: the train subjects (before the
    guessable-case filter) for a test case, the other train subjects for a train case (cross-fitted, leave one subject
    out within train); with ``pool == "source"`` only those of the case's source."""
    case = cases[i]
    return [
        j
        for j, other in enumerate(cases)
        if j != i
        and other["split"] == "train"
        and (pool == "all" or other["subject"].dataset == case["subject"].dataset)
    ]


def shape_scores(cases: list[dict], tol: np.ndarray) -> dict[str, list[dict[str, int]]]:
    """Per shape family, every candidate shape of the case's prior pool (``prior_pool``; relative to the anchor) placed
    on this case's anchor; fiducials within tolerance of each."""
    scores: dict[str, list[dict[str, int]]] = {}
    for anchor, pool in families():
        place = ANCHORS[anchor]
        relative = np.array([np.array(c["key_ijk"]) - place(c) for c in cases])
        family = family_name(anchor, pool)
        scores[family] = []
        for i, case in enumerate(cases):
            keep = prior_pool(cases, i, pool)
            key = np.array(case["key_ijk"])
            shapes = candidate_shapes(relative[keep], i)
            scores[family].append({name: n_within(s + place(case), key, tol) for name, s in shapes.items()})
    return scores


def k_sweep(cases: list[dict], scores: dict[str, list[dict[str, int]]]) -> dict:
    """For each k: the pass rates of every shape family (pass@1: the mean shape; pass@5: the ``PASS5`` shapes; any:
    every candidate shape) over all cases and over the test cases, and of single raters against the mean of the
    others. The rule must hold on both."""
    pairs = [n for c in cases for n in c["rater_loo_n_within"]]
    blind_families = [family_name(a, p) for a in BLIND_ANCHORS for p in POOLS]
    test = [i for i, c in enumerate(cases) if c["split"] == "test"]
    sweep = {}
    for k in SWEEP_KS:
        entry = {}
        for family, per_case in scores.items():
            entry[family] = {
                "pass1": statistics.fmean(s["mean"] >= k for s in per_case),
                "pass5": statistics.fmean(max(s[n] for n in PASS5) >= k for s in per_case),
                "any": statistics.fmean(max(s.values()) >= k for s in per_case),
                "test_pass5": statistics.fmean(max(per_case[i][n] for n in PASS5) >= k for i in test),
            }
        entry["human_loo"] = statistics.fmean(n >= k for n in pairs)
        entry["blind_pass5_max"] = max(max(entry[f]["pass5"], entry[f]["test_pass5"]) for f in blind_families)
        entry["oracle_pass5_max"] = max(
            max(entry[a]["pass5"], entry[a]["test_pass5"]) for a in ANCHORS if a.startswith("oracle")
        )
        entry["meets_rule"] = (
            entry["blind_pass5_max"] <= BLIND_PASS5_MAX
            and entry["oracle_pass5_max"] <= ORACLE_PASS_MAX
            and entry["human_loo"] > HUMAN_PASS_MIN
        )
        sweep[str(k)] = entry
    return sweep


# --------------------------------------------------------------------------------------
# Tasks
# --------------------------------------------------------------------------------------
def task_id(source_id: str) -> str:
    return hashlib.sha1(f"{SALT}:{source_id}".encode()).hexdigest()[:12]


def question(raters: int, tol_mm: list[float]) -> str:
    lines = "\n".join(
        f"- {symbol}, {name}. {'. '.join(notes)}. Tolerance {tol:g} mm."
        for (symbol, name, notes), tol in zip(DEFINITIONS, tol_mm)
    )
    return QUESTION.format(raters=raters, fiducials=lines)


def answer(key_ijk: list[list[float]]) -> str:
    return json.dumps({s: [round(c, ANSWER_DECIMALS) for c in p] for s, p in zip(ORDER, key_ijk)})


def features() -> datasets.Features:
    from datasets import Features, List, Value

    point = List(Value("float64"), length=3)
    shape32 = List(point, length=32)
    return Features(
        {
            "task_id": Value("string"),
            "source_id": Value("string"),
            "group_id": Value("string"),
            "case_id": Value("string"),
            "rank": Value("int32"),
            "question": Value("string"),
            "answer": Value("string"),
            "task_file": Value("binary"),
            "task_file_name": Value("string"),
            "shape": List(Value("int32"), length=3),
            "fiducials": List(Value("string"), length=32),
            "key_ijk": shape32,
            "tolerance_mm": List(Value("float64"), length=32),
            "k_required_strict": Value("int32"),
            "source_dataset": Value("string"),
            "source_name": Value("string"),
            "subject": Value("string"),
            "scan": Value("string"),
            "rater_ids": List(Value("string")),
            "raters_ijk": List(shape32),
            "rater_loo_n_within": List(Value("int32")),
            "rater_key_n_within": List(Value("int32")),
            "key_rater_mean_max_mm": Value("float64"),
            "key_differs_from_rater_mean": List(Value("string")),
            "rater_left_out": List(Value("string")),
            "crop_origin_ras_mm": point,
            "head_centroid_ijk": point,
            "volume_head_centroid_ijk": point,
            "intensity_window": List(Value("float64"), length=2),
            "min_key_margin_vox": Value("float64"),
            "blind_best_n_within": Value("int32"),
            "blind_best_policy": Value("string"),
            "source_file": Value("string"),
            "source_sha256": Value("string"),
            "source_shape": List(Value("int32"), length=3),
            "source_zooms_mm": List(Value("float64"), length=3),
            "task_file_sha256": Value("string"),
        }
    )


def task_row(case: dict, rank: int, tol_mm: list[float]) -> dict:
    s: Subject = case["subject"]
    key, tol = np.array(case["key_ijk"]), np.array(tol_mm)
    names = sorted(s.raters)
    return {
        "task_id": task_id(s.source_id),
        "source_id": s.source_id,
        "group_id": s.source_id,
        "case_id": s.source_id,
        "rank": rank,
        "question": question(len(names), tol_mm),
        "answer": answer(case["key_ijk"]),
        "task_file": case["render"]["npy"],
        "task_file_name": TASK_FILE,
        "shape": list(SHAPE),
        "fiducials": list(ORDER),
        "key_ijk": case["key_ijk"],
        "tolerance_mm": list(tol_mm),
        "k_required_strict": K_REQUIRED["strict"],
        "source_dataset": s.dataset,
        "source_name": SOURCES[s.dataset]["name"],
        "subject": s.subject,
        "scan": SOURCES[s.dataset]["scan"],
        "rater_ids": names,
        "raters_ijk": [case["raters_ijk"][n] for n in names],
        "rater_loo_n_within": case["rater_loo_n_within"],
        "rater_key_n_within": [n_within(np.array(case["raters_ijk"][n]), key, tol) for n in names],
        "key_rater_mean_max_mm": case["key_rater_mean_max_mm"],
        "key_differs_from_rater_mean": case["key_differs"],
        "rater_left_out": [f"{rater}:{ORDER[f]}" for f, rater in sorted(s.left_out.items())],
        "crop_origin_ras_mm": case["render"]["origin_ras_mm"],
        "head_centroid_ijk": case["head_centroid_ijk"],
        "volume_head_centroid_ijk": case["volume_head_centroid_ijk"],
        "intensity_window": case["render"]["window"],
        "min_key_margin_vox": case["min_margin"],
        "blind_best_n_within": case["blind_best_n_within"],
        "blind_best_policy": case["blind_best_policy"],
        "source_file": f"{s.dataset}/{s.image}",
        "source_sha256": s.image_sha256,
        "source_shape": case["render"]["source_shape"],
        "source_zooms_mm": case["render"]["source_zooms_mm"],
        "task_file_sha256": hashlib.sha256(case["render"]["npy"]).hexdigest(),
    }


def describe(rows: list[dict]) -> dict:
    if not rows:
        return {"tasks": 0, "cases": 0, "groups": 0}
    loo = [n for r in rows for n in r["rater_loo_n_within"]]
    return {
        "tasks": len(rows),
        "cases": len({r["case_id"] for r in rows}),
        "groups": len({r["group_id"] for r in rows}),
        "sources": dict(sorted(Counter(r["source_name"] for r in rows).items())),
        "task_file_mb": round(statistics.fmean(len(r["task_file"]) for r in rows) / 1e6, 3),
        "blind_best_n_within_max": max(r["blind_best_n_within"] for r in rows),
        "human_loo_pass_strict": round(statistics.fmean(n == 32 for n in loo), 4),
        "human_loo_pairs": len(loo),
        "min_key_margin_vox": round(min(r["min_key_margin_vox"] for r in rows), 2),
    }


def settings() -> dict:
    return {
        "salt": SALT,
        "splits": list(SPLITS),
        "task_file": TASK_FILE,
        "shape": list(SHAPE),
        "top_margin_mm": TOP_MARGIN_MM,
        "head_depth_mm": HEAD_DEPTH_MM,
        "mask_smooth_mm": MASK_SMOOTH_MM,
        "mask_level": MASK_LEVEL,
        "brain_erosion_mm": BRAIN_EROSION_MM,
        "window_percentiles": list(WINDOW_PERCENTILES),
        "min_tolerance_mm": MIN_TOLERANCE_MM,
        "tolerance_percentile": TOLERANCE_PERCENTILE,
        "tolerance_step_mm": TOLERANCE_STEP_MM,
        "key_match_mm": KEY_MATCH_MM,
        "k_required": K_REQUIRED,
        "sweep_ks": list(SWEEP_KS),
        "blind_pass5_max": BLIND_PASS5_MAX,
        "oracle_pass_max": ORACLE_PASS_MAX,
        "human_pass_min": HUMAN_PASS_MIN,
        "kmeans_ks": list(KMEANS_KS),
        "kmeans_seeds": KMEANS_SEEDS,
        "blind_anchors": list(BLIND_ANCHORS),
        "pools": list(POOLS),
        "pass5_shapes": list(PASS5),
        "kmeans_restarts": KMEANS_RESTARTS,
        "kmeans_seed": KMEANS_SEED,
        "reduce": REDUCE,
        "same_scan_peak": SAME_SCAN_PEAK,
        "same_shape_rms_mm": SAME_SHAPE_RMS_MM,
        "answer_decimals": ANSWER_DECIMALS,
        "fiducials": list(ORDER),
        "definitions": [list(d) for d in DEFINITIONS],
        "question_template": QUESTION,
    }


def run_build(work: Path, out: Path, limit: int | None, baselines: str | None) -> None:
    counts: Counter = Counter()
    manifest = load_manifest(work)
    fetch_all(work, manifest)
    check_quotes(protocol_text(work))
    subjects = load_subjects(work, manifest)
    counts["subjects_with_afids"] = len(subjects)
    fixes = [f for s in subjects for f in s.fixes]
    tol_mm, p95, loo_errors = tolerances(subjects)
    tol = np.array(tol_mm)
    tol_all_mm, p95_all, _ = tolerances([dataclasses.replace(s, left_out={}) for s in subjects])
    widened = {
        sym: {"tolerance_mm": t, "loo_p95_mm": round(p, 3)}
        for sym, t, p, mine in zip(ORDER, tol_all_mm, p95_all, tol_mm)
        if t != mine
    }
    if limit:
        subjects = [s for ds in SOURCES for s in [s for s in subjects if s.dataset == ds][:limit]]

    with ProcessPoolExecutor(WORKERS, mp_context=SPAWN) as pool:
        paths = [str(local_path(work, s.dataset, s.image)) for s in subjects]
        renders = list(pool.map(render, paths))

    excluded: dict[str, list[str]] = {}
    cases = []
    for s, r in zip(subjects, renders):
        origin = np.array(r["origin_ras_mm"])
        key = s.groundtruth - origin
        rater_mean = np.mean(list(s.raters.values()), 0)
        gap = np.linalg.norm(s.groundtruth - rater_mean, axis=1)
        all_points = np.concatenate([key] + [p - origin for p in s.raters.values()])
        margin = float(np.min(np.minimum(all_points, np.array(SHAPE) - 1 - all_points)))
        if margin < 0:
            excluded[s.source_id] = [f"a key or rater point lies {-margin:.1f} voxels outside the crop"]
            counts["dropped_point_outside_crop"] += 1
            continue
        cases.append(
            {
                "subject": s,
                "render": r,
                "key_ijk": key.tolist(),
                "raters_ijk": {n: (p - origin).tolist() for n, p in s.raters.items()},
                "head_centroid_ijk": r["head_centroid_ijk"],
                "volume_head_centroid_ijk": r["volume_head_centroid_ijk"],
                "rater_loo_n_within": [
                    loo_n_within(e, tol) for _, e in sorted(leave_one_rater_out(s.raters, s.left_out).items())
                ],
                "key_rater_mean_max_mm": float(gap.max()),
                "key_differs": [f"{ORDER[i]} {gap[i]:.2f} mm" for i in np.flatnonzero(gap > KEY_MATCH_MM)],
                "min_margin": float(np.min(np.minimum(key, np.array(SHAPE) - 1 - key))),
            }
        )
    counts["key_differs_from_rater_mean_subjects"] = sum(bool(c["key_differs"]) for c in cases)
    counts["key_differs_from_rater_mean_fiducials"] = sum(len(c["key_differs"]) for c in cases)
    counts["rater_placements_left_out"] = sum(len(s.left_out) for s in subjects)

    # Near duplicates: the same scan under two subject ids (phase correlation at any shift) or the same annotation
    # (identical centred key shapes). The first by source id is kept.
    peaks = phase_peaks([c["render"]["reduced"] for c in cases])
    centred = [np.array(c["key_ijk"]) - np.mean(c["key_ijk"], 0) for c in cases]
    kept = []
    for a, case in enumerate(cases):
        reasons = []
        for b in kept:
            rms = float(np.sqrt(((centred[a] - centred[b]) ** 2).sum(1).mean()))
            other = cases[b]["subject"].source_id
            if peaks[a, b] >= SAME_SCAN_PEAK or case["subject"].image_sha256 == cases[b]["subject"].image_sha256:
                reasons.append(f"same scan as {other} (phase peak {peaks[a, b]:.3f})")
            elif rms < SAME_SHAPE_RMS_MM:
                reasons.append(f"same annotation as {other} (key shape RMS {rms:.2f} mm)")
        if reasons:
            excluded[case["subject"].source_id] = reasons
            counts["dropped_near_duplicate"] += 1
        else:
            kept.append(a)
    off_diagonal = peaks[np.triu_indices(len(cases), 1)]
    shape_rms = [
        float(np.sqrt(((centred[a] - centred[b]) ** 2).sum(1).mean()))
        for a in range(len(cases))
        for b in range(a + 1, len(cases))
    ]
    duplicates = {
        "phase_peak_max": round(float(off_diagonal.max()), 4) if off_diagonal.size else None,
        "phase_peak_p99": round(float(np.percentile(off_diagonal, 99)), 4) if off_diagonal.size else None,
        "key_shape_rms_min_mm": round(min(shape_rms), 3) if shape_rms else None,
    }
    cases = [cases[a] for a in kept]
    counts["cases_before_blind_filter"] = len(cases)
    assign_splits(cases)

    scores = shape_scores(cases, tol)
    sweep = k_sweep(cases, scores)
    lenient = [int(k) for k, e in sweep.items() if e["meets_rule"] and int(k) < 32]
    if lenient and not limit:  # a partial build has too few subjects for the shape priors
        raise RuntimeError(f"k = {lenient[0]} meets the threshold rule; add a tasks config before building")
    tasks = []
    for i, case in enumerate(cases):
        blind = {
            f"{family_name(a, p)}_{n}": v
            for a in BLIND_ANCHORS
            for p in POOLS
            for n, v in scores[family_name(a, p)][i].items()
        }
        best = max(blind, key=lambda name: (blind[name], name))
        case["blind_best_policy"], case["blind_best_n_within"] = best, blind[best]
        if blind[best] >= min(K_REQUIRED.values()):
            excluded[case["subject"].source_id] = [f"blind {best} shape reaches {blind[best]} of 32 ({case['split']})"]
            counts["dropped_blind_guessable"] += 1
            counts[f"dropped_blind_guessable_{case['split']}"] += 1
        else:
            tasks.append(case)
    counts["tasks"] = len(tasks)

    if out.exists():
        shutil.rmtree(out)
    (out / "tasks").mkdir(parents=True)
    schema = features()
    by_split: dict[str, list[dict]] = {}
    for split in SPLITS:
        ordered = sorted(
            (c for c in tasks if c["split"] == split),
            key=lambda c: hashlib.sha256(f"{SALT}:rank:{task_id(c['subject'].source_id)}".encode()).hexdigest(),
        )
        by_split[split] = [task_row(case, rank, tol_mm) for rank, case in enumerate(ordered)]
        table = pyarrow.Table.from_pylist(
            [schema.encode_example(r) for r in by_split[split]], schema=schema.arrow_schema
        )
        pyarrow.parquet.write_table(table, out / "tasks" / f"{split}-00000-of-00001.parquet")
        print(f"wrote {split}: {len(by_split[split])} tasks", flush=True)
    rows = [r for split in SPLITS for r in by_split[split]]

    stats = {split: describe(by_split[split]) for split in SPLITS} | {"all": describe(rows)}
    stats |= {
        f"{split}_{SOURCES[ds]['name']}": describe([r for r in by_split[split] if r["source_dataset"] == ds])
        for split in SPLITS
        for ds in SOURCES
    }
    stats |= {SOURCES[ds]["name"]: describe([r for r in rows if r["source_dataset"] == ds]) for ds in SOURCES}
    report = {
        "partial": bool(limit),
        "settings": settings(),
        "sources": {
            "graphql": GRAPHQL,
            "snapshots": SOURCES,
            "manifest_sha256": MANIFEST_SHA256,
            "protocol_url": PROTOCOL_URL,
            "protocol_sha256": PROTOCOL_SHA256,
            "licence_openneuro": "CC0 (LICENSE and dataset_description.json of both snapshots)",
            "licence_afids_data": "CC BY 4.0 (README of github.com/afids/afids-data, commit 998c8df)",
            "licence_protocol": "MIT, Copyright (c) 2018 JC Lau (github.com/afids/afids)",
        },
        "counts": dict(sorted(counts.items())),
        "fcsv_fixes": fixes,
        "tolerances": {
            sym: {"tolerance_mm": t, "loo_p95_mm": round(p, 3), "loo_median_mm": round(float(m), 3)}
            for sym, t, p, m in zip(ORDER, tol_mm, p95, np.nanmedian(loo_errors, 0))
        },
        "tolerances_with_left_out_placements": widened,
        "tolerance_pairs": len(loo_errors),
        "tolerance_placements": int(np.isfinite(loo_errors).sum()),
        "k_sweep": sweep,
        "blind_best": {
            c["subject"].source_id: {
                "n_within": c["blind_best_n_within"],
                "policy": c["blind_best_policy"],
                "split": c["split"],
            }
            for c in cases
        },
        "left_out_placements": {
            s.source_id: {ORDER[f]: rater for f, rater in sorted(s.left_out.items())} for s in subjects if s.left_out
        },
        "near_duplicates": duplicates,
        "configs": {config: stats for config in CONFIGS},
        "splits": {split: sorted(r["group_id"] for r in by_split[split]) for split in SPLITS},
        "split_candidates": {
            split: sorted(c["subject"].source_id for c in cases if c["split"] == split) for split in SPLITS
        },
        "excluded": [{"source_id": c, "reasons": r} for c, r in sorted(excluded.items())],
        "source_sha256": {r["source_file"]: r["source_sha256"] for r in sorted(rows, key=lambda r: r["source_id"])},
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "nibabel": nibabel.__version__,
            "datasets": datasets.__version__,
            "pyarrow": pyarrow.__version__,
        },
    }
    (out / "build_report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    (out / "README.md").write_text(dataset_card(report, baselines))
    print(json.dumps({k: v["tasks"] for k, v in stats.items()}))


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
    ["`source_id`, `group_id`, `case_id`", "the subject, as `<OpenNeuro dataset>/sub-<id>`; one task per subject"],
    ["`rank`", "seeded order within the split; the environment serves tasks in this order"],
    ["`question`", "the exact prompt"],
    ["`answer`", "content of the expected `Answer:` line: a JSON object of the 32 key positions (0.1 voxel)"],
    ["`task_file`, `task_file_name`", "the `.npy` bytes the agent gets (uint8, 150 x 200 x 160) and its name"],
    ["`shape`", "the array shape"],
    ["`fiducials`", "the 32 AFIDs abbreviations, in the order of every per-fiducial column"],
    ["`key_ijk`", "the key `[i, j, k]` of each fiducial in voxels of the array: the released AFIDs ground truth"],
    ["`tolerance_mm`", "each fiducial's tolerance in mm (one voxel is 1 mm)"],
    ["`k_required_strict`", "fiducials needed within tolerance for reward 1 (all 32)"],
    ["`source_dataset`, `source_name`, `subject`, `scan`", "OpenNeuro dataset, its short name, subject id, scan type"],
    ["`rater_ids`, `raters_ijk`", "each rater's placements in voxels of the array"],
    [
        "`rater_loo_n_within`",
        "per rater, fiducials within tolerance of the mean of the subject's other raters (human reference); a "
        "left-out placement is not scored and counts as within",
    ],
    ["`rater_key_n_within`", "per rater, fiducials within tolerance of the key (the rater is part of the key)"],
    ["`key_rater_mean_max_mm`", "largest distance between the key and the plain mean of the rater files"],
    ["`key_differs_from_rater_mean`", "fiducials where the released ground truth leaves out an outlier placement"],
    [
        "`rater_left_out`",
        "`rater:fiducial` placements the ground truth leaves out; also left out of the tolerances and human reference",
    ],
    ["`crop_origin_ras_mm`", "world (scanner RAS) position of voxel [0, 0, 0] of the array"],
    ["`head_centroid_ijk`", "centroid of the head mask inside the crop (computed from the image alone)"],
    [
        "`volume_head_centroid_ijk`",
        "centroid of the head mask of the stored volume over its top 120 mm (computed from the task file alone)",
    ],
    ["`intensity_window`", "source intensities mapped to 0 and 255"],
    ["`min_key_margin_vox`", "smallest distance from a key to the edge of the array"],
    [
        "`blind_best_n_within`, `blind_best_policy`",
        "best shape of the guessable-case filter (train subjects' keys; for a train case the other train subjects') "
        "and its fiducials within tolerance; the policy name is frame, pool (`_source` for the same source) and shape",
    ],
    ["`source_file`, `source_sha256`", "the T1w image's path in the snapshot and the SHA-256 the snapshot records"],
    ["`source_shape`, `source_zooms_mm`", "array shape and voxel size of the source image"],
    ["`task_file_sha256`", "SHA-256 of the task file bytes"],
]

CARD_HEADER = """---
license: cc-by-4.0
language:
- en
pretty_name: afids-brain-fiducials
size_categories:
- n<1K
task_categories:
- keypoint-detection
tags:
- medical
- neuroimaging
- mri
- brain
- landmark-detection
- afids
- openneuro
- verifiers
configs:
- config_name: strict
  default: true
  data_files:
  - split: train
    path: tasks/train-*.parquet
  - split: test
    path: tasks/test-*.parquet
---
"""


def dataset_card(report: dict, baselines: str | None) -> str:
    c, s, src = report["counts"], report["settings"], report["sources"]["snapshots"]
    stats = report["configs"]["strict"]
    n = stats["all"]["tasks"]
    steps = [
        ["Subjects with a T1w image and AFIDs files (ds004471 40, ds004470 32)", "", c["subjects_with_afids"]],
        ["A key or rater point outside the crop", c.get("dropped_point_outside_crop", 0), ""],
        ["Near duplicates (same scan or same annotation)", c.get("dropped_near_duplicate", 0), ""],
        ["Cases before the guessable-case filter", "", c["cases_before_blind_filter"]],
        ["Guessable by a blind shape (32 of 32 within tolerance)", c.get("dropped_blind_guessable", 0), ""],
        ["Tasks", "", c["tasks"]],
    ]
    tolerances = [report["tolerances"][sym] for sym in s["fiducials"]]
    tolerance_rows = [
        [sym, f"{t['loo_median_mm']:.2f}", f"{t['loo_p95_mm']:.2f}", f"{t['tolerance_mm']:g}"]
        for sym, t in zip(s["fiducials"], tolerances)
    ]
    sweep_rows = []
    for k, e in report["k_sweep"].items():
        per_source = max(e[f"{a}_source"]["pass5"] for a in s["blind_anchors"])
        sweep_rows.append(
            [k]
            + [pct(e[a]["pass5"]) for a in s["blind_anchors"]]
            + [pct(per_source), pct(e["oracle_centroid"]["pass5"]), pct(e["oracle_ac"]["pass5"]), pct(e["human_loo"])]
            + ["yes" if e["meets_rule"] else "no"]
        )
    widened = report["tolerances_with_left_out_placements"]
    widened_text = ", ".join(f"{sym} {w['tolerance_mm']:g} mm" for sym, w in widened.items()) or "no change"
    source_rows = [
        [label, stats[name]["tasks"], stats[f"{name}_LHSCPD"]["tasks"], stats[f"{name}_SNSX"]["tasks"]]
        for name, label in (("train", "train"), ("test", "test"))
    ] + [["all", stats["all"]["tasks"], stats["LHSCPD"]["tasks"], stats["SNSX"]["tasks"]]]
    nt = stats["test"]["tasks"]
    dropped = {split: c.get(f"dropped_blind_guessable_{split}", 0) for split in ("train", "test")}
    excluded = "; ".join(f"`{e['source_id']}` ({e['reasons'][0]})" for e in report["excluded"]) or "none"
    differs = c.get("key_differs_from_rater_mean_fiducials", 0)
    example = question(5, [t["tolerance_mm"] for t in tolerances]).replace(
        "mean of 5 trained", "mean of <3 or 5> trained"
    )
    baseline_text = baselines.strip() if baselines else "Not computed for this build."
    dup = report["near_duplicates"]
    tols = [t["tolerance_mm"] for t in tolerances]
    body = f"""# afids-brain-fiducials

Each task is one T1-weighted brain MRI volume, given to the agent as a NumPy file (`brain_t1.npy`, uint8, 150 x 200 x
160 voxels of 1 mm). The agent gives the voxel position of all 32 AFIDs anatomical fiducials (Lau et al. 2019) as one
JSON object on an `Answer:` line. Each fiducial has a tolerance of {min(tols):g} to {max(tols):g} mm; the reward is 1
only when all 32 lie within tolerance of the key (config `strict`), else 0. One task is one subject with one answer.

The {n} tasks are split by subject into `train` ({stats["train"]["tasks"]} tasks) and `test` ({nt} tasks), with half
of each source's subjects in each and no validation split. The data is what the `afids-brain-fiducials`
[Verifiers](https://github.com/PrimeIntellect-ai/verifiers) environment serves; `test` is the benchmark. Every pass rate
below is a fixed policy or a human reference. Two 12-task pilots ran on an earlier layout of the same tasks, before
this split: 0 of 12 on the previous prompt (median 19 of 32 fiducials within tolerance, about the level of a blind shape
prior) and 0 of 12 on the current prompt (median 13). No model has been run on the current test split.

There is only one config. The threshold rule asks for the most lenient threshold k at which blind shape priors pass at
most 1% (pass@5), a shape prior placed with the true fiducial centroid or the true AC passes at most 5%, and a single
rater against the other raters passes most rater-subject pairs. No k below 32 meets it (see the sweep below): the
oracle-anchored prior passes {pct(report["k_sweep"]["31"]["oracle_pass5_max"])} at k = 31 (the higher of all
subjects and the test subjects), and a single rater
passes {pct(report["k_sweep"]["32"]["human_loo"])} at k = 32. So the dataset ships `strict` (all 32) only.

## Source and licence

- [OpenNeuro ds004471](https://doi.org/{src["ds004471"]["doi"]}), snapshot {src["ds004471"]["tag"]}: LHSCPD, 40
  patients with Parkinson's disease before deep brain stimulation surgery, {src["ds004471"]["scan"]} images, AFIDs
  placed by 5 raters on every subject.
- [OpenNeuro ds004470](https://doi.org/{src["ds004470"]["doi"]}), snapshot {src["ds004470"]["tag"]}: SNSX, 32 healthy
  participants, {src["ds004470"]["scan"]} images, AFIDs placed by 3 raters (of 9) on every subject.

Both snapshots carry `derivatives/afids_groundtruth` (the mean of the raters, the key here) and `afids_rater` (each
rater's placements), as 3D Slicer `.fcsv` files in scanner RAS coordinates. OpenNeuro lists both datasets as CC0; the
[afids-data](https://github.com/afids/afids-data) README releases the LHSCPD and SNSX images and annotations under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This derivative is released under CC BY 4.0 with
attribution. The fiducial definitions in the prompt quote the
[AFIDs protocol](https://github.com/afids/afids/blob/{PROTOCOL_COMMIT}/protocol.md) (MIT licence, Copyright (c) 2018
JC Lau). Please cite:

- Taha, A., Gilmore, G., Abbass, M. et al. Magnetic resonance imaging datasets with anatomical fiducials for quality
  control and registration. Scientific Data 10, 449 (2023). <https://doi.org/10.1038/s41597-023-02330-9>
- Lau, J.C., Parrent, A.G., Demarco, J. et al. A framework for evaluating correspondence between brain images using
  anatomical fiducials. Human Brain Mapping 40, 4163-4179 (2019). <https://doi.org/10.1002/hbm.24693>
- The two OpenNeuro datasets: <https://doi.org/{src["ds004471"]["doi"]}> and <https://doi.org/{src["ds004470"]["doi"]}>.

Changes made: each T1w image was resampled to 1 mm isotropic voxels on a grid aligned with the scanner axes (trilinear
interpolation), cropped to 150 x 200 x 160 voxels and scaled to uint8; the keys and rater placements were moved into
the voxel coordinates of the crop. Nothing was drawn on the volumes.

## The prompt

Every task uses this text; only the number of raters (5 for LHSCPD, 3 for SNSX) changes:

```text
{example}
```

The environment adds a second text part naming the file and the sandbox's tools. The definitions quote the protocol's
placement notes; left-side fiducials, which the protocol gives as "As in" or "Like in" the right side, repeat the
right-side notes. Ten notes differ from the protocol's words. Two restate the protocol's meaning in this array's
anatomical terms, and are departures from the verbatim protocol: RVOH (and so LVOH) says "the most posterior coronal
slice on which the occipital horn is visible" instead of "last visible coronal slice with occipital horn" (every rater
placed these points at the posterior tip of the horn, and "last" depends on the scroll direction, while axis 1 of the
array increases anteriorly), and PMJ adds "(ventral here means inferior: the point lies inside the brainstem on the
midline, not on its anterior surface)" to "the ventral/inferior/pontine side of the junction" (in the brainstem ventral
usually means anterior; the raters and the protocol's figure put the point inside the brainstem). Eight are edited:
3D Slicer navigation steps ("jump to AC") become plain instructions or references to another fiducial, the Rhoton
quote under RSAMTH is joined to its label, and two typos are fixed. Five lines are left out: the SIPF commentary on
deep brain stimulation, the RSAMTH note that an inferior anteromedial temporal horn also exists (RIAMTH has its own
entry), RVOH's two lines of viewing advice, and LIAMTH's own line (the prompt mirrors the RIAMTH note instead). The
builder checks that every other note appears word for word in the pinned protocol.

## How the tasks are made

1. **Sources.** The file lists of both snapshots come from OpenNeuro's GraphQL API; each file's URL carries its S3
   version id, and the list is pinned by a SHA-256. Every downloaded file is checked against the SHA-256 in its git-annex
   key or its git blob SHA-1.
1. **Fiducial files.** Points are read by their fiducial number (the `label` column; rows are often out of order).
   One rater file numbers the left olfactory sulcal fundus 31 instead of 32; its description says left, and it is read
   as 32 (`fcsv_fixes` in `build_report.json`).
1. **Key.** The released ground truth. It equals the mean of the subject's rater files to within 1e-13 mm except for
   {differs} fiducials in {c.get("key_differs_from_rater_mean_subjects", 0)} SNSX subjects, all ventral occipital horn
   points, where the authors left one rater's outlying placement (22 to 28 mm from the other two raters' points)
   out of the mean, which moves the key 7 to 9 mm from the plain mean of the three rater files
   (`key_differs_from_rater_mean`; the left-out placements are in `rater_left_out`). The prompt says that an outlying
   placement was left out in a few cases, without naming them.
1. **Volume.** The image is resampled to a 1 mm grid on whole scanner millimetres (qform and sform agree in every
   file). A head mask is the largest connected region above {s["mask_level"]:g} times the 99.5th percentile of the
   volume smoothed with a {s["mask_smooth_mm"]:g} mm Gaussian, holes filled. The crop is centred left-right and
   front-back on the centroid of the head mask in the top {s["head_depth_mm"]} mm, and its top edge sits
   {s["top_margin_mm"]} mm above the highest head-mask voxel. Grey levels: the {s["window_percentiles"][0]:g}st and
   {s["window_percentiles"][1]:g}th percentile of the crop inside the head mask eroded by {s["brain_erosion_mm"]} mm
   (mostly brain) map to 0 and 255, so scalp fat and gadolinium-enhanced vessels saturate and grey and white matter keep
   their contrast. The crop is placed from the image alone, never from the fiducials.
1. **Tolerances.** For each fiducial, the {s["tolerance_percentile"]}th percentile of the distance between one rater
   and the mean of the subject's other raters, over all {report["tolerance_pairs"]} rater-subject pairs of all
   {c["subjects_with_afids"]} subjects, rounded up to {s["tolerance_step_mm"]:g} mm, with a floor of
   {s["min_tolerance_mm"]:g} mm. The {c["rater_placements_left_out"]} placements the ground truth leaves out are left
   out here too (with them: {widened_text}).
1. **Near duplicates.** Every pair of crops, reduced {s["reduce"]} times, is phase-correlated (finds one scan at any
   shift; threshold {s["same_scan_peak"]:g}), and every pair of centred key shapes is compared (threshold
   {s["same_shape_rms_mm"]:g} mm RMS). The highest phase peak between two subjects is {dup["phase_peak_max"]} and the
   closest key shapes differ by {dup["key_shape_rms_min_mm"]} mm RMS, so nothing is removed.
1. **Split.** By subject, before the guessable-case filter: within each source the subjects are ordered by
   sha256(salt + ":split:" + source_id) and the first half (rounded down) goes to `test`, the rest to `train`. Every
   subject has one task, so the split by subject is also a split by task.
1. **Guessable-case filter.** The keys of the train subjects give the mean shape, the median shape and k-means shapes
   for k = {", ".join(map(str, s["kmeans_ks"]))} with {s["kmeans_seeds"]} seeds each, scored on every test case; a
   train case is scored with the shapes of the other train subjects (cross-fitted, leave one subject out within train).
   Each is learnt from all those subjects and again from those of the case's source (the prompt's rater count tells the
   agent the source), and placed in three frames, all computed from the image alone: crop voxels, offsets from the
   head-mask centroid inside the crop, and offsets from the head-mask centroid of the top {s["head_depth_mm"]} mm of the
   stored volume. A case is dropped when any of these shapes puts all 32 fiducials within tolerance
   ({dropped["train"]} train, {dropped["test"]} test): {excluded}.
1. **Order.** Within each split, tasks are ordered by a salted hash (`rank`).

No model took part in choosing tasks. Selection uses the annotations, the images, fixed seeds and fixed scripts only.

## Counts at every step

{table(["Step", "Removed", "Left"], steps)}

{table(["Split", "Tasks", "LHSCPD", "SNSX"], source_rows)}

Tasks, cases and subjects coincide (one task per subject). The subject list of each split is in `build_report.json`.

## Tolerances

Distance between one rater and the mean of the other raters of the same subject, over all rater-subject pairs.

{table(["Fiducial", "Median (mm)", "p95 (mm)", "Tolerance (mm)"], tolerance_rows)}

## Choosing k

Pass@5 of each policy at each threshold k on the {c["cases_before_blind_filter"]} subjects before the guessable-case
filter, with the filter's priors (train subjects' keys for a test case, the other train subjects' for a train case).
Blind: the mean shape and four k-means shapes, in crop coordinates (`crop`), on the head-mask centroid inside the crop
(`head`) or on the head-mask centroid of the stored volume (`volume head`); per source: the same, learnt from the
subjects of the case's source (the highest of the three frames). Oracle: the same shapes placed on the case's true
fiducial centroid or true AC. Human: one rater against the mean of the subject's other raters, over all rater-subject
pairs. The rule is checked on all subjects and on the test subjects alone; the table shows all subjects.

{table(["k", "Blind crop", "Blind head", "Blind volume head", "Blind per source", "Oracle centroid", "Oracle AC", "Human", "Meets rule"], sweep_rows)}

## Columns

{table(["Column", "Meaning"], COLUMN_DOCS)}

## Baselines

Recompute with `scripts/afids-brain-fiducials/baselines.py`.

{baseline_text}

## Limitations

- {nt} test tasks. Intervals on any pass rate are wide (one task is {100 / nt:.1f} points). The {stats["train"]["tasks"]}
  train tasks are few for training as well.
- The tolerances come from the rater placements of all subjects in both splits (a mild in-sample effect), and the key of each subject is the
  mean of only 3 or 5 raters. The human reference compares one rater with the mean of the other 2 or 4, which is
  noisier than the key, so it is a conservative estimate of what an expert reaches.
- The ground truth of 3 SNSX subjects leaves out one rater's ventral occipital horn placement; the tolerances and the
  human reference leave those placements out too.
- LHSCPD volumes are gadolinium-enhanced 1.5 T scans with 1.4 mm slices, often oblique, and defaced; the temporal horns
  and the mammillary bodies are harder to see there than on the 7 T SNSX volumes.
- The volume is aligned with the scanner axes, not with the AC-PC line the raters used; the agent has to find the
  AC-PC frame itself for the fiducials defined on coronal or axial slices of that frame.
- No model has been run on the current test split. Two 12-task pilots on an earlier layout of the same tasks passed 0
  of 12 each (median 19 and 13 of 32 fiducials within tolerance).
- Not for clinical use.

Built by `generators/afids-brain-fiducials/build_dataset.py`. `build_report.json` records the settings, the pinned
snapshots and protocol, the SHA-256 of every source image, the tolerances, the k sweep, every excluded subject with its
reason, and the library versions.

```python
from datasets import load_dataset

train = load_dataset("__REPO_ID__", "strict", split="train")
test = load_dataset("__REPO_ID__", "strict", split="test")
```
"""
    return CARD_HEADER + "\n" + mdformat.text(body, options={"wrap": "no"}, extensions={"gfm"})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="~/afids-build", help="Download cache and default output root.")
    parser.add_argument("--out", help="Dataset directory (default: <work-dir>/dataset, or dataset-partial).")
    parser.add_argument("--limit", type=int, help="Smoke test: only the first N subjects of each source.")
    parser.add_argument("--baselines", help="Markdown table from scripts/afids-brain-fiducials/baselines.py.")
    parser.add_argument("--card-only", action="store_true", help="Re-render the card of an existing build.")
    parser.add_argument("--fetch-only", action="store_true", help="Stop after the downloads.")
    args = parser.parse_args()
    work = Path(args.work_dir).expanduser()
    out = Path(args.out).expanduser() if args.out else work / ("dataset-partial" if args.limit else "dataset")
    baselines = Path(args.baselines).read_text() if args.baselines else None
    if args.card_only:
        report = json.loads((out / "build_report.json").read_text())
        (out / "README.md").write_text(dataset_card(report, baselines))
        return 0
    if args.fetch_only:
        fetch_all(work, load_manifest(work))
        protocol_text(work)
        return 0
    run_build(work, out, args.limit, baselines)
    return 0


if __name__ == "__main__":
    sys.exit(main())
