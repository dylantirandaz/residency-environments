"""Simple lung mask and cheap nodule detectors for ``lidc-nodule-point`` task images.

Shared by ``build_dataset.py`` (detector flags and the lung-centre guess), ``validate_dataset.py`` and
``scripts/lidc-nodule-point/baselines.py``. Everything works on what a task shows: the task JPEG, box-averaged back to
the 512 x 512 CT grid and mapped back to Hounsfield units through the lung window. A script that sees only the task
image can compute every number here.

Coordinates are ``(x, y)`` in grid pixel units with pixel centres at integers (the LIDC contour convention).
``to_canvas`` maps them to the 0-1000 answer canvas, where the grading radius is ``RADIUS``.
"""

from __future__ import annotations

import io
import math

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

WINDOW_HU = (-1350.0, 150.0)
"""Lung window of the task images: this range maps linearly to grey levels 0-255."""
GRID = 512
CANVAS = 1000.0
RADIUS = 30.0
"""Grading radius in canvas units (15.36 grid pixels)."""
TOP_K = 5
SUPPRESS = RADIUS * GRID / CANVAS
"""Candidates of one detector lie at least one grading radius apart, so a top-5 list covers five distinct places."""
AIR_HU = -400.0
MIN_LUNG_PX = 1000
"""Air components smaller than this (trachea, bronchi) are not lung."""
INNER_ERODE_PX = 3
"""In-lung detectors search the lung mask eroded by this many pixels, away from the pleural edge."""

FAMILIES = ("blob_lung", "blob_free", "component", "dot_lung", "dot_free", "log_lung", "log_free", "max_hu")
"""Detector families that set the ``det_*`` flags and the ``hard`` config. ``*_lung`` search inside the lung mask,
``*_free`` anywhere in the scanned field (they find pleural nodules that the lung mask leaves out)."""
HELD_OUT = "round_free"
"""A shape-based family kept out of the ``hard`` filter, to measure what an unseen cheap detector still finds."""

_YY, _XX = np.mgrid[0:GRID, 0:GRID]


def to_canvas(x: float, y: float) -> tuple[float, float]:
    """Grid pixel coordinates (centres at integers) to the 0-1000 canvas of the answer."""
    scale = CANVAS / GRID
    return (x + 0.5) * scale, (y + 0.5) * scale


def grid_view(jpeg: bytes) -> np.ndarray:
    """The task image as Hounsfield units on the 512 x 512 grid (float32)."""
    image = Image.open(io.BytesIO(jpeg)).convert("F").resize((GRID, GRID), Image.Resampling.BOX)
    grey = np.asarray(image, dtype=np.float32)
    low, high = WINDOW_HU
    return low + grey * np.float32((high - low) / 255.0)


def disk(radius: int) -> np.ndarray:
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    return x * x + y * y <= radius * radius


def lung_mask(hu: np.ndarray) -> np.ndarray:
    """Air regions inside the body (not touching the image border, large enough), closed and with holes filled."""
    labels, count = ndi.label(hu < AIR_HU)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    keep = sizes >= MIN_LUNG_PX
    keep[0] = False
    keep[np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))] = False
    mask = ndi.binary_closing(keep[labels], structure=disk(5))
    return ndi.binary_fill_holes(mask)


def lung_centre(lung: np.ndarray) -> tuple[float, float]:
    """Centroid of the lung mask in grid pixels; the image centre when the mask is empty."""
    if not lung.any():
        return (GRID - 1) / 2, (GRID - 1) / 2
    y, x = ndi.center_of_mass(lung)
    return float(x), float(y)


def peaks(response: np.ndarray, allowed: np.ndarray) -> list[tuple[float, float]]:
    """Up to ``TOP_K`` maxima of ``response`` inside ``allowed``, each at least ``SUPPRESS`` from the earlier ones."""
    score = np.where(allowed, response, -np.inf)
    found = []
    for _ in range(TOP_K):
        y, x = divmod(int(np.argmax(score)), GRID)
        if not np.isfinite(score[y, x]):
            break
        found.append((float(x), float(y)))
        score[(_XX - x) ** 2 + (_YY - y) ** 2 <= SUPPRESS**2] = -np.inf
    return found


def dot_response(hu: np.ndarray) -> np.ndarray:
    """Multiscale Hessian dot filter: high on bright round blobs, low on vessels (lines) and edges."""
    best = np.zeros_like(hu)
    for sigma in (1.5, 2.5, 3.5, 5.0):
        hxx = ndi.gaussian_filter(hu, sigma, order=(0, 2))
        hyy = ndi.gaussian_filter(hu, sigma, order=(2, 0))
        hxy = ndi.gaussian_filter(hu, sigma, order=(1, 1))
        half_trace = (hxx + hyy) / 2
        root = np.sqrt(((hxx - hyy) / 2) ** 2 + hxy**2)
        strong, weak = half_trace - root, half_trace + root  # strong <= weak; both negative on a bright blob
        response = np.divide(weak**2, np.abs(strong), out=np.zeros_like(hu), where=weak < 0) * sigma**2
        best = np.maximum(best, response)
    return best


def log_response(hu: np.ndarray) -> np.ndarray:
    """Multiscale scale-normalised Laplacian of Gaussian, positive on bright blobs."""
    return np.max([-(sigma**2) * ndi.gaussian_laplace(hu, sigma) for sigma in (2.0, 3.0, 4.0, 6.0)], axis=0)


def largest_components(hu: np.ndarray, inner: np.ndarray) -> list[tuple[float, float]]:
    """Centroids of the largest soft-tissue (> -300 HU) components inside the eroded lung mask."""
    soft = ndi.binary_opening((hu > -300) & inner, structure=disk(1))
    labels, count = ndi.label(soft)
    if not count:
        return []
    sizes = np.bincount(labels.ravel())[1:]
    order = np.argsort(-sizes, kind="stable")[:TOP_K] + 1
    return [(float(x), float(y)) for y, x in ndi.center_of_mass(soft, labels, order)]


def round_components(hu: np.ndarray, field: np.ndarray) -> list[tuple[float, float]]:
    """Centroids of the roundest compact solid (> -500 HU) components anywhere in the scanned field."""
    solid = ndi.binary_opening((hu > -500) & field, structure=disk(1))
    labels, count = ndi.label(solid)
    if not count:
        return []
    area = np.bincount(labels.ravel(), minlength=count + 1).astype(float)
    edge = solid & ~ndi.binary_erosion(solid)
    perimeter = np.bincount(labels[edge], minlength=count + 1).astype(float)
    ids = [i for i in range(1, count + 1) if 15 <= area[i] <= 1500]
    ids.sort(key=lambda i: (-4 * math.pi * area[i] / perimeter[i] ** 2, -area[i], i))
    return [(float(x), float(y)) for y, x in ndi.center_of_mass(solid, labels, ids[:TOP_K])] if ids else []


def detect(hu: np.ndarray, lung: np.ndarray) -> dict[str, list[tuple[float, float]]]:
    """Ranked candidate centres of every detector family (``FAMILIES`` and ``HELD_OUT``) in grid pixels."""
    inner = ndi.binary_erosion(lung, structure=disk(INNER_ERODE_PX))
    field = ndi.gaussian_filter(hu, 2.0) > WINDOW_HU[0] + 50  # everything but the black padding outside the scan
    smooth = ndi.gaussian_filter(hu, 2.0)
    dot, log = dot_response(hu), log_response(hu)
    return {
        "blob_lung": peaks(smooth, inner),
        "blob_free": peaks(smooth - ndi.gaussian_filter(hu, 8.0), field),
        "component": largest_components(hu, inner),
        "dot_lung": peaks(dot, inner),
        "dot_free": peaks(dot, field),
        "log_lung": peaks(log, inner),
        "log_free": peaks(log, field),
        "max_hu": peaks(ndi.gaussian_filter(hu, 1.0), inner),
        HELD_OUT: round_components(hu, field),
    }


def first_hit(candidates: list[tuple[float, float]], key: tuple[float, float]) -> int:
    """1-based rank of the first candidate within ``RADIUS`` canvas units of ``key`` (canvas), 0 if none."""
    for rank, (x, y) in enumerate(candidates, 1):
        if math.dist(to_canvas(x, y), key) <= RADIUS:
            return rank
    return 0


def lung_share_within(lung: np.ndarray, key: tuple[float, float]) -> float:
    """Share of lung-mask pixels whose centre lies within ``RADIUS`` of ``key``: one uniform point in the lung passes
    with this probability."""
    if not lung.any():
        return 0.0
    scale = CANVAS / GRID
    near = ((_XX + 0.5) * scale - key[0]) ** 2 + ((_YY + 0.5) * scale - key[1]) ** 2 <= RADIUS**2
    return float((near & lung).sum() / lung.sum())


def pleura_mm(lung: np.ndarray, key: tuple[float, float], spacing_mm: float) -> float:
    """Distance from the key (canvas) to the nearest pixel outside the lung mask, in mm; 0 when the key is outside."""
    scale = GRID / CANVAS
    x, y = int(math.floor(key[0] * scale)), int(math.floor(key[1] * scale))
    if not lung[y, x]:
        return 0.0
    return float(ndi.distance_transform_edt(lung)[y, x] * spacing_mm)
