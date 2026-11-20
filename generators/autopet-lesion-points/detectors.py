"""Cheap lesion detectors for ``autopet-lesion-points`` task images.

Shared by ``build_dataset.py`` (detector flags and the ``hard`` config), ``validate_dataset.py`` and
``scripts/autopet-lesion-points/baselines.py``. Every detector works on what a task shows: the task JPEG, mapped back
to SUV through the display window. A script that sees only the task image and its pixel size can compute every number
here.

Points are ``(x, y)`` on the 0-1000 answer canvas. Image pixel ``(row, col)`` covers ``[col, col + 1) x [row, row + 1)``,
so its centre is ``(col + 0.5, row + 0.5)`` in pixel units.

Families (each a list of settings; a setting outputs one complete answer list):

- ``peaks``: the ``k`` hottest local maxima of the smoothed image, ``k`` = 1 to 8.
- ``peaks_atlas``: the same after dropping maxima inside an atlas of physiological hot spots (brain, heart, kidneys,
  bladder and others) learned on training tasks.
- ``threshold``: every connected region above an SUV threshold whose area lies within a size rule, one point per
  region at its hottest pixel.
- ``threshold_atlas``: the same after dropping regions whose hottest pixel lies in the atlas.
"""

from __future__ import annotations

import io
import math

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

SUV_WINDOW = 8.0
"""Task images map SUV 0 (white) to ``SUV_WINDOW`` and above (black) linearly onto grey levels 255 to 0."""
CANVAS = 1000.0
SMOOTH_MM = 3.0
"""Gaussian smoothing (sigma) before peak finding, about half the PET resolution."""
PEAK_WINDOW_MM = 7.5
"""A peak is the maximum of the smoothed image within this half-width."""
MIN_PEAK_SUV = 1.0
SUPPRESS_MM = 15.0
"""Kept peaks lie at least this far apart, one grading distance (10 mm dilation plus a margin) apart."""
MAX_PEAKS = 20
PEAK_KS = tuple(range(1, 9))
THRESHOLDS_SUV = (2.0, 3.0, 4.0, 5.0, 6.0, 7.0)
MAX_AREAS_MM2 = (1000.0, 4000.0)
MIN_AREA_MM2 = 30.0
FAMILIES = ("peaks", "peaks_atlas", "threshold", "threshold_atlas")
TOP = 5
"""pass@5 of a family uses its five best settings (greedy coverage on the training split)."""
ATLAS_CELLS = 50
"""The atlas is a 50 x 50 grid of cells over the 0-1000 canvas (20 units per cell)."""
ATLAS_MASS = 0.5
"""The atlas holds the densest cells that together contain half of the training false-positive peaks (smoothed)."""


def settings(family: str) -> list[str]:
    if family.startswith("peaks"):
        return [f"k{k}" for k in PEAK_KS]
    return [f"t{t:g}_a{a:g}" for t in THRESHOLDS_SUV for a in MAX_AREAS_MM2]


def suv_view(jpeg: bytes) -> np.ndarray:
    """The task image as SUV (float32), clipped at the window like the image itself."""
    grey = np.asarray(Image.open(io.BytesIO(jpeg)).convert("L"), dtype=np.float32)
    return (255.0 - grey) * np.float32(SUV_WINDOW / 255.0)


def to_canvas(row: float, col: float, shape: tuple[int, int]) -> tuple[float, float]:
    height, width = shape
    return (col + 0.5) * CANVAS / width, (row + 0.5) * CANVAS / height


def smooth(suv: np.ndarray, mm_per_px: float) -> np.ndarray:
    return ndi.gaussian_filter(suv, SMOOTH_MM / mm_per_px, mode="nearest")


def peaks(smoothed: np.ndarray, mm_per_px: float) -> list[tuple[float, float, float]]:
    """Up to ``MAX_PEAKS`` local maxima ``(x, y, suv)`` on the canvas, hottest first, ``SUPPRESS_MM`` apart."""
    size = 2 * max(1, round(PEAK_WINDOW_MM / mm_per_px)) + 1
    is_peak = (smoothed == ndi.maximum_filter(smoothed, size=size, mode="nearest")) & (smoothed >= MIN_PEAK_SUV)
    rows, cols = np.nonzero(is_peak)
    values = smoothed[rows, cols]
    order = np.lexsort((cols, rows, -values))
    kept: list[tuple[int, int, float]] = []
    limit = (SUPPRESS_MM / mm_per_px) ** 2
    for i in order:
        r, c = int(rows[i]), int(cols[i])
        if all((r - kr) ** 2 + (c - kc) ** 2 >= limit for kr, kc, _ in kept):
            kept.append((r, c, float(values[i])))
            if len(kept) == MAX_PEAKS:
                break
    return [(*to_canvas(r, c, smoothed.shape), v) for r, c, v in kept]


def regions(smoothed: np.ndarray, mm_per_px: float, threshold: float) -> list[tuple[float, float, float]]:
    """Connected regions above ``threshold``: ``(x, y, area_mm2)`` at each region's hottest pixel."""
    labels, count = ndi.label(smoothed >= threshold, structure=np.ones((3, 3)))
    if count == 0:
        return []
    index = np.arange(1, count + 1)
    areas = ndi.sum_labels(np.ones_like(smoothed), labels, index) * mm_per_px**2
    hottest = ndi.maximum_position(smoothed, labels, index)
    return [(*to_canvas(r, c, smoothed.shape), float(a)) for (r, c), a in zip(hottest, areas)]


def in_atlas(atlas: np.ndarray | None, x: float, y: float) -> bool:
    if atlas is None:
        return False
    cell = CANVAS / ATLAS_CELLS
    row, col = min(int(y // cell), ATLAS_CELLS - 1), min(int(x // cell), ATLAS_CELLS - 1)
    return bool(atlas[max(row, 0), max(col, 0)])


def outputs(jpeg: bytes, mm_per_px: float, atlas: np.ndarray | None) -> dict[str, dict[str, list[list[float]]]]:
    """Every setting's answer list for one task image: ``{family: {setting: [[x, y], ...]}}``."""
    smoothed = smooth(suv_view(jpeg), mm_per_px)
    found = peaks(smoothed, mm_per_px)
    free = [p for p in found if not in_atlas(atlas, p[0], p[1])]
    result: dict[str, dict[str, list[list[float]]]] = {family: {} for family in FAMILIES}
    for k in PEAK_KS:
        result["peaks"][f"k{k}"] = [[x, y] for x, y, _ in found[:k]]
        result["peaks_atlas"][f"k{k}"] = [[x, y] for x, y, _ in free[:k]]
    for threshold in THRESHOLDS_SUV:
        found_regions = regions(smoothed, mm_per_px, threshold)
        for max_area in MAX_AREAS_MM2:
            sized = [(x, y) for x, y, a in found_regions if MIN_AREA_MM2 <= a <= max_area]
            name = f"t{threshold:g}_a{max_area:g}"
            result["threshold"][name] = [[x, y] for x, y in sized]
            result["threshold_atlas"][name] = [[x, y] for x, y in sized if not in_atlas(atlas, x, y)]
    return result


def learn_atlas(false_peaks: list[tuple[float, float]]) -> np.ndarray:
    """Atlas cells from the canvas positions of training peaks that match no lesion."""
    cell = CANVAS / ATLAS_CELLS
    counts = np.zeros((ATLAS_CELLS, ATLAS_CELLS))
    for x, y in false_peaks:
        counts[min(int(y // cell), ATLAS_CELLS - 1), min(int(x // cell), ATLAS_CELLS - 1)] += 1
    density = ndi.gaussian_filter(counts, 1.0, mode="constant")
    order = np.argsort(-density, axis=None, kind="stable")
    cumulative = np.cumsum(density.ravel()[order])
    keep = order[: int(np.searchsorted(cumulative, ATLAS_MASS * cumulative[-1])) + 1]
    atlas = np.zeros(ATLAS_CELLS * ATLAS_CELLS, bool)
    atlas[keep] = True
    return atlas.reshape(ATLAS_CELLS, ATLAS_CELLS)


def choose(passes: dict[str, np.ndarray]) -> list[str]:
    """Up to ``TOP`` settings by greedy coverage of training tasks (``passes``: setting -> bool per task); the first
    is the single best setting. Ties go to the earlier setting."""
    names = list(passes)
    covered = np.zeros(len(next(iter(passes.values()))), bool)
    chosen: list[str] = []
    for _ in range(min(TOP, len(names))):
        gains = [int((passes[n] & ~covered).sum()) if n not in chosen else -1 for n in names]
        best = names[int(np.argmax(gains))]
        chosen.append(best)
        covered |= passes[best]
    return chosen


def atlas_to_rows(atlas: np.ndarray) -> list[str]:
    return ["".join("#" if v else "." for v in row) for row in atlas]


def atlas_from_rows(rows: list[str]) -> np.ndarray:
    return np.array([[c == "#" for c in row] for row in rows], bool)


def distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.dist(a, b)
