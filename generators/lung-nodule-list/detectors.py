"""Simple lung mask and cheap 3D nodule detectors for ``lung-nodule-list`` task volumes.

Shared by ``build_dataset.py`` (the crop, the calcified-focus zones, the detector flags and the blind guesses),
``validate_dataset.py`` (the detector flags only; it has its own lung mask) and
``scripts/lung-nodule-list/baselines.py``. Everything works on a volume of Hounsfield units in the task's axis order
``(z, y, x)`` with its voxel spacing in mm, so a script that sees only ``ct.npz`` can compute every number here.

The detectors are a scale-normalised 3D Laplacian of Gaussian (``log``) and a Hessian dot filter (``dot``, high on
round blobs and low on vessels and walls), both searched inside the lung mask. Each gives a ranked list of candidate
centres at least ``SUPPRESS_MM`` apart; a detector answer is the first k of them.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

AIR_HU = -400.0
"""Voxels below this are air (lung or outside the body)."""
MIN_SHARE_OF_LARGEST = 0.25
"""An air component counts as lung when it holds at least this share of the largest one: the two lungs, or one when
the airways join them, but not stomach or bowel gas."""
MIN_LUNG_ML = 50.0
SIGMAS_MM = (1.0, 1.5, 2.25, 3.4, 5.0)
"""Gaussian scales of the blob filters: nodules of about 3.5 to 17 mm (the LoG peaks at diameter 2 * sqrt(3) * sigma);
larger ones still respond at the largest scale."""
SUPPRESS_MM = 10.0
"""Candidates of one detector lie at least this far apart."""
MAX_CANDIDATES = 30
K_VALUES = (1, 2, 3, 5, 8)
"""A detector answer is its first k candidates, for each k here."""
FAMILIES = ("log", "dot")


def lung_mask(hu: np.ndarray, spacing_mm: tuple[float, float, float]) -> np.ndarray:
    """Air components inside the body that are large enough to be lung, with holes filled slice by slice.

    Air that touches a side face of the volume (y or x) is outside the body. The top and bottom faces are allowed,
    since a scan may stop inside the lung."""
    labels, count = ndi.label(hu < AIR_HU)
    if not count:
        return np.zeros(hu.shape, bool)
    sizes = np.bincount(labels.ravel(), minlength=count + 1).astype(float)
    sizes[0] = 0
    outside = np.unique(np.concatenate([labels[:, 0].ravel(), labels[:, -1].ravel(), labels[:, :, 0].ravel(),
                                        labels[:, :, -1].ravel()]))  # fmt: skip
    sizes[outside] = 0
    voxel_ml = float(np.prod(spacing_mm)) / 1000.0
    keep = (sizes >= MIN_SHARE_OF_LARGEST * sizes.max()) & (sizes * voxel_ml >= MIN_LUNG_ML)
    mask = keep[labels]
    for z in range(mask.shape[0]):
        if mask[z].any():
            mask[z] = ndi.binary_fill_holes(mask[z])
    return mask


def bounding_box(mask: np.ndarray) -> tuple[tuple[int, int], ...] | None:
    """Inclusive-exclusive index ranges of the mask along each axis, or None when it is empty."""
    if not mask.any():
        return None
    ranges = []
    for axis in range(3):
        other = tuple(a for a in range(3) if a != axis)
        hit = np.flatnonzero(mask.any(axis=other))
        ranges.append((int(hit[0]), int(hit[-1]) + 1))
    return tuple(ranges)


def _second_differences(smooth: np.ndarray, spacing_mm: tuple[float, float, float]) -> np.ndarray:
    """The Laplacian of ``smooth`` in HU / mm^2 by central differences (zero on the faces)."""
    out = np.zeros_like(smooth)
    for axis, step in enumerate(spacing_mm):
        lo, mid, hi = ([slice(None)] * 3 for _ in range(3))
        lo[axis], mid[axis], hi[axis] = slice(0, -2), slice(1, -1), slice(2, None)
        out[tuple(mid)] += (smooth[tuple(lo)] - 2 * smooth[tuple(mid)] + smooth[tuple(hi)]) / np.float32(step**2)
    return out


def _hessian_at(smooth: np.ndarray, point: tuple[int, int, int], spacing_mm: tuple[float, float, float]) -> np.ndarray:
    """Eigenvalues (ascending) of the Hessian of ``smooth`` at an interior voxel, by central differences."""
    z, y, x = point
    h = np.zeros((3, 3))
    for a in range(3):
        for b in range(a, 3):
            if a == b:
                e = np.zeros(3, int)
                e[a] = 1
                value = smooth[tuple(np.add(point, e))] - 2 * smooth[z, y, x] + smooth[tuple(np.subtract(point, e))]
                h[a, a] = value / spacing_mm[a] ** 2
            else:
                ea, eb = np.zeros(3, int), np.zeros(3, int)
                ea[a], eb[b] = 1, 1
                pp = smooth[tuple(np.add(point, ea + eb))]
                mm = smooth[tuple(np.subtract(point, ea + eb))]
                pm = smooth[tuple(np.add(point, ea - eb))]
                mp = smooth[tuple(np.add(point, eb - ea))]
                h[a, b] = h[b, a] = (pp + mm - pm - mp) / (4 * spacing_mm[a] * spacing_mm[b])
    return np.linalg.eigvalsh(h)


def _suppress(order: list[int], points: np.ndarray, spacing_mm: tuple[float, float, float]) -> list[int]:
    """Greedy non-maximum suppression: keep candidates in ``order`` at least ``SUPPRESS_MM`` from every kept one."""
    scale = np.asarray(spacing_mm, float)
    kept: list[int] = []
    for i in order:
        if all(np.linalg.norm((points[i] - points[j]) * scale) >= SUPPRESS_MM for j in kept):
            kept.append(i)
            if len(kept) == MAX_CANDIDATES:
                break
    return kept


def detect(
    hu: np.ndarray, spacing_mm: tuple[float, float, float], lung: np.ndarray
) -> dict[str, list[tuple[int, int, int]]]:
    """Ranked candidate centres ``(z, y, x)`` of each family in ``FAMILIES``, at most ``MAX_CANDIDATES`` each."""
    volume = hu.astype(np.float32)
    best = np.full(volume.shape, -np.inf, np.float32)
    best_scale = np.zeros(volume.shape, np.int8)
    smooths = []
    for index, sigma in enumerate(SIGMAS_MM):
        smooth = ndi.gaussian_filter(volume, [sigma / s for s in spacing_mm], mode="nearest")
        response = -np.float32(sigma**2) * _second_differences(smooth, spacing_mm)
        better = response > best
        best[better] = response[better]
        best_scale[better] = index
        smooths.append(smooth)
        del response, better
    inner = lung.copy()
    inner[[0, -1]] = False
    inner[:, [0, -1]] = False
    inner[:, :, [0, -1]] = False
    size = [max(3, 2 * round(3.0 / s) + 1) for s in spacing_mm]  # local maxima over about 6 mm
    peaks = (best == ndi.maximum_filter(best, size=size, mode="nearest")) & inner & (best > 0)
    points = np.argwhere(peaks)
    if not len(points):
        return {family: [] for family in FAMILIES}
    log_score = best[tuple(points.T)]
    top = np.argsort(-log_score, kind="stable")[:2000]
    points, log_score = points[top], log_score[top]
    dot_score = np.zeros(len(points))
    for i, point in enumerate(points):
        sigma = SIGMAS_MM[int(best_scale[tuple(point)])]
        strong, middle, weak = _hessian_at(smooths[int(best_scale[tuple(point)])], tuple(point), spacing_mm)
        if weak < 0:  # all three eigenvalues negative: a bright blob, not a tube or a sheet
            dot_score[i] = sigma**2 * weak**2 / abs(strong)
    del smooths, best
    ranked = {
        "log": _suppress(list(np.argsort(-log_score, kind="stable")), points, spacing_mm),
        "dot": _suppress([i for i in np.argsort(-dot_score, kind="stable") if dot_score[i] > 0], points, spacing_mm),
    }
    return {family: [tuple(int(c) for c in points[i]) for i in order] for family, order in ranked.items()}


def lung_centroid(lung: np.ndarray, shape: tuple[int, int, int]) -> tuple[float, float, float]:
    """Centroid of the lung mask in voxels; the volume centre when the mask is empty."""
    if not lung.any():
        return tuple((n - 1) / 2 for n in shape)
    return tuple(float(c) for c in ndi.center_of_mass(lung))
