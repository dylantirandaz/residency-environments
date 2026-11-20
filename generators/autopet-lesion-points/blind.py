"""Blind fixed point sets for ``autopet-lesion-points``: answers that ignore the image.

Shared by ``build_dataset.py`` (the guessable-case filter) and ``scripts/autopet-lesion-points/baselines.py``. A blind
policy of size n answers the same n canvas points for every image. It passes a task with n lesion targets when its
points and the targets match one-to-one under the scorer's rule (a point matches a target within ``DILATE_MM`` of its
mask or ``CENTROID_MM`` of its centroid); it can never pass a task with a different number of targets.

Search: a task's hits are one byte per lattice point, bit i set when the point matches target i. A set of n points
passes a task with n targets exactly when Hall's condition holds: every k of the points together match at least k
targets. Single points are searched exhaustively on a 5-unit lattice; sets of 2 to 8 points by coordinate ascent on a
10-unit lattice from several starts (k-means of the training centroids and a few training answers copied whole).
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree

CANVAS = 1000.0
STEP = 5.0
FIXED_SETS = 5
SWEEPS = 8
TEMPLATE_STARTS = 6

_AXIS = np.arange(0.0, CANVAS + 1e-9, STEP)
LATTICE = np.stack(np.meshgrid(_AXIS, _AXIS, indexing="xy"), -1).reshape(-1, 2)
"""(x, y) canvas points of the 5-unit lattice."""
COARSE = np.nonzero((np.round(LATTICE / STEP) % 2 == 0).all(1))[0]
"""Indices of the 10-unit sub-lattice used for sets of two or more points."""
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], np.uint8)


def lattice_hits(
    lesions: list[dict], width: int, height: int, mm_per_px: float, dilate_mm: float, centroid_mm: float
) -> np.ndarray:
    """uint8 per lattice point: bit i set when the point matches target i (the scorer's rule, vectorised)."""
    points = LATTICE * np.array([width, height]) / CANVAS
    out = np.zeros(len(LATTICE), np.uint8)
    for i, lesion in enumerate(lesions):
        near_centre = np.hypot(*(points - np.asarray(lesion["centroid_px"])).T) * mm_per_px <= centroid_mm
        centres = np.array(
            [(c + 0.5, row + 0.5) for row, first, last in lesion["runs"] for c in range(first, last + 1)]
        )
        distance, _ = cKDTree(centres).query(points, distance_upper_bound=dilate_mm / mm_per_px + 1)
        out |= ((near_centre | (distance * mm_per_px <= dilate_mm)).astype(np.uint8) << i).astype(np.uint8)
    return out


def subsets(n: int):
    for size in range(1, n + 1):
        yield from combinations(range(n), size)


def passes(chosen: np.ndarray) -> np.ndarray:
    """Per task, whether the points with hit bytes ``chosen`` (n points x tasks) match the n targets one-to-one."""
    ok = np.ones(chosen.shape[1], bool)
    for subset in subsets(len(chosen)):
        ok &= POPCOUNT[np.bitwise_or.reduce(chosen[list(subset)], axis=0)] >= len(subset)
    return ok


def replacement_counts(hits: np.ndarray, others: list[int], candidates: np.ndarray) -> np.ndarray:
    """Tasks passed by ``others`` plus each candidate point: Hall's condition with and without the candidate."""
    fixed = hits[others]
    ok = np.broadcast_to(passes(fixed), (len(candidates), hits.shape[1])).copy()
    pool = hits[candidates]
    ok &= POPCOUNT[pool] >= 1
    for subset in subsets(len(others)):
        union = np.bitwise_or.reduce(fixed[list(subset)], axis=0)
        ok &= POPCOUNT[union[None, :] | pool] >= len(subset) + 1
    return ok.sum(1)


def improve(hits: np.ndarray, start: list[int]) -> tuple[list[int], int]:
    """Coordinate ascent: replace one point at a time by the coarse lattice point that passes the most tasks."""
    current = list(start)
    best = int(passes(hits[current]).sum())
    for _ in range(SWEEPS):
        changed = False
        for slot in range(len(current)):
            counts = replacement_counts(hits, current[:slot] + current[slot + 1 :], COARSE)
            top = int(np.argmax(counts))
            if counts[top] > best:
                current[slot], best, changed = int(COARSE[top]), int(counts[top]), True
        if not changed:
            break
    return current, best


def kmeans(points: np.ndarray, n: int) -> np.ndarray:
    """Deterministic k-means: farthest-point seeds from the lowest point, then 20 Lloyd iterations."""
    centres = points[[int(np.lexsort(points.T[::-1])[0])]]
    while len(centres) < n:
        centres = np.vstack([centres, points[int(np.argmax(cKDTree(centres).query(points)[0]))]])
    for _ in range(20):
        nearest = cKDTree(centres).query(points)[1]
        centres = np.array([points[nearest == i].mean(0) if (nearest == i).any() else centres[i] for i in range(n)])
    return centres


def best_set(hits: np.ndarray, n: int, answers: list[np.ndarray]) -> list[int]:
    """A set of n lattice indices passing as many tasks (columns of ``hits``) as the search finds."""
    if n == 1:
        return [int(np.argmax((hits != 0).sum(1)))]
    snap = cKDTree(LATTICE[COARSE])
    starts = [kmeans(np.concatenate(answers), n)] + answers[:: max(1, len(answers) // TEMPLATE_STARTS)][
        :TEMPLATE_STARTS
    ]
    best, best_count = None, -1
    for start in starts:
        chosen, count = improve(hits, [int(COARSE[i]) for i in snap.query(start)[1]])
        if count > best_count:
            best, best_count = chosen, count
    return best


def fixed_sets(hits: np.ndarray, n: int, answers: list[np.ndarray]) -> list[list[int]]:
    """Up to ``FIXED_SETS`` sets, chosen greedily: each passes the most tasks the earlier ones missed. The first is the
    best single set (pass@1); all of them together are the pass@5 policy."""
    remaining = np.ones(hits.shape[1], bool)
    sets = []
    for _ in range(FIXED_SETS):
        if not remaining.any():
            break
        keep = np.nonzero(remaining)[0]
        chosen = best_set(hits[:, keep], n, [answers[i] for i in keep])
        sets.append(chosen)
        remaining &= ~passes(hits[chosen])
    return sets
