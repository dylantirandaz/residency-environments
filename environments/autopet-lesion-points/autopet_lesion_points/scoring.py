"""Answer parsing and scoring for autopet-lesion-points. Pure functions with no verifiers dependency.

A reply must end with ``Answer: [[x, y], ...]`` at the start of a line; markdown emphasis (``*``, ``_``, backticks) is
ignored. The last non-empty ``Answer:`` is the answer, and everything after it must be that one JSON list of ``[x, y]``
number pairs (``[]`` is an explicit "none"). Coordinates run from 0 to 1000 across the image width and height, with
0, 0 at the top-left corner. The reward is binary: 1 if the listed points and the lesion targets match one-to-one,
none missing and none extra; 0 otherwise, including any answer that cannot be read.

A lesion target is the projected mask of one or more segmented lesions on the image (lesions that overlap, touch or lie
within about 6 mm of each other in the projection form one target). It is stored as row runs of image pixels plus its centroid. A point matches a target
when it lies within ``DILATE_MM`` of a mask pixel centre or within ``CENTROID_MM`` of the centroid.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field

MAX_ABS_VALUE = 1e300
"""Largest accepted magnitude: NaN, infinity and JSON integers too large for a float count as malformed."""

POINT_SCALE = 1000.0
DILATE_MM = 10.0
"""A point within this distance of the projected lesion mask matches it: the mask dilated by 10 mm. PET resolution is
about 5 to 7 mm (FWHM) and the masks were drawn on 2 x 2 x 3 mm voxels, so 10 mm covers the visible rim of uptake
around a drawn mask without reaching most neighbouring structures."""
CENTROID_MM = 15.0
"""A point within this distance of the target's centroid also matches. This keeps the centroid of a curved or merged
target, which can fall outside its own mask, a valid answer."""

_ANSWER = re.compile(
    r"^[ \t>#-]*(?:final[ \t]+)?answer[ \t]*:[ \t]*(.*?)(?=^[ \t>#-]*(?:final[ \t]+)?answer[ \t]*:|\Z)",
    re.IGNORECASE | re.DOTALL | re.MULTILINE,
)


@dataclass(frozen=True)
class Evaluation:
    reward: float
    metrics: dict[str, float] = field(default_factory=dict)


def answer_tail(reply: str) -> str | None:
    """The text after the last non-empty ``Answer:`` that starts a line, with ``*``, ``_`` and backticks removed."""
    tails = [t.strip() for t in _ANSWER.findall(re.sub(r"[*_`]", "", reply))]
    non_empty = [t for t in tails if t]
    return non_empty[-1] if non_empty else None


def parse_points(reply: str) -> list[tuple[float, float]] | None:
    """The ``[x, y]`` pairs of the answer, or None when the answer is missing or is not one list of number pairs."""
    tail = answer_tail(reply)
    if tail is None:
        return None
    try:
        points = json.loads(tail)
    except ValueError:
        return None
    if not isinstance(points, list) or not all(
        isinstance(point, list)
        and len(point) == 2
        and all(isinstance(c, (int, float)) and not isinstance(c, bool) and abs(c) < MAX_ABS_VALUE for c in point)
        for point in points
    ):
        return None
    return [(float(x), float(y)) for x, y in points]


def mask_distance(x: float, y: float, runs: list[list[int]]) -> float:
    """Distance in pixels from ``(x, y)`` to the nearest pixel centre of a mask given as ``[row, first, last]`` runs.

    Pixel ``(row, col)`` covers ``[col, col + 1) x [row, row + 1)``, so its centre is ``(col + 0.5, row + 0.5)``."""
    best = math.inf
    for row, first, last in runs:
        dx = max(first + 0.5 - x, 0.0, x - (last + 0.5))
        best = min(best, math.hypot(dx, row + 0.5 - y))
    return best


def hits(x: float, y: float, target: dict, mm_per_px: float) -> bool:
    """Whether image point ``(x, y)`` (pixels) matches ``target`` (``centroid_px`` and ``runs``)."""
    cx, cy = target["centroid_px"]
    if math.hypot(x - cx, y - cy) * mm_per_px <= CENTROID_MM:
        return True
    return mask_distance(x, y, target["runs"]) * mm_per_px <= DILATE_MM


def max_matching(near: list[list[int]]) -> int:
    """Size of the largest one-to-one matching; ``near[i]`` lists the targets point ``i`` matches (augmenting paths)."""
    owner: dict[int, int] = {}

    def augment(i: int, seen: set[int]) -> bool:
        for j in near[i]:
            if j not in seen:
                seen.add(j)
                if j not in owner or augment(owner[j], seen):
                    owner[j] = i
                    return True
        return False

    return sum(augment(i, set()) for i in range(len(near)))


def score_points(
    points: list[tuple[float, float]], targets: list[dict], width: int, height: int, mm_per_px: float
) -> Evaluation:
    """Reward 1 when ``points`` (0-1000 canvas) and ``targets`` match one-to-one, else 0; metrics for observability."""
    scaled = [(x * width / POINT_SCALE, y * height / POINT_SCALE) for x, y in points]
    near = [[j for j, t in enumerate(targets) if hits(x, y, t, mm_per_px)] for x, y in scaled]
    tp = max_matching(near)
    fp, fn = len(scaled) - tp, len(targets) - tp
    exact = float(fp == 0 and fn == 0)
    metrics = {
        "answered": 1.0,
        "n_predicted": float(len(scaled)),
        "n_key": float(len(targets)),
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 1.0,
    }
    return Evaluation(exact, metrics)


def score_reply(reply: str, targets: list[dict], width: int, height: int, mm_per_px: float) -> Evaluation:
    """Parse ``reply`` and score it; an unreadable answer scores 0."""
    points = parse_points(reply)
    if points is None:
        metrics = {"answered": 0.0, "n_predicted": 0.0, "n_key": float(len(targets))}
        return Evaluation(0.0, metrics | {"f1": 0.0, "precision": 0.0, "recall": 0.0})
    return score_points(points, targets, width, height, mm_per_px)
