"""Answer parsing and scoring for lung-nodule-list. Pure functions with no verifiers dependency.

A reply must end with ``Answer: {"nodules": [[z, y, x], ...]}`` at the start of a line; markdown emphasis (``*``,
``_``, backticks) is ignored. The last non-empty ``Answer:`` is the answer, and everything after it must be one JSON
object whose ``"nodules"`` value is a list of ``[z, y, x]`` voxel positions in the task volume (``[]`` is an explicit
"none"). Other keys of the object are ignored. A reply whose answer is not such an object scores 0, and so does an
answer of more than ``MAX_POINTS`` points.

Distances are Euclidean in millimetres, from voxel indices scaled by the volume's spacing. A point matches a target
nodule when it lies within the target's radius of its centre (``max(8 mm, 0.75 x diameter)``), one point per target.
A point that matches no target is allowed only inside a don't-care zone (another reader mark or a calcified focus,
each with its own radius). The reward is binary: 1 when every target is matched one-to-one and every other point lies
in a don't-care zone, else 0.

The check needs no search over assignments. Call the points outside every don't-care zone the required points. The
answer passes when some matching covers every target and some matching covers every required point: by the
Mendelsohn-Dulmage theorem one matching then covers both, so every point that stays unmatched lies in a don't-care
zone.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

MAX_POINTS = 30
"""Answers with more points score 0."""
MAX_ABS_VALUE = 1e300
"""Largest accepted magnitude: NaN, infinity and JSON integers too large for a float count as malformed."""
MIN_RADIUS_MM = 8.0
RADIUS_FACTOR = 0.75
"""A target's radius is ``max(MIN_RADIUS_MM, RADIUS_FACTOR * diameter)``; don't-care zones use the same rule."""

_ANSWER = re.compile(
    r"^[ \t>#-]*(?:final[ \t]+)?answer[ \t]*:[ \t]*(.*?)(?=^[ \t>#-]*(?:final[ \t]+)?answer[ \t]*:|\Z)",
    re.IGNORECASE | re.DOTALL | re.MULTILINE,
)

Point = tuple[float, float, float]


@dataclass(frozen=True)
class Evaluation:
    reward: float
    metrics: dict[str, float] = field(default_factory=dict)


def radius_mm(diameter_mm: float | None) -> float:
    """The matching radius of a nodule or zone of this diameter (unknown diameter: the minimum)."""
    return max(MIN_RADIUS_MM, RADIUS_FACTOR * (diameter_mm or 0.0))


def answer_tail(reply: str) -> str | None:
    """The text after the last non-empty ``Answer:`` that starts a line, with ``*``, ``_`` and backticks removed."""
    tails = [t.strip() for t in _ANSWER.findall(re.sub(r"[*_`]", "", reply))]
    non_empty = [t for t in tails if t]
    return non_empty[-1] if non_empty else None


def _number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and abs(value) < MAX_ABS_VALUE


def parse_nodules(reply: str) -> list[Point] | None:
    """The answer's ``[z, y, x]`` points, or None when the answer is missing or malformed."""
    tail = answer_tail(reply)
    if tail is None:
        return None
    try:
        answer = json.loads(tail)
    except ValueError:
        return None
    if not isinstance(answer, dict) or not isinstance(answer.get("nodules"), list):
        return None
    points = answer["nodules"]
    if not all(isinstance(p, list) and len(p) == 3 and all(_number(c) for c in p) for p in points):
        return None
    return [(float(z), float(y), float(x)) for z, y, x in points]


def distance_mm(a: Sequence[float], b: Sequence[float], spacing_mm: Sequence[float]) -> float:
    return math.sqrt(sum(((p - q) * s) ** 2 for p, q, s in zip(a, b, spacing_mm, strict=True)))


def max_matching(near: list[list[int]]) -> int:
    """Size of the largest one-to-one matching; ``near[i]`` lists the targets point ``i`` may take (augmenting
    paths)."""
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
    points: list[Point],
    targets: Sequence[tuple[Sequence[float], float]],
    dont_care: Sequence[tuple[Sequence[float], float]],
    spacing_mm: Sequence[float],
) -> Evaluation:
    """Reward 1 when every target is matched one-to-one and every unmatched point lies in a don't-care zone.

    ``targets`` and ``dont_care`` hold ``(centre_zyx, radius_mm)`` pairs in voxels of the task volume; ``spacing_mm``
    is the voxel size along z, y and x. The metrics say how close a failed answer was; they never enter the reward.
    """
    near = [[j for j, (c, r) in enumerate(targets) if distance_mm(p, c, spacing_mm) <= r + 1e-9] for p in points]
    excused = [any(distance_mm(p, c, spacing_mm) <= r + 1e-9 for c, r in dont_care) for p in points]
    matched = max_matching(near)
    required = [n for n, free in zip(near, excused) if not free]
    unexplained = len(required) - max_matching(required)
    too_many = len(points) > MAX_POINTS
    passed = matched == len(targets) and unexplained == 0 and not too_many
    metrics = {
        "answered": 1.0,
        "n_points": float(len(points)),
        "n_targets": float(len(targets)),
        "n_matched": float(matched),
        "recall": matched / len(targets) if targets else 1.0,
        "n_unexplained": float(unexplained),
        "n_excused": float(sum(excused)),
        "too_many": float(too_many),
    }
    return Evaluation(float(passed), metrics)


def score_reply(
    reply: str,
    targets: Sequence[tuple[Sequence[float], float]],
    dont_care: Sequence[tuple[Sequence[float], float]],
    spacing_mm: Sequence[float],
) -> Evaluation:
    """Parse ``reply`` and score it; an unreadable answer scores 0."""
    points = parse_nodules(reply)
    if points is None:
        metrics = {"answered": 0.0, "n_points": 0.0, "n_targets": float(len(targets)), "n_matched": 0.0}
        return Evaluation(0.0, metrics | {"recall": 0.0, "n_unexplained": 0.0, "n_excused": 0.0, "too_many": 0.0})
    return score_points(points, targets, dont_care, spacing_mm)
