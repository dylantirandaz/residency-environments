"""Answer parsing and scoring for afids-brain-fiducials. Pure functions with no verifiers dependency.

A reply must end with ``Answer: {"AC": [i, j, k], "PC": [i, j, k], ...}`` at the start of a line; markdown emphasis
(``*``, ``_``, backticks) is ignored. The last non-empty ``Answer:`` is the answer, and everything after it must be one
JSON object that maps fiducial abbreviations to ``[i, j, k]`` voxel coordinates of the task volume (one voxel is 1 mm).
A reply whose answer is not one JSON object scores 0; so does an answer wrapped in a fenced code block with a language
tag (```` ```json ````), since the tag is left in front of the object.

Inside the object, each of the 32 fiducials counts as within tolerance when it appears exactly once, its value is three
finite numbers and it lies within that fiducial's tolerance (Euclidean distance in mm) of the key. A missing,
duplicated or malformed fiducial counts as outside tolerance; keys that are not fiducial abbreviations are ignored.
Abbreviations are matched exactly. The reward is binary: 1 when at least ``k_required`` fiducials are within
tolerance, else 0; the ``strict`` config uses ``K_REQUIRED["strict"]``, all 32.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

MAX_ABS_VALUE = 1e300
"""Largest accepted magnitude: NaN, infinity and JSON integers too large for a float count as malformed."""

FIDUCIALS = (
    "AC", "PC", "ICS", "PMJ", "SIPF", "RSLMS", "LSLMS", "RILMS", "LILMS", "CUL", "IMS", "RMB", "LMB", "PG", "RLVAC",
    "LLVAC", "RLVPC", "LLVPC", "GENU", "SPLE", "RALTH", "LALTH", "RSAMTH", "LSAMTH", "RIAMTH", "LIAMTH", "RIGO", "LIGO",
    "RVOH", "LVOH", "ROSF", "LOSF",
)  # fmt: skip
"""The 32 AFIDs in protocol order (fiducial numbers 1 to 32), the order of the dataset's per-fiducial columns."""

MIDLINE = frozenset({"AC", "PC", "ICS", "PMJ", "SIPF", "CUL", "IMS", "PG", "GENU", "SPLE"})
"""Fiducials the protocol marks [midline]; used only for a metric."""

K_REQUIRED = {"strict": 32}
"""Fiducials that must be within tolerance for reward 1. Only ``strict`` exists: at every k below 32, a mean or
k-means shape placed on one true point (the AC or the fiducial centroid) passes more than 5% of cases (the AC 5.6% at
k = 31), so a lower threshold would reward a shape prior anchored on one point."""

MISSING_ERROR_MM = 300.0
"""The ``mean_error_mm`` metric of a reply with no usable fiducial: farther than any two points of the volume."""

_ANSWER = re.compile(
    r"^[ \t>#-]*(?:final[ \t]+)?answer[ \t]*:[ \t]*(.*?)(?=^[ \t>#-]*(?:final[ \t]+)?answer[ \t]*:|\Z)",
    re.IGNORECASE | re.DOTALL | re.MULTILINE,
)


class _Pairs(list):
    """The key-value pairs of one JSON object, in order, duplicates kept."""


@dataclass(frozen=True)
class Evaluation:
    reward: float
    metrics: dict[str, float] = field(default_factory=dict)


def answer_tail(reply: str) -> str | None:
    """The text after the last non-empty ``Answer:`` that starts a line, with ``*``, ``_`` and backticks removed."""
    tails = [t.strip() for t in _ANSWER.findall(re.sub(r"[*_`]", "", reply))]
    non_empty = [t for t in tails if t]
    return non_empty[-1] if non_empty else None


def _point(value: object) -> tuple[float, float, float] | None:
    if not isinstance(value, list) or isinstance(value, _Pairs) or len(value) != 3:
        return None
    if not all(isinstance(c, (int, float)) and not isinstance(c, bool) and abs(c) < MAX_ABS_VALUE for c in value):
        return None
    return float(value[0]), float(value[1]), float(value[2])


def parse_fiducials(reply: str) -> dict[str, tuple[float, float, float] | None] | None:
    """The answer's fiducials as ``{abbreviation: (i, j, k)}``, or None when the answer is not one JSON object.

    Only fiducial abbreviations are kept. An abbreviation given more than once, or whose value is not three finite
    numbers, maps to None; an abbreviation not given is absent.
    """
    tail = answer_tail(reply)
    if tail is None:
        return None
    try:
        pairs = json.loads(tail, object_pairs_hook=_Pairs)
    except ValueError:
        return None
    if not isinstance(pairs, _Pairs):
        return None
    counts: dict[str, int] = {}
    for name, _ in pairs:
        counts[name] = counts.get(name, 0) + 1
    return {name: _point(value) if counts[name] == 1 else None for name, value in pairs if name in FIDUCIALS}


def fiducial_errors_mm(
    fiducials: dict[str, tuple[float, float, float] | None], key: Sequence[Sequence[float]]
) -> list[float | None]:
    """Distance in mm (voxels) from each fiducial to its key, in ``FIDUCIALS`` order; None when missing or unusable."""
    errors: list[float | None] = []
    for name, gold in zip(FIDUCIALS, key, strict=True):
        point = fiducials.get(name)
        errors.append(None if point is None else math.dist(point, gold))
    return errors


def score_fiducials(
    reply: str, key: Sequence[Sequence[float]], tolerance_mm: Sequence[float], k_required: int
) -> Evaluation:
    """Reward 1 when at least ``k_required`` of the 32 fiducials lie within their tolerance of ``key``, else 0.

    ``key`` holds the 32 ``[i, j, k]`` key positions in voxels and ``tolerance_mm`` the 32 tolerances, both in
    ``FIDUCIALS`` order. The metrics say how close a failed answer was; they never enter the reward.
    """
    fiducials = parse_fiducials(reply)
    if fiducials is None:
        metrics = {"answered": 0.0, "n_valid": 0.0, "n_within": 0.0, "n_within_midline": 0.0}
        return Evaluation(0.0, metrics | {"mean_error_mm": MISSING_ERROR_MM})
    errors = fiducial_errors_mm(fiducials, key)
    within = {
        name: error is not None and error <= tolerance + 1e-9
        for name, error, tolerance in zip(FIDUCIALS, errors, tolerance_mm, strict=True)
    }
    valid = [error for error in errors if error is not None]
    n_within = sum(within.values())
    metrics = {
        "answered": 1.0,
        "n_valid": float(len(valid)),
        "n_within": float(n_within),
        "n_within_midline": float(sum(within[name] for name in MIDLINE)),
        "mean_error_mm": sum(valid) / len(valid) if valid else MISSING_ERROR_MM,
    }
    return Evaluation(float(n_within >= k_required), metrics)
