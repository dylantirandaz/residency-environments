"""Answer parsing and scoring for aariz-cephalometry. Pure functions with no verifiers dependency.

A reply must end with ``Answer: {"S": [x, y], "N": [x, y], ...}`` at the start of a line; markdown emphasis (``*``,
``_``, backticks) is ignored. The last non-empty ``Answer:`` is the answer, and everything after it must be one JSON
object that maps landmark symbols to ``[x, y]`` pixel coordinates of the task image (origin at the top-left corner,
x to the right, y down). A reply whose answer is not one JSON object scores 0; so does an answer wrapped in a fenced
code block with a language tag (```` ```json ````), since the tag is left in front of the object.

Inside the object, each of the 29 landmarks counts as within tolerance when it appears exactly once, its value is two
finite numbers and it lies within that landmark's tolerance (in mm, converted with the image's pixel size) of the key.
A missing, duplicated or malformed landmark counts as outside tolerance; keys that are not landmark symbols are
ignored. Symbols are matched exactly (``N'`` and ``Pog'`` use the ASCII apostrophe). The reward is binary: 1 when at
least ``k_required`` landmarks are within tolerance, else 0. The ``tasks`` config uses ``K_REQUIRED["tasks"]`` and the
``strict`` config ``K_REQUIRED["strict"]``.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

MAX_ABS_VALUE = 1e300
"""Largest accepted magnitude: NaN, infinity and JSON integers too large for a float count as malformed."""

SKELETAL = ("S", "N", "Or", "Po", "Co", "Ar", "R", "Go", "Me", "Gn", "Pog", "B", "A", "ANS", "PNS")
DENTAL = ("UIT", "UIA", "LIT", "LIA", "UPM", "LPM", "UMT", "LMT")
SOFT_TISSUE = ("N'", "Pn", "Sn", "Ls", "Li", "Pog'")
SYMBOLS = SKELETAL + DENTAL + SOFT_TISSUE
"""The 29 Aariz landmarks in the order of the dataset's key columns and of the prompt."""

K_REQUIRED = {"tasks": 22, "strict": 29}
"""Landmarks that must be within tolerance for reward 1. 22 of 29: on the Aariz images, a blind policy (mean, median
or k-means shapes per device group, learned on other patients) reaches 22 in 0.2% of cases (2 of 820) before the
dataset drops those cases, while the junior orthodontists' file is within tolerance of the senior file on at least 24 landmarks
in every task (and of the key on at least 26). The ``strict`` config asks for all 29."""

MISSING_ERROR_MM = 100.0
"""The ``mean_error_mm`` metric of a reply with no usable landmark: farther than any landmark in the image."""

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


def _point(value: object) -> tuple[float, float] | None:
    if not isinstance(value, list) or isinstance(value, _Pairs) or len(value) != 2:
        return None
    if not all(isinstance(c, (int, float)) and not isinstance(c, bool) and abs(c) < MAX_ABS_VALUE for c in value):
        return None
    return float(value[0]), float(value[1])


def parse_landmarks(reply: str) -> dict[str, tuple[float, float] | None] | None:
    """The answer's landmarks as ``{symbol: (x, y)}``, or None when the answer is not one JSON object.

    Only landmark symbols are kept. A symbol given more than once, or whose value is not two finite numbers, maps to
    None; a symbol not given is absent.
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
    return {name: _point(value) if counts[name] == 1 else None for name, value in pairs if name in SYMBOLS}


def landmark_errors_mm(
    landmarks: dict[str, tuple[float, float] | None], key: Sequence[Sequence[float]], pixel_size_mm: float
) -> list[float | None]:
    """Distance in mm from each landmark to its key, in ``SYMBOLS`` order; None for a missing or unusable landmark."""
    errors: list[float | None] = []
    for symbol, gold in zip(SYMBOLS, key, strict=True):
        point = landmarks.get(symbol)
        errors.append(None if point is None else math.dist(point, gold) * pixel_size_mm)
    return errors


def score_landmarks(
    reply: str,
    key: Sequence[Sequence[float]],
    tolerance_mm: Sequence[float],
    pixel_size_mm: float,
    k_required: int,
) -> Evaluation:
    """Reward 1 when at least ``k_required`` of the 29 landmarks lie within their tolerance of ``key``, else 0.

    ``key`` holds the 29 ``[x, y]`` key positions in pixels and ``tolerance_mm`` the 29 tolerances, both in ``SYMBOLS``
    order. The metrics say how close a failed answer was; they never enter the reward.
    """
    landmarks = parse_landmarks(reply)
    if landmarks is None:
        metrics = {"answered": 0.0, "n_valid": 0.0, "n_within": 0.0, "mean_error_mm": MISSING_ERROR_MM}
        metrics |= {"n_within_skeletal": 0.0, "n_within_dental": 0.0, "n_within_soft_tissue": 0.0}
        return Evaluation(0.0, metrics)
    errors = landmark_errors_mm(landmarks, key, pixel_size_mm)
    within = {
        symbol: error is not None and error <= tolerance + 1e-9
        for symbol, error, tolerance in zip(SYMBOLS, errors, tolerance_mm, strict=True)
    }
    valid = [error for error in errors if error is not None]
    n_within = sum(within.values())
    metrics = {
        "answered": 1.0,
        "n_valid": float(len(valid)),
        "n_within": float(n_within),
        "n_within_skeletal": float(sum(within[s] for s in SKELETAL)),
        "n_within_dental": float(sum(within[s] for s in DENTAL)),
        "n_within_soft_tissue": float(sum(within[s] for s in SOFT_TISSUE)),
        "mean_error_mm": sum(valid) / len(valid) if valid else MISSING_ERROR_MM,
    }
    return Evaluation(float(n_within >= k_required), metrics)
