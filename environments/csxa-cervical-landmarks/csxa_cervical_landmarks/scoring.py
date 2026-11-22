"""Answer parsing and scoring for csxa-cervical-landmarks. Pure functions with no verifiers dependency.

A reply must end with ``Answer: {"C2-BL": [x, y], "C2-BR": [x, y], ...}`` at the start of a line; markdown emphasis
(``*``, ``_``, backticks) is ignored. The last non-empty ``Answer:`` is the answer, and everything after it must be one
JSON object that maps keypoint codes to ``[x, y]`` pixel coordinates of the task image (origin at the top-left corner,
x to the right, y down). A reply whose answer is not one JSON object scores 0; so does an answer wrapped in a fenced
code block with a language tag (```` ```json ````), since the tag is left in front of the object.

Inside the object, each of the 23 keypoints counts as within tolerance when it appears exactly once, its value is two
finite numbers and it lies within that keypoint's tolerance (in mm, converted with the image's pixel size) of the key.
A missing, duplicated or malformed keypoint counts as outside tolerance; keys that are not keypoint codes are ignored.
Codes are matched exactly. The reward is binary: 1 when at least ``k_required`` keypoints are within tolerance, else
0. The one config, ``strict``, uses ``K_REQUIRED["strict"]`` = 23.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

MAX_ABS_VALUE = 1e300
"""Largest accepted magnitude: NaN, infinity and JSON integers too large for a float count as malformed."""

LEVELS = ("C3", "C4", "C5", "C6", "C7")
CORNERS = ("TL", "TR", "BL", "BR")
NAMES = ("C2-BL", "C2-BR", "C2-CEN") + tuple(f"{level}-{corner}" for level in LEVELS for corner in CORNERS)
"""The 23 CSXA keypoint codes in the order of the dataset's key columns and of the prompt: the two corners of the C2
lower endplate, the C2 centroid, then the upper (T) and lower (B) endplate corners of C3 to C7. L and R are the image
sides (left: smaller x), as in the CSXA annotation files."""

K_REQUIRED = {"strict": 23}
"""Keypoints that must be within tolerance for reward 1: all 23. A more lenient config was measured and not shipped: a
policy given the true C2 centroid and C7 posterior-inferior corner that places the mean shape between them puts at
least 21 of 23 within tolerance in about 20% of cases (see the dataset card)."""

MISSING_ERROR_MM = 100.0
"""The ``mean_error_mm`` metric of a reply with no usable keypoint: farther than any keypoint in the image."""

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


def parse_keypoints(reply: str) -> dict[str, tuple[float, float] | None] | None:
    """The answer's keypoints as ``{code: (x, y)}``, or None when the answer is not one JSON object.

    Only keypoint codes are kept. A code given more than once, or whose value is not two finite numbers, maps to None;
    a code not given is absent.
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
    return {name: _point(value) if counts[name] == 1 else None for name, value in pairs if name in NAMES}


def keypoint_errors_mm(
    keypoints: dict[str, tuple[float, float] | None], key: Sequence[Sequence[float]], pixel_size_mm: float
) -> list[float | None]:
    """Distance in mm from each keypoint to its key, in ``NAMES`` order; None for a missing or unusable keypoint."""
    errors: list[float | None] = []
    for name, gold in zip(NAMES, key, strict=True):
        point = keypoints.get(name)
        errors.append(None if point is None else math.dist(point, gold) * pixel_size_mm)
    return errors


def score_keypoints(
    reply: str,
    key: Sequence[Sequence[float]],
    tolerance_mm: Sequence[float],
    pixel_size_mm: float,
    k_required: int,
) -> Evaluation:
    """Reward 1 when at least ``k_required`` of the 23 keypoints lie within their tolerance of ``key``, else 0.

    ``key`` holds the 23 ``[x, y]`` key positions in pixels and ``tolerance_mm`` the 23 tolerances, both in ``NAMES``
    order. The metrics say how close a failed answer was; they never enter the reward.
    """
    keypoints = parse_keypoints(reply)
    if keypoints is None:
        metrics = {"answered": 0.0, "n_valid": 0.0, "n_within": 0.0, "mean_error_mm": MISSING_ERROR_MM}
        metrics |= {"n_within_left": 0.0, "n_within_right": 0.0, "c2_centroid_within": 0.0}
        return Evaluation(0.0, metrics)
    errors = keypoint_errors_mm(keypoints, key, pixel_size_mm)
    within = {
        name: error is not None and error <= tolerance + 1e-9
        for name, error, tolerance in zip(NAMES, errors, tolerance_mm, strict=True)
    }
    valid = [error for error in errors if error is not None]
    n_within = sum(within.values())
    metrics = {
        "answered": 1.0,
        "n_valid": float(len(valid)),
        "n_within": float(n_within),
        "n_within_left": float(sum(within[n] for n in NAMES if n.endswith("L"))),
        "n_within_right": float(sum(within[n] for n in NAMES if n.endswith("R"))),
        "c2_centroid_within": float(within["C2-CEN"]),
        "mean_error_mm": sum(valid) / len(valid) if valid else MISSING_ERROR_MM,
    }
    return Evaluation(float(n_within >= k_required), metrics)
