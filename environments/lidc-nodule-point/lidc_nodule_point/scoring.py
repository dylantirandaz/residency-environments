"""Answer parsing and scoring for lidc-nodule-point. Pure functions with no verifiers dependency.

A reply must end with ``Answer: x, y`` at the start of a line; markdown emphasis (``*``, ``_``, backticks) is ignored.
The last non-empty ``Answer:`` is the answer, and everything after it must be one point written as ``x, y``,
``[x, y]`` or ``(x, y)``. Coordinates run from 0 to 1000 across the image width and height, with 0, 0 at the top-left
corner. The reward is binary: 1 when the point lies within ``MATCH_RADIUS`` of the key (the mean of the radiologists'
contour centroids on the slice), 0 otherwise, including any answer that cannot be read.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

POINT_SCALE = 1000.0
MATCH_RADIUS = 30.0
"""Canvas units. On the 512-pixel CT slice shown at 1000 x 1000 this is 15.4 CT pixels, 10.8 mm at the median pixel
spacing of 0.70 mm. The median outline on a task slice is 7.3 mm across (6.5 mm in the ``tasks`` test split), so a point
anywhere on a nodule of median size passes, and so does one up to about two of its radii beside it. The readers'
centroids on a kept slice lie within 8 CT pixels of each other, well inside the radius. On nodules wider than about
21 mm (97 of 2,504 tasks) a point inside the outline near its edge can fail. A uniform random point passes
pi * 30^2 / 1000^2 = 0.28% of the time."""
NO_DISTANCE = math.hypot(POINT_SCALE, POINT_SCALE)
"""The ``distance`` metric of a reply without a readable answer: the canvas diagonal, farther than any real answer."""

_ANSWER = re.compile(
    r"^[ \t>#-]*(?:final[ \t]+)?answer[ \t]*:[ \t]*(.*?)(?=^[ \t>#-]*(?:final[ \t]+)?answer[ \t]*:|\Z)",
    re.IGNORECASE | re.DOTALL | re.MULTILINE,
)
_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
_POINT = re.compile(
    rf"\[\s*(?P<bx>{_NUMBER})\s*,\s*(?P<by>{_NUMBER})\s*\]"
    rf"|\(\s*(?P<px>{_NUMBER})\s*,\s*(?P<py>{_NUMBER})\s*\)"
    rf"|(?P<x>{_NUMBER})\s*,\s*(?P<y>{_NUMBER})"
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


def parse_point(reply: str) -> tuple[float, float] | None:
    """The answer's ``(x, y)``, or None when the answer is missing or is not exactly one point."""
    tail = answer_tail(reply)
    match = _POINT.fullmatch(tail) if tail is not None else None
    if match is None:
        return None
    x, y = (float(value) for value in match.groups() if value is not None)
    return x, y


def score_point(reply: str, key: tuple[float, float]) -> Evaluation:
    """Reward 1 when the answer lies within ``MATCH_RADIUS`` of ``key`` (canvas units), else 0.

    The metrics say how close a failed answer was; they never enter the reward.
    """
    point = parse_point(reply)
    if point is None:
        return Evaluation(0.0, {"answered": 0.0, "distance": NO_DISTANCE, "hit": 0.0})
    distance = math.dist(point, key)
    hit = float(distance <= MATCH_RADIUS)
    return Evaluation(hit, {"answered": 1.0, "distance": distance, "hit": hit})
