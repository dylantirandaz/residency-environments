"""Answer parsing and scoring for covid-lesion-box. Pure functions with no verifiers dependency.

A reply must end with ``Answer: x0, y0, x1, y1`` at the start of a line; markdown emphasis (``*``, ``_``, backticks)
is ignored. The last non-empty ``Answer:`` is the answer, and everything after it must be the four numbers in ASCII
digits, bare or inside one pair of square or round brackets. Coordinates run from 0 to 1000 across the image width (x)
and height (y) from the top-left corner, and the box is given as its top-left then bottom-right corner, so x0 < x1 and
y0 < y1. Any other answer, reversed corners included, cannot be read and scores 0. The reward is binary: 1 if the
box overlaps the key box with an intersection over union of at least ``IOU_THRESHOLD``, else 0.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

BOX_SCALE = 1000.0
"""Answers and key boxes are given on a 0-1000 canvas across the image width and height."""
IOU_THRESHOLD = 0.5
"""The COVID-19-20 challenge reports a human inter-observer Dice of 0.70 +/- 0.17 on these masks, so a stricter overlap
would fail correct readers; at 0.5 the best fixed box learned on other patients passes 3 to 7% of unfiltered slices,
and the dataset drops every slice that such a box passes."""

_ANSWER = re.compile(
    r"^[ \t>#-]*(?:final[ \t]+)?answer[ \t]*:[ \t]*(.*?)(?=^[ \t>#-]*(?:final[ \t]+)?answer[ \t]*:|\Z)",
    re.IGNORECASE | re.DOTALL | re.MULTILINE,
)
_NUMBER = r"\s*([0-9]+(?:\.[0-9]+)?|\.[0-9]+)\s*"
r"""One coordinate: ASCII digits only. Midog's pattern uses ``\d``, which in Python also matches fullwidth and other
Unicode decimal digits that ``float()`` accepts; the prompt asks for plain numbers, so those replies score 0 here."""
_FOUR = ",".join([_NUMBER] * 4)
_BOX = re.compile(rf"\[{_FOUR}\]|\({_FOUR}\)|{_FOUR}")


@dataclass(frozen=True)
class Evaluation:
    reward: float
    metrics: dict[str, float] = field(default_factory=dict)


def answer_tail(reply: str) -> str | None:
    """The text after the last non-empty ``Answer:`` that starts a line, with ``*``, ``_`` and backticks removed."""
    tails = [t.strip() for t in _ANSWER.findall(re.sub(r"[*_`]", "", reply))]
    non_empty = [t for t in tails if t]
    return non_empty[-1] if non_empty else None


def parse_box(reply: str) -> tuple[float, float, float, float] | None:
    """The answer box ``(x0, y0, x1, y1)``, or None when it is missing, malformed, off the canvas or reversed."""
    tail = answer_tail(reply)
    if tail is None:
        return None
    match = _BOX.fullmatch(tail)
    if match is None:
        return None
    x0, y0, x1, y1 = (float(v) for v in match.groups() if v is not None)
    if not all(math.isfinite(v) and 0.0 <= v <= BOX_SCALE for v in (x0, y0, x1, y1)):
        return None
    if not (x0 < x1 and y0 < y1):
        return None
    return x0, y0, x1, y1


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Intersection over union of two boxes given as ``(x0, y0, x1, y1)`` with x0 < x1 and y0 < y1."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(0.0, width) * max(0.0, height)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union


def score_box(reply: str, key: tuple[float, float, float, float]) -> Evaluation:
    """Reward is 1 when the answer box overlaps ``key`` (canvas units) with IoU >= ``IOU_THRESHOLD``, else 0.

    The metrics (whether the reply parsed, the IoU reached) say how close a failed answer was; they never enter the
    reward.
    """
    box = parse_box(reply)
    if box is None:
        return Evaluation(0.0, {"answered": 0.0, "iou": 0.0})
    overlap = iou(box, key)
    return Evaluation(float(overlap >= IOU_THRESHOLD), {"answered": 1.0, "iou": overlap})
