"""Answer parsing and scoring for calcium-spike-events. Pure functions with no verifiers dependency.

A reply must end with ``Answer: [t1, t2, ...]`` at the start of a line; markdown emphasis (``*``, ``_``, backticks) is
ignored. The last non-empty ``Answer:`` is the answer, and everything after it must be one JSON list of numbers: the
onset time of every spike event in seconds on the file's ``time_s`` axis, in any order. The reward is binary: 1 if the
listed times and the key events pair one-to-one within ``TOLERANCE_S`` with none missing and none extra; 0 otherwise,
including any answer that cannot be read unambiguously.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

MAX_ABS_VALUE = 1e300
"""Largest accepted magnitude: NaN, infinity and JSON integers too large for a float count as malformed."""

TOLERANCE_S = 0.05
"""Largest allowed difference between a listed time and the key event it pairs with. The fluorescence of these
indicators reaches half its single-spike peak within about one frame (8.2 ms) of the spike, so a careful onset estimate
lands within tens of ms. Key events are at least 100 ms apart by construction, twice this window, so pairing is
unambiguous."""
ROUNDING_S = 1e-6
"""Slack for floating-point rounding: key times come from 50 kHz spike times, answers are decimals."""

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


def parse_times(reply: str) -> list[float] | None:
    """The listed times, or None when the answer is missing or is not exactly one JSON list of finite numbers."""
    tail = answer_tail(reply)
    if tail is None:
        return None
    try:
        times = json.loads(tail)
    except ValueError:
        return None
    if not isinstance(times, list) or not all(
        isinstance(t, (int, float)) and not isinstance(t, bool) and abs(t) < MAX_ABS_VALUE for t in times
    ):
        return None
    return [float(t) for t in times]


def matched(predicted: list[float], key: list[float], tolerance: float) -> int:
    """Size of the largest one-to-one matching with every pair within ``tolerance``.

    On a line a greedy pass over both sorted lists is optimal: each time may only pair with key events in a window
    around it, and the windows are ordered like the times.
    """
    p, k = sorted(predicted), sorted(key)
    i = j = pairs = 0
    while i < len(p) and j < len(k):
        if abs(p[i] - k[j]) <= tolerance:
            pairs, i, j = pairs + 1, i + 1, j + 1
        elif p[i] < k[j]:
            i += 1
        else:
            j += 1
    return pairs


def score_events(reply: str, key_s: list[float]) -> Evaluation:
    """Reward 1 when every key event is matched within the tolerance and nothing else is listed, else 0.

    Metrics never enter the reward: whether the reply parsed, how many times were listed and how many events the key
    holds, and the F1, precision and recall of a one-to-one matching within the tolerance.
    """
    predicted = parse_times(reply)
    n_key = float(len(key_s))
    if predicted is None:
        return Evaluation(
            0.0, {"answered": 0.0, "n_predicted": 0.0, "n_key": n_key, "f1": 0.0, "precision": 0.0, "recall": 0.0}
        )
    tp = matched(predicted, key_s, TOLERANCE_S + ROUNDING_S)
    metrics = {
        "answered": 1.0,
        "n_predicted": float(len(predicted)),
        "n_key": n_key,
        "f1": 2 * tp / (len(predicted) + len(key_s)) if predicted or key_s else 1.0,
        "precision": tp / len(predicted) if predicted else 0.0,
        "recall": tp / len(key_s) if key_s else 1.0,
    }
    reward = float(tp == len(key_s) == len(predicted))
    return Evaluation(reward, metrics)
