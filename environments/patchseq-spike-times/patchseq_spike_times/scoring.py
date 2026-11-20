"""Answer parsing and scoring for patchseq-spike-times. Pure functions with no verifiers dependency.

A reply must end with ``Answer: [t1, t2, ...]`` at the start of a line; markdown emphasis (``*``, ``_``, backticks) is
ignored. The last non-empty ``Answer:`` is the answer, and everything after it must be one JSON list of numbers: the
times of the action-potential peaks in ms on the plot's time axis, in any order. The reward is binary: 1 if the list
has exactly as many times as the key and, after sorting both, every pair differs by at most ``TOLERANCE_MS``; 0
otherwise, including any answer that cannot be read unambiguously.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field

TOLERANCE_MS = 3.0
"""Largest allowed difference between a listed time and the key spike it pairs with. In kept sweeps the three spike
detectors that set the key agree within 1.5 ms and spikes are at least 10 ms apart, so sorted pairing is unambiguous.
Wider windows let templates pass: real trains of other mice, aligned on the first and last spike, pass 42% of the test
tasks at 5 ms and 83% at 10 ms (``scripts/patchseq-spike-times/baselines.py``)."""
ROUNDING_MS = 1e-6
"""Slack for floating-point rounding: key times are sample indices divided by 25 samples/ms, answers are decimals."""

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
        isinstance(t, (int, float)) and not isinstance(t, bool) and math.isfinite(t) for t in times
    ):
        return None
    return [float(t) for t in times]


def matched(predicted: list[float], key: list[float], tolerance: float) -> int:
    """Size of the largest one-to-one matching with every pair within ``tolerance``.

    On a line a greedy pass over both sorted lists is optimal: each time may only pair with key spikes in a window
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


def score_spikes(reply: str, key_ms: list[float]) -> Evaluation:
    """Reward 1 when the sorted listed times pair with the sorted key times within the tolerance, else 0.

    Metrics never enter the reward: whether the reply parsed, whether the count matched, how many times were listed and
    how many the key holds, the largest pairing error when the counts match, and the F1 of a one-to-one matching.
    """
    predicted = parse_times(reply)
    n_key = float(len(key_ms))
    if predicted is None:
        return Evaluation(0.0, {"answered": 0.0, "count_match": 0.0, "n_predicted": 0.0, "n_key": n_key, "f1": 0.0})
    limit = TOLERANCE_MS + ROUNDING_MS
    count_match = len(predicted) == len(key_ms)
    errors = [abs(p - k) for p, k in zip(sorted(predicted), sorted(key_ms))] if count_match else []
    tp = matched(predicted, key_ms, limit)
    metrics = {
        "answered": 1.0,
        "count_match": float(count_match),
        "n_predicted": float(len(predicted)),
        "n_key": n_key,
        "f1": 2 * tp / (len(predicted) + len(key_ms)) if predicted or key_ms else 1.0,
    }
    if count_match:
        metrics["max_abs_error_ms"] = max(errors, default=0.0)
    reward = float(count_match and all(e <= limit for e in errors))
    return Evaluation(reward, metrics)
