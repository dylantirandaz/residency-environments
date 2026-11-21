"""Answer parsing and scoring for ied-eeg-events. Pure functions with no verifiers dependency.

A reply must end with ``Answer: [t1, t2, ...]`` at the start of a line; markdown emphasis (``*``, ``_``, backticks) is
ignored. The last non-empty ``Answer:`` is the answer, and everything after it must be one JSON list of numbers: the
time of every interictal epileptiform discharge in seconds from the start of the window, in any order. Listed times
and key marks are paired one-to-one within ``TOLERANCE_S``. Two pass rules use that pairing:

- ``tasks``: reward 1 if the F1 of the pairing is at least ``F1_PASS``;
- ``strict``: reward 1 only if every key mark is paired and nothing else is listed.

Anything that cannot be read unambiguously scores 0 under both rules.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Literal

Rule = Literal["tasks", "strict"]
RULES: tuple[Rule, ...] = ("tasks", "strict")

TOLERANCE_S = 0.2
"""Largest allowed difference between a listed time and the key mark it pairs with. The source marks each discharge at
2 ms resolution on the negative peak, but a spike lasts 20 to 70 ms and a sharp wave 70 to 200 ms, and in reviewed
tasks some marks sit at the onset of a complex whose largest bipolar deflection comes about 0.1 s later. Key marks are
at least 0.42 s apart by construction, more than twice this window, so no time can pair with two marks and the pairing
is unambiguous."""
ROUNDING_S = 1e-6
"""Slack for floating-point rounding: key times are stored to 3 decimals and answers are decimals."""
F1_PASS = 0.8
"""Pass threshold of the ``tasks`` rule. Experts agree only moderately on single IEDs, so the rule forgives a little:
with 2 marks (the commonest case) both must be found and one extra time is allowed; with 5 marks one miss or two
extras are allowed. The test is done in integers (5 * pairs >= 2 * (listed + key)), so no rounding enters it."""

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

    On a line a greedy pass over both sorted lists is optimal: each time may only pair with key marks in a window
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


def passes(pairs: int, n_predicted: int, n_key: int, rule: Rule) -> bool:
    """Whether a pairing of ``pairs`` out of ``n_predicted`` listed times and ``n_key`` marks passes ``rule``."""
    if rule == "strict":
        return pairs == n_key == n_predicted
    if rule == "tasks":
        return 5 * pairs >= 2 * (n_predicted + n_key)
    raise ValueError(f"unknown rule {rule!r}")


def score_events(reply: str, key_s: list[float], rule: Rule = "tasks") -> Evaluation:
    """Reward 1 when the listed times pass ``rule`` against the key marks, else 0.

    Metrics never enter the reward: whether the reply parsed, how many times were listed and how many marks the key
    holds, the F1, precision and recall of the one-to-one pairing within the tolerance, and whether the answer passes
    each rule (``f1_pass`` for ``tasks``, ``exact`` for ``strict``), whichever rule is rewarded.
    """
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}")
    predicted = parse_times(reply)
    n_key = len(key_s)
    if predicted is None:
        zero = ("n_predicted", "f1", "precision", "recall", "f1_pass", "exact")
        return Evaluation(0.0, {"answered": 0.0, "n_key": float(n_key)} | dict.fromkeys(zero, 0.0))
    pairs = matched(predicted, key_s, TOLERANCE_S + ROUNDING_S)
    n = len(predicted)
    metrics = {
        "answered": 1.0,
        "n_predicted": float(n),
        "n_key": float(n_key),
        "f1": 2 * pairs / (n + n_key) if n + n_key else 1.0,
        "precision": pairs / n if n else 0.0,
        "recall": pairs / n_key if n_key else 1.0,
        "f1_pass": float(passes(pairs, n, n_key, "tasks")),
        "exact": float(passes(pairs, n, n_key, "strict")),
    }
    return Evaluation(float(passes(pairs, n, n_key, rule)), metrics)
