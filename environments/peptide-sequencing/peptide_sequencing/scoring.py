"""Answer parsing and scoring for peptide-sequencing. Pure functions with no verifiers dependency.

A reply must end with ``Answer: PEPTIDESEQ`` at the start of a line; markdown emphasis (``*``, ``_``, backticks) is
ignored. The last non-empty ``Answer:`` is the answer, and everything after it must be one peptide sequence: one-letter
residue codes, with ``M(ox)`` for an oxidised methionine, and nothing else (no spaces, dashes or terminal groups). Case
does not matter. The reward is binary: 1 if the sequence equals the key after mapping I to L, 0 otherwise, including
any answer that cannot be read.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

PROTON = 1.00727646688
WATER = 18.0105646863
RESIDUE_MASS = {
    "G": 57.02146372,
    "A": 71.03711379,
    "S": 87.03202841,
    "P": 97.05276385,
    "V": 99.06841391,
    "T": 101.04767847,
    "C": 160.03064850,
    "L": 113.08406398,
    "I": 113.08406398,
    "N": 114.04292744,
    "D": 115.02694303,
    "Q": 128.05857751,
    "K": 128.09496302,
    "E": 129.04259309,
    "M": 131.04048508,
    "M(OX)": 147.03539970,
    "H": 137.05891186,
    "F": 147.06841391,
    "R": 156.10111103,
    "Y": 163.06332853,
    "W": 186.07931295,
}
"""Monoisotopic residue masses; C carries the fixed carbamidomethylation (+57.02146 Da), M(OX) is M + 15.99491 Da."""
PRECURSOR_PPM = 20.0
"""Tolerance of the ``precursor_mass_match`` metric: the answer's mass against the precursor in the file. The dataset
keeps only spectra whose measured precursor lies within 10 ppm of the key, so the key always passes this metric."""

_ANSWER = re.compile(
    r"^[ \t>#-]*(?:final[ \t]+)?answer[ \t]*:[ \t]*(.*?)(?=^[ \t>#-]*(?:final[ \t]+)?answer[ \t]*:|\Z)",
    re.IGNORECASE | re.DOTALL | re.MULTILINE,
)
_SEQUENCE = re.compile(r"(?:M\(OX\)|[ACDEFGHIKLMNPQRSTVWY])+")
_RESIDUE = re.compile(r"M\(OX\)|[A-Z]")


@dataclass(frozen=True)
class Evaluation:
    reward: float
    metrics: dict[str, float] = field(default_factory=dict)


def answer_tail(reply: str) -> str | None:
    """The text after the last non-empty ``Answer:`` that starts a line, with ``*``, ``_`` and backticks removed."""
    tails = [t.strip() for t in _ANSWER.findall(re.sub(r"[*_`]", "", reply))]
    non_empty = [t for t in tails if t]
    return non_empty[-1] if non_empty else None


def residues(sequence: str) -> list[str] | None:
    """The residues of a sequence in upper case with I written as L (``M(OX)`` is one residue), or None when the text
    is not a sequence."""
    text = sequence.strip().upper()
    if not _SEQUENCE.fullmatch(text):
        return None
    return [r.replace("I", "L") for r in _RESIDUE.findall(text)]


def parse_sequence(reply: str) -> list[str] | None:
    tail = answer_tail(reply)
    return None if tail is None else residues(tail)


def neutral_mass(tokens: list[str]) -> float:
    return sum(RESIDUE_MASS[t] for t in tokens) + WATER


def score_sequence(reply: str, key: str, precursor_mz: float, charge: int) -> Evaluation:
    """Reward 1 when the answer equals the key with I and L the same, else 0.

    Metrics never enter the reward: whether the reply parsed, whether the answer has the key's length, the fraction of
    positions that agree when it does, and whether the answer's mass lies within ``PRECURSOR_PPM`` of the precursor.
    """
    answer = parse_sequence(reply)
    gold = residues(key)
    assert gold is not None, f"the key {key!r} is not a sequence"
    if answer is None:
        return Evaluation(
            0.0, {"answered": 0.0, "length_match": 0.0, "residue_identity": 0.0, "precursor_mass_match": 0.0}
        )
    precursor_mass = (precursor_mz - PROTON) * charge
    length_match = len(answer) == len(gold)
    identity = sum(a == g for a, g in zip(answer, gold)) / len(gold) if length_match else 0.0
    metrics = {
        "answered": 1.0,
        "length_match": float(length_match),
        "residue_identity": identity,
        "precursor_mass_match": float(
            abs(neutral_mass(answer) - precursor_mass) <= PRECURSOR_PPM * 1e-6 * precursor_mass
        ),
    }
    return Evaluation(float(answer == gold), metrics)
