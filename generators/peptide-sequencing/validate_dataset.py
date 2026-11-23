# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy==2.5.5",
#     "pyarrow==26.0.1",
# ]
# ///
"""Validate a built ``peptide-sequencing`` dataset against the ProteomeTools source data.

Independent of the builder: nothing is imported from ``build_dataset.py``. This script has its own residue masses,
fragment ions, spectrum rules, alternative search, uniqueness rule, peptide groups, split, guess policies and order.
Only the cheap de novo program (``denovo.py``, which sets the ``dp_*`` flags) is shared, as its output is a flag, not
a key; this script re-ranks its paths with its own evidence function to check the ``rerank_*`` flags.

1. **Source** (skip with ``--no-source``): every pinned parquet file of the Hub copy is downloaded again, checked
   against its SHA-256 and read in full. Each row's first failed spectrum rule is recomputed and the funnel must equal
   the stage's; every staged spectrum must equal its source row (sequence, charge, precursor, peaks); within each file
   every peptide's spectra must have been tested in the documented order, stopping at the first unique one; and a
   seeded sample of rejected spectra must really have an alternative that explains the peaks as well.
2. **Rows**: every row of both configs. Ids, the file format (and that it carries no letters but its four keywords),
   the file against the staged peaks, the spectrum rules, the stored evidence, the uniqueness rule (re-run with this
   script's own alternative search plus the de novo paths), the runner-up, the de novo flags, the memory-risk flag,
   one task per peptide, the best accepted spectrum per peptide, the 7-residue groups, the group-disjoint split, the
   guess policies, the seeded order, the ``rerank_*`` flags and the ``hard`` flag (at least ``HARD_MIN_LENGTH``
   residues, key in neither top five, both programs run on the task file), the ``hard`` subset and the counts and
   length sweep in ``build_report.json``.
3. **Scorer**: the environment's ``scoring.py`` must give 1 to every expected answer (also with I and L swapped and
   in lower case) and 0 to near misses (an adjacent swap, a dropped or added residue, M for M(ox), the runner-up).

    uv run generators/peptide-sequencing/validate_dataset.py --work-dir ~/peptide-sequencing

``--quick`` re-runs the uniqueness and de novo checks on the test split only (the mutation test uses it).
``--rebuild DIR`` also compares key columns and file hashes with a second build from the same stage. Exits non-zero
if any check fails.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import itertools
import json
import math
import multiprocessing
import random
import re
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import denovo  # noqa: E402

SEED = "peptide-sequencing-v1"
SPLITS = ("train", "validation", "test")
CONFIGS = ("tasks", "hard")
HF_BASE = (
    "https://huggingface.co/datasets/InstaDeepAI/ms_proteometools/resolve/ffde6e4a2925f94dc28c87e33917db19a28f5869/"
)
SOURCE_SHA256 = {
    "data/test-00000-of-00001-5f85882133d4ee76.parquet": "058899028c3373bd0e86b568525979cc8ccdd2a4245f268292a7204e6b47a1b4",
    "data/validation-00000-of-00001-e2c92248063d5aac.parquet": "c01a647a4ee7709338319e01b2b462cec89c9d1dde25aeb4f67acf253e5090a3",
    "data/train-00000-of-00007-a5c86c566742966b.parquet": "a42afe203dee699152918961844d25025e08f4f9baf9fd575768937f48732afb",
    "data/train-00001-of-00007-838853c19901fd39.parquet": "9c1b98e79779a7bba464ece8933082206850a30bf6b0a04726192c6ca0718dfc",
    "data/train-00002-of-00007-ddaa00a79e3bae07.parquet": "f82687b756ef1461577eeb6da5cecfd42d2ba9f9945d1b13d11cb909b1f954d5",
    "data/train-00003-of-00007-ffc80f4fb981d52f.parquet": "181079038b32ecf882be7303eabd8bc2dc4562284dd48def58df13f332517aa8",
    "data/train-00004-of-00007-8338805f28484bc6.parquet": "7ba23aca001e3bcb4a414d3738e463783d0bc1f8a09a6e358b7a0e9b6ee5664d",
    "data/train-00005-of-00007-5707b02ee8059037.parquet": "4226ffbd7b6e1a451a7b81fc9e0ce16a3d3ec5f1b0e9774824aaeaef0a9dae5d",
    "data/train-00006-of-00007-0439b5fa017d1454.parquet": "0d31368625dcc2f1e829fcac60cd7c2770b5a4d7e5b1c6a07e3409f566cb34aa",
}  # fmt: skip
CC0_POOLS = {
    "TUM_isoform": "tryptic",
    "TUM_second_addon": "tryptic",
    "TUM_missing_first": "tryptic",
    "TUM_proteo_TMT": "tryptic",
    "TUM_HLA": "HLA class I",
    "TUM_HLA2": "HLA class II",
    "TUM_aspn": "AspN",
    "TUM_lysn": "LysN",
}
PART_ONE_POOLS = {"TUM_first_pool", "TUM_second_pool", "TUM_third_pool", "Thermo_SRM_Pool"}
USER_AGENT = "peptide-sequencing-validate/1.0 (open-source dataset validation)"

PROTON = 1.007276466880
WATER = 18.010564686
CARBON_MONOXIDE = 27.994914622
AMMONIA = 17.026549101
HYDROGEN = 1.007825032
MASS = {
    "G": 57.021463720,
    "A": 71.037113790,
    "S": 87.032028410,
    "P": 97.052763850,
    "V": 99.068413910,
    "T": 101.047678470,
    "C": 103.009184780 + 57.021463720,
    "L": 113.084063980,
    "N": 114.042927440,
    "D": 115.026943030,
    "Q": 128.058577510,
    "K": 128.094963020,
    "E": 129.042593090,
    "M": 131.040485080,
    "H": 137.058911860,
    "F": 147.068413910,
    "R": 156.101111030,
    "Y": 163.063328530,
    "W": 186.079312950,
    "o": 131.040485080 + 15.994914620,
}
"""Monoisotopic residue masses; ``o`` is oxidised methionine. Sequences here use L for I and L."""
PPM = 1e-6
PRECURSOR_TOLERANCE = 10 * PPM
FRAGMENT_TOLERANCE = 20 * PPM
ALTERNATIVE_TOLERANCE = 20 * PPM
DE_NOVO_PATHS = 10
RERANK_PATHS = 20
HARD_MIN_LENGTH = 15
HARD_SWEEP = range(12, 19)
LENGTHS = range(7, 26)
MIN_PEAKS = 60
KMER = 7
SHARES = {"test": 0.1, "validation": 0.1}
LARGE_GROUP = 0.01
MASS_BIN = 1.0
GUESSES = 5
REJECTED_SAMPLE = 100
"""Rejected spectra per source file whose rejection is re-checked."""
QUESTION = (
    "The MGF file holds one tandem mass spectrum (MS/MS) of a synthetic peptide, recorded on an Orbitrap after HCD "
    "fragmentation: the precursor m/z (PEPMASS), the precursor charge (CHARGE) and one line per peak with its m/z and "
    "intensity. Every cysteine is carbamidomethylated (+57.021 Da), a methionine may be oxidised (+15.995 Da, written "
    "M(ox)), and there are no other modifications. Give the peptide's sequence in one-letter codes from the N- to the "
    "C-terminus; I and L count as the same residue.\n\n"
    'End your reply with a line of the form "Answer: PEPTIDESEQ".'
)
HARD_QUESTION = (
    QUESTION.split("\n\n")[0]
    + (
        " The spectrum may have few peaks, or may also hold fragment ions of a second peptide isolated together with this "
        "one; the answer is the peptide with the precursor m/z and charge given in the file.\n\n"
    )
    + QUESTION.split("\n\n")[1]
)
KINDS = ("sparse", "coisolated")
VARIANT_LENGTHS = range(10, 16)
VARIANT_TEST_ROWS = 1000
SPARSE_RANGE = (47, 84)
"""10th and 25th percentile of the source's peak counts (the stage's ``peak_census.json``, checked below)."""
WINDOW_MZ = 1.0
RATIO_RANGE = (0.3, 1.0)
PARTNER_PPM = 10 * PPM
PARTNER_TRIES = 3
MERGE_TOLERANCE = 20 * PPM
STRICT_PATHS = 50
INHERITED = (
    "group_id",
    "case_id",
    "answer",
    "peptide",
    "length",
    "oxidised",
    "charge",
    "precursor_mz",
    "precursor_mass",
    "precursor_error_ppm",
    "memory_risk",
    "memory_genes",
    "log10_orderings",
    "pool",
    "pool_type",
    "pride_project",
    "hf_file",
    "hf_row",
    "scan_number",
    "evidence_index",
    "spectra_of_peptide",
    "tested_before",
)
"""Columns a variant row copies from its source task."""
PEAK_LINE = re.compile(rb"\d+\.\d{5} \d+\.\d")
KEY_COLUMNS = (
    "task_id",
    "source_id",
    "group_id",
    "case_id",
    "rank",
    "answer",
    "dp_rank",
    "rerank_rank",
    "hard",
    "memory_risk",
)


class Problems:
    def __init__(self) -> None:
        self.found: dict[str, list[str]] = defaultdict(list)
        self.checks: Counter = Counter()

    def check(self, ok: bool, kind: str, detail: str = "") -> None:
        self.checks[kind] += 1
        if not ok:
            self.found[kind].append(detail)

    def report(self, show: int) -> int:
        for kind, details in sorted(self.found.items()):
            print(f"FAIL {kind}: {len(details)} (e.g. {details[:3]})")
            for detail in details[:show]:
                print(f"  {kind}: {detail}")
        print(f"{sum(self.checks.values())} checks of {len(self.checks)} kinds, {len(self.found)} kinds failed")
        return 1 if self.found else 0


# --------------------------------------------------------------------------------------
# Sequences and spectra
# --------------------------------------------------------------------------------------
def to_internal(modified: str) -> str | None:
    """L for I and L, ``o`` for M(ox); None for any other modification or character."""
    text = modified.replace("M(ox)", "o").replace("I", "L")
    return text if all(c in MASS for c in text) else None


def to_answer(internal: str) -> str:
    return internal.replace("o", "M(ox)")


def mass_of(seq: str) -> float:
    return math.fsum(MASS[c] for c in seq)


def ion_table(seq: str, charge: int) -> np.ndarray:
    """Rows are bonds; columns b, a, y and, for charge 3, b2+ and y2+."""
    prefix = np.cumsum([MASS[c] for c in seq])[:-1]
    full = mass_of(seq)
    b = prefix + PROTON
    y = full - prefix + WATER + PROTON
    columns = [b, b - CARBON_MONOXIDE, y]
    if charge == 3:
        columns += [(b + PROTON) / 2, (y + PROTON) / 2]
    return np.stack(columns, axis=1)


def matches(mz: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Index of the peak within 20 ppm of each target (the nearest), or -1."""
    flat = targets.ravel()
    right = np.searchsorted(mz, flat).clip(0, len(mz) - 1)
    left = (right - 1).clip(0, len(mz) - 1)
    pick = np.where(np.abs(mz[left] - flat) <= np.abs(mz[right] - flat), left, right)
    ok = np.abs(mz[pick] - flat) <= FRAGMENT_TOLERANCE * flat
    return np.where(ok, pick, -1).reshape(targets.shape)


def evidence(seq: str, mz: np.ndarray, intensity: np.ndarray, charge: int) -> tuple[int, float, int]:
    """Matched ions, summed intensity of the matched peaks (each once), bonds without a matched ion."""
    hit = matches(mz, ion_table(seq, charge))
    peaks = np.unique(hit[hit >= 0])
    return int((hit >= 0).sum()), float(intensity[peaks].sum()), int((~(hit >= 0).any(axis=1)).sum())


def beats(alt: tuple[int, float, int], key: tuple[int, float, int]) -> bool:
    return alt[0] >= key[0] and alt[1] >= key[1] * (1 - 1e-9) and alt[2] <= key[2]


_BUCKETS: dict[int, list[tuple[str, float]]] = defaultdict(list)
for _n in (1, 2, 3):
    for _p in itertools.product(sorted(MASS), repeat=_n):
        _s = "".join(_p)
        _BUCKETS[int(mass_of(_s) * 10)].append((_s, mass_of(_s)))


def same_mass_alternatives(seq: str, residue_target: float) -> set[str]:
    """Every sequence made by replacing 1-3 consecutive residues by 1-3 others (adjacent swaps included) whose residue
    mass lies within 20 ppm of the precursor's."""
    tolerance = ALTERNATIVE_TOLERANCE * (residue_target + WATER)
    total = mass_of(seq)
    found = set()
    for width in (1, 2, 3):
        for i in range(len(seq) - width + 1):
            want = mass_of(seq[i : i + width]) + residue_target - total
            for bucket in range(int((want - tolerance) * 10), int((want + tolerance) * 10) + 1):
                for s, m in _BUCKETS.get(bucket, ()):
                    if abs(m - want) <= tolerance:
                        found.add(seq[:i] + s + seq[i + width :])
    found.discard(seq)
    return found


def hcd_like(seq: str, mz: np.ndarray) -> bool:
    table = ion_table(seq, 2)
    b, y = table[:, 0], table[:, 2]
    by = (matches(mz, np.concatenate([b, y])) >= 0).sum()
    cz = (matches(mz, np.concatenate([b + AMMONIA, y - AMMONIA + HYDROGEN])) >= 0).sum()
    return cz <= by


def rule_broken(pool: str, charge: int, modified: str, mz: np.ndarray, precursor_mz: float) -> str | None:
    """The documented spectrum rules, in the builder's order (the funnel names match its card)."""
    if pool not in CC0_POOLS:
        assert pool in PART_ONE_POOLS, pool
        return "pool from ProteomeTools Part I"
    if charge not in (2, 3):
        return "charge not 2 or 3"
    seq = to_internal(modified)
    if seq is None:
        return "modification other than M(ox)"
    if len(seq) not in LENGTHS:
        return "length outside 7-25"
    if len(mz) < MIN_PEAKS:
        return "fewer than 60 peaks"
    expected = (mass_of(seq) + WATER + charge * PROTON) / charge
    if abs(precursor_mz - expected) > PRECURSOR_TOLERANCE * expected:
        return "measured precursor more than 10 ppm off"
    if not hcd_like(seq, mz):
        return "c/z ions dominate (not HCD-like)"
    return None


def order_key(source_id: str, ev: tuple[int, float, int], total: float) -> tuple:
    tie = hashlib.sha256(f"{SEED}:spectrum:{source_id}".encode()).hexdigest()
    return (ev[2], -ev[0], -round(ev[1] / total, 12), tie)


def de_novo_paths(mz: np.ndarray, intensity: np.ndarray, precursor_mz: float, charge: int) -> list[str]:
    """The shared program's paths, with its ``m`` (oxidised M) written as this script's ``o``."""
    return [p.replace("m", "o") for p in denovo.sequence(mz, intensity, precursor_mz, charge, k=DE_NOVO_PATHS)]


def rerank_order(seq: str, mz: np.ndarray, intensity: np.ndarray, charge: int) -> tuple:
    """Fewest uncovered bonds, then most matched ions, then most matched intensity, then the sequence."""
    ions, matched, uncovered = evidence(seq, mz, intensity, charge)
    return uncovered, -ions, -matched, seq


def unique_check(job: dict) -> list[str]:
    """Re-run the uniqueness rule, the evidence columns, the runner-up and the de novo flags for one row."""
    seq, charge, pmz = job["key"], job["charge"], job["precursor_mz"]
    mz, intensity = job["mz"].astype(np.float64), job["intensity"].astype(np.float64)
    problems = []
    target = (pmz - PROTON) * charge - WATER
    key_ev = evidence(seq, mz, intensity, charge)
    total = float(intensity.sum())
    if key_ev[0] != job["matched_ions"] or key_ev[2] != job["uncovered_bonds"]:
        problems.append(f"evidence {key_ev} differs from the stored one")
    if abs(key_ev[1] / total - job["matched_intensity_fraction"]) > 1e-9:
        problems.append("matched intensity fraction differs")
    paths = de_novo_paths(mz, intensity, pmz, charge)
    file_pmz, file_charge, file_mz, file_intensity, _ = parse_mgf(job["task_file"])
    on_file = [
        p.replace("m", "o") for p in denovo.sequence(file_mz, file_intensity, file_pmz, file_charge, k=RERANK_PATHS)
    ]
    stored = [to_internal(p) for p in job["dp_top5"]]
    if stored != on_file[: denovo.TOP_K]:
        problems.append(f"dp_top5 {job['dp_top5']} differs from the program's {on_file[: denovo.TOP_K]}")
    reranked = sorted(on_file, key=lambda p: rerank_order(p, file_mz, file_intensity, file_charge))
    if [to_internal(p) for p in job["rerank_top5"]] != reranked[: denovo.TOP_K]:
        problems.append(f"rerank_top5 {job['rerank_top5']} differs from the re-ranked {reranked[: denovo.TOP_K]}")
    local = same_mass_alternatives(seq, target)
    tolerance = ALTERNATIVE_TOLERANCE * (target + WATER)
    from_paths = {p for p in paths if p != seq and abs(mass_of(p) - target) <= tolerance} - local
    alternatives = local | from_paths
    if len(alternatives) != job["alternatives_checked"]:
        problems.append(f"{len(alternatives)} alternatives found, {job['alternatives_checked']} stored")
    strongest = None
    for alt in sorted(alternatives):
        ev = evidence(alt, mz, intensity, charge)
        if beats(ev, key_ev):
            problems.append(f"{to_answer(alt)} explains the spectrum as well as the key ({ev} vs {key_ev})")
            break
        if strongest is None or (ev[2], -ev[0], -ev[1]) < (strongest[1][2], -strongest[1][0], -strongest[1][1]):
            strongest = (alt, ev)
    runner = job["runner_up"]
    if (runner is None) != (strongest is None):
        problems.append("runner_up present without alternatives, or missing")
    elif runner is not None:
        ev = evidence(to_internal(runner), mz, intensity, charge)
        stored_ev = (
            job["runner_up_matched_ions"],
            job["runner_up_intensity_fraction"],
            job["runner_up_uncovered_bonds"],
        )
        if ev[0] != stored_ev[0] or ev[2] != stored_ev[2] or abs(ev[1] / total - stored_ev[1]) > 1e-9:
            problems.append(f"runner_up evidence {ev} differs from the stored one")
        if (strongest[1][2], -strongest[1][0], -strongest[1][1]) < (ev[2], -ev[0], -ev[1]):
            problems.append(f"{to_answer(strongest[0])} is stronger than the stored runner_up {runner}")
    return [f"{job['task_id']}: {p}" for p in problems]


def rejected_check(job: dict) -> str | None:
    """A rejected spectrum must have an alternative that explains it as well as the key."""
    seq, mz, intensity, charge, pmz = job["key"], job["mz"], job["intensity"], job["charge"], job["precursor_mz"]
    target = (pmz - PROTON) * charge - WATER
    key_ev = evidence(seq, mz, intensity, charge)
    tolerance = ALTERNATIVE_TOLERANCE * (target + WATER)
    alternatives = same_mass_alternatives(seq, target) | {
        p for p in de_novo_paths(mz, intensity, pmz, charge) if p != seq and abs(mass_of(p) - target) <= tolerance
    }
    if any(beats(evidence(a, mz, intensity, charge), key_ev) for a in alternatives):
        return None
    return f"{job['source_id']}: rejected as {job['verdict']} but no alternative explains it as well"


# --------------------------------------------------------------------------------------
# Variant rows of hard
# --------------------------------------------------------------------------------------
def unit(label: str) -> float:
    return int(hashlib.sha256(f"{SEED}:{label}".encode()).hexdigest()[:13], 16) / 16**13


def in_window(mz: float, target: float) -> bool:
    """The isolation window: from ``WINDOW_MZ`` below the target (inclusive) to ``WINDOW_MZ`` above it (exclusive)."""
    return target - WINDOW_MZ <= mz < target + WINDOW_MZ and abs(mz - target) <= WINDOW_MZ


def kind_of(case: str) -> str:
    return KINDS[int(hashlib.sha256(f"{SEED}:variant-kind:{case}".encode()).hexdigest(), 16) % 2]


def peaks_wanted(source_task_id: str) -> int:
    return SPARSE_RANGE[0] + int(unit(f"sparse-peaks:{source_task_id}") * (SPARSE_RANGE[1] - SPARSE_RANGE[0] + 1))


def ratio_wanted(source_task_id: str) -> float:
    return round(RATIO_RANGE[0] + (RATIO_RANGE[1] - RATIO_RANGE[0]) * unit(f"partner-ratio:{source_task_id}"), 3)


def expected_sparse(source_file: bytes, n: int) -> bytes:
    """The ``n`` most intense peaks of the source file (ties: lower m/z), in m/z order."""
    pmz, charge, mz, intensity, _ = parse_mgf(source_file)
    order = sorted(range(len(mz)), key=lambda i: (-intensity[i], i))[:n]
    keep = sorted(order)
    return expected_mgf(pmz, charge, [mz[i] for i in keep], [intensity[i] for i in keep])


def expected_coisolated(target_file: bytes, partner_file: bytes, ratio: float) -> bytes:
    """Target plus scaled partner; peaks within 20 ppm of the previous one in m/z order merge (summed intensity, the
    strongest one's m/z)."""
    pmz, charge, mz, intensity, _ = parse_mgf(target_file)
    _, _, qmz, qintensity, _ = parse_mgf(partner_file)
    scale = ratio * float(np.sum(intensity)) / float(np.sum(qintensity))
    peaks = [(float(m), float(i)) for m, i in zip(mz, intensity)] + [
        (float(m), float(i)) for m, i in zip(qmz, qintensity * scale)
    ]
    peaks = sorted(peaks, key=lambda p: (p[0], -p[1]))
    out: list[list[float]] = []
    last = None
    for m, i in peaks:
        if out and m - last <= MERGE_TOLERANCE * m:
            out[-1][1] += i
            if i > out[-1][2]:
                out[-1][0], out[-1][2] = m, i
        else:
            out.append([m, i, i])
        last = m
    return expected_mgf(pmz, charge, [g[0] for g in out], [g[1] for g in out])


def backbone(seq: str) -> np.ndarray:
    """Rows are bonds; columns b, y, b2+, y2+."""
    prefix = np.cumsum([MASS[c] for c in seq])[:-1]
    b = prefix + PROTON
    y = mass_of(seq) - prefix + WATER + PROTON
    return np.stack([b, y, (b + PROTON) / 2, (y + PROTON) / 2], axis=1)


def partner_fragments(seq: str) -> np.ndarray:
    table = backbone(seq)
    a = table[:, 0] - CARBON_MONOXIDE
    return np.sort(np.concatenate([table.ravel(), a, (a + PROTON) / 2]))


def uncovered(seq: str, mz: np.ndarray, partner: str | None) -> list[int]:
    """Bonds with no b or y ion (1+ or 2+) on a peak, counting only peaks that match no fragment of the partner."""
    hit = matches(mz, backbone(seq))
    if partner is not None:
        fragments = partner_fragments(partner)
        for (bond, column), peak in np.ndenumerate(hit):
            if peak >= 0 and (matches(fragments, np.array([mz[peak]])) >= 0).any():
                hit[bond, column] = -1
    return [k for k in range(hit.shape[0]) if not (hit[k] >= 0).any()]


def ties_or_beats(alt: tuple[int, float, int], key: tuple[int, float, int]) -> bool:
    """``alt`` is at least as good as ``key`` in the re-ranker's order (uncovered bonds, ions, intensity)."""
    if alt[2] != key[2]:
        return alt[2] < key[2]
    if alt[0] != key[0]:
        return alt[0] > key[0]
    return alt[1] >= key[1] * (1 - 1e-9)


def variant_check(job: dict) -> list[str]:
    """Re-derive one variant row: its file, the bond coverage, both filter programs, the strict-best test and the
    stored evidence."""
    problems = []
    seq, task_file = job["key"], job["task_file"]
    inputs = [job["source_file"]] + ([job["partner_file"]] if job["variant"] == "coisolated" else [])
    if any(not parse_mgf(f)[2].size or parse_mgf(f)[4] for f in inputs + [task_file]):
        return [f"{job['task_id']}: its file, its source's or its partner's is not a well-formed spectrum"]
    if job["variant"] == "sparse":
        expected = expected_sparse(job["source_file"], job["n"])
    else:
        expected = expected_coisolated(job["source_file"], job["partner_file"], job["ratio"])
    if task_file != expected:
        problems.append("file differs from its derivation")
    pmz, charge, mz, intensity, _ = parse_mgf(task_file)
    gaps = uncovered(seq, mz, job.get("partner_key"))
    if gaps:
        problems.append(f"bonds {gaps} have no b or y ion of their own")
    on_file = [p.replace("m", "o") for p in denovo.sequence(mz, intensity, pmz, charge, k=RERANK_PATHS)]
    reranked = sorted(on_file, key=lambda p: rerank_order(p, mz, intensity, charge))
    if [to_internal(p) for p in job["dp_top5"]] != on_file[: denovo.TOP_K]:
        problems.append(f"dp_top5 {job['dp_top5']} differs from the program's")
    if [to_internal(p) for p in job["rerank_top5"]] != reranked[: denovo.TOP_K]:
        problems.append(f"rerank_top5 {job['rerank_top5']} differs from the re-ranked")
    if seq in on_file[: denovo.TOP_K] or seq in reranked[: denovo.TOP_K]:
        problems.append("a filter program solves it at top-5")
    target = (pmz - PROTON) * charge - WATER
    tolerance = ALTERNATIVE_TOLERANCE * (target + WATER)
    wide = [p.replace("m", "o") for p in denovo.sequence(mz, intensity, pmz, charge, k=STRICT_PATHS)]
    alternatives = same_mass_alternatives(seq, target) | {
        p for p in wide if p != seq and abs(mass_of(p) - target) <= tolerance
    }
    key_ev = evidence(seq, mz, intensity, charge)
    total = float(intensity.sum())
    if key_ev[0] != job["matched_ions"] or key_ev[2] != job["uncovered_bonds"]:
        problems.append(f"evidence {key_ev} differs from the stored one")
    if abs(key_ev[1] / total - job["matched_intensity_fraction"]) > 1e-9:
        problems.append("matched intensity fraction differs")
    if len(alternatives) != job["alternatives_checked"]:
        problems.append(f"{len(alternatives)} alternatives found, {job['alternatives_checked']} stored")
    strongest = None
    for alt in sorted(alternatives):
        ev = evidence(alt, mz, intensity, charge)
        if ties_or_beats(ev, key_ev):
            problems.append(f"{to_answer(alt)} explains the shipped peaks as well as the key ({ev} vs {key_ev})")
            break
        if strongest is None or (ev[2], -ev[0], -ev[1]) < (strongest[1][2], -strongest[1][0], -strongest[1][1]):
            strongest = (alt, ev)
    if job["runner_up"] is not None and strongest is not None:
        ev = evidence(to_internal(job["runner_up"]), mz, intensity, charge)
        if (ev[2], -ev[0], -ev[1]) != (strongest[1][2], -strongest[1][0], -strongest[1][1]):
            problems.append(f"runner_up {job['runner_up']} is not the strongest alternative")
    elif (job["runner_up"] is None) != (strongest is None):
        problems.append("runner_up present without alternatives, or missing")
    return [f"{job['task_id']}: {p}" for p in problems]


# --------------------------------------------------------------------------------------
# Source files
# --------------------------------------------------------------------------------------
def fetch(path: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(6):
        digest = hashlib.sha256()
        try:
            req = urllib.request.Request(HF_BASE + path, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=300) as response, dest.open("wb") as out:
                while chunk := response.read(1 << 20):
                    out.write(chunk)
                    digest.update(chunk)
        except OSError:
            if attempt == 5:
                raise
            time.sleep(2**attempt)
            continue
        if digest.hexdigest() == SOURCE_SHA256[path]:
            return
    dest.unlink(missing_ok=True)
    raise RuntimeError(f"{path}: SHA-256 differs from the pin")


def check_source_file(work: str, path: str) -> dict:
    """Re-read one source file. Returns the funnel, problems and the rejected spectra to re-check."""
    work_dir = Path(work)
    tag = Path(path).name.split("-of-")[0]
    summary = json.loads((work_dir / "stage" / f"{tag}.json").read_text())
    local = work_dir / "validate-downloads" / Path(path).name
    fetch(path, local)
    parquet = pq.ParquetFile(local)
    groups = summary["row_groups"] or parquet.metadata.num_row_groups
    accepted = load_accepted(work_dir / "stage" / f"{tag}-accepted.parquet")
    tested = pq.read_table(work_dir / "stage" / f"{tag}-tested.parquet").to_pylist()
    tested_ids = {t["source_id"] for t in tested}
    funnel: Counter = Counter()
    order: dict[str, list[tuple]] = defaultdict(list)
    spectra = {}
    problems = []
    row = 0
    for g in range(groups):
        table = parquet.read_row_group(g).to_pylist()
        for r in table:
            source_id = f"{tag}:{row}"
            row += 1
            mz = np.asarray(r["mz_array"], np.float64)
            rule = rule_broken(
                r["experiment_name"], r["precursor_charge"], r["modified_sequence"], mz, r["precursor_mz"]
            )
            funnel[rule or "candidate"] += 1
            if source_id in accepted:
                a = accepted[source_id]
                same = (
                    a["modified_sequence"] == r["modified_sequence"]
                    and a["peptide"] == r["sequence"]
                    and a["charge"] == r["precursor_charge"]
                    and a["precursor_mz"] == r["precursor_mz"]
                    and a["pool"] == r["experiment_name"]
                    and a["scan_number"] == r["scan_number"]
                    and np.array_equal(a["mz"], np.asarray(r["mz_array"], np.float32))
                    and np.array_equal(a["intensity"], np.asarray(r["intensity_array"], np.float32))
                )
                if not same:
                    problems.append(f"{source_id}: staged spectrum differs from the source row")
            if rule:
                if source_id in tested_ids:
                    problems.append(f"{source_id}: tested although it breaks '{rule}'")
                continue
            seq = to_internal(r["modified_sequence"])
            intensity = np.asarray(r["intensity_array"], np.float64)
            ev = evidence(seq, mz, intensity, r["precursor_charge"])
            order[seq].append((order_key(source_id, ev, float(intensity.sum())), source_id))
            if source_id in tested_ids:
                spectra[source_id] = (seq, mz, intensity, r["precursor_charge"], r["precursor_mz"])
    local.unlink()
    if dict(funnel) != summary["funnel"]:
        problems.append(f"{tag}: funnel {dict(funnel)} differs from the stage's {summary['funnel']}")
    by_key = defaultdict(list)
    for t in tested:
        by_key[t["key"].replace("m", "o")].append(t)
    for seq, ranked in order.items():
        expected = [sid for _, sid in sorted(ranked)]
        got = sorted(by_key.get(seq, []), key=lambda t: t["position"])
        ids = [t["source_id"] for t in got]
        verdicts = [t["verdict"] for t in got]
        unique_at = verdicts.index("unique") if "unique" in verdicts else None
        if ids != expected[: len(ids)] or (unique_at is None and len(ids) != len(expected)):
            problems.append(f"{tag} {seq}: spectra not tested in the documented order")
        if unique_at is not None and (unique_at != len(ids) - 1 or ids[unique_at] not in accepted):
            problems.append(f"{tag} {seq}: testing did not stop at the first unique spectrum")
    if len(order) != summary["candidate_peptides"]:
        problems.append(f"{tag}: {len(order)} candidate peptides, stage says {summary['candidate_peptides']}")
    rejected = [t for t in tested if t["verdict"] != "unique"]
    sample = random.Random(f"{SEED}:{tag}").sample(rejected, min(REJECTED_SAMPLE, len(rejected)))
    jobs = []
    for t in sample:
        seq, mz, intensity, charge, pmz = spectra[t["source_id"]]
        jobs.append(
            {
                "source_id": t["source_id"],
                "verdict": t["verdict"],
                "key": seq,
                "mz": mz,
                "intensity": intensity,
                "charge": charge,
                "precursor_mz": pmz,
            }
        )
    rejected_problems = [p for p in map(rejected_check, jobs) if p]
    return {"tag": tag, "rows": row, "problems": problems + rejected_problems, "rechecked_rejections": len(jobs)}


# --------------------------------------------------------------------------------------
# Dataset rows
# --------------------------------------------------------------------------------------
def load_accepted(path: Path) -> dict[str, dict]:
    """Staged accepted spectra by source id, with the peaks as float32 arrays."""
    table = pq.read_table(path)
    rows = table.drop_columns(["mz", "intensity"]).to_pylist()
    for column in ("mz", "intensity"):
        values = table.column(column).combine_chunks()
        offsets, flat = values.offsets.to_numpy(), values.values.to_numpy()
        for k, r in enumerate(rows):
            r[column] = flat[offsets[k] : offsets[k + 1]]
    return {r["source_id"]: r for r in rows}


def load_config(dataset: Path, config: str) -> dict[str, list[dict]]:
    return {
        split: [r for f in sorted((dataset / config).glob(f"{split}-*.parquet")) for r in pq.read_table(f).to_pylist()]
        for split in SPLITS
    }


def parse_mgf(data: bytes) -> tuple[float, int, np.ndarray, np.ndarray, list[str]]:
    problems = []
    lines = data.split(b"\n")
    if lines[:1] != [b"BEGIN IONS"] or lines[-2:] != [b"END IONS", b""]:
        problems.append("not one BEGIN IONS ... END IONS block ending in a newline")
    head = re.fullmatch(rb"PEPMASS=(\d+\.\d{5})", lines[1]) if len(lines) > 1 else None
    charge = re.fullmatch(rb"CHARGE=([23])\+", lines[2]) if len(lines) > 2 else None
    if not head or not charge:
        return 0.0, 0, np.array([]), np.array([]), problems + ["PEPMASS or CHARGE line malformed"]
    peaks = lines[3:-2]
    if not all(PEAK_LINE.fullmatch(p) for p in peaks):
        problems.append("a peak line is not '<m/z> <intensity>' with 5 and 1 decimals")
    if re.sub(rb"BEGIN IONS|END IONS|PEPMASS|CHARGE", b"", data).strip(b"0123456789.=+ \n"):
        problems.append("the file holds characters beyond its keywords, digits and separators")
    values = np.array([p.split(b" ") for p in peaks], dtype=np.float64)
    return float(head.group(1)), int(charge.group(1)), values[:, 0], values[:, 1], problems


def expected_mgf(precursor_mz: float, charge: int, mz: list[float], intensity: list[float]) -> bytes:
    body = "".join(f"{float(m):.5f} {float(i):.1f}\n" for m, i in zip(mz, intensity))
    return f"BEGIN IONS\nPEPMASS={precursor_mz:.5f}\nCHARGE={charge}+\n{body}END IONS\n".encode()


def peptide_groups(cases: list[str]) -> dict[str, str]:
    """Connected components of the share-a-7-mer graph (breadth-first), named by their smallest member."""
    by_kmer = defaultdict(list)
    for c in cases:
        for i in range(len(c) - KMER + 1):
            by_kmer[c[i : i + KMER]].append(c)
    group = {}
    for start in sorted(cases):
        if start in group:
            continue
        members, frontier = {start}, [start]
        while frontier:
            c = frontier.pop()
            for i in range(len(c) - KMER + 1):
                for other in by_kmer[c[i : i + KMER]]:
                    if other not in members:
                        members.add(other)
                        frontier.append(other)
        name = min(members)
        group.update({m: name for m in members})
    return group


def expected_splits(sizes: dict[str, int]) -> dict[str, str]:
    total = sum(sizes.values())
    filled = {"test": 0, "validation": 0}
    out = {}
    for g in sorted(sizes, key=lambda g: hashlib.sha256(f"{SEED}:split:{g}".encode()).hexdigest()):
        split = "train"
        if sizes[g] <= LARGE_GROUP * total:
            split = next((s for s in ("test", "validation") if filled[s] < SHARES[s] * total), "train")
        if split != "train":
            filled[split] += sizes[g]
        out[g] = split
    return out


def residues_of(answer: str) -> list[str]:
    return re.findall(r"M\(OX\)|[A-Z]", answer.upper().replace("I", "L"))


def composition_passes(answer: str) -> bool:
    tokens = residues_of(answer)
    target = "".join(tokens)
    count = math.factorial(len(tokens))
    for k in Counter(tokens).values():
        count //= math.factorial(k)
    if count <= GUESSES:
        return True
    for reverse in (False, True):
        base = sorted(tokens, reverse=reverse)
        tail = [t for t in base if t in ("K", "R")]
        if target in ("".join(base), "".join([t for t in base if t not in ("K", "R")] + tail)):
            return True
    return False


def mass_bin_passes(rows: list[dict], only: list[dict] | None = None) -> set[str]:
    """Task ids the mass-bin prior passes among ``only`` (default ``rows``): train rows judged against other groups'
    train rows of ``rows``."""
    bins = defaultdict(list)
    for r in rows:
        if r["split"] == "train":
            bins[(r["length"], math.floor(r["precursor_mass"] / MASS_BIN))].append(r)
    passed = set()
    for r in rows if only is None else only:
        pool = [
            o
            for o in bins[(r["length"], math.floor(r["precursor_mass"] / MASS_BIN))]
            if r["split"] != "train" or o["group_id"] != r["group_id"]
        ]
        if pool:
            counts = Counter("".join(residues_of(o["answer"])) for o in pool)
            mode = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            passed |= {r["task_id"]} if mode == "".join(residues_of(r["answer"])) else set()
    return passed


def hard_checks(work: Path, report: dict, rows: list[dict], configs: dict, problems: Problems, quick: bool) -> list:
    """The ``hard`` config: one prompt, the plain rows, every rule of the variant rows, the variant counts. Returns the
    variant jobs for ``variant_check``."""
    census = json.loads((work / "stage" / "peak_census.json").read_text())
    problems.check(
        (census["percentiles"]["10"], census["percentiles"]["25"]) == SPARSE_RANGE, "peak census gives the N range"
    )
    by_id = {r["task_id"]: r for r in rows}
    hard_cases = {r["case_id"] for r in rows if r["hard"]}
    hard = [dict(h, split=s) for s in SPLITS for h in configs["hard"][s]]
    for h in hard:
        problems.check(h["question"] == HARD_QUESTION, "hard prompt", h["task_id"])
        problems.check(h["variant"] in ("none", *KINDS) and h["hard"], "variant column", h["task_id"])
    plain = [h for h in hard if h["variant"] == "none"]
    problems.check(
        sorted(h["task_id"] for h in plain) == sorted(r["task_id"] for r in rows if r["hard"]),
        "hard plain rows are the hard-flag tasks",
    )
    for h in plain:
        t = by_id.get(h["task_id"], {})
        same = all(h[k] == t.get(k) for k in t if k not in ("question", "rank"))
        extra = h["source_task_id"] == h["task_id"] and h["partner_task_id"] is None and h["partner_ratio"] is None
        problems.check(same and extra, "hard plain row equals its tasks row", h["task_id"])

    eligible = defaultdict(list)
    for r in rows:
        if r["length"] >= min(VARIANT_LENGTHS) and r["case_id"] not in hard_cases:
            eligible[r["case_id"]].append(r)
    pick = {
        c: min(rs, key=lambda r: hashlib.sha256(f"{SEED}:variant-row:{r['task_id']}".encode()).digest())
        for c, rs in eligible.items()
    }
    pool = defaultdict(list)
    for r in rows:
        pool[(r["split"], r["charge"])].append(r)
    variant_min = report["counts"]["variants"]["min_length"]
    variants = [h for h in hard if h["variant"] != "none"]
    per_case = Counter()
    jobs = []
    for v in variants:
        tid = v["task_id"]
        src = by_id.get(v["source_task_id"])
        problems.check(src is not None, "variant source is a task", tid)
        if src is None:
            continue
        problems.check(
            v["split"] == src["split"] and all(v[k] == src[k] for k in INHERITED), "variant inherits its source", tid
        )
        problems.check(v["case_id"] not in hard_cases, "variant: source case has no plain hard row", tid)
        problems.check(pick.get(v["case_id"], {}).get("task_id") == src["task_id"], "variant: seeded source row", tid)
        problems.check(v["variant"] == kind_of(v["case_id"]), "variant: seeded kind", tid)
        problems.check(v["length"] >= variant_min, "variant: minimum length", tid)
        per_case[v["case_id"]] += 1
        problems.check(tid == hashlib.sha1(f"{SEED}:{v['source_id']}".encode()).hexdigest()[:12], "task_id", tid)
        problems.check(v["dp_rank"] == 0 and v["rerank_rank"] == 0 and not v["dp_solved"], "variant: filter flags", tid)
        close = v["runner_up"] is not None and (
            v["runner_up_matched_ions"] >= v["matched_ions"]
            and v["runner_up_uncovered_bonds"] <= v["uncovered_bonds"]
            and v["runner_up_intensity_fraction"] >= 0.95 * v["matched_intensity_fraction"]
        )
        problems.check(v["runner_up_close"] == close, "runner_up_close", tid)
        problems.check(not composition_passes(v["answer"]), "variant: no composition guess passes", tid)
        job = {
            k: v[k]
            for k in (
                "task_id",
                "variant",
                "task_file",
                "dp_top5",
                "rerank_top5",
                "matched_ions",
                "matched_intensity_fraction",
                "uncovered_bonds",
                "alternatives_checked",
                "runner_up",
            )
        }
        job |= {"key": to_internal(v["answer"]), "source_file": src["task_file"]}
        if v["variant"] == "sparse":
            n = peaks_wanted(src["task_id"])
            problems.check(
                v["source_id"] == f"sparse:{src['source_id']}" and v["n_peaks"] == n, "variant: sparse id and N", tid
            )
            problems.check(v["partner_task_id"] is None and v["partner_ratio"] is None, "variant: partner", tid)
            job["n"] = n
        else:
            partner = by_id.get(v["partner_task_id"])
            problems.check(partner is not None, "variant: partner is a task", tid)
            if partner is None:
                continue
            problems.check(
                v["source_id"] == f"coisolated:{src['source_id']}+{partner['source_id']}",
                "variant: co-isolated id",
                tid,
            )
            problems.check(v["partner_ratio"] == ratio_wanted(src["task_id"]), "variant: partner ratio", tid)
            problems.check(partner["split"] == src["split"], "variant: partner in the same split", tid)
            problems.check(partner["group_id"] != src["group_id"], "variant: partner in another group", tid)
            problems.check(
                partner["charge"] == src["charge"] and in_window(partner["precursor_mz"], src["precursor_mz"]),
                "variant: partner in the isolation window",
                tid,
            )
            problems.check(
                abs(mass_of(to_internal(partner["answer"])) - mass_of(to_internal(src["answer"])))
                > PARTNER_PPM * (mass_of(to_internal(src["answer"])) + WATER),
                "variant: partner mass differs by more than 10 ppm",
                tid,
            )
            candidates = sorted(
                (
                    p
                    for p in pool[(src["split"], src["charge"])]
                    if in_window(p["precursor_mz"], src["precursor_mz"])
                    and p["group_id"] != src["group_id"]
                    and abs(p["precursor_mass"] - src["precursor_mass"]) > PARTNER_PPM * src["precursor_mass"]
                ),
                key=lambda p: hashlib.sha256(f"{SEED}:partner:{src['task_id']}:{p['task_id']}".encode()).digest(),
            )
            problems.check(
                partner["task_id"] in [p["task_id"] for p in candidates[:PARTNER_TRIES]], "variant: partner order", tid
            )
            job |= {"ratio": v["partner_ratio"], "partner_file": partner["task_file"]}
            job["partner_key"] = to_internal(partner["answer"])
        if not quick or v["split"] == "test":
            jobs.append(job)
    problems.check(not per_case or max(per_case.values()) == 1, "one variant per case")
    guessed = mass_bin_passes(rows, only=variants)
    problems.check(not guessed, "variant: mass-bin prior passes none", str(sorted(guessed)[:3]))

    sweep = report["counts"]["variants"]["by_min_length"]
    for n in VARIANT_LENGTHS:
        for split in SPLITS:
            for kind in KINDS:
                cases = sum(r["split"] == split and kind_of(c) == kind and r["length"] >= n for c, r in pick.items())
                problems.check(sweep[str(n)][split][kind]["cases"] == cases, "report variant sweep: cases", f"{n}")
                if n >= variant_min:
                    kept = sum(v["split"] == split and v["variant"] == kind and v["length"] >= n for v in variants)
                    problems.check(sweep[str(n)][split][kind]["kept"] == kept, "report variant sweep: kept", f"{n}")
    test_rows = {n: sum(sweep[str(n)]["test"][k]["kept"] for k in KINDS) for n in VARIANT_LENGTHS}
    problems.check(
        (test_rows[variant_min] >= VARIANT_TEST_ROWS or variant_min == min(VARIANT_LENGTHS))
        and all(test_rows[n] < VARIANT_TEST_ROWS for n in VARIANT_LENGTHS if n > variant_min),
        "variant length is the largest leaving 1,000 test rows",
    )
    for split in SPLITS:
        stats = report["configs"]["hard"][split]["by_variant"]
        found = Counter(h["variant"] for h in hard if h["split"] == split)
        problems.check(stats == dict(sorted(found.items())), "report variant counts", split)
    return jobs


def load_scoring(root: Path):
    path = root / "environments/peptide-sequencing/peptide_sequencing/scoring.py"
    spec = importlib.util.spec_from_file_location("peptide_scoring", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["peptide_scoring"] = module
    spec.loader.exec_module(module)
    return module


def scorer_checks(scoring, row: dict, problems: Problems) -> None:
    answer, pmz, z = row["answer"], row["precursor_mz"], row["charge"]

    def reward(text: str) -> float:
        return scoring.score_sequence(f"Some reasoning.\n\nAnswer: {text}", answer, pmz, z).reward

    gold = scoring.score_sequence(f"Answer: {answer}", answer, pmz, z)
    problems.check(gold.reward == 1.0 and gold.metrics["precursor_mass_match"] == 1.0, "scorer: gold", row["task_id"])
    swapped = answer.translate(str.maketrans("IL", "LI"))
    problems.check(reward(swapped) == 1.0 and reward(answer.lower()) == 1.0, "scorer: I/L and case", row["task_id"])
    tokens = re.findall(r"M\(ox\)|[A-Z]", answer)
    i = next((k for k in range(len(tokens) - 1) if residues_of(tokens[k]) != residues_of(tokens[k + 1])), None)
    misses = ["".join(tokens[:-1]), "".join(tokens) + "G", "", "PEPTIDE?"]
    if i is not None:
        misses.append("".join(tokens[:i] + [tokens[i + 1], tokens[i]] + tokens[i + 2 :]))
    if "M(ox)" in answer:
        misses.append(answer.replace("M(ox)", "M", 1))
    if row["runner_up"]:
        misses.append(row["runner_up"])
    problems.check(all(reward(m) == 0.0 for m in misses), "scorer: near misses score 0", row["task_id"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="~/peptide-sequencing")
    parser.add_argument("--dataset", help="Dataset directory (default <work-dir>/dataset).")
    parser.add_argument("--no-source", action="store_true", help="Skip re-reading the source files.")
    parser.add_argument("--quick", action="store_true", help="Re-run uniqueness and de novo on the test split only.")
    parser.add_argument("--rebuild", help="A second build from the same stage to compare with.")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--show", type=int, default=0, help="Print up to N failures of each kind in full.")
    args = parser.parse_args()
    work = Path(args.work_dir).expanduser()
    dataset = Path(args.dataset).expanduser() if args.dataset else work / "dataset"
    report = json.loads((dataset / "build_report.json").read_text())
    problems = Problems()
    started = time.time()

    configs = {c: load_config(dataset, c) for c in CONFIGS}
    rows = [dict(r, split=s) for s in SPLITS for r in configs["tasks"][s]]
    print(f"loaded {len(rows)} tasks ({time.time() - started:.0f}s)", flush=True)
    tags = sorted({f["file"] for f in report["provenance"]["files"]})
    stage = {}
    for path in tags:
        stage |= load_accepted(work / "stage" / f"{Path(path).name.split('-of-')[0]}-accepted.parquet")

    # ids, file format, file against the stage, spectrum rules, key
    seen_ids, seen_keys = Counter(), Counter()
    for r in rows:
        sid = r["source_id"]
        problems.check(r["task_id"] == hashlib.sha1(f"{SEED}:{sid}".encode()).hexdigest()[:12], "task_id", sid)
        seen_ids[r["task_id"]] += 1
        seen_keys["".join(residues_of(r["answer"]))] += 1
        problems.check(r["question"] == QUESTION, "question text", sid)
        problems.check(r["task_file_name"] == "spectrum.mgf", "task file name", sid)
        pmz, charge, mz, intensity, format_problems = parse_mgf(r["task_file"])
        problems.check(not format_problems, "file format", f"{sid}: {format_problems}")
        problems.check(f"{r['precursor_mz']:.5f}" == f"{pmz:.5f}" and charge == r["charge"], "file header", sid)
        s = stage.get(sid)
        problems.check(s is not None, "row is staged", sid)
        if s is None:
            continue
        problems.check(
            r["task_file"] == expected_mgf(s["precursor_mz"], s["charge"], s["mz"], s["intensity"]),
            "file equals staged spectrum",
            sid,
        )
        problems.check(
            r["answer"] == s["modified_sequence"] and r["peptide"] == s["peptide"], "key equals staged sequence", sid
        )
        problems.check(
            all(r[k] == s[k] for k in ("pool", "charge", "precursor_mz", "scan_number", "evidence_index", "hf_row")),
            "provenance equals the stage",
            sid,
        )
        problems.check(
            len(mz) == r["n_peaks"] and r["n_peaks"] >= MIN_PEAKS and bool(np.all(np.diff(mz) > 0)), "peaks", sid
        )
        rule = rule_broken(
            s["pool"], s["charge"], s["modified_sequence"], np.asarray(s["mz"], np.float64), s["precursor_mz"]
        )
        problems.check(rule is None, "spectrum rules", f"{sid}: {rule}")
        seq = to_internal(r["answer"])
        problems.check(seq is not None, "answer is a sequence", sid)
        if seq is None:
            continue
        expected = (mass_of(seq) + WATER + r["charge"] * PROTON) / r["charge"]
        problems.check(
            abs(r["precursor_error_ppm"] - (r["precursor_mz"] - expected) / expected * 1e6) < 1e-6,
            "precursor error",
            sid,
        )
        problems.check(abs(r["precursor_mass"] - (mass_of(seq) + WATER)) < 1e-6, "precursor mass", sid)
        problems.check(r["length"] == len(seq) and r["oxidised"] == ("o" in seq), "length and oxidation", sid)
        problems.check(r["case_id"] == seq.replace("o", "M"), "case_id", sid)
        problems.check(r["pool_type"] == CC0_POOLS.get(r["pool"]), "pool type", sid)
        problems.check(
            r["dp_rank"]
            == (
                [to_internal(p) for p in r["dp_top5"]].index(seq) + 1
                if seq in [to_internal(p) for p in r["dp_top5"]]
                else 0
            ),
            "dp_rank",
            sid,
        )
        problems.check(r["dp_solved"] == (r["dp_rank"] == 1), "dp_solved", sid)
        rerank = [to_internal(p) for p in r["rerank_top5"]]
        problems.check(
            r["rerank_rank"] == (rerank.index(seq) + 1 if seq in rerank else 0) and len(rerank) <= 5,
            "rerank_rank",
            sid,
        )
        problems.check(
            r["hard"] == (r["length"] >= HARD_MIN_LENGTH and r["dp_rank"] == 0 and r["rerank_rank"] == 0),
            "hard flag",
            sid,
        )
        close = r["runner_up"] is not None and (
            r["runner_up_matched_ions"] >= r["matched_ions"]
            and r["runner_up_uncovered_bonds"] <= r["uncovered_bonds"]
            and r["runner_up_intensity_fraction"] >= 0.95 * r["matched_intensity_fraction"]
        )
        problems.check(r["runner_up_close"] == close, "runner_up_close", sid)
    problems.check(max(seen_ids.values()) == 1, "task ids unique", str([k for k, v in seen_ids.items() if v > 1]))
    problems.check(
        max(seen_keys.values()) == 1, "one task per peptide", str([k for k, v in seen_keys.items() if v > 1][:3])
    )
    print(f"row checks done ({time.time() - started:.0f}s)", flush=True)

    # one spectrum per peptide: the best accepted one over all files
    best: dict[str, tuple] = {}
    for sid, s in stage.items():
        order = (
            s["uncovered_bonds"],
            -s["matched_ions"],
            -round(s["matched_intensity_fraction"], 12),
            hashlib.sha256(f"{SEED}:spectrum:{sid}".encode()).hexdigest(),
        )
        if s["key"] not in best or order < best[s["key"]][0]:
            best[s["key"]] = (order, sid)
    chosen = {sid for _, sid in best.values()}
    problems.check(all(r["source_id"] in chosen for r in rows), "best accepted spectrum per peptide")

    # memory flag from the cached UniProt sequences
    proteins = {}
    for p in report["provenance"]["top_proteins"]:
        fasta = (work / "sources" / "uniprot" / f"{p['accession']}.fasta").read_text()
        seq = "".join(line.strip() for line in fasta.splitlines() if not line.startswith(">"))
        problems.check(hashlib.sha256(seq.encode()).hexdigest() == p["sequence_sha256"], "UniProt pin", p["accession"])
        proteins[p["accession"]] = (p["symbol"], seq.replace("I", "L"))
    for r in rows:
        genes = sorted({sym for sym, seq in proteins.values() if r["case_id"] in seq})
        problems.check(r["memory_genes"] == genes and r["memory_risk"] == bool(genes), "memory_risk", r["source_id"])

    # groups, split, guess policies, order
    all_tasks = [s for sid, s in stage.items() if sid in chosen]
    cases = sorted({to_internal(s["modified_sequence"]).replace("o", "M") for s in all_tasks})
    group = peptide_groups(cases)
    for r in rows:
        problems.check(r["group_id"] == group[r["case_id"]], "group_id", r["source_id"])
    sizes = Counter(group[to_internal(s["modified_sequence"]).replace("o", "M")] for s in all_tasks)
    split_of = expected_splits(dict(sizes))
    for r in rows:
        problems.check(r["split"] == split_of[r["group_id"]], "split", r["source_id"])
    split_groups = defaultdict(set)
    for r in rows:
        split_groups[r["group_id"]].add(r["split"])
    problems.check(all(len(v) == 1 for v in split_groups.values()), "no group in two splits")
    by_id = {r["source_id"]: r for r in rows}
    full = []
    for s in all_tasks:
        if s["source_id"] in by_id:
            full.append(by_id[s["source_id"]])
        else:
            seq = to_internal(s["modified_sequence"])
            case = seq.replace("o", "M")
            full.append(
                {
                    "task_id": hashlib.sha1(f"{SEED}:{s['source_id']}".encode()).hexdigest()[:12],
                    "answer": s["modified_sequence"],
                    "length": len(seq),
                    "precursor_mass": mass_of(seq) + WATER,
                    "group_id": group[case],
                    "split": split_of[group[case]],
                }
            )
    guessable = mass_bin_passes(full) | {r["task_id"] for r in full if composition_passes(r["answer"])}
    kept_ids = {r["task_id"] for r in rows}
    problems.check(
        not (guessable & kept_ids), "no kept task passes a guess policy", str(sorted(guessable & kept_ids)[:3])
    )
    problems.check({r["task_id"] for r in full} - guessable == kept_ids, "every non-guessable peptide is a task")
    for split in SPLITS:
        members = [r for r in rows if r["split"] == split]
        expected = sorted(members, key=lambda r: hashlib.sha256(f"{SEED}:rank:{r['task_id']}".encode()).hexdigest())
        problems.check([r["task_id"] for r in expected] == [r["task_id"] for r in members], "seeded order", split)
        problems.check([r["rank"] for r in members] == list(range(len(members))), "rank values", split)
        hard = configs["hard"][split]
        expected = sorted(hard, key=lambda r: hashlib.sha256(f"{SEED}:hard-rank:{r['task_id']}".encode()).hexdigest())
        problems.check([r["task_id"] for r in expected] == [r["task_id"] for r in hard], "hard seeded order", split)
        problems.check([r["rank"] for r in hard] == list(range(len(hard))), "hard rank values", split)
        for config in CONFIGS:
            stats = report["configs"][config][split]
            n = len(configs[config][split])
            problems.check(stats["tasks"] == n, "report counts", f"{config}/{split}")
    problems.check(report["counts"]["tasks"] == len(rows), "report task count")
    problems.check(report["settings"]["hard_min_length"] == HARD_MIN_LENGTH, "report hard length")
    sweep = report["counts"]["hard_by_min_length"]
    for n in HARD_SWEEP:
        for split in SPLITS:
            long = [r for r in rows if r["split"] == split and r["length"] >= n]
            expected = {
                "tasks": len(long),
                "dp_top5": sum(r["dp_rank"] > 0 for r in long),
                "rerank_top5": sum(r["rerank_rank"] > 0 for r in long),
                "hard": sum(r["dp_rank"] == 0 and r["rerank_rank"] == 0 for r in long),
            }
            problems.check(sweep[str(n)][split] == expected, "report length sweep", f"{n}/{split}")
    problems.check(
        sum(sweep[str(HARD_MIN_LENGTH)][s]["hard"] for s in SPLITS) == report["counts"]["hard_tasks"],
        "report hard count",
    )
    problems.check(
        sweep[str(HARD_MIN_LENGTH)]["test"]["hard"] >= 1000
        and all(sweep[str(n)]["test"]["hard"] < 1000 for n in HARD_SWEEP if n > HARD_MIN_LENGTH),
        "hard length is the largest leaving 1,000 test tasks",
    )

    variant_jobs = hard_checks(work, report, rows, configs, problems, args.quick)
    print(f"hard checks done ({time.time() - started:.0f}s)", flush=True)

    # uniqueness, evidence, runner-up and de novo flags
    jobs = []
    for r in rows:
        if args.quick and r["split"] != "test":
            continue
        s = stage[r["source_id"]]
        jobs.append(
            {
                "task_id": r["task_id"],
                "key": to_internal(r["answer"]),
                "mz": s["mz"],
                "intensity": s["intensity"],
                "task_file": r["task_file"],
                **{
                    k: r[k]
                    for k in (
                        "charge",
                        "precursor_mz",
                        "matched_ions",
                        "matched_intensity_fraction",
                        "uncovered_bonds",
                        "alternatives_checked",
                        "runner_up",
                        "runner_up_matched_ions",
                        "runner_up_intensity_fraction",
                        "runner_up_uncovered_bonds",
                        "dp_top5",
                        "rerank_top5",
                    )
                },
            }
        )
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("forkserver")) as pool:
        for k, found in enumerate(pool.map(unique_check, jobs, chunksize=64)):
            problems.check(not found, "uniqueness, evidence and de novo flags", "; ".join(found))
            if (k + 1) % 20000 == 0:
                print(f"uniqueness {k + 1}/{len(jobs)} ({time.time() - started:.0f}s)", flush=True)
    print(f"uniqueness re-run on {len(jobs)} rows ({time.time() - started:.0f}s)", flush=True)
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("forkserver")) as pool:
        for found in pool.map(variant_check, variant_jobs, chunksize=16):
            problems.check(not found, "variant: file, coverage, filters and strict best", "; ".join(found))
    print(f"variant rules re-run on {len(variant_jobs)} rows ({time.time() - started:.0f}s)", flush=True)

    scoring = load_scoring(Path(__file__).resolve().parents[2])
    for r in rows:
        if not args.quick or r["split"] == "test":
            scorer_checks(scoring, r, problems)
    for split in SPLITS:
        for r in configs["hard"][split]:
            if r["variant"] != "none" and (not args.quick or split == "test"):
                gold = scoring.score_sequence(f"Answer: {r['answer']}", r["answer"], r["precursor_mz"], r["charge"])
                problems.check(gold.reward == 1.0, "scorer: gold (variant rows)", r["task_id"])

    if not args.no_source:
        with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("forkserver")) as pool:
            for result in pool.map(check_source_file, [str(work)] * len(tags), tags):
                for p in result["problems"]:
                    problems.check(False, "source", p)
                problems.check(True, "source", result["tag"])
                print(
                    f"source {result['tag']}: {result['rows']} rows, {result['rechecked_rejections']} rejections re-checked, {len(result['problems'])} problems ({time.time() - started:.0f}s)",
                    flush=True,
                )

    if args.rebuild:
        other = Path(args.rebuild).expanduser()
        for config in CONFIGS:
            mine, theirs = load_config(dataset, config), load_config(other, config)
            for split in SPLITS:
                a = [
                    (tuple(r[k] for k in KEY_COLUMNS), hashlib.sha256(r["task_file"]).hexdigest()) for r in mine[split]
                ]
                b = [
                    (tuple(r[k] for k in KEY_COLUMNS), hashlib.sha256(r["task_file"]).hexdigest())
                    for r in theirs[split]
                ]
                problems.check(a == b, "rebuild: key columns and file hashes", f"{config}/{split}")
        for f in sorted(p.relative_to(dataset) for p in dataset.rglob("*.parquet")):
            problems.check((dataset / f).read_bytes() == (other / f).read_bytes(), "rebuild: parquet bytes", str(f))
    print(f"done in {time.time() - started:.0f}s")
    return problems.report(args.show)


if __name__ == "__main__":
    sys.exit(main())
