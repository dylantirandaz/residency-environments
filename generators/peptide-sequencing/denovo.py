"""The cheap de novo sequencer behind the ``dp_*`` columns and the ``hard`` config of ``peptide-sequencing``.

A spectrum-graph dynamic program of the size a short script would have: the cleaned-up version of the design study's
scout and skeptic scripts. Shared by ``build_dataset.py`` (flags and de novo alternatives for the uniqueness rule),
``validate_dataset.py`` (re-runs it on every checked row) and ``scripts/peptide-sequencing/baselines.py``. It reads
only what a task file holds: the peaks, the precursor m/z and the charge.

1. Every peak becomes candidate prefix masses (the residue mass of the first k residues): as a b ion, as a y ion,
   as an a ion (half weight) and, for charge 3, as a doubly charged b or y ion (half weight). A peak's weight falls
   with its intensity rank, ``log2(n + 1) - log2(rank + 1)``.
2. Candidates closer than 40 ppm merge into one node whose score is the sum of their weights minus ``NODE_PENALTY``;
   node 0 is the empty prefix and the last node the full residue mass from the precursor.
3. An edge joins two nodes whose mass difference is one residue mass within 40 ppm plus 5 mDa. The program keeps the
   ``k`` best distinct paths into every node; a path's score is the sum of its node scores minus a small penalty for
   each edge's mass error.

4. The re-ranker (``reranked``) takes the program's ``RERANK_PATHS`` best paths and orders them by fragment evidence:
   fewest bonds without a matched ion, then most matched ions, then most matched intensity (b, a and y ions within
   20 ppm and, for charge 3, doubly charged b and y).

``program`` runs both on a task file. Sequences use one character per residue: the 19 one-letter codes without ``I`` (``L`` stands for both) and ``m`` for
oxidised methionine. ``answer_form`` writes them the way the dataset's answers do.
"""

from __future__ import annotations

import numpy as np

PROTON = 1.00727646688
H2O = 18.0105646863
CO = 27.9949146221
RESIDUES = {
    "G": 57.02146372,
    "A": 71.03711379,
    "S": 87.03202841,
    "P": 97.05276385,
    "V": 99.06841391,
    "T": 101.04767847,
    "C": 160.03064850,
    "L": 113.08406398,
    "N": 114.04292744,
    "D": 115.02694303,
    "Q": 128.05857751,
    "K": 128.09496302,
    "E": 129.04259309,
    "M": 131.04048508,
    "H": 137.05891186,
    "F": 147.06841391,
    "R": 156.10111103,
    "Y": 163.06332853,
    "W": 186.07931295,
    "m": 147.03539970,
}
"""Monoisotopic residue masses (Unimod); C carries carbamidomethylation and ``m`` is M + 15.99491462."""
NODE_PENALTY = 4.0
"""Subtracted from every node's score so that paths do not collect weak nodes. Chosen on the 1,837 spectra a trial
build accepted from the first 30 row groups of the source's test file: penalties of 1, 2, 3, 4 and 5 solved 612, 687,
712, 715 and 690 at top-1 and 962, 1,022, 1,061, 1,067 and 1,054 at top-5."""
NODE_PPM = 40e-6
EDGE_PPM = 40e-6
EDGE_SLACK = 0.005
EDGE_ERROR_PENALTY = 0.1
TOP_K = 5
RERANK_PATHS = 20
"""Paths the re-ranker orders; its top ``TOP_K`` sets the ``rerank_*`` flags."""
FRAGMENT_PPM = 20.0
"""A fragment ion matches a peak within this tolerance in the re-ranker's evidence (Orbitrap readout)."""

_TOKENS = sorted(RESIDUES, key=RESIDUES.get)
_MASSES = np.array([RESIDUES[t] for t in _TOKENS])


def answer_form(seq: str) -> str:
    return seq.replace("m", "M(ox)")


def prefix_nodes(
    mz: np.ndarray, intensity: np.ndarray, residue_mass: float, charge: int
) -> tuple[np.ndarray, np.ndarray]:
    """Node masses (sorted, starting at 0 and ending at ``residue_mass``) and node scores."""
    rank = np.empty(len(mz))
    rank[np.argsort(-intensity, kind="stable")] = np.arange(len(mz))
    weight = np.maximum(0.0, np.log2(len(mz) + 1) - np.log2(rank + 1))
    masses = [mz - PROTON, residue_mass - (mz - PROTON - H2O), mz - PROTON + CO]
    weights = [weight, weight, 0.5 * weight]
    if charge >= 3:
        single = 2 * mz - PROTON
        masses += [single - PROTON, residue_mass - (single - PROTON - H2O)]
        weights += [0.5 * weight, 0.5 * weight]
    x, s = np.concatenate(masses), np.concatenate(weights)
    keep = (x > 50.0) & (x < residue_mass - 50.0)
    order = np.argsort(x[keep], kind="stable")
    x, s = x[keep][order], s[keep][order]
    starts = (
        np.concatenate([[True], np.diff(x) >= np.maximum(x[1:], 200.0) * NODE_PPM]) if len(x) else np.array([], bool)
    )
    group = np.cumsum(starts) - 1
    node_mass = x[starts]
    node_score = np.bincount(group, weights=s, minlength=len(node_mass)) - NODE_PENALTY
    return np.concatenate([[0.0], node_mass, [residue_mass]]), np.concatenate([[0.0], node_score, [0.0]])


def edges(nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Every (to, from, residue index, relative error) whose mass difference is one residue, sorted by ``to``."""
    lo = np.searchsorted(nodes, nodes - _MASSES[-1] - 0.1)
    hi = np.searchsorted(nodes, nodes - _MASSES[0] + 0.1)
    to = np.repeat(np.arange(len(nodes)), hi - lo)
    start = np.repeat(lo - np.concatenate([[0], np.cumsum(hi - lo)[:-1]]), hi - lo)
    frm = start + np.arange(len(to))
    diff = nodes[to] - nodes[frm]
    tolerance = np.maximum(nodes[to], 200.0) * EDGE_PPM + EDGE_SLACK
    nearest = np.searchsorted(_MASSES, diff)
    found = []
    for offset in (-1, 0, 1):
        residue = np.clip(nearest + offset, 0, len(_MASSES) - 1)
        error = np.abs(_MASSES[residue] - diff)
        ok = (error <= tolerance) & (nearest + offset >= 0) & (nearest + offset < len(_MASSES))
        found.append((to[ok], frm[ok], residue[ok], error[ok] / tolerance[ok]))
    to, frm, residue, error = (np.concatenate([f[k] for f in found]) for k in range(4))
    order = np.lexsort((residue, frm, to))
    return to[order], frm[order], residue[order], error[order]


def sequence(mz: np.ndarray, intensity: np.ndarray, precursor_mz: float, charge: int, k: int = TOP_K) -> list[str]:
    """Up to ``k`` distinct sequences, best first; empty when no path joins the empty prefix to the full mass."""
    residue_mass = (precursor_mz - PROTON) * charge - H2O
    nodes, score = prefix_nodes(np.asarray(mz, float), np.asarray(intensity, float), residue_mass, charge)
    to, frm, residue, error = edges(nodes)
    bounds = np.searchsorted(to, np.arange(len(nodes) + 1))
    best: list[list[tuple[float, str]]] = [[] for _ in nodes]
    best[0] = [(0.0, "")]
    for j in range(1, len(nodes)):
        options = [
            (path_score + score[j] - EDGE_ERROR_PENALTY * e, path + _TOKENS[r])
            for i, r, e in zip(
                frm[bounds[j] : bounds[j + 1]], residue[bounds[j] : bounds[j + 1]], error[bounds[j] : bounds[j + 1]]
            )
            for path_score, path in best[i]
        ]
        kept: dict[str, float] = {}
        for value, path in sorted(options, key=lambda o: (-o[0], o[1])):
            if path not in kept:
                kept[path] = value
                if len(kept) == k:
                    break
        best[j] = [(value, path) for path, value in kept.items()]
    return [path for _, path in best[-1]]


def parse_mgf(task_file: bytes) -> tuple[float, int, np.ndarray, np.ndarray]:
    """Precursor m/z, charge, peak m/z and intensities of a task file (``BEGIN IONS``, ``PEPMASS``, ``CHARGE``, peaks)."""
    lines = task_file.decode().splitlines()
    precursor = float(lines[1].split("=")[1])
    charge = int(lines[2].split("=")[1].rstrip("+"))
    peaks = np.array([line.split() for line in lines[3:-1]], dtype=float)
    return precursor, charge, peaks[:, 0], peaks[:, 1]


def evidence(seq: str, mz: np.ndarray, intensity: np.ndarray, charge: int) -> tuple[int, int, float]:
    """(uncovered bonds, -matched ions, -matched intensity) of a sequence: smaller is better."""
    m = np.array([RESIDUES[c] for c in seq])
    prefix = np.cumsum(m)[:-1]
    b = prefix + PROTON
    y = m.sum() - prefix + H2O + PROTON
    ions = [b, b - CO, y] + ([(b + PROTON) / 2, (y + PROTON) / 2] if charge == 3 else [])
    table = np.stack(ions, axis=1)
    i = np.clip(np.searchsorted(mz, table), 1, len(mz) - 1)
    near = np.where(np.abs(table - mz[i - 1]) <= np.abs(mz[i] - table), i - 1, i)
    hit = np.abs(mz[near] - table) <= FRAGMENT_PPM * 1e-6 * table
    return int((~hit.any(axis=1)).sum()), -int(hit.sum()), -float(intensity[np.unique(near[hit])].sum())


def reranked(paths: list[str], mz: np.ndarray, intensity: np.ndarray, charge: int) -> list[str]:
    """``paths`` ordered by fragment evidence (ties by sequence)."""
    return sorted(paths, key=lambda p: (evidence(p, mz, intensity, charge), p))


def program(task_file: bytes, k: int = RERANK_PATHS) -> tuple[list[str], list[str]]:
    """The program's ``k`` best paths for a task file, and the same paths re-ranked by fragment evidence."""
    precursor, charge, mz, intensity = parse_mgf(task_file)
    paths = sequence(mz, intensity, precursor, charge, k=k)
    return paths, reranked(paths, mz, intensity, charge)
