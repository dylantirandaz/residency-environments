# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy==2.5.5",
#     "pyarrow==26.0.1",
# ]
# ///
"""Recompute every baseline of the ``peptide-sequencing`` README and dataset card from a built dataset.

Every policy reads only what a task shows (the MGF file) or the train split, and every answer is judged by the
environment's scorer:

- mass-bin prior: told the length, the five most common train sequences of that length in the precursor's 1 Da bin
  (train tasks are judged against other groups' train tasks);
- precursor-mass lookup: the five train sequences closest in mass to the precursor, within 20 ppm;
- composition told: the residues are known and only the order is guessed, as the expected pass rate of uniform random
  orderings (1/N and 5/N of the N distinct orderings), and as the four sorted orderings the build's filter tries;
- the cheap de novo program of the generator (``generators/peptide-sequencing/denovo.py``), top-1 and top-5, which
  agrees with the ``dp_rank`` column except on the few tasks where rounding the peaks to the MGF text changes a path,
  broken down by peptide type and length;
- held out of the ``hard`` filter: the same program's 20 best paths re-ranked by fragment evidence (fewest bonds
  without a matched ion, then most matched ions, then most matched intensity), top-1 and top-5.

    uv run scripts/peptide-sequencing/baselines.py --dataset ~/peptide-sequencing/dataset \\
        --json baselines.json --markdown baselines.md

Rates are on the test split and on the whole dataset of both configs, with 95% intervals clustered by ``case_id``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "generators/peptide-sequencing"))
import denovo  # noqa: E402

SPLITS = ("train", "validation", "test")
MASS_BIN_DA = 1.0
LOOKUP_PPM = 20.0
FRAGMENT_PPM = 20.0
RERANK_PATHS = 20
LENGTH_BINS = ((7, 9), (10, 12), (13, 16), (17, 25))


def load_scoring():
    path = ROOT / "environments/peptide-sequencing/peptide_sequencing/scoring.py"
    spec = importlib.util.spec_from_file_location("peptide_scoring", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["peptide_scoring"] = module
    spec.loader.exec_module(module)
    return module


scoring = load_scoring()


def passes_any(guesses: list[str], row: dict) -> float:
    reply = "Answer: {}"
    return float(
        any(
            scoring.score_sequence(reply.format(g), row["answer"], row["precursor_mz"], row["charge"]).reward
            for g in guesses
        )
    )


def parse(task_file: bytes) -> tuple[float, int, np.ndarray, np.ndarray]:
    lines = task_file.decode().splitlines()
    precursor = float(lines[1].split("=")[1])
    charge = int(lines[2].split("=")[1].rstrip("+"))
    peaks = np.array([line.split() for line in lines[3:-1]], dtype=float)
    return precursor, charge, peaks[:, 0], peaks[:, 1]


def evidence(seq: str, mz: np.ndarray, intensity: np.ndarray, charge: int) -> tuple[int, int, float]:
    """(uncovered bonds, -matched ions, -matched intensity): smaller is better."""
    m = np.array([denovo.RESIDUES[c] for c in seq])
    prefix = np.cumsum(m)[:-1]
    b = prefix + denovo.PROTON
    y = m.sum() - prefix + denovo.H2O + denovo.PROTON
    ions = [b, b - denovo.CO, y] + ([(b + denovo.PROTON) / 2, (y + denovo.PROTON) / 2] if charge == 3 else [])
    table = np.stack(ions, axis=1)
    i = np.clip(np.searchsorted(mz, table), 1, len(mz) - 1)
    near = np.where(np.abs(table - mz[i - 1]) <= np.abs(mz[i] - table), i - 1, i)
    hit = np.abs(mz[near] - table) <= FRAGMENT_PPM * 1e-6 * table
    return int((~hit.any(axis=1)).sum()), -int(hit.sum()), -float(intensity[np.unique(near[hit])].sum())


def program_answers(task_file: bytes) -> tuple[list[str], list[str]]:
    """The program's top 5, and its top 20 re-ranked by evidence (answer form)."""
    precursor, charge, mz, intensity = parse(task_file)
    paths = denovo.sequence(mz, intensity, precursor, charge, k=RERANK_PATHS)
    reranked = sorted(paths, key=lambda p: (evidence(p, mz, intensity, charge), p))
    return [denovo.answer_form(p) for p in paths[: denovo.TOP_K]], [denovo.answer_form(p) for p in reranked]


def residues(answer: str) -> list[str]:
    return re.findall(r"M\(OX\)|[A-Z]", answer.upper().replace("I", "L"))


def orderings(answer: str) -> int:
    tokens = residues(answer)
    n = math.factorial(len(tokens))
    for k in Counter(tokens).values():
        n //= math.factorial(k)
    return n


def sorted_orderings(answer: str) -> list[str]:
    tokens = residues(answer)
    out = []
    for base in (sorted(tokens), sorted(tokens, reverse=True)):
        out += ["".join(base), "".join([t for t in base if t not in ("K", "R")] + [t for t in base if t in ("K", "R")])]
    return out


def load(dataset: Path, config: str) -> list[dict]:
    rows = []
    for split in SPLITS:
        for f in sorted((dataset / config).glob(f"{split}-*.parquet")):
            rows += [dict(r, split=split) for r in pq.read_table(f).to_pylist()]
    return rows


def summarize(values: list[float], clusters: list[str]) -> dict:
    """Mean with a 95% normal interval whose variance is clustered by ``case_id`` (ratio estimator)."""
    if not values:
        return {"rate": None, "low": None, "high": None, "n": 0, "cases": 0}
    sums, counts = defaultdict(float), Counter()
    for v, c in zip(values, clusters):
        sums[c] += v
        counts[c] += 1
    n, rate = len(values), float(np.mean(values))
    s = np.array([sums[c] - rate * counts[c] for c in sums])
    se = math.sqrt(len(s) / max(len(s) - 1, 1) * float((s**2).sum())) / n
    return {
        "rate": rate,
        "low": max(0.0, rate - 1.96 * se),
        "high": min(1.0, rate + 1.96 * se),
        "n": n,
        "cases": len(sums),
    }


def percent(s: dict) -> str:
    if s["rate"] is None:
        return "n/a"
    return f"{100 * s['rate']:.2f}% ({100 * s['low']:.2f}-{100 * s['high']:.2f})"


def table(header: list[str], rows: list[list[str]]) -> str:
    cells = [header, *rows]
    widths = [max(len(r[k]) for r in cells) for k in range(len(header))]
    lines = ["| " + " | ".join(c.ljust(w) for c, w in zip(r, widths)) + " |" for r in cells]
    lines.insert(1, "| " + " | ".join("-" * w for w in widths) + " |")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="Built dataset directory.")
    parser.add_argument("--json", required=True)
    parser.add_argument("--markdown", required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    root = Path(args.dataset).expanduser()
    started = time.time()
    rows = load(root, "tasks")
    hard_ids = {r["task_id"] for r in load(root, "hard")}
    print(f"{len(rows)} tasks, {len(hard_ids)} hard ({time.time() - started:.0f}s)", flush=True)

    train = [r for r in rows if r["split"] == "train"]
    bins: dict[tuple, list[dict]] = defaultdict(list)
    for r in train:
        bins[(r["length"], math.floor(r["precursor_mass"] / MASS_BIN_DA))].append(r)
    by_mass = sorted(train, key=lambda r: r["precursor_mass"])
    masses = np.array([r["precursor_mass"] for r in by_mass])

    with ProcessPoolExecutor(args.workers) as pool:
        programs = list(pool.map(program_answers, [r["task_file"] for r in rows], chunksize=64))
    print(f"de novo program run on {len(rows)} tasks ({time.time() - started:.0f}s)", flush=True)

    names = [
        "mass-bin prior, told the length (pass@1)",
        "mass-bin prior, told the length (pass@5)",
        "precursor-mass lookup in train, 20 ppm (pass@1)",
        "precursor-mass lookup in train, 20 ppm (pass@5)",
        "composition told, random order (pass@1, expected)",
        "composition told, random order (pass@5, expected)",
        "composition told, four sorted orders (pass@4)",
        "de novo program (pass@1)",
        "de novo program (pass@5)",
        "held out: program top 20 re-ranked by fragment evidence (pass@1)",
        "held out: program top 20 re-ranked by fragment evidence (pass@5)",
    ]
    outcomes: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    clusters: dict[str, list[str]] = defaultdict(list)
    disagreements = 0
    for r, (top5, reranked) in zip(rows, programs):
        precursor_mass = (r["precursor_mz"] - scoring.PROTON) * r["charge"]
        same_bin = [
            o
            for o in bins[(r["length"], math.floor(r["precursor_mass"] / MASS_BIN_DA))]
            if r["split"] != "train" or o["group_id"] != r["group_id"]
        ]
        prior = [s for s, _ in sorted(Counter(o["answer"] for o in same_bin).items(), key=lambda kv: (-kv[1], kv[0]))]
        lo, hi = np.searchsorted(
            masses, [precursor_mass * (1 - LOOKUP_PPM * 1e-6), precursor_mass * (1 + LOOKUP_PPM * 1e-6)]
        )
        lookup = [
            o["answer"]
            for o in sorted(by_mass[lo:hi], key=lambda o: (abs(o["precursor_mass"] - precursor_mass), o["answer"]))
            if r["split"] != "train" or o["group_id"] != r["group_id"]
        ]
        n_orders = orderings(r["answer"])
        dp_rank = next((k + 1 for k, a in enumerate(top5) if passes_any([a], r)), 0)
        disagreements += dp_rank != r["dp_rank"]
        values = [
            passes_any(prior[:1], r),
            passes_any(prior[:5], r),
            passes_any(lookup[:1], r),
            passes_any(lookup[:5], r),
            1 / n_orders,
            min(1.0, 5 / n_orders),
            passes_any(sorted_orderings(r["answer"]), r),
            float(dp_rank == 1),
            float(dp_rank > 0),
            passes_any(reranked[:1], r),
            passes_any(reranked[:5], r),
        ]
        scopes = ["all", r["split"]]
        if r["task_id"] in hard_ids:
            scopes += ["hard all", f"hard {r['split']}"]
        length_bin = next(f"{a}-{b}" for a, b in LENGTH_BINS if a <= r["length"] <= b)
        for scope in scopes:
            for name, value in zip(names, values):
                outcomes[scope][name].append(value)
            clusters[scope].append(r["case_id"])
            if scope in ("all", "test"):
                for group in (f"type {r['pool_type']}", f"length {length_bin}"):
                    outcomes[f"{scope}|{group}"]["dp1"].append(values[7])
                    outcomes[f"{scope}|{group}"]["dp5"].append(values[8])
                    clusters[f"{scope}|{group}"].append(r["case_id"])
    print(f"the de novo program on the rounded MGF text differs from the dp_rank column on {disagreements} tasks")

    results = {scope: {n: summarize(v, clusters[scope]) for n, v in outcomes[scope].items()} for scope in outcomes}
    scopes = ("test", "all", "hard test", "hard all")
    header = ["policy"] + [f"{s.replace('all', 'all splits')} ({results[s][names[0]]['n']:,})" for s in scopes]
    main_table = table(header, [[n] + [percent(results[s][n]) for s in scopes] for n in names])
    groups = sorted(
        {k.split("|")[1] for k in outcomes if "|" in k},
        key=lambda g: (g.startswith("length"), int(g.split()[1].split("-")[0]) if g.startswith("length") else g),
    )
    group_table = table(
        ["tasks", "test n", "test pass@1", "test pass@5", "all n", "all pass@1", "all pass@5"],
        [
            [g]
            + [
                x
                for s in ("test", "all")
                for x in (
                    f"{results.get(f'{s}|{g}', {}).get('dp1', {'n': 0})['n']:,}",
                    percent(results[f"{s}|{g}"]["dp1"]) if f"{s}|{g}" in results else "n/a",
                    percent(results[f"{s}|{g}"]["dp5"]) if f"{s}|{g}" in results else "n/a",
                )
            ]
            for g in groups
        ],
    )
    note = (
        "Pass rates under the environment's scorer, with 95% intervals clustered by `case_id`. The two prior "
        "policies use train tasks only (train tasks are judged against other groups), and the build drops every task "
        "the length-and-mass-bin prior or a sorted composition passes, so those rows read 0 by construction. The "
        "random-order rows are exact expectations for a guesser told the residues. The `hard` config holds the tasks "
        "the de novo program misses at top-5, so its program rows read 0 there, except for the few tasks (counted in "
        "`dp_rank_disagreements`) where the build ran the program on the unrounded source peaks and this script runs it on "
        "the rounded MGF text; the re-ranked program is held out of that filter."
    )
    markdown = main_table + "\n\n" + note + "\n\nThe de novo program by peptide type and length:\n\n" + group_table
    payload = {
        "dataset": str(root),
        "tasks": len(rows),
        "hard": len(hard_ids),
        "dp_rank_disagreements": disagreements,
        "results": results,
        "markdown": markdown,
    }
    Path(args.json).write_text(json.dumps(payload, indent=1))
    Path(args.markdown).write_text("# peptide-sequencing baselines\n\n" + markdown + "\n")
    print(main_table)
    print(f"done in {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
