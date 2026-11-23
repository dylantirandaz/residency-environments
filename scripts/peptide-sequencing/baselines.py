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
- the two programs behind the ``hard`` filter, run on the task file: the cheap de novo program of the generator
  (``generators/peptide-sequencing/denovo.py``), top-1 and top-5, and its 20 best paths re-ranked by fragment evidence
  (fewest bonds without a matched ion, then most matched ions, then most matched intensity), top-1 and top-5, broken
  down by peptide type and length;
- held out of the ``hard`` filter: the same program's 50 best paths re-ranked the same way, top-1 and top-5, run on
  every task of at least 12 residues that both filter programs miss (so on ``hard`` at every cutoff of the sweep);
- the sweep of the ``hard`` length cutoff L from 12 to 18: per L, the plain ``hard`` tasks per split, both filters'
  top-5 pass rates on the test tasks of at least L residues and the held-out program's rates on plain ``hard`` at that L;
- every policy above on the rows of the ``hard`` config, in total and per kind (plain, sparse, co-isolated); the
  programs run on each variant row's own file.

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
HELD_OUT_PATHS = 50
SWEEP = range(12, 19)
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


def program_answers(task_file: bytes) -> tuple[list[str], list[str]]:
    """The program's top 5 and its top 20 re-ranked by evidence (answer form)."""
    paths, reranked = denovo.program(task_file, k=denovo.RERANK_PATHS)
    return [denovo.answer_form(p) for p in paths[: denovo.TOP_K]], [
        denovo.answer_form(p) for p in reranked[: denovo.TOP_K]
    ]


def held_out_answers(task_file: bytes) -> list[str]:
    """The program's top 50 re-ranked by evidence, top 5 (answer form)."""
    _, reranked = denovo.program(task_file, k=HELD_OUT_PATHS)
    return [denovo.answer_form(p) for p in reranked[: denovo.TOP_K]]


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
    hard_rows = load(root, "hard")
    hard_ids = {r["task_id"] for r in hard_rows if r["variant"] == "none"}
    variants = [r for r in hard_rows if r["variant"] != "none"]
    min_length = json.loads((root / "build_report.json").read_text())["settings"]["hard_min_length"]
    print(
        f"{len(rows)} tasks, {len(hard_ids)} plain hard, {len(variants)} variant rows, cutoff {min_length} "
        f"({time.time() - started:.0f}s)",
        flush=True,
    )

    train = [r for r in rows if r["split"] == "train"]
    bins: dict[tuple, list[dict]] = defaultdict(list)
    for r in train:
        bins[(r["length"], math.floor(r["precursor_mass"] / MASS_BIN_DA))].append(r)
    by_mass = sorted(train, key=lambda r: r["precursor_mass"])
    masses = np.array([r["precursor_mass"] for r in by_mass])

    with ProcessPoolExecutor(args.workers) as pool:
        programs = list(pool.map(program_answers, [r["task_file"] for r in rows], chunksize=64))
        print(f"de novo program and re-ranker run on {len(rows)} tasks ({time.time() - started:.0f}s)", flush=True)
        dp5 = [passes_any(top5, r) for r, (top5, _) in zip(rows, programs)]
        rr5 = [passes_any(reranked, r) for r, (_, reranked) in zip(rows, programs)]
        unsolved = [
            k
            for k, r in enumerate(rows)
            if (r["length"] >= min(SWEEP) and not dp5[k] and not rr5[k]) or r["task_id"] in hard_ids
        ]
        held = dict(zip(unsolved, pool.map(held_out_answers, [rows[k]["task_file"] for k in unsolved], chunksize=16)))
        print(f"held-out program run on {len(unsolved)} unsolved long tasks ({time.time() - started:.0f}s)", flush=True)
        variant_programs = list(pool.map(program_answers, [r["task_file"] for r in variants], chunksize=16))
        variant_held = list(pool.map(held_out_answers, [r["task_file"] for r in variants], chunksize=16))
    print(f"all three programs run on {len(variants)} variant rows ({time.time() - started:.0f}s)", flush=True)

    names = [
        "mass-bin prior, told the length (pass@1)",
        "mass-bin prior, told the length (pass@5)",
        "precursor-mass lookup in train, 20 ppm (pass@1)",
        "precursor-mass lookup in train, 20 ppm (pass@5)",
        "composition told, random order (pass@1, expected)",
        "composition told, random order (pass@5, expected)",
        "composition told, four sorted orders (pass@4)",
        "filter: de novo program (pass@1)",
        "filter: de novo program (pass@5)",
        "filter: program top 20 re-ranked by fragment evidence (pass@1)",
        "filter: program top 20 re-ranked by fragment evidence (pass@5)",
        "held out: program top 50 re-ranked by fragment evidence (pass@1)",
        "held out: program top 50 re-ranked by fragment evidence (pass@5)",
    ]
    outcomes: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    clusters: dict[str, list[str]] = defaultdict(list)
    disagreements = Counter()
    held |= {len(rows) + j: h for j, h in enumerate(variant_held)}
    for k, (r, (top5, reranked)) in enumerate(zip([*rows, *variants], [*programs, *variant_programs])):
        variant = r.get("variant", "none")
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
        dp_rank = next((j + 1 for j, a in enumerate(top5) if passes_any([a], r)), 0)
        rerank_rank = next((j + 1 for j, a in enumerate(reranked) if passes_any([a], r)), 0)
        hard = r["length"] >= min_length and dp_rank == 0 and rerank_rank == 0
        disagreements["dp_rank"] += dp_rank != r["dp_rank"]
        disagreements["rerank_rank"] += rerank_rank != r["rerank_rank"]
        if variant == "none":
            disagreements["hard"] += hard != (r["task_id"] in hard_ids)
        else:
            disagreements["variant solved by a filter"] += dp_rank > 0 or rerank_rank > 0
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
            float(rerank_rank == 1),
            float(rerank_rank > 0),
        ]
        scopes = ["all", r["split"]] if variant == "none" else []
        if r["task_id"] in hard_ids or variant != "none":
            values += [passes_any(held[k][:1], r), passes_any(held[k][:5], r)]
            scopes += ["hard all", f"hard {r['split']}", f"hard all|{variant}", f"hard test|{variant}"][
                : 4 if r["split"] == "test" else 3
            ]
        length_bin = next(f"{a}-{b}" for a, b in LENGTH_BINS if a <= r["length"] <= b)
        for scope in scopes:
            for name, value in zip(names, values if scope.startswith("hard") else values[:11]):
                outcomes[scope][name].append(value)
            clusters[scope].append(r["case_id"])
            if scope in ("all", "test"):
                for group in (f"type {r['pool_type']}", f"length {length_bin}"):
                    for name, value in (("dp1", values[7]), ("dp5", values[8]), ("rr5", values[10])):
                        outcomes[f"{scope}|{group}"][name].append(value)
                    clusters[f"{scope}|{group}"].append(r["case_id"])
        for n in SWEEP:
            if r["length"] < n or variant != "none":
                continue
            if r["split"] == "test":
                outcomes[f"sweep {n} test"]["dp5"].append(values[8])
                outcomes[f"sweep {n} test"]["rr5"].append(values[10])
                clusters[f"sweep {n} test"].append(r["case_id"])
            if not values[8] and not values[10]:
                held5 = passes_any(held[k][:5], r)
                for scope in (f"sweep {n} hard {r['split']}", f"sweep {n} hard all"):
                    outcomes[scope]["held5"].append(held5)
                    clusters[scope].append(r["case_id"])
    print(f"disagreements with the stored flags: {dict(disagreements)}", flush=True)

    results = {scope: {n: summarize(v, clusters[scope]) for n, v in outcomes[scope].items()} for scope in outcomes}
    scopes = ("test", "all", "hard test", "hard all")
    header = ["policy"] + [f"{s.replace('all', 'all splits')} ({results[s][names[0]]['n']:,})" for s in scopes]
    main_table = table(
        header,
        [[n] + [percent(results[s][n]) if n in results[s] else "not run" for s in scopes] for n in names],
    )
    groups = sorted(
        {k.split("|")[1] for k in outcomes if "|" in k},
        key=lambda g: (g.startswith("length"), int(g.split()[1].split("-")[0]) if g.startswith("length") else g),
    )
    group_table = table(
        ["tasks", "test n", "test pass@1", "test pass@5", "test re-ranked pass@5", "all n", "all pass@5"]
        + ["all re-ranked pass@5"],
        [
            [g]
            + [
                x
                for s in ("test", "all")
                for x in (
                    f"{results[f'{s}|{g}']['dp1']['n']:,}" if f"{s}|{g}" in results else "0",
                    *([percent(results[f"{s}|{g}"]["dp1"]) if f"{s}|{g}" in results else "n/a"] if s == "test" else []),
                    percent(results[f"{s}|{g}"]["dp5"]) if f"{s}|{g}" in results else "n/a",
                    percent(results[f"{s}|{g}"]["rr5"]) if f"{s}|{g}" in results else "n/a",
                )
            ]
            for g in groups
        ],
    )

    kinds = ("none", "sparse", "coisolated")
    kind_scopes = [f"hard {s}|{k}" for k in kinds for s in ("test", "all")]
    kind_table = table(
        ["policy"]
        + [
            f"{k.replace('none', 'plain')} {s.replace('all', 'all splits')} ({results.get(f'hard {s}|{k}', {}).get(names[0], {'n': 0})['n']:,})"
            for k in kinds
            for s in ("test", "all")
        ],
        [[n] + [percent(results[s][n]) if s in results else "n/a" for s in kind_scopes] for n in names],
    )

    def count(scope: str) -> int:
        return results[scope]["held5"]["n"] if scope in results else 0

    sweep_rows = []
    for n in SWEEP:
        hard_counts = [count(f"sweep {n} hard {s}") for s in SPLITS]
        sweep_rows.append(
            [f"{n}{' (used)' if n == min_length else ''}"]
            + [f"{c:,}" for c in hard_counts]
            + [
                f"{results[f'sweep {n} test']['dp5']['n']:,}",
                percent(results[f"sweep {n} test"]["dp5"]),
                percent(results[f"sweep {n} test"]["rr5"]),
                percent(results[f"sweep {n} hard test"]["held5"]) if count(f"sweep {n} hard test") else "n/a",
                percent(results[f"sweep {n} hard all"]["held5"]) if count(f"sweep {n} hard all") else "n/a",
            ]
        )
    sweep_table = table(
        ["L", "hard train", "hard validation", "hard test", "test tasks >= L", "program pass@5", "re-ranked pass@5"]
        + ["held out pass@5, hard test", "held out pass@5, hard all"],
        sweep_rows,
    )
    kind_note = (
        "The `hard` config by kind of row: plain long spectra, sparse spectra (the source task's most intense peaks) "
        "and co-isolated spectra (the source task summed with another peptide's spectrum). All three programs run on "
        "each row's own file."
    )
    note = (
        "Pass rates under the environment's scorer, with 95% intervals clustered by `case_id`. The two prior "
        "policies use train tasks only (train tasks are judged against other groups), and the build drops every task "
        "the length-and-mass-bin prior or a sorted composition passes, so those rows read 0 by construction. The "
        "random-order rows are exact expectations for a guesser told the residues. The `hard` config holds the tasks "
        f"of at least {min_length} residues and the sparse and co-isolated rows that both filter programs miss at "
        "top-5, so their rows read 0 there. The held-out program (50 paths re-ranked) is not part of the filter; it "
        "was run only on the long tasks both filters miss and on the variant rows, so it reads `not run` on the full "
        "splits."
    )
    sweep_note = (
        "The `hard` cutoff L. Each row counts the tasks of at least L residues that both filter programs miss at "
        "top-5; the pass rates of the two filters are on the test tasks of at least L residues, and those of the "
        "held-out program on that row's `hard` set. The build uses the largest L that leaves at least 1,000 `hard` "
        "test tasks."
    )
    markdown = (
        main_table
        + "\n\n"
        + note
        + "\n\n"
        + sweep_note
        + "\n\n"
        + sweep_table
        + "\n\n"
        + kind_note
        + "\n\n"
        + kind_table
        + "\n\nThe filter programs by peptide type and length:\n\n"
        + group_table
    )
    payload = {
        "dataset": str(root),
        "tasks": len(rows),
        "hard": len(hard_rows),
        "hard_plain": len(hard_ids),
        "hard_by_variant": dict(Counter(r["variant"] for r in hard_rows)),
        "hard_min_length": min_length,
        "held_out_runs": len(unsolved),
        "flag_disagreements": dict(disagreements),
        "results": results,
        "markdown": markdown,
    }
    Path(args.json).write_text(json.dumps(payload, indent=1))
    Path(args.markdown).write_text("# peptide-sequencing baselines\n\n" + markdown + "\n")
    print(main_table)
    print(kind_table)
    print(sweep_table)
    print(f"done in {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
