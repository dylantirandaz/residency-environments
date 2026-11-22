# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "datasets==5.2.0",
#     "numpy==2.5.5",
#     "pillow==12.1.1",
#     "pyarrow==26.0.1",
#     "scipy==1.18.1",
# ]
# ///
"""Recompute every baseline of the ``ied-eeg-events`` README and dataset card from a built dataset.

Blind policies, which never read the EEG, judged under both rules (``tasks``: F1 >= 0.8 at 0.2 s; ``strict``: every
mark paired within 0.2 s and at most max(1, k // 4) unpaired times for k marks):

- even spacing at the train split's 50/30/70/10/90th percentile count (pass@1 is the median count);
- told the true count, even spacing at five phases;
- the most frequent mark positions of the train split (0.4 s bins), at the five percentile counts;
- told the true count, the most frequent train positions, then the same list shifted by -0.4, -0.2, +0.2, +0.4 s;
- told the true count, the most frequent train positions for the count plus the ``strict`` allowance of
  max(1, k // 4) unpaired times, with the same shifts;
- told the true count, uniform random lists (pass@1 is the mean over 2,000 draws per task; pass@5 the chance that one
  of five draws passes);
- uniform random lists at the train median count, not told the count (same estimate).

Cheap detectors on each task's ``eeg.npy`` (the builder's own code): amplitude, line length and a nonlinear-energy
spike detector, with the threshold tuned on train for each rule (the flag columns, which must agree), and as an upper
reference a per-task oracle that picks the best threshold with the key. Mean F1 is reported for the tuned detectors.

The blind policies as the build's guess filter ran them (on the capped pool before the filter) come from
``build_report.json``. Rates are on the test split and on the whole dataset, with 95% bootstrap intervals over
patients (``case_id``). The pilot's model result is quoted for reference only. No model has been run on these tasks.

    uv run scripts/ied-eeg-events/baselines.py --work-dir ~/ied-eeg-events --json baselines.json --markdown baselines.md
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("train", "validation", "test")
RULES = ("tasks", "strict")
DRAWS = 2000
BOOTSTRAP = 2000
SEED = 20261121
PILOT = (
    "Pilot (21 Nov 2026, an earlier prompt and an exact-match rule, 8 windows of 6 patients, not these tasks): one "
    "Opus model run passed 0 of 8 exactly, mean F1 0.45; F1 >= 0.8 would have passed 2 of 8."
)


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def judge_factory(build):
    """The environment's scorer if it exists, else the builder's matching rule (same definition)."""
    path = ROOT / "environments/ied-eeg-events/ied_eeg_events/scoring.py"
    if path.exists():
        scoring = load(path, "ied_scoring")

        def judge(times, key, rule):
            return scoring.score_events("Answer: " + json.dumps(times), key, rule).reward == 1.0

        return judge, str(path.relative_to(ROOT))
    return build.passes, "generators/ied-eeg-events/build_dataset.py passes() (environment scorer not written yet)"


def read(root: Path) -> list[dict]:
    rows = []
    for split in SPLITS:
        for f in sorted((root / "tasks").glob(f"{split}-*.parquet")):
            for r in pq.read_table(f).to_pylist():
                r["split"] = split
                rows.append(r)
    return rows


def interval(values: dict[str, list[float]]) -> tuple[float, float, float]:
    """Mean over tasks and a 95% bootstrap interval resampling patients."""
    groups = sorted(values)
    flat = [v for g in groups for v in values[g]]
    rng = np.random.default_rng(SEED)
    sums = np.array([sum(values[g]) for g in groups])
    sizes = np.array([len(values[g]) for g in groups])
    stats = []
    for _ in range(BOOTSTRAP):
        k = rng.integers(0, len(groups), len(groups))
        stats.append(sums[k].sum() / sizes[k].sum())
    return float(np.mean(flat)), float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def summarise(rows: list[dict], per_task: dict[str, float]) -> dict:
    out = {}
    for scope, members in (("test", [r for r in rows if r["split"] == "test"]), ("all", rows)):
        values = defaultdict(list)
        for r in members:
            values[r["case_id"]].append(per_task[r["task_id"]])
        mean, low, high = interval(values)
        # Six decimals, so the one-decimal percentages printed from these rates are not rounded twice
        # (90 of 213 is 0.422535; rounding to 0.4225 first would print 42.2% instead of 42.3%).
        out[scope] = {"rate": round(mean, 6), "ci95": [round(low, 6), round(high, 6)], "n": len(members)}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="~/ied-eeg-events")
    parser.add_argument("--dataset", help="Dataset directory (default <work-dir>/dataset).")
    parser.add_argument("--json", help="Write the results here.")
    parser.add_argument("--markdown", help="Write the table here.")
    args = parser.parse_args()
    work = Path(args.work_dir).expanduser()
    root = Path(args.dataset).expanduser() if args.dataset else work / "dataset"
    build = load(ROOT / "generators/ied-eeg-events/build_dataset.py", "ied_build")
    judge, scorer = judge_factory(build)
    report = json.loads((root / "build_report.json").read_text())
    rows = read(root)
    train_counts = [r["n_ied"] for r in rows if r["split"] == "train"]
    quantile_counts = [max(1, round(float(np.percentile(train_counts, q)))) for q in build.QUANTILES]
    median_count = quantile_counts[0]
    train_positions = [t for r in rows if r["split"] == "train" for t in r["ied_times_s"]]
    print(f"{len(rows)} tasks; train count quantiles {quantile_counts}; scorer {scorer}", flush=True)

    results: dict[str, dict] = {}

    def record(name: str, rule: str, k: str, per_task: dict[str, float]) -> None:
        results.setdefault(name, {}).setdefault(rule, {})[k] = summarise(rows, per_task)

    def allowance(n: int) -> int:
        return max(1, n // build.STRICT_MARKS_PER_EXTRA)

    rng = random.Random(SEED)
    for rule in RULES:
        fixed = {
            "spaced at train count quantiles": lambda r: [build.spaced(c) for c in quantile_counts],
            "spaced, told the count": lambda r: [build.spaced(r["n_ied"], p) for p in build.PHASES],
            "train position prior at train count quantiles": lambda r: [
                build.position_prior(train_positions, c) for c in quantile_counts
            ],
            "train position prior, told the count": lambda r: [
                [round(t + d, 3) for t in build.position_prior(train_positions, r["n_ied"])] for d in build.SHIFTS
            ],
            "train position prior, told the count plus the allowance": lambda r: [
                [round(t + d, 3) for t in build.position_prior(train_positions, r["n_ied"] + allowance(r["n_ied"]))]
                for d in build.SHIFTS
            ],
        }
        for name, guesses in fixed.items():
            hits = {r["task_id"]: [judge(g, r["ied_times_s"], rule) for g in guesses(r)] for r in rows}
            record(name, rule, "pass@1", {t: float(g[0]) for t, g in hits.items()})
            record(name, rule, "pass@5", {t: float(any(g)) for t, g in hits.items()})
        for name, count in (("uniform, told the count", None), ("uniform at the train median count", median_count)):
            p1 = {}
            for r in rows:
                n = count or r["n_ied"]
                draws = [
                    sorted(round(rng.uniform(build.EDGE_S, 60 - build.EDGE_S), 3) for _ in range(n))
                    for _ in range(DRAWS)
                ]
                p = float(np.mean([judge(d, r["ied_times_s"], rule) for d in draws]))
                p1[r["task_id"]] = p
            record(name, rule, "pass@1", p1)
            record(name, rule, "pass@5", {t: 1 - (1 - p) ** 5 for t, p in p1.items()})
    print("blind policies done", flush=True)

    tuned = report["detectors"]
    disagreements = 0
    f1s = {d: {} for d in build.DETECTORS}
    oracle = {d: {rule: {} for rule in RULES} for d in build.DETECTORS}
    tuned_hits = {d: {rule: {} for rule in RULES} for d in build.DETECTORS}
    for r in rows:
        x = np.load(io.BytesIO(r["task_file"]))
        key = r["ied_times_s"]
        for d in build.DETECTORS:
            score = build.detector_score(x, d)
            lists = [build.detect(score, t) for t in build.THRESHOLDS]
            for rule in RULES:
                chosen = build.detect(score, tuned[d][rule]["threshold"])
                hit = judge(chosen, key, rule)
                suffix = "" if rule == "tasks" else "_strict"
                disagreements += hit != r[f"{d}_solved{suffix}"]
                tuned_hits[d][rule][r["task_id"]] = float(hit)
                oracle[d][rule][r["task_id"]] = float(any(judge(t, key, rule) for t in lists))
            f1s[d][r["task_id"]] = build.f1_of(build.detect(score, tuned[d]["tasks"]["threshold"]), key)
    print(f"detectors done; flag disagreements {disagreements}", flush=True)
    for d in build.DETECTORS:
        for rule in RULES:
            record(f"{d.replace('_', ' ')} (threshold tuned on train)", rule, "pass@1", tuned_hits[d][rule])
            record(f"{d.replace('_', ' ')} (per-task oracle threshold)", rule, "pass@1", oracle[d][rule])
    for rule in RULES:
        union = {t: float(any(tuned_hits[d][rule][t] for d in build.DETECTORS)) for t in tuned_hits["amplitude"][rule]}
        record("any tuned detector", rule, "pass@1", union)
        union = {t: float(any(oracle[d][rule][t] for d in build.DETECTORS)) for t in oracle["amplitude"][rule]}
        record("any detector, per-task oracle threshold", rule, "pass@1", union)
    mean_f1 = {d.replace("_", " "): summarise(rows, f1s[d]) for d in build.DETECTORS}

    out = {
        "scorer": scorer,
        "tasks": len(rows),
        "test_tasks": sum(r["split"] == "test" for r in rows),
        "train_count_quantiles": quantile_counts,
        "policies": results,
        "detector_mean_f1_tasks_threshold": mean_f1,
        "flag_disagreements": disagreements,
        "build_guess_filter": report["blind_hits"],
        "capped_pool": report["funnel"]["capped"],
        "pilot": PILOT,
    }
    out["markdown"] = markdown(out)
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1))
    if args.markdown:
        Path(args.markdown).write_text(out["markdown"] + "\n")
    print(out["markdown"])
    return int(disagreements > 0)


def padded_table(header: list[str], rows: list[list[str]]) -> str:
    """A Markdown table with padded columns; every column but the first two is right-aligned."""
    widths = [max(3, *(len(r[k]) for r in [header, *rows])) for k in range(len(header))]

    def line(row: list[str]) -> str:
        return (
            "| " + " | ".join(c.ljust(w) if k < 2 else c.rjust(w) for k, (c, w) in enumerate(zip(row, widths))) + " |"
        )

    rule = "| " + " | ".join("-" * w if k < 2 else "-" * (w - 1) + ":" for k, w in enumerate(widths)) + " |"
    return "\n".join([line(header), rule, *(line(r) for r in rows)])


def pct(x: dict) -> str:
    return f"{100 * x['rate']:.1f}% ({100 * x['ci95'][0]:.1f}-{100 * x['ci95'][1]:.1f})"


def markdown(out: dict) -> str:
    rows = []
    for name, by_rule in out["policies"].items():
        for rule, ks in by_rule.items():
            p5 = ks.get("pass@5")
            rows.append(
                [
                    name,
                    rule,
                    pct(ks["pass@1"]["test"]),
                    pct(p5["test"]) if p5 else "",
                    pct(ks["pass@1"]["all"]),
                    pct(p5["all"]) if p5 else "",
                ]
            )
    table = padded_table(["policy", "rule", "test pass@1", "test pass@5", "all pass@1", "all pass@5"], rows)
    n_test, n_all = out["test_tasks"], out["tasks"]
    f1 = ", ".join(
        f"{d} {v['test']['rate']:.2f} (test) / {v['all']['rate']:.2f} (all)"
        for d, v in out["detector_mean_f1_tasks_threshold"].items()
    )
    guess = " ".join(
        f"`{rule}`: "
        + "; ".join(f"{name.replace('_', ' ')} {v['pass1']} / {v['pass5']}" for name, v in hits.items())
        + "."
        for rule, hits in out["build_guess_filter"].items()
    )
    return "\n".join(
        [
            f"{n_test} test tasks, {n_all} tasks in all; 95% bootstrap intervals over patients in parentheses. "
            "Detectors make one attempt. Train count quantiles (50/30/70/10/90th): "
            f"{', '.join(map(str, out['train_count_quantiles']))}.",
            "",
            table,
            "",
            f"Mean F1 of the tuned detectors (threshold tuned for `tasks`): {f1}.",
            "",
            f"The build's guess filter on the {out['capped_pool']} capped windows (passes at pass@1 / any of five): "
            f"{guess}",
            "",
            out["pilot"],
        ]
    )


if __name__ == "__main__":
    sys.exit(main())
