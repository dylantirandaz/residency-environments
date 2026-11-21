# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Summarize ``ied-eeg-events`` eval runs as a benchmark table.

    uv run scripts/ied-eeg-events/report.py ~/outputs/ied-eeg-events--<model>--<harness>--<id> [...]

For each run directory (one containing ``traces.jsonl``) it prints the run as a whole (in bold), by the number of
discharges in the key (2, 3 to 4, 5 to 15) and by whether a cheap detector passes the task under the run's rule (the
dataset's ``cheap_solved`` flag for a ``tasks`` run, ``cheap_solved_strict`` for a ``strict`` run). A row gives the
tasks, patients and finished rollouts, the pass rate under the run's rule (the chance one rollout passes) with a 95%
interval, the pass rate under the other rule (from the metrics, which record both), the share of rollouts that listed
as many times as the key has marks, the mean F1 of a one-to-one pairing within 0.2 s (how close a failed answer was),
the share of replies that could be parsed, and the number of rollouts that ended in an error (left out, never averaged
in silently). For an agent harness it adds ``at turn limit``, the share of rollouts stopped by the turn cap before they
answered.

With several rollouts per task it adds ``mixed``, the share of tasks some rollouts passed and others failed (the only
tasks a group-relative RL update learns from), and a second table with ``pass@k`` for k = 1 to the number of rollouts:
the chance that at least one of k rollouts of a task passes, estimated without bias from the n rollouts that were run
(Chen et al., 2021).

Several tasks come from one patient (different 60 s windows of one record), so the tasks are not independent. The 95%
intervals treat the patients (``case_id``) as the sampled units: a normal interval from the cluster-robust variance of
a mean over patients. It covers the spread between tasks as well as between attempts, and it also works with one
rollout per task. A rollout that hit an infrastructure error (sandbox, network, transient provider fault) and then
succeeded on retry counts as a normal rollout. A rollout in which any try hit the model provider's image cap
("Downloaded image content cannot exceed 30MB"; Pi resends every image the agent opened) is a failed rollout with no
answer: the agent's own context reached the cap, as with a context-window overflow, so a retry that got under it does
not count.

With ``--base RUN`` it also compares each run with that one on the tasks both ran (a trained policy against its base
model), as a whole and by tier: the pass rate of each, their difference with a 95% interval clustered by patient, and
the tasks with at least one pass.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

IMAGE_CAP = "Downloaded image content cannot exceed"
OTHER = {"tasks": ("strict", "events/strict_pass"), "strict": ("tasks", "events/f1_pass")}
"""For a run under one rule: the other rule and the metric that records a pass under it."""


def cheap(d: dict) -> bool:
    """The cheap-detector flag for the run's rule."""
    return d["cheap_solved_strict"] if d["rule"] == "strict" else d["cheap_solved"]


TIERS = (
    ("2 IEDs", lambda d: d["n_ied"] == 2),
    ("3-4 IEDs", lambda d: 3 <= d["n_ied"] <= 4),
    ("5-15 IEDs", lambda d: 5 <= d["n_ied"] <= 15),
    ("a cheap detector passes", cheap),
    ("no cheap detector passes", lambda d: not cheap(d)),
)
"""Rows after the whole run: by discharge count, then by the cheap-detector flag of the run's rule."""


def new_entry() -> dict:
    return {"passed": [], "other": [], "f1": [], "count": [], "answered": [], "capped": [], "errors": 0, "data": None}


def load(run: Path) -> dict[str, dict]:
    """Per task: passes under the run's rule and the other one, F1, count and parse flags (one per finished rollout),
    errored rollouts, and the task data."""
    tasks: dict[str, dict] = defaultdict(new_entry)
    with (run / "traces.jsonl").open() as handle:
        for line in handle:
            for trace in json.loads(line)["traces"]:
                data = trace["task"]["data"]
                entry = tasks[data["row_key"]]
                entry["data"] = data
                rewards, metrics = trace.get("rewards") or {}, trace.get("metrics") or {}
                image_cap = any(
                    e["type"] == "ProviderError" and IMAGE_CAP in e["message"] for e in trace.get("errors") or []
                )
                if not image_cap and (not trace.get("ok") or not rewards):
                    entry["errors"] += 1
                    continue
                entry["passed"].append(
                    not image_cap and sum(r["score"] * r["weight"] for r in rewards.values()) >= 0.999
                )
                entry["other"].append(not image_cap and metrics[OTHER[data["rule"]][1]] == 1.0)
                entry["f1"].append(0.0 if image_cap else metrics["events/f1"])
                entry["count"].append(
                    0.0
                    if image_cap
                    else float(
                        metrics["events/answered"] == 1.0 and metrics["events/n_predicted"] == metrics["events/n_key"]
                    )
                )
                entry["answered"].append(0.0 if image_cap else metrics["events/answered"])
                entry["capped"].append(trace.get("stop_condition") == "max_turns")
    return dict(tasks)


def finished(entries: list[dict]) -> list[dict]:
    """The tasks with at least one rollout that did not end in an error."""
    return [e for e in entries if e["passed"]]


def in_tier(entry: dict, rule) -> bool:
    return rule(entry["data"])


def pass_at_k(n: int, c: int, k: int) -> float:
    """Chance that at least one of k rollouts passes, from c passes in n (the unbiased estimator of Chen et al., 2021)."""
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def clustered_interval(values: list[float], clusters: list[str]) -> tuple[float, float] | None:
    """95% normal interval of the mean of per-task values when tasks come in clusters (patients).

    The variance is the cluster-robust variance of a mean: the sum over clusters of (cluster sum - cluster size * mean)
    squared, divided by the number of tasks squared, times G / (G - 1) for G clusters. None with fewer than two clusters.
    """
    mean = statistics.fmean(values)
    residuals: dict[str, float] = defaultdict(float)
    for value, cluster in zip(values, clusters, strict=True):
        residuals[cluster] += value - mean
    groups = len(residuals)
    if groups < 2:
        return None
    variance = groups / (groups - 1) * sum(r * r for r in residuals.values()) / len(values) ** 2
    half = 1.96 * math.sqrt(variance)
    return mean - half, mean + half


def patient_ids(entries: list[dict]) -> list[str]:
    return [e["data"]["case_id"] for e in entries]


def row(label: str, entries: list[dict], grouped: bool, bold: bool, capped: bool) -> list[str]:
    done = finished(entries)
    rates = [statistics.fmean(e["passed"]) for e in done]
    rate = statistics.fmean(rates)
    bounds = clustered_interval(rates, patient_ids(done))
    cells = [
        f"**{label}**" if bold else label,
        str(len(done)),
        str(len(set(patient_ids(done)))),
        str(sum(len(e["passed"]) for e in done)),
        f"**{rate:.3f}**" if bold else f"{rate:.3f}",
        "n/a" if bounds is None else f"{max(bounds[0], 0.0):.3f} to {min(bounds[1], 1.0):.3f}",
        f"{statistics.fmean(o for e in done for o in e['other']):.3f}",
        f"{statistics.fmean(c for e in done for c in e['count']):.0%}",
        f"{statistics.fmean(f for e in done for f in e['f1']):.3f}",
    ]
    if grouped:
        cells.append(f"{statistics.fmean(0 < sum(e['passed']) < len(e['passed']) for e in done):.0%}")
    if capped:
        cells.append(f"{statistics.fmean(c for e in done for c in e['capped']):.0%}")
    cells += [f"{statistics.fmean(a for e in done for a in e['answered']):.0%}", str(sum(e["errors"] for e in entries))]
    return cells


def curve_row(label: str, entries: list[dict], most: int, bold: bool) -> list[str]:
    """pass@k for k = 1..most over the tasks with at least k rollouts; "n/a" when none has that many."""
    cells = [f"**{label}**" if bold else label]
    for k in range(1, most + 1):
        usable = [e for e in entries if len(e["passed"]) >= k]
        if not usable:
            cells.append("n/a")
            continue
        values = [pass_at_k(len(e["passed"]), sum(e["passed"]), k) for e in usable]
        value = statistics.fmean(values)
        bounds = clustered_interval(values, patient_ids(usable))
        notes = [] if bounds is None else [f"{max(bounds[0], 0.0):.1%} to {min(bounds[1], 1.0):.1%}"]
        notes += [f"{len(usable)} tasks"] if len(usable) < len(entries) else []
        cells.append(f"{value:.1%}" + (f" ({', '.join(notes)})" if notes else ""))
    return cells


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = [f"| {' | '.join(header)} |", f"|{' --- |' * len(header)}"]
    return "\n".join(lines + [f"| {' | '.join(cells)} |" for cells in rows])


def paired(base: dict[str, dict], run: dict[str, dict]) -> str:
    """Pass rate of both runs on the tasks both finished, their difference with its interval, and the tasks with a pass."""
    common = [k for k in run if k in base and run[k]["passed"] and base[k]["passed"]]
    if not common:
        return "no finished task in common"
    tiers = [(label, [k for k in common if in_tier(run[k], rule)]) for label, rule in TIERS]
    tiers = [(label, keys) for label, keys in tiers if keys]
    rows = []
    for label, keys in [("all", common)] + (tiers if len(tiers) > 1 else []):
        rate = {
            name: [statistics.fmean(runs[k]["passed"]) for k in keys] for name, runs in (("base", base), ("run", run))
        }
        differences = [r - b for r, b in zip(rate["run"], rate["base"], strict=True)]
        bounds = clustered_interval(differences, [run[k]["data"]["case_id"] for k in keys])
        with_pass = [sum(any(runs[k]["passed"]) for k in keys) for runs in (base, run)]
        rows.append(
            [
                label,
                str(len(keys)),
                f"{statistics.fmean(rate['base']):.3f}",
                f"{statistics.fmean(rate['run']):.3f}",
                f"{statistics.fmean(differences):+.3f}",
                "n/a" if bounds is None else f"{bounds[0]:+.3f} to {bounds[1]:+.3f}",
                f"{with_pass[0]} to {with_pass[1]}",
            ]
        )
    return table(["tasks", "common tasks", "base", "run", "difference", "95% CI", "tasks with a pass"], rows)


def report(run: Path) -> str:
    entries = list(load(run).values())
    done = finished(entries)
    if not done:
        return f"no finished rollouts ({sum(e['errors'] for e in entries)} errored)"
    most = max(len(e["passed"]) for e in done)
    grouped = most > 1
    capped = any(c for e in done for c in e["capped"])
    tiers = [(label, [e for e in entries if in_tier(e, rule)], False) for label, rule in TIERS]
    tiers = [tier for tier in tiers if finished(tier[1])]
    groups = [("all", entries, True)] + (tiers if len(tiers) > 1 else [])
    rules = {e["data"]["rule"] for e in done}
    if len(rules) != 1:
        raise SystemExit(f"{run}: traces mix the rules {sorted(rules)}; report each rule's run on its own")
    (rule,) = rules
    header = ["tasks", "n", "patients", "rollouts", f"pass rate ({rule})", "95% CI", f"pass rate ({OTHER[rule][0]})"]
    header += ["count right", "mean F1"]
    header += ["mixed"] if grouped else []
    header += ["at turn limit"] if capped else []
    header += ["parsed", "errors"]
    out = [table(header, [row(label, group, grouped, bold, capped) for label, group, bold in groups])]
    if grouped:
        out.append("\npass@k, the chance that at least one of k rollouts of a task passes:\n")
        out.append(
            table(
                ["tasks"] + [f"pass@{k}" for k in range(1, most + 1)],
                [curve_row(label, finished(group), most, bold) for label, group, bold in groups],
            )
        )
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="Run directories containing traces.jsonl.")
    parser.add_argument("--base", type=Path, help="Also compare each run with this one, task by task.")
    args = parser.parse_args()
    base = load(args.base.expanduser()) if args.base else None
    for run in args.runs:
        text = report(run.expanduser())
        if base is not None:
            text += "\n\npaired against the base run:\n\n" + paired(base, load(run.expanduser()))
        print(f"### {run.name}\n\n{text}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
