# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Summarize ``lidc-nodule-point`` eval runs as a benchmark table.

    uv run scripts/lidc-nodule-point/report.py ~/outputs/lidc-nodule-point--<model>--<harness>--<id> [...]

For each run directory (one containing ``traces.jsonl``) it prints the run as a whole (in bold) and, when both occur,
the tasks some cheap detector finds among its top five candidates (``detector top-5``) and those none finds
(``no detector``, the rows of the ``hard`` config). A row gives the tasks, nodules and finished rollouts, the pass rate
(the chance one rollout passes) with a 95% interval, the pass rate of the best fixed point chosen on these very tasks
(an upper bound on what an answer that ignores the image can get), the median distance from the answer to the key in
canvas units (how close a failed answer was; it never enters the reward), the share of replies that could be parsed,
and the number of rollouts that ended in an error (left out, never averaged in silently). For an agent harness it adds
``at turn limit``, the share of rollouts stopped by the turn cap before they answered.

With several rollouts per task it adds ``mixed``, the share of tasks some rollouts passed and others failed (the only
tasks a group-relative RL update learns from), and a second table with ``pass@k`` for k = 1 to the number of rollouts:
the chance that at least one of k rollouts of a task passes, estimated without bias from the n rollouts that were run
(Chen et al., 2021).

Train tasks can show one nodule on several slices, so tasks are not always independent. The 95% intervals treat the
nodules (``case_id``) as the sampled units: a normal interval from the cluster-robust variance of a mean over nodules.
It covers the spread between tasks as well as between attempts, and it also works with one rollout per task; on the
validation and test splits every nodule has one task, so it is the ordinary interval over tasks. A rollout that hit an
infrastructure error (sandbox, network, transient provider fault) and then succeeded on retry counts as a normal
rollout. A rollout in which any try hit the model provider's image cap ("Downloaded image content cannot exceed 30MB")
is a failed rollout with no answer: the agent's own context reached the cap, as with a context-window overflow, so a
retry that got under it does not count.

With ``--base RUN`` it also compares each run with that one on the tasks both ran (a trained policy against its base
model), as a whole and by detector tier: the pass rate of each, their difference with a 95% interval clustered by
nodule, and the tasks with at least one pass.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

MATCH_RADIUS = 30.0
BLIND_GRID = 5
IMAGE_CAP = "Downloaded image content cannot exceed"
TIERS = (("detector top-5", True), ("no detector", False))


def new_entry() -> dict:
    return {"passed": [], "distance": [], "answered": [], "capped": [], "errors": 0, "data": None}


def load(run: Path) -> dict[str, dict]:
    """Per task: passes, distances and parse flags (one per finished rollout), errored rollouts, and the task data."""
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
                entry["distance"].append(math.inf if image_cap else metrics["point/distance"])
                entry["answered"].append(0.0 if image_cap else metrics["point/answered"])
                entry["capped"].append(trace.get("stop_condition") == "max_turns")
    return dict(tasks)


def finished(entries: list[dict]) -> list[dict]:
    """The tasks with at least one rollout that did not end in an error."""
    return [e for e in entries if e["passed"]]


def pass_at_k(n: int, c: int, k: int) -> float:
    """Chance that at least one of k rollouts passes, from c passes in n (the unbiased estimator of Chen et al.,
    2021)."""
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def clustered_interval(values: list[float], clusters: list[str]) -> tuple[float, float] | None:
    """95% normal interval of the mean of per-task values when tasks come in clusters (nodules).

    The variance is the cluster-robust variance of a mean: the sum over clusters of (cluster sum - cluster size *
    mean) squared, divided by the number of tasks squared, times G / (G - 1) for G clusters. None with fewer than two
    clusters.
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


def nodules(entries: list[dict]) -> list[str]:
    return [e["data"]["case_id"] for e in entries]


def blind_pass_rate(tasks: list[dict]) -> float:
    """Share of these tasks the best fixed point on a 5-unit lattice passes, chosen on these very tasks (an upper
    bound)."""
    hits: dict[tuple[int, int], int] = defaultdict(int)
    reach = math.ceil(MATCH_RADIUS / BLIND_GRID)
    for data in tasks:
        x, y = data["point"]
        for gx in range(round(x / BLIND_GRID) - reach, round(x / BLIND_GRID) + reach + 1):
            for gy in range(round(y / BLIND_GRID) - reach, round(y / BLIND_GRID) + reach + 1):
                if math.dist((gx * BLIND_GRID, gy * BLIND_GRID), (x, y)) <= MATCH_RADIUS:
                    hits[(gx, gy)] += 1
    return max(hits.values(), default=0) / len(tasks)


def row(label: str, entries: list[dict], grouped: bool, bold: bool, capped: bool) -> list[str]:
    done = finished(entries)
    rates = [statistics.fmean(e["passed"]) for e in done]
    rate = statistics.fmean(rates)
    bounds = clustered_interval(rates, nodules(done))
    distance = statistics.median(d for e in done for d in e["distance"])
    cells = [
        f"**{label}**" if bold else label,
        str(len(done)),
        str(len(set(nodules(done)))),
        str(sum(len(e["passed"]) for e in done)),
        f"**{rate:.3f}**" if bold else f"{rate:.3f}",
        "n/a" if bounds is None else f"{max(bounds[0], 0.0):.3f} to {min(bounds[1], 1.0):.3f}",
        f"{blind_pass_rate([e['data'] for e in done]):.3f}",
        "n/a" if math.isinf(distance) else f"{distance:.0f}",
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
        bounds = clustered_interval(values, nodules(usable))
        notes = [] if bounds is None else [f"{max(bounds[0], 0.0):.1%} to {min(bounds[1], 1.0):.1%}"]
        notes += [f"{len(usable)} tasks"] if len(usable) < len(entries) else []
        cells.append(f"{value:.1%}" + (f" ({', '.join(notes)})" if notes else ""))
    return cells


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = [f"| {' | '.join(header)} |", f"|{' --- |' * len(header)}"]
    return "\n".join(lines + [f"| {' | '.join(cells)} |" for cells in rows])


def in_tier(entry: dict, detected: bool) -> bool:
    return entry["data"]["det_top5_hit"] is detected


def paired(base: dict[str, dict], run: dict[str, dict]) -> str:
    """Pass rate of both runs on the tasks both finished, their difference with its interval, and the tasks with a
    pass."""
    common = [k for k in run if k in base and run[k]["passed"] and base[k]["passed"]]
    if not common:
        return "no finished task in common"
    tiers = [(label, [k for k in common if in_tier(run[k], detected)]) for label, detected in TIERS]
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
    tiers = [(label, [e for e in entries if in_tier(e, detected)], False) for label, detected in TIERS]
    tiers = [tier for tier in tiers if finished(tier[1])]
    groups = [("all", entries, True)] + (tiers if len(tiers) > 1 else [])
    header = ["tasks", "n", "nodules", "rollouts", "pass rate", "95% CI", "best fixed point", "median distance"]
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
