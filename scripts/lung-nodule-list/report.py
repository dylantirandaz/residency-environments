# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Summarize ``lung-nodule-list`` eval runs as a benchmark table.

    uv run scripts/lung-nodule-list/report.py outputs/<run-dir> [...]

For each run directory (one containing ``traces.jsonl``) it prints the run as a whole and split by source (NLST501,
whose key comes from four blinded independent reads, and LIDC-IDRI, whose final reads followed an unblinded review)
and by detector tier (``det_pass``: a cheap blob detector solves the scan; the ``hard`` config holds only the others).
A row gives the scans and finished rollouts, the pass rate with a 95% interval (normal, over scans), the mean recall
of the targets, the mean number of penalised points, the share of replies that parsed and the errored rollouts (left
out, never averaged in). With several rollouts per scan it adds pass@k for k = 1 to the number of rollouts (the
unbiased estimator of Chen et al., 2021).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def load(run: Path) -> dict[str, dict]:
    tasks: dict[str, dict] = defaultdict(lambda: {"passed": [], "recall": [], "penalised": [], "answered": [],
                                                  "errors": 0, "data": None})  # fmt: skip
    with (run / "traces.jsonl").open() as handle:
        for line in handle:
            for trace in json.loads(line)["traces"]:
                data = trace["task"]["data"]
                entry = tasks[data["row_key"]]
                entry["data"] = data
                rewards, metrics = trace.get("rewards") or {}, trace.get("metrics") or {}
                if not trace.get("ok") or not rewards:
                    entry["errors"] += 1
                    continue
                entry["passed"].append(sum(r["score"] * r["weight"] for r in rewards.values()) >= 0.999)
                entry["recall"].append(metrics.get("nodules/recall", 0.0))
                entry["penalised"].append(metrics.get("nodules/n_unexplained", 0.0))
                entry["answered"].append(metrics.get("nodules/answered", 0.0))
    return dict(tasks)


def pass_at_k(n: int, c: int, k: int) -> float:
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def row(label: str, entries: list[dict]) -> list[str]:
    done = [e for e in entries if e["passed"]]
    if not done:
        return [label, "0", "0", "n/a", "n/a", "n/a", "n/a", "n/a", str(sum(e["errors"] for e in entries))]
    rates = [statistics.fmean(e["passed"]) for e in done]
    mean = statistics.fmean(rates)
    half = 1.96 * statistics.stdev(rates) / math.sqrt(len(rates)) if len(rates) > 1 else math.nan
    return [
        label,
        str(len(done)),
        str(sum(len(e["passed"]) for e in done)),
        f"{mean:.3f}",
        "n/a" if math.isnan(half) else f"{max(mean - half, 0):.3f} to {min(mean + half, 1):.3f}",
        f"{statistics.fmean(r for e in done for r in e['recall']):.2f}",
        f"{statistics.fmean(p for e in done for p in e['penalised']):.2f}",
        f"{statistics.fmean(a for e in done for a in e['answered']):.0%}",
        str(sum(e["errors"] for e in entries)),
    ]


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = [f"| {' | '.join(header)} |", f"|{' --- |' * len(header)}"]
    return "\n".join(lines + [f"| {' | '.join(cells)} |" for cells in rows])


def report(run: Path) -> str:
    entries = list(load(run).values())
    groups = [("all", entries)]
    for source in ("NLST501", "LIDC-IDRI"):
        groups.append((source, [e for e in entries if e["data"]["source_name"] == source]))
    groups.append(("detector solves", [e for e in entries if e["data"]["det_pass"]]))
    groups.append(("no detector", [e for e in entries if not e["data"]["det_pass"]]))
    groups = [(label, group) for label, group in groups if group]
    header = ["scans", "n", "rollouts", "pass rate", "95% CI", "recall", "penalised points", "parsed", "errors"]
    out = [table(header, [row(label, group) for label, group in groups])]
    most = max((len(e["passed"]) for e in entries), default=0)
    if most > 1:
        cells = []
        for label, group in groups:
            line = [label]
            for k in range(1, most + 1):
                usable = [e for e in group if len(e["passed"]) >= k]
                values = [pass_at_k(len(e["passed"]), sum(e["passed"]), k) for e in usable]
                line.append(f"{statistics.fmean(values):.1%}" if values else "n/a")
            cells.append(line)
        out += ["", table(["scans"] + [f"pass@{k}" for k in range(1, most + 1)], cells)]
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="Run directories containing traces.jsonl.")
    args = parser.parse_args()
    for run in args.runs:
        print(f"### {run.name}\n\n{report(run.expanduser())}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
