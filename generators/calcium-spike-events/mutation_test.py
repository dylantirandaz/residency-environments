# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "datasets==5.2.0",
#     "pyarrow==26.0.1",
# ]
# ///
"""Mutation test for ``validate_dataset.py``: corrupt a copy of one split and require every fault to be caught.

    uv run generators/calcium-spike-events/mutation_test.py --work-dir ~/calcium-spike-events

A validator that passes everything proves nothing, so this plants eighteen faults in ``<work-dir>/mutant`` (a copy
of the built dataset whose test split is altered), runs ``validate_dataset.py`` on it without the spot check, and
exits non-zero unless the validator reports each fault. Every fault sits on its own task and must be reported with
that task's id (or source id), so one fault cannot be credited for another.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from datasets import Dataset


def plant(rows: list[dict], animals: list[str]) -> list[tuple[str, str]]:
    """Corrupt ``rows`` in place; returns ``(fault, pattern)`` where the pattern must appear in the validator's output."""
    faults = []
    pick = iter(sorted(rows, key=lambda r: r["task_id"]))

    def fault(name: str, row: dict, what: str) -> None:
        faults.append((name, re.escape(row["task_id"]) + ": " + what))

    row = next(pick)
    times = json.loads(row["answer"])
    times[0] = round(times[0] + 0.06, 3)
    row["answer"] = json.dumps(times)
    fault("answer: one event 60 ms late", row, "answer differs from the key")

    row = next(pick)
    row["events_s"] = [row["events_s"][0] + 0.02, *row["events_s"][1:]]
    fault("events_s: one key time 20 ms late (answer unchanged)", row, "events_s differs")

    row = next(pick)
    row["spikes_s"] = row["spikes_s"][1:]
    fault("spikes_s: first spike dropped", row, "spikes_s differs")

    row = next(pick)
    lines = row["task_file"].decode().splitlines()
    t, f, n = lines[100].split(",")
    lines[100] = f"{t},{float(f) + 50:.4f},{n}"
    row["task_file"] = ("\n".join(lines) + "\n").encode()
    fault("task_file: one fluorescence value raised", row, "task_file differs")

    row = next(pick)
    lines = row["task_file"].decode().splitlines()
    spike_frames = {round(e, 2) for e in row["events_s"]}
    lines = [lines[0] + ",spike"] + [
        line + ("," + str(int(round(float(line.split(",")[0]), 2) in spike_frames))) for line in lines[1:]
    ]
    row["task_file"] = ("\n".join(lines) + "\n").encode()
    fault("task_file: a column marking the events", row, "task_file is not a three-column CSV")

    row = next(pick)
    row["task_file_name"] = "events.csv"
    fault("task_file_name: renamed", row, "task_file_name is not trace.csv")

    row = next(pick)
    row["question"] += f" There are {row['n_events']} events."
    fault("question: states the event count", row, "question differs")

    row = next(pick)
    original = row["task_id"]
    row["task_id"] = hashlib.sha1(row["answer"].encode()).hexdigest()[:12]
    fault("task_id: derived from the key", row, "task_id is not the hash of source_id")
    assert row["task_id"] != original

    row = next(pick)
    row["threshold_solved"] = not row["threshold_solved"]
    fault("threshold_solved: flipped", row, "threshold_solved flag differs")

    row = next(pick)
    row["matched_filter_solved"] = not row["matched_filter_solved"]
    fault("matched_filter_solved: flipped", row, "matched_filter_solved flag differs")

    row = next(pick)
    row["cell_snr"] += 0.5
    fault("cell_snr: 0.5 too high", row, "cell_snr differs")

    row = next(pick)
    row["group_id"] = next(a for a in animals if a != row["group_id"])
    fault("group_id: another animal", row, "group_id is not the animal")

    row = next(pick)
    row["window_start_s"] += 1 / row["frame_rate_hz"]
    fault("window_start_s: one frame late", row, "window_start_s differs")

    row = next(pick)
    row["n_events"] += 1
    fault("n_events: one more than the key", row, "counts differ")

    row = next(pick)
    row["source_id"] = row["source_id"].rsplit("window", 1)[0] + "window99"
    row["task_id"] = hashlib.sha1(f"calcium-spike-events-v1:{row['source_id']}".encode()).hexdigest()[:12]
    fault("source_id: a window the rules do not allow", row, "source .* is not a window the rules allow")

    row = next(pick)
    rows.append(dict(row) | {"rank": len(rows)})
    fault("row: a task listed twice", row, "task_id repeated")

    victim = next(pick)
    rows.remove(victim)
    faults.append(
        ("row: one task removed", r"dataset: allowed window " + re.escape(victim["source_id"]) + " is missing")
    )

    first, second = next(pick), next(pick)
    second["rank"] = first["rank"]
    faults.append(("rank: duplicated", r"(rows are not stored in rank order|rank is not the seeded order)"))
    return faults


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="~/calcium-spike-events")
    parser.add_argument("--dataset", help="Built dataset (default: <work-dir>/dataset).")
    parser.add_argument("--split", default="test", help="Split to corrupt (default test).")
    args = parser.parse_args()
    work = Path(args.work_dir).expanduser()
    source = Path(args.dataset).expanduser() if args.dataset else work / "dataset"
    mutant = work / "mutant"
    shutil.rmtree(mutant, ignore_errors=True)
    (mutant / "tasks").mkdir(parents=True)
    for name in ("README.md", "build_report.json"):
        shutil.copy(source / name, mutant / name)
    for shard in (source / "tasks").glob("*.parquet"):
        if not shard.name.startswith(f"{args.split}-"):
            (mutant / "tasks" / shard.name).symlink_to(shard.resolve())

    target = Dataset.from_parquet(sorted(str(f) for f in (source / "tasks").glob(f"{args.split}-*.parquet")))
    rows = target.to_list()
    membership = json.loads((source / "build_report.json").read_text())["split_membership"]
    faults = plant(rows, [a for split in ("train", "validation", "test") for a in membership[split]])
    Dataset.from_list(rows, features=target.features).to_parquet(
        mutant / "tasks" / f"{args.split}-00000-of-00001.parquet"
    )

    validator = Path(__file__).with_name("validate_dataset.py")
    command = ["uv", "run", "--quiet", str(validator), "--work-dir", str(work), "--dataset", str(mutant)]
    run = subprocess.run([*command, "--spot-check", "0", "--show", "100000"], capture_output=True, text=True)
    shutil.rmtree(mutant, ignore_errors=True)
    if "problems=" not in run.stdout:
        print(f"the validator did not finish its checks (exit code {run.returncode}); its last output:")
        print((run.stderr or run.stdout)[-1500:])
        return 1
    missed = 0
    for name, pattern in faults:
        found = re.search(pattern + ".*", run.stdout)
        missed += found is None
        print(f"{'caught' if found else 'MISSED':7s} {name}" + (f"\n          {found.group()[:150]}" if found else ""))
    print(f"\nvalidator exit code {run.returncode}; {len(faults) - missed} of {len(faults)} faults caught")
    return int(missed > 0 or run.returncode == 0)


if __name__ == "__main__":
    sys.exit(main())
