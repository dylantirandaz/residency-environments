# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "datasets==5.2.0",
#     "numpy==2.5.5",
#     "pillow==12.1.1",
#     "pyarrow==26.0.1",
# ]
# ///
"""Mutation test for ``validate_dataset.py``: corrupt a copy of one split and require every fault to be caught.

    uv run generators/ied-eeg-events/mutation_test.py --work-dir ~/ied-eeg-events

A validator that passes everything proves nothing, so this plants nineteen faults: eighteen in ``<work-dir>/mutant``
(a copy of the built dataset whose test split is altered) and one in a copy of the environment's scorer whose ``strict``
rule is put back to an exact match (no unpaired time allowed). One dataset fault is the window that a guess filter
without its newest policy (told the count plus the ``strict`` allowance, at the most frequent positions) would keep. It runs ``validate_dataset.py`` on the mutant dataset
with the mutant scorer, without the spot check, and exits non-zero unless the validator reports each fault. Every
dataset fault sits on its own task and must be reported with that task's id (or source id), so one fault cannot be
credited for another; the scorer fault must be reported as a misjudged extra time under ``strict``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from datasets import Dataset
from PIL import Image, ImageDraw, PngImagePlugin

SCORING = Path(__file__).resolve().parents[2] / "environments/ied-eeg-events/ied_eeg_events/scoring.py"
STRICT_RULE = "return pairs == n_key and n_predicted - pairs <= strict_allowance(n_key)"


def exact_match_scorer(path: Path) -> tuple[str, str]:
    """Write a copy of the environment's scorer whose ``strict`` rule is an exact match again."""
    source = SCORING.read_text()
    if source.count(STRICT_RULE) != 1:
        raise SystemExit(f"the strict rule in {SCORING} is not the expected line; update mutation_test.py")
    path.write_text(source.replace(STRICT_RULE, "return pairs == n_key == n_predicted"))
    return (
        "scorer: strict put back to an exact match",
        r"[0-9a-f]{12}: the scorer misjudges 'one extra time' under strict",
    )


def plant(rows: list[dict]) -> list[tuple[str, str]]:
    """Corrupt ``rows`` in place; returns ``(fault, pattern)`` where the pattern must appear in the validator's output."""
    faults = []
    pick = iter(sorted(rows, key=lambda r: r["task_id"]))

    def fault(name: str, row: dict, what: str) -> None:
        faults.append((name, re.escape(row["task_id"]) + ": " + what))

    row = next(pick)
    times = json.loads(row["answer"])
    times[0] = round(times[0] + 0.25, 3)
    row["answer"] = json.dumps(times)
    fault("answer: one IED 250 ms late", row, "answer differs from the key")

    row = next(pick)
    row["ied_times_s"] = row["ied_times_s"][1:]
    fault("ied_times_s: first IED dropped (answer unchanged)", row, "ied_times_s differs")

    row = next(pick)
    row["n_ied"] += 1
    fault("n_ied: off by one", row, "n_ied differs")

    row = next(pick)
    x = np.load(io.BytesIO(row["task_file"]))
    x[3, 1000] += 40
    buffer = io.BytesIO()
    np.save(buffer, x)
    row["task_file"] = buffer.getvalue()
    fault("task_file: one sample raised by 40 uV", row, "task_file differs")

    row = next(pick)
    x = np.load(io.BytesIO(row["task_file"])).astype(np.float32)
    buffer = io.BytesIO()
    np.save(buffer, x)
    row["task_file"] = buffer.getvalue()
    fault("task_file: stored as float32", row, "eeg.npy is not int16")

    row = next(pick)
    image = Image.open(io.BytesIO(row["overview_png"]))
    draw = ImageDraw.Draw(image)
    for t in row["ied_times_s"]:
        x = 70 + (t % 20) * 95
        draw.line([(x, 0), (x, image.height)], fill=0)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    row["overview_png"] = buffer.getvalue()
    fault("overview_png: key drawn as vertical lines", row, "overview_png differs from a fresh render")

    row = next(pick)
    info = PngImagePlugin.PngInfo()
    info.add_text("Comment", row["answer"])
    buffer = io.BytesIO()
    Image.open(io.BytesIO(row["overview_png"])).save(buffer, format="PNG", pnginfo=info)
    row["overview_png"] = buffer.getvalue()
    fault("overview_png: key written into a text chunk", row, "overview_png carries extra chunks")

    row = next(pick)
    row["channels_txt"] = row["channels_txt"].replace("POL1", "ECG1")
    fault("channels_txt: a channel renamed", row, "channels_txt differs")

    row = next(pick)
    row["task_file_name"] = "ieds.npy"
    fault("task_file_name: renamed", row, "task_file_name is not eeg.npy")

    row = next(pick)
    row["question"] += f" There are {row['n_ied']} discharges."
    fault("question: states the count", row, "question differs")

    row = next(pick)
    row["question"] = row["question"].replace(
        "Each discharge is marked once, at its negative peak; a brief burst of spike-and-wave or polyspike complexes "
        "usually carries a single mark rather than one per complex, and no two marks are closer than 0.42 s.",
        "Each spike or sharp wave is marked separately at its negative peak, including each complex inside a "
        "spike-and-wave or polyspike burst.",
    )
    fault("question: the old burst sentence that contradicts the key", row, "question differs")

    row = next(pick)
    row["task_id"] = hashlib.sha1(row["answer"].encode()).hexdigest()[:12]
    fault("task_id: derived from the answer", row, "task_id is not the seeded hash")

    row = next(pick)
    row["cheap_solved"] = not row["cheap_solved"]
    fault("cheap_solved: flipped", row, "cheap_solved flag differs")

    row = next(pick)
    row["spike_detector_solved_strict"] = not row["spike_detector_solved_strict"]
    fault("spike_detector_solved_strict: flipped", row, "spike_detector_solved_strict flag differs")

    row = next(pick)
    row["key_check_literal"] = not row["key_check_literal"]
    fault("key_check_literal: flipped", row, "key_check_literal differs")

    row = next(pick)
    row["state"] = "Waking" if row["state"] != "Waking" else "Sleeping"
    fault("state: wrong wake/sleep state", row, "state differs")

    row = next(pick)
    row["source_id"] = row["source_id"][:-4] + f"{int(row['source_id'][-4:]) + 1:04d}"
    faults.append(("source_id: window moved by 1 s", re.escape(row["task_id"]) + ": source_id .* is not a window"))

    return faults


NEW_POLICY = "position_prior_true_count_plus_allowance"


def guess_filter_without_new_policy(rows: list[dict], report: dict, work: Path) -> tuple[str, str]:
    """Add the window that only the newest blind policy drops, as a build whose guess filter lacks that policy would
    keep it: its key, its samples from the stage and its seeded task id. The validator must reject it as a window the
    rules do not allow."""
    only_new = [g for g in report["guessable"] if {p.split("/", 1)[1] for p in g["passed_by"]} == {NEW_POLICY}]
    if not only_new:
        raise SystemExit(f"no window is dropped by {NEW_POLICY} alone; update mutation_test.py")
    window = only_new[0]
    patient, start = window["source_id"].split("/")
    x = np.load(work / "stage" / f"{patient}.npy", mmap_mode="r")[:, int(start) * 500 : (int(start) + 60) * 500]
    buffer = io.BytesIO()
    np.save(buffer, np.ascontiguousarray(x))
    row = dict(max(rows, key=lambda r: r["task_id"]))
    row.update(
        task_id=hashlib.sha1(f"ied-eeg-events-v1:{window['source_id']}".encode()).hexdigest()[:12],
        source_id=window["source_id"],
        group_id=patient,
        case_id=patient,
        answer=json.dumps(window["marks"]),
        ied_times_s=window["marks"],
        n_ied=len(window["marks"]),
        window_start_s=float(start),
        task_file=buffer.getvalue(),
        rank=len(rows),
    )
    rows.append(row)
    return (
        f"guess filter without {NEW_POLICY}: {window['source_id']} kept",
        re.escape(row["task_id"])
        + ": source_id "
        + re.escape(window["source_id"])
        + " is not a window the rules allow",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="~/ied-eeg-events")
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
    faults = plant(rows)
    faults.append(guess_filter_without_new_policy(rows, json.loads((source / "build_report.json").read_text()), work))
    scorer = mutant / "scoring_exact_strict.py"
    faults.append(exact_match_scorer(scorer))
    Dataset.from_list(rows, features=target.features).to_parquet(
        mutant / "tasks" / f"{args.split}-00000-of-00001.parquet"
    )

    validator = Path(__file__).with_name("validate_dataset.py")
    command = ["uv", "run", "--quiet", str(validator), "--work-dir", str(work), "--dataset", str(mutant)]
    command += ["--scoring", str(scorer)]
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
