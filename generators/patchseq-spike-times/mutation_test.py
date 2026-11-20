# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "datasets==5.2.0",
#     "numpy==2.5.5",
#     "pillow==13.0.0",
#     "pyarrow==26.0.1",
# ]
# ///
"""Mutation test for ``validate_dataset.py``: corrupt a copy of the test tasks and require every fault to be caught.

    uv run generators/patchseq-spike-times/mutation_test.py --work-dir ~/patchseq-spike-times

A validator that passes everything proves nothing, so this plants seventeen faults in ``<work-dir>/mutant`` (a copy of
the built dataset whose test split is altered), runs ``validate_dataset.py`` on it without the spot check, and exits
non-zero unless the validator reports each fault. Every fault sits on its own task and must be reported with that
task's id, so one fault cannot be credited for another.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from datasets import Dataset
from datasets import Image as HFImage
from PIL import Image, ImageDraw


def jpeg(image: Image.Image, **options) -> dict:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=95, **options)
    return {"bytes": buffer.getvalue(), "path": None}


def plant(rows: list[dict], train_mouse: str) -> list[tuple[str, str]]:
    """Corrupt ``rows`` in place; returns ``(fault, pattern)`` where the pattern must appear in the validator's output."""
    faults = []
    pick = iter(sorted(rows, key=lambda r: r["task_id"]))

    def fault(name: str, row: dict, what: str) -> None:
        faults.append((name, re.escape(row["task_id"]) + ": " + what))

    row = next(pick)
    times = row["answer"].strip("[]").split(", ")
    times[1] = f"{float(times[1]) + 4:.2f}"
    row["answer"] = "[" + ", ".join(times) + "]"
    fault("answer: one time 4 ms late", row, "answer differs")

    row = next(pick)
    row["spike_ms"][0] += 0.5
    fault("spike_ms: one key time 0.5 ms late (answer unchanged)", row, "spike_ms differs")

    row = next(pick)
    row["n_spikes"] += 1
    fault("n_spikes: one more than the key", row, "n_spikes")

    row = next(pick)
    row["current_pa"] += 20
    fault("current_pa: 20 pA too high", row, "current_pa differs")

    a, b = next(pick), next(pick)
    a["image"], b["image"] = b["image"], a["image"]
    fault("image: swapped with another task's", a, ".*(drawn|trace|current step)")

    row = next(pick)
    picture = np.asarray(Image.open(io.BytesIO(row["image"]["bytes"])))
    row["image"] = jpeg(Image.fromarray(np.roll(picture, 2, axis=1)))
    fault("image: drawing shifted 2 px right", row, ".*(drawn|trace|current step)")

    row = next(pick)
    picture = Image.open(io.BytesIO(row["image"]["bytes"]))
    draw = ImageDraw.Draw(picture)
    for t in row["spike_ms"]:
        x = row["x0_px"] + row["px_per_ms"] * t
        draw.line([(x, 16), (x, 24)], fill=0, width=1)
    row["image"] = jpeg(picture)
    fault("image: a mark above every key spike", row, "the spike at")

    row = next(pick)
    row["image"] = jpeg(Image.open(io.BytesIO(row["image"]["bytes"])), progressive=True)
    fault("image: progressive JPEG", row, "image is a progressive JPEG")

    row = next(pick)
    row["image"] = jpeg(Image.open(io.BytesIO(row["image"]["bytes"])), comment=b"spikes")
    fault("image: JPEG comment", row, "image carries EXIF or a comment")

    row = next(pick)
    row["group_id"] = train_mouse
    fault("group_id: a training mouse", row, "group_id")

    row = next(pick)
    row["question"] += f" There are {row['n_spikes']} action potentials."
    fault("question: states the spike count", row, "question differs")

    row = next(pick)
    original = row["task_id"]
    row["task_id"] = hashlib.sha1(row["answer"].encode()).hexdigest()[:12]
    fault("task_id: derived from the key", row, "task_id is not the seeded hash")
    assert row["task_id"] != original

    row = next(pick)
    row["periodic_err_ms"] = 2.5
    fault("periodic_err_ms: a margin inside the window", row, "periodic_err_ms")

    row = next(pick)
    row["pixel_solved"] = not row["pixel_solved"]
    fault("pixel_solved: flipped", row, "pixel_solved")

    row = next(pick)
    rows.append(dict(row) | {"rank": len(rows)})
    fault("row: a task listed twice", row, "duplicate task_id")

    victim = next(pick)
    rows.remove(victim)
    faults.append(("row: one task removed", r"tasks the rules give are missing"))

    first, second = next(pick), next(pick)
    second["rank"] = first["rank"]
    faults.append(("rank: duplicated", r"test: ranks are not the seeded order"))
    return faults


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="~/patchseq-spike-times")
    parser.add_argument("--dataset", help="Built dataset (default: <work-dir>/dataset).")
    args = parser.parse_args()
    work = Path(args.work_dir).expanduser()
    source = Path(args.dataset).expanduser() if args.dataset else work / "dataset"
    mutant = work / "mutant"
    shutil.rmtree(mutant, ignore_errors=True)
    (mutant / "tasks").mkdir(parents=True)
    for name in ("README.md", "build_report.json"):
        shutil.copy(source / name, mutant / name)
    for shard in (source / "tasks").glob("*.parquet"):
        if not shard.name.startswith("test-"):
            (mutant / "tasks" / shard.name).symlink_to(shard.resolve())

    test = Dataset.from_parquet(sorted(str(f) for f in (source / "tasks").glob("test-*.parquet")))
    features = test.features
    rows = test.cast_column("image", HFImage(decode=False)).to_list()
    train = Dataset.from_parquet(sorted(str(f) for f in (source / "tasks").glob("train-*.parquet")))
    faults = plant(rows, train[0]["group_id"])
    Dataset.from_list(rows, features=features).to_parquet(mutant / "tasks" / "test-00000-of-00001.parquet")

    validator = Path(__file__).with_name("validate_dataset.py")
    command = ["uv", "run", "--quiet", str(validator), "--work-dir", str(work), "--dataset", str(mutant)]
    run = subprocess.run([*command, "--spot-check", "0", "--show", "100000"], capture_output=True, text=True)
    shutil.rmtree(mutant, ignore_errors=True)
    if "PROBLEMS" not in run.stdout:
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
