# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy>=2.1",
#     "pyarrow>=17.0",
# ]
#
# [tool.uv]
# exclude-newer = "2026-11-01T00:00:00Z"
# ///
"""Mutation test for ``validate_dataset.py``: corrupt a copy of the test split and require every fault to be caught.

    uv run generators/lung-nodule-list/mutation_test.py --work-dir ~/nodule-build [--dataset DIR]

A validator that passes everything proves nothing. This plants faults in ``<work-dir>/mutant`` (a copy of the built
dataset whose test shards are rewritten and whose volumes are hard links, except the few volumes a fault rewrites),
runs ``validate_dataset.py --quick`` on it, and exits non-zero unless the validator reports each fault.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def npz(arrays: dict[str, np.ndarray]) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, array in arrays.items():
            buffer = io.BytesIO()
            np.lib.format.write_array(buffer, array, allow_pickle=True)
            archive.writestr(f"{name}.npy", buffer.getvalue())
    return out.getvalue()


def load(data: bytes) -> dict[str, np.ndarray]:
    arrays = np.load(io.BytesIO(data), allow_pickle=False)
    return {k: arrays[k] for k in arrays.files}


def plant(rows: list[dict], mutant: Path, report: dict) -> list[tuple[str, str]]:
    """Corrupt the test ``rows`` (and some volumes) in place; returns ``(fault, pattern)`` pairs."""
    used: set[int] = set()

    def pick(condition=lambda r: True, small: bool = False) -> dict:
        """A row no earlier fault touched; ``small`` prefers the smallest volumes (faults that rewrite a volume)."""
        pool = sorted(rows, key=lambda r: r["volume_bytes"]) if small else rows
        row = next(r for r in pool if id(r) not in used and condition(r))
        used.add(id(row))
        return row

    faults = []

    def fault(name: str, row: dict, message: str) -> None:
        faults.append((name, re.escape(row["task_id"]) + ": " + message))

    def rewrite(row: dict, arrays: dict) -> None:
        path = mutant / row["volume_file"]
        path.unlink()
        data = npz(arrays)
        path.write_bytes(data)
        row["volume_sha256"] = hashlib.sha256(data).hexdigest()
        row["volume_bytes"] = len(data)

    row = pick()
    row["targets"][0]["centre_zyx"] = [row["targets"][0]["centre_zyx"][0], row["targets"][0]["centre_zyx"][1],
                                       row["targets"][0]["centre_zyx"][2] + 4.0]  # fmt: skip
    fault("target: centre moved 4 voxels in x", row, "targets differ")

    several = [r for r in rows if len(r["targets"]) >= 2 and id(r) not in used]
    if several:
        row = pick(lambda r: r is several[0])
        row["targets"].pop()
        row["n_targets"] -= 1
        fault("target: one of several removed", row, "targets differ")

    row = pick()
    extra = dict(row["targets"][0])
    extra["centre_zyx"] = [c + 20.0 for c in extra["centre_zyx"]]
    row["targets"].append(extra)
    row["n_targets"] += 1
    fault("target: a made-up target added", row, "targets differ")

    row = pick(lambda r: any(z["kind"].startswith("reader_mark") for z in r["dont_care"]))
    index = next(i for i, z in enumerate(row["dont_care"]) if z["kind"].startswith("reader_mark"))
    row["dont_care"].pop(index)
    row["n_dont_care"] -= 1
    fault("don't care: a reader mark removed", row, "don't-care zones differ")

    row = pick(lambda r: r["dont_care"])
    row["dont_care"][0]["radius_mm"] += 10.0
    fault("don't care: radius inflated by 10 mm", row, "don't-care zones differ")

    with_focus = [r for r in rows if id(r) not in used and any(z["kind"] == "calcified_focus" for z in r["dont_care"])]
    if with_focus:
        row = pick(lambda r: r is with_focus[0])
        index = next(i for i, z in enumerate(row["dont_care"]) if z["kind"] == "calcified_focus")
        row["dont_care"].pop(index)
        row["n_dont_care"] -= 1
        fault("don't care: a calcified focus removed", row, "don't-care zones differ")

    row = pick()
    row["targets"][0]["centre_zyx"] = [row["shape"][0] + 5.0] + list(row["targets"][0]["centre_zyx"][1:])
    fault("target: centre outside the volume", row, "a target lies outside the volume")

    row = pick()
    nodules = json.loads(row["answer"])["nodules"]
    nodules[0][1] += 6.0
    row["answer"] = json.dumps({"nodules": nodules})
    fault("answer: y off by 6 voxels", row, "answer differs from the rebuilt targets")

    row = pick()
    row["question"] = row["question"].replace("List every", f"There are {row['n_targets']} nodules. List every")
    fault("question: the target count revealed", row, "question text differs")

    row = pick()
    row["det_pass"] = not row["det_pass"]
    fault("det_pass: flipped", row, "det_pass flag disagrees")

    a, b = pick(), pick()
    for key in ("volume_file", "volume_sha256", "volume_bytes"):
        a[key], b[key] = b[key], a[key]
    fault("volume: swapped with another task's", a, "volume_file is")

    row = pick(small=True)
    arrays = load((mutant / row["volume_file"]).read_bytes())
    arrays["hu"] = arrays["hu"].copy()
    z, y, x = (int(c) for c in row["targets"][0]["centre_zyx"])
    arrays["hu"][z, y, x] = 3000
    rewrite(row, arrays)
    fault("volume: one voxel changed (checksum updated)", row, "hu differs from hu_sha256")

    row = pick(small=True)
    arrays = load((mutant / row["volume_file"]).read_bytes())
    arrays["targets"] = np.asarray(row["targets"][0]["centre_zyx"])
    rewrite(row, arrays)
    fault("volume: the key hidden in an extra array", row, "npz members are")

    row = pick(small=True)
    arrays = load((mutant / row["volume_file"]).read_bytes())
    arrays["spacing_mm"] = arrays["spacing_mm"] * 1.1
    rewrite(row, arrays)
    fault("volume: spacing 10% off", row, "spacing differs from the DICOM")

    row = pick(lambda r: r["n_targets"] >= 2, small=True)
    arrays = load((mutant / row["volume_file"]).read_bytes())
    arrays["hu"] = np.flip(arrays["hu"], axis=2).copy()
    rewrite(row, arrays)
    row["hu_sha256"] = hashlib.sha256(arrays["hu"].tobytes()).hexdigest()
    fault(
        "volume: mirrored left-right (checksums updated)",
        row,
        "targets do not sit on dense tissue|targets differ|don't-care zones differ",
    )

    row = pick()
    row["crop_offset"] = [row["crop_offset"][0] + 1, row["crop_offset"][1], row["crop_offset"][2]]
    fault("crop_offset: one slice off", row, "crop offset differs from the row")

    row = pick()
    row["task_id"] = row["task_id"][:-1] + ("0" if row["task_id"][-1] != "0" else "1")
    fault("task_id: not the salted hash of source_id", row, "task_id is not the salted hash")

    row = pick()
    row["gold_protocol"] = next(r["gold_protocol"] for r in rows if r["source_name"] != row["source_name"])
    fault("gold_protocol: the other source's", row, "gold_protocol does not match")

    row = pick()
    row["n_targets"] += 1
    fault("n_targets: one too many", row, "n_targets or n_dont_care differs")

    removed = pick()
    rows[:] = [r for r in rows if r is not removed]
    faults.append(("a test task removed", r"test: tasks differ from the rebuild: \d+ unexpected, [1-9]\d* missing"))

    for rank, row in enumerate(rows):
        row["rank"] = rank
    rows[3]["rank"] = rows[4]["rank"]
    faults.append(("rank: duplicated", r"tasks/test: ranks are not 0\.\.n-1"))
    return faults


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="~/nodule-build")
    parser.add_argument("--dataset", help="Built dataset (default: <work-dir>/dataset).")
    args = parser.parse_args()
    work = Path(args.work_dir).expanduser()
    source = Path(args.dataset).expanduser() if args.dataset else work / "dataset"
    mutant = work / "mutant"
    shutil.rmtree(mutant, ignore_errors=True)
    (mutant / "volumes").mkdir(parents=True)
    for path in (source / "volumes").iterdir():
        os.link(path, mutant / "volumes" / path.name)
    for config in ("tasks", "hard"):
        (mutant / config).mkdir()
        for shard in (source / config).glob("*.parquet"):
            if not shard.name.startswith("test-"):
                shutil.copy(shard, mutant / config / shard.name)
    for name in ("README.md", "build_report.json"):
        shutil.copy(source / name, mutant / name)
    report = json.loads((source / "build_report.json").read_text())

    shard = next((source / "tasks").glob("test-*.parquet"))
    schema = pq.read_schema(shard)
    rows = pq.read_table(shard).to_pylist()
    faults = plant(rows, mutant, report)
    hard = [dict(r) for r in rows if not r["det_pass"]]
    for rank, row in enumerate(hard):
        row["rank"] = rank
    if hard:
        hard.pop(len(hard) // 2)
        faults.append(("a hard test task dropped", r"hard/test: rows differ from the tasks rows"))
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), mutant / "tasks" / shard.name)
    pq.write_table(pa.Table.from_pylist(hard, schema=schema), mutant / "hard" / shard.name)

    validator = Path(__file__).with_name("validate_dataset.py")
    command = ["uv", "run", str(validator), "--work-dir", str(work), "--dataset", str(mutant), "--quick"]
    run = subprocess.run(command, capture_output=True, text=True)
    shutil.rmtree(mutant, ignore_errors=True)
    (work / "mutation_validator.log").write_text(run.stdout + run.stderr)
    if "PROBLEMS" not in run.stdout:
        print(f"the validator did not finish its checks (exit code {run.returncode}); its last output:")
        print((run.stderr or run.stdout)[-2000:])
        return 1
    missed = 0
    for name, pattern in faults:
        caught = re.search(pattern, run.stdout) is not None
        missed += not caught
        print(f"{'caught' if caught else 'MISSED':7s} {name}")
    print(f"\nvalidator exit code {run.returncode}; {len(faults) - missed} of {len(faults)} faults caught")
    return int(missed > 0 or run.returncode == 0)


if __name__ == "__main__":
    sys.exit(main())
