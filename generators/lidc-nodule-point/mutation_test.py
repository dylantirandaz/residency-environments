# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "pillow>=11.0",
#     "pyarrow>=17.0",
# ]
#
# [tool.uv]
# exclude-newer = "2026-11-01T00:00:00Z"
# ///
"""Mutation test for ``validate_dataset.py``: corrupt a copy of the test split and require every fault to be caught.

    uv run generators/lidc-nodule-point/mutation_test.py --work-dir ~/lidc-build

A validator that passes everything proves nothing. This plants 17 faults in ``<work-dir>/mutant`` (a copy of the
built dataset whose ``tasks`` and ``hard`` test shards are altered), runs ``validate_dataset.py --quick`` on it, and
exits non-zero unless the validator reports each fault.
"""

from __future__ import annotations

import argparse
import io
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageOps


def reencode(data: bytes, **options) -> bytes:
    out = io.BytesIO()
    Image.open(io.BytesIO(data)).save(out, format="JPEG", quality=95, **options)
    return out.getvalue()


def with_comment(data: bytes) -> bytes:
    """The same JPEG with a comment segment after the JFIF header."""
    after_app0 = 4 + int.from_bytes(data[4:6], "big")
    text = b"lung nodule"
    return data[:after_app0] + b"\xff\xfe" + (len(text) + 2).to_bytes(2, "big") + text + data[after_app0:]


def plant(rows: list[dict], train_rows: list[dict]) -> list[tuple[str, str]]:
    """Corrupt the test ``rows`` in place; returns ``(fault, pattern)`` pairs, each pattern expected in the output."""
    hard = [r for r in rows if not r["det_top5_hit"]]
    easy = [r for r in rows if r["det_top5_hit"]]
    used: set[int] = set()

    def pick(pool: list[dict], condition=lambda r: True) -> dict:
        """A row no earlier fault touched (tracked by identity: a fault may change the task_id)."""
        row = next(r for r in pool if id(r) not in used and condition(r))
        used.add(id(row))
        return row

    faults = []

    def fault(name: str, row: dict, message: str) -> None:
        faults.append((name, re.escape(row["task_id"]) + ": " + message))

    row = pick(easy)
    x, y = (float(v) for v in row["answer"].split(", "))
    row["answer"] = f"{x + 40:.1f}, {y:.1f}"
    fault("answer: x off by 40 canvas units", row, "answer")

    row = pick(easy)
    row["point_px"] = [row["point_px"][0], row["point_px"][1] + 3.0]
    fault("point_px: key moved 3 canvas units", row, "key point differs")

    a, b = pick(easy), pick(easy)
    a["image"], b["image"] = b["image"], a["image"]
    fault("image: swapped with another task's", a, "image differs from a fresh render")

    row = pick(easy)
    mirrored = io.BytesIO()
    ImageOps.mirror(Image.open(io.BytesIO(row["image"]["bytes"]))).save(mirrored, format="JPEG", quality=95)
    row["image"] = {"bytes": mirrored.getvalue(), "path": None}
    fault("image: mirrored left-right", row, "image differs from a fresh render")

    row = pick(easy)
    row["readers"] += 1
    fault("readers: one more than outlined the slice", row, "readers")

    row = pick(hard)
    row["det_top5_hit"] = True
    fault("det_top5_hit: set on a row no detector finds", row, "top-5 flag disagrees")

    row = pick(easy, lambda r: r["det_rank_log_free"] == 0)
    row["det_rank_log_free"] = 3
    row["det_top3_hit"] = row["det_top5_hit"] = True
    fault("det_rank_log_free: a hit the detector does not make", row, "detector ranks differ")

    row = pick(easy)
    row["question"] = row["question"].replace("on this slice.", "on this slice, in the right lung.")
    fault("question: a location hint added", row, "question text differs")

    row = pick(easy)
    row["image"] = {"bytes": reencode(row["image"]["bytes"], progressive=True), "path": None}
    fault("image: progressive JPEG", row, "JPEG is not baseline")

    row = pick(easy)
    row["image"] = {"bytes": with_comment(row["image"]["bytes"]), "path": None}
    fault("image: JPEG comment segment", row, "JPEG is not baseline")

    row = pick(easy)
    row["is_key_slice"] = not row["is_key_slice"]
    fault("is_key_slice: flipped", row, "is_key_slice")

    row = pick(easy)
    row["pleura_mm"] += 2.0
    fault("pleura_mm: 2 mm off", row, "lung-mask facts differ")

    row = pick(easy)
    row["task_id"] = row["task_id"][:-1] + ("0" if row["task_id"][-1] != "0" else "1")
    fault("task_id: not the salted hash of source_id", row, "task_id is not the salted hash")

    leaked = dict(train_rows[0])
    rows.append(leaked)
    fault("a train patient's task copied into test", leaked, "patient .* belongs to train")

    removed = pick(easy)
    rows[:] = [r for r in rows if r is not removed]
    faults.append(("a test task removed", r"test: tasks differ from the rebuild: 1 unexpected, 1 missing"))

    for rank, row in enumerate(rows):
        row["rank"] = rank
    rows[7]["rank"] = rows[8]["rank"]
    faults.append(("rank: duplicated", r"tasks/test: ranks are not 0\.\.n-1"))
    return faults


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="~/lidc-build")
    args = parser.parse_args()
    work = Path(args.work_dir).expanduser()
    source, mutant = work / "dataset", work / "mutant"
    shutil.rmtree(mutant, ignore_errors=True)
    for config in ("tasks", "hard"):
        (mutant / config).mkdir(parents=True)
        for shard in (source / config).glob("*.parquet"):
            if not shard.name.startswith("test-"):
                (mutant / config / shard.name).symlink_to(shard)
    for name in ("README.md", "build_report.json"):
        shutil.copy(source / name, mutant / name)

    def read(config: str, split: str) -> tuple[list[dict], pa.Schema]:
        shards = sorted((source / config).glob(f"{split}-*.parquet"))
        return sum((pq.read_table(s).to_pylist() for s in shards), []), pq.read_schema(shards[0])

    rows, schema = read("tasks", "test")
    train_rows, _ = read("tasks", "train")
    faults = plant(rows, train_rows)
    hard = [dict(r) for r in rows if not r["det_top5_hit"]]
    for rank, row in enumerate(hard):
        row["rank"] = rank
    hard.pop(len(hard) // 2)
    faults.append(("a hard test task dropped", r"hard/test: rows differ from the tasks rows"))
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), mutant / "tasks" / "test-00000-of-00001.parquet")
    pq.write_table(pa.Table.from_pylist(hard, schema=schema), mutant / "hard" / "test-00000-of-00001.parquet")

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
