# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "nibabel==5.5.0",
#     "numpy==2.5.5",
#     "pillow==13.0.0",
#     "pyarrow==26.0.1",
#     "scipy==1.18.1",
# ]
# ///
"""Mutation test for ``validate_dataset.py``: corrupt a copy of the test split and require every fault to be caught.

    uv run generators/covid-lesion-box/mutation_test.py --work-dir ~/covid-lesion-box

A validator that passes everything proves nothing, so this plants eighteen faults in ``<work-dir>/mutant`` (a copy of
the built dataset whose ``tasks`` and ``hard`` test splits are altered), runs ``validate_dataset.py`` on it without
the network spot check, and exits non-zero unless the validator reports each fault.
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

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image


def reencode(data: bytes, mirror: bool = False, **options) -> bytes:
    image = Image.open(io.BytesIO(data))
    if mirror:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=95, **options)
    return buffer.getvalue()


def plant(test: list[dict], hard: list[dict], train: list[dict]) -> list[tuple[str, str]]:
    """Corrupt ``test`` and ``hard`` in place; returns ``(fault, pattern)`` pairs the validator output must match."""
    faults = []
    rows = sorted(test, key=lambda r: r["rank"])
    pick = iter(r for r in rows if r["det_top5_hit"])
    hard_ids = {r["task_id"] for r in hard}

    def fault(name: str, row: dict, message: str) -> None:
        faults.append((name, re.escape(row["task_id"]) + ".*" + message))

    row = next(pick)
    x0, y0, x1, y1 = row["box_px"]
    row["answer"] = f"{x0 + 40}, {y0}, {x1 + 40}, {y1}"
    fault("answer: shifted 40 canvas units right", row, "answer differs from box_px")

    row = next(pick)
    row["box_px"] = [v + 3 for v in row["box_px"]]
    row["answer"] = ", ".join(str(v) for v in row["box_px"])
    fault("box_px: key and answer shifted together by 3 units", row, "box_px")

    row = next(pick)
    row["box_ct"] = [row["box_ct"][0] + 1, *row["box_ct"][1:]]
    fault("box_ct: left edge off by one pixel", row, "box_ct")

    a, b = next(pick), next(pick)
    a["image"], b["image"] = b["image"], a["image"]
    fault("image: swapped with another task's", a, "image differs from its slice")

    row = next(pick)
    row["image"] = {"bytes": reencode(row["image"]["bytes"], mirror=True), "path": None}
    fault("image: mirrored left to right", row, "image differs from its slice")

    row = next(pick)
    row["image"] = {"bytes": reencode(row["image"]["bytes"], progressive=True), "path": None}
    fault("image: progressive JPEG", row, "not a baseline JPEG")

    row = next(pick)
    exif = Image.Exif()
    exif[0x010E] = "lesion box"
    row["image"] = {"bytes": reencode(row["image"]["bytes"], exif=exif.tobytes()), "path": None}
    fault("image: EXIF block added", row, "EXIF or a comment")

    row = next(pick)
    row["ratio_second"] = min(0.5, row["ratio_second"] + 0.05)
    fault("ratio_second: altered", row, "ratio_second")

    row = next(pick)
    row["lesion_near_lung_share"] -= 0.01
    fault("lesion_near_lung_share: altered", row, "lesion_near_lung_share")

    unflagged = iter(r for r in rows if not r["det_top5_hit"] and r["task_id"] in hard_ids)
    row = next(unflagged)
    row["det_rank_blob"] = 2
    fault("det_rank_blob: a hit invented on a hard row", row, "det_rank_blob")

    row = next(unflagged)
    row["det_rank_sweep"] = 4
    fault("det_rank_sweep: a sweep hit invented on a hard row", row, "det_rank_sweep")

    row = next(pick)
    row["lesion_contrast"] += 0.5
    fault("lesion_contrast: altered by half a grey level", row, "lesion_contrast")

    row = next(pick)
    row["case_id"] = row["case_id"] + "_x"
    fault("case_id: not the patient", row, "group/case is not the patient")

    row = next(pick)
    row["question"] += " The lesion is in the right lung."
    fault("question: a hint appended", row, "question text differs")

    row = next(pick)
    row["task_id"] = hashlib.sha1(row["source_id"].encode()).hexdigest()[:12]
    fault("task_id: hashed without the salt", row, "task_id is not the salted hash")

    first, second = rows[0], rows[1]
    second["rank"] = first["rank"]
    faults.append(("rank: duplicated", "tasks/test: ranks are not 0..n-1"))

    gone = next(pick)
    test.remove(gone)
    faults.append(("a task removed from tasks/test", re.escape(gone["volume_id"]) + ": task slices"))

    leak = dict(train[0])
    leak["rank"] = len(test)
    test.append(leak)
    faults.append(("a train task copied into test", "patients in more than one split"))
    return faults


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="~/covid-lesion-box")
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

    def load(config: str, split: str) -> tuple[list[dict], pa.Schema]:
        table = pq.read_table(sorted((source / config).glob(f"{split}-*.parquet")))
        return table.to_pylist(), table.schema

    test, schema = load("tasks", "test")
    hard, hard_schema = load("hard", "test")
    train, _ = load("tasks", "train")
    faults = plant(test, hard, train)
    pq.write_table(pa.Table.from_pylist(test, schema=schema), mutant / "tasks" / "test-00000-of-00001.parquet")
    pq.write_table(pa.Table.from_pylist(hard, schema=hard_schema), mutant / "hard" / "test-00000-of-00001.parquet")

    validator = Path(__file__).with_name("validate_dataset.py")
    run = subprocess.run(
        [sys.executable, str(validator), "--work-dir", str(work), "--dataset", str(mutant), "--spot-check", "0"],
        capture_output=True,
        text=True,
    )
    shutil.rmtree(mutant, ignore_errors=True)
    (work / "logs").mkdir(exist_ok=True)
    (work / "logs" / "mutation_validator_output.txt").write_text(run.stdout + run.stderr)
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
