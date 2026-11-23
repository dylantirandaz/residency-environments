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
"""Mutation test for ``validate_dataset.py``: corrupt a copy of the dataset and require every fault to be caught.

    uv run generators/afids-brain-fiducials/mutation_test.py --work-dir ~/afids-build

A validator that passes everything proves nothing. This plants 29 faults in ``<work-dir>/mutant`` (a copy of the
built dataset whose shards and ``build_report.json`` are altered), runs ``validate_dataset.py`` on it, and exits
non-zero unless the validator reports each fault. Among them: the placements the ground truth leaves out (dropped from
a row's list, counted against a rater, kept in a tolerance, missing from the report), the image-derived head centroid,
the per-source shape priors of the guessable-case filter, and the split (one subject in both splits, a train subject
moved to test, a validation shard added, the report's split candidates changed).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SALT = "afids-brain-fiducials-v1"
SPLITS = ("train", "test")


def npy(volume: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, volume, allow_pickle=True)
    return buffer.getvalue()


def load(data: bytes) -> np.ndarray:
    return np.load(io.BytesIO(data), allow_pickle=False)


def plant(rows: list[dict]) -> list[tuple[str, str]]:
    """Corrupt the test ``rows`` in place; returns ``(fault, pattern)`` pairs, each pattern expected in the output."""
    used: set[int] = set()
    faults: list[tuple[str, str]] = []

    def pick() -> dict:
        """A row no earlier fault touched (tracked by identity: a fault may change the task_id)."""
        row = next(r for r in rows if id(r) not in used)
        used.add(id(row))
        return row

    def fault(name: str, row: dict, message: str) -> None:
        faults.append((name, re.escape(row["task_id"]) + ": " + message))

    left_out_rows = [r for r in rows if r["rater_left_out"]]
    assert len(left_out_rows) >= 3, "expected the SNSX subjects with left-out placements in the dataset"
    row = left_out_rows[0]
    used.add(id(row))
    row["rater_left_out"] = []
    fault("rater_left_out: emptied", row, "rater_left_out differs")

    row = left_out_rows[1]
    used.add(id(row))
    rater, symbol = row["rater_left_out"][0].split(":")
    loo = list(row["rater_loo_n_within"])
    loo[row["rater_ids"].index(rater)] -= 1
    row["rater_loo_n_within"] = loo
    fault("rater_loo_n_within: a left-out placement counted as a miss", row, "rater_loo_n_within differs")

    row = left_out_rows[2]
    used.add(id(row))
    lvoh = row["fiducials"].index("LVOH")
    row["tolerance_mm"] = list(row["tolerance_mm"])
    row["tolerance_mm"][lvoh] = 8.5
    fault("tolerance_mm: LVOH from every placement, left-out ones included", row, "tolerance_mm differs")

    row = pick()
    row["volume_head_centroid_ijk"] = [c + 2.0 for c in row["volume_head_centroid_ijk"]]
    fault("volume_head_centroid_ijk: shifted 2 voxels", row, "volume head centroid differs")

    row = pick()
    answer = json.loads(row["answer"])
    answer["GENU"][1] += 3 * row["tolerance_mm"][18]
    row["answer"] = json.dumps(answer)
    fault("answer: GENU moved three tolerances", row, "answer does not match the key")

    row = pick()
    row["key_ijk"] = [list(p) for p in row["key_ijk"]]
    row["key_ijk"][0][2] += 2.0
    fault("key_ijk: AC moved 2 voxels up", row, "key point differs")

    row = pick()
    row["key_ijk"] = [list(p) for p in row["key_ijk"]]
    row["key_ijk"][3] = row["key_ijk"][3][::-1]
    fault("key_ijk: PMJ axes reversed", row, "key point differs")

    row = pick()
    row["tolerance_mm"] = list(row["tolerance_mm"])
    row["tolerance_mm"][0] = 3.5
    fault("tolerance_mm: AC widened to 3.5 mm", row, "tolerance_mm differs")

    a, b = pick(), pick()
    a["task_file"], b["task_file"] = b["task_file"], a["task_file"]
    a["task_file_sha256"] = hashlib.sha256(a["task_file"]).hexdigest()
    fault("task_file: swapped with another task's", a, "task file differs from a fresh render")

    row = pick()
    volume = load(row["task_file"]).copy()
    i, j, k = (round(c) for c in row["key_ijk"][0])
    volume[i - 1 : i + 2, j - 1 : j + 2, k - 1 : k + 2] = 255
    row["task_file"] = npy(volume)
    row["task_file_sha256"] = hashlib.sha256(row["task_file"]).hexdigest()
    fault("task_file: a bright cube drawn on the AC key", row, "task file differs from a fresh render")

    row = pick()
    row["task_file"] = npy(np.asfortranarray(load(row["task_file"])))
    fault("task_file: Fortran order", row, "unexpected .npy header")

    row = pick()
    row["task_file"] = npy(load(row["task_file"]).astype(np.int16))
    fault("task_file: int16 instead of uint8", row, "unexpected .npy header")

    row = pick()
    row["question"] = row["question"].replace(
        "T1-weighted brain MRI", f"T1-weighted brain MRI from {row['source_name']}"
    )
    fault("question: dataset name added", row, "question text differs")

    row = pick()
    row["task_id"] = row["task_id"][:-1] + ("0" if row["task_id"][-1] != "0" else "1")
    fault("task_id: not the salted hash of source_id", row, "task_id is not the salted hash")

    row = pick()
    row["rater_loo_n_within"] = [n - 1 for n in row["rater_loo_n_within"]]
    fault("rater_loo_n_within: one too few", row, "rater_loo_n_within differs")

    row = pick()
    row["blind_best_n_within"] += 2
    fault("blind_best_n_within: two too many", row, "blind_best_n_within")

    row = pick()
    row["crop_origin_ras_mm"] = [c + 1.0 for c in row["crop_origin_ras_mm"]]
    row["key_ijk"] = [[c - 1.0 for c in p] for p in row["key_ijk"]]
    fault("crop_origin_ras_mm and key_ijk shifted together", row, "crop origin differs")

    row = pick()
    row["raters_ijk"] = row["raters_ijk"][1:] + row["raters_ijk"][:1]
    fault("raters_ijk: raters rotated against rater_ids", row, "rater points differ")

    row = pick()
    row["intensity_window"] = [row["intensity_window"][0], row["intensity_window"][1] * 1.1]
    fault("intensity_window: upper bound 10% higher", row, "intensity window differs")

    rows.append(dict(rows[-1]) | {"rank": len(rows)})
    faults.append(("a task copied twice", re.escape(rows[-1]["source_id"]) + ": appears 2 times"))

    test = [r for r in rows if r["split"] == "test"]
    test[1]["rank"], test[2]["rank"] = test[2]["rank"], test[1]["rank"]
    faults.append(("rank: two test ranks swapped", "test: ranks are not 0..n-1 in order"))

    row = next(r for r in rows if r["split"] == "test" and id(r) not in used)
    used.add(id(row))
    rows.append(dict(row) | {"split": "train", "rank": sum(r["split"] == "train" for r in rows)})
    faults.append(("one subject in both splits", re.escape(row["source_id"]) + r": subject in more than one split"))

    row = pick()
    assert row["split"] == "train"
    row["split"] = "test"
    row["rank"] = sum(r["split"] == "test" for r in rows) - 1
    fault("a train subject moved to test", row, "in test, but the split rule puts")
    return faults


def plant_report(path: Path, rows: list[dict], planted: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Corrupt ``build_report.json`` (and the rows): the per-source-guessable subject is restored as a task in its own
    split with its exclusion entry removed, a kept subject's row vanishes without an exclusion entry, one subject's
    recorded best blind shape changes, the left-out placements vanish and the split candidates change."""
    report = json.loads(path.read_text())
    blind = [e for e in report["excluded"] if e["reasons"][0].startswith("blind")]
    source_only = next(e for e in blind if "_source_" in e["reasons"][0])
    report["excluded"] = [e for e in report["excluded"] if e is not source_only]
    sid = source_only["source_id"]
    split = report["blind_best"][sid]["split"]
    task = hashlib.sha1(f"{SALT}:{sid}".encode()).hexdigest()[:12]
    template = next(r for r in rows if r["split"] == split and r["source_id"].split("/")[0] == sid.split("/")[0])
    extra = {"source_id": sid, "group_id": sid, "case_id": sid, "task_id": task, "split": split}
    rows.append(dict(template) | extra | {"rank": sum(r["split"] == split for r in rows)})
    faults = [("a per-source-guessable subject restored as a task", re.escape(task) + ": a blind shape passes")]
    gone = next(
        r
        for r in rows
        if r["split"] == "test"
        and not any(
            re.escape(r["task_id"]) in pattern or re.escape(r["source_id"]) in pattern for _, pattern in planted
        )
    )
    rows.remove(gone)
    changed = sorted(report["blind_best"])[0]
    report["blind_best"][changed]["n_within"] -= 1
    report["left_out_placements"] = {}
    report["split_candidates"]["test"] = report["split_candidates"]["test"][1:]
    path.write_text(json.dumps(report))
    return faults + [
        ("a kept subject removed", re.escape(gone["source_id"]) + ": missing from the dataset without a reason"),
        ("report: one subject's best blind shape lowered", re.escape(changed) + ": report blind_best"),
        ("report: left-out placements removed", "report: left_out_placements differ"),
        ("report: split candidates changed", "report: split_candidates differ from the split rule"),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="~/afids-build")
    args = parser.parse_args()
    work = Path(args.work_dir).expanduser()
    source, mutant = work / "dataset", work / "mutant"
    if mutant.exists():
        shutil.rmtree(mutant)
    (mutant / "tasks").mkdir(parents=True)
    for name in ("README.md", "build_report.json"):
        shutil.copy(source / name, mutant / name)
    rows, schema = [], None
    for split in SPLITS:
        (shard,) = sorted((source / "tasks").glob(f"{split}-*.parquet"))
        schema = pq.read_schema(shard)
        rows += [r | {"split": split} for r in pq.read_table(shard).to_pylist()]
    faults = plant(rows)
    faults += plant_report(mutant / "build_report.json", rows, faults)
    for split in SPLITS:
        part = [{k: v for k, v in r.items() if k != "split"} for r in rows if r["split"] == split]
        pq.write_table(pa.Table.from_pylist(part, schema=schema), mutant / "tasks" / f"{split}-00000-of-00001.parquet")
    validation = [{k: v for k, v in rows[3].items() if k != "split"} | {"rank": 0}]
    pq.write_table(
        pa.Table.from_pylist(validation, schema=schema), mutant / "tasks" / "validation-00000-of-00001.parquet"
    )
    faults.append(("a validation shard with one row", "dataset: expected one test and one train shard only"))
    del rows, validation, part  # the validator renders 72 volumes; free the task bytes held here first
    gc.collect()
    pa.default_memory_pool().release_unused()

    validator = Path(__file__).with_name("validate_dataset.py")
    result = subprocess.run(
        ["uv", "run", str(validator), "--work-dir", str(work), "--dataset", str(mutant)],
        capture_output=True,
        text=True,
    )
    output = result.stdout + result.stderr
    (mutant / "validator_output.txt").write_text(output)
    missed = [name for name, pattern in faults if not re.search(pattern, output)]
    for name, _ in faults:
        print(("MISSED " if name in missed else "caught ") + name)
    if result.returncode == 0:
        print("the validator exited 0 on a corrupted dataset")
        return 1
    if missed:
        print("validator output (last lines):\n" + "\n".join(output.splitlines()[-15:]))
        print(f"{len(missed)} of {len(faults)} faults missed")
        return 1
    print(f"all {len(faults)} faults caught")
    shutil.rmtree(mutant)
    return 0


if __name__ == "__main__":
    sys.exit(main())
