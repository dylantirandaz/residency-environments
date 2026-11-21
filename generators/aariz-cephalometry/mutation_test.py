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

    uv run generators/aariz-cephalometry/mutation_test.py --work-dir ~/aariz-build

A validator that passes everything proves nothing. This plants 21 faults in ``<work-dir>/mutant`` (a copy of the
built dataset whose test shards and ``build_report.json`` are altered; the other shards are linked, not copied), runs
``validate_dataset.py --quick`` on it, and exits non-zero unless the validator reports each fault.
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

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw


def reencode(data: bytes, **options) -> bytes:
    out = io.BytesIO()
    Image.open(io.BytesIO(data)).save(out, format="JPEG", quality=95, **options)
    return out.getvalue()


def with_comment(data: bytes) -> bytes:
    """The same JPEG with a comment segment after the JFIF header."""
    after_app0 = 4 + int.from_bytes(data[4:6], "big")
    text = b"cephalogram"
    return data[:after_app0] + b"\xff\xfe" + (len(text) + 2).to_bytes(2, "big") + text + data[after_app0:]


def with_mark(data: bytes, point: list[float]) -> bytes:
    """The image with a small white dot drawn on one key landmark."""
    image = Image.open(io.BytesIO(data))
    x, y = point
    ImageDraw.Draw(image).ellipse([x - 4, y - 4, x + 4, y + 4], fill=255)
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=95)
    return out.getvalue()


def plant(rows: list[dict], train_rows: list[dict]) -> list[tuple[str, str]]:
    """Corrupt the test ``rows`` in place; returns ``(fault, pattern)`` pairs, each pattern expected in the output."""
    used: set[int] = set()
    faults: list[tuple[str, str]] = []

    def pick(condition=lambda r: True) -> dict:
        """A row no earlier fault touched (tracked by identity: a fault may change the task_id)."""
        row = next(r for r in rows if id(r) not in used and condition(r))
        used.add(id(row))
        return row

    def fault(name: str, row: dict, message: str) -> None:
        faults.append((name, re.escape(row["task_id"]) + ": " + message))

    row = pick()
    answer = json.loads(row["answer"])
    answer["Go"][0] += 3 * row["tolerance_px"][7]
    row["answer"] = json.dumps(answer)
    fault("answer: Go moved three tolerances", row, "answer does not match the key")

    row = pick()
    row["key_px"] = [list(p) for p in row["key_px"]]
    row["key_px"][0][1] += 2.0
    fault("key_px: S moved 2 px", row, "key point differs")

    row = pick()
    row["key_px"] = [list(p) for p in row["key_px"]]
    row["key_px"][10] = row["key_px"][10][::-1]
    fault("key_px: Pog x and y swapped", row, "key point differs")

    row = pick()
    row["pixel_size_mm"] = round(row["pixel_size_mm"] * 1.05, 4)
    fault("pixel_size_mm: 5% too large", row, "pixel size")

    row = pick()
    row["tolerance_mm"] = list(row["tolerance_mm"])
    row["tolerance_mm"][0] = 3.5
    fault("tolerance_mm: S widened to 3.5 mm", row, "tolerance_mm differs")

    a, b = pick(), pick()
    a["image"], b["image"] = b["image"], a["image"]
    fault("image: swapped with another task's", a, "image differs from a fresh render")

    row = pick()
    row["image"] = {"bytes": with_mark(row["image"]["bytes"], row["key_px"][0]), "path": None}
    fault("image: a dot drawn on the key of S", row, "image differs from a fresh render")

    row = pick()
    row["image"] = {"bytes": reencode(row["image"]["bytes"], progressive=True), "path": None}
    fault("image: progressive JPEG", row, "JPEG is not baseline")

    row = pick()
    row["image"] = {"bytes": with_comment(row["image"]["bytes"]), "path": None}
    fault("image: JPEG comment segment", row, "JPEG is not baseline")

    row = pick()
    row["question"] = row["question"].replace("with the patient facing right", f"taken on a {row['device']}")
    fault("question: device name added", row, "question text differs")

    row = pick()
    row["task_id"] = row["task_id"][:-1] + ("0" if row["task_id"][-1] != "0" else "1")
    fault("task_id: not the salted hash of source_id", row, "task_id is not the salted hash")

    row = pick(lambda r: r["junior_n_within"] < 29)
    row["junior_n_within"] += 1
    fault("junior_n_within: one too many", row, "junior_n_within")

    row = pick()
    row["blind_best_n_within"] += 2
    fault("blind_best_n_within: two too many", row, "blind_best_n_within")

    row = pick(lambda r: r["device"] == "Smart3D" or r["device"] == "Veraviewepocs 2D")
    row["text_boxes"] = row["text_boxes"][:1]
    fault("text_boxes: the area below the radiograph frame not blacked out", row, "text_boxes")

    row = pick()
    row["official_split"] = "train"
    fault("official_split: says train in the test split", row, "split differs from the official Aariz split")

    leaked = dict(train_rows[0]) | {"rank": len(rows)}
    rows.append(leaked)
    faults.append(("a train task copied into test", re.escape(leaked["source_id"]) + ": appears 2 times"))

    rows[1]["rank"], rows[2]["rank"] = rows[2]["rank"], rows[1]["rank"]
    faults.append(("rank: two ranks swapped", "test: ranks are not 0..n-1 in order"))
    return faults


def restore(report: dict, rows: list[dict], prefix: str, condition) -> str:
    """Put an image the build dropped (first reason starts with ``prefix``) back into the test split, as a builder
    without that check would have: a copy of a test row relabelled with its id, and its exclusion entry removed."""
    entry = next(e for e in report["excluded"] if e["reasons"][0].startswith(prefix) and condition(e))
    report["excluded"].remove(entry)
    c = entry["source_id"]
    task = hashlib.sha1(f"aariz-cephalometry-v1:{c}".encode()).hexdigest()[:12]
    rows.append(dict(rows[3]) | {"source_id": c, "group_id": c, "case_id": c, "task_id": task, "rank": len(rows)})
    return c


def kept_twice(c: str, kind: str) -> str:
    return rf"(?:{re.escape(c)} and \S+|\S+ and {re.escape(c)}): kept twice \({kind}"


def plant_report(path: Path, rows: list[dict]) -> list[tuple[str, str]]:
    """Corrupt ``build_report.json`` (and the test rows): a dropped copy names the wrong original, one fold assignment
    moves, and a copy under another device label and a repeat patient are restored."""
    report = json.loads(path.read_text())
    copy = next(e for e in report["excluded"] if e["reasons"][0].startswith("same radiograph as "))
    original = copy["reasons"][0].split()[3]
    other = next(e["source_id"] for e in report["excluded"] if e["source_id"] not in (copy["source_id"], original))
    copy["reasons"] = [copy["reasons"][0].replace(original, other)]
    first = sorted(report["folds"])[0]
    report["folds"][first] = (report["folds"][first] + 1) % 5
    labels = {"Smart3D", "Veraviewepocs 2D"}
    cross = restore(report, rows, "same radiograph as ", lambda e: e["device"] in labels)
    patient = restore(report, rows, "same patient as ", lambda e: True)
    path.write_text(json.dumps(report))
    return [
        ("report: a dropped copy names the wrong original", re.escape(copy["source_id"]) + ": bad duplicate reason"),
        ("report: one fold assignment moved", "report: folds differ from the salted hash"),
        ("a shifted copy under another device label restored", kept_twice(cross, "same radiograph")),
        ("a repeat exposure of one patient restored", kept_twice(patient, "same patient")),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="~/aariz-build")
    args = parser.parse_args()
    work = Path(args.work_dir).expanduser()
    source, mutant = work / "dataset", work / "mutant"
    if mutant.exists():
        shutil.rmtree(mutant)
    (mutant / "tasks").mkdir(parents=True)
    for name in ("README.md", "build_report.json"):
        shutil.copy(source / name, mutant / name)
    for path in sorted((source / "tasks").glob("*.parquet")):
        if not path.name.startswith("test-"):
            (mutant / "tasks" / path.name).symlink_to(path.resolve())
    test_paths = sorted((source / "tasks").glob("test-*.parquet"))
    schema = pq.read_schema(test_paths[0])
    rows = [r for p in test_paths for r in pq.read_table(p).to_pylist()]
    train_rows = pq.read_table(sorted((source / "tasks").glob("train-*.parquet"))[0]).to_pylist()
    faults = plant(rows, train_rows)
    faults += plant_report(mutant / "build_report.json", rows)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), mutant / "tasks" / "test-00000-of-00001.parquet")

    validator = Path(__file__).with_name("validate_dataset.py")
    result = subprocess.run(
        ["uv", "run", str(validator), "--work-dir", str(work), "--dataset", str(mutant), "--quick"],
        capture_output=True,
        text=True,
    )
    output = result.stdout + result.stderr
    missed = [name for name, pattern in faults if not re.search(pattern, output)]
    for name, pattern in faults:
        print(("MISSED " if name in missed else "caught ") + name)
    if result.returncode == 0:
        print("the validator exited 0 on a corrupted dataset")
        return 1
    if missed:
        print(f"{len(missed)} of {len(faults)} faults missed")
        return 1
    print(f"all {len(faults)} faults caught")
    shutil.rmtree(mutant)
    return 0


if __name__ == "__main__":
    sys.exit(main())
