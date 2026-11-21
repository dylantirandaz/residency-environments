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

    uv run generators/csxa-cervical-landmarks/mutation_test.py --work-dir ~/csxa-build

A validator that passes everything proves nothing. This plants 25 faults in ``<work-dir>/mutant`` (a copy of the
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

SALT = "csxa-cervical-landmarks-v1"


def reencode(data: bytes, **options) -> bytes:
    out = io.BytesIO()
    Image.open(io.BytesIO(data)).save(out, format="JPEG", quality=95, **options)
    return out.getvalue()


def with_comment(data: bytes) -> bytes:
    """The same JPEG with a comment segment after the JFIF header."""
    after_app0 = 4 + int.from_bytes(data[4:6], "big")
    text = b"C3-TL"
    return data[:after_app0] + b"\xff\xfe" + (len(text) + 2).to_bytes(2, "big") + text + data[after_app0:]


def with_mark(data: bytes, point: list[float]) -> bytes:
    """The image with a small white dot drawn on one key point."""
    image = Image.open(io.BytesIO(data))
    x, y = point
    ImageDraw.Draw(image).ellipse([x - 3, y - 3, x + 3, y + 3], fill=255)
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=95)
    return out.getvalue()


def task_id(source_id: str) -> str:
    return hashlib.sha1(f"{SALT}:{source_id}".encode()).hexdigest()[:12]


def plant(rows: list[dict], train_rows: list[dict]) -> list[tuple[str, str]]:
    """Corrupt the test ``rows`` in place; returns ``(fault, pattern)`` pairs, each pattern expected in the output."""
    used: set[int] = set()
    faults: list[tuple[str, str]] = []

    def pick(condition=lambda r: True) -> dict:
        """A row no earlier fault touched (tracked by identity: a fault may change the task_id)."""
        row = next(r for r in rows[3:] if id(r) not in used and condition(r))
        used.add(id(row))
        return row

    def fault(name: str, row: dict, message: str) -> None:
        faults.append((name, re.escape(row["task_id"]) + ": " + message))

    row = pick()
    answer = json.loads(row["answer"])
    answer["C5-BR"][1] += 3 * row["tolerance_px"][17]
    row["answer"] = json.dumps(answer)
    fault("answer: C5-BR moved three tolerances", row, "answer does not match the key")

    row = pick()
    row["key_px"] = [list(p) for p in row["key_px"]]
    row["key_px"][4][0] += 2.0
    fault("key_px: C3-TL moved 2 px", row, "key differs from the source")

    row = pick()
    row["key_px"] = [list(p) for p in row["key_px"]]
    row["key_px"][3], row["key_px"][4] = row["key_px"][4], row["key_px"][3]
    fault("key_px: C3-TL and C3-TR swapped", row, "key differs from the source")

    row = pick()
    row["pixel_size_mm"] = round(row["pixel_size_mm"] * 1.05, 4)
    fault("pixel_size_mm: 5% too large", row, "pixel size differs")

    row = pick()
    row["tolerance_mm"] = list(row["tolerance_mm"])
    row["tolerance_mm"][2] = 6.0
    fault("tolerance_mm: C2-CEN widened to 6 mm", row, "tolerances differ")

    row = pick()
    row["k_required"] = 21
    fault("k_required: 21", row, "k_required differs")

    a, b = pick(), pick()
    a["image"], b["image"] = b["image"], a["image"]
    fault("image: swapped with another task's", a, "image differs from a fresh render")

    row = pick()
    row["image"] = {"bytes": with_mark(row["image"]["bytes"], row["key_px"][5]), "path": None}
    fault("image: a dot drawn on the key of C3-BL", row, "image differs from a fresh render")

    row = pick()
    row["image"] = {"bytes": reencode(row["image"]["bytes"], progressive=True), "path": None}
    fault("image: progressive JPEG", row, "JPEG is not baseline")

    row = pick()
    row["image"] = {"bytes": with_comment(row["image"]["bytes"]), "path": None}
    fault("image: JPEG comment segment", row, "JPEG carries EXIF or a comment")

    row = pick()
    row["question"] = row["question"].replace(" The answer passes only when all 23 keypoints are correct.", "")
    fault("question: pass rule removed", row, "the prompt does not state the pass rule")

    row = pick()
    x, y = json.loads(row["answer"])["C4-TL"]
    row["question"] += f"\nHint: C4-TL is near ({x:.1f}, {y:.1f})."
    fault("question: a key coordinate appended", row, "the prompt contains a key coordinate")

    row = pick()
    row["question"] = row["question"].replace("patient facing left", "patient facing right")
    fault("question: wrong facing", row, "question differs from the template")

    row = pick()
    row["task_id"] = row["task_id"][:-1] + ("0" if row["task_id"][-1] != "0" else "1")
    fault("task_id: not the salted hash of source_id", row, "task_id is not the hash")

    row = pick()
    row["blind_best_n_within"] += 2
    fault("blind_best_n_within: two too many", row, "blind score")

    row = pick()
    row["oracle_n_within"] += 1
    fault("oracle_n_within: one too many", row, "oracle score")

    row = pick()
    row["inverted"] = not row["inverted"]
    fault("inverted: flipped", row, "inverted flag differs")

    row = pick()
    row["c2_centroid_defined_px"] = [row["c2_centroid_defined_px"][0] + 3.0, row["c2_centroid_defined_px"][1]]
    fault("c2_centroid_defined_px: 3 px off", row, "centroid construction")

    leaked = dict(train_rows[0]) | {"rank": len(rows)}
    rows.append(leaked)
    faults.append(("a train task copied into test", re.escape(leaked["task_id"]) + ": in test, expected train"))

    rows[1]["rank"], rows[2]["rank"] = rows[2]["rank"], rows[1]["rank"]
    rows[1], rows[2] = rows[2], rows[1]
    faults.append(("two rows in the wrong rank order", "test: rows are not in rank order"))
    return faults


def plant_report(path: Path, rows: list[dict]) -> list[tuple[str, str]]:
    """Corrupt ``build_report.json`` (and the test rows): a repeat image is restored as a task, one fold assignment
    moves, a blind template mean shifts, a floor changes, and a dropped file loses its reason."""
    report = json.loads(path.read_text())
    copy = next(e for e in report["excluded"] if e["reasons"][0].startswith("same radiograph as "))
    report["excluded"].remove(copy)
    c = copy["source_id"]
    restored = dict(rows[0]) | {"source_id": c, "group_id": c, "case_id": c, "task_id": task_id(c), "rank": len(rows)}
    rows.append(restored)
    first = sorted(report["folds"])[0]
    report["folds"][first] = (report["folds"][first] + 1) % 5
    report["blind_templates"]["0"]["mean_norm"][0][0] += 0.01
    report["floors"]["oracle_all"]["23"] += 0.01
    other = next(e for e in report["excluded"] if e["reasons"][0].startswith("median C3-C6"))
    report["excluded"].remove(other)
    path.write_text(json.dumps(report))
    return [
        ("a dropped repeat image restored as a task", re.escape(task_id(c)) + ": " + re.escape(c) + " should not be"),
        ("report: one fold assignment moved", "folds differ from build_report.json"),
        ("report: a blind template mean shifted", "fold 0: mean_norm"),
        ("report: the oracle floor at 23 changed", "floors oracle_all k=23"),
        ("report: an excluded file lost its reason", re.escape(other["source_id"]) + ": excluded for None"),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="~/csxa-build")
    parser.add_argument("--dataset", help="Dataset directory (default: <work-dir>/dataset).")
    args = parser.parse_args()
    work = Path(args.work_dir).expanduser()
    source = Path(args.dataset).expanduser() if args.dataset else work / "dataset"
    mutant = work / "mutant"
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
    for name, _ in faults:
        print(("MISSED " if name in missed else "caught ") + name)
    if result.returncode == 0:
        print("the validator exited 0 on a corrupted dataset")
        return 1
    if missed:
        print(f"{len(missed)} of {len(faults)} faults missed")
        print(output[-3000:])
        return 1
    print(f"all {len(faults)} faults caught")
    shutil.rmtree(mutant)
    return 0


if __name__ == "__main__":
    sys.exit(main())
