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

    uv run generators/autopet-lesion-points/mutation_test.py --work-dir ~/autopet-build

A validator that passes everything proves nothing. This plants the faults below in ``<work-dir>/mutant`` (a copy of the
built dataset whose ``tasks`` and ``hard`` test shards are altered), runs ``validate_dataset.py --quick`` on it, and
exits non-zero unless the validator reports each fault with the expected check name.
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

SALT = "autopet-lesion-points-v1"


def reencode(data: bytes, **options) -> bytes:
    out = io.BytesIO()
    Image.open(io.BytesIO(data)).save(out, format="JPEG", quality=95, **options)
    return out.getvalue()


def with_comment(data: bytes) -> bytes:
    """The same JPEG with a comment segment after the JFIF header."""
    after_app0 = 4 + int.from_bytes(data[4:6], "big")
    text = b"lesion"
    return data[:after_app0] + b"\xff\xfe" + (len(text) + 2).to_bytes(2, "big") + text + data[after_app0:]


def with_mark(row: dict) -> bytes:
    """The task image with a small dark dot drawn on the first lesion's centroid (an overlay that leaks the key)."""
    image = Image.open(io.BytesIO(row["image"]["bytes"])).convert("L")
    x, y = row["lesions"][0]["centroid_px"]
    ImageDraw.Draw(image).ellipse([x - 3, y - 3, x + 3, y + 3], fill=0)
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=95)
    return out.getvalue()


def plant(rows: list[dict], train_rows: list[dict]) -> list[tuple[str, str]]:
    """Corrupt the test ``rows`` in place; returns ``(fault, check)`` pairs, each check expected in the output."""
    used: set[int] = set()

    def pick(condition=lambda r: True) -> dict:
        row = next(r for r in rows if id(r) not in used and condition(r))
        used.add(id(row))
        return row

    faults = []
    row = pick()
    x, y = row["points"][0]
    row["points"][0] = [round(min(x + 80.0, 999.0), 1), y]
    row["answer"] = json.dumps(row["points"])
    faults.append(("answer moved off its lesion", "points"))

    row = pick()
    row["task_id"] = hashlib.sha1(f"{SALT}:{row['source_id']}x".encode()).hexdigest()[:12]
    faults.append(("task_id not derived from source_id", "task_id"))

    row = pick()
    row["image"] = {"bytes": with_mark(row), "path": None}
    faults.append(("key drawn on the image", "image"))

    row = pick()
    row["image"] = {"bytes": with_comment(row["image"]["bytes"]), "path": None}
    faults.append(("JPEG comment segment", "jpeg_format"))

    row = pick()
    row["image"] = {"bytes": reencode(row["image"]["bytes"], progressive=True), "path": None}
    faults.append(("progressive JPEG", "jpeg_format"))

    row = pick(lambda r: r["n_lesions"] >= 2)
    row["lesions"] = row["lesions"][1:]
    row["points"] = row["points"][1:]
    row["n_lesions"] -= 1
    row["answer"] = json.dumps(row["points"])
    faults.append(("one lesion dropped from the key", "lesions"))

    row = pick()
    first = row["lesions"][0]["runs"][0]
    row["lesions"][0]["runs"][0] = [first[0], first[1], first[2] + 25]
    faults.append(("lesion mask widened", "lesions"))

    row = pick()
    row["question"] = row["question"].replace("melanoma, lung cancer or lymphoma", "lymphoma")
    faults.append(("prompt changed", "question"))

    row = pick()
    row["question"] = row["question"].replace("within about 6 mm", "within about 20 mm")
    faults.append(("prompt merge distance changed", "question"))

    row = pick()
    row["question"] = re.sub(r"one image pixel is [0-9.]+ mm", "one image pixel is 9.99 mm", row["question"])
    faults.append(("prompt pixel size wrong", "question"))

    row = pick()
    row["width"] += 1
    faults.append(("image width wrong", "size"))

    row = pick()
    row["det_top5_hit"] = not row["det_top5_hit"]
    faults.append(("detector flag flipped", "detector_flag"))

    leaked = dict(train_rows[0])
    rows.append(leaked)
    used.add(id(leaked))
    faults.append(("training patient copied into test", "group_split"))

    row = pick()
    rows.remove(row)
    faults.append(("task removed", "missing_task"))

    row = pick()
    row["diagnosis"] = "LYMPHOMA" if row["diagnosis"] != "LYMPHOMA" else "MELANOMA"
    faults.append(("clinical field wrong", "clinical"))

    row = pick()
    row["pet_zip_sha256"] = "0" * 64
    faults.append(("PET checksum wrong", "pet_provenance"))

    row = pick()
    row["pet_dicom_sha256"] = "0" * 64
    faults.append(("PET DICOM checksum wrong", "pet_provenance"))

    row = pick()
    row["seg_dicom_sha256"] = "0" * 64
    faults.append(("SEG DICOM checksum wrong", "seg_provenance"))

    a, b = pick(), pick()
    i, j = rows.index(a), rows.index(b)
    rows[i], rows[j] = rows[j], rows[i]
    faults.append(("rank order broken", "rank"))

    row = pick(lambda r: r["n_lesions"] >= 2)
    row["lesions"][0]["centroid_px"] = [row["lesions"][0]["centroid_px"][0] + 2.0, row["lesions"][0]["centroid_px"][1]]
    faults.append(("centroid shifted", "lesions"))
    return faults


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="~/autopet-build")
    args = parser.parse_args()
    work = Path(args.work_dir).expanduser()
    source, mutant = work / "dataset", work / "mutant"
    if mutant.exists():
        shutil.rmtree(mutant)
    shutil.copytree(source, mutant)
    (shard,) = sorted((mutant / "tasks").glob("test-*.parquet"))
    table = pq.read_table(shard)
    rows = table.to_pylist()
    train = pq.read_table(sorted((source / "tasks").glob("train-*.parquet"))[0]).to_pylist()[:1]
    faults = plant(rows, train)
    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), shard)
    # The hard test shard keeps its original rows, so the tasks-to-hard consistency check also fires.
    hard_shard = sorted((mutant / "hard").glob("test-*.parquet"))[0]
    hard = pq.read_table(hard_shard)
    hard_rows = hard.to_pylist()
    if hard_rows:
        hard_rows[0]["rank"] = len(hard_rows) + 5
    pq.write_table(pa.Table.from_pylist(hard_rows, schema=hard.schema), hard_shard)
    faults.append(("hard config rank broken", "hard_config"))

    script = Path(__file__).with_name("validate_dataset.py")
    run = subprocess.run(
        ["uv", "run", "-q", str(script), "--work-dir", str(work), "--dataset", str(mutant), "--quick"],
        capture_output=True,
        text=True,
    )
    output = run.stdout + run.stderr
    (work / "logs").mkdir(exist_ok=True)
    (work / "logs" / "mutation_validator_output.txt").write_text(output)
    caught = 0
    for fault, check in faults:
        found = re.search(rf"^FAIL {re.escape(check)}:", output, re.MULTILINE) is not None
        caught += found
        print(f"{'caught' if found else 'MISSED'}: {fault} ({check})")
    if run.returncode == 0:
        print("the validator passed the mutant")
    print(f"{caught}/{len(faults)} faults caught")
    shutil.rmtree(mutant)
    return 0 if caught == len(faults) and run.returncode != 0 else 1


if __name__ == "__main__":
    sys.exit(main())
