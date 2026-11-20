# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy>=2.1",
#     "pillow>=11.0",
#     "pyarrow>=17.0",
#     "scipy>=1.14",
# ]
#
# [tool.uv]
# exclude-newer = "2026-11-01T00:00:00Z"
# ///
"""Recompute every baseline of the lidc-nodule-point README and dataset card from a built dataset.

    uv run scripts/lidc-nodule-point/baselines.py --dataset ~/lidc-build/dataset \
        --json baselines.json --markdown baselines.md

Needs only the dataset: the detectors and the lung mask run on the stored task images, with the code in
``generators/lidc-nodule-point/detectors.py``. Every number is a pass rate of a fixed policy, never of a model:

- Blind policies, which never look for the nodule: a uniform point (exact expectation), the image centre, the
  lung-mask centre, the best fixed point and the best five fixed points learned on other patients (the training and
  validation splits for the test split; five patient folds for the whole dataset), and one or five uniform points in
  the lung mask (exact expectation).
- Script policies: each detector family's first candidate (top-1) and any of its first five (top-5), the union of the
  families that define the ``hard`` config, and ``round_free``, a family kept out of that filter.

It also checks that the detector ranks stored in the dataset match a recomputation.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

DETECTORS = Path(__file__).resolve().parents[2] / "generators" / "lidc-nodule-point" / "detectors.py"
SALT = "lidc-nodule-point-v1"
SPLITS = ("train", "validation", "test")
RADIUS = 30.0
LATTICE_STEP = 5.0


def load_detectors():
    spec = importlib.util.spec_from_file_location("lidc_detectors", DETECTORS)
    module = importlib.util.module_from_spec(spec)
    sys.modules["lidc_detectors"] = module
    spec.loader.exec_module(module)
    return module


detectors = load_detectors()


def measure(job: tuple[bytes, tuple[float, float]]) -> dict:
    image, key = job
    hu = detectors.grid_view(image)
    lung = detectors.lung_mask(hu)
    found = detectors.detect(hu, lung)
    return {
        "lung_centre": detectors.to_canvas(*detectors.lung_centre(lung)),
        "lung_share": detectors.lung_share_within(lung, key),
        "ranks": {f: detectors.first_hit(found[f], key) for f in detectors.FAMILIES + (detectors.HELD_OUT,)},
    }


def fixed_points(keys: np.ndarray, count: int) -> list[tuple[float, float]]:
    """Lattice points (step 5) chosen greedily to cover the most keys within the grading radius."""
    axis = np.arange(0.0, 1000.0 + 1e-9, LATTICE_STEP)
    lattice = np.stack(np.meshgrid(axis, axis, indexing="ij"), -1).reshape(-1, 2)
    near = np.concatenate(
        [
            ((block[:, None, :] - keys[None, :, :]) ** 2).sum(-1) <= RADIUS**2
            for block in np.array_split(lattice, math.ceil(len(lattice) / 2048))
        ]
    )
    covered = np.zeros(len(keys), bool)
    chosen = []
    for _ in range(count):
        best = int(np.argmax(near[:, ~covered].sum(1)))
        chosen.append((float(lattice[best, 0]), float(lattice[best, 1])))
        covered |= near[best]
    return chosen


def one_key_per_case(rows: list[dict]) -> np.ndarray:
    """The key of each nodule's key-slice row, or of its first row when the key slice is not a task."""
    chosen: dict[str, dict] = {}
    for row in rows:
        if row["case_id"] not in chosen or (row["is_key_slice"] and not chosen[row["case_id"]]["is_key_slice"]):
            chosen[row["case_id"]] = row
    return np.array([r["point_px"] for r in chosen.values()], float)


def held_out_points(rows: list[dict], scope_rows: list[dict], scope: str) -> dict[str, list[tuple[float, float]]]:
    """Five greedy fixed points for every patient of ``scope_rows``, learned without that patient."""
    if scope == "test":
        points = fixed_points(one_key_per_case([r for r in rows if r["split"] != "test"]), 5)
        return {r["group_id"]: points for r in scope_rows}
    patients = sorted({r["group_id"] for r in rows})
    order = sorted(patients, key=lambda p: hashlib.sha256(f"{SALT}:fold:{p}".encode()).hexdigest())
    fold = {p: i % 5 for i, p in enumerate(order)}
    by_fold = {f: fixed_points(one_key_per_case([r for r in rows if fold[r["group_id"]] != f]), 5) for f in range(5)}
    return {p: by_fold[fold[p]] for p in patients}


def rates(rows: list[dict], measured: dict[str, dict], points: dict[str, list]) -> dict[str, dict[str, float]]:
    uniform = math.pi * RADIUS**2 / 1000.0**2
    out: dict[str, dict[str, float]] = {}

    def add(name: str, k: int, values: list[float]) -> None:
        out[name] = {"k": k, "pass": float(np.mean(values)) if values else math.nan, "n": len(values)}

    keys = [tuple(r["point_px"]) for r in rows]
    add("uniform point", 1, [uniform] * len(rows))
    add("five uniform points", 5, [1 - (1 - uniform) ** 5] * len(rows))
    add("image centre", 1, [math.dist(k, (500.0, 500.0)) <= RADIUS for k in keys])
    add(
        "lung-mask centre",
        1,
        [math.dist(k, measured[r["task_id"]]["lung_centre"]) <= RADIUS for r, k in zip(rows, keys)],
    )
    add(
        "best fixed point (held out)", 1, [math.dist(k, points[r["group_id"]][0]) <= RADIUS for r, k in zip(rows, keys)]
    )
    add(
        "five fixed points (held out)",
        5,
        [any(math.dist(k, p) <= RADIUS for p in points[r["group_id"]]) for r, k in zip(rows, keys)],
    )
    shares = [measured[r["task_id"]]["lung_share"] for r in rows]
    add("one random point in the lung", 1, shares)
    add("five random points in the lung", 5, [1 - (1 - p) ** 5 for p in shares])
    for family in detectors.FAMILIES + (detectors.HELD_OUT,):
        ranks = [measured[r["task_id"]]["ranks"][family] for r in rows]
        label = family + (" (held out of the filter)" if family == detectors.HELD_OUT else "")
        add(f"{label} top-1", 1, [r == 1 for r in ranks])
        add(f"{label} top-5", 5, [r >= 1 for r in ranks])
    union = [[measured[r["task_id"]]["ranks"][f] for f in detectors.FAMILIES] for r in rows]
    add("any filtered family top-1", 1, [1 in u for u in union])
    add("any filtered family top-5", 5, [any(u) for u in union])
    return out


def percent(value: float) -> str:
    """One decimal, two below 1% so that small floors stay visible."""
    if math.isnan(value):
        return "n/a"
    return f"{100 * value:.2f}%" if value < 0.01 else f"{100 * value:.1f}%"


def markdown(result: dict) -> str:
    """The baseline table with aligned columns."""
    columns = [(c, s) for c in ("tasks", "hard") for s in ("test", "all")]
    rows = [["Policy", "k"] + [f"`{c}` {s}" for c, s in columns]]
    rows.append(["Tasks (n)", ""] + [f"{result[c][s]['image centre']['n']:,}" for c, s in columns])
    for name, first in result["tasks"]["test"].items():
        rows.append([name, str(first["k"])] + [percent(result[c][s][name]["pass"]) for c, s in columns])
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]

    def line(cells: list[str]) -> str:
        return "| " + " | ".join(cell.ljust(width) for cell, width in zip(cells, widths)) + " |"

    return "\n".join([line(rows[0]), line(["-" * w for w in widths])] + [line(r) for r in rows[1:]]) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="Directory written by build_dataset.py.")
    parser.add_argument("--json", help="Write the numbers here.")
    parser.add_argument("--markdown", help="Write the table here.")
    args = parser.parse_args()
    root = Path(args.dataset).expanduser()
    rows, hard_ids = [], set()
    for split in SPLITS:
        for shard in sorted((root / "tasks").glob(f"{split}-*.parquet")):
            rows += [r | {"split": split} for r in pq.read_table(shard).to_pylist()]
        for shard in sorted((root / "hard").glob(f"{split}-*.parquet")):
            hard_ids |= set(pq.read_table(shard, columns=["task_id"]).column("task_id").to_pylist())
    jobs = [(r["image"]["bytes"], tuple(r["point_px"])) for r in rows]
    with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("spawn")) as pool:
        measured = dict(zip((r["task_id"] for r in rows), pool.map(measure, jobs, chunksize=8)))
    for row in rows:
        del row["image"]
    stale = [
        r["task_id"]
        for r in rows
        if any(r[f"det_rank_{f}"] != rank for f, rank in measured[r["task_id"]]["ranks"].items())
    ]
    result: dict = {"stored_ranks_differ": len(stale)}
    for config in ("tasks", "hard"):
        pool_rows = [r for r in rows if config == "tasks" or r["task_id"] in hard_ids]
        result[config] = {}
        for scope in ("test", "all"):
            scope_rows = [r for r in pool_rows if scope == "all" or r["split"] == "test"]
            points = held_out_points(rows, scope_rows, scope)
            result[config][scope] = rates(scope_rows, measured, points)
    text = markdown({c: result[c] for c in ("tasks", "hard")})
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=1) + "\n")
    if args.markdown:
        Path(args.markdown).write_text(text)
    print(text)
    print(f"stored detector ranks that differ from a recomputation: {len(stale)}")
    return int(bool(stale))


if __name__ == "__main__":
    sys.exit(main())
