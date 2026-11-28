# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy>=2.1",
#     "pyarrow>=17.0",
#     "scipy>=1.14",
# ]
#
# [tool.uv]
# exclude-newer = "2026-11-01T00:00:00Z"
# ///
"""Recompute every baseline of the lung-nodule-list README and dataset card from a built dataset.

    uv run scripts/lung-nodule-list/baselines.py --dataset ~/nodule-build/dataset [--json out.json]

Needs only the dataset (the parquet rows and the volumes). Every number is the pass rate of a fixed policy, never of a
model, scored with the environment's own scorer:

- Blind policies: the empty answer, the volume centre, the lung-mask centroid, and the best fixed point in coordinates
  relative to the crop (a lattice of step 0.05 per axis), learned on the other patients (leave one patient out).
- Script policies: each detector family of ``generators/lung-nodule-list/detectors.py`` with its first k candidates,
  for each k, and the union over families and k that defines the ``hard`` config.

It also checks that the detector ranks stored in the dataset match a recomputation, and exits non-zero if not.
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("train", "validation", "test")


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


detectors = load_module("lnl_detectors", ROOT / "generators" / "lung-nodule-list" / "detectors.py")
scoring = load_module("lnl_scoring", ROOT / "environments" / "lung-nodule-list" / "lung_nodule_list" / "scoring.py")


def passes(points, row) -> bool:
    targets = [(t["centre_zyx"], t["radius_mm"]) for t in row["targets"]]
    zones = [(z["centre_zyx"], z["radius_mm"]) for z in row["dont_care"]]
    return scoring.score_points([tuple(map(float, p)) for p in points], targets, zones, row["spacing_mm"]).reward == 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="Directory written by build_dataset.py.")
    parser.add_argument("--json", help="Write the numbers here.")
    args = parser.parse_args()
    root = Path(args.dataset).expanduser()
    rows = []
    for split in SPLITS:
        for shard in sorted((root / "tasks").glob(f"{split}-*.parquet")):
            rows += [r | {"split": split} for r in pq.read_table(shard).to_pylist()]
    results: dict[str, list[bool]] = {}

    def add(name: str, value: bool) -> None:
        results.setdefault(name, []).append(bool(value))

    stale = []
    for row in rows:
        arrays = np.load(io.BytesIO((root / row["volume_file"]).read_bytes()), allow_pickle=False)
        hu, spacing = arrays["hu"], tuple(float(v) for v in arrays["spacing_mm"])
        lung = detectors.lung_mask(hu, spacing)
        add("empty answer", passes([], row))
        add("volume centre", passes([[(n - 1) / 2 for n in hu.shape]], row))
        add("lung-mask centroid", passes([detectors.lung_centroid(lung, hu.shape)], row))
        found = detectors.detect(hu, spacing, lung)
        any_hit = False
        for family, candidates in found.items():
            ranks = [k for k in detectors.K_VALUES if passes(candidates[:k], row)]
            for k in detectors.K_VALUES:
                add(f"{family} first {k}", k in ranks)
            any_hit |= bool(ranks)
            if (ranks[0] if ranks else 0) != row[f"det_rank_{family}"]:
                stale.append(row["task_id"])
        add("any detector, any k (defines hard)", any_hit)
        print(f"{row['task_id']} {row['source_name']} targets {row['n_targets']} detector {any_hit}", flush=True)

    # One point can pass only a scan with one target, and then exactly when it lies within that target's radius.
    lattice = np.stack(np.meshgrid(*[np.arange(0.0, 1.0001, 0.05)] * 3, indexing="ij"), -1).reshape(-1, 3)
    covers = {}
    for row in rows:
        if row["n_targets"] == 1:
            target = row["targets"][0]
            where = lattice * (np.asarray(row["shape"]) - 1)
            offset = (where - np.asarray(target["centre_zyx"])) * np.asarray(row["spacing_mm"])
            covers[row["task_id"]] = np.sqrt((offset**2).sum(1)) <= target["radius_mm"]
    fixed = []
    for row in rows:
        others = [covers[r["task_id"]] for r in rows if r["group_id"] != row["group_id"] and r["task_id"] in covers]
        best = int(np.argmax(np.sum(others, axis=0))) if others else 0
        point = lattice[best] * (np.asarray(row["shape"]) - 1)
        fixed.append(passes([point], row))
    results["best fixed point (leave one patient out)"] = fixed

    table = {name: {"n": len(v), "pass": sum(v) / len(v) if v else float("nan")} for name, v in results.items()}
    for name, value in table.items():
        print(f"{name:45s} {value['pass']:.1%} of {value['n']}")
    print(f"stored detector ranks that differ from a recomputation: {len(set(stale))}")
    if args.json:
        Path(args.json).write_text(json.dumps(table | {"stored_ranks_differ": sorted(set(stale))}, indent=1) + "\n")
    return int(bool(stale))


if __name__ == "__main__":
    sys.exit(main())
