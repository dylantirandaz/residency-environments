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
"""Recompute every baseline of the ``autopet-lesion-points`` README and dataset card from a built dataset.

    uv run scripts/autopet-lesion-points/baselines.py --dataset ~/autopet-build/dataset \
        --json baselines.json --markdown baselines.md

Needs only the dataset directory (parquet shards and ``build_report.json``). Every number is the pass rate of a fixed
policy or a script under the environment's scorer; no model is involved.

- Blind policies ignore the image. The empty answer ``[]`` (no task has zero lesions). For each size n from 1 to 8,
  the best fixed set of n points and the five best sets (pass@5), learned on other patients: on the training and
  validation tasks at the test angle for the test split, and across five patient folds (same angle) for the whole
  dataset. The build already dropped every task such sets passed before the dataset was written, so the rates here
  measure what is left; the build report's counts give the rate before that filter.
- Detectors run on the stored task images with ``generators/autopet-lesion-points/detectors.py``. The atlas and each
  family's settings are learned on the training split, as in the build. pass@1 uses a family's best setting, pass@5 its
  five best; the union passes a task when any family does. The script exits non-zero if a stored detector flag, the
  atlas or the chosen settings differ from this recomputation.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import multiprocessing
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "generators/autopet-lesion-points"))
import blind  # noqa: E402
import detectors  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "autopet_scoring", ROOT / "environments/autopet-lesion-points/autopet_lesion_points/scoring.py"
)
scoring = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = scoring
_spec.loader.exec_module(scoring)

SALT = "autopet-lesion-points-v1"
SPLITS = ("train", "validation", "test")
CONFIGS = ("tasks", "hard")
FOLDS = 5
MAX_TARGETS = 8
SPAWN = multiprocessing.get_context("spawn")


def load(root: Path, config: str, split: str) -> list[dict]:
    rows = []
    for path in sorted((root / config).glob(f"{split}-*.parquet")):
        rows += pq.read_table(path).to_pylist()
    return rows


def folds_of(patients) -> dict[str, int]:
    order = sorted(set(patients), key=lambda p: hashlib.sha256(f"{SALT}:fold:{p}".encode()).hexdigest())
    return {p: i % FOLDS for i, p in enumerate(order)}


def passes_points(row: dict, points: list) -> bool:
    if len(points) != row["n_lesions"]:
        return False
    result = scoring.score_points(
        [tuple(p) for p in points], row["lesions"], row["width"], row["height"], row["mm_per_px"]
    )
    return result.reward == 1.0


def hits_of(row: dict) -> np.ndarray:
    return blind.lattice_hits(
        row["lesions"], row["width"], row["height"], row["mm_per_px"], scoring.DILATE_MM, scoring.CENTROID_MM
    )


def blind_results(fit: list[dict], held: list[dict], hits: dict[str, np.ndarray]) -> dict[str, tuple[bool, bool]]:
    """(pass@1, pass@5) of the fixed sets learned on ``fit`` for every row of ``held`` (same angle and size)."""
    out = {}
    for n in range(1, MAX_TARGETS + 1):
        targets = [r for r in held if r["n_lesions"] == n]
        train = [r for r in fit if r["n_lesions"] == n]
        if not targets:
            continue
        if not train:
            out |= {r["task_id"]: (False, False) for r in targets}
            continue
        matrix = np.stack([hits[r["task_id"]] for r in train], 1)
        sets = blind.fixed_sets(matrix, n, [np.array(r["points"], float) for r in train])
        test = np.stack([hits[r["task_id"]] for r in targets], 1)
        each = [blind.passes(test[s]) for s in sets]
        for i, r in enumerate(targets):
            out[r["task_id"]] = (bool(each[0][i]), any(bool(e[i]) for e in each))
    return out


def detector_outputs(job: tuple[bytes, float, list[str] | None]) -> dict:
    jpeg, mm, atlas_rows = job
    atlas = detectors.atlas_from_rows(atlas_rows) if atlas_rows else None
    return detectors.outputs(jpeg, mm, atlas)


def false_peaks(row: dict) -> list[tuple[float, float]]:
    smoothed = detectors.smooth(detectors.suv_view(row["image"]["bytes"]), row["mm_per_px"])
    out = []
    for x, y, _ in detectors.peaks(smoothed, row["mm_per_px"]):
        px, py = x * row["width"] / detectors.CANVAS, y * row["height"] / detectors.CANVAS
        if not any(scoring.hits(px, py, t, row["mm_per_px"]) for t in row["lesions"]):
            out.append((x, y))
    return out


def rate(values: list[bool]) -> dict:
    return {
        "passed": int(sum(values)),
        "tasks": len(values),
        "rate": round(sum(values) / len(values), 4) if values else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--json", help="Write the numbers here.")
    parser.add_argument("--markdown", help="Write the table here.")
    args = parser.parse_args()
    root = Path(args.dataset).expanduser()
    build = json.loads((root / "build_report.json").read_text())
    rows = {c: {s: load(root, c, s) for s in SPLITS} for c in CONFIGS}
    every = [r for s in SPLITS for r in rows["tasks"][s]]
    split_of = {r["task_id"]: s for s in SPLITS for r in rows["tasks"][s]}
    problems = []

    # Detectors: atlas and settings from the training split, then every task.
    with ProcessPoolExecutor(2, mp_context=SPAWN) as pool:
        train = rows["tasks"]["train"]
        peaks_by_angle: dict[int, list] = defaultdict(list)
        for row, found in zip(train, pool.map(false_peaks, train, chunksize=8)):
            peaks_by_angle[row["angle_deg"]] += found
        atlas = {}
        for angle_text, stored in build["detectors"]["atlas"].items():
            atlas[angle_text] = detectors.atlas_to_rows(detectors.learn_atlas(peaks_by_angle[int(angle_text)]))
            if atlas[angle_text] != stored:
                problems.append(f"atlas for angle {angle_text} differs from the build report")
        jobs = [(r["image"]["bytes"], r["mm_per_px"], atlas[str(r["angle_deg"])]) for r in every]
        outputs = dict(zip((r["task_id"] for r in every), pool.map(detector_outputs, jobs, chunksize=8)))
    passed = {
        r["task_id"]: {
            f: {name: passes_points(r, pts) for name, pts in outputs[r["task_id"]][f].items()}
            for f in detectors.FAMILIES
        }
        for r in every
    }
    chosen = {}
    for family in detectors.FAMILIES:
        table = {n: np.array([passed[r["task_id"]][family][n] for r in train]) for n in detectors.settings(family)}
        chosen[family] = detectors.choose(table)
        if chosen[family] != build["detectors"]["settings"][family]:
            problems.append(f"{family} settings {chosen[family]} differ from the build report")
    detector = {}
    for r in every:
        flags = {}
        for family in detectors.FAMILIES:
            flags[f"{family}@1"] = passed[r["task_id"]][family][chosen[family][0]]
            flags[f"{family}@5"] = any(passed[r["task_id"]][family][n] for n in chosen[family])
            if flags[f"{family}@1"] != r[f"det_top1_{family}"] or flags[f"{family}@5"] != r[f"det_top5_{family}"]:
                problems.append(f"{r['source_id']}: stored {family} flag differs")
        flags["union@1"] = any(flags[f"{f}@1"] for f in detectors.FAMILIES)
        flags["union@5"] = any(flags[f"{f}@5"] for f in detectors.FAMILIES)
        detector[r["task_id"]] = flags

    # Blind fixed sets.
    hits = {r["task_id"]: hits_of(r) for r in every}
    test_blind = blind_results(
        [r for s in ("train", "validation") for r in rows["tasks"][s] if r["angle_deg"] == 0],
        [r for r in rows["tasks"]["test"]],
        hits,
    )
    folds = folds_of(r["group_id"] for r in every)
    fold_blind = {}
    for angle in sorted({r["angle_deg"] for r in every}):
        at = [r for r in every if r["angle_deg"] == angle]
        for fold in range(FOLDS):
            fit = [r for r in at if folds[r["group_id"]] != fold]
            held = [r for r in at if folds[r["group_id"]] == fold]
            fold_blind |= blind_results(fit, held, hits)

    policies = ["empty answer", "best fixed set (pass@1)", "five fixed sets (pass@5)"]
    policies += [f"{f} (pass@{k})" for f in detectors.FAMILIES for k in (1, 5)] + [
        "union of detectors (pass@1)",
        "union of detectors (pass@5)",
    ]

    def outcome(row: dict, policy: str, scope: str) -> bool:
        if policy == "empty answer":
            return passes_points(row, [])
        if policy.startswith("best fixed") or policy.startswith("five fixed"):
            table = test_blind if scope == "test" else fold_blind
            return table[row["task_id"]][0 if policy.startswith("best") else 1]
        family, k = policy.split(" (pass@")
        key = "union" if family.startswith("union") else family
        return detector[row["task_id"]][f"{key}@{k.rstrip(')')}"]

    results: dict = {"columns": {}, "problems": problems}
    for config in CONFIGS:
        for scope in ("test", "all"):
            chosen_rows = rows[config]["test"] if scope == "test" else [r for s in SPLITS for r in rows[config][s]]
            results["columns"][f"{config}/{scope}"] = {
                p: rate([outcome(r, p, scope) for r in chosen_rows]) for p in policies
            }
    eval_counts = build["counts"]
    results["guess_filter"] = {
        "eval_angle_candidates": build["quality"]["eval"].get("passed", 0),
        "eval_angle_removed": eval_counts.get("guess_eval_removed", 0),
        "extra_angle_candidates": build["quality"]["extra_angle"].get("passed", 0),
        "extra_angle_removed": eval_counts.get("guess_extra_angle_removed", 0),
    }
    results["settings"] = chosen
    results["split_sizes"] = {c: {s: len(rows[c][s]) for s in SPLITS} for c in CONFIGS}
    del split_of

    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1) + "\n")
    lines = ["| Policy | " + " | ".join(f"`{c}` {s}" for c, s in (k.split("/") for k in results["columns"])) + " |"]
    lines.append("| --- |" + " ---: |" * len(results["columns"]))
    for p in policies:
        cells = []
        for column in results["columns"].values():
            v = column[p]
            cells.append(f"{100 * v['rate']:.1f}% ({v['passed']}/{v['tasks']})" if v["tasks"] else "n/a")
        lines.append(f"| {p} | " + " | ".join(cells) + " |")
    g = results["guess_filter"]
    lines += [
        "",
        f"Before the guessable-case filter, the cross-fitted fixed sets passed {g['eval_angle_removed']} of "
        f"{g['eval_angle_candidates']} front-view candidates and {g['extra_angle_removed']} of "
        f"{g['extra_angle_candidates']} extra-angle training candidates; those tasks were dropped.",
    ]
    table = "\n".join(lines) + "\n"
    if args.markdown:
        Path(args.markdown).write_text(table)
    print(table)
    for p in problems[:20]:
        print("PROBLEM:", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
