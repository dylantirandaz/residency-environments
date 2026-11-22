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
"""Recompute every baseline in the ``afids-brain-fiducials`` README and dataset card from the built dataset.

    uv run scripts/afids-brain-fiducials/baselines.py --dataset ~/afids-build/dataset \
        --json baselines.json --markdown baselines.md

Every rate is a fixed policy or a human reference scored with the environment's rule: a fiducial counts when it lies
within its tolerance of the key, and a task passes when all 32 do (``strict``). Rates at lower thresholds k are shown
for context only; no config uses them.

- Blind shapes, leave one subject out over the dataset's tasks: the mean shape (pass@1) and the mean plus 4 k-means
  shapes (pass@5) of the other subjects' keys, placed in crop voxels (``crop``: the crop is placed from the image, so
  the frame itself carries information), as offsets from the head-mask centroid inside the crop (``head``) or from
  the head-mask centroid of the stored volume (``volume_head``); each learnt from every other task and again from the
  other tasks of the same source (``_source``; the prompt's rater count tells the agent the source). These shapes use
  another k-means seed than the build's guessable-case filter, which dropped every case the filter's shapes passed;
  the rate before that filter comes from the build report.
- Oracle-anchored shapes: the shapes of every other task placed on the case's true fiducial centroid or its true AC.
  Not blind.
- Human reference: each rater against the mean of the subject's other raters (leave one rater out), per source and
  over all rater-subject pairs; and each rater against the key, of which that rater is a part (an upper bound). The
  placements the released ground truth leaves out (``rater_left_out``) are not scored and are not part of any mean.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

K_STRICT = 32
KS = (28, 29, 30, 31, 32)
KMEANS_K, SEED = 4, 0
COLUMNS = [
    "source_id",
    "source_name",
    "key_ijk",
    "raters_ijk",
    "rater_ids",
    "rater_left_out",
    "tolerance_mm",
    "head_centroid_ijk",
    "volume_head_centroid_ijk",
    "fiducials",
]


def load(dataset: Path) -> list[dict]:
    files = sorted((dataset / "tasks").glob("test-*.parquet"))
    return [r for f in files for r in pq.read_table(f, columns=COLUMNS).to_pylist()]


def kmeans(shapes: np.ndarray, k: int, seed: int, restarts: int = 4) -> np.ndarray:
    """Lloyd's k-means with k-means++ starts, best of ``restarts``."""
    flat = shapes.reshape(len(shapes), -1)
    rng = np.random.default_rng(seed)
    best, best_inertia = None, math.inf
    for _ in range(restarts):
        centres = [flat[rng.integers(len(flat))]]
        while len(centres) < k:
            d2 = np.min([((flat - c) ** 2).sum(1) for c in centres], axis=0)
            centres.append(flat[rng.choice(len(flat), p=d2 / d2.sum())])
        centres = np.array(centres)
        for _ in range(1000):
            assignment = ((flat[:, None] - centres[None]) ** 2).sum(-1).argmin(1)
            new = np.array([flat[assignment == c].mean(0) if (assignment == c).any() else centres[c] for c in range(k)])
            if np.allclose(new, centres):
                break
            centres = new
        inertia = float(((flat - centres[assignment]) ** 2).sum())
        if inertia < best_inertia:
            best, best_inertia = centres, inertia
    return best.reshape(k, *shapes.shape[1:])


def n_within(guess: np.ndarray, key: np.ndarray, tol: np.ndarray) -> int:
    return int((np.linalg.norm(guess - key, axis=-1) <= tol + 1e-9).sum(-1))


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def rate(counts: list[int], k: int) -> dict:
    passed = sum(c >= k for c in counts)
    lo, hi = wilson(passed, len(counts))
    return {"passed": passed, "n": len(counts), "rate": passed / len(counts), "ci95": [lo, hi]}


ANCHORS = {
    "blind_crop": lambda r: np.zeros(3),
    "blind_head": lambda r: np.array(r["head_centroid_ijk"]),
    "blind_volume_head": lambda r: np.array(r["volume_head_centroid_ijk"]),
    "oracle_centroid": lambda r: np.array(r["key_ijk"]).mean(0),
    "oracle_ac": lambda r: np.array(r["key_ijk"][0]),
}
POLICIES = [(a, "all") for a in ANCHORS] + [(a, "source") for a in ANCHORS if a.startswith("blind")]


def policy_name(anchor: str, pool: str) -> str:
    return anchor if pool == "all" else f"{anchor}_source"


def shape_policies(rows: list[dict]) -> dict[str, dict]:
    """Per anchor and pool: fiducials within tolerance of the mean shape (pass@1) and the best of the mean and 4
    k-means shapes (pass@5), leave one subject out."""
    out = {}
    for anchor, pool in POLICIES:
        place = ANCHORS[anchor]
        relative = np.array([np.array(r["key_ijk"]) - place(r) for r in rows])
        one, five = [], []
        for i, r in enumerate(rows):
            keep = [
                j for j in range(len(rows)) if j != i and (pool == "all" or rows[j]["source_name"] == r["source_name"])
            ]
            others = relative[keep]
            shapes = np.concatenate([others.mean(0)[None], kmeans(others, KMEANS_K, SEED + i)])
            counts = [n_within(s + place(r), np.array(r["key_ijk"]), np.array(r["tolerance_mm"])) for s in shapes]
            one.append(counts[0])
            five.append(max(counts))
        out[policy_name(anchor, pool)] = {"pass1_counts": one, "pass5_counts": five}
    return out


def human(rows: list[dict]) -> dict[str, dict[str, list[int]]]:
    """Per source and over all: fiducials within tolerance for each rater against the mean of the others, and
    against the key. A left-out placement is not scored (counts as within) and is not part of the others' mean."""
    out: dict[str, dict[str, list[int]]] = {}
    for r in rows:
        raters, key, tol = np.array(r["raters_ijk"]), np.array(r["key_ijk"]), np.array(r["tolerance_mm"])
        skip = {
            (r["rater_ids"].index(e.split(":")[0]), r["fiducials"].index(e.split(":")[1])) for e in r["rater_left_out"]
        }
        for name in (r["source_name"], "all"):
            entry = out.setdefault(name, {"loo": [], "vs_key": []})
            for i in range(len(raters)):
                within = 0
                for f in range(len(key)):
                    used = [m for m in range(len(raters)) if (m, f) not in skip]
                    if i not in used:
                        within += 1
                        continue
                    others = np.mean([raters[m][f] for m in used if m != i], 0)
                    within += bool(np.linalg.norm(raters[i][f] - others) <= tol[f] + 1e-9)
                entry["loo"].append(within)
                entry["vs_key"].append(n_within(raters[i], key, tol))
    return out


def table(header: list[str], rows: list[list]) -> str:
    cells = [header] + [[str(v) for v in r] for r in rows]
    widths = [max(3, *(len(row[i]) for row in cells)) for i in range(len(header))]

    def line(row: list[str]) -> str:
        return "| " + " | ".join(value.ljust(width) for value, width in zip(row, widths)) + " |"

    return "\n".join([line(cells[0]), line(["-" * w for w in widths])] + [line(r) for r in cells[1:]])


def cell(entry: dict) -> str:
    lo, hi = entry["ci95"]
    return f"{entry['passed']}/{entry['n']} ({100 * entry['rate']:.1f}%, {100 * lo:.0f} to {100 * hi:.0f})"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="~/afids-build/dataset")
    parser.add_argument("--json", help="Write the numbers here.")
    parser.add_argument("--markdown", help="Write the Markdown tables here.")
    args = parser.parse_args()
    dataset = Path(args.dataset).expanduser()
    rows = load(dataset)
    report = json.loads((dataset / "build_report.json").read_text())

    shapes = shape_policies(rows)
    people = human(rows)
    result = {"tasks": len(rows), "shapes": {}, "human": {}, "build": {}}
    for anchor, counts in shapes.items():
        result["shapes"][anchor] = {
            str(k): {"pass1": rate(counts["pass1_counts"], k), "pass5": rate(counts["pass5_counts"], k)} for k in KS
        }
        result["shapes"][anchor]["median_n_within_pass1"] = float(np.median(counts["pass1_counts"]))
        result["shapes"][anchor]["median_n_within_pass5"] = float(np.median(counts["pass5_counts"]))
    for name, entry in people.items():
        result["human"][name] = {
            str(k): {"loo": rate(entry["loo"], k), "vs_key": rate(entry["vs_key"], k)} for k in KS
        } | {"median_loo_n_within": float(np.median(entry["loo"]))}
    counts = report["counts"]
    result["build"] = {
        "cases_before_blind_filter": counts["cases_before_blind_filter"],
        "dropped_blind_guessable": counts.get("dropped_blind_guessable", 0),
        "k_sweep_before_filter": {
            k: {a: v["pass5"] for a, v in e.items() if isinstance(v, dict)} | {"human": e["human_loo"]}
            for k, e in report["k_sweep"].items()
        },
    }
    order = rows[0]["fiducials"]
    tolerance = [
        [f, f"{report['tolerances'][f]['loo_median_mm']:.2f}", f"{report['tolerances'][f]['loo_p95_mm']:.2f}", f"{t:g}"]
        for f, t in zip(order, rows[0]["tolerance_mm"])
    ]
    result["tolerances"] = dict(zip(order, rows[0]["tolerance_mm"]))

    labels = {
        "blind_crop": "Blind shape in crop voxels",
        "blind_head": "Blind shape on the head-mask centroid",
        "blind_volume_head": "Blind shape on the stored volume's head-mask centroid",
        "blind_crop_source": "Blind shape of the same source, crop voxels",
        "blind_head_source": "Blind shape of the same source, head-mask centroid",
        "blind_volume_head_source": "Blind shape of the same source, stored volume's centroid",
        "oracle_centroid": "Oracle: shape on the true fiducial centroid",
        "oracle_ac": "Oracle: shape on the true AC",
    }
    s = result["shapes"]
    main_rows = [
        [
            labels[a],
            cell(s[a][str(K_STRICT)]["pass1"]),
            cell(s[a][str(K_STRICT)]["pass5"]),
            s[a]["median_n_within_pass1"],
            s[a]["median_n_within_pass5"],
        ]
        for a in labels
    ]
    sweep_labels = {
        a: labels[a] for a in ("blind_crop", "blind_head", "blind_volume_head", "oracle_centroid", "oracle_ac")
    }
    h = result["human"]
    human_rows = [
        [
            name,
            cell(h[name][str(K_STRICT)]["loo"]),
            h[name]["median_loo_n_within"],
            cell(h[name][str(K_STRICT)]["vs_key"]),
        ]
        for name in ("LHSCPD", "SNSX", "all")
        if name in h
    ]
    sweep_rows = [
        [k]
        + [f"{100 * s[a][str(k)]['pass5']['rate']:.1f}%" for a in sweep_labels]
        + [
            f"{100 * max(s[a + '_source'][str(k)]['pass5']['rate'] for a in ('blind_crop', 'blind_head', 'blind_volume_head')):.1f}%"
        ]
        + [f"{100 * h['all'][str(k)]['loo']['rate']:.1f}%"]
        for k in KS
    ]
    b = result["build"]
    markdown = f"""All {len(rows)} tasks are in the test split, so the test split and the whole dataset coincide. Rates give
passed/total, the percentage and a 95% Wilson interval. Shapes are learnt leave one subject out from the other tasks'
keys; pass@1 is the mean shape, pass@5 the mean shape and 4 k-means shapes.

{table(["Policy (strict: all 32)", "pass@1", "pass@5", "Median within (pass@1)", "Median within (pass@5)"], main_rows)}

Before the build's guessable-case filter, its own blind shapes (mean, median and k-means shapes over several seeds, in
three frames, learnt from all subjects or from the same source) passed {b["dropped_blind_guessable"]} of
{b["cases_before_blind_filter"]} subjects at 32 of 32; those subjects were dropped.

Human reference, strict rule (one rater against the mean of the subject's other raters; each rater against the key,
which includes that rater):

{table(["Source", "Rater vs other raters", "Median fiducials within", "Rater vs key"], human_rows)}

Pass@5 at lower thresholds k, for context (no config uses them):

{table(["k"] + list(sweep_labels.values()) + ["Blind, same source (best frame)", "Human, rater vs others"], sweep_rows)}

Per-fiducial tolerances (distance of one rater from the mean of the other raters, all rater-subject pairs, without
the placements the ground truth leaves out):

{table(["Fiducial", "Median (mm)", "p95 (mm)", "Tolerance (mm)"], tolerance)}
"""
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=1) + "\n")
    if args.markdown:
        Path(args.markdown).write_text(markdown)
    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
