# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy>=2.1",
#     "pillow>=11.0",
#     "pyarrow>=17.0",
# ]
#
# [tool.uv]
# exclude-newer = "2026-11-01T00:00:00Z"
# ///
"""Recompute every baseline in the ``aariz-cephalometry`` README and dataset card from the built dataset.

    uv run scripts/aariz-cephalometry/baselines.py --dataset ~/aariz-build/dataset \
        --json baselines.json --markdown baselines.md

Every rate is a fixed policy or a human file scored with the environment's rule: a landmark counts when it lies within
its tolerance of the key, and a task passes at 22 or more landmarks (``tasks``) or all 29 (``strict``).

- Blind shapes, held out: per device group, the mean shape (pass@1) and 5 k-means shapes (pass@5) of the train and
  validation keys, applied to the test split. These shapes play no part in building the dataset.
- Blind shapes, cross-fitted: the fold shapes the build's guessable-case filter used (``build_report.json``), each
  applied to its own held-out fold; the build dropped every case they pass at 22, so ``tasks`` rates are 0 here by
  construction and the rate before the filter comes from the build's counts.
- Translation-only atlas (a cheap pixel script, not blind): each test image, reduced 8 times, is phase-correlated with
  every train and validation image of its device group; the keys of the k best matches, shifted by the measured
  offset, are combined by their median (k = 1, 5, 15). No scaling, rotation or learning.
- Shape prior with the true S and N: the median shape of the other folds, normalised by sella and nasion, placed with a
  similarity transform on the case's own S and N. Not a blind policy (it is given two landmarks); it shows how far an
  average face is from each case.
- Human reference: the junior file and the senior file against the key (each is half of the key, so these are upper
  bounds), and the junior file against the senior file.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

SPLITS = ("train", "validation", "test")
K_TASKS, K_STRICT = 22, 29
KMEANS_K, SEED = 5, 0
COLUMNS = [
    "source_id",
    "device_group",
    "width",
    "height",
    "key_px",
    "junior_px",
    "senior_px",
    "tolerance_px",
    "tolerance_mm",
    "symbols",
]
ATLAS_K = (1, 5, 15)
REDUCE, PAD = 8, 32


def load(dataset: Path) -> dict[str, list[dict]]:
    out = {}
    for split in SPLITS:
        rows = []
        for path in sorted((dataset / "tasks").glob(f"{split}-*.parquet")):
            rows.extend(pq.read_table(path, columns=COLUMNS).to_pylist())
        for r in rows:
            r["split"] = split
            for column in ("key_px", "junior_px", "senior_px", "tolerance_px"):
                r[column] = np.array(r[column], dtype=float)
        out[split] = rows
    return out


def within(guess: np.ndarray, row: dict) -> np.ndarray:
    """Per landmark: does ``guess`` (29 x 2, task pixels) lie within tolerance of the key."""
    return np.linalg.norm(guess - row["key_px"], axis=1) <= row["tolerance_px"] + 1e-9


def kmeans(shapes: np.ndarray, k: int, seed: int, restarts: int = 4) -> np.ndarray:
    flat = shapes.reshape(len(shapes), -1)
    rng = np.random.default_rng(seed)
    best, best_cost = None, np.inf
    for _ in range(restarts):
        centres = flat[rng.choice(len(flat), k, replace=False)]
        for _ in range(500):
            assign = ((flat[:, None] - centres[None]) ** 2).sum(-1).argmin(1)
            new = np.array([flat[assign == c].mean(0) if (assign == c).any() else centres[c] for c in range(k)])
            if np.allclose(new, centres):
                break
            centres = new
        cost = ((flat - centres[assign]) ** 2).sum()
        if cost < best_cost:
            best, best_cost = centres, cost
    return best.reshape(k, *shapes.shape[1:])


def rates(counts: list[list[int]]) -> dict:
    """``counts[i]`` holds the landmarks within tolerance for each guess on task i (first guess = pass@1)."""
    c = np.array(counts)
    return {
        "n": len(c),
        "tasks_pass@1": round(float((c[:, 0] >= K_TASKS).mean()), 4),
        "tasks_pass@k": round(float((c.max(1) >= K_TASKS).mean()), 4),
        "strict_pass@1": round(float((c[:, 0] >= K_STRICT).mean()), 4),
        "strict_pass@k": round(float((c.max(1) >= K_STRICT).mean()), 4),
        "mean_within@1": round(float(c[:, 0].mean()), 2),
        "max_within": int(c.max()),
    }


def held_out_blind(data: dict[str, list[dict]]) -> tuple[dict, dict, np.ndarray]:
    """Mean shape (pass@1) and k-means shapes (pass@5) per device group from train + validation, applied to test."""
    pool = data["train"] + data["validation"]
    mean_counts, kmeans_counts, per_landmark = [], [], []
    for row in data["test"]:
        same = np.array([r["key_px"] for r in pool if r["device_group"] == row["device_group"]])
        mean_shape = same.mean(0)
        hits = within(mean_shape, row)
        per_landmark.append(hits)
        mean_counts.append([int(hits.sum())])
        kmeans_counts.append([int(within(s, row).sum()) for s in centres(same, row["device_group"])])
    return rates(mean_counts), rates(kmeans_counts), np.array(per_landmark).mean(0)


_CENTRES: dict[str, np.ndarray] = {}


def centres(shapes: np.ndarray, group: str) -> np.ndarray:
    if group not in _CENTRES:
        _CENTRES[group] = kmeans(shapes, KMEANS_K, SEED)
    return _CENTRES[group]


def reduced_images(dataset: Path, split: str) -> list[np.ndarray]:
    """Each task image of the split reduced ``REDUCE`` times with a box filter, in row order."""
    out = []
    for path in sorted((dataset / "tasks").glob(f"{split}-*.parquet")):
        for cell in pq.read_table(path, columns=["image"]).column("image").to_pylist():
            image = Image.open(io.BytesIO(cell["bytes"]))
            reduced = image.resize((image.width // REDUCE, image.height // REDUCE), Image.Resampling.BOX)
            out.append(np.asarray(reduced, dtype=np.float64))
    return out


def spectrum(image: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    z = (image - image.mean()) / (image.std() + 1e-9) * np.outer(np.hanning(image.shape[0]), np.hanning(image.shape[1]))
    f = np.fft.rfft2(np.pad(z, ((0, shape[0] - z.shape[0]), (0, shape[1] - z.shape[1]))))
    return (f / (np.abs(f) + 1e-6)).astype(np.complex64)


def atlas(data: dict[str, list[dict]], dataset: Path) -> dict[int, dict]:
    """Translation-only multi-atlas: for each test image, the median of the shifted keys of its k best
    phase-correlation matches among the train and validation images of its device group."""
    pool = data["train"] + data["validation"]
    pool_images = reduced_images(dataset, "train") + reduced_images(dataset, "validation")
    test_images = reduced_images(dataset, "test")
    counts: dict[int, list[list[int]]] = {k: [] for k in ATLAS_K}
    for group in sorted({r["device_group"] for r in data["test"]}):
        members = [i for i, r in enumerate(pool) if r["device_group"] == group]
        tests = [i for i, r in enumerate(data["test"]) if r["device_group"] == group]
        images = [pool_images[i] for i in members] + [test_images[i] for i in tests]
        shape = (
            max(a.shape[0] for a in images) // PAD * PAD + PAD,
            max(a.shape[1] for a in images) // PAD * PAD + PAD,
        )
        spectra = np.array([spectrum(pool_images[i], shape) for i in members])
        for i in tests:
            row, image = data["test"][i], test_images[i]
            surface = np.fft.irfft2(spectrum(image, shape)[None] * np.conj(spectra), s=shape)
            flat = surface.reshape(len(members), -1)
            best = np.argsort(-flat.max(1), kind="stable")
            dy, dx = np.unravel_index(flat.argmax(1), shape)
            dy = np.where(dy < shape[0] // 2, dy, dy - shape[0])
            dx = np.where(dx < shape[1] // 2, dx, dx - shape[1])
            height, width = row["height"], row["width"]
            scale = np.array([width / (width // REDUCE), height / (height // REDUCE)])
            shifted = [pool[members[j]]["key_px"] + np.array([dx[j], dy[j]]) * scale for j in best[: max(ATLAS_K)]]
            for k in ATLAS_K:
                counts[k].append([int(within(np.median(shifted[:k], axis=0), row).sum())])
    return {k: rates(c) for k, c in counts.items()}


def cross_fitted(rows: list[dict], report: dict) -> tuple[dict, dict, dict]:
    """The build's fold shapes on their held-out folds: mean (pass@1), k-means (pass@5), and best of all 7."""
    mean_counts, kmeans_counts, all_counts = [], [], []
    for row in rows:
        t = report["blind_templates"][row["device_group"]][str(report["folds"][row["source_id"]])]
        mean_counts.append([int(within(np.array(t["mean"]), row).sum())])
        km = [int(within(np.array(s), row).sum()) for s in t["kmeans"]]
        kmeans_counts.append(km)
        all_counts.append([mean_counts[-1][0], int(within(np.array(t["median"]), row).sum()), *km])
    return rates(mean_counts), rates(kmeans_counts), rates(all_counts)


def normalise(shape: np.ndarray, s: int, n: int) -> np.ndarray:
    v = shape[n] - shape[s]
    angle, length = np.arctan2(v[1], v[0]), np.hypot(*v)
    rot = np.array([[np.cos(-angle), -np.sin(-angle)], [np.sin(-angle), np.cos(-angle)]])
    return (shape - shape[s]) @ rot.T / length


def place(template: np.ndarray, shape: np.ndarray, s: int, n: int) -> np.ndarray:
    v = shape[n] - shape[s]
    angle, length = np.arctan2(v[1], v[0]), np.hypot(*v)
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return (template * length) @ rot.T + shape[s]


def shape_prior(rows: list[dict], report: dict, symbols: list[str]) -> tuple[dict, np.ndarray]:
    s, n = symbols.index("S"), symbols.index("N")
    folds = report["folds"]
    normalised = {r["source_id"]: normalise(r["key_px"], s, n) for r in rows}
    counts, per_landmark = [], []
    for fold in range(5):
        others = [normalised[c] for c in normalised if folds[c] != fold]
        template = np.median(np.array(others), 0)
        for row in rows:
            if folds[row["source_id"]] == fold:
                hits = within(place(template, row["key_px"], s, n), row)
                counts.append([int(hits.sum())])
                per_landmark.append(hits)
    return rates(counts), np.array(per_landmark).mean(0)


def human(rows: list[dict]) -> dict:
    out = {}
    for name, guess, reference in (
        ("junior vs key", "junior_px", "key_px"),
        ("senior vs key", "senior_px", "key_px"),
        ("junior vs senior", "junior_px", "senior_px"),
    ):
        counts = [
            [int((np.linalg.norm(r[guess] - r[reference], axis=1) <= r["tolerance_px"] + 1e-9).sum())] for r in rows
        ]
        out[name] = rates(counts)
    return out


def table(header: list[str], rows: list[list]) -> str:
    cells = [header] + [[str(v) for v in r] for r in rows]
    widths = [max(3, *(len(row[i]) for row in cells)) for i in range(len(header))]

    def line(row: list[str]) -> str:
        return "| " + " | ".join(value.ljust(width) for value, width in zip(row, widths)) + " |"

    return "\n".join([line(cells[0]), line(["-" * w for w in widths])] + [line(r) for r in cells[1:]])


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def two(x: float) -> str:
    return f"{x:.2f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="Directory written by build_dataset.py.")
    parser.add_argument("--json", help="Write the numbers here.")
    parser.add_argument("--markdown", help="Write the tables here.")
    args = parser.parse_args()
    dataset = Path(args.dataset).expanduser()
    report = json.loads((dataset / "build_report.json").read_text())
    data = load(dataset)
    everything = [r for split in SPLITS for r in data[split]]
    symbols = everything[0]["symbols"]

    held_mean, held_kmeans, held_landmark = held_out_blind(data)
    results = {
        "held_out_blind_test": {"mean_shape": held_mean, "kmeans_shapes": held_kmeans},
        "cross_fitted_blind": {},
        "shape_prior_true_s_n": {},
        "human": {},
        "atlas_test": {f"top{k}_median": r for k, r in atlas(data, dataset).items()},
    }
    for scope, rows in (("test", data["test"]), ("all", everything)):
        mean_r, kmeans_r, all_r = cross_fitted(rows, report)
        results["cross_fitted_blind"][scope] = {"mean_shape": mean_r, "kmeans_shapes": kmeans_r, "best_of_7": all_r}
        results["shape_prior_true_s_n"][scope] = shape_prior(rows, report, symbols)[0]
        results["human"][scope] = human(rows)
    counts = report["counts"]
    results["before_blind_filter"] = {
        "cases": counts["cases_before_blind_filter"],
        "dropped": counts.get("dropped_blind_guessable", 0),
        "tasks_pass@7": round(counts.get("dropped_blind_guessable", 0) / counts["cases_before_blind_filter"], 4),
    }
    _, prior_landmark = shape_prior(everything, report, symbols)
    junior_landmark = np.mean(
        [np.linalg.norm(r["junior_px"] - r["key_px"], axis=1) <= r["tolerance_px"] + 1e-9 for r in everything], 0
    )
    tolerances = report["tolerances"]
    results["per_landmark"] = {
        s: {
            "tolerance_mm": tolerances[s]["tolerance_mm"],
            "junior_senior_p95_mm": tolerances[s]["junior_senior_p95_mm"],
            "junior_within_all": round(float(junior_landmark[i]), 4),
            "held_out_mean_shape_within_test": round(float(held_landmark[i]), 4),
            "shape_prior_within_all": round(float(prior_landmark[i]), 4),
        }
        for i, s in enumerate(symbols)
    }

    policy_rows = []
    for label, r, k in (
        ("Blind mean shape per device group, held out (train + validation -> test)", held_mean, 1),
        ("Blind 5 k-means shapes per device group, held out (train + validation -> test)", held_kmeans, 5),
    ):
        policy_rows.append(
            [label, "test", r["n"], pct(r["tasks_pass@k"]), pct(r["strict_pass@k"]), two(r["mean_within@1"]), k]
        )
    for scope in ("test", "all"):
        cf = results["cross_fitted_blind"][scope]
        policy_rows.append(
            [
                "Blind mean shape per device group, cross-fitted (build filter)",
                scope,
                cf["mean_shape"]["n"],
                pct(cf["mean_shape"]["tasks_pass@1"]),
                pct(cf["mean_shape"]["strict_pass@1"]),
                two(cf["mean_shape"]["mean_within@1"]),
                1,
            ]
        )
        policy_rows.append(
            [
                "Blind 5 k-means shapes per device group, cross-fitted (build filter)",
                scope,
                cf["kmeans_shapes"]["n"],
                pct(cf["kmeans_shapes"]["tasks_pass@k"]),
                pct(cf["kmeans_shapes"]["strict_pass@k"]),
                two(cf["kmeans_shapes"]["mean_within@1"]),
                5,
            ]
        )
    before = results["before_blind_filter"]
    policy_rows.append(
        [
            "Best of the 7 cross-fitted shapes, before the filter",
            "all",
            before["cases"],
            pct(before["tasks_pass@7"]),
            "0.0%",
            "",
            7,
        ]
    )
    for scope in ("test", "all"):
        sp = results["shape_prior_true_s_n"][scope]
        policy_rows.append(
            [
                "Median shape placed on the true S and N (not blind)",
                scope,
                sp["n"],
                pct(sp["tasks_pass@1"]),
                pct(sp["strict_pass@1"]),
                two(sp["mean_within@1"]),
                1,
            ]
        )
    for name, r in results["atlas_test"].items():
        k = int(name[3:].split("_")[0])
        policy_rows.append(
            [
                "Translation-only atlas, the best match shifted (pixel script, not blind)"
                if k == 1
                else f"Translation-only atlas, median of the {k} best matches (pixel script, not blind)",
                "test",
                r["n"],
                pct(r["tasks_pass@1"]),
                pct(r["strict_pass@1"]),
                two(r["mean_within@1"]),
                1,
            ]
        )
    human_rows = []
    for scope in ("test", "all"):
        for name, r in results["human"][scope].items():
            human_rows.append(
                [name, scope, r["n"], pct(r["tasks_pass@1"]), pct(r["strict_pass@1"]), two(r["mean_within@1"])]
            )
    landmark_rows = [
        [
            f"`{s}`",
            f"{v['tolerance_mm']:g}",
            f"{v['junior_senior_p95_mm']:.2f}",
            pct(v["junior_within_all"]),
            pct(v["held_out_mean_shape_within_test"]),
            pct(v["shape_prior_within_all"]),
        ]
        for s, v in results["per_landmark"].items()
    ]
    markdown = "\n\n".join(
        [
            "**Policies.** k is the number of guesses; a task passes when any guess passes. Mean landmarks within is "
            "for the first guess.",
            table(
                ["Policy", "Split", "Tasks", "`tasks` (>= 22)", "`strict` (29)", "Mean landmarks within", "k"],
                policy_rows,
            ),
            "**Human reference.** The key is the mean of the junior and senior files, so each file sits at half the "
            "junior-senior distance from it; these rates are upper bounds for an independent orthodontist.",
            table(
                ["Reference", "Split", "Tasks", "`tasks` (>= 22)", "`strict` (29)", "Mean landmarks within"], human_rows
            ),
            "**Per landmark.** Share of tasks with the landmark within tolerance (junior file and shape prior: whole "
            "dataset; held-out mean shape: test split).",
            table(
                [
                    "Landmark",
                    "Tolerance (mm)",
                    "Junior-senior p95 (mm)",
                    "Junior file",
                    "Blind mean shape",
                    "Shape prior on true S, N",
                ],
                landmark_rows,
            ),
        ]
    )
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1) + "\n")
    if args.markdown:
        Path(args.markdown).write_text(markdown + "\n")
    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
