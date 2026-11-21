# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy>=2.1",
#     "openpyxl>=3.1",
#     "pillow>=11.0",
#     "pyarrow>=17.0",
# ]
#
# [tool.uv]
# exclude-newer = "2026-11-01T00:00:00Z"
# ///
"""Recompute every baseline in the ``csxa-cervical-landmarks`` README and dataset card from the built dataset.

    uv run scripts/csxa-cervical-landmarks/baselines.py --dataset ~/csxa-build/dataset \
        --work-dir ~/csxa-build --json baselines.json --markdown baselines.md

Every guess is written as an ``Answer:`` reply and scored with the environment's scorer (``scoring.py``): a keypoint
counts when it lies within its tolerance of the key (3 mm, 4 mm for the C2 centroid), and a task passes only when all
23 do.

- Blind shapes, held out: the mean and median shape of the train and validation keys, in image-normalised coordinates
  (x / width, y / height) and in mm from the image centre (pass@1), and 5 k-means shapes in each space (pass@1 with
  the centre of the largest cluster, pass@5 with all five), applied to the test split. These shapes play no part in
  building the dataset.
- Blind shapes, cross-fitted: the fold shapes of the build's guessable-case filter (``build_report.json``), each
  applied to its own held-out fold, over the test split and all tasks. The build drops every case one of the 14 shapes
  passes, so their pass rate is 0 by construction; the mean keypoints within tolerance show how far they are.
- Two-point oracle (not blind): the cross-fitted mean shape in mm, placed with the similarity transform that maps its
  C2 centroid and C7 posterior-inferior corner (``C7-BR``; every task faces left) onto the true points.
- Per-keypoint hit rates of the held-out mean mm shape and of the oracle.
- Repeat annotations (needs ``--work-dir``, the build's cache): CSXA holds some radiographs twice under two ids, each
  annotated; the build keeps one. For each such pair in ``build_report.json``, the second image is registered onto the
  first by phase correlation (translation only, either grey-scale polarity), its key shifted, and scored against the
  first key with the first image's pixel size. Pairs whose registration peak is below ``MIN_PEAK`` (another zoom) are
  left out. The annotations were probably made by the same team, so this is an upper bound for an independent expert.

CSXA publishes no inter-observer error, so no independent human reference exists.
"""

from __future__ import annotations

import argparse
import base64
import glob
import gzip
import importlib.util
import io
import json
import sys
from pathlib import Path

import numpy as np
import openpyxl
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("train", "validation", "test")
KMEANS_K, SEED, RESTARTS = 5, 0, 4
MIN_PEAK = 0.3
COLUMNS = ["source_id", "width", "height", "key_px", "pixel_size_mm", "tolerance_mm", "facing", "names"]


def load_scoring():
    path = ROOT / "environments/csxa-cervical-landmarks/csxa_cervical_landmarks/scoring.py"
    spec = importlib.util.spec_from_file_location("csxa_scoring", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["csxa_scoring"] = module
    spec.loader.exec_module(module)
    return module


scoring = load_scoring()
NAMES = list(scoring.NAMES)
K = scoring.K_REQUIRED["strict"]


def load(dataset: Path) -> dict[str, list[dict]]:
    out = {}
    for split in SPLITS:
        rows = []
        for path in sorted((dataset / "tasks").glob(f"{split}-*.parquet")):
            rows.extend(pq.read_table(path, columns=COLUMNS).to_pylist())
        for r in rows:
            if r["names"] != NAMES or r["facing"] != "left":
                raise ValueError(f"{r['source_id']}: unexpected keypoint order or facing")
            r["key_px"] = np.array(r["key_px"], dtype=float)
            r["size"] = np.array([r["width"], r["height"]], dtype=float)
        out[split] = rows
    return out


def n_within(guess: np.ndarray, row: dict) -> int:
    """Keypoints within tolerance, by the environment's scorer on the guess written as a reply."""
    reply = "Answer: " + json.dumps({n: [float(x), float(y)] for n, (x, y) in zip(NAMES, guess)})
    evaluation = scoring.score_keypoints(reply, row["key_px"].tolist(), row["tolerance_mm"], row["pixel_size_mm"], K)
    assert evaluation.reward == float(evaluation.metrics["n_within"] >= K)
    return int(evaluation.metrics["n_within"])


def hits(guess: np.ndarray, row: dict) -> np.ndarray:
    errors = np.linalg.norm(guess - row["key_px"], axis=1) * row["pixel_size_mm"]
    return errors <= np.array(row["tolerance_mm"]) + 1e-9


def to_space(row: dict, space: str) -> np.ndarray:
    if space == "norm":
        return row["key_px"] / row["size"]
    return (row["key_px"] - row["size"] / 2) * row["pixel_size_mm"]


def from_space(shape: np.ndarray, row: dict, space: str) -> np.ndarray:
    if space == "norm":
        return shape * row["size"]
    return shape / row["pixel_size_mm"] + row["size"] / 2


def kmeans(shapes: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Lloyd's k-means from random starts, best of ``RESTARTS``; centres sorted by cluster size, largest first."""
    flat = shapes.reshape(len(shapes), -1)
    rng = np.random.default_rng(seed)
    best, best_cost, best_sizes = None, np.inf, None
    for _ in range(RESTARTS):
        centres = flat[rng.choice(len(flat), k, replace=False)]
        for _ in range(500):
            assign = ((flat[:, None] - centres[None]) ** 2).sum(-1).argmin(1)
            new = np.array([flat[assign == c].mean(0) if (assign == c).any() else centres[c] for c in range(k)])
            if np.allclose(new, centres):
                break
            centres = new
        cost = ((flat - centres[assign]) ** 2).sum()
        if cost < best_cost:
            best, best_cost, best_sizes = centres, cost, np.bincount(assign, minlength=k)
    return best[np.argsort(-best_sizes, kind="stable")].reshape(k, *shapes.shape[1:])


def rates(counts: list[list[int]]) -> dict:
    """``counts[i]`` holds the keypoints within tolerance of each guess on task i (first guess = pass@1)."""
    c = np.array(counts)
    return {
        "n": len(c),
        "pass@1": round(float((c[:, 0] >= K).mean()), 4),
        f"pass@{c.shape[1]}": round(float((c.max(1) >= K).mean()), 4),
        "mean_within@1": round(float(c[:, 0].mean()), 2),
        "max_within": int(c.max()),
    }


def held_out(data: dict[str, list[dict]]) -> tuple[dict, list[float]]:
    pool = data["train"] + data["validation"]
    out, per_keypoint = {}, None
    for space in ("norm", "mm"):
        shapes = np.array([to_space(r, space) for r in pool])
        policies = {
            f"mean_{space}": [shapes.mean(0)],
            f"median_{space}": [np.median(shapes, 0)],
            f"kmeans_{space}": list(kmeans(shapes, KMEANS_K, SEED)),
        }
        for name, guesses in policies.items():
            out[name] = rates([[n_within(from_space(g, r, space), r) for g in guesses] for r in data["test"]])
        if space == "mm":
            mean = shapes.mean(0)
            per_keypoint = np.mean([hits(from_space(mean, r, space), r) for r in data["test"]], axis=0)
    return out, [round(float(x), 4) for x in per_keypoint]


def cross_fitted(rows: list[dict], report: dict) -> dict:
    counts = {"mean_norm": [], "mean_mm": [], "kmeans_norm": [], "kmeans_mm": [], "best_of_14": []}
    for row in rows:
        t = report["blind_templates"][str(report["folds"][row["source_id"]])]
        every = []
        for space in ("norm", "mm"):
            mean = n_within(from_space(np.array(t[f"mean_{space}"]), row, space), row)
            median = n_within(from_space(np.array(t[f"median_{space}"]), row, space), row)
            km = [n_within(from_space(np.array(s), row, space), row) for s in t[f"kmeans_{space}"]]
            counts[f"mean_{space}"].append([mean])
            counts[f"kmeans_{space}"].append(km)
            every += [mean, median, *km]
        counts["best_of_14"].append([max(every)])
    return {name: rates(c) for name, c in counts.items()}


def oracle(rows: list[dict], report: dict) -> tuple[dict, list[float], dict[str, float]]:
    anchors = [NAMES.index("C2-CEN"), NAMES.index("C7-BR")]
    counts, per_keypoint = [], []
    for row in rows:
        shape = np.array(report["blind_templates"][str(report["folds"][row["source_id"]])]["mean_mm"]) @ [1, 1j]
        target = row["key_px"][anchors] @ [1, 1j]
        a = (target[1] - target[0]) / (shape[anchors[1]] - shape[anchors[0]])
        z = a * (shape - shape[anchors[0]]) + target[0]
        guess = np.stack([z.real, z.imag], axis=1)
        counts.append([n_within(guess, row)])
        per_keypoint.append(hits(guess, row))
    c = np.array(counts)[:, 0]
    at_least = {str(k): round(float((c >= k).mean()), 4) for k in (19, 20, 21, 22, 23)}
    return rates(counts), [round(float(x), 4) for x in np.mean(per_keypoint, axis=0)], at_least


def cached_case(work: Path, source_id: str, labels: dict[str, str]) -> tuple[np.ndarray, np.ndarray]:
    """A cached CSXA file's grey image and key (``NAMES`` order; a multi-click point is the mean of its clicks)."""
    path = glob.glob(str(work / "downloads" / "members" / f"datasets-JSON__{source_id}.json.gz"))[0]
    record = json.loads(gzip.decompress(Path(path).read_bytes()))
    points = {shape["label"]: np.mean(shape["points"], axis=0) for shape in record["shapes"]}
    image = Image.open(io.BytesIO(base64.b64decode(record["imageData"]))).convert("L")
    return np.asarray(image, dtype=np.float64), np.array([points[labels[n]] for n in NAMES])


def translation(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]:
    """The shift that maps image b onto image a, by phase correlation of either polarity, and its peak."""
    h, w = max(a.shape[0], b.shape[0]), max(a.shape[1], b.shape[1])

    def spectrum(x: np.ndarray) -> np.ndarray:
        padded = np.zeros((h, w))
        padded[: x.shape[0], : x.shape[1]] = (x - x.mean()) / (x.std() + 1e-9)
        return np.fft.rfft2(padded)

    cross = spectrum(a) * np.conj(spectrum(b))
    cross /= np.abs(cross) + 1e-9
    surface = max((np.fft.irfft2(sign * cross, s=(h, w)) for sign in (1, -1)), key=lambda x: x.max())
    dy, dx = np.unravel_index(surface.argmax(), surface.shape)
    return np.array([dx if dx < w // 2 else dx - w, dy if dy < h // 2 else dy - h]), float(surface.max())


def repeat_annotations(work: Path, report: dict) -> dict:
    sheet = openpyxl.load_workbook(work / "downloads" / "datasets.xlsx", read_only=True, data_only=True)
    pixel_equivalent = {r[0]: r[6] for r in sheet["Basic information"].iter_rows(min_row=3, values_only=True)}
    labels, s = report["settings"]["source_labels"], report["settings"]
    tolerance = [4.0 if n == "C2-CEN" else 3.0 for n in NAMES]
    counts, mean_mm, skipped = [], [], []
    for pair in report["repeat_check"]["pairs"]:
        if pair["correlation"] < s["same_radiograph_correlation"] and pair["hash_bits"] > s["copy_hash_bits"]:
            continue
        (image_a, key_a), (image_b, key_b) = (cached_case(work, pair[x], labels) for x in ("a", "b"))
        shift, peak = translation(image_a, image_b)
        if peak < MIN_PEAK:
            skipped.append(f"{pair['a']}/{pair['b']}")
            continue
        row = {
            "key_px": key_a,
            "tolerance_mm": tolerance,
            "pixel_size_mm": round(10 / pixel_equivalent[int(pair["a"][:4])], 4),
        }
        counts.append([n_within(key_b + shift, row)])
        mean_mm.append(float(np.linalg.norm(key_b + shift - key_a, axis=1).mean() * row["pixel_size_mm"]))
    c = np.array(counts)[:, 0]
    return {
        "pairs": len(counts) + len(skipped),
        "registered": len(counts),
        "not_registered": skipped,
        "pass_strict": round(float((c >= K).mean()), 4),
        "at_least_21": round(float((c >= 21).mean()), 4),
        "mean_within": round(float(c.mean()), 2),
        "median_mean_error_mm": round(float(np.median(mean_mm)), 3),
    }


def table(header: list[str], rows: list[list]) -> str:
    cells = [header] + [[str(v) for v in r] for r in rows]
    widths = [max(3, *(len(row[i]) for row in cells)) for i in range(len(header))]

    def line(row: list[str]) -> str:
        return "| " + " | ".join(value.ljust(width) for value, width in zip(row, widths)) + " |"

    return "\n".join([line(cells[0]), line(["-" * w for w in widths])] + [line(r) for r in cells[1:]])


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def markdown(result: dict) -> str:
    held, cross, orc = result["held_out_test"], result["cross_fitted"], result["oracle"]
    blind_rows = []
    for name, label in (
        ("mean_norm", "Mean shape, normalised (pass@1)"),
        ("median_norm", "Median shape, normalised (pass@1)"),
        ("mean_mm", "Mean shape, mm from centre (pass@1)"),
        ("median_mm", "Median shape, mm from centre (pass@1)"),
    ):
        r = held[name]
        blind_rows.append([label, "held out", r["n"], pct(r["pass@1"]), "", r["mean_within@1"], r["max_within"]])
    for name, label in (("kmeans_norm", "5 k-means shapes, normalised"), ("kmeans_mm", "5 k-means shapes, mm")):
        r = held[name]
        row = [label, "held out", r["n"], pct(r["pass@1"]), pct(r["pass@5"]), r["mean_within@1"], r["max_within"]]
        blind_rows.append(row)
    for scope in ("test", "all"):
        r = cross[scope]["best_of_14"]
        row = ["Best of the 14 filter shapes", f"cross-fitted, {scope}", r["n"], pct(r["pass@1"]), ""]
        blind_rows.append(row + [r["mean_within@1"], r["max_within"]])
    for scope in ("test", "all"):
        r = orc[scope]["rates"]
        row = ["Two-point oracle (true C2-CEN, C7-BR)", f"cross-fitted, {scope}", r["n"], pct(r["pass@1"]), ""]
        blind_rows.append(row + [r["mean_within@1"], r["max_within"]])
    header = ["Policy", "Shapes from", "Tasks", "Pass@1", "Pass@5", "Mean within", "Max within"]
    sweep_rows = [[k, pct(orc["test"]["at_least"][k]), pct(orc["all"]["at_least"][k])] for k in orc["all"]["at_least"]]
    keypoint_rows = [
        [f"`{n}`", pct(a), pct(b)]
        for n, a, b in zip(NAMES, result["per_keypoint"]["held_out_mean_mm"], result["per_keypoint"]["oracle_all"])
    ]
    return f"""All rates use the environment's scorer; a task passes only with all 23 keypoints within tolerance.

{table(header, blind_rows)}

The two-point oracle is given two true keypoints, so it is not blind. Share of tasks where it reaches at least k of
23 (k below 23 would be a more lenient config, not shipped):

{table(["k", "Oracle, test", "Oracle, all"], sweep_rows)}

Per-keypoint hit rate (within tolerance) of the held-out mean shape in mm (test split) and of the oracle (all tasks):

{table(["Keypoint", "Blind mean shape", "Two-point oracle"], keypoint_rows)}

{repeat_text(result.get("repeat_annotations"))}
"""


def repeat_text(r: dict | None) -> str:
    if r is None:
        return "Repeat annotations: not computed (run with `--work-dir`)."
    return f"""Repeat annotations, the closest thing to a human reference: CSXA holds {r["pairs"]} pairs of ids that show the
same radiograph, each annotated on its own. With the second image registered onto the first ({r["registered"]} pairs
register; the others are re-captured at another zoom), the second annotation passes the strict rule against the first in
{pct(r["pass_strict"])} of pairs and reaches at least 21 of 23 in {pct(r["at_least_21"])}; the median mean distance is
{r["median_mean_error_mm"]:.2f} mm. Both annotations probably come from the same team, so this is an upper bound for an
independent expert. CSXA publishes no inter-observer error, so the 3 mm tolerance (about 16% of the vertebral body
depth) is a design choice."""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--work-dir", help="The build's work directory, for the repeat-annotation reference.")
    parser.add_argument("--json", required=True)
    parser.add_argument("--markdown", required=True)
    args = parser.parse_args()
    dataset = Path(args.dataset).expanduser()
    report = json.loads((dataset / "build_report.json").read_text())
    data = load(dataset)
    everything = [r for split in SPLITS for r in data[split]]
    held, per_keypoint_blind = held_out(data)
    result = {
        "tasks": {split: len(data[split]) for split in SPLITS} | {"all": len(everything)},
        "held_out_test": held,
        "cross_fitted": {"test": cross_fitted(data["test"], report), "all": cross_fitted(everything, report)},
        "oracle": {},
        "per_keypoint": {"held_out_mean_mm": per_keypoint_blind},
    }
    for scope, rows in (("test", data["test"]), ("all", everything)):
        rates_, per_keypoint, at_least = oracle(rows, report)
        result["oracle"][scope] = {"rates": rates_, "at_least": at_least}
        if scope == "all":
            result["per_keypoint"]["oracle_all"] = per_keypoint
    if args.work_dir:
        result["repeat_annotations"] = repeat_annotations(Path(args.work_dir).expanduser(), report)
    Path(args.json).write_text(json.dumps(result, indent=1) + "\n")
    Path(args.markdown).write_text(markdown(result))
    print(json.dumps({"held_out": {k: v["pass@1"] for k, v in held.items()}, "oracle": result["oracle"]}, indent=None))
    return 0


if __name__ == "__main__":
    sys.exit(main())
