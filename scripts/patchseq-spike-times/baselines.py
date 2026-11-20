# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy==2.5.5",
#     "pillow==13.0.0",
#     "pyarrow==26.0.1",
#     "scipy==1.18.1",
# ]
# ///
"""Recompute every baseline of the ``patchseq-spike-times`` README and dataset card from a built dataset.

Policies that never read the spikes off the image, each judged by the environment's scorer:

- blind median train at the shown current (pass@1: the median count of other mice's trains at that current evenly
  spread over the step, or the element-wise median train of that count; pass@5: the element-wise median trains of the
  five most common counts);
- told the count, evenly spaced over the step; told the count and the first and last spike, a periodic train;
- every real train of another mouse with the same count, as is (blind) or aligned and scaled on the first and last
  spike, at 3, 5 and 10 ms;
- the learned-anchor oracle: five spikes read exactly, the rest filled from other mice's mean adaptation profile.

Policies that read the image: a pixel solver on the JPEG (topmost dark pixel per column, then peak picking), and a
reader whose every spike time carries Gaussian error with SD 1, 2, 3 or 5 ms. Population statistics come from every
key candidate of other mice in the build's stage (``<work-dir>/stage``), as in the build's guess filter.

    uv run scripts/patchseq-spike-times/baselines.py --work-dir ~/patchseq-spike-times \\
        --json baselines.json --markdown baselines.md

Rates are on the test split and on the whole dataset (and, for the guess policies, on every candidate before the guess
filter), with 95% intervals from a bootstrap over neurons.
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from scipy.signal import find_peaks

SPLITS = ("train", "validation", "test")
SIGMAS = (1.0, 2.0, 3.0, 5.0)
DRAWS = 200
BOOTSTRAP = 2000
SEED = 20261119
DARK = 128


def load_scoring():
    path = Path(__file__).resolve().parents[2] / "environments/patchseq-spike-times/patchseq_spike_times/scoring.py"
    spec = importlib.util.spec_from_file_location("patchseq_scoring", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["patchseq_scoring"] = module
    spec.loader.exec_module(module)
    return module


SCORING = load_scoring()


def passes(guess, key: list[float]) -> bool:
    return SCORING.score_spikes("Answer: " + json.dumps([float(x) for x in guess]), key).reward == 1.0


def any_within(guesses: np.ndarray, key: np.ndarray, window: float) -> bool:
    """Whether any row of ``guesses`` (sorted trains with the key's count) pairs with the key within ``window``; the
    scorer's rule with another window."""
    return bool(len(guesses)) and bool((np.abs(guesses - key).max(axis=1) <= window + SCORING.ROUNDING_MS).any())


# --------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------
def load_population(work: Path, root: Path) -> list[dict]:
    """Every key candidate of the files the authors did not exclude and that copy no other file, as the build staged it."""
    lines = (work / "source" / "m1_patchseq_meta_data.csv").read_text(encoding="utf-8").splitlines()
    header = lines[0].split("\t")
    table = [dict(zip(header, line.split("\t"))) for line in lines[1:] if line]
    excluded = {row["Cell"] for row in table if row["Exclusion reasons"].strip()}
    excluded |= set(json.loads((root / "build_report.json").read_text())["copied_recordings"])
    population = []
    for path in sorted((work / "stage" / "files").glob("*.json")):
        entry = json.loads(path.read_text())
        if entry["cell_id"] in excluded:
            continue
        for sweep in entry["sweeps"]:
            if sweep["reason"] != "candidate":
                continue
            per_ms = sweep["rate_hz"] / 1000
            population.append(
                {
                    "cell_id": entry["cell_id"],
                    "mouse": entry["mouse"],
                    "sweep_name": sweep["name"],
                    "t": np.array(sweep["peaks"]) / per_ms,
                    "current_pa": int(sweep["current_pa"]),
                    "onset_ms": sweep["onset"] / per_ms,
                    "offset_ms": sweep["offset"] / per_ms,
                    "showable": not sweep["high_bumps"] and sweep["outside_range_ms"] <= 0.5,
                }
            )
    return population


def load_tasks(root: Path) -> dict[str, list[dict]]:
    out = {}
    for split in SPLITS:
        out[split] = [
            r for f in sorted((root / "tasks").glob(f"{split}-*.parquet")) for r in pq.read_table(f).to_pylist()
        ]
    return out


# --------------------------------------------------------------------------------------
# Guess policies (other mice only)
# --------------------------------------------------------------------------------------
class Library:
    """The population grouped for the policies: trains by count, by current, and resampled adaptation profiles."""

    def __init__(self, population: list[dict]):
        self.population = population
        self.mice = np.array([p["mouse"] for p in population])
        self.by_count: dict[int, np.ndarray] = {}
        for n in sorted({len(p["t"]) for p in population}):
            self.by_count[n] = np.flatnonzero([len(p["t"]) == n for p in population])
        self.trains = {n: np.stack([population[j]["t"] for j in idx]) for n, idx in self.by_count.items()}
        self.by_current: dict[int, list[int]] = defaultdict(list)
        for j, p in enumerate(population):
            self.by_current[p["current_pa"]].append(j)
        self.profiles: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def others(self, n: int, mouse: str) -> np.ndarray:
        idx = self.by_count.get(n, np.array([], dtype=int))
        return self.trains[n][self.mice[idx] != mouse] if len(idx) else np.empty((0, n))

    def profile_pool(self, n: int, mouse: str) -> np.ndarray:
        if n not in self.profiles:
            near = [p for p in self.population if abs(len(p["t"]) - n) <= 1]
            units = [(p["t"] - p["t"][0]) / (p["t"][-1] - p["t"][0]) for p in near]
            grid = np.linspace(0, 1, n)
            stretched = np.stack([np.interp(grid, np.linspace(0, 1, len(u)), u) for u in units])
            self.profiles[n] = (stretched, np.array([p["mouse"] for p in near]))
        stretched, owners = self.profiles[n]
        return stretched[owners != mouse]

    def at_current(self, task: dict) -> list[dict]:
        for current in sorted(self.by_current, key=lambda x: (abs(x - task["current_pa"]), x)):
            pool = [
                self.population[j] for j in self.by_current[current] if self.population[j]["mouse"] != task["mouse"]
            ]
            if pool:
                return pool
        return []


def blind_guesses(task: dict, library: Library) -> dict[str, list[np.ndarray]]:
    """The blind median-train guesses at the shown current, best first."""
    pool = library.at_current(task)
    counts = [len(p["t"]) for p in pool]
    median = math.floor(float(np.median(counts)) + 0.5)
    frequency = Counter(counts)
    ranked = sorted(frequency, key=lambda k: (-frequency[k], abs(k - median), k))[:5]
    on, off = task["onset_ms"], task["offset_ms"]
    even = on + (off - on) * (np.arange(median) + 0.5) / median

    def median_train(k: int) -> np.ndarray:
        return np.median(np.stack([p["t"] for p in pool if len(p["t"]) == k]), axis=0)

    elementwise = median_train(median) if median in frequency else even
    return {"even": [even], "elementwise": [elementwise], "top5": [median_train(k) for k in ranked]}


def anchor_guess(t: np.ndarray, profile: np.ndarray) -> np.ndarray:
    n = len(t)
    anchors = sorted({0, 1, n // 2, n - 2, n - 1})
    guess = t.copy()
    for lo, hi in zip(anchors[:-1], anchors[1:]):
        guess[lo + 1 : hi] = t[lo] + (profile[lo + 1 : hi] - profile[lo]) / (profile[hi] - profile[lo]) * (
            t[hi] - t[lo]
        )
    return guess


def guess_outcomes(task: dict, library: Library) -> dict[str, float]:
    """1.0 / 0.0 per guess policy for one task (key ``t``, step, current, mouse)."""
    t, n, mouse = task["t"], len(task["t"]), task["mouse"]
    key = [float(x) for x in t]
    on, off = task["onset_ms"], task["offset_ms"]
    blind = blind_guesses(task, library)
    out = {
        "blind median train, evenly spread (pass@1)": passes(blind["even"][0], key),
        "blind median train, element-wise (pass@1)": passes(blind["elementwise"][0], key),
        "blind median trains of the 5 most common counts (pass@5)": any(passes(g, key) for g in blind["top5"]),
        "told the count, centred even spacing": passes(on + (off - on) * (np.arange(n) + 0.5) / n, key),
        "told the count, even spacing in n+1 parts": passes(on + (off - on) * np.arange(1, n + 1) / (n + 1), key),
        "told count, first and last: periodic train": passes(np.linspace(t[0], t[-1], n), key),
    }
    others = library.others(n, mouse)
    span = t[-1] - t[0]
    aligned = t[0] + (others - others[:, :1]) / (others[:, -1:] - others[:, :1]) * span if len(others) else others
    for window in (3.0, 5.0, 10.0):
        out[f"real trains of other mice, as is, {window:g} ms (unlimited)"] = any_within(others, t, window)
        out[f"real trains aligned on first and last, {window:g} ms (unlimited)"] = any_within(aligned, t, window)
    pool = library.profile_pool(n, mouse) if n >= 6 else np.empty((0, n))
    out["learned-anchor oracle (6+ spikes)"] = len(pool) >= 3 and passes(anchor_guess(t, pool.mean(axis=0)), key)
    out["learned-anchor oracle read literally (3-5 spikes pass by reading all)"] = (
        n <= 5 or out["learned-anchor oracle (6+ spikes)"]
    )
    return {k: float(v) for k, v in out.items()}


# --------------------------------------------------------------------------------------
# Policies that read the image
# --------------------------------------------------------------------------------------
def pixel_solver(row: dict) -> list[float]:
    """Spike times read off the JPEG: the topmost dark pixel of each plot column gives the voltage, ``find_peaks``
    finds the spikes, and the stored geometry maps columns to ms (a model would read the tick labels instead)."""
    gray = np.asarray(Image.open(io.BytesIO(row["image"]["bytes"])).convert("L"))
    x0, px_ms, y0, px_mv = row["x0_px"], row["px_per_ms"], row["y0_px"], row["px_per_mv"]
    top, bottom = round(y0 - 70 * px_mv), round(y0 + 100 * px_mv)
    columns = np.arange(math.ceil(x0) + 2, math.floor(x0 + px_ms * row["sweep_ms"]))
    dark = gray[top : bottom - 1, columns] < DARK
    rows = np.where(dark.any(axis=0), dark.argmax(axis=0) + top, bottom)
    voltage = (y0 - (rows + 0.5)) / px_mv
    peaks = find_peaks(voltage, height=-10.0, prominence=30.0, distance=max(1, round(2 * px_ms)))[0]
    return [float((columns[k] + 0.5 - x0) / px_ms) for k in peaks]


def reading_error(key: np.ndarray, sigma: float, rng: np.random.Generator) -> float:
    """Share of DRAWS readings with independent Gaussian error of SD ``sigma`` on every spike that the scorer passes
    (its rule, vectorized: the sorted reading pairs with the key within the tolerance)."""
    noisy = np.sort(key[None, :] + rng.normal(0, sigma, size=(DRAWS, len(key))), axis=1)
    limit = SCORING.TOLERANCE_MS + SCORING.ROUNDING_MS
    return float(np.mean(np.abs(noisy - key).max(axis=1) <= limit))


# --------------------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------------------
def summarize(values: list[float], clusters: list[str], rng: np.random.Generator) -> dict:
    """Mean with a 95% bootstrap interval over clusters (neurons)."""
    if not values:
        return {"rate": None, "low": None, "high": None, "n": 0, "neurons": 0}
    names = sorted(set(clusters))
    where = {c: i for i, c in enumerate(names)}
    sums, counts = np.zeros(len(names)), np.zeros(len(names))
    for v, c in zip(values, clusters):
        sums[where[c]] += v
        counts[where[c]] += 1
    draws = rng.integers(0, len(names), size=(BOOTSTRAP, len(names)))
    rates = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return {
        "rate": float(np.mean(values)),
        "low": float(np.quantile(rates, 0.025)),
        "high": float(np.quantile(rates, 0.975)),
        "n": len(values),
        "neurons": len(names),
    }


def percent(s: dict) -> str:
    if s["rate"] is None:
        return "n/a"
    return f"{100 * s['rate']:.1f}% ({100 * s['low']:.1f}-{100 * s['high']:.1f})"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="~/patchseq-spike-times")
    parser.add_argument("--dataset", help="Built dataset (default: <work-dir>/dataset).")
    parser.add_argument("--json", required=True)
    parser.add_argument("--markdown", required=True)
    args = parser.parse_args()
    work = Path(args.work_dir).expanduser()
    root = Path(args.dataset).expanduser() if args.dataset else work / "dataset"
    population = load_population(work, root)
    library = Library(population)
    tasks = load_tasks(root)
    rng = np.random.default_rng(SEED)

    outcomes: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    clusters: dict[str, list[str]] = defaultdict(list)
    for split in SPLITS:
        for row in tasks[split]:
            task = {
                "t": np.array(row["spike_ms"]),
                "mouse": row["group_id"],
                "current_pa": row["current_pa"],
                "onset_ms": row["step_onset_ms"],
                "offset_ms": row["step_offset_ms"],
            }
            result = guess_outcomes(task, library)
            result["pixel solver on the JPEG"] = float(passes(pixel_solver(row), row["spike_ms"]))
            if bool(result["pixel solver on the JPEG"]) != row["pixel_solved"]:
                raise SystemExit(f"{row['task_id']}: the pixel solver disagrees with the pixel_solved column")
            for sigma in SIGMAS:
                p = reading_error(task["t"], sigma, rng)
                result[f"Gaussian reading error, SD {sigma:g} ms (pass@1)"] = p
                result[f"Gaussian reading error, SD {sigma:g} ms (pass@5)"] = 1 - (1 - p) ** 5
            for scope in (split, "all"):
                for name, value in result.items():
                    outcomes[scope][name].append(value)
                clusters[scope].append(row["case_id"])
        print(f"{split}: {len(tasks[split])} tasks scored", flush=True)
    candidates = [p for p in population if p["showable"]]
    for p in candidates:
        for name, value in guess_outcomes(p, library).items():
            outcomes["candidates"][name].append(value)
        clusters["candidates"].append(p["cell_id"])
    print(f"candidates: {len(candidates)} scored", flush=True)

    scopes = ("test", "all", "candidates")
    results = {
        scope: {name: summarize(values, clusters[scope], rng) for name, values in outcomes[scope].items()}
        for scope in scopes
    }
    names = list(outcomes["test"])
    header = [
        "policy",
        f"test ({results['test'][names[0]]['n']} tasks)",
        f"all ({results['all'][names[0]]['n']} tasks)",
        f"candidates before the guess filter ({len(candidates)})",
    ]
    cells = [header] + [
        [
            name,
            percent(results["test"][name]),
            percent(results["all"][name]),
            percent(results["candidates"][name]) if name in results["candidates"] else "n/a",
        ]
        for name in names
    ]
    widths = [max(len(row[k]) for row in cells) for k in range(len(header))]
    lines = ["| " + " | ".join(c.ljust(w) for c, w in zip(row, widths)) + " |" for row in cells]
    lines.insert(1, "| " + " | ".join("-" * w for w in widths) + " |")
    table = "\n".join(lines)
    note = (
        "Pass rates with 95% intervals from a bootstrap over neurons. The guess policies use only other mice's "
        "trains. The last column is every showable candidate sweep before guessable ones were dropped; the guess "
        "filter removed every sweep a 3 ms policy passes, so those rows read 0% in the dataset by construction."
    )
    payload = {
        "dataset": str(root),
        "tasks": {split: len(rows) for split, rows in tasks.items()},
        "population": len(population),
        "results": results,
        "markdown": table + "\n\n" + note,
    }
    Path(args.json).write_text(json.dumps(payload, indent=1))
    Path(args.markdown).write_text("# patchseq-spike-times baselines\n\n" + table + "\n\n" + note + "\n")
    print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
