# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "datasets==5.2.0",
#     "h5py==3.16.0",
#     "numpy==2.5.5",
#     "pyarrow==26.0.1",
#     "remfile==0.1.13",
#     "scipy==1.18.1",
# ]
# ///
"""Recompute every baseline of the ``calcium-spike-events`` README and dataset card from a built dataset.

Blind policies, which never read the trace (each learns only from other animals' windows, as in the build's filter):

- even spacing at the median event count (pass@5: the median count minus 2 to plus 2);
- an event at every grating onset in the window (told the stimulus schedule, which the agent never sees);
- grating onsets plus the median latency from onset to event (pass@5: latency percentiles 10, 30, 50, 70, 90);
- the element-wise median train of windows with the same event count (told the count; pass@5: percentiles).

Cheap scripts on the task file, tuned on train animals: a dF/F threshold with refractory merging, a threshold on its
first derivative and a matched filter with a kernel learned on train cells. Each must agree with its flag column. As
an upper reference for simple thresholds, the per-window oracle picks, for each window, any threshold (and boxcar and
lag) on the grid that gives the exact list, using the key.

Every answer is judged by the environment's scorer. Rates are on the test split and on the whole dataset; blind rates
are also given on the SNR-gated pool before the guess filter, which is recomputed from the build's stage
(``<work-dir>/stage``) with the builder's own functions. Intervals are 95% bootstraps over cells.

    uv run scripts/calcium-spike-events/baselines.py --work-dir ~/calcium-spike-events \\
        --json baselines.json --markdown baselines.md
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("train", "validation", "test")
BOOTSTRAP = 2000
SEED = 20261119


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


SCORING = load("calcium_scoring", ROOT / "environments/calcium-spike-events/calcium_spike_events/scoring.py")
BUILD = load("calcium_build", ROOT / "generators/calcium-spike-events/build_dataset.py")


def scored(guess, key) -> bool:
    return SCORING.score_events("Answer: " + json.dumps([float(x) for x in guess]), list(key)).reward == 1.0


def rate(hits: list[bool], cells: list[str]) -> dict:
    """Pass rate with a 95% bootstrap interval over cells."""
    hits_a = np.array(hits, float)
    if not len(hits_a):
        return {"n": 0, "rate": None, "low": None, "high": None}
    by_cell = defaultdict(list)
    for h, c in zip(hits_a, cells):
        by_cell[c].append(h)
    groups = list(by_cell.values())
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(BOOTSTRAP):
        pick = rng.integers(0, len(groups), len(groups))
        total = sum(len(groups[i]) for i in pick)
        draws.append(sum(sum(groups[i]) for i in pick) / total)
    return {
        "n": len(hits_a),
        "passed": int(hits_a.sum()),
        "rate": float(hits_a.mean()),
        "low": float(np.percentile(draws, 2.5)),
        "high": float(np.percentile(draws, 97.5)),
    }


def read_rows(dataset: Path) -> dict[str, list[dict]]:
    out = {}
    for split in SPLITS:
        out[split] = [
            r for f in sorted((dataset / "tasks").glob(f"{split}-*.parquet")) for r in pq.read_table(f).to_pylist()
        ]
    return out


def pool_windows(work: Path, report: dict) -> list[dict]:
    """The SNR-gated pool before the guess filter, rebuilt from the stage with the builder's functions."""
    assets = BUILD.limited(BUILD.load_assets(work), report["limit"])
    windows, _, snr = BUILD.candidate_windows(BUILD.load_stage(work, assets))
    gated = [w for w in windows if (snr[w["cell"]]["snr"] or -np.inf) >= report["snr_gate"]]
    BUILD.blind_results(gated)
    return gated


def blind_table(pool: list[dict], rows: dict[str, list[dict]], split_of: dict[str, str]) -> dict:
    """Blind pass@1 and pass@5 on the pool (all animals and test animals) and on the kept tasks, by the scorer."""
    by_animal = defaultdict(list)
    for w in pool:
        by_animal[w["animal"]].append(w)
    results = defaultdict(lambda: defaultdict(list))
    kept = {r["source_id"] for split in SPLITS for r in rows[split]}
    for animal, own in by_animal.items():
        prior = BUILD.priors([w for w in pool if w["animal"] != animal])
        for w in own:
            source = f"{w['cell']}/movie{w['movie']}/window{w['window']}"
            for name, guesses in BUILD.blind_guesses(w, prior).items():
                hits = [scored(g, w["events"]) for g in guesses]
                p1 = bool(hits[BUILD.PASS1_INDEX]) if len(hits) == len(BUILD.QUANTILES) else any(hits)
                record = (p1, any(hits), w["cell"])
                results[name]["pool"].append(record)
                if split_of.get(w["animal"]) == "test":
                    results[name]["pool_test"].append(record)
                if source in kept:
                    results[name]["tasks"].append(record)
                    if split_of[w["animal"]] == "test":
                        results[name]["test"].append(record)
    table = {}
    for name, scopes in results.items():
        table[name] = {
            scope: {
                "pass1": rate([r[0] for r in recs], [r[2] for r in recs]),
                "pass5": rate([r[1] for r in recs], [r[2] for r in recs]),
            }
            for scope, recs in scopes.items()
        }
    return table


def script_inputs(row: dict) -> dict:
    table = np.loadtxt(io.BytesIO(row["task_file"]), delimiter=",", skiprows=1)
    t = table[:, 0]
    return {
        "t": t,
        "z": BUILD.script_trace(t, table[:, 1], table[:, 2]),
        "frame_s": float(np.median(np.diff(t))),
        "events": np.array(row["events_s"]),
    }


def script_table(rows: dict[str, list[dict]], report: dict) -> dict:
    """Tuned scripts (checked against the flags) and the per-window oracle over the whole grid."""
    kernel = np.array(report["kernel"])
    table = {}
    oracle_hits = defaultdict(list)
    for split in SPLITS:
        for row in rows[split]:
            w = script_inputs(row)
            for script in BUILD.SCRIPTS:
                params = report["scripts"][script]
                frames = BUILD.detections(script, w["z"], w["frame_s"], params["smooth"], params["threshold"], kernel)
                hit = scored(BUILD.script_times(w["t"], frames, params["lag"]), row["events_s"])
                if hit != row[f"{script}_solved"]:
                    raise SystemExit(f"{row['task_id']}: {script} disagrees with its flag column")
                table.setdefault(script, defaultdict(list))[split].append((hit, row["case_id"]))
                smooths = (1,) if script == "matched_filter" else BUILD.SCRIPT_SMOOTH
                found = False
                for smooth in smooths:
                    for threshold in BUILD.SCRIPT_THRESHOLDS:
                        frames = BUILD.detections(script, w["z"], w["frame_s"], smooth, threshold, kernel)
                        if any(
                            BUILD.passes(BUILD.script_times(w["t"], frames, lag), w["events"])
                            for lag in BUILD.SCRIPT_LAGS
                        ):
                            found = True
                            break
                    if found:
                        break
                oracle_hits[(script, split)].append((found, row["case_id"]))
    out = {}
    for script in BUILD.SCRIPTS:
        out[script] = {"params": report["scripts"][script]}
        for scope, splits in (("test", ("test",)), ("all", SPLITS)):
            recs = [r for s in splits for r in table[script][s]]
            out[script][scope] = rate([r[0] for r in recs], [r[1] for r in recs])
            orecs = [r for s in splits for r in oracle_hits[(script, s)]]
            out[script][f"oracle_{scope}"] = rate([r[0] for r in orecs], [r[1] for r in orecs])
    for scope, splits in (("test", ("test",)), ("all", SPLITS)):
        members = [r for s in splits for r in rows[s]]
        out.setdefault("any_script", {})[scope] = rate(
            [r["cheap_solved"] for r in members], [r["case_id"] for r in members]
        )
        union = [any(oracle_hits[(sc, s)][i][0] for sc in BUILD.SCRIPTS) for s in splits for i in range(len(rows[s]))]
        out["any_script"][f"oracle_{scope}"] = rate(union, [r["case_id"] for s in splits for r in rows[s]])
    return out


def pct(x: dict) -> str:
    if x["rate"] is None:
        return "n/a"
    return f"{100 * x['rate']:.1f}% ({x['passed']}/{x['n']}; {100 * x['low']:.1f} to {100 * x['high']:.1f})"


def markdown(result: dict) -> str:
    blind_rows = []
    for name, scopes in result["blind"].items():
        picks = (("pool", "pass1"), ("pool", "pass5"), ("pool_test", "pass5"), ("test", "pass5"))
        blind_rows.append(
            [f"blind: {name.replace('_', ' ')}", *(pct(scopes[s][k]) if s in scopes else "n/a" for s, k in picks)]
        )
    script_rows = []
    for name in (*BUILD.SCRIPTS, "any_script"):
        s = result["scripts"][name]
        script_rows.append([name.replace("_", " "), *(pct(s[k]) for k in ("test", "all", "oracle_test", "oracle_all"))])
    blind = BUILD.markdown_table(
        ["Policy", "Gated pool pass@1", "Gated pool pass@5", "Pool, test animals pass@5", "Test tasks pass@5"],
        blind_rows,
    )
    scripts = BUILD.markdown_table(
        ["Script (tuned on train)", "Test", "All splits", "Per-window oracle, test", "Per-window oracle, all"],
        script_rows,
    )
    return f"{blind}\n\n{scripts}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="~/calcium-spike-events")
    parser.add_argument("--dataset", help="Dataset directory (default <work-dir>/dataset).")
    parser.add_argument("--json", required=True)
    parser.add_argument("--markdown", required=True)
    args = parser.parse_args()
    work = Path(args.work_dir).expanduser()
    dataset = Path(args.dataset).expanduser() if args.dataset else work / "dataset"
    report = json.loads((dataset / "build_report.json").read_text())
    rows = read_rows(dataset)
    split_of = {a: s for s, members in report["split_membership"].items() for a in members}
    result = {
        "tasks": {s: len(rows[s]) for s in SPLITS},
        "blind": blind_table(pool_windows(work, report), rows, split_of),
        "scripts": script_table(rows, report),
    }
    result["markdown"] = markdown(result)
    Path(args.json).write_text(json.dumps(result, indent=1, sort_keys=True))
    Path(args.markdown).write_text(result["markdown"])
    print(markdown(result))


if __name__ == "__main__":
    main()
