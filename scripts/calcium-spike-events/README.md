# calcium-spike-events scripts

Tools to measure the baselines and to score the calcium-spike-events evaluation. How the dataset is built: [`generators/calcium-spike-events`](../../generators/calcium-spike-events).

| Script         | What it does                                                                                                                                                                                                                                                                                                                                                                                                      |
| -------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `baselines.py` | Recomputes every baseline in the dataset card and the environment README: four blind policies at pass@1 and pass@5 (on the SNR-gated pool before the guess filter and on the kept tasks), three cheap scripts tuned on train animals (it stops if one disagrees with its flag column) and a per-window oracle threshold, each judged by the environment's scorer, with 95% intervals from a bootstrap over cells. |
| `report.py`    | Pass rates of an eval run (pass@1, pass@k) with 95% intervals clustered by cell, as a whole, by event count and by the `cheap_solved` flag; `--base` compares two runs task by task.                                                                                                                                                                                                                              |

Both run with plain `uv run`, which installs their pinned dependencies. `baselines.py` needs a build's work directory, not only the published dataset: the pool before the guess filter is rebuilt from `<work-dir>/stage` with the builder's own functions.

```bash
uv run scripts/calcium-spike-events/baselines.py --work-dir ~/calcium-spike-events --json baselines.json --markdown baselines.md
uv run scripts/calcium-spike-events/report.py outputs/<run-dir> [--base outputs/<other-run-dir>]
```

Task sandboxes run the midog-mitosis image ([`scripts/midog-mitosis/sandbox/Dockerfile`](../midog-mitosis/sandbox/Dockerfile)); this environment has no image of its own.
