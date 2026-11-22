# ied-eeg-events scripts

Tools to measure the baselines and to score the ied-eeg-events evaluation. How the dataset is built: [`generators/ied-eeg-events`](../../generators/ied-eeg-events).

| Script         | What it does                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `baselines.py` | Recomputes every baseline in the dataset card and the environment README under both rules (`tasks`: F1 >= 0.8; `strict`: every mark paired and at most max(1, floor(k / 4)) unpaired times): seven blind policies at pass@1 and pass@5, three cheap detectors on each task's `eeg.npy` with the threshold tuned on train (it stops if one disagrees with its flag column) and a per-task oracle threshold, each judged by the environment's scorer, with 95% intervals from a bootstrap over patients. |
| `report.py`    | Pass rates of an eval run (pass@1, pass@k) with 95% intervals clustered by patient, as a whole, by discharge count and by the cheap-detector flag of the run's rule; it also gives the pass rate under the other rule, which the metrics record. `--base` compares two runs task by task.                                                                                                                                                                                                              |

Both run with plain `uv run`, which installs their pinned dependencies. `baselines.py` needs a build's work directory, not only the published dataset: it imports the builder's detector code from [`generators/ied-eeg-events/build_dataset.py`](../../generators/ied-eeg-events/build_dataset.py) and reads `build_report.json`.

```bash
uv run scripts/ied-eeg-events/baselines.py --work-dir ~/ied-eeg-events --json baselines.json --markdown baselines.md
uv run scripts/ied-eeg-events/report.py outputs/<run-dir> [--base outputs/<other-run-dir>]
```

`report.py` reports one rule per run directory. A `tasks` run and a `strict` run (`--env.taskset.config strict`) are separate runs, and a directory whose traces mix the two is refused.

Task sandboxes run the midog-mitosis image ([`scripts/midog-mitosis/sandbox/Dockerfile`](../midog-mitosis/sandbox/Dockerfile)); this environment has no image of its own. The Pi config sends requests through the midog-mitosis image relay ([`scripts/midog-mitosis/jpeg_proxy.py`](../midog-mitosis/jpeg_proxy.py)).
