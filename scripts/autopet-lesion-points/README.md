# autopet-lesion-points scripts

Support code for the `autopet-lesion-points` environment that is not part of the installable package.

| Script         | What it does                                                                                   |
| -------------- | ---------------------------------------------------------------------------------------------- |
| `baselines.py` | Recomputes every baseline of the environment README and the dataset card from a built dataset. |
| `report.py`    | Summarizes `eval` runs: pass rate and pass@k with 95% intervals clustered by study.            |

```bash
uv run scripts/autopet-lesion-points/baselines.py --dataset ~/autopet-build/dataset \
    --json baselines.json --markdown baselines.md
uv run scripts/autopet-lesion-points/report.py outputs/<run-dir> [--base outputs/<base-run-dir>]
```

`baselines.py` needs only the dataset directory. It reports the test split and the whole dataset of both configs:

- Blind policies: the empty answer, and for each number of targets from 1 to 8 the best fixed point set and the five best sets (pass@5), learned on other patients (training and validation patients at the test angle for the test split, five patient folds for the whole dataset). The build already dropped every task that such sets passed, so these rates measure what is left; the table's footnote gives the rate before that filter.
- Detectors: the four families in `generators/autopet-lesion-points/detectors.py` (hottest peaks, peaks outside a physiological-uptake atlas, thresholded regions with size rules, the same with the atlas), each at pass@1 (its best setting) and pass@5 (its five best settings, chosen on the training split), and their union. The atlas and the settings are relearned from the training split, and the script exits non-zero if they or a stored detector flag differ from the build.

No model is involved: every number is the pass rate of a fixed policy or a script.

`report.py` reads the `traces.jsonl` of each run directory. It prints the run as a whole and split by whether a cheap detector solves the task at top-5 (`det_top5_hit`; the `hard` config holds only the tasks none solves). A row gives the tasks, studies and rollouts, the pass rate with a 95% interval, the mean F1 of the answered points against the targets, the mean number of points answered next to the mean number of targets, the share of replies that parsed and the errored rollouts. With several rollouts per task it adds the share of mixed tasks and a pass@k table (Chen et al., 2021). The intervals treat studies (`case_id`) as the sampled units, because train tasks can show one study from several angles. A rollout that hit the provider's image cap counts as failed. With `--base` it compares each run with a base run task by task.
