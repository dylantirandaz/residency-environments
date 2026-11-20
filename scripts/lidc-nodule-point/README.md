# lidc-nodule-point scripts

Support code for the `lidc-nodule-point` environment that is not part of the installable package.

| Script         | What it does                                                                                   |
| -------------- | ---------------------------------------------------------------------------------------------- |
| `baselines.py` | Recomputes every baseline of the environment README and the dataset card from a built dataset. |
| `report.py`    | Summarizes `eval` runs: pass rate and pass@k with 95% intervals clustered by nodule.           |

```bash
uv run scripts/lidc-nodule-point/baselines.py --dataset ~/lidc-build/dataset \
    --json baselines.json --markdown baselines.md
uv run scripts/lidc-nodule-point/report.py outputs/<run-dir> [--base outputs/<base-run-dir>]
```

`baselines.py` needs only the dataset. The lung mask and the detectors run on the stored task images with the code in `generators/lidc-nodule-point/detectors.py`, the same code that set the dataset's detector columns, and the script exits non-zero if a stored detector rank differs from its recomputation. It reports the test split and the whole dataset of both configs:

- Blind policies: a uniform point, the image centre, the lung-mask centre, the best fixed point and the best five fixed points learned on other patients (training and validation patients for the test split, five patient folds for the whole dataset), and one or five uniform points inside the lung mask. Uniform and in-lung rates are exact expectations.
- Script policies: each detector family's top-1 and top-5, the union of the eight families that define the `hard` config, and `round_free`, a family kept out of that filter.

No model is involved: every number is the pass rate of a fixed policy or a script.

`report.py` reads the `traces.jsonl` of each run directory. It prints the run as a whole and split by whether a cheap detector finds the nodule at top-5 (`det_top5_hit`; the `hard` config holds only the tasks none finds). A row gives the tasks, nodules and rollouts, the pass rate with a 95% interval, the best fixed point chosen on those same tasks (an upper bound for an answer that ignores the image), the median distance from the answer to the key, the share of replies that parsed and the errored rollouts. With several rollouts per task it adds the share of mixed tasks and a pass@k table (Chen et al., 2021). The intervals treat nodules (`case_id`) as the sampled units, because train tasks can show one nodule on several slices. A rollout that hit the provider's image cap counts as failed. With `--base` it compares each run with a base run task by task.
