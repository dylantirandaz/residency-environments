# aariz-cephalometry scripts

Support code for the `aariz-cephalometry` environment that is not part of the installable package.

| Script         | What it does                                                                                   |
| -------------- | ---------------------------------------------------------------------------------------------- |
| `baselines.py` | Recomputes every baseline of the environment README and the dataset card from a built dataset. |
| `report.py`    | Summarizes `eval` runs: pass rate and pass@k with 95% intervals clustered by patient.          |

```bash
uv run scripts/aariz-cephalometry/baselines.py --dataset ~/aariz-build/dataset \
    --json baselines.json --markdown baselines.md
uv run scripts/aariz-cephalometry/report.py outputs/<run-dir> [--base outputs/<base-run-dir>]
```

`baselines.py` needs only the dataset (the cross-fitted rows also read its `build_report.json`). It scores every policy with the environment's rule, at 22 or more landmarks within tolerance (`tasks`) and at all 29 (`strict`), on the test split and on the whole dataset:

- Blind shapes, held out: per device group, the mean shape (pass@1) and 5 k-means shapes (pass@5) of the train and validation keys, applied to the test split. They play no part in building the dataset.
- Blind shapes, cross-fitted: the fold shapes the build's guessable-case filter used, each applied to its own held-out fold. The build dropped every case they pass at 22, so their `tasks` rate is 0 by construction; the rate before the filter comes from the build's counts.
- Translation-only atlas: each test image, reduced 8 times, is phase-correlated with every train and validation image of its device group; the keys of the best match, or the median over the 5 or 15 best, shifted by the measured offset, are the guess. A cheap pixel script with no learning, to show what plain image matching reaches.
- Shape prior on the true S and N: the median shape of the other folds placed on the case's own sella and nasion with a similarity transform. Not a blind policy; it shows how far an average face is from each case.
- Human reference: the junior and the senior file against the key, and the junior file against the senior file, overall and per landmark.

No model is involved: every number is the pass rate of a fixed policy, a fixed script or a human file. Rerunning it on the build of 21 November 2026 gave byte-identical `baselines.json` and `baselines.md`.

`report.py` reads the `traces.jsonl` of each run directory. It prints the run as a whole and split by where the pixel size comes from (`pixel_size_source`: the Aariz device table, or the device-level correction from anatomy). A row gives the tasks, patients and rollouts, the pass rate under the run's config with a 95% interval, the share of rollouts with all 29 landmarks within tolerance (the `strict` rule, whatever config ran), the median landmarks within tolerance, the median mean error in mm, the share of replies that parsed and the errored rollouts. With several rollouts per task it adds the share of mixed tasks and a pass@k table (Chen et al., 2021). The intervals treat patients (`case_id`) as the sampled units; every patient has one task. A rollout that hit the provider's image cap counts as failed. With `--base` it compares each run with a base run task by task.
