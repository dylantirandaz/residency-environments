# covid-lesion-box scripts

Support scripts for the `covid-lesion-box` environment. They are not part of the installable package. How the dataset is built: [`generators/covid-lesion-box`](../../generators/covid-lesion-box).

| Script         | What it does                                                                                                                                                                                                                                                                                                                                            |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `report.py`    | Pass rates of eval runs (pass@1, pass@k) with 95% intervals clustered by patient, split by whether a cheap detector boxes the task at top-5; `--base` compares two runs task by task.                                                                                                                                                                   |
| `baselines.py` | Recomputes every baseline of the dataset card from a built dataset: held-out fixed boxes, lung boxes, the four cheap detectors that define `hard` (and the best single setting of the `sweep` detector) re-run on the task images, and one held-out detector that played no part in building `hard`, with 95% intervals from a bootstrap over patients. |

```bash
uv run scripts/covid-lesion-box/report.py outputs/<run-dir> [--base outputs/<other-run-dir>]
uv run scripts/covid-lesion-box/baselines.py --dataset ~/covid-lesion-box/dataset \
    --json ~/covid-lesion-box/baselines.json --markdown ~/covid-lesion-box/baselines.md
```

`report.py` needs only the run directory (it reads `traces.jsonl`). One patient gives up to 11 tasks, so its intervals treat patients (`case_id`) as the sampled units. The JSON of `baselines.py` feeds the baseline table of the dataset card (`build_dataset.py --card-only --baselines`). Every baseline is a fixed prior or a script scored with the environment's rule (IoU with the key box of at least 0.5); no language model has been run on these tasks. The model relay for Pi is midog-mitosis's [`jpeg_proxy.py`](../midog-mitosis/jpeg_proxy.py).
