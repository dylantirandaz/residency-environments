# patchseq-spike-times scripts

Tools to measure the baselines and to score the patchseq-spike-times evaluation. How the dataset is built: [`generators/patchseq-spike-times`](../../generators/patchseq-spike-times).

| Script         | What it does                                                                                                                                                                                                                                                                                                      |
| -------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `baselines.py` | Recomputes every baseline in the environment README and the dataset card: blind and template guesses, a pixel solver on the JPEG (it stops if it disagrees with the `pixel_solved` column) and Gaussian reading error, each scored by the environment's scorer, with 95% intervals from a bootstrap over neurons. |
| `report.py`    | Pass rates of an eval run (pass@1, pass@k) with 95% intervals clustered by neuron, as a whole and by spike count; `--base` compares two runs task by task.                                                                                                                                                        |

Both run with plain `uv run`, which installs their pinned dependencies. `baselines.py` needs a build's work directory, not only the published dataset: its population statistics come from every key candidate in `<work-dir>/stage`, as in the build's guess filter.

```bash
uv run scripts/patchseq-spike-times/baselines.py --work-dir ~/patchseq-spike-times --json baselines.json --markdown baselines.md
uv run scripts/patchseq-spike-times/report.py outputs/<run-dir> [--base outputs/<other-run-dir>]
```

Task sandboxes run the midog-mitosis image ([`scripts/midog-mitosis/sandbox/Dockerfile`](../midog-mitosis/sandbox/Dockerfile)); this environment has no image of its own.
