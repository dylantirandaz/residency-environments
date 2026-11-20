# Patch-seq Spike Times

An agent looks at a plot of one electrical recording from a neuron and must list the time of every action potential (spike) in it. The recordings are whole-cell current-clamp sweeps from neurons of the mouse motor cortex, made for the Patch-seq study of [Scala et al. 2021](https://doi.org/10.1038/s41586-020-2907-3) and published as [DANDI 000008](https://doi.org/10.48324/dandi.000008/0.211014.0809).

Each task is one 1440 × 560 px grayscale image of one 900 ms sweep: the membrane potential from -100 to +70 mV over time, at 1.5 px per ms with ticks labelled every 100 ms, and below it the injected current step with its amplitude (for example `+280 pA`). The sweep holds 3 to 30 spikes (median 12). The agent ends its reply with `Answer: [t1, t2, ...]`, the peak time of every spike in ms on the plot's time axis, in any order. The reward is 1 if the list has as many times as the sweep has spikes and, after sorting both, every time is within 3 ms of its spike; otherwise 0. The agent is not told how many spikes there are.

Every task has the same prompt:

> This plot shows one whole-cell current-clamp recording from a mouse motor cortex neuron: membrane potential (mV) over time (ms), with the injected current step below. List the time of the peak of every action potential, in ms on the time axis.
>
> End your reply with a line of the form "Answer: [t1, t2, ...]".

A second text part follows it: "The image is also saved as image.jpg in the working directory. Python 3 has Pillow and NumPy installed. The sandbox has no network."

## Data

The dataset `tirandazdylan/patchseq-spike-times` (CC BY 4.0) is not on the Hugging Face Hub yet, so `DATASET_REVISION` in [`taskset.py`](patchseq_spike_times/taskset.py) is `None`. Set it to the release commit after the upload. Until then, build the dataset with [`generators/patchseq-spike-times`](../../generators/patchseq-spike-times) and pass the build's `dataset` directory with `--env.taskset.dataset <work-dir>/dataset`.

| Config  | Split      | Tasks | Neurons | Mice |
| ------- | ---------- | ----: | ------: | ---: |
| `tasks` | train      | 4,843 |     841 |  184 |
| `tasks` | validation |   723 |     125 |   26 |
| `tasks` | test       | 1,267 |     231 |   52 |
| `tasks` | all        | 6,833 |   1,197 |  262 |

The benchmark is the 1,267 test tasks (`-n 1267`, the `num_examples` in `pyproject.toml`). `tasks` is the only config. There is no `hard` config: a short pixel script solves every task, so no subset is left that cheap scripts fail. Each row still carries the flag: the `pixel_solved` column is true when that script (the pixel solver in [Baselines](#baselines)) passes the task, which holds for all 6,833 rows.

Splits are by mouse and seeded: 20% of the mice with a task go to test, 10% to validation and the rest to train, so no mouse and no neuron is in two splits. A neuron gives several tasks: one for each of its sweeps (current steps) that passes the rules below.

- **Source.** All 1,328 NWB files of DANDI 000008 version 0.211014.0809 (2017: 15, 2018: 516, 2019: 788, 2020: 9), each checked against its SHA-256 from the DANDI API. The 7 files that the authors' [metadata table](https://github.com/berenslab/mini-atlas) excludes are left out, and so are 5 files that repeat another file's recording under a different cell id. Every sweep is sampled at 25 kHz with the current step at 100 to 700 ms. The plot shows the 900 ms that both the voltage and the stimulus series cover.
- **Key.** No human labelled the spikes. Three detectors set the key and must agree: upward 0 mV crossings, dV/dt rising through 20 mV/ms, and `scipy.signal.find_peaks` (peak at least -10 mV, prominence at least 40 mV). The key is the time of each `find_peaks` peak. A sweep is kept only if the injected current is positive, the three detectors find the same 3 to 30 spikes, every peak lies within 1.5 ms of its 0 mV crossing and of its dV/dt peak, spikes are at least 10 ms apart and all inside the current step, no unkeyed peak of -35 mV or higher with a prominence of 15 mV or more exists, and the trace leaves the plotted -100 to +70 mV range for at most 0.5 ms at a stretch.
- **Guessable sweeps are dropped.** Using only other mice's recordings, a sweep is dropped if any of these passes it at 3 ms: even spacing over the step, told the true count; a periodic train, told the count and the first and last spike; any real train with the same count, as recorded or aligned and scaled on the first and last spike; a learned-anchor oracle that reads five spikes exactly and fills in the rest from the mean adaptation profile (trains of six or more spikes); blind median trains at the shown current.
- **No repeats.** A sweep whose train the scorer would accept for an earlier kept sweep of the same neuron is dropped.

| Step                                                      |  Sweeps |
| --------------------------------------------------------- | ------: |
| sweeps read from the 1,321 files the authors kept         | 102,530 |
| dropped: injected current not positive                    |  12,740 |
| dropped: detectors disagree on the count                  |  42,554 |
| dropped: count outside 3 to 30                            |  32,295 |
| dropped: detectors disagree on timing by more than 1.5 ms |     125 |
| dropped: interval under 10 ms                             |   4,626 |
| dropped: spike outside the current step                   |     395 |
| dropped: unkeyed peak between -35 and -10 mV              |     213 |
| dropped: sweep of a copied file                           |      24 |
| key candidates                                            |   9,558 |
| dropped: unkeyed peak at or above -10 mV                  |      59 |
| candidates the image can show                             |   9,499 |
| dropped: passed by a guess at 3 ms                        |   2,662 |
| dropped: repeat of an earlier train of the same neuron    |       4 |
| tasks                                                     |   6,833 |

Of the 2,662 guessable sweeps, real trains passed 2,226 (1,958 of them passed by no other policy), the learned-anchor oracle 673 (429), the periodic train 30 (6), even spacing 1 and the blind median train 1. Tasks by recording year: 2017: 131, 2018: 2,941, 2019: 3,680, 2020: 81. The dataset card and `build_report.json` carry the full counts, the pinned inputs and the mice of every split. How the dataset is built and checked: [`generators/patchseq-spike-times`](../../generators/patchseq-spike-times).

## Run

The environment gives the agent no tools. A coding harness, an agent program such as Pi, Claude Code or Codex, plays each task with its own tools. Every attempt runs in a fresh Prime Intellect sandbox, an isolated container holding only the prompt and `image.jpg` (with Python, Pillow and NumPy). It uses the midog-mitosis sandbox image and network policy: the answers never enter the sandbox, and it cannot reach the internet except the model's API (DNS lookups still resolve; midog-mitosis measured this with its egress probe, and it was not repeated here). You need a model that reads images, `verifiers>=0.3.1` (the framework this environment runs on; its CLI is `eval`, `vf-eval` in newer versions) and a `PRIME_API_KEY`.

```bash
uv pip install -e ./environments/patchseq-spike-times
# until the dataset is on the Hub, add --env.taskset.dataset <build dir> to each eval
# quick check: 1 task, 2 attempts
uv run --no-sync eval @ configs/patchseq-spike-times/pi.toml -m anthropic/claude-opus-5.5 --sampling.reasoning-effort high -n 1 -r 2
# full evaluation: the 1,267 test tasks, five attempts each (6,335 attempts)
uv run --no-sync eval @ configs/patchseq-spike-times/pi.toml -m anthropic/claude-opus-5.5 --sampling.reasoning-effort high -n 1267 -r 5
uv run scripts/patchseq-spike-times/report.py outputs/<run-dir>   # pass rates with intervals clustered by neuron
```

[`pi.toml`](../../configs/patchseq-spike-times/pi.toml) gives each attempt an 8 GB sandbox and reruns it, up to twice, if the infrastructure fails. It sends requests to the provider directly, without the image relay that midog-mitosis needs, because a task image is 66 KB at most; the config says when to add the relay. [`claude_code.toml`](../../configs/patchseq-spike-times/claude_code.toml) and [`codex.toml`](../../configs/patchseq-spike-times/codex.toml) run Claude and OpenAI models in their own harnesses. Recorded but not rewarded: `spikes/answered` (the reply parsed), `spikes/count_match`, `spikes/n_predicted` (times listed), `spikes/n_key` (spikes in the key), `spikes/max_abs_error_ms` (only when the count matches) and `spikes/f1` (one-to-one matching within 3 ms). Taskset options (`--env.taskset.*`): `dataset`, `revision`, `split`. Don't evaluate a model trained on this release's test mice.

## Scoring

[`scoring.py`](patchseq_spike_times/scoring.py) holds pure functions with no verifiers import.

- The answer is the text after the last non-empty `Answer:` that starts a line (`Final answer:` also counts; `*`, `_` and backticks are ignored). All of it must be one JSON list of finite numbers. Prose after the list, anything that is not a list, `NaN` and booleans score 0.
- The reward is 1 if the list has exactly as many times as the key and, after sorting both, every pair differs by at most 3 ms (plus 10⁻⁶ ms for floating-point rounding). The order of the list is free.
- Why 3 ms: in kept sweeps the three detectors agree within 1.5 ms and spikes are at least 10 ms apart, more than twice the window, so pairing in sorted order is unambiguous. 3 ms is 4.5 px at 1.5 px per ms. Wider windows let templates pass: real trains of other mice, aligned on the first and last spike, pass 42.1% of the test tasks at 5 ms and 83.3% at 10 ms.
- Key times are sample indices divided by 25 samples per ms, so they are multiples of 0.04 ms. The dataset's `answer` column gives them to 2 decimals, and that answer scores 1.

## Baselines

No model has been run on these tasks. The table gives the pass rates of fixed policies and scripts, each scored by the environment's scorer, from [`baselines.py`](../../scripts/patchseq-spike-times/baselines.py). Intervals are 95% bootstrap intervals over neurons. The guess policies use only other mice's trains.

| policy                                                                | test (1267 tasks)    | all (6833 tasks)     | candidates before the guess filter (9499) |
| --------------------------------------------------------------------- | -------------------- | -------------------- | ----------------------------------------- |
| blind median train, evenly spread (pass@1)                            | 0.0% (0.0-0.0)       | 0.0% (0.0-0.0)       | 0.0% (0.0-0.0)                            |
| blind median train, element-wise (pass@1)                             | 0.0% (0.0-0.0)       | 0.0% (0.0-0.0)       | 0.0% (0.0-0.0)                            |
| blind median trains of the 5 most common counts (pass@5)              | 0.0% (0.0-0.0)       | 0.0% (0.0-0.0)       | 0.0% (0.0-0.0)                            |
| told the count, centred even spacing                                  | 0.0% (0.0-0.0)       | 0.0% (0.0-0.0)       | 0.0% (0.0-0.0)                            |
| told the count, even spacing in n+1 parts                             | 0.0% (0.0-0.0)       | 0.0% (0.0-0.0)       | 0.0% (0.0-0.0)                            |
| told count, first and last: periodic train                            | 0.0% (0.0-0.0)       | 0.0% (0.0-0.0)       | 0.3% (0.2-0.4)                            |
| real trains of other mice, as is, 3 ms (unlimited)                    | 0.0% (0.0-0.0)       | 0.0% (0.0-0.0)       | 1.5% (1.2-2.0)                            |
| real trains aligned on first and last, 3 ms (unlimited)               | 0.0% (0.0-0.0)       | 0.0% (0.0-0.0)       | 23.3% (21.5-25.0)                         |
| real trains of other mice, as is, 5 ms (unlimited)                    | 8.1% (6.3-10.2)      | 8.5% (7.6-9.4)       | 12.9% (11.8-14.1)                         |
| real trains aligned on first and last, 5 ms (unlimited)               | 42.1% (37.8-46.5)    | 43.8% (41.7-45.7)    | 58.3% (56.3-60.3)                         |
| real trains of other mice, as is, 10 ms (unlimited)                   | 59.1% (54.3-63.7)    | 61.3% (59.1-63.3)    | 64.1% (62.2-66.0)                         |
| real trains aligned on first and last, 10 ms (unlimited)              | 83.3% (79.8-86.6)    | 82.9% (81.3-84.5)    | 87.4% (86.0-88.6)                         |
| learned-anchor oracle (6+ spikes)                                     | 0.0% (0.0-0.0)       | 0.0% (0.0-0.0)       | 7.1% (6.2-8.0)                            |
| learned-anchor oracle read literally (3-5 spikes pass by reading all) | 6.2% (4.8-7.7)       | 6.6% (5.8-7.5)       | 24.3% (22.1-26.6)                         |
| pixel solver on the JPEG                                              | 100.0% (100.0-100.0) | 100.0% (100.0-100.0) | n/a                                       |
| Gaussian reading error, SD 1 ms (pass@1)                              | 96.4% (96.2-96.6)    | 96.4% (96.3-96.5)    | n/a                                       |
| Gaussian reading error, SD 1 ms (pass@5)                              | 100.0% (100.0-100.0) | 100.0% (100.0-100.0) | n/a                                       |
| Gaussian reading error, SD 2 ms (pass@1)                              | 20.3% (18.8-21.9)    | 19.8% (19.1-20.5)    | n/a                                       |
| Gaussian reading error, SD 2 ms (pass@5)                              | 58.4% (54.9-61.6)    | 57.4% (56.0-58.8)    | n/a                                       |
| Gaussian reading error, SD 3 ms (pass@1)                              | 3.0% (2.6-3.4)       | 3.0% (2.8-3.2)       | n/a                                       |
| Gaussian reading error, SD 3 ms (pass@5)                              | 12.3% (10.9-13.9)    | 12.1% (11.4-12.8)    | n/a                                       |
| Gaussian reading error, SD 5 ms (pass@1)                              | 0.2% (0.2-0.3)       | 0.3% (0.2-0.3)       | n/a                                       |
| Gaussian reading error, SD 5 ms (pass@5)                              | 1.2% (1.0-1.4)       | 1.2% (1.1-1.4)       | n/a                                       |

- Every blind or template guess passes 0.0% of the tasks at 3 ms. That holds by construction: the build dropped every sweep that any of these policies passed. The last column shows how often they passed before that filter, up to 23.3%.
- A short script that reads the pixels of the JPEG passes 100% of the tasks.
- A reader whose every spike time carries independent Gaussian error passes 96.4% of the test tasks at an SD of 1 ms, 20.3% at 2 ms and 3.0% at 3 ms. A model that reads the plot by eye needs an error near 1 ms per spike.
- The learned-anchor row read literally counts every train of 3 to 5 spikes as passed, because reading five spikes reads such a train whole: 78 test tasks (6.2%) and 450 of all tasks. On such a train the oracle reads the whole key, so it is the solution, not a guess, and these tasks stay, in line with using every case that passes the rules. Dropping them would leave 6,383 tasks (1,189 test).

## Limitations

- An algorithm sets the key; no human labelled the spikes. The kept sweeps are a cleaner subset of the recordings (9,558 key candidates among 102,530 sweeps), not a sample of typical ones.
- The task tests reading a plot and detecting events, not neurobiology. The RNA data of the Patch-seq study plays no part.
- A short pixel script solves every task, so an agent that writes one in the sandbox can saturate the benchmark. A score near 100% shows that the agent scripted the image, not that it read the plot by eye. Every image has the same layout and scale (0 ms at x = 70 px, 1.5 px per ms; 0 mV at y = 168 px, 2.2 px per mV), so a script calibrated on one image reads all of them.
- Several tasks come from one neuron, so the tasks are not independent. Report intervals clustered by neuron, as `report.py` does.
- The sandbox has NumPy and Pillow but not SciPy.
- The authors' exclusion table is pinned by SHA-256, not by commit, because GitHub's commit pages could not be reached during the build.
- No model has been run on these tasks, so how hard they are for a model is not known.
- The dataset is not on the Hub yet, and `DATASET_REVISION` is unset.

## Citation

Code [Apache-2.0](LICENSE); data CC BY 4.0, derived from DANDI 000008. Cite Scala et al., *Phenotypic variation of transcriptomic cell types in mouse motor cortex*, Nature 598, 144-150 (2021), [10.1038/s41586-020-2907-3](https://doi.org/10.1038/s41586-020-2907-3), and the dandiset, [10.48324/dandi.000008/0.211014.0809](https://doi.org/10.48324/dandi.000008/0.211014.0809).
