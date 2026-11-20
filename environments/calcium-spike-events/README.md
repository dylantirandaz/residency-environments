# Calcium Spike Events

An agent reads a 30 s fluorescence trace of one neuron and must list the time of every spike event in it. The traces come from two-photon calcium imaging of layer 2/3 neurons in mouse primary visual cortex, recorded while an electrode on the same neuron (a loose-seal cell-attached recording) registered every action potential. The data are [DANDI 000168](https://dandiarchive.org/dandiset/000168) from the GENIE project at HHMI Janelia, made for the jGCaMP8 paper of [Zhang et al. 2023](https://doi.org/10.1038/s41586-023-05828-9).

Each task is one CSV file, `trace.csv`, with 3,604 to 3,660 rows (120.2 or 122.0 frames per second, depending on the movie) and three columns: `time_s` (seconds from the window's first frame), `f` (raw fluorescence of the neuron's region of interest) and `neuropil` (fluorescence of the surrounding neuropil). The file is under 100 kB. The neuron expresses jGCaMP8f, 8m or 8s; the prompt does not say which. An event is a spike or a burst: a spike less than 100 ms after the previous spike belongs to the same event, and the event's time is its first spike. A window holds 2 to 30 events (median 7). The agent ends its reply with `Answer: [t1, t2, ...]`, the event times in seconds on the `time_s` axis, in any order. The reward is 1 if the listed times and the key events pair one-to-one within 50 ms, with none missing and none extra; otherwise 0. The agent is not told how many events there are.

The key is the cell-attached electrical recording of the imaged neuron, not a human label.

Every task has the same prompt:

> The file trace.csv holds a 30 s two-photon calcium imaging recording of one neuron in layer 2/3 of mouse visual cortex that expresses a GCaMP-family indicator, at about 120 frames per second. Its columns are time_s (seconds from the start of the recording), f (raw fluorescence of the neuron's region of interest) and neuropil (fluorescence of the surrounding neuropil). List the onset time of every spike event: spikes closer than 100 ms to the previous spike belong to the same event, and an event's time is its first spike.
>
> End your reply with a line of the form "Answer: [t1, t2, ...]" giving the event times in seconds on the time_s axis.

A second text part follows it: "The trace is saved as trace.csv in the working directory. Python 3 has Pillow and NumPy installed. The sandbox has no network." The prompt has no image.

## Data

The dataset `tirandazdylan/calcium-spike-events` (CC BY 4.0) is not on the Hugging Face Hub yet, so `DATASET_REVISION` in [`taskset.py`](calcium_spike_events/taskset.py) is `None`. Set it to the release commit after the upload. Until then, build the dataset with [`generators/calcium-spike-events`](../../generators/calcium-spike-events) and pass the build's `dataset` directory with `--env.taskset.dataset <work-dir>/dataset`.

| Config  | Split      | Tasks | Cells | Animals | Tasks by indicator                       |
| ------- | ---------- | ----: | ----: | ------: | ---------------------------------------- |
| `tasks` | train      | 1,064 |    52 |      13 | jGCaMP8f 80, jGCaMP8m 544, jGCaMP8s 440  |
| `tasks` | validation |   169 |     9 |       2 | jGCaMP8m 56, jGCaMP8s 113                |
| `tasks` | test       |   291 |    19 |       4 | jGCaMP8f 82, jGCaMP8m 125, jGCaMP8s 84   |
| `tasks` | all        | 1,524 |    80 |      19 | jGCaMP8f 162, jGCaMP8m 725, jGCaMP8s 637 |

The benchmark is the 291 test tasks (`-n 291`, the `num_examples` in `pyproject.toml`). `tasks` is the only config. There is no `hard` config. Each row carries the cheap-script flags instead (`threshold_solved`, `derivative_solved`, `matched_filter_solved` and their union `cheap_solved`; see [Baselines](#baselines)); 59 of the 291 test tasks have `cheap_solved` true.

Splits are by animal and seeded: the animals are put in an order that interleaves the indicators, 20% go to test, 10% to validation and the rest to train, so no animal and no cell is in two splits. Several windows come from one cell: a cell has 1 to 12 movies of about 160 s, and each movie gives up to five non-overlapping windows.

- **Source.** The 170 NWB files (one cell each, 30 animals) of the DANDI 000168 draft, read on 19 November 2026. The dandiset has no published version and no DOI, so the build pins the SHA-256 of the draft's asset listing and checks every S3 ETag. The files are 0.9 to 23 GB because they hold the raw movies, so they were never downloaded whole: the build read only the spike times, the trial table and, per movie, the frame timestamps, the ROI and neuropil traces of the ROI flagged `recorded_with_ephys` and the raw 50 kHz electrophysiology, by HTTP range requests.
- **Key.** The authors' spike times (`analysis/responses/ap_time`) from the cell-attached recording, grouped into events (a spike less than 100 ms after the previous one joins its event), with each event's first spike as its time. Every window's key was audited against the raw recording: band-passed at 300 to 5,000 Hz, strong peaks the authors did not annotate were added and weak annotated spikes were removed, and the window was kept only if the key still passed the scorer both ways.
- **Window rules.** 30 s windows, non-overlapping, placed greedily on a 0.5 s grid of start times from 1 s after a movie's first frame. A window is kept only if the electrophysiology covers it and the second before it, the traces have no NaN and no 3 identical consecutive values, it holds 2 to 30 events, no spike lies in the second before it (so no event is half visible at the start) and no event starts within 0.1 s of either edge.
- **SNR gate.** A cell's SNR is the peak of its mean response to isolated spikes (no other spike within 0.5 s), in units of the noise SD of the neuropil-corrected trace. Cells at SNR 3 or more are kept; the rule was to fall back to 2 if 3 left fewer than 300 windows, and it left 1,525. At SNR 2 the pool would be 1,921 windows from 108 cells, at 4 it would be 1,053 from 52. No jGCaMP7f or XCaMP-Gf cell reaches SNR 3, so every task is jGCaMP8f, 8m or 8s. Each row records `cell_snr` and `indicator`.
- **Guessable windows are dropped.** Using only other animals' windows, a window is dropped if any of these passes it at 50 ms, with one guess or with any of five: even spacing at the median event count; an event at every grating onset (the visual stimulus is a drifting grating, 2 s on every 4 s; its schedule is not in the file or the prompt); the grating onsets plus the learned latency; the median event train of windows with the same count. They dropped 1 window.

| Step                                                      | Windows |
| --------------------------------------------------------- | ------: |
| windows placed that pass every window rule and the audit  |   2,493 |
| dropped: cell below SNR 3 or with under 5 isolated spikes |     968 |
| gated pool                                                |   1,525 |
| dropped: passed by a blind guess                          |       1 |
| tasks                                                     |   1,524 |

For reference, plain tiling of every movie into 30 s windows gives 3,475 tiles; the event-count rule removes 1,017 of them, a spike in the guard second 618, the key audit 123, an event at an edge 93, and 1,624 pass. The dataset card and `build_report.json` carry the full counts, every cell's SNR, the pinned inputs and the animals of every split.

The dataset is 104.8 MB of parquet (train 73.3 MB, validation 11.7 MB, test 19.8 MB). The task files inside it total 142.9 MB of CSV (train 99.8 MB, validation 15.8 MB, test 27.3 MB; 1 MB = 10^6 bytes).

How the dataset is built and checked: [`generators/calcium-spike-events`](../../generators/calcium-spike-events).

## Run

The environment gives the agent no tools. A coding harness, an agent program such as Pi, Claude Code or Codex, plays each task with its own tools. Every attempt runs in a fresh Prime Intellect sandbox, an isolated container holding only the prompt and `trace.csv` (with Python, Pillow and NumPy). It uses the midog-mitosis sandbox image and network policy: the answers never enter the sandbox, and it cannot reach the internet except the model's API (DNS lookups still resolve; midog-mitosis measured this with its egress probe, and it was not repeated here). You need `verifiers>=0.3.1` (the framework this environment runs on; its CLI is `eval`, `vf-eval` in newer versions) and a `PRIME_API_KEY`. The model does not need to read images.

```bash
uv pip install -e ./environments/calcium-spike-events
# until the dataset is on the Hub, add --env.taskset.dataset <build dir> to each eval
# quick check: 1 task, 2 attempts
uv run --no-sync eval @ configs/calcium-spike-events/pi.toml -m anthropic/claude-opus-5.5 --sampling.reasoning-effort high -n 1 -r 2
# full evaluation: the 291 test tasks, five attempts each (1,455 attempts)
uv run --no-sync eval @ configs/calcium-spike-events/pi.toml -m anthropic/claude-opus-5.5 --sampling.reasoning-effort high -n 291 -r 5
uv run scripts/calcium-spike-events/report.py outputs/<run-dir>   # pass rates with intervals clustered by cell
```

[`pi.toml`](../../configs/calcium-spike-events/pi.toml) gives each attempt an 8 GB sandbox and reruns it, up to twice, if the infrastructure fails. It sends requests to the provider directly, without the image relay that midog-mitosis needs, because the task has no image; the config says when to add the relay. [`claude_code.toml`](../../configs/calcium-spike-events/claude_code.toml) and [`codex.toml`](../../configs/calcium-spike-events/codex.toml) run Claude and OpenAI models in their own harnesses. Recorded but not rewarded: `events/answered` (the reply parsed), `events/n_predicted` (times listed), `events/n_key` (events in the key), and `events/f1`, `events/precision` and `events/recall` of a one-to-one matching within 50 ms. Taskset options (`--env.taskset.*`): `dataset`, `revision`, `split`. Don't evaluate a model trained on this release's test animals.

## Scoring

[`scoring.py`](calcium_spike_events/scoring.py) holds pure functions with no verifiers import.

- The answer is the text after the last non-empty `Answer:` that starts a line (`Final answer:` also counts; `*`, `_` and backticks are ignored). All of it must be one JSON list of finite numbers. Prose after the list, anything that is not a list, `NaN` and booleans score 0. `[]` is a valid answer, and it is always wrong, since every window has at least 2 events.
- The reward is 1 if the largest one-to-one matching of listed times to key events, each pair within 50 ms (plus 10⁻⁶ s for floating-point rounding), covers every listed time and every key event. The order of the list is free.
- Why 50 ms: the fluorescence of these indicators reaches half its single-spike peak close to the spike. Measured on the mean isolated-spike response of each of the 80 cells with tasks, the half-rise lag is a median of -1.8 ms from the spike (5th to 95th percentile -4.1 to 0.1 ms), against a frame period of about 8.2 ms. This also confirms that the spike times and the frame timestamps share a clock. An onset read from the trace therefore lands within one or two frames, well inside 50 ms. Key events are at least 100 ms apart by construction, twice the window, so the matching is unambiguous.
- The dataset's `answer` column gives the key to 3 decimals, and that answer scores 1.

## Baselines

No model has been run on these tasks. The tables give the pass rates of fixed policies and scripts, each scored by the environment's scorer, from [`baselines.py`](../../scripts/calcium-spike-events/baselines.py). Intervals are 95% bootstrap intervals over cells. The blind policies learn only from other animals' windows. The gated pool is the 1,525 windows before the guess filter.

| Policy                         | Gated pool pass@1         | Gated pool pass@5         | Pool, test animals pass@5 | Test tasks pass@5        |
| ------------------------------ | ------------------------- | ------------------------- | ------------------------- | ------------------------ |
| blind: even median count       | 0.0% (0/1525; 0.0 to 0.0) | 0.0% (0/1525; 0.0 to 0.0) | 0.0% (0/291; 0.0 to 0.0)  | 0.0% (0/291; 0.0 to 0.0) |
| blind: stimulus onsets         | 0.0% (0/1525; 0.0 to 0.0) | 0.0% (0/1525; 0.0 to 0.0) | 0.0% (0/291; 0.0 to 0.0)  | 0.0% (0/291; 0.0 to 0.0) |
| blind: onsets plus latency     | 0.0% (0/1525; 0.0 to 0.0) | 0.0% (0/1525; 0.0 to 0.0) | 0.0% (0/291; 0.0 to 0.0)  | 0.0% (0/291; 0.0 to 0.0) |
| blind: median train same count | 0.0% (0/1525; 0.0 to 0.0) | 0.1% (1/1525; 0.0 to 0.2) | 0.0% (0/291; 0.0 to 0.0)  | 0.0% (0/291; 0.0 to 0.0) |

| Script (tuned on train) | Test                         | All splits                     | Per-window oracle, test       | Per-window oracle, all         |
| ----------------------- | ---------------------------- | ------------------------------ | ----------------------------- | ------------------------------ |
| threshold               | 6.5% (19/291; 3.4 to 10.3)   | 13.1% (199/1524; 9.4 to 17.4)  | 29.6% (86/291; 19.8 to 41.2)  | 38.6% (588/1524; 32.1 to 45.6) |
| derivative              | 15.5% (45/291; 6.1 to 28.8)  | 24.5% (373/1524; 18.6 to 30.8) | 25.8% (75/291; 11.6 to 44.6)  | 40.2% (613/1524; 32.6 to 48.2) |
| matched filter          | 1.7% (5/291; 0.6 to 3.2)     | 5.6% (86/1524; 3.8 to 7.8)     | 11.3% (33/291; 4.0 to 21.5)   | 16.8% (256/1524; 12.7 to 21.6) |
| any script              | 20.3% (59/291; 10.1 to 33.2) | 31.8% (485/1524; 25.0 to 39.1) | 39.5% (115/291; 24.4 to 57.7) | 52.0% (793/1524; 44.1 to 59.9) |

- No blind policy passes a kept task, at one guess or at five. The build dropped the one window that a blind policy passed.
- The three scripts read `trace.csv` as an agent would. Each computes dF/F from `f - 0.7 * neuropil` over a running 10th-percentile baseline, divides it by its noise SD and marks events: where the smoothed trace rises through a threshold (threshold), where its first difference peaks above one (derivative), or where a template of the mean single-spike response matches (matched filter). Threshold, smoothing and onset offset were tuned on the train animals. Together they pass 20.3% of the test tasks; these tasks stay in `tasks` with `cheap_solved` set.
- The per-window oracle picks each script's best setting for every window using the key. It is an upper reference for simple thresholds, not a policy: 39.5% of the test tasks.

## Limitations

- The key is the cell-attached recording, which detects spikes far better than imaging does. Some kept windows may hold events the fluorescence does not show: in renders of test tasks, some single spikes of jGCaMP8f cells near the SNR gate rise barely above the noise; the SNR gate and the 50 ms window are the only fairness measures, and no one has measured how many tasks a careful human could solve.
- The task is not script-proof: cheap scripts tuned on train animals pass 20.3% of the test tasks and 31.8% of all tasks, and a per-window oracle threshold reaches 39.5% of test tasks. Report results on `cheap_solved` false and true separately, as `report.py` does.
- Several tasks come from one cell (1,524 tasks from 80 cells of 19 animals), so the tasks are not independent. Report intervals clustered by cell, as `report.py` does. The test split holds only 4 animals and 19 cells, so its intervals are wide.
- The tasks cover three of the five indicators in the dandiset (jGCaMP8f, 8m, 8s) and 19 of its 30 animals: no jGCaMP7f or XCaMP-Gf cell passes the SNR gate. The indicators differ in speed and brightness, and the prompt does not name the indicator.
- The visual stimulus drives the cells. Its schedule is not in the file or the prompt, and the windows that blind stimulus policies pass were dropped, but some jGCaMP8m and 8s cells show neuropil modulation locked to the 4 s grating cycle, so a model could still pick up the rhythm from the trace.
- The dandiset is a draft without a DOI; the build pins its asset listing by SHA-256 and refuses a changed draft.
- The sandbox has NumPy and Pillow but not SciPy.
- No model has been run on these tasks, so how hard they are for a model is not known.
- The dataset is not on the Hub yet, and `DATASET_REVISION` is unset.

## Citation

Code [Apache-2.0](LICENSE); data CC BY 4.0, derived from [DANDI 000168](https://dandiarchive.org/dandiset/000168), which has no DOI. Cite Zhang, Y., Rózsa, M., Liang, Y. et al., *Fast and sensitive GCaMP calcium indicators for imaging neural populations*, Nature 615, 884-891 (2023), [10.1038/s41586-023-05828-9](https://doi.org/10.1038/s41586-023-05828-9), and the dandiset by its URL. The NWB files also name the preprint, [10.1101/2021.11.08.467793](https://doi.org/10.1101/2021.11.08.467793), and a Janelia data record, [10.25378/janelia.13148243](https://doi.org/10.25378/janelia.13148243).
