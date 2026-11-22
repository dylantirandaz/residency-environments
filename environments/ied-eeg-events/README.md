# IED EEG Events

An agent reads 60 s of clinical scalp EEG from a patient evaluated for epilepsy and must list the time of every interictal epileptiform discharge (IED): the spikes and sharp waves between seizures that an EEG reader marks. The recordings and marks are vEpiSet, the IED dataset of [Lin et al. 2025](https://doi.org/10.1038/s41597-025-04572-1) from Peking Union Medical College Hospital (figshare [10.6084/m9.figshare.28069568.v2](https://doi.org/10.6084/m9.figshare.28069568.v2), CC BY 4.0).

Each task is one 60 s window of one patient's long-term video-EEG, given as three files:

- `eeg.npy`: an int16 NumPy array in microvolts, shape (29, 30000), 500 samples per second. Rows 0 to 22 are the 19 10-20 electrodes plus T1, T2, A1 and A2 against the average of C3 and C4; rows 23 to 28 (POL1 to POL6) are two ECG and four deltoid EMG leads in an unknown order. 1.74 MB, above the 1 MB that the build guidelines set for a task file: 60 s of 29 channels at 500 Hz in int16 cannot be smaller (without the six polygraphic rows it would be 1.38 MB; they were kept).
- `channels.txt`: one channel name per line, in row order.
- `overview.png`: a 1980 x 1386 grayscale plot of the whole window in a bipolar montage (19 channels, 1 Hz high-pass, three rows of 20 s), with no marks. 0.19 to 0.26 MB.

A window holds 2 to 15 marked IEDs (median 2). The agent ends its reply with `Answer: [t1, t2, ...]`, the times in seconds from the window start, in any order. The listed times and the key marks are paired one-to-one within 0.2 s. Two pass rules use that pairing, over the same tasks: `tasks` gives reward 1 if the F1 of the pairing is at least 0.8, and `strict` gives reward 1 if every mark is paired and at most max(1, floor(k / 4)) listed times are left unpaired, for k marks (1 for k up to 7, 2 for 8 to 11, 3 for 12 to 15). The prompt states the rule of the configured config. The agent is not told how many IEDs there are.

The key is the set of IEDs the source's experts marked: an expert's clinical marks, reassessed independently by an epilepsy specialist and an EEG technologist, with a third EEG expert deciding disagreements (version 2 of the dataset).

Every task has the same question:

> The working directory holds 60 s of clinical scalp EEG from a patient evaluated for epilepsy (long-term video-EEG, 500 samples per second). eeg.npy is an int16 NumPy array of shape (29, 30000) in microvolts, one row per channel in the order of channels.txt: rows 0 to 22 are the 10-20 electrodes plus T1, T2, A1 and A2, recorded against the average of C3 and C4, and rows 23 to 28 (POL1 to POL6) are two ECG and four deltoid EMG leads in an unknown order. The data were band-pass filtered 0.1 to 70 Hz with a 50 Hz notch, and overview.png plots the whole window in a bipolar montage. List the time of every interictal epileptiform discharge. Each discharge is marked once, at its negative peak; a brief burst of spike-and-wave or polyspike complexes usually carries a single mark rather than one per complex, and no two marks are closer than 0.42 s. The marks include low-amplitude discharges with the same field as larger ones.
>
> End your reply with a line of the form "Answer: [t1, t2, ...]" giving the times in seconds from the start of the window.

Two more text parts follow it. The second states the pass rule of the configured config. Under `tasks`:

> A listed time matches a marked discharge when it lies within 0.2 s of it, and each time and each discharge can be matched only once. The answer passes when the F1 score of the matches is at least 0.8, where F1 is twice the number of matches divided by the number of listed times plus the number of marked discharges.

Under `strict`:

> A listed time matches a marked discharge when it lies within 0.2 s of it, and each time and each discharge can be matched only once. The answer passes when every marked discharge is matched and at most one listed time is left unmatched, or at most a quarter of the number of marked discharges (rounded down) when that is more than one.

The third is the workspace note: "eeg.npy, channels.txt and overview.png are saved in the working directory. Python 3 has Pillow and NumPy installed. The sandbox has no network." The prompt has no image; the agent can open `overview.png` with its harness's tools, and the sandbox has no plotting library other than Pillow.

## Data

The dataset `tirandazdylan/ied-eeg-events` (CC BY 4.0) is not on the Hugging Face Hub yet, so `DATASET_REVISION` in [`taskset.py`](ied_eeg_events/taskset.py) is `None`. Set it to the release commit after the upload. Until then, build the dataset with [`generators/ied-eeg-events`](../../generators/ied-eeg-events) and pass the build's `dataset` directory with `--env.taskset.dataset <work-dir>/dataset`.

The dataset has one config, `tasks`. The taskset option `config` picks the pass rule over those rows: `tasks` (the default and the benchmark) or `strict`. Both rules have the same splits and tasks; only the cheap-detector flags differ.

| Rule     | Split      | Tasks | Patients | IEDs | Tasks with 2 / 3 / 4 / 5 or more IEDs | Cheap detector passes |
| -------- | ---------- | ----: | -------: | ---: | ------------------------------------- | --------------------: |
| `tasks`  | train      |   153 |       28 |  569 | 81 / 22 / 10 / 40                     |                    58 |
| `tasks`  | validation |    20 |        4 |   52 | 14 / 3 / 2 / 1                        |                     4 |
| `tasks`  | test       |    39 |        8 |   94 | 28 / 7 / 3 / 1                        |                     3 |
| `tasks`  | all        |   212 |       40 |  715 | 123 / 32 / 15 / 42                    |                    65 |
| `strict` | train      |   153 |       28 |  569 | 81 / 22 / 10 / 40                     |                    43 |
| `strict` | validation |    20 |        4 |   52 | 14 / 3 / 2 / 1                        |                     2 |
| `strict` | test       |    39 |        8 |   94 | 28 / 7 / 3 / 1                        |                     2 |
| `strict` | all        |   212 |       40 |  715 | 123 / 32 / 15 / 42                    |                    47 |

The benchmark is the 39 test tasks (`-n 39`, the `num_examples` in `pyproject.toml`) under `tasks`. There is no `hard` config: each row carries the cheap-detector flags instead (`amplitude_solved`, `line_length_solved`, `spike_detector_solved` and their union `cheap_solved`, and the same four with `_strict` for the `strict` rule; see [Baselines](#baselines)).

Splits are by patient and seeded: the patients are ordered by window count and cut into blocks of ten, and each shuffled block gives two patients to test and one to validation until the 20% and 10% quotas are met, so no patient is in two splits. Several windows come from one patient (1 to 12 per patient).

- **Source.** The figshare zip (16.9 GB, version 2, pinned by size, MD5 and the SHA-256 of its entry list) holds one MAT file per patient: 20 minutes of continuous EEG from each of 84 patients, Nihon Kohden, 500 Hz, band-passed 0.1 to 70 Hz with a 50 Hz notch by the authors. The build never downloads the zip: it reads the central directory and each MAT file with one HTTP range request and checks every file's CRC-32. Samples are stored as int16 microvolts (rounding error at most 0.5 uV).
- **Key.** Every '!' mark of the source inside the window, in seconds from the window start, to 3 decimals. Periodic or continuous discharges faster than 1 Hz carry no per-discharge marks in the source (only '!start' and '!end'), so windows within 2 s of such a run are dropped.
- **Window rules.** 60 s windows on a 1 s grid, non-overlapping; 2 to 15 marks; no mark within 0.5 s of either edge; marks at least 0.42 s apart, so no listed time can lie within 0.2 s of two marks; the weakest mark at least 40 uV peak-to-peak on its best bipolar channel. The window starts at a seeded uniform position within each run of valid starts, so the mark that made the window valid does not sit at a learnable position.
- **Key-consistency check.** A template from the window's own marks (19 bipolar channels, 1 to 35 Hz, 300 ms) scores every unmarked peak by correlation and amplitude. The window is dropped when an unmarked peak with correlation at least 0.5 scores at or above some mark on both: then an unmarked event looks at least as much like the marked discharges as one of them does. This check removed 4,662 of 11,041 grid starts that pass the other rules. The 0.5 floor relaxes the rule as first written, which counts an unmarked peak of any correlation; the column `key_check_literal` is True for the tasks that also pass that literal rule: 85 of 153 train, 8 of 20 validation and 18 of 39 test tasks (111 of 212). Filter on it to use the literal-rule subset.
- **Guessable windows are dropped.** Using only other patients' windows, a window is dropped if a blind policy passes it under either rule with one guess or with any of five: even spacing at the 50th, 30th, 70th, 10th and 90th percentile count; told the true count, even spacing at five phases; told the true count, five uniform lists; the most frequent mark positions at the five percentile counts; told the true count, the most frequent positions and that list shifted by up to 0.4 s; told the true count, the most frequent positions for the count plus the `strict` allowance of max(1, floor(k / 4)) extra times, with the same shifts. They dropped one window, `DA00103F/0005` (2 marks, at 0.856 and 1.698 s), which the last policy passes under both rules.

| Step                                                    | Windows |
| ------------------------------------------------------- | ------: |
| patients / with at least 2 marks                        | 84 / 50 |
| windows placed under the source rules alone (reference) |     293 |
| windows placed under every rule                         |     213 |
| dropped: over the cap of 15 per patient                 |       0 |
| dropped: passed by a blind guess                        |       1 |
| tasks                                                   |     212 |

Of the 57,704 one-second grid starts, by the first rule each breaks: 7,441 lie near a periodic run, 35,637 have fewer than 2 or more than 15 marks, 1,925 have a mark at an edge, 1,660 have two marks closer than 0.42 s, 0 have a mark under 40 uV, 4,662 fail the key-consistency check, and 6,379 pass. The dataset card and `build_report.json` carry the full counts, the pinned inputs and the patients of every split.

The dataset is 297.2 MB of parquet (train 216.7 MB, validation 26.3 MB, test 54.2 MB). The task files inside it (`eeg.npy` and `overview.png`) total 418.7 MB (1 MB = 10^6 bytes).

How the dataset is built and checked: [`generators/ied-eeg-events`](../../generators/ied-eeg-events).

## Run

The environment gives the agent no tools. A coding harness, an agent program such as Pi, Claude Code or Codex, plays each task with its own tools. Every attempt runs in a fresh Prime Intellect sandbox, an isolated container holding only the prompt and the three files (with Python, Pillow and NumPy). It uses the midog-mitosis sandbox image and network policy: the answers never enter the sandbox, and it cannot reach the internet except the model's API (DNS lookups still resolve; midog-mitosis measured this with its egress probe, and it was not repeated here). You need `verifiers>=0.3.1` (the framework this environment runs on; its CLI is `eval`, `vf-eval` in newer versions) and a `PRIME_API_KEY`. A model that can read images can view `overview.png` and its own plots; one that cannot can still work from `eeg.npy`.

```bash
uv pip install -e ./environments/ied-eeg-events
# until the dataset is on the Hub, add --env.taskset.dataset <build dir> to each eval
uv run scripts/midog-mitosis/jpeg_proxy.py &   # image relay for Pi (see pi.toml)
# quick check: 1 task, 2 attempts
uv run --no-sync eval @ configs/ied-eeg-events/pi.toml -m anthropic/claude-opus-5.5 --sampling.reasoning-effort high -n 1 -r 2 \
  --client.base-url http://127.0.0.1:8899/api/v1
# full evaluation: the 39 test tasks, five attempts each (195 attempts); add --env.taskset.config strict for the strict rule
uv run --no-sync eval @ configs/ied-eeg-events/pi.toml -m anthropic/claude-opus-5.5 --sampling.reasoning-effort high -n 39 -r 5 \
  --client.base-url http://127.0.0.1:8899/api/v1
uv run scripts/ied-eeg-events/report.py outputs/<run-dir>   # pass rates with intervals clustered by patient
```

[`pi.toml`](../../configs/ied-eeg-events/pi.toml) gives each attempt an 8 GB sandbox and reruns it, up to twice, if the infrastructure fails. It sends requests through the midog-mitosis image relay, which re-encodes images as JPEG: the prompt has no image, but Pi resends every image the agent has opened on every turn, and an agent that reads EEG by eye opens `overview.png` and its own plots; the provider rejects requests with more than about 24 MB of images. [`claude_code.toml`](../../configs/ied-eeg-events/claude_code.toml) and [`codex.toml`](../../configs/ied-eeg-events/codex.toml) run Claude and OpenAI models in their own harnesses.

Recorded but not rewarded: `events/answered` (the reply parsed), `events/n_predicted` (times listed), `events/n_key` (marks in the key), `events/f1`, `events/precision` and `events/recall` of the one-to-one pairing within 0.2 s, `events/n_unpaired` (listed times left unpaired), `events/f1_pass` and `events/strict_pass`, whether the answer passes the `tasks` and the `strict` rule, and `events/exact`, whether it is an exact match (every mark paired, nothing else listed; the `strict` rule before 21 November 2026). Both rules are recorded in every run, so one run gives both pass rates; the reward follows the configured rule. Taskset options (`--env.taskset.*`): `dataset`, `revision`, `config` (`tasks` or `strict`), `split`. Don't evaluate a model trained on this release's test patients.

The task data carries the three files (as base64, 2.6 MB), and `traces.jsonl` records it once per task and once per attempt: a full run of 39 tasks with five attempts each writes about 0.6 GB.

## Scoring

[`scoring.py`](ied_eeg_events/scoring.py) holds pure functions with no verifiers import.

- The answer is the text after the last non-empty `Answer:` that starts a line (`Final answer:` also counts; `*`, `_` and backticks are ignored). All of it must be one JSON list of finite numbers. Prose after the list, anything that is not a list, `NaN` and booleans score 0. `[]` is a valid answer, and it is always wrong, since every window has at least 2 marks.
- The listed times and the key marks are paired one-to-one, each pair within 0.2 s (plus 10⁻⁶ s for floating-point rounding), taking the largest such pairing. The order of the list is free.
- `tasks`: reward 1 if F1 = 2 x pairs / (listed + marks) is at least 0.8, tested in integers as 5 x pairs >= 2 x (listed + marks). With 2 marks both must be found and one extra time is allowed; with 5 marks one miss or two extras are allowed. `strict`: reward 1 if pairs = marks and listed - pairs \<= max(1, floor(marks / 4)): no mark may be missed, and 1 (up to 7 marks), 2 (8 to 11) or 3 (12 to 15) extra times are allowed.
- Why 0.2 s: the source marks each discharge at its negative peak at 2 ms resolution, but a spike lasts 20 to 70 ms and a sharp wave 70 to 200 ms, and in reviewed tasks some marks sit at the onset of a complex whose largest bipolar deflection comes about 0.1 s later. Key marks are at least 0.42 s apart by construction, more than twice the window, so the pairing is unambiguous. A wider window would lose that guarantee, although 3 of 36 pilot answer sets missed a mark by 0.21 to 0.29 s on the wrong complex of a burst.
- Why F1 0.8: experts agree only moderately on single IEDs, so the benchmark rule forgives one extra or missed mark in a busy window.
- Why `strict` allows extras: the key is close to exhaustive but not complete. A blinded audit of 12 pilot windows by three reviewers (29 marks, 45 times earlier solvers listed, 24 control times; no reviewer called a control an IED) confirmed 2 unmarked discharges in 2 windows. Corrected for the panel's sensitivity on real marks (it called 48% of them a definite IED), about 0.2 to 0.35 real discharges per window are unmarked, 7 to 14% of the key count. Under an exact match a reader who listed every mark plus the two confirmed discharges failed 2 of the 12 windows; under `strict` that reader passes all 12. A missed mark still fails.
- The dataset's `answer` column gives the key to 3 decimals, and that answer scores 1 under both rules.

## Baselines

No full model evaluation has been run on these tasks (the pilots below are 12 tasks). The table gives the pass rates of fixed policies and scripts, each scored by the environment's scorer, from [`baselines.py`](../../scripts/ied-eeg-events/baselines.py). The blind policies learn only from the train split. Intervals are 95% bootstrap intervals over patients. Detectors make one attempt. Train count quantiles (50/30/70/10/90th): 2, 2, 4, 2, 8.

| Policy                                                  | Rule     |    Test pass@1 |    Test pass@5 |     All pass@1 |     All pass@5 |
| ------------------------------------------------------- | -------- | -------------: | -------------: | -------------: | -------------: |
| spaced at train count quantiles                         | `tasks`  | 0.0% (0.0-0.0) | 0.0% (0.0-0.0) | 0.0% (0.0-0.0) | 0.0% (0.0-0.0) |
| spaced at train count quantiles                         | `strict` | 0.0% (0.0-0.0) | 0.0% (0.0-0.0) | 0.0% (0.0-0.0) | 0.0% (0.0-0.0) |
| spaced, told the count                                  | `tasks`  | 0.0% (0.0-0.0) | 0.0% (0.0-0.0) | 0.0% (0.0-0.0) | 0.0% (0.0-0.0) |
| spaced, told the count                                  | `strict` | 0.0% (0.0-0.0) | 0.0% (0.0-0.0) | 0.0% (0.0-0.0) | 0.0% (0.0-0.0) |
| train position prior at train count quantiles           | `tasks`  | 0.0% (0.0-0.0) | 0.0% (0.0-0.0) | 0.5% (0.0-1.5) | 0.5% (0.0-1.5) |
| train position prior at train count quantiles           | `strict` | 0.0% (0.0-0.0) | 0.0% (0.0-0.0) | 0.0% (0.0-0.0) | 0.0% (0.0-0.0) |
| train position prior, told the count                    | `tasks`  | 0.0% (0.0-0.0) | 0.0% (0.0-0.0) | 0.0% (0.0-0.0) | 0.0% (0.0-0.0) |
| train position prior, told the count                    | `strict` | 0.0% (0.0-0.0) | 0.0% (0.0-0.0) | 0.0% (0.0-0.0) | 0.0% (0.0-0.0) |
| train position prior, told the count plus the allowance | `tasks`  | 0.0% (0.0-0.0) | 0.0% (0.0-0.0) | 0.0% (0.0-0.0) | 0.0% (0.0-0.0) |
| train position prior, told the count plus the allowance | `strict` | 0.0% (0.0-0.0) | 0.0% (0.0-0.0) | 0.0% (0.0-0.0) | 0.0% (0.0-0.0) |
| uniform, told the count                                 | `tasks`  | 0.0% (0.0-0.0) | 0.0% (0.0-0.0) | 0.0% (0.0-0.0) | 0.0% (0.0-0.0) |
| uniform, told the count                                 | `strict` | 0.0% (0.0-0.0) | 0.0% (0.0-0.1) | 0.0% (0.0-0.0) | 0.0% (0.0-0.0) |
| uniform at the train median count                       | `tasks`  | 0.0% (0.0-0.0) | 0.1% (0.0-0.1) | 0.0% (0.0-0.0) | 0.0% (0.0-0.1) |
| uniform at the train median count                       | `strict` | 0.0% (0.0-0.0) | 0.0% (0.0-0.1) | 0.0% (0.0-0.0) | 0.0% (0.0-0.0) |

| Detector (one attempt)                 | Rule     |       Test pass@1 |        All pass@1 |
| -------------------------------------- | -------- | ----------------: | ----------------: |
| amplitude, threshold tuned on train    | `tasks`  |    0.0% (0.0-0.0) |  16.0% (7.4-27.2) |
| amplitude, threshold tuned on train    | `strict` |    0.0% (0.0-0.0) |  11.8% (5.5-19.4) |
| amplitude, per-task oracle threshold   | `tasks`  | 28.2% (13.9-45.2) | 34.0% (23.5-46.1) |
| amplitude, per-task oracle threshold   | `strict` |  20.5% (5.7-35.7) | 26.9% (18.0-37.3) |
| line length, threshold tuned on train  | `tasks`  |   7.7% (0.0-24.3) |  17.0% (9.0-26.3) |
| line length, threshold tuned on train  | `strict` |   5.1% (0.0-16.2) |  11.8% (6.0-19.0) |
| line length, per-task oracle threshold | `tasks`  | 28.2% (11.4-48.0) | 36.8% (24.8-50.3) |
| line length, per-task oracle threshold | `strict` |  25.6% (9.1-40.9) | 29.2% (19.2-40.4) |
| spike detector, tuned on train         | `tasks`  |    0.0% (0.0-0.0) | 18.4% (12.2-25.5) |
| spike detector, tuned on train         | `strict` |    0.0% (0.0-0.0) |  14.2% (8.3-21.3) |
| spike detector, per-task oracle        | `tasks`  |  23.1% (5.3-42.9) | 41.5% (29.7-54.8) |
| spike detector, per-task oracle        | `strict` |  23.1% (5.3-42.9) | 33.0% (22.5-44.9) |
| any tuned detector                     | `tasks`  |   7.7% (0.0-24.3) | 30.7% (20.9-41.8) |
| any tuned detector                     | `strict` |   5.1% (0.0-16.2) | 22.2% (14.3-31.1) |
| any detector, per-task oracle          | `tasks`  | 43.6% (21.3-64.3) | 52.4% (40.3-64.6) |
| any detector, per-task oracle          | `strict` | 38.5% (12.1-60.7) | 42.0% (31.0-54.8) |

- No blind policy passes a test task, at one guess or at five, under either rule. The only blind pass in the whole dataset is one train task (0.5%) for the train position prior at the train count quantiles under `tasks`, which is in-sample. The build's guess filter, which uses only other patients' windows, passed one of the 213 placed windows (`DA00103F/0005`, told the count plus the allowance, at five guesses, under both rules); that window is not in the dataset.
- The three detectors read `eeg.npy` as an agent would: the 19 bipolar channels band-passed 3 to 45 Hz, a per-channel feature divided by its median, the mean of the three largest channels smoothed over 20 ms, and peaks above a threshold at least 0.5 s apart. The features are the absolute amplitude, the line length over 80 ms and the Teager-Kaiser energy. With the threshold tuned on train they pass 7.7% of the test tasks and 30.7% of all tasks under `tasks`, and 5.1% and 22.2% under `strict` (16.0% of all tasks under the earlier exact match); these tasks stay in the dataset with `cheap_solved` and `cheap_solved_strict` set. Their mean F1 on the test split is 0.21 (amplitude), 0.30 (line length) and 0.21 (spike detector).
- The per-task oracle picks each detector's best threshold for every task using the key. It is an upper reference for simple thresholds, not a policy: 43.6% of the test tasks under `tasks`.
- For reference only: in a pilot on 8 windows of 6 patients, with an earlier prompt and an exact-match rule (not these tasks), one Opus model run passed 0 of 8 exactly, with mean F1 0.45; F1 >= 0.8 would have passed 2 of 8.
- Three later pilot runs of an Opus model, one attempt each on the same 12 test tasks (none flagged by a cheap detector; prompts without the pass-rule sentence, the first with an older burst sentence), passed 1, 3 and 0 of 12 under `tasks` and 1, 3 and 0 under `strict` (1, 1 and 0 under the earlier exact match), with mean F1 0.32, 0.44 and 0.38. They are too few to calibrate difficulty, and no full evaluation has been run.

## Limitations

- Experts agree only moderately on single IEDs. The key is one adjudicated reading; the key-consistency check removes windows where an unmarked look-alike scores above a marked discharge, but it cannot find every missing or doubtful mark, and most kept windows still hold unmarked look-alikes (vertex waves, K-complexes, blinks, muscle). The blinded audit of 12 pilot windows (see [Scoring](#scoring)) is the only measure of how readers fare: a reader who lists every mark plus the two discharges the panel confirmed passes all 12 under both rules, but the panel's own majority readings passed 7 of 12 (IED or possible IED) and 4 of 12 (definite IED only) under both rules, and agreement on whether a single key mark is a definite IED was near chance (Fleiss kappa 0.16).
- The source marks a brief spike-and-wave or polyspike burst once, not complex by complex (reviewed test windows `DA00100W/1250`, `DA00103N/0836` and `DA00103A/0397`), and gives periodic runs faster than 1 Hz only a '!start' and an '!end'. Windows where annotators marked complexes 0.42 s apart or closer were dropped by the spacing rule. The prompt states this convention. Some kept windows have marks 0.43 to 0.56 s apart, so a burst marked complex by complex is not ruled out, which is why the prompt says "usually". Which complex of a burst carries the mark is not fixed: an automatic measure over all 715 marks (same-polarity sharp peaks at least half the mark's amplitude, linked by gaps up to 0.4 s) puts it on the first complex in 50% and on the largest in 53% of single-mark bursts, so the prompt does not name a convention.
- The consistency check builds its template from the window's own marks, so windows with discharges of several shapes or fields were dropped more often, and the kept windows lean toward stereotyped foci. 58% of tasks have exactly 2 marks.
- Several tasks come from one patient (212 tasks from 40 patients), so the tasks are not independent. Report intervals clustered by patient, as `report.py` does. The test split holds only 8 patients and 39 tasks, so its intervals are wide, and how hard the test split is depends on which patients landed in it: the tuned detectors pass 7.7% of test tasks but 30.7% of all tasks.
- The task is not script-proof: a per-task oracle threshold on cheap detectors reaches 43.6% of the test tasks, and a trained detector would do better. Report results on `cheap_solved` false and true separately, as `report.py` does.
- Mark positions are close to uniform over the window but not exactly: the first 6 s hold about 16% of the marks. Blind policies built on the most frequent positions pass no test task.
- Which polygraphic row is ECG and which EMG is unknown, and the prompt says so.
- The sandbox has NumPy and Pillow but not SciPy or matplotlib.
- No full model evaluation has been run (only pilots on 12 test tasks), so how hard the tasks are for a model is not well known.
- The dataset is not on the Hub yet, and `DATASET_REVISION` is unset.

## Citation

Code [Apache-2.0](LICENSE); data CC BY 4.0, derived from vEpiSet. Cite the data descriptor, Lin, N., Zheng, M., Li, L. et al., Scientific Data 12, 229 (2025), [10.1038/s41597-025-04572-1](https://doi.org/10.1038/s41597-025-04572-1), and the dataset, Lin, N. et al., *An EEG dataset for interictal epileptiform discharge with spatial distribution information*, figshare, version 2 (2025), [10.6084/m9.figshare.28069568.v2](https://doi.org/10.6084/m9.figshare.28069568.v2).
