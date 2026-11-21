# ied-eeg-events generator

Builds and checks the dataset `tirandazdylan/ied-eeg-events` from vEpiSet, the interictal epileptiform discharge EEG set of [Lin et al. 2025](https://doi.org/10.1038/s41597-025-04572-1) (figshare [10.6084/m9.figshare.28069568.v2](https://doi.org/10.6084/m9.figshare.28069568.v2), CC BY 4.0): 20 minutes of clinical scalp EEG from each of 84 patients, with every discharge marked by an expert and reassessed by two more. Each script declares its own dependencies with exact versions, so plain `uv run` works. The builder pins the figshare version, the zip's size and MD5, and the SHA-256 of the zip's entry list (name, CRC-32 and sizes of the 84 MAT files and `base_info.csv`); every inflated file is checked against its CRC-32.

| Script                | What it does                                                                                                                                                                             |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `build_dataset.py`    | Reads each MAT file from the 16.9 GB zip by one HTTP range request (resumable), stages it as int16 microvolts, places the windows, filters them and writes the dataset.                  |
| `validate_dataset.py` | Recomputes every task from the stage without the builder's code, checks every row and task file, and runs the environment's scorer; `--spot-check N` re-reads N MAT files from figshare. |
| `mutation_test.py`    | Plants seventeen faults in the test split; the validator must report every one.                                                                                                          |
| `upload_dataset.py`   | Uploads a complete build to the Hugging Face Hub (private unless `--public`). Never run by the build.                                                                                    |

```bash
uv run generators/ied-eeg-events/build_dataset.py --work-dir ~/ied-eeg-events
uv run generators/ied-eeg-events/validate_dataset.py --work-dir ~/ied-eeg-events
uv run generators/ied-eeg-events/mutation_test.py --work-dir ~/ied-eeg-events
uv run scripts/ied-eeg-events/baselines.py --work-dir ~/ied-eeg-events --json baselines.json --markdown baselines.md
uv run generators/ied-eeg-events/build_dataset.py --work-dir ~/ied-eeg-events --card-only --baselines baselines.json
uv run generators/ied-eeg-events/upload_dataset.py --repo-id <user>/ied-eeg-events --dataset ~/ied-eeg-events/dataset
```

Use a dedicated work directory. About 11.4 GB cross the network (the deflated MAT files); each file is inflated to a temporary file, staged and deleted, so the stage under `<work-dir>/stage` holds about 1.7 GB (the samples of the 50 patients with at least two marks, and the events of all 84). An interrupted stage resumes, and a stage built with other settings is refused. `--assemble-only` rebuilds from the stage without network access, `--out DIR` writes the dataset elsewhere, and `validate_dataset.py --rebuild DIR` then compares key columns, task-file hashes and `build_report.json` with that second build. The validator and `scripts/ied-eeg-events/baselines.py` use the environment's scorer, `environments/ied-eeg-events/ied_eeg_events/scoring.py` with `score_events(reply, key_s, rule)` for `rule` in `tasks` and `strict`; until that file exists they use a reference implementation of the same rules and say so.

## How the tasks are made

The build of 21 November 2026 has 213 tasks in `tasks` (train 154, validation 20, test 39) from 40 patients (28, 4 and 8), holding 717 marked discharges. Of the 57,704 one-second window starts, most fail the 2-to-15-marks rule (35,637), and the key-consistency check removes 4,662 of the 11,041 starts that pass the source rules. Placement under the source rules alone would give 293 windows; the key rules leave 213. No blind policy learned on other patients passes any window (the build's guess filter); the only blind pass in the baselines is one train task, in-sample. The cheap detectors solve 65 of the 213 tasks under `tasks` (3 of 39 test tasks) and 34 under `strict`. A rebuild from the stage wrote identical key columns, task files and `build_report.json`.

- **One window, one task.** 60 s of one patient's record: `eeg.npy` (int16 microvolts, 29 rows by 30,000 samples at 500 Hz), `channels.txt` and `overview.png` (a grayscale plot of the 19 bipolar channels, with no marks). The key is every IED the source marks in the window, in seconds from its start. The source marks a brief spike-and-wave or polyspike burst once, not complex by complex, and the prompt says so. The environment passes a reply at F1 >= 0.8 with one-to-one matching within 0.2 s (`tasks`) or on an exact match (`strict`).
- **Channel order checked.** The MAT rows follow the Nihon Kohden order, not the order the paper lists (checked by neighbour correlation; C3 + C4 is near zero, median absolute value about 1 uV against tens of uV in C3, so the recording reference is the C3/C4 average). The six polygraphic rows are named POL1 to POL6 because which are ECG and which EMG could not be checked.
- **Window rules.** No periodic run ('!start' to '!end', which have no per-discharge marks) within 2 s; 2 to 15 marks; no mark within 0.5 s of either edge; marks at least 0.42 s apart; the weakest mark at least 40 uV peak-to-peak on its best bipolar channel.
- **Key-consistency check.** A template from the window's own marks (19 bipolar channels, 1-35 Hz, 300 ms) scores every unmarked peak by correlation and amplitude; the window goes when an unmarked peak with correlation at least 0.5 scores at or above a marked one on both. The 0.5 floor relaxes the rule as first written (any correlation); `key_check_literal` marks the 111 tasks that also pass the literal rule (train 82, validation 11, test 18).
- **Placement.** Every whole-second start is checked; at the first uncovered valid start the window starts at a seeded uniform point of the run of valid starts that begins there. Taking the earliest start instead put a mark in the last 2 s of half the windows.
- **Guessable windows dropped.** Even spacing at percentile counts, even spacing and uniform lists told the count, and the most frequent mark positions, each with five guesses learned on other patients.
- **Cheap-detector flags.** Amplitude, line length and nonlinear energy on the bipolar channels, with thresholds tuned on train patients for each rule. Flagged tasks stay in `tasks`; there is no `hard` config.
- **Split by patient.** Seeded and stratified by window count, about 70/10/20 of patients. Several windows come from one patient, so intervals should be clustered by `case_id`.
- **No model in the loop.** Selection uses the recordings, the marks, the rules and fixed seeds only.
