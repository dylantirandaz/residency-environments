# calcium-spike-events generator

Builds and checks the dataset `tirandazdylan/calcium-spike-events` from [DANDI 000168](https://dandiarchive.org/dandiset/000168) (simultaneous loose-seal cell-attached recordings and two-photon imaging of jGCaMP8f, 8m, 8s, jGCaMP7f and XCaMP-Gf in mouse V1 layer 2/3; GENIE project, HHMI Janelia; CC BY 4.0; [Zhang et al. 2023](https://doi.org/10.1038/s41586-023-05828-9)). Each script declares its own dependencies with exact versions, so plain `uv run` works. The dandiset has only a draft version, so the builder pins the SHA-256 of the draft's asset listing (asset id, path, size and SHA-256 of all 170 files) and checks each S3 blob's ETag against the DANDI record.

| Script                | What it does                                                                                                                                                                                   |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `build_dataset.py`    | Reads only the needed datasets of each NWB file by HTTP range requests (resumable), audits the key against the raw electrophysiology, places the windows, filters them and writes the dataset. |
| `validate_dataset.py` | Recomputes every task from the stage without the builder's code, checks every row and task file, and runs the environment's scorer; `--spot-check N` re-reads N files from S3.                 |
| `mutation_test.py`    | Plants eighteen faults in the test split; the validator must report every one.                                                                                                                 |
| `upload_dataset.py`   | Uploads a complete build to the Hugging Face Hub (private unless `--public`). Never run by the build.                                                                                          |

```bash
uv run generators/calcium-spike-events/build_dataset.py --work-dir ~/calcium-spike-events
uv run generators/calcium-spike-events/validate_dataset.py --work-dir ~/calcium-spike-events
uv run generators/calcium-spike-events/mutation_test.py --work-dir ~/calcium-spike-events
uv run scripts/calcium-spike-events/baselines.py --work-dir ~/calcium-spike-events --json baselines.json --markdown baselines.md
uv run generators/calcium-spike-events/build_dataset.py --work-dir ~/calcium-spike-events --card-only --baselines baselines.json
uv run generators/calcium-spike-events/upload_dataset.py --repo-id <user>/calcium-spike-events --dataset ~/calcium-spike-events/dataset
```

Use a dedicated work directory. The NWB files are 0.9 to 23 GB (1.38 TB in all, mostly raw movie) and are never downloaded whole. Per file the builder reads the spike times, the trial table, and per movie the frame timestamps, the ROI and neuropil traces of the ROI flagged `recorded_with_ephys` and the raw 50 kHz electrophysiology (one range request of about 65 MB per movie, band-passed in memory and not stored). About 40 GB cross the network; the stage under `<work-dir>/stage` holds about 250 MB, so an interrupted build resumes and a rebuild needs no network. A stage built with other settings is refused. `--assemble-only` rebuilds from the stage, `--out DIR` writes the dataset elsewhere (`validate_dataset.py --rebuild DIR` then compares key columns and task-file hashes), and `--limit N` builds a partial dataset from the first N files of each indicator.

## How the tasks are made

The build of 19 November 2026 has 1,524 tasks in `tasks` (train 1,064, validation 169, test 291) from 80 cells of 19 animals, all jGCaMP8f, 8m or 8s: no jGCaMP7f or XCaMP-Gf cell reaches the SNR gate. A rebuild from the stage wrote byte-identical parquet files and `build_report.json`. The dataset card lists the count at every step; the main losses are the event-count rule, the guard second and the SNR gate (968 of 2,493 placed windows). Blind policies pass 1 of 1,525 gated windows (dropped). The cheap scripts solve 59 of the 291 test tasks (20%) and 485 of all 1,524 (32%); a per-window oracle threshold reaches 40% of test tasks.

- **One window, one task.** 30 s of one movie of one neuron: the ROI and neuropil fluorescence as a CSV file (`time_s,f,neuropil`, about 3,660 rows, under 100 kB). The key is the onset of every spike event from the cell-attached recording (`analysis/responses/ap_time`); a spike less than 100 ms after the previous one joins its event. The reward is 1 when the listed times and the key events pair one-to-one within 50 ms.
- **Window rules.** The electrophysiology covers the window and the second before it without gaps; the traces have no NaN and no 3 identical consecutive values; 2 to 30 events; no spike in the second before the window; no event within 0.1 s of either edge.
- **Key audit on every window.** The raw recording is band-passed (300 to 5,000 Hz). Strong peaks the authors did not annotate are added, and weak annotated spikes are removed; the key must still pass the scorer both ways.
- **Greedy placement.** Windows start on a 0.5 s grid from 1 s after a movie's first frame; the earliest valid window is taken, then the earliest valid one after it, which places the most non-overlapping windows.
- **Per-cell SNR gate.** The peak of the mean response to isolated spikes in units of the trace's noise SD. Cells at or above 3 are kept unless that leaves fewer than 300 windows, then 2. The pool at 2, 3 and 4 is in the card.
- **Guessable windows dropped.** Even spacing at the median count, an event at every grating onset (told the stimulus schedule), onsets plus the learned latency, and the median train of the same count (told the count), each with five guesses and learned on other animals.
- **Cheap-script flags.** A dF/F threshold, a first-derivative threshold and a matched filter, tuned on train animals, run on each task file. Flagged tasks stay in `tasks`; there is no `hard` config.
- **Split by animal.** Seeded, interleaving the indicators: 20% of animals to test, 10% to validation, the rest to train. Several windows come from one cell, so intervals should be clustered by `case_id`.
- **No model in the loop.** Selection uses the recordings, the rules and fixed seeds only.
