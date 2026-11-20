# patchseq-spike-times generator

Builds and checks the dataset `tirandazdylan/patchseq-spike-times` from the mouse motor cortex Patch-seq recordings of Scala et al. 2021 ([DANDI 000008, version 0.211014.0809](https://doi.org/10.48324/dandi.000008/0.211014.0809), CC BY 4.0). Each script declares its own dependencies with exact versions, so plain `uv run` works. The dandiset version, the authors' metadata table (by SHA-256) and the SHA-256 of every NWB file (from the DANDI API) are pinned or verified.

| Script                | What it does                                                                                                                           |
| --------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| `build_dataset.py`    | Streams the 1,328 NWB files (11.9 GB, each deleted after reading, resumable), finds the spikes, chooses the tasks, writes the dataset. |
| `validate_dataset.py` | Recomputes every key, filter, split and image check without the builder's code; re-derives a sample of files from the raw NWB.         |
| `mutation_test.py`    | Plants seventeen faults in the test tasks; the validator must report every one.                                                        |
| `upload_dataset.py`   | Uploads a complete build to the Hugging Face Hub (private unless `--public`). Never run by the build.                                  |

```bash
uv run generators/patchseq-spike-times/build_dataset.py --work-dir ~/patchseq-spike-times
uv run generators/patchseq-spike-times/validate_dataset.py --work-dir ~/patchseq-spike-times
uv run generators/patchseq-spike-times/mutation_test.py --work-dir ~/patchseq-spike-times
uv run scripts/patchseq-spike-times/baselines.py --work-dir ~/patchseq-spike-times --json baselines.json --markdown baselines.md
uv run generators/patchseq-spike-times/build_dataset.py --work-dir ~/patchseq-spike-times --card-only --baselines baselines.json
uv run generators/patchseq-spike-times/upload_dataset.py --repo-id <user>/patchseq-spike-times --dataset ~/patchseq-spike-times/dataset
```

Use a dedicated work directory. Each file is downloaded, checked against its SHA-256, read and deleted; only the traces of the sweeps that pass the key rules stay in `<work-dir>/stage` (about 0.9 GB), so a full build needs about 1.3 GB of disk and an interrupted one resumes. A stage built with other rule settings is refused. `--assemble-only` rebuilds the dataset from the stage without network access, and `--out DIR` writes it elsewhere: `validate_dataset.py --rebuild DIR` then compares the keys and image hashes of the two builds. `--limit N` builds a small partial dataset from the first N files of each recording year.

## How the tasks are made

- **One sweep, one task.** The image shows the first 900 ms of one current-clamp sweep (the part both the voltage and the stimulus series cover) at 1.5 px per ms, with the current step below it. The key is the time of every action-potential peak in ms on the plot's axis.
- **Three detectors set the key.** Upward 0 mV crossings, dV/dt rising through 20 mV/ms, and `scipy.signal.find_peaks` (peak of at least -10 mV, prominence of at least 40 mV) must find the same 3 to 30 spikes, each peak within 1.5 ms of its crossing and of its dV/dt peak, at least 10 ms apart, all inside the current step, with no other peak a liberal `find_peaks` (-35 mV, 15 mV) finds. No human labelled the spikes.
- **The image must show the key.** A sweep is dropped if its trace stays outside the -100 to +70 mV axis for more than 0.5 ms, or if it has an unkeyed bump at or above -10 mV.
- **Guessable sweeps are dropped.** A sweep goes if any of these passes it at 3 ms, using only other mice's trains: even spacing told the count; a periodic train told the count and the first and last spike; every real train with the same count, as recorded or aligned on the first and last spike; a learned-anchor oracle that reads five spikes (for trains of six or more); blind median trains at the shown current.
- **No sweep twice.** Five files repeat another file's recording under a different cell id (three byte for byte, two with mean voltage differences below 0.4 mV) and are left out. A sweep whose train the scorer would accept for an earlier kept sweep of the same neuron is dropped.
- **Split by mouse.** Seeded: 20% of the mice with a task go to test, 10% to validation, the rest to train. Several tasks come from one neuron, so intervals should be clustered by `case_id`.
- **Pixel flag per row.** After rendering, a cheap pixel script (topmost dark pixel per plot column, then `find_peaks`) reads every JPEG; `pixel_solved` is true when the scorer accepts its reading. It solves every task, so there is no `hard` config. The validator re-runs the script and `baselines.py` checks that its own pixel solver agrees with the column.
- **No model in the loop.** Selection uses only the recordings, the rules and fixed seeds.
