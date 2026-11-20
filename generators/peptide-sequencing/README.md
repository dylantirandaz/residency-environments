# peptide-sequencing generator

Builds and checks the dataset `tirandazdylan/peptide-sequencing` from the synthetic-peptide spectra of ProteomeTools Parts II and III ([PXD010595](https://www.ebi.ac.uk/pride/archive/projects/PXD010595) and [PXD021013](https://www.ebi.ac.uk/pride/archive/projects/PXD021013), CC0 according to the PRIDE API). The spectra are read from the parquet copy [`InstaDeepAI/ms_proteometools`](https://huggingface.co/datasets/InstaDeepAI/ms_proteometools) at commit `ffde6e4a2925f94dc28c87e33917db19a28f5869`; its nine files are pinned by SHA-256, and the UniProt sequences behind the memory-risk flag by the SHA-256 of each sequence. Each script declares its own dependencies with exact versions, so plain `uv run` works.

| Script                | What it does                                                                                                                                                        |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `build_dataset.py`    | Downloads the nine parquet files (6.0 GB, one at a time per worker, each deleted after use, resumable), applies the rules, chooses the spectra, writes the dataset. |
| `denovo.py`           | The cheap spectrum-graph de novo program behind the `dp_*` columns, the `hard` config and one family of the uniqueness search.                                      |
| `validate_dataset.py` | Re-reads every source file and recomputes every rule, key, uniqueness verdict, group, split and flag without the builder's code; runs the environment's scorer.     |
| `mutation_test.py`    | Plants 20 faults in the test tasks and the staged spectra; the validator must catch every one.                                                                      |
| `upload_dataset.py`   | Uploads a complete build to the Hugging Face Hub (private unless `--public`). Never run by the build.                                                               |

```bash
uv run generators/peptide-sequencing/build_dataset.py --work-dir ~/peptide-sequencing
uv run generators/peptide-sequencing/validate_dataset.py --work-dir ~/peptide-sequencing
uv run generators/peptide-sequencing/mutation_test.py --work-dir ~/peptide-sequencing
uv run scripts/peptide-sequencing/baselines.py --dataset ~/peptide-sequencing/dataset --json baselines.json --markdown baselines.md
uv run generators/peptide-sequencing/build_dataset.py --work-dir ~/peptide-sequencing --card-only --baselines baselines.json
uv run generators/peptide-sequencing/upload_dataset.py --repo-id <user>/peptide-sequencing --dataset ~/peptide-sequencing/dataset
```

Use a dedicated work directory. Each worker downloads one source file (about 0.6-0.7 GB), checks its SHA-256, stages what it needs (the accepted spectra and the verdict of every tested one) under `<work-dir>/stage` and deletes the file, so a build needs about 2 GB of free disk at peak and an interrupted one resumes per file. A stage built with other rule settings is refused. `--assemble-only` rebuilds the dataset from the stage without downloads, and `--out DIR` writes it elsewhere: `validate_dataset.py --rebuild DIR` then compares the key columns, file hashes and parquet bytes of the two builds. `--files N` and `--row-groups N` build a small partial dataset (`dataset-partial`) from the first N files (test first) or the first N row groups of each.

## How the tasks are made

The build of 19 November 2026 has 158,014 tasks in `tasks` (train 126,410, validation 15,798, test 15,806) from 147,148 cases (a case is a peptide with or without its oxidised form) in 109,191 groups, and 63,729 in `hard` (50,890, 6,376, 6,463). Of 2,655,403 source spectra, 1,236,740 pass the spectrum rules; 836,752 of them were tested for uniqueness and 160,427 passed. The dataset card lists the count at every step.

- **One spectrum, one task.** The task file is an MGF block with the measured precursor m/z, the charge and the peaks as stored in the source. The key is the synthesised sequence, with `M(ox)` for oxidised methionine (the oxidation state, unlike the sequence, is inferred from the precursor mass and the search engine's site call, not from the synthesis); cysteine always carries carbamidomethylation.
- **Spectrum rules.** A CC0 pool (Part I pool names are left out, including the CC0 re-runs of the first and second pool that the copy cannot tell apart), charge 2 or 3, 7 to 25 residues, no modification but M(ox), at least 60 peaks, a measured precursor within 10 ppm of the sequence, and not dominated by c and z ions. The copy's `precursor_recalibrated_mz` is not used: it equals the sequence's theoretical m/z within 0.03 ppm and would reveal the composition.
- **Uniqueness rule.** Ions are b, a and y, plus doubly charged b and y for charge 3, matched at 20 ppm. A spectrum is rejected when another sequence within 20 ppm of the precursor mass matches at least as many ions, at least as much intensity and leaves no more bonds without a matched ion. The search covers every adjacent swap, every replacement of 1 to 3 consecutive residues by 1 to 3 others of the same mass, and the de novo program's 10 best paths. The bond count is needed because N to GG or Q to AG adds a bond and keeps every ion, which on ions and intensity alone would reject every peptide with N or Q. The test ran on the unrounded float32 peaks of the source while the task file holds them rounded to 5 decimals, so a rare ion within 0.01 ppm of the 20 ppm cutoff can flip (2 of 15,806 test tasks in an independent re-run). An independent search of the test split found the literal rule would reject 51.8% of its tasks (all 7,806 N or Q peptides and 4.75% of the rest).
- **One spectrum per peptide.** A peptide's spectra are ranked by uncovered bonds, matched ions and matched intensity (seeded tie-break) and tested in that order until one passes; over the source files the best accepted one is kept. Oxidised and unoxidised forms are separate peptides.
- **Groups and splits.** Peptides that share a 7-residue stretch (I as L, M(ox) as M) form a group; groups in seeded order fill test and validation to 10% of the tasks each, the rest go to train.
- **Guessable spectra dropped.** The most common train sequence of the same length and 1 Da precursor bin (other groups for train rows), and composition-only guesses (sorted orders, or every order when there are at most five).
- **Flags and `hard`.** `dp_top5`, `dp_rank` and `dp_solved` come from `denovo.py`; `hard` keeps the tasks whose key is not in its top 5. `memory_risk` marks peptides in the canonical sequences of the 50 human genes with the most PubMed records.
- **No model in the loop.** Selection uses the source data, the rules and fixed seeds only.
