# Peptide Sequencing

An agent reads one tandem mass spectrum (MS/MS) of a chemically synthesised peptide and must give the peptide's amino-acid sequence. A mass spectrometer breaks many copies of one peptide into fragments and records the mass of each fragment and how much of it there was. The distances between fragment masses spell out the sequence, but peaks are missing, noisy or ambiguous, and several sequences can fit the same peaks. The spectra come from [ProteomeTools](https://www.proteometools.org/), where every peptide was made on a synthesiser, so the key is the sequence that was made, not a search engine's call. The one exception is oxidation: whether a methionine is oxidised is not part of the synthesis, and the key records it from the precursor mass and the search engine's call (see Key).

Each task is one MGF file, `spectrum.mgf`, in the sandbox working directory: the measured precursor m/z (`PEPMASS`), the precursor charge (`CHARGE`) and one `m/z intensity` line per peak. Nothing in the file names the peptide. The agent ends its reply with `Answer: PEPTIDESEQ`. The reward is 1 if the sequence equals the key, with I and L counted as the same residue, otherwise 0. One task is one spectrum with one answer.

Every task has the same prompt:

> The MGF file holds one tandem mass spectrum (MS/MS) of a synthetic peptide, recorded on an Orbitrap after HCD fragmentation: the precursor m/z (PEPMASS), the precursor charge (CHARGE) and one line per peak with its m/z and intensity. Every cysteine is carbamidomethylated (+57.021 Da), a methionine may be oxidised (+15.995 Da, written M(ox)), and there are no other modifications. Give the peptide's sequence in one-letter codes from the N- to the C-terminus; I and L count as the same residue.
>
> End your reply with a line of the form "Answer: PEPTIDESEQ".

A second text part follows it: "The spectrum is saved as spectrum.mgf in the working directory. Python 3 has Pillow and NumPy installed. The sandbox has no network." The prompt holds no image and no peaks. A file begins like this (a nonapeptide at charge 3, 459 peaks):

```text
BEGIN IONS
PEPMASS=404.89160
CHARGE=3+
101.07101 13774.6
101.22041 8137.8
...
END IONS
```

## Data

The dataset `tirandazdylan/peptide-sequencing` (CC0 1.0) is not on the Hugging Face Hub yet, so `DATASET_REVISION` in [`taskset.py`](peptide_sequencing/taskset.py) is `None`. Set it to the release commit after the upload. Until then, build the dataset with [`generators/peptide-sequencing`](../../generators/peptide-sequencing) and pass the build's `dataset` directory with `--env.taskset.dataset <work-dir>/dataset`. The build of 19 November 2026 is 763 MB; a task file is 3.8 kB at the median and 14.5 kB at most, with 60 to 790 peaks (median 206).

Two configs share one split:

- `tasks` (default): every spectrum that passes the rules below and that no guess in the listed policies passes (see Baselines for the policies and Limitations for the guesses outside them).
- `hard`: the tasks of `tasks` whose key is not among the five answers of a cheap de novo program. It is a filter on that one program, not a measure of difficulty (see Limitations).

| Config  | Split      |   Tasks | Cases (peptides) |  Groups | Oxidised | Charge 3 |
| ------- | ---------- | ------: | ---------------: | ------: | -------: | -------: |
| `tasks` | train      | 126,410 |          117,692 |  87,414 |   18,946 |   32,074 |
| `tasks` | validation |  15,798 |           14,716 |  10,964 |    2,436 |    3,998 |
| `tasks` | test       |  15,806 |           14,740 |  10,813 |    2,326 |    4,200 |
| `tasks` | all        | 158,014 |          147,148 | 109,191 |   23,708 |   40,272 |
| `hard`  | train      |  50,890 |           48,441 |  39,749 |    9,255 |   19,944 |
| `hard`  | validation |   6,376 |            6,091 |   5,009 |    1,194 |    2,447 |
| `hard`  | test       |   6,463 |            6,165 |   4,953 |    1,144 |    2,664 |
| `hard`  | all        |  63,729 |           60,697 |  49,711 |   11,593 |   25,055 |

A case is a peptide with I written as L, without its oxidation; an oxidised and an unoxidised form of one peptide are two tasks of one case. Peptides by type in the `tasks` test split: tryptic 6,850, HLA class I 6,280, HLA class II 1,638, LysN 900, AspN 138.

The test split has more than 1,000 tasks, so the benchmark is the first 1,000 test tasks by `rank` (`-n 1000`, the `num_examples` in `pyproject.toml`). The rest of the split is available through a larger `-n`. For `hard`, `rank` keeps the `tasks` order, so `--env.taskset.config hard -n 1000` is the first 1,000 hard test tasks.

- **Source.** ProteomeTools Parts II and III: PRIDE [PXD010595](https://www.ebi.ac.uk/pride/archive/projects/PXD010595) and [PXD021013](https://www.ebi.ac.uk/pride/archive/projects/PXD021013), listed by the PRIDE API as "Creative Commons Public Domain (CC0)". The spectra were read from the Hugging Face parquet copy [`InstaDeepAI/ms_proteometools`](https://huggingface.co/datasets/InstaDeepAI/ms_proteometools) at commit `ffde6e4a2925f94dc28c87e33917db19a28f5869`, with each source file pinned by SHA-256. That copy's licence tag is `other: embl-ebi-terms-of-use`; the CC0 status comes from PRIDE. Part I (PXD004732, EBI terms of use) is excluded, including the CC0 re-runs of its first and second pools, which the copy cannot tell apart from Part I.
- **Key.** The synthesised sequence, `M(ox)` for an oxidised methionine. Cysteine always carries carbamidomethylation. The amino-acid sequence is the synthesised one, which is experimental ground truth. The oxidation state is not: no synthesis step makes `M(ox)`, so for the 23,708 tasks (15.0%) whose key has `M(ox)`, the oxidation is inferred from the precursor mass, and which methionine is oxidised comes from the source's search-engine identification of the spectrum. A key with two methionines and one `M(ox)` therefore carries that site call. A spectrum is only as good as its fragmentation: the uniqueness rule below keeps spectra where the key explains the peaks better than the alternatives it searched.
- **Spectrum rules.** Charge 2 or 3, 7 to 25 residues, no modification but `M(ox)`, at least 60 peaks, a measured precursor m/z within 10 ppm of the key's, and b and y ions matching at least as many peaks as c and z ions (so the prompt's "HCD" is true). The copy's `precursor_recalibrated_mz` is not used: it equals the key's theoretical m/z within 0.03 ppm and would reveal the composition. `PEPMASS` is the raw measured value.
- **Uniqueness.** Fragment ions are b, a and y (singly charged) and, at charge 3, doubly charged b and y, matched to peaks at 20 ppm. A spectrum is rejected if another sequence within 20 ppm of the precursor mass matches at least as many ions, at least as much intensity and leaves no more bonds without a matched ion. The bond count is part of the rule because replacing N by GG or Q by AG adds a bond and keeps every ion, which would reject every peptide with N or Q. An independent search of the whole test split found that the literal rule (ions and intensity only) would reject 8,186 of 15,806 tasks (51.8%): all 7,806 peptides with N or Q and 380 of the 8,000 others (4.75%). This is a documented deviation from the literal specification. The search covers every adjacent swap, every replacement of 1 to 3 consecutive residues by 1 to 3 others of the same mass, and the 10 best paths of the de novo program. One spectrum is kept per peptide.
- **Groups and splits.** Peptides that share a stretch of 7 residues (I as L, `M(ox)` as M) form a group, and no group is in two splits. Groups in seeded order fill test and validation to 10% of the tasks each; the rest go to train. The largest group has 195 tasks.
- **Guessable spectra are dropped, in every split.** A spectrum goes if the most common train sequence of its length and 1 Da precursor bin passes (other groups only, for train rows), or if a guess that knows the residues but not their order passes (the residues sorted up or down, either with K and R last, or every ordering when there are at most five). The prior dropped 0 and the composition guess 124.
- **Memory risk.** `memory_risk` flags 506 tasks (38 in test) whose peptide lies in the canonical sequence of one of the 50 human genes with the most PubMed records. They are flagged, not dropped.

| Step                                                                | Spectra or peptides |
| ------------------------------------------------------------------- | ------------------: |
| source spectra                                                      |           2,655,403 |
| removed: pool from ProteomeTools Part I                             |             870,677 |
| removed: charge not 2 or 3                                          |             152,195 |
| removed: fewer than 60 peaks                                        |             247,273 |
| removed: length outside 7-25                                        |               2,671 |
| removed: measured precursor more than 10 ppm off                    |             144,487 |
| removed: c/z ions dominate                                          |               1,360 |
| candidate spectra (434,314 peptides)                                |           1,236,740 |
| tested for uniqueness                                               |             836,752 |
| rejected: an adjacent swap explains the peaks as well               |             608,576 |
| rejected: a 1-3 residue replacement explains them as well           |              64,905 |
| rejected: a de novo path explains them as well                      |               2,844 |
| unique (accepted)                                                   |             160,427 |
| peptides after one spectrum per peptide across files                |             158,138 |
| dropped: mass-bin prior passes                                      |                   0 |
| dropped: composition-only guess passes                              |                 124 |
| tasks (`tasks` config)                                              |             158,014 |
| left out of `hard`: the de novo program has the key in its top five |              94,285 |
| tasks (`hard` config)                                               |              63,729 |

399,988 candidate spectra were not tested because a better spectrum of the same peptide was accepted first, and 276,176 of the 434,314 candidate peptides have no unique spectrum. The dataset card and `build_report.json` carry every count, the pinned inputs and the groups of every split. How the dataset is built and checked: [`generators/peptide-sequencing`](../../generators/peptide-sequencing).

## Run

The environment gives the agent no tools. A coding harness, an agent program such as Pi, Claude Code or Codex, plays each task with its own tools. Every attempt runs in a fresh Prime Intellect sandbox, an isolated container holding only the prompt and `spectrum.mgf` (with Python, Pillow and NumPy). It uses the midog-mitosis sandbox image and network policy: the answers never enter the sandbox, and it cannot reach the internet except the model's API (DNS lookups still resolve; midog-mitosis measured this with its egress probe, and it was not repeated here). You need `verifiers>=0.3.1` (the framework this environment runs on; its CLI is `eval`, `vf-eval` in newer versions) and a `PRIME_API_KEY`. The task has no image, so any model that reads text can run it.

```bash
uv pip install -e ./environments/peptide-sequencing
# until the dataset is on the Hub, add --env.taskset.dataset <build dir> to each eval
# quick check: 1 task, 2 attempts
uv run --no-sync eval @ configs/peptide-sequencing/pi.toml -m anthropic/claude-opus-5.5 --sampling.reasoning-effort high -n 1 -r 2
# full evaluation: the first 1,000 test tasks, five attempts each
uv run --no-sync eval @ configs/peptide-sequencing/pi.toml -m anthropic/claude-opus-5.5 --sampling.reasoning-effort high -n 1000 -r 5
# the hard benchmark: the first 1,000 hard test tasks
uv run --no-sync eval @ configs/peptide-sequencing/pi.toml -m anthropic/claude-opus-5.5 --sampling.reasoning-effort high -n 1000 -r 5 \
  --env.taskset.config hard
uv run scripts/peptide-sequencing/report.py outputs/<run-dir>   # pass rates with intervals clustered by peptide
uv run --no-sync validate --taskset.id peptide-sequencing --only-gold  # every expected answer scores 1 (starts sandboxes, needs PRIME_API_KEY; not run here because the build had no Prime sandbox access, only the same check on a fake runtime)
```

[`pi.toml`](../../configs/peptide-sequencing/pi.toml) gives each attempt an 8 GB sandbox and reruns it, up to twice, if the infrastructure fails. It does not use midog-mitosis's image relay: the relay exists because Pi resends every image the agent opens and the provider caps the images in a request, and this task has no images. [`claude_code.toml`](../../configs/peptide-sequencing/claude_code.toml) and [`codex.toml`](../../configs/peptide-sequencing/codex.toml) run Claude and OpenAI models in their own harnesses. Recorded but not rewarded: `sequence/answered` (the reply parsed), `sequence/length_match`, `sequence/residue_identity` (the share of positions equal to the key when the lengths match, else 0) and `sequence/precursor_mass_match` (the answer's mass is within 20 ppm of the precursor). Taskset options (`--env.taskset.*`): `dataset`, `revision`, `config` (`tasks` or `hard`), `split`. Loading the train split of `tasks` holds 126,410 tasks in memory (a peak of about 3 GB); the test split loads in seconds. Don't evaluate a model trained on this release's test groups.

## Scoring

[`scoring.py`](peptide_sequencing/scoring.py) holds pure functions with no verifiers import.

- The answer is the text after the last non-empty `Answer:` that starts a line (`Final answer:` also counts; `*`, `_` and backticks are ignored). All of it must be one peptide: one-letter codes of the 20 standard amino acids, with `M(ox)` for an oxidised methionine, in either case. Spaces, dashes, terminal groups, a trailing full stop, several sequences and any other text score 0.
- The reward is 1 if the sequence equals the key after I is written as L, else 0. An unoxidised M and `M(ox)` are different residues: for a peptide that was made with the oxidised methionine, `M` scores 0, and the other way round. No partial credit, no tolerance on the sequence.
- Why exact match: the sequence is the only answer. A sequence one swap away is a different peptide, and the dataset keeps only spectra where no single swap, short replacement or de novo path explains the peaks as well as the key.
- Why `PRECURSOR_PPM = 20` (metric only): the dataset keeps spectra whose measured precursor lies within 10 ppm of the key, so a correct answer always passes, and the metric shows whether a wrong answer at least fits the precursor mass.
- The stored `answer` scores 1 on every task (checked for every row by the dataset validator and by the `validate` command under Run).

## Baselines

No model has been run on these tasks. Every number below is the pass rate of a fixed policy or a script under this environment's scorer, recomputed from the built dataset by [`scripts/peptide-sequencing/baselines.py`](../../scripts/peptide-sequencing/baselines.py), with 95% intervals clustered by `case_id`. The two prior policies use train tasks only, and the build drops every task the length-and-mass-bin prior or a sorted composition passes, so those rows read 0 by construction. The random-order rows are exact expectations for a guesser told the residues.

The de novo program is a short spectrum-graph dynamic program ([`denovo.py`](../../generators/peptide-sequencing/denovo.py)). It sets the `dp_*` columns and the `hard` config: `hard` holds the tasks it misses at top-5, so its rows read 0 there, except for 26 of the 158,014 tasks where the build ran it on the unrounded source peaks and the baseline script runs it on the rounded text of the file. The re-ranked program, the same program's 20 best paths re-ordered by fragment evidence (fewest bonds without a matched ion, then most matched ions, then most matched intensity), was held out of that filter.

| Policy                                                  | k   | `tasks` test (15,806) | `tasks` all (158,014) | `hard` test (6,463)  | `hard` all (63,729)  |
| ------------------------------------------------------- | --- | --------------------- | --------------------- | -------------------- | -------------------- |
| mass-bin prior, told the length                         | 1   | 0.00%                 | 0.00%                 | 0.00%                | 0.00%                |
| mass-bin prior, told the length                         | 5   | 0.00%                 | 0.00%                 | 0.00%                | 0.00%                |
| precursor-mass lookup in train, 20 ppm                  | 1   | 0.00%                 | 0.00%                 | 0.00%                | 0.00%                |
| precursor-mass lookup in train, 20 ppm                  | 5   | 0.00%                 | 0.00%                 | 0.00%                | 0.00%                |
| composition told, random order (expected)               | 1   | 0.01%                 | 0.01%                 | 0.00%                | 0.00%                |
| composition told, random order (expected)               | 5   | 0.04%                 | 0.04%                 | 0.01%                | 0.01%                |
| composition told, four sorted orders                    | 4   | 0.00%                 | 0.00%                 | 0.00%                | 0.00%                |
| de novo program                                         | 1   | 40.04% (39.26-40.83)  | 40.17% (39.92-40.42)  | 0.00%                | 0.00% (0.00-0.01)    |
| de novo program                                         | 5   | 59.10% (58.31-59.90)  | 59.67% (59.42-59.92)  | 0.00%                | 0.01% (0.00-0.01)    |
| held out: program top 20 re-ranked by fragment evidence | 1   | 65.36% (64.60-66.12)  | 65.56% (65.32-65.80)  | 28.56% (27.45-29.68) | 28.16% (27.81-28.51) |
| held out: program top 20 re-ranked by fragment evidence | 5   | 71.50% (70.77-72.23)  | 71.69% (71.46-71.92)  | 30.88% (29.74-32.02) | 30.29% (29.93-30.65) |

The de novo program by peptide type and length, on the `tasks` config:

| Tasks             | Test n | Test pass@1          | Test pass@5          |  All n | All pass@1           | All pass@5           |
| ----------------- | -----: | -------------------- | -------------------- | -----: | -------------------- | -------------------- |
| type AspN         |    138 | 23.91% (16.72-31.11) | 36.23% (28.08-44.38) |  1,525 | 26.30% (24.04-28.55) | 37.90% (35.41-40.39) |
| type HLA class I  |  6,280 | 44.89% (43.63-46.14) | 66.39% (65.19-67.58) | 63,931 | 44.84% (44.45-45.23) | 66.96% (66.59-67.33) |
| type HLA class II |  1,638 | 20.15% (18.19-22.10) | 33.39% (31.10-35.69) | 14,763 | 20.23% (19.58-20.88) | 33.61% (32.84-34.38) |
| type LysN         |    900 | 30.78% (27.65-33.91) | 46.56% (43.13-49.98) |  8,654 | 29.42% (28.42-30.42) | 45.99% (44.90-47.08) |
| type tryptic      |  6,850 | 41.90% (40.68-43.11) | 60.69% (59.48-61.89) | 69,141 | 41.77% (41.38-42.15) | 60.69% (60.31-61.07) |
| length 7-9        |  7,139 | 54.45% (53.26-55.63) | 77.43% (76.44-78.43) | 72,571 | 54.59% (54.22-54.97) | 77.24% (76.92-77.55) |
| length 10-12      |  5,525 | 36.00% (34.70-37.30) | 54.55% (53.20-55.91) | 54,806 | 35.22% (34.80-35.63) | 55.48% (55.05-55.91) |
| length 13-16      |  2,570 | 16.11% (14.65-17.57) | 28.21% (26.42-30.00) | 25,268 | 16.68% (16.21-17.15) | 28.42% (27.85-28.99) |
| length 17-25      |    572 | 6.82% (4.71-8.92)    | 13.11% (10.30-15.92) |  5,369 | 6.41% (5.74-7.07)    | 12.11% (11.22-12.99) |

The task is solvable by a short program with no model, which is the point of the second table: a model that writes such a program, and checks its candidates against the peaks, has a large head start on `tasks`. The numbers say what scripts do, not what a language model can do.

## Limitations

- No model has been run on these tasks. Nobody has measured how a language model does on a spectrum of 200 peaks, with or without code, so the table above gives floors and scripted references, not difficulty estimates.
- The uniqueness search covers local replacements and the de novo program's paths, not every sequence of the right mass. A sequence far from the key that explains the peaks as well could exist and has not been ruled out.
- The rule follows the specification with no margin: the key must not lose to any alternative on ions, intensity and uncovered bonds. In 56,649 of the 158,014 tasks (`runner_up_close`; 5,731 of the 15,806 test tasks) the best alternative matches as many ions or more, leaves no more bonds uncovered, and loses only on matched intensity, by less than 5%. Those keys rest on small peaks, and two sequences that differ by one adjacent swap can both look right (for example `PRPSWTM(ox)APPR` and `PPRSWTM(ox)APPR`). Filter on the column for a stricter set.
- The rule favours clean spectra with a fragment for nearly every bond. The tasks are a cleaner subset of the source: 64% of candidate peptides (276,176 of 434,314) found no unique spectrum, and long and non-tryptic peptides pass less often.
- `hard` is a filter on one cheap program. The same program's 20 best paths re-ranked by fragment evidence still solve 28.6% of the hard test tasks at top-1, because the build only admits spectra whose key explains nearly every bond.
- `memory_risk` flags peptides of 50 well-studied human proteins; other peptides could also be completed from memory of protein sequences. Tryptic and isoform peptides come from the whole human proteome, so a model that knows the proteome has an advantage the flag does not capture.
- Fragmentation is HCD, but the copy has no method column. Spectra where c and z ions dominate are dropped and the 20 ppm matching removes ion-trap readouts; some collision-energy variation remains.
- The ground truth is the synthesised sequence plus an inferred oxidation call (see Key). A model that finds the right residues and puts `M(ox)` on the wrong methionine, or leaves it off, scores 0.
- No-guess claim: the policies listed under Baselines (length-and-mass prior, mass lookup, sorted and few-order composition guesses) pass 0 tasks by construction. A later check with other orderings of the right residues (sorted with I and L kept apart, K and R last in either order) finds 6 train tasks that a sorted guess solves (`YVNIIKILL`, `ELLQVRK`, `EFLYYRK`, `MMQSWRK`, `EEEEAKR`, `SLFEDKR`) and none in validation or test. They were not removed.
- The uniqueness test ran on the unrounded float32 peaks of the source, and the task file holds the same peaks rounded to 5 decimals. A fragment ion that sits within 0.01 ppm of the 20 ppm cutoff can flip. An independent re-run of the rule on the file text rejected 2 of the 15,806 test tasks (0.013%); a similar share is expected in the other splits. The same rounding is why 26 tasks differ between the de novo program on the file text and the stored `dp_rank`.
- The answer is the sequence alone. N- and C-terminal groups, other modifications and isobaric differences other than I and L are not part of the task.
- Tasks of one case (oxidised and unoxidised forms) and of one group (peptides that share 7 residues) are not independent; intervals are clustered by case.
- A research benchmark, not a proteomics tool.

## Citation

Code [Apache-2.0](LICENSE); data CC0 1.0 (PRIDE). Cite the ProteomeTools papers and the PRIDE datasets:

- Zolg, D. P., et al. (2017). Building ProteomeTools based on a complete synthetic human proteome. Nature Methods 14, 259-262. [10.1038/nmeth.4153](https://doi.org/10.1038/nmeth.4153)
- Gessulat, S., et al. (2019). Prosit: proteome-wide prediction of peptide tandem mass spectra by deep learning. Nature Methods 16, 509-518. [10.1038/s41592-019-0426-7](https://doi.org/10.1038/s41592-019-0426-7)
- Wilhelm, M., et al. (2021). Deep learning boosts sensitivity of mass spectrometry-based immunopeptidomics. Nature Communications 12, 3346. [10.1038/s41467-021-23713-9](https://doi.org/10.1038/s41467-021-23713-9)
- PRIDE datasets [PXD010595](https://www.ebi.ac.uk/pride/archive/projects/PXD010595) and [PXD021013](https://www.ebi.ac.uk/pride/archive/projects/PXD021013) (Perez-Riverol, Y., et al. The PRIDE database resources in 2022. Nucleic Acids Research 50, D543-D552. [10.1093/nar/gkab1038](https://doi.org/10.1093/nar/gkab1038)).
