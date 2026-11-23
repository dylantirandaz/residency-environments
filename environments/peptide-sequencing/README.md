# Peptide Sequencing

An agent reads one tandem mass spectrum (MS/MS) of a chemically synthesised peptide and must give the peptide's amino-acid sequence. A mass spectrometer breaks many copies of one peptide into fragments and records the mass of each fragment and how much of it there was. The distances between fragment masses spell out the sequence, but peaks are missing, noisy or ambiguous, and several sequences can fit the same peaks. The spectra come from [ProteomeTools](https://www.proteometools.org/), where every peptide was made on a synthesiser, so the key is the sequence that was made, not a search engine's call. The one exception is oxidation: whether a methionine is oxidised is not part of the synthesis, and the key records it from the precursor mass and the search engine's call (see Key).

Each task is one MGF file, `spectrum.mgf`, in the sandbox working directory: the measured precursor m/z (`PEPMASS`), the precursor charge (`CHARGE`) and one `m/z intensity` line per peak. Nothing in the file names the peptide. The agent ends its reply with `Answer: PEPTIDESEQ`. The reward is 1 if the sequence equals the key, with I and L counted as the same residue, otherwise 0. One task is one spectrum with one answer.

Every task of the `tasks` config has the same prompt:

> The MGF file holds one tandem mass spectrum (MS/MS) of a synthetic peptide, recorded on an Orbitrap after HCD fragmentation: the precursor m/z (PEPMASS), the precursor charge (CHARGE) and one line per peak with its m/z and intensity. Every cysteine is carbamidomethylated (+57.021 Da), a methionine may be oxidised (+15.995 Da, written M(ox)), and there are no other modifications. Give the peptide's sequence in one-letter codes from the N- to the C-terminus; I and L count as the same residue.
>
> End your reply with a line of the form "Answer: PEPTIDESEQ".

Every row of the `hard` config, whatever its kind, has the same prompt with one more sentence before the answer line: "The spectrum may have few peaks, or may also hold fragment ions of a second peptide isolated together with this one; the answer is the peptide with the precursor m/z and charge given in the file." A second text part follows the prompt: "The spectrum is saved as spectrum.mgf in the working directory. Python 3 has Pillow and NumPy installed. The sandbox has no network." The prompt holds no image and no peaks. A file begins like this (a nonapeptide at charge 3, 459 peaks):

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

The dataset `tirandazdylan/peptide-sequencing` (CC0 1.0) is not on the Hugging Face Hub yet, so `DATASET_REVISION` in [`taskset.py`](peptide_sequencing/taskset.py) is `None`. Set it to the release commit after the upload. Until then, build the dataset with [`generators/peptide-sequencing`](../../generators/peptide-sequencing) and pass the build's `dataset` directory with `--env.taskset.dataset <work-dir>/dataset`. The build of 23 November 2026 is 670 MB. A `tasks` file is 3.8 kB at the median and 14.5 kB at most, with 60 to 790 peaks (median 206); a `hard` file has 47 to 1,208 peaks (median 346) and is at most 21.7 kB.

Two configs share one split:

- `tasks` (default): every spectrum that passes the rules below and that no guess in the listed policies passes (see Baselines for the policies and Limitations for the guesses outside them).

- `hard`: rows that two cheap programs both miss at top-5 (a spectrum-graph de novo program, and the same program's 20 best paths re-ranked by fragment evidence), of three kinds (column `variant`):

  - `none` (plain): the tasks of `tasks` with a peptide of at least 15 residues, unchanged.
  - `sparse`: a derived spectrum. The N most intense peaks of a `tasks` spectrum, N drawn per row from 47 to 84, the 10th to 25th percentile of the peak counts of all 1,629,860 source spectra of the CC0 pools with charge 2 or 3 and 7 to 25 residues.
  - `coisolated`: a summed real spectrum. A `tasks` spectrum plus the spectrum of another `tasks` peptide of the same charge and split, from another group, whose precursor m/z lies from 1.0 m/z below the target's (inclusive) to 1.0 m/z above it (exclusive; the source records no isolation window) and whose mass differs by more than 10 ppm. The partner is scaled to a share of the target's total ion current drawn per row from 0.3 to 1.0; peaks of the two closer than 20 ppm merge into one (summed intensity, the stronger peak's m/z). `PEPMASS` and `CHARGE` stay the target's.

  A variant comes from a `tasks` row of at least 11 residues whose peptide (case) has no plain `hard` row, at most one per case, with the kind chosen by a seeded hash of the case. It keeps the split, group and key of its source row (`source_task_id`; co-isolated rows also carry `partner_task_id` and `partner_ratio`, which neither the prompt nor the file shows). A variant is kept only if the shipped peaks fix the key: every peptide bond has a b or y ion (singly or doubly charged) within 20 ppm, and for a co-isolated row that peak matches no fragment of the partner; and the key is strictly first, by the re-ranker's evidence order, among every adjacent swap, every 1-3 residue replacement of the same mass and the program's 50 best paths. It is dropped if either cheap program solves it at top-5. The guess filters of `tasks` find nothing among the variants. `hard` is a filter on two programs, not a measure of difficulty (see Baselines and Limitations).

| Config  | Split      |   Tasks | Cases (peptides) |  Groups | Oxidised | Charge 3 |
| ------- | ---------- | ------: | ---------------: | ------: | -------: | -------: |
| `tasks` | train      | 126,410 |          117,692 |  87,414 |   18,946 |   32,074 |
| `tasks` | validation |  15,798 |           14,716 |  10,964 |    2,436 |    3,998 |
| `tasks` | test       |  15,806 |           14,740 |  10,813 |    2,326 |    4,200 |
| `tasks` | all        | 158,014 |          147,148 | 109,191 |   23,708 |   40,272 |
| `hard`  | train      |  19,125 |           18,708 |  15,766 |    3,410 |    9,412 |
| `hard`  | validation |   2,447 |            2,407 |   2,053 |      431 |    1,146 |
| `hard`  | test       |   2,401 |            2,360 |   1,955 |      393 |    1,254 |
| `hard`  | all        |  23,973 |           23,475 |  19,774 |    4,234 |   11,812 |

| `hard` rows by kind | train | validation |  test |    all |
| ------------------- | ----: | ---------: | ----: | -----: |
| plain               | 8,618 |      1,081 | 1,116 | 10,815 |
| sparse              | 1,228 |        161 |   140 |  1,529 |
| co-isolated         | 9,279 |      1,205 | 1,145 | 11,629 |

A case is a peptide with I written as L, without its oxidation; an oxidised and an unoxidised form of one peptide are two tasks of one case. Peptides by type in the `tasks` test split: tryptic 6,850, HLA class I 6,280, HLA class II 1,638, LysN 900, AspN 138. In the `hard` test split: tryptic 1,179, HLA class II 630, LysN 292, HLA class I 267 and AspN 33 (all HLA class I rows are variants: those peptides have at most 13 residues in this dataset). Plain `hard` peptides have 15 to 25 residues (median 16), variant rows 11 to 20 (median 12).

The test split has more than 1,000 tasks, so the benchmark is the first 1,000 test tasks by `rank` (`-n 1000`, the `num_examples` in `pyproject.toml`). The rest of the split is available through a larger `-n`. `hard` has a seeded order of its own that mixes the kinds, so `--env.taskset.config hard -n 1000` is the first 1,000 of the 2,401 hard test rows (483 plain, 55 sparse, 462 co-isolated); `-n 2401` runs them all.

- **Source.** ProteomeTools Parts II and III: PRIDE [PXD010595](https://www.ebi.ac.uk/pride/archive/projects/PXD010595) and [PXD021013](https://www.ebi.ac.uk/pride/archive/projects/PXD021013), listed by the PRIDE API as "Creative Commons Public Domain (CC0)". The spectra were read from the Hugging Face parquet copy [`InstaDeepAI/ms_proteometools`](https://huggingface.co/datasets/InstaDeepAI/ms_proteometools) at commit `ffde6e4a2925f94dc28c87e33917db19a28f5869`, with each source file pinned by SHA-256. That copy's licence tag is `other: embl-ebi-terms-of-use`; the CC0 status comes from PRIDE. Part I (PXD004732, EBI terms of use) is excluded, including the CC0 re-runs of its first and second pools, which the copy cannot tell apart from Part I.
- **Key.** The synthesised sequence, `M(ox)` for an oxidised methionine. Cysteine always carries carbamidomethylation. The amino-acid sequence is the synthesised one, which is experimental ground truth. The oxidation state is not: no synthesis step makes `M(ox)`, so for the 23,708 tasks (15.0%) whose key has `M(ox)`, the oxidation is inferred from the precursor mass, and which methionine is oxidised comes from the source's search-engine identification of the spectrum. A key with two methionines and one `M(ox)` therefore carries that site call. A spectrum is only as good as its fragmentation: the uniqueness rule below keeps spectra where the key explains the peaks better than the alternatives it searched.
- **Spectrum rules.** Charge 2 or 3, 7 to 25 residues, no modification but `M(ox)`, at least 60 peaks, a measured precursor m/z within 10 ppm of the key's, and b and y ions matching at least as many peaks as c and z ions (so the prompt's "HCD" is true). The copy's `precursor_recalibrated_mz` is not used: it equals the key's theoretical m/z within 0.03 ppm and would reveal the composition. `PEPMASS` is the raw measured value.
- **Uniqueness.** Fragment ions are b, a and y (singly charged) and, at charge 3, doubly charged b and y, matched to peaks at 20 ppm. A spectrum is rejected if another sequence within 20 ppm of the precursor mass matches at least as many ions, at least as much intensity and leaves no more bonds without a matched ion. The bond count is part of the rule because replacing N by GG or Q by AG adds a bond and keeps every ion, which would reject every peptide with N or Q. An independent search of the whole test split found that the literal rule (ions and intensity only) would reject 8,186 of 15,806 tasks (51.8%): all 7,806 peptides with N or Q and 380 of the 8,000 others (4.75%). This is a documented deviation from the literal specification. The search covers every adjacent swap, every replacement of 1 to 3 consecutive residues by 1 to 3 others of the same mass, and the 10 best paths of the de novo program. One spectrum is kept per peptide.
- **Groups and splits.** Peptides that share a stretch of 7 residues (I as L, `M(ox)` as M) form a group, and no group is in two splits. Groups in seeded order fill test and validation to 10% of the tasks each; the rest go to train. The largest group has 195 tasks.
- **Guessable spectra are dropped, in every split.** A spectrum goes if the most common train sequence of its length and 1 Da precursor bin passes (other groups only, for train rows), or if a guess that knows the residues but not their order passes (the residues sorted up or down, either with K and R last, or every ordering when there are at most five). The prior dropped 0 and the composition guess 124.
- **Memory risk.** `memory_risk` flags 506 tasks (38 in test) whose peptide lies in the canonical sequence of one of the 50 human genes with the most PubMed records. They are flagged, not dropped.

| Step                                                                                  | Spectra or peptides |
| ------------------------------------------------------------------------------------- | ------------------: |
| source spectra                                                                        |           2,655,403 |
| removed: pool from ProteomeTools Part I                                               |             870,677 |
| removed: charge not 2 or 3                                                            |             152,195 |
| removed: fewer than 60 peaks                                                          |             247,273 |
| removed: length outside 7-25                                                          |               2,671 |
| removed: measured precursor more than 10 ppm off                                      |             144,487 |
| removed: c/z ions dominate                                                            |               1,360 |
| candidate spectra (434,314 peptides)                                                  |           1,236,740 |
| tested for uniqueness                                                                 |             836,752 |
| rejected: an adjacent swap explains the peaks as well                                 |             608,576 |
| rejected: a 1-3 residue replacement explains them as well                             |              64,905 |
| rejected: a de novo path explains them as well                                        |               2,844 |
| unique (accepted)                                                                     |             160,427 |
| peptides after one spectrum per peptide across files                                  |             158,138 |
| dropped: mass-bin prior passes                                                        |                   0 |
| dropped: composition-only guess passes                                                |                 124 |
| tasks (`tasks` config)                                                                |             158,014 |
| left out of `hard`: fewer than 15 residues                                            |             143,426 |
| left out of `hard`: 15 or more residues, a filter program has the key in its top five |               3,773 |
| plain rows (`hard` config)                                                            |              10,815 |

The variant rows of `hard`, from the 46,779 cases of at least 11 residues with no plain `hard` row (all splits):

| Variant step                                        | Sparse | Co-isolated |
| --------------------------------------------------- | -----: | ----------: |
| cases (kind chosen by seeded hash)                  | 23,335 |      23,444 |
| no more peaks than N / no partner in the window     |     65 |          11 |
| a bond without a b or y ion (of its own)            | 14,133 |       3,165 |
| a filter program solves it at top-5                 |  5,800 |       4,809 |
| another sequence explains the shipped peaks as well |  1,808 |       3,830 |
| kept                                                |  1,529 |      11,629 |

A co-isolated row tries up to 3 partners in seeded order (the median target has 190 candidates in its window) and keeps the first that passes; the counts above are by the last partner tried. The minimum source length is the largest from 10 to 15 that leaves at least 1,000 variant test rows:

| Minimum length | Cases, test | Sparse kept, test | Co-isolated kept, test | Variant rows, test | Variant rows, all splits |
| -------------: | ----------: | ----------------: | ---------------------: | -----------------: | -----------------------: |
|             10 |       7,039 |               183 |                  1,621 |              1,804 |                   18,346 |
|      11 (used) |       4,810 |               140 |                  1,145 |              1,285 |                   13,158 |
|             12 |       3,060 |                95 |                    771 |                866 |                    8,710 |
|             13 |       1,889 |                52 |                    471 |                523 |                    5,392 |
|             14 |       1,073 |                23 |                    289 |                312 |                    3,038 |
|             15 |         388 |                10 |                     94 |                104 |                      940 |

Real lower-quality spectra of the same precursor do exist in the source (other scans of the same peptide and charge), and a sparse row would ideally be one of them. On the source's test file, 1,501 of 3,183 eligible peptides have such a spectrum with fewer peaks than the task's, but in a sample of 600 eligible peptides only 41 had one that passes the variant rules, with a median of 162 peaks (above the source median of 147) and none at or below the 10th percentile. They are replicate scans, not sparse spectra, so the sparse rows are derived from the task's own peaks instead.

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
# the hard benchmark: the first 1,000 of the 2,401 hard test rows (plain, sparse and co-isolated)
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

No model evaluation has been published for these tasks. Every number below is the pass rate of a fixed policy or a script under this environment's scorer, recomputed from the built dataset by [`scripts/peptide-sequencing/baselines.py`](../../scripts/peptide-sequencing/baselines.py), with 95% intervals clustered by `case_id`. The two prior policies use train tasks only, and the build drops every task the length-and-mass-bin prior or a sorted composition passes, so those rows read 0 by construction. The random-order rows are exact expectations for a guesser told the residues.

Two programs read the task file and define `hard` (filters): a short spectrum-graph dynamic program ([`denovo.py`](../../generators/peptide-sequencing/denovo.py)), and the same program's 20 best paths re-ordered by fragment evidence (fewest bonds without a matched ion, then most matched ions, then most matched intensity). Every `hard` row is one both miss at top-5, so their rows read 0 there. A third, stronger program is held out of the filter: the same program's 50 best paths re-ranked the same way. It was run on the 24,554 tasks of at least 12 residues that both filters miss and on every variant row, so it reads `not run` on the full `tasks` splits. On a variant row it solves the task exactly when the key is among its 50 paths, because the build requires the key to be strictly first by that evidence order. The baseline script and the stored flags agree on every row.

| policy                                                           | test (15,806)        | all splits (158,014) | hard test (2,401)    | hard all splits (23,973) |
| ---------------------------------------------------------------- | -------------------- | -------------------- | -------------------- | ------------------------ |
| mass-bin prior, told the length (pass@1)                         | 0.00% (0.00-0.00)    | 0.00% (0.00-0.00)    | 0.00% (0.00-0.00)    | 0.00% (0.00-0.00)        |
| mass-bin prior, told the length (pass@5)                         | 0.00% (0.00-0.00)    | 0.00% (0.00-0.00)    | 0.00% (0.00-0.00)    | 0.00% (0.00-0.00)        |
| precursor-mass lookup in train, 20 ppm (pass@1)                  | 0.00% (0.00-0.00)    | 0.00% (0.00-0.00)    | 0.00% (0.00-0.00)    | 0.00% (0.00-0.00)        |
| precursor-mass lookup in train, 20 ppm (pass@5)                  | 0.00% (0.00-0.00)    | 0.00% (0.00-0.00)    | 0.00% (0.00-0.00)    | 0.00% (0.00-0.00)        |
| composition told, random order (pass@1, expected)                | 0.01% (0.01-0.01)    | 0.01% (0.01-0.01)    | 0.00% (0.00-0.00)    | 0.00% (0.00-0.00)        |
| composition told, random order (pass@5, expected)                | 0.04% (0.04-0.04)    | 0.04% (0.04-0.04)    | 0.00% (0.00-0.00)    | 0.00% (0.00-0.00)        |
| composition told, four sorted orders (pass@4)                    | 0.00% (0.00-0.00)    | 0.00% (0.00-0.00)    | 0.00% (0.00-0.00)    | 0.00% (0.00-0.00)        |
| filter: de novo program (pass@1)                                 | 40.04% (39.26-40.83) | 40.17% (39.92-40.42) | 0.00% (0.00-0.00)    | 0.00% (0.00-0.00)        |
| filter: de novo program (pass@5)                                 | 59.10% (58.31-59.90) | 59.67% (59.42-59.92) | 0.00% (0.00-0.00)    | 0.00% (0.00-0.00)        |
| filter: program top 20 re-ranked by fragment evidence (pass@1)   | 65.36% (64.60-66.12) | 65.56% (65.32-65.80) | 0.00% (0.00-0.00)    | 0.00% (0.00-0.00)        |
| filter: program top 20 re-ranked by fragment evidence (pass@5)   | 71.50% (70.77-72.23) | 71.69% (71.46-71.92) | 0.00% (0.00-0.00)    | 0.00% (0.00-0.00)        |
| held out: program top 50 re-ranked by fragment evidence (pass@1) | not run              | not run              | 14.87% (13.44-16.29) | 14.13% (13.69-14.57)     |
| held out: program top 50 re-ranked by fragment evidence (pass@5) | not run              | not run              | 15.08% (13.64-16.51) | 14.38% (13.94-14.83)     |

Pass rates under the environment's scorer, with 95% intervals clustered by `case_id`. The two prior policies use train tasks only (train tasks are judged against other groups), and the build drops every task the length-and-mass-bin prior or a sorted composition passes, so those rows read 0 by construction. The random-order rows are exact expectations for a guesser told the residues. The `hard` config holds the tasks of at least 15 residues and the sparse and co-isolated rows that both filter programs miss at top-5, so their rows read 0 there. The held-out program (50 paths re-ranked) is not part of the filter; it was run only on the long tasks both filters miss and on the variant rows, so it reads `not run` on the full splits.

The `hard` cutoff L. Each row counts the tasks of at least L residues that both filter programs miss at top-5; the pass rates of the two filters are on the test tasks of at least L residues, and those of the held-out program on that row's `hard` set. The build uses the largest L that leaves at least 1,000 `hard` test tasks.

| L         | hard train | hard validation | hard test | test tasks >= L | program pass@5       | re-ranked pass@5     | held out pass@5, hard test | held out pass@5, hard all |
| --------- | ---------- | --------------- | --------- | --------------- | -------------------- | -------------------- | -------------------------- | ------------------------- |
| 12        | 19,648     | 2,413           | 2,493     | 4,401           | 31.20% (29.79-32.61) | 43.29% (41.78-44.80) | 13.52% (12.17-14.86)       | 13.92% (13.48-14.36)      |
| 13        | 15,601     | 1,927           | 1,987     | 3,142           | 25.46% (23.90-27.03) | 36.73% (34.99-38.46) | 11.27% (9.88-12.66)        | 11.98% (11.52-12.43)      |
| 14        | 12,142     | 1,505           | 1,525     | 2,260           | 21.55% (19.81-23.29) | 32.48% (30.50-34.46) | 10.10% (8.58-11.61)        | 10.78% (10.28-11.27)      |
| 15 (used) | 8,618      | 1,081           | 1,116     | 1,542           | 18.16% (16.17-20.14) | 27.56% (25.27-29.86) | 9.50% (7.77-11.23)         | 9.51% (8.96-10.07)        |
| 16        | 5,282      | 677             | 700       | 915             | 14.64% (12.31-16.98) | 23.50% (20.68-26.31) | 7.57% (5.62-9.53)          | 7.84% (7.19-8.49)         |
| 17        | 3,466      | 431             | 458       | 572             | 13.11% (10.30-15.92) | 19.93% (16.59-23.27) | 6.77% (4.47-9.07)          | 6.59% (5.85-7.33)         |
| 18        | 2,075      | 252             | 295       | 353             | 10.48% (7.24-13.72)  | 16.43% (12.47-20.39) | 6.10% (3.38-8.83)          | 4.96% (4.13-5.79)         |

The `hard` config by kind of row: plain long spectra, sparse spectra (the source task's most intense peaks) and co-isolated spectra (the source task summed with another peptide's spectrum). All three programs run on each row's own file.

| policy                                                           | plain test (1,116) | plain all splits (10,815) | sparse test (140)    | sparse all splits (1,529) | coisolated test (1,145) | coisolated all splits (11,629) |
| ---------------------------------------------------------------- | ------------------ | ------------------------- | -------------------- | ------------------------- | ----------------------- | ------------------------------ |
| mass-bin prior, told the length (pass@1)                         | 0.00% (0.00-0.00)  | 0.00% (0.00-0.00)         | 0.00% (0.00-0.00)    | 0.00% (0.00-0.00)         | 0.00% (0.00-0.00)       | 0.00% (0.00-0.00)              |
| mass-bin prior, told the length (pass@5)                         | 0.00% (0.00-0.00)  | 0.00% (0.00-0.00)         | 0.00% (0.00-0.00)    | 0.00% (0.00-0.00)         | 0.00% (0.00-0.00)       | 0.00% (0.00-0.00)              |
| precursor-mass lookup in train, 20 ppm (pass@1)                  | 0.00% (0.00-0.00)  | 0.00% (0.00-0.00)         | 0.00% (0.00-0.00)    | 0.00% (0.00-0.00)         | 0.00% (0.00-0.00)       | 0.00% (0.00-0.00)              |
| precursor-mass lookup in train, 20 ppm (pass@5)                  | 0.00% (0.00-0.00)  | 0.00% (0.00-0.00)         | 0.00% (0.00-0.00)    | 0.00% (0.00-0.00)         | 0.00% (0.00-0.00)       | 0.00% (0.00-0.00)              |
| composition told, random order (pass@1, expected)                | 0.00% (0.00-0.00)  | 0.00% (0.00-0.00)         | 0.00% (0.00-0.00)    | 0.00% (0.00-0.00)         | 0.00% (0.00-0.00)       | 0.00% (0.00-0.00)              |
| composition told, random order (pass@5, expected)                | 0.00% (0.00-0.00)  | 0.00% (0.00-0.00)         | 0.00% (0.00-0.00)    | 0.00% (0.00-0.00)         | 0.00% (0.00-0.00)       | 0.00% (0.00-0.00)              |
| composition told, four sorted orders (pass@4)                    | 0.00% (0.00-0.00)  | 0.00% (0.00-0.00)         | 0.00% (0.00-0.00)    | 0.00% (0.00-0.00)         | 0.00% (0.00-0.00)       | 0.00% (0.00-0.00)              |
| filter: de novo program (pass@1)                                 | 0.00% (0.00-0.00)  | 0.00% (0.00-0.00)         | 0.00% (0.00-0.00)    | 0.00% (0.00-0.00)         | 0.00% (0.00-0.00)       | 0.00% (0.00-0.00)              |
| filter: de novo program (pass@5)                                 | 0.00% (0.00-0.00)  | 0.00% (0.00-0.00)         | 0.00% (0.00-0.00)    | 0.00% (0.00-0.00)         | 0.00% (0.00-0.00)       | 0.00% (0.00-0.00)              |
| filter: program top 20 re-ranked by fragment evidence (pass@1)   | 0.00% (0.00-0.00)  | 0.00% (0.00-0.00)         | 0.00% (0.00-0.00)    | 0.00% (0.00-0.00)         | 0.00% (0.00-0.00)       | 0.00% (0.00-0.00)              |
| filter: program top 20 re-ranked by fragment evidence (pass@5)   | 0.00% (0.00-0.00)  | 0.00% (0.00-0.00)         | 0.00% (0.00-0.00)    | 0.00% (0.00-0.00)         | 0.00% (0.00-0.00)       | 0.00% (0.00-0.00)              |
| held out: program top 50 re-ranked by fragment evidence (pass@1) | 9.05% (7.36-10.74) | 8.97% (8.43-9.51)         | 36.43% (28.43-44.43) | 38.72% (36.28-41.16)      | 17.90% (15.68-20.13)    | 15.70% (15.04-16.36)           |
| held out: program top 50 re-ranked by fragment evidence (pass@5) | 9.50% (7.77-11.23) | 9.51% (8.96-10.07)        | 36.43% (28.43-44.43) | 38.72% (36.28-41.16)      | 17.90% (15.68-20.13)    | 15.71% (15.05-16.37)           |

The filter programs by peptide type and length:

| tasks             | test n | test pass@1          | test pass@5          | test re-ranked pass@5 | all n  | all pass@5           | all re-ranked pass@5 |
| ----------------- | ------ | -------------------- | -------------------- | --------------------- | ------ | -------------------- | -------------------- |
| coisolated        | 0      | n/a                  | n/a                  | n/a                   | 0      | n/a                  | n/a                  |
| none              | 0      | n/a                  | n/a                  | n/a                   | 0      | n/a                  | n/a                  |
| sparse            | 0      | n/a                  | n/a                  | n/a                   | 0      | n/a                  | n/a                  |
| type AspN         | 138    | 23.91% (16.72-31.11) | 36.23% (28.08-44.38) | 47.10% (38.69-55.51)  | 1,525  | 37.90% (35.41-40.39) | 46.95% (44.39-49.51) |
| type HLA class I  | 6,280  | 44.89% (43.63-46.14) | 66.39% (65.19-67.58) | 80.13% (79.12-81.14)  | 63,931 | 66.96% (66.59-67.33) | 80.13% (79.81-80.44) |
| type HLA class II | 1,638  | 20.15% (18.19-22.10) | 33.39% (31.10-35.69) | 45.24% (42.82-47.66)  | 14,763 | 33.61% (32.84-34.38) | 44.87% (44.06-45.68) |
| type LysN         | 900    | 30.78% (27.65-33.91) | 46.56% (43.13-49.98) | 57.22% (53.84-60.60)  | 8,654  | 45.99% (44.90-47.08) | 57.12% (56.03-58.20) |
| type tryptic      | 6,850  | 41.90% (40.68-43.11) | 60.69% (59.48-61.89) | 72.23% (71.12-73.35)  | 69,141 | 60.69% (60.31-61.07) | 71.99% (71.64-72.34) |
| length 7-9        | 7,139  | 54.45% (53.26-55.63) | 77.43% (76.44-78.43) | 88.46% (87.70-89.21)  | 72,571 | 77.24% (76.92-77.55) | 88.07% (87.83-88.31) |
| length 10-12      | 5,525  | 36.00% (34.70-37.30) | 54.55% (53.20-55.91) | 69.36% (68.10-70.61)  | 54,806 | 55.48% (55.05-55.91) | 69.80% (69.40-70.20) |
| length 13-16      | 2,570  | 16.11% (14.65-17.57) | 28.21% (26.42-30.00) | 40.47% (38.51-42.42)  | 25,268 | 28.42% (27.85-28.99) | 39.99% (39.37-40.61) |
| length 17-25      | 572    | 6.82% (4.71-8.92)    | 13.11% (10.30-15.92) | 19.93% (16.59-23.27)  | 5,369  | 12.11% (11.22-12.99) | 18.89% (17.82-19.96) |

The task is solvable by a short program with no model, which is the point of the last table: a model that writes such a program, and checks its candidates against the peaks, has a large head start on `tasks`. On `hard`, the two filter programs score 0 by construction and the held-out wider search scores 15.1% of the test rows at top-5: 9.5% of the plain rows, 36.4% of the sparse rows and 17.9% of the co-isolated rows. The numbers say what scripts do, not what a language model can do.

## Limitations

- No model evaluation has been published for these tasks. The table above gives floors and scripted references, not difficulty estimates.
- The uniqueness search covers local replacements and the de novo program's paths, not every sequence of the right mass. A sequence far from the key that explains the peaks as well could exist and has not been ruled out.
- The rule follows the specification with no margin: the key must not lose to any alternative on ions, intensity and uncovered bonds. In 56,649 of the 158,014 tasks (`runner_up_close`; 5,731 of the 15,806 test tasks) the best alternative matches as many ions or more, leaves no more bonds uncovered, and loses only on matched intensity, by less than 5%. Those keys rest on small peaks, and two sequences that differ by one adjacent swap can both look right (for example `PRPSWTM(ox)APPR` and `PPRSWTM(ox)APPR`). Near ties are more common in `hard` (11,821 of its 23,973 rows, 1,200 of the 2,401 test rows), where long peptides offer more same-mass swaps such as `M(ox)N` and `TC`. A variant row's key must be strictly first by the re-ranker's order (fewer uncovered bonds, then more ions, then more intensity), so it can also win on intensity alone. Filter on the column for a stricter set.
- The rule favours clean spectra with a fragment for nearly every bond. The tasks are a cleaner subset of the source: 64% of candidate peptides (276,176 of 434,314) found no unique spectrum, and long and non-tryptic peptides pass less often.
- `hard` is a filter on two cheap programs (and, for plain rows, on length). A wider search by the same program, held out of the filter, still solves 15.1% of the `hard` test rows at top-5 (36.4% of the sparse ones; see Baselines), because the build only admits spectra whose key explains nearly every bond, and every variant row has an ion for every bond. Plain `hard` rows have 15 or more residues and so no HLA class I peptide; those come in only as variant rows.
- Sparse rows are derived, not recorded. Keeping a spectrum's most intense peaks keeps its strongest backbone ions, so a sparse row is cleaner than a real low-abundance spectrum of the same peak count, and only spectra with an ion for every bond among those peaks qualify (1,529 of 23,335 candidates). Sparse rows are therefore few: 140 of the 2,401 test rows.
- Co-isolated rows sum two spectra recorded in separate scans. A real co-isolation shares ion statistics, charge competition and isotope envelopes, which a sum does not reproduce, and the 1.0 m/z window is a stated choice, not the instrument's setting. The partner is another task of the dataset (in the same split), so its spectrum also appears on its own in `tasks`.
- The kinds can be told apart from the file: a co-isolated file holds more peaks than a plain one (median 470 against 247 for plain `hard` rows), a sparse one 47 to 84 (median 72). The prompt is the same for all `hard` rows.
- `memory_risk` flags peptides of 50 well-studied human proteins; other peptides could also be completed from memory of protein sequences. Tryptic and isoform peptides come from the whole human proteome, so a model that knows the proteome has an advantage the flag does not capture.
- Fragmentation is HCD, but the copy has no method column. Spectra where c and z ions dominate are dropped and the 20 ppm matching removes ion-trap readouts; some collision-energy variation remains.
- The ground truth is the synthesised sequence plus an inferred oxidation call (see Key). A model that finds the right residues and puts `M(ox)` on the wrong methionine, or leaves it off, scores 0.
- No-guess claim: the policies listed under Baselines (length-and-mass prior, mass lookup, sorted and few-order composition guesses) pass 0 tasks by construction. A later check with other orderings of the right residues (sorted with I and L kept apart, K and R last in either order) finds 6 train tasks that a sorted guess solves (`YVNIIKILL`, `ELLQVRK`, `EFLYYRK`, `MMQSWRK`, `EEEEAKR`, `SLFEDKR`) and none in validation or test. They were not removed.
- The uniqueness test ran on the unrounded float32 peaks of the source, and the task file holds the same peaks rounded to 5 decimals. A fragment ion that sits within 0.01 ppm of the 20 ppm cutoff can flip. An independent re-run of the rule on the file text rejected 2 of the 15,806 test tasks (0.013%); a similar share is expected in the other splits. The `dp_*` and `rerank_*` flags, and so `hard`, are computed on the file text, so a script run on the task file gets the same answers.
- The answer is the sequence alone. N- and C-terminal groups, other modifications and isobaric differences other than I and L are not part of the task.
- Tasks of one case (oxidised and unoxidised forms) and of one group (peptides that share 7 residues) are not independent; intervals are clustered by case.
- A research benchmark, not a proteomics tool.

## Citation

Code [Apache-2.0](LICENSE); data CC0 1.0 (PRIDE). Cite the ProteomeTools papers and the PRIDE datasets:

- Zolg, D. P., et al. (2017). Building ProteomeTools based on a complete synthetic human proteome. Nature Methods 14, 259-262. [10.1038/nmeth.4153](https://doi.org/10.1038/nmeth.4153)
- Gessulat, S., et al. (2019). Prosit: proteome-wide prediction of peptide tandem mass spectra by deep learning. Nature Methods 16, 509-518. [10.1038/s41592-019-0426-7](https://doi.org/10.1038/s41592-019-0426-7)
- Wilhelm, M., et al. (2021). Deep learning boosts sensitivity of mass spectrometry-based immunopeptidomics. Nature Communications 12, 3346. [10.1038/s41467-021-23713-9](https://doi.org/10.1038/s41467-021-23713-9)
- PRIDE datasets [PXD010595](https://www.ebi.ac.uk/pride/archive/projects/PXD010595) and [PXD021013](https://www.ebi.ac.uk/pride/archive/projects/PXD021013) (Perez-Riverol, Y., et al. The PRIDE database resources in 2022. Nucleic Acids Research 50, D543-D552. [10.1093/nar/gkab1038](https://doi.org/10.1093/nar/gkab1038)).
