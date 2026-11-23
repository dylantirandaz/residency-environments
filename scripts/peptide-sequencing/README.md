# peptide-sequencing scripts

Support code for the `peptide-sequencing` environment that is not part of the installable package.

| Script         | What it does                                                                                   |
| -------------- | ---------------------------------------------------------------------------------------------- |
| `baselines.py` | Recomputes every baseline of the environment README and the dataset card from a built dataset. |
| `report.py`    | Summarizes `eval` runs: pass rate and pass@k with 95% intervals clustered by peptide.          |

```bash
uv run scripts/peptide-sequencing/baselines.py --dataset ~/peptide-sequencing/dataset \
    --json baselines.json --markdown baselines.md
uv run scripts/peptide-sequencing/report.py outputs/<run-dir> [--base outputs/<base-run-dir>]
```

`baselines.py` needs only the dataset and `generators/peptide-sequencing/denovo.py`. Every policy reads only what a task shows (the MGF file) or the train split, and every answer is judged by the environment's scorer. It reports the test split and the whole dataset of both configs, with 95% intervals clustered by `case_id`:

- Blind policies: the five most common train sequences of the task's length in its 1 Da precursor bin (train tasks are judged against other groups' train tasks), the five train sequences closest in mass to the precursor within 20 ppm, and a guesser told the residues but not their order, as the exact expected pass rate of uniform random orderings (1 and 5 of the distinct orderings) and as the four sorted orderings the build's filter tries.
- The two programs behind the `hard` filter, run on the task file: the cheap de novo program, top-1 and top-5, and its 20 best paths re-ranked by fragment evidence (fewest bonds without a matched ion, then most matched ions, then most matched intensity), top-1 and top-5, by peptide type and by length. The script counts any task where its answer differs from the stored `dp_rank`, `rerank_rank` or `hard` flag (`flag_disagreements`) instead of failing.
- Held out of the `hard` filter: the program's 50 best paths re-ranked the same way, top-1 and top-5. It runs only on the tasks of at least 12 residues that both filter programs miss, so it is reported on `hard` and not on the full splits.
- The sweep of the `hard` length cutoff L from 12 to 18: the plain `hard` tasks per split, the two filters' top-5 pass rates on the test tasks of at least L residues, and the held-out program's top-5 pass rate on each L's plain `hard` set.
- Every policy above on the rows of the `hard` config, in total and per kind (plain, sparse, co-isolated). All three programs run on each variant row's own file; a variant that a filter program solves is counted in `flag_disagreements`.

It takes about two hours on two workers: the filter programs on every task, the held-out program on about 25,000 long unsolved tasks, then all three programs on the 13,158 variant rows. No model is involved: every number is the pass rate of a fixed policy or a script.

`report.py` reads the `traces.jsonl` of each run directory. It prints the run as a whole and split by what the two filter programs find: the cheap program's top-1 (`dp_rank` 1), its top-5 (ranks 2 to 5), the re-ranker's top-5 only (`dp_rank` 0, `rerank_rank` 1 to 5), both missing on a peptide shorter than the `hard` cutoff, and the rows of the `hard` config by kind (`hard, plain`, `hard, sparse`, `hard, co-isolated`, from the `variant` field). A row gives the tasks, peptides and rollouts, the pass rate with a 95% interval, the share of answers with the key's length, the mean residue identity, the share whose mass fits the precursor, the share of replies that parsed and the errored rollouts. With several rollouts per task it adds the share of mixed tasks and a pass@k table (Chen et al., 2021). The intervals treat peptides (`case_id`) as the sampled units, because an oxidised and an unoxidised form of one peptide are two tasks. With `--base` it compares each run with a base run task by task.
