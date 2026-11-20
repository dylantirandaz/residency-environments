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
- The cheap de novo program, top-1 and top-5, by peptide type and by length. It agrees with the `dp_rank` column except on the 26 tasks where rounding the peaks to the MGF text changes a path; the script counts them as `dp_rank_disagreements` instead of failing.
- Held out of the `hard` filter: the program's 20 best paths re-ranked by fragment evidence (fewest bonds without a matched ion, then most matched ions, then most matched intensity), top-1 and top-5.

It takes about 40 minutes on two workers. No model is involved: every number is the pass rate of a fixed policy or a script.

`report.py` reads the `traces.jsonl` of each run directory. It prints the run as a whole and split by the place of the key among the five answers of the cheap program (`dp_rank`: rank 1, ranks 2 to 5, and 0, the tasks of the `hard` config). A row gives the tasks, peptides and rollouts, the pass rate with a 95% interval, the share of answers with the key's length, the mean residue identity, the share whose mass fits the precursor, the share of replies that parsed and the errored rollouts. With several rollouts per task it adds the share of mixed tasks and a pass@k table (Chen et al., 2021). The intervals treat peptides (`case_id`) as the sampled units, because an oxidised and an unoxidised form of one peptide are two tasks. With `--base` it compares each run with a base run task by task.
