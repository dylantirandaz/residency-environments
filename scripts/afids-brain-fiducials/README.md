# afids-brain-fiducials scripts

Support code for the `afids-brain-fiducials` environment that is not part of the installable package.

| Script         | What it does                                                                                   |
| -------------- | ---------------------------------------------------------------------------------------------- |
| `baselines.py` | Recomputes every baseline of the environment README and the dataset card from a built dataset. |
| `report.py`    | Summarizes eval runs: pass rate and pass@k with 95% intervals clustered by subject.            |

```bash
uv run scripts/afids-brain-fiducials/baselines.py --dataset ~/afids-build/dataset \
    --json baselines.json --markdown baselines.md
uv run scripts/afids-brain-fiducials/report.py outputs/<run-dir> [--base outputs/<base-run-dir>]
```

`baselines.py` needs only the dataset (the counts before the guessable-case filter and the k sweep come from its `build_report.json`). It scores every policy with the environment's rule, all 32 fiducials within tolerance (`strict`), and shows lower thresholds for context. This is an evaluation set: only 72 subjects with AFIDs annotations have openly redistributable images, too few to train on, so every task is in `test`, and the test split and the whole dataset coincide.

- Blind shapes, leave one subject out: the mean shape (pass@1) and the mean plus 4 k-means shapes (pass@5) of the other tasks' keys, in crop voxels, relative to the head-mask centroid inside the crop, or relative to the head-mask centroid of the stored volume; each learnt from all other tasks and again from the tasks of the same source (the prompt's rater count tells the agent the source). All are blind: the crop and the head masks come from the image alone. These shapes use a different k-means seed from the build's guessable-case filter.
- Oracle-anchored shapes: the same shapes placed on the case's true fiducial centroid or its true AC. Not blind; they show how much of the task an average brain explains once one point is known.
- Human reference: each rater against the mean of the subject's other raters, per source and overall, and each rater against the key (an upper bound, since the rater is part of the key). The 4 placements the released ground truth leaves out (`rater_left_out`) are not scored and are not part of any mean.

No model is involved: every number is the pass rate of a fixed policy or a human placement, with a 95% Wilson interval. The model results so far, two 12-task pilots (0 of 12 each; median 19 and 13 of 32 fiducials within tolerance), are in the environment README.

`report.py` reads the `traces.jsonl` of each run directory. It prints the pass rate (all 32 fiducials within tolerance) for the whole run and separately for LHSCPD and SNSX tasks, with the median number of fiducials within tolerance, the median number of the 10 midline fiducials within tolerance, the median mean error in mm, the share of parsed replies and the errored rollouts. With several rollouts per task it adds the share of tasks with mixed results and unbiased pass@k (Chen et al., 2021). Intervals are cluster-robust normal intervals over subjects; every subject has one task, so they are ordinary intervals over tasks. With 69 tasks and pass rates near 0 they are crude, so read the counts too. A rollout that hit the provider's image cap counts as a failed rollout. `--base` compares each run with a base run on the tasks both finished.
