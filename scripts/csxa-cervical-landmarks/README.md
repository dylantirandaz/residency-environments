# csxa-cervical-landmarks scripts

Support code for the `csxa-cervical-landmarks` environment that is not part of the installable package.

| Script         | What it does                                                                                   |
| -------------- | ---------------------------------------------------------------------------------------------- |
| `baselines.py` | Recomputes every baseline of the environment README and the dataset card from a built dataset. |
| `report.py`    | Summarizes `eval` runs: pass rate and pass@k with 95% intervals clustered by person.           |

```bash
uv run scripts/csxa-cervical-landmarks/baselines.py --dataset ~/csxa-build/dataset --work-dir ~/csxa-build \
    --json baselines.json --markdown baselines.md
uv run scripts/csxa-cervical-landmarks/report.py outputs/<run-dir> [--base outputs/<base-run-dir>]
```

`baselines.py` needs the dataset (the cross-fitted rows also read its `build_report.json`) and, for the repeat-annotation reference only, the build's work directory with its download cache. It writes every guess as an `Answer:` reply and scores it with the environment's scorer, which passes a task only when all 23 keypoints are within tolerance, on the test split and on the whole dataset:

- Blind shapes, held out: the mean and median shape of the train and validation keys, in image-normalised coordinates and in mm from the image centre (pass@1), and 5 k-means shapes in each space (pass@1 and pass@5), applied to the test split. They play no part in building the dataset.
- Blind shapes, cross-fitted: the 14 fold shapes the build's guessable-case filter used, each applied to its own held-out fold. The build drops every case one of them passes, so their pass rate is 0 by construction; the mean and largest number of keypoints within tolerance show how far they are.
- Two-point oracle: the cross-fitted mean shape in mm placed with the similarity transform that maps its C2 centroid and C7 posterior-inferior corner (`C7-BR`) onto the true points, scored at 19 to 23 of 23. Not a blind policy; it is the floor the round-3 threshold rule tests a lenient config against.
- Per-keypoint hit rates of the held-out blind mean shape (test) and of the oracle (all tasks).
- Repeat annotations: CSXA holds some radiographs twice under two ids, each annotated; the build keeps one. The second image of each pair is registered onto the first by phase correlation (translation only, either grey-scale polarity), its key shifted and scored against the first key. Pairs that do not register (another zoom) are left out. Both annotations probably come from the same team, so this is an upper bound for an independent expert.

No model is involved: every number is the pass rate of a fixed policy or of a second annotation.

`report.py` reads the `traces.jsonl` of each run directory. It prints the run as a whole and split by grey scale (`inverted`: the capture shows bone dark, which the prompt states). A row gives the tasks, people and rollouts, the pass rate with a 95% interval, the share of rollouts with at least 21 of 23 keypoints within tolerance (a lenient rule that was measured and not shipped), the median keypoints within tolerance, the median mean error in mm, the share with the C2 centroid within tolerance, the share of replies that parsed and the errored rollouts. With several rollouts per task it adds the share of mixed tasks and a pass@k table (Chen et al., 2021). The intervals treat people (`case_id`) as the sampled units; every person has one task. A rollout that hit the provider's image cap counts as failed. With `--base` it compares each run with a base run task by task.
