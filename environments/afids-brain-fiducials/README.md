# AFIDs Brain Fiducials

An agent gets one T1-weighted brain MRI volume and must place 32 anatomical fiducials in it: small, well-defined points such as the anterior and posterior commissures, the mammillary bodies, the corners of the lateral ventricles and the tips of the temporal and occipital horns. The fiducials are the AFIDs set ([Lau et al. 2019](https://doi.org/10.1002/hbm.24693)), placed by trained raters on two open datasets on OpenNeuro, LHSCPD ([ds004471](https://doi.org/10.18112/openneuro.ds004471.v1.0.1)) and SNSX ([ds004470](https://doi.org/10.18112/openneuro.ds004470.v1.0.1)), described by [Taha et al. 2023](https://doi.org/10.1038/s41597-023-02330-9).

**This is an evaluation set.** Only 72 subjects with AFIDs annotations have openly redistributable images (the HCP and OASIS AFIDs sets need data-use agreements), far too few to train on. All 69 tasks are in the `test` split; there is no train or validation split, and asking the taskset for one fails with a message that says so.

Each task is one subject. The volume is the NumPy file `brain_t1.npy` in the sandbox: uint8, 150 x 200 x 160 voxels of 1 mm, on a grid aligned with the scanner axes, with axis 0 towards the patient's right, axis 1 anterior and axis 2 superior. The prompt is text only. The agent ends its reply with `Answer: {"AC": [i, j, k], "PC": [i, j, k], ...}`, one JSON object that gives every fiducial's position in voxels of the array. A fiducial counts when it lies within its tolerance (3 to 7.5 mm) of the key, the mean of the raters' placements (5 raters for LHSCPD, 3 for SNSX; in 3 SNSX subjects one outlying placement is left out of the mean, as the prompt says without naming them). The reward is 1 only when all 32 count, else 0. One task is one volume with one answer.

Every task has this prompt; only the number of raters (5 for LHSCPD, 3 for SNSX) changes:

```text
This is a T1-weighted brain MRI volume, a uint8 array of shape 150 x 200 x 160 resampled to 1 mm isotropic voxels on a grid aligned with the scanner axes (the head may be tilted or rotated in it). Index i (axis 0) increases towards the patient's right, j (axis 1) towards anterior and k (axis 2) towards superior. Give the position of each of the 32 AFIDs anatomical fiducials below as voxel coordinates [i, j, k] of the array (fractional values allowed; one voxel is 1 mm). A fiducial counts as correct when it lies within its tolerance (Euclidean distance) of the reference position, the mean of <3 or 5> trained raters' placements (in a few cases one outlying placement was left out of the mean); the answer passes only when all 32 do.

The raters followed the AFIDs protocol (Lau et al. 2019), whose placement notes are quoted below. They first aligned the volume to the line through AC and PC, with the midline plane set by AC, PC and the superior interpeduncular fossa (or the intermammillary sulcus), so axial, coronal and sagittal refer to that AC-PC-aligned frame and [midline] fiducials lie on its mid-sagittal plane. Every placement was checked in all three views, and fiducials go at the boundary or edge of the structure.

Fiducials (abbreviation, name, the protocol's placement notes, tolerance):
- AC, anterior commissure [midline]. Place at the center of the commissure. Tolerance 3 mm.
- PC, posterior commissure [midline]. Place at the center of the commissure. Tolerance 3 mm.
- ICS, infracollicular sulcus [midline]. Inferior part of sulcus of inferior colliculi at the midline junction of inferior colliculi. Inferior most boundary of longitudinal intercollicular sulcus. Tolerance 3 mm.
- PMJ, pontomesencephalic junction [midline]. At the junction but because the junction tapers off gradually, choose the ventral/inferior/pontine side of the junction using the sagittal and coronal views (ventral here means inferior: the point lies inside the brainstem on the midline, not on its anterior surface). Tolerance 3.5 mm.
- SIPF, superior interpeduncular fossa [midline]. Most superior axial slice showing the interpeduncular fossa. Use coronal slice to help optimize location at boundary of 3rd ventricle and surrounding brain. Tolerance 3.5 mm.
- RSLMS, right superior lateral mesencephalic sulcus. Localize using axial slices; at boundary of CSF and brain. Use the coronal and sagittal views to optimize the location so that this point is in the angle created in all views. Tolerance 4 mm.
- LSLMS, left superior lateral mesencephalic sulcus. Localize using axial slices; at boundary of CSF and brain. Use the coronal and sagittal views to optimize the location so that this point is in the angle created in all views. Tolerance 4 mm.
- RILMS, right inferior lateral mesencephalic sulcus. Localize at junction between midbrain and pons first using axial slices. Refine positioning using sagittal view (at the change in angle of brainstem at the PMJ). Tolerance 5 mm.
- LILMS, left inferior lateral mesencephalic sulcus. Localize at junction between midbrain and pons first using axial slices. Refine positioning using sagittal view (at the change in angle of brainstem at the PMJ). Tolerance 4.5 mm.
- CUL, culmen [midline]. Place using the sagittal view on the mid-sagittal slice. Most superior point of cerebellar vermis; one of the vermian lobules. Tolerance 4.5 mm.
- IMS, intermammillary sulcus [midline]. Place using the sagittal view. Midpoint between the mamillary bodies; remember to place at the border of the grey matter. Tolerance 3 mm.
- RMB, right mammillary body. Place at the center of the mammillary body. Tolerance 3 mm.
- LMB, left mammillary body. Place at the center of the mammillary body. Tolerance 3 mm.
- PG, pineal gland [midline]. Place in the middle of gland (use all views to correctly place this point). Occasionally the pineal gland is calcified, which makes it more difficult to find the center of the gland. Be sure to scroll back and forth in all views to find the true center point regardless of asymmetry of calcifications. Tolerance 4 mm.
- RLVAC, right lateral aspect of frontal horn on coronal section of AC. Defined at same coronal slice as AC. Tolerance 7 mm.
- LLVAC, left lateral aspect of frontal horn on coronal section of AC. Defined at same coronal slice as AC. Tolerance 6.5 mm.
- RLVPC, right lateral aspect of frontal horn on coronal section of PC. Defined at same coronal slice as PC. Tolerance 5 mm.
- LLVPC, left lateral aspect of frontal horn on coronal section of PC. Defined at same coronal slice as PC. Tolerance 4.5 mm.
- GENU, genu of corpus callosum [midline]. Place using sagittal view. Optimize using coronal view as most anterior point of the corpus callosum on coronal slice. Tolerance 3.5 mm.
- SPLE, splenium of the corpus callosum [midline]. Place using sagittal view. Optimize using axial view as the inferior-most point on axial section. Tolerance 3.5 mm.
- RALTH, right anterolateral temporal horn. Place using coronal view as the anterior-most (and lateral) point of temporal horn. Choose a more ventral/inferior point on the coronal view. Place at the boundary of CSF and brain. Tolerance 4.5 mm.
- LALTH, left anterolateral temporal horn. Place using coronal view as the anterior-most (and lateral) point of temporal horn. Choose a more ventral/inferior point on the coronal view. Place at the boundary of CSF and brain. Tolerance 5.5 mm.
- RSAMTH, right superior anteromedial temporal horn = Rhoton's right uncal recess. At the superior hippocampal-amygdalar transition area (HATA). Rhoton's uncal recess: "narrow medially projecting space between hippocampal head & ventricular surface of amygdala located lateral to uncal apex". Place at the boundary of CSF and brain. Tolerance 4.5 mm.
- LSAMTH, left superior anteromedial temporal horn = Rhoton's left uncal recess. At the superior hippocampal-amygdalar transition area (HATA). Rhoton's uncal recess: "narrow medially projecting space between hippocampal head & ventricular surface of amygdala located lateral to uncal apex". Place at the boundary of CSF and brain. Tolerance 5.5 mm.
- RIAMTH, right inferior anteromedial temporal horn. Initially place using coronal view. Go to RALTH and scroll to find the most medial (and anterior) showing of the CSF. Optimize using the axial view again to find the most anteromedial showing of the CSF. Tolerance 7 mm.
- LIAMTH, left inferior anteromedial temporal horn. Initially place using coronal view. Go to LALTH and scroll to find the most medial (and anterior) showing of the CSF. Optimize using the axial view again to find the most anteromedial showing of the CSF. Tolerance 7.5 mm.
- RIGO, right indusium griseum origin. Defined on sagittal slice at takeoff from posterior hippocampus below splenium. Begin on the sagittal view on the right side, scroll back and forth to find the point where the tail of the hippocampus begins to become pointed and "takeoff". Tolerance 5 mm.
- LIGO, left indusium griseum origin. Defined on sagittal slice at takeoff from posterior hippocampus below splenium. Begin on the sagittal view on the left side, scroll back and forth to find the point where the tail of the hippocampus begins to become pointed and "takeoff". Tolerance 5 mm.
- RVOH, right ventral occipital horn. Defined on ventral/inferior portion of the most posterior coronal slice on which the occipital horn is visible. Tolerance 5 mm.
- LVOH, left ventral occipital horn. Defined on ventral/inferior portion of the most posterior coronal slice on which the occipital horn is visible. Tolerance 6 mm.
- ROSF, right olfactory sulcal fundus. Sulcal fundus = at depth of sulcus and boundary of gray matter-white matter. Posterior and most superior portion visible on axial slice. Tolerance 5.5 mm.
- LOSF, left olfactory sulcal fundus. Sulcal fundus = at depth of sulcus and boundary of gray matter-white matter. Posterior and most superior portion visible on axial slice. Tolerance 5.5 mm.

End your reply with one line that gives every abbreviation above exactly once, written as shown:
Answer: {"AC": [i, j, k], "PC": [i, j, k], ..., "LOSF": [i, j, k]}
```

A second text part follows it: "The volume is saved as brain_t1.npy in the working directory (load it with numpy.load). Python 3 has Pillow and NumPy installed. The sandbox has no network." The definitions quote the placement notes of the [AFIDs protocol](https://github.com/afids/afids/blob/d598f72a0449483dfcab6d810bb7994ce8e6b3ec/protocol.md) (MIT licence, Copyright (c) 2018 JC Lau). Left-side fiducials, which the protocol gives as "As in" or "Like in" the right side, repeat the right-side notes with "right" changed to "left". Ten right-side or midline notes differ from the protocol's words, and the builder checks that every other note appears word for word in the pinned protocol.

Two of them are departures from the verbatim protocol that restate its meaning in this array's anatomical terms, made after a 12-task pilot missed both points on every case in the same direction:

- RVOH (and LVOH, which repeats it): the protocol's "Defined on ventral/inferior portion of last visible coronal slice with occipital horn" becomes "Defined on ventral/inferior portion of the most posterior coronal slice on which the occipital horn is visible". "Last" depends on the direction one scrolls, and axis 1 of the array increases anteriorly. Every rater, in both datasets, placed these points at the posterior tip of the occipital horn, as the protocol's figure does; the pilot placed them 19 to 29 mm further forward.
- PMJ: "(ventral here means inferior: the point lies inside the brainstem on the midline, not on its anterior surface)" is added after "choose the ventral/inferior/pontine side of the junction using the sagittal and coronal views". The protocol uses "ventral/inferior" for the inferior direction (as in its VOH and RALTH notes), but in the brainstem ventral usually means anterior. The raters put the point 3 to 8 mm behind the anterior surface of the brainstem, and the protocol's figure shows it inside the brainstem in all three views; the pilot placed it on the anterior surface, 8 mm forward.

The other eight rewrite 3D Slicer navigation steps as plain instructions or references to another fiducial (for GENU and SPLE, "Jump to AC and place using sagittal view" becomes "Place using sagittal view", and CUL, IMS and PG lose their "jump to AC" steps the same way; for RIAMTH, "Jump to 21 (right AL temporal horn)" becomes "Go to RALTH"; for RIGO, "(make sure the view is on the right side)" becomes "on the right side"), join the Rhoton quote that the protocol puts on its own line under RSAMTH to its label, and fix two typos ("forrth" and a stray closing parenthesis). Five protocol lines are left out: the SIPF commentary on deep brain stimulation, RSAMTH's "NOTE: there is also an inferior anteromedial temporal horn" (that fiducial, RIAMTH, has its own entry), RVOH's advice to make the first placement on the axial view when the horn is hard to see on the coronal view and its "Optimize using other views" (viewing advice, not part of the definition), and LIAMTH's own line, which the prompt replaces with the RIAMTH note mirrored to the left.

## Data

The dataset `tirandazdylan/afids-brain-fiducials` (CC BY 4.0) is not on the Hugging Face Hub yet, so `DATASET_REVISION` in [`taskset.py`](afids_brain_fiducials/taskset.py) is `None`. Set it to the release commit after the upload. Until then, build the dataset with [`generators/afids-brain-fiducials`](../../generators/afids-brain-fiducials) and pass the build's `dataset` directory with `--env.taskset.dataset <work-dir>/dataset`.

There is one config, `strict`: reward 1 only when all 32 fiducials lie within tolerance. The design asked for a second, more lenient config, `tasks`, at 28 of 32. The rule for choosing its threshold k is the most lenient k at which blind shape priors pass at most 1% of cases at pass@5, a shape prior placed on one true point passes at most 5%, and a single rater scored against the other raters passes most rater-subject pairs. No k below 32 meets it (see [Choosing k](#choosing-k)), so the environment ships `strict` only. The config reads the parquet files under `tasks/` of the dataset (the dataset card maps the config name `strict` to them) and checks its threshold (`K_REQUIRED` in [`scoring.py`](afids_brain_fiducials/scoring.py)) against each row's `k_required_strict`.

| Config   | Split | Tasks | Subjects | LHSCPD | SNSX |
| -------- | ----- | ----: | -------: | -----: | ---: |
| `strict` | test  |    69 |       69 |     37 |   32 |

Every subject has one task, so tasks, cases and subjects coincide. The benchmark is all 69 tasks (`-n 69`, the `num_examples` in `pyproject.toml`). The source dataset is never shown to the agent, though the prompt's rater count (3 or 5) and the look of the volume tell them apart.

- **Sources.** OpenNeuro ds004471 (LHSCPD: 40 patients with Parkinson's disease before deep brain stimulation surgery, 1.5 T gadolinium-enhanced T1w, 5 raters) and ds004470 (SNSX: 32 healthy participants, 7 T MP2RAGE T1w, 3 of 9 raters per subject), both at snapshot 1.0.1. Each snapshot's commit and file list are pinned, and every downloaded file is checked against the checksum the snapshot records. The AFIDs files are 3D Slicer `.fcsv` markups in scanner RAS coordinates, read by their fiducial number because rows are often out of order.
- **Licence.** OpenNeuro lists both datasets as CC0; the [afids-data](https://github.com/afids/afids-data) README releases the LHSCPD and SNSX images and annotations under CC BY 4.0. The dataset is released under CC BY 4.0 with attribution, and the card records both statements.
- **Key.** The released ground truth (`derivatives/afids_groundtruth`), the mean of the subject's raters. It equals the plain mean of the rater files within 1e-13 mm except for 4 ventral occipital horn points in 3 SNSX subjects (C016, C027, C031), where the authors left one rater's outlying placement (22 to 28 mm from the other two raters' points) out of the mean, which moves the key 7 to 9 mm from the plain mean of the three rater files; the row column `key_differs_from_rater_mean` lists them and `rater_left_out` names the left-out placements. The prompt says that in a few cases an outlying placement was left out of the mean, without naming which. The `answer` column gives the key to 0.1 voxel.
- **Volume.** Each image is resampled to 1 mm voxels on a grid aligned with the scanner axes (trilinear) and cropped to 150 x 200 x 160 voxels from the image alone: left-right and front-back centred on the head-mask centroid of the top 120 mm, top edge 10 mm above the vertex. The smallest distance from any key to the crop edge is 21 voxels. Grey levels map the 1st and 99th percentile inside the head mask eroded by 12 mm (mostly brain) to 0 and 255, which keeps grey and white matter, the ventricles and the temporal horns visible on the gadolinium LHSCPD scans; scalp fat and enhanced vessels saturate. Nothing is drawn on the volumes. The file is a plain `.npy` (no pickle) of 4.8 MB, larger than the 1 MB guideline for data-file tasks; a 3D volume at 1 mm cannot be smaller without losing the structures the fiducials sit on.
- **Tolerances.** For each fiducial, the 95th percentile of the distance between one rater and the mean of the subject's other raters, over all 296 rater-subject pairs of the 72 subjects, rounded up to 0.5 mm with a 3 mm floor (table below). The 4 placements the ground truth leaves out are left out here as well, and are not part of any other rater's comparison mean. With them, RVOH would get 5.5 mm and LVOH 8.5 mm; without them they get 5.0 mm and 6.0 mm.
- **Near duplicates.** Every pair of crops is phase-correlated and every pair of centred key shapes compared. The highest phase peak between two subjects is 0.117 (threshold 0.35) and the closest key shapes differ by 2.9 mm RMS, so nothing is removed.
- **Guessable cases are dropped.** Leave one subject out: the mean shape, the median shape and k-means shapes (k = 3 and 5, 5 seeds each) of the other subjects' keys, learnt from every other subject and again from the other subjects of the same source (the prompt's rater count tells the agent the source). Each is placed in three frames that come from the image alone: crop coordinates (the crop is placed from the image), offsets from the head-mask centroid inside the crop, and offsets from the head-mask centroid of the top 120 mm of the stored volume, which the agent can compute itself. That is 252 shapes per case. A case goes when any of them puts all 32 fiducials within tolerance.

| Step                                                                            | Removed | Left |
| ------------------------------------------------------------------------------- | ------: | ---: |
| Subjects with a T1w image and AFIDs files (ds004471 40, ds004470 32)            |         |   72 |
| A key or rater point outside the crop                                           |       0 |      |
| Near duplicates (same scan or same annotation)                                  |       0 |      |
| A blind shape puts all 32 within tolerance (ds004471 sub-131, sub-138, sub-150) |       3 |      |
| Tasks                                                                           |         |   69 |

The dataset card and `build_report.json` carry every count, the pinned snapshots and protocol, the SHA-256 of every source image, the tolerances, the k sweep, each subject's best blind shape, the left-out placements, every excluded subject with its reason and the subject list. How the dataset is built and checked: [`generators/afids-brain-fiducials`](../../generators/afids-brain-fiducials).

## Run

The environment gives the agent no tools. A coding harness, an agent program such as Pi, Claude Code or Codex, plays each task with its own tools. Every attempt runs in a fresh Prime Intellect sandbox, an isolated container holding only `brain_t1.npy` (with Python, Pillow and NumPy). It uses the midog-mitosis sandbox image and network policy: the answers never enter the sandbox, and it cannot reach the internet except the model's API (DNS lookups still resolve; midog-mitosis measured this with its egress probe, and it was not repeated here). You need `verifiers>=0.3.1` (the framework this environment runs on; its CLI is `eval`, `vf-eval` in newer versions) and a `PRIME_API_KEY`. The prompt is text, but an agent that looks at the volume renders slices and opens them, so a model that reads images helps.

```bash
uv pip install -e ./environments/afids-brain-fiducials
# until the dataset is on the Hub, add --env.taskset.dataset <build dir> to each eval
# quick check: 1 task, 2 attempts
uv run --no-sync eval @ configs/afids-brain-fiducials/pi.toml -m anthropic/claude-opus-5.5 --sampling.reasoning-effort high -n 1 -r 2
# full evaluation: start the image relay (see pi.toml), then all 69 tasks, five attempts each
uv run scripts/midog-mitosis/jpeg_proxy.py &
uv run --no-sync eval @ configs/afids-brain-fiducials/pi.toml -m anthropic/claude-opus-5.5 --sampling.reasoning-effort high -n 69 -r 5 \
  --client.base-url http://127.0.0.1:8899/api/v1
uv run scripts/afids-brain-fiducials/report.py outputs/<run-dir>   # pass rates with 95% intervals
uv run --no-sync validate --taskset.id afids-brain-fiducials --only-gold  # every expected answer scores 1 (starts sandboxes, needs PRIME_API_KEY)
```

[`pi.toml`](../../configs/afids-brain-fiducials/pi.toml) gives each attempt an 8 GB sandbox and reruns it, up to twice, if the infrastructure fails. It keeps midog-mitosis's image relay, which re-encodes every image that is not already JPEG as JPEG: the prompt has no image, but Pi resends every image the agent has opened on every turn, the provider rejects requests with more than about 24 MB of images, and an agent placing 32 points in a 3D volume by eye renders and opens many slices, often as PNG. [`claude_code.toml`](../../configs/afids-brain-fiducials/claude_code.toml) and [`codex.toml`](../../configs/afids-brain-fiducials/codex.toml) run Claude and OpenAI models in their own harnesses. Recorded but not rewarded: `fiducials/answered` (the answer was one JSON object), `fiducials/n_valid` (fiducials given once as three finite numbers), `fiducials/n_within`, `fiducials/n_within_midline` (of the 10 midline fiducials) and `fiducials/mean_error_mm` over the usable fiducials (300 when there are none). Taskset options (`--env.taskset.*`): `dataset`, `revision`, `config` (`strict` only), `split` (`test` only). The task data carries the volume compressed with zlib and encoded as text, 3.9 MB per task on average (5.2 MB at most, against 6.4 MB for the uncompressed file in base64), and the framework writes the task data into every group record and into each of its traces, so a full run of 69 tasks with 5 attempts writes about 1.6 GB of traces. Don't evaluate a model trained on these subjects.

## Scoring

[`scoring.py`](afids_brain_fiducials/scoring.py) holds pure functions with no verifiers import.

- The answer is the text after the last non-empty `Answer:` that starts a line (`Final answer:` also counts; `*`, `_` and backticks are ignored). All of it must be one JSON object; a JSON array, a number, prose after the object or anything that does not parse scores 0. A fenced code block with a language tag (```` ```json ````) does not parse either: the backticks go, but the tag stays in front of the object.
- Inside the object, a fiducial is usable when its abbreviation appears exactly once and its value is a list of three finite numbers. A missing, duplicated or malformed fiducial counts as outside tolerance. Keys that are not fiducial abbreviations are ignored. Abbreviations match exactly.
- A usable fiducial is within tolerance when its Euclidean distance to the key, in voxels (one voxel is 1 mm), is at most its tolerance (boundary included).
- The reward is 1 when all 32 fiducials are within tolerance, else 0.
- Why these tolerances: each is the 95th percentile of the leave-one-rater-out distance for that fiducial, rounded up to 0.5 mm, with a 3 mm floor. The percentile widens the tolerance where raters disagree more (the lateral ventricle corners at AC, the inferior anteromedial temporal horns); the floor keeps the points raters agree on to about a millimetre (AC, PC, the mammillary bodies) from getting a tolerance near the voxel size. The 4 rater placements that the dataset authors left out of the ground truth are left out of the tolerances too; kept in, they would widen LVOH from 6.0 to 8.5 mm and RVOH from 5.0 to 5.5 mm.
- Why all 32: see [Choosing k](#choosing-k). A single rater against the mean of the other raters passes about half the rater-subject pairs at 32, so the bar is at the level of a trained human rater.
- The stored `answer` puts all 32 fiducials within tolerance on every task (checked for every row by the dataset validator and by the taskset's `validate`, which also checks that the staged file is the stored file and loads as a uint8 array without pickle).

## Choosing k

Pass@5 of each policy at each threshold k, leave one subject out, on the 72 subjects before the guessable-case filter (measuring after it would be circular). Blind: the mean shape and four k-means shapes of every other subject in crop coordinates (`crop`), on the head-mask centroid inside the crop (`head`) or on the head-mask centroid of the stored volume (`volume head`); per source: the same shapes learnt from the subjects of the case's source, the highest of the three frames. Oracle: the shapes of every other subject placed on the case's true fiducial centroid or true AC. Human: one rater against the mean of the subject's other raters, over all rater-subject pairs. The rule needs blind at most 1%, oracle at most 5% and human above 50%.

| k   | Blind crop | Blind head | Blind volume head | Blind per source | Oracle centroid | Oracle AC | Human | Meets rule |
| --- | ---------- | ---------- | ----------------- | ---------------- | --------------- | --------- | ----- | ---------- |
| 24  | 20.8%      | 16.7%      | 18.1%             | 27.8%            | 79.2%           | 47.2%     | 98.0% | no         |
| 25  | 16.7%      | 9.7%       | 12.5%             | 19.4%            | 68.1%           | 43.1%     | 97.0% | no         |
| 26  | 11.1%      | 9.7%       | 9.7%              | 13.9%            | 59.7%           | 37.5%     | 97.0% | no         |
| 27  | 9.7%       | 8.3%       | 6.9%              | 9.7%             | 55.6%           | 33.3%     | 96.6% | no         |
| 28  | 6.9%       | 4.2%       | 6.9%              | 6.9%             | 38.9%           | 25.0%     | 95.3% | no         |
| 29  | 4.2%       | 1.4%       | 2.8%              | 5.6%             | 33.3%           | 20.8%     | 91.9% | no         |
| 30  | 2.8%       | 1.4%       | 1.4%              | 4.2%             | 22.2%           | 6.9%      | 88.2% | no         |
| 31  | 1.4%       | 1.4%       | 0.0%              | 1.4%             | 9.7%            | 4.2%      | 76.4% | no         |
| 32  | 1.4%       | 0.0%       | 0.0%              | 0.0%             | 1.4%            | 0.0%      | 49.7% | no         |

At k = 31 the centroid-anchored prior still passes 9.7% and the blind priors up to 1.4%. At k = 32 the pass@5 blind priors fall to 1.4% (crop frame) and 0%; the guessable-case filter, which tries many more shapes, then dropped 3 subjects. The human reference, at 49.7%, sits just under the bar, so no k meets every part of the rule and the environment ships the strictest threshold. The builder raises an error if a rebuild ever finds a k below 32 that qualifies.

## Baselines

In a 12-task pilot on the previous prompt (before the RVOH, LVOH and PMJ wording fixes above), an agent passed 0 of 12, with a median of 19 of 32 fiducials within tolerance (16 to 24), about the level of a blind shape prior (the best of five blind shapes in crop voxels reaches a median of 20 below). A second pilot, a fresh agent on the same 12 tasks with the fixed prompt, also passed 0 of 12, with a median of 13 of 32 within tolerance (3 to 16). Both pilots put RVOH and LVOH about 20 mm anterior of the key, at the atrium instead of the tip of the occipital horn, PMJ 7 to 8 mm anterior on the brainstem surface, and SAMTH 4 to 7 mm lateral; on renders the keys match the protocol's figures, so these read as the agents' errors, but two independent agents making them after the wording fix is worth knowing. Every other number below is the pass rate of a fixed policy or a human reference, recomputed from the built dataset by [`scripts/afids-brain-fiducials/baselines.py`](../../scripts/afids-brain-fiducials/baselines.py). All 69 tasks are in the test split, so the test split and the whole dataset coincide. Rates give passed/total, the percentage and a 95% Wilson interval. Shapes are learnt leave one subject out from the other tasks' keys; pass@1 is the mean shape, pass@5 the mean shape and 4 k-means shapes.

| Policy (strict: all 32)                                  | pass@1              | pass@5              | Median within (pass@1) | Median within (pass@5) |
| -------------------------------------------------------- | ------------------- | ------------------- | ---------------------- | ---------------------- |
| Blind shape in crop voxels                               | 0/69 (0.0%, 0 to 5) | 0/69 (0.0%, 0 to 5) | 11.0                   | 20.0                   |
| Blind shape on the head-mask centroid                    | 0/69 (0.0%, 0 to 5) | 0/69 (0.0%, 0 to 5) | 8.0                    | 18.0                   |
| Blind shape on the stored volume's head-mask centroid    | 0/69 (0.0%, 0 to 5) | 0/69 (0.0%, 0 to 5) | 7.0                    | 16.0                   |
| Blind shape of the same source, crop voxels              | 0/69 (0.0%, 0 to 5) | 0/69 (0.0%, 0 to 5) | 13.0                   | 18.0                   |
| Blind shape of the same source, head-mask centroid       | 0/69 (0.0%, 0 to 5) | 0/69 (0.0%, 0 to 5) | 13.0                   | 18.0                   |
| Blind shape of the same source, stored volume's centroid | 0/69 (0.0%, 0 to 5) | 0/69 (0.0%, 0 to 5) | 10.0                   | 17.0                   |
| Oracle: shape on the true fiducial centroid              | 1/69 (1.4%, 0 to 8) | 1/69 (1.4%, 0 to 8) | 23.0                   | 27.0                   |
| Oracle: shape on the true AC                             | 0/69 (0.0%, 0 to 5) | 0/69 (0.0%, 0 to 5) | 17.0                   | 24.0                   |

Before the build's guessable-case filter, its own blind shapes (mean, median and k-means shapes over several seeds, in three frames, learnt from all subjects or from the same source) passed 3 of 72 subjects at 32 of 32; those subjects were dropped.

Human reference, strict rule (one rater against the mean of the subject's other raters; each rater against the key, which includes that rater):

| Source | Rater vs other raters     | Median fiducials within | Rater vs key              |
| ------ | ------------------------- | ----------------------- | ------------------------- |
| LHSCPD | 79/185 (42.7%, 36 to 50)  | 31.0                    | 135/185 (73.0%, 66 to 79) |
| SNSX   | 64/96 (66.7%, 57 to 75)   | 32.0                    | 92/96 (95.8%, 90 to 98)   |
| all    | 143/281 (50.9%, 45 to 57) | 32.0                    | 227/281 (80.8%, 76 to 85) |

Pass@5 at lower thresholds k, for context (no config uses them):

| k   | Blind shape in crop voxels | Blind shape on the head-mask centroid | Blind shape on the stored volume's head-mask centroid | Oracle: shape on the true fiducial centroid | Oracle: shape on the true AC | Blind, same source (best frame) | Human, rater vs others |
| --- | -------------------------- | ------------------------------------- | ----------------------------------------------------- | ------------------------------------------- | ---------------------------- | ------------------------------- | ---------------------- |
| 28  | 2.9%                       | 5.8%                                  | 4.3%                                                  | 44.9%                                       | 23.2%                        | 7.2%                            | 95.7%                  |
| 29  | 2.9%                       | 2.9%                                  | 1.4%                                                  | 24.6%                                       | 11.6%                        | 4.3%                            | 92.9%                  |
| 30  | 2.9%                       | 0.0%                                  | 0.0%                                                  | 14.5%                                       | 4.3%                         | 2.9%                            | 90.0%                  |
| 31  | 1.4%                       | 0.0%                                  | 0.0%                                                  | 5.8%                                        | 2.9%                         | 1.4%                            | 77.9%                  |
| 32  | 0.0%                       | 0.0%                                  | 0.0%                                                  | 1.4%                                        | 0.0%                         | 0.0%                            | 50.9%                  |

Per-fiducial tolerances (distance of one rater from the mean of the other raters, all rater-subject pairs, without the placements the ground truth leaves out):

| Fiducial | Median (mm) | p95 (mm) | Tolerance (mm) |
| -------- | ----------- | -------- | -------------- |
| AC       | 0.62        | 1.76     | 3              |
| PC       | 0.60        | 1.39     | 3              |
| ICS      | 1.06        | 2.42     | 3              |
| PMJ      | 1.19        | 3.18     | 3.5            |
| SIPF     | 1.49        | 3.26     | 3.5            |
| RSLMS    | 1.53        | 3.89     | 4              |
| LSLMS    | 1.49        | 3.77     | 4              |
| RILMS    | 1.89        | 4.61     | 5              |
| LILMS    | 1.87        | 4.18     | 4.5            |
| CUL      | 1.54        | 4.19     | 4.5            |
| IMS      | 0.77        | 1.67     | 3              |
| RMB      | 0.82        | 1.94     | 3              |
| LMB      | 0.82        | 1.96     | 3              |
| PG       | 1.56        | 3.67     | 4              |
| RLVAC    | 1.59        | 6.54     | 7              |
| LLVAC    | 1.55        | 6.47     | 6.5            |
| RLVPC    | 1.49        | 4.83     | 5              |
| LLVPC    | 1.41        | 4.48     | 4.5            |
| GENU     | 1.07        | 3.04     | 3.5            |
| SPLE     | 1.16        | 3.35     | 3.5            |
| RALTH    | 1.53        | 4.48     | 4.5            |
| LALTH    | 1.70        | 5.48     | 5.5            |
| RSAMTH   | 1.58        | 4.44     | 4.5            |
| LSAMTH   | 1.47        | 5.35     | 5.5            |
| RIAMTH   | 2.39        | 6.81     | 7              |
| LIAMTH   | 2.37        | 7.02     | 7.5            |
| RIGO     | 1.62        | 4.99     | 5              |
| LIGO     | 1.87        | 4.74     | 5              |
| RVOH     | 1.35        | 4.80     | 5              |
| LVOH     | 1.48        | 5.86     | 6              |
| ROSF     | 1.76        | 5.17     | 5.5            |
| LOSF     | 1.65        | 5.43     | 5.5            |

## Limitations

- The only model results are two 12-task pilots: 0 of 12 on the previous prompt (median 19 of 32 within tolerance) and 0 of 12 on the fixed prompt (median 13). That is too few tasks to estimate a pass rate, but with a single rater passing 50% of rater-subject pairs, a model pass rate near zero is likely.
- 69 tasks, an evaluation set only. One task is 1.4 points of pass rate, so intervals are wide.
- The tolerances come from the same subjects the tasks use (a mild in-sample effect), and each key is the mean of only 3 or 5 raters. The human reference compares one rater with the mean of the other 2 or 4, which is noisier than the key, so it is a conservative estimate of what an expert reaches; each rater against the key (of which that rater is part) is an upper bound.
- The ground truth of 3 SNSX subjects leaves out one rater's ventral occipital horn placement; the tolerances and the human reference leave those 4 placements out too.
- The guessable-case filter tries a fixed set of 252 blind shapes per case. Other priors (other k-means seeds, other image-derived anchors) were not all tried; an independent check with more seeds and frames found one subject (sub-150, now dropped) and no other at 32 of 32.
- LHSCPD volumes are gadolinium-enhanced 1.5 T scans with 1.4 mm slices, often oblique, and defaced (the face region is a black irregular area in front of the frontal lobe); vessels and dura are bright and saturated, and the temporal horns and mammillary bodies are harder to see than on the 7 T SNSX volumes.
- The volume is aligned with the scanner axes, not with the AC-PC line the raters used, and several heads are visibly pitched or rotated. The agent has to find the AC-PC frame itself for the fiducials defined on coronal or axial slices of that frame.
- The prompt states the rater count, which tells the two sources apart.
- A research benchmark, not a clinical tool.

## Citation

Code [Apache-2.0](LICENSE); data CC BY 4.0, derived from OpenNeuro ds004471 and ds004470. Fiducial definitions quoted from the AFIDs protocol (MIT). Cite:

- Taha, A., Gilmore, G., Abbass, M., et al. Magnetic resonance imaging datasets with anatomical fiducials for quality control and registration. Scientific Data 10, 449 (2023). [10.1038/s41597-023-02330-9](https://doi.org/10.1038/s41597-023-02330-9)
- Lau, J. C., Parrent, A. G., Demarco, J., et al. A framework for evaluating correspondence between brain images using anatomical fiducials. Human Brain Mapping 40, 4163-4179 (2019). [10.1002/hbm.24693](https://doi.org/10.1002/hbm.24693)
- LHSCPD, OpenNeuro ds004471, version 1.0.1. [10.18112/openneuro.ds004471.v1.0.1](https://doi.org/10.18112/openneuro.ds004471.v1.0.1)
- SNSX, OpenNeuro ds004470, version 1.0.1. [10.18112/openneuro.ds004470.v1.0.1](https://doi.org/10.18112/openneuro.ds004470.v1.0.1)
