# covid-lesion-box generator

Builds and checks the dataset `tirandazdylan/covid-lesion-box` from the 199 training volumes of the [COVID-19-20 Lung CT Lesion Segmentation Challenge](https://doi.org/10.1016/j.media.2022.102605) (CT CC BY 4.0, masks CC0). Each script declares its own dependencies with pinned versions, so plain `uv run` works. The source is the Hugging Face mirror [`MedOtter/COVID-19-20`](https://huggingface.co/datasets/MedOtter/COVID-19-20), pinned to commit `e6ce5e1c01f59b29843e6a969655a42d33a52729`; every file is checked against its SHA-256.

| Script                | What it does                                                                                                                                          |
| --------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| `build_dataset.py`    | Downloads the masks and, one at a time, the CT volumes (3.8 GB, resumable), keeps the slices it needs and writes the dataset.                         |
| `validate_dataset.py` | Recomputes every key and the whole slice selection from the source masks without the builder's code, checks every row and image, and runs the scorer. |
| `mutation_test.py`    | Plants eighteen faults in the test split; the validator must catch every one.                                                                         |
| `upload_dataset.py`   | Uploads a complete build to the Hugging Face Hub (private unless `--public`). Not run by the build.                                                   |

```bash
uv run generators/covid-lesion-box/build_dataset.py --work-dir ~/covid-lesion-box
uv run generators/covid-lesion-box/validate_dataset.py --work-dir ~/covid-lesion-box
uv run generators/covid-lesion-box/mutation_test.py --work-dir ~/covid-lesion-box
uv run scripts/covid-lesion-box/baselines.py --dataset ~/covid-lesion-box/dataset \
    --json ~/covid-lesion-box/baselines.json --markdown ~/covid-lesion-box/baselines.md
uv run generators/covid-lesion-box/build_dataset.py --work-dir ~/covid-lesion-box --card-only \
    --baselines ~/covid-lesion-box/baselines.json
uv run generators/covid-lesion-box/upload_dataset.py --repo-id <user>/covid-lesion-box --dataset ~/covid-lesion-box/dataset
```

Use a dedicated work directory. The stage step keeps the masks (10 MB) and the HU of every slice whose opened mask covers at least 300 mm2 (1.0 GB), deletes each CT after use, and resumes after an interruption; a resume with other stage settings is refused. The assemble step needs no network, so `--out DIR` rebuilds a copy from the cache, and two builds give identical keys and image bytes. The validator re-downloads two CT volumes (`--spot-check N`) to compare the cache with the source.

## How the tasks are made

- **Key.** Lesion components are the 8-connected components of the mask after a 3 x 3 opening, ignoring components under 30 px. The key box is the bounding box of the largest one, mapped to a 0 to 1000 canvas and rounded outward.
- **Key rules.** The largest component covers at least 300 mm2, the second-largest is at most 0.5 times the largest, the largest does not touch the image border, the key box and the ratio rule come out the same with 4-connected components, and at least 90% of the largest component lies within 30 mm of a simple lung mask. The 30 mm margin replaces "inside the lung mask": dense consolidation against the pleura is lung, but no air threshold catches it, and without the margin the rule removed 31% of the slices, nearly all of them real lesions in a visual review.
- **Guess filter.** A slice is dropped when the whole-lung box, either lung's box or any of five fixed boxes (cross-fitted over 10 folds of patients) reaches IoU 0.5 with its key.
- **Spacing.** Each volume gives the largest set of qualifying slices at least 15 mm apart (ties: the largest total lesion area).
- **Hard config.** The `tasks` rows that none of four cheap detectors boxes within its top 5. The fourth, `sweep`, re-runs one blob detector with 18 settings (six HU bands times three lung-mask erosions, fixed as a grid before counting hits) and counts a hit from any setting: with only the first three, one re-parameterised band still boxed 29% of the rows they missed.
- **Contrast columns.** `lesion_grey`, `lesion_contrast` and `ring_tissue_share` describe how the lesion stands out from the 3 mm ring around it. They are stored, not filtered: dense lesions against an organ or the chest wall are sometimes hidden and sometimes plainly visible, and no simple rule told the two apart.
- **Splits.** By patient, seeded: about 65% train, 10% validation, 25% test. Rows are served in a seeded order.
- **No model in the loop.** Selection uses only the masks, the CT values and fixed seeds.

The dataset card (`README.md` in the dataset) lists the counts at every step, and `build_report.json` holds the settings, the fixed boxes of every fold, the split membership, the checksums and the library versions.
