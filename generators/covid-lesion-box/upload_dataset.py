# /// script
# requires-python = ">=3.12"
# dependencies = ["huggingface_hub>=1.0"]
# ///
"""Upload a built ``covid-lesion-box`` dataset directory to the Hugging Face Hub.

The repository is created private unless ``--public`` is given. Authenticate first with ``hf auth login`` or
``HF_TOKEN``. Run ``validate_dataset.py`` and ``mutation_test.py`` on the build first. Remote shards that the local
build no longer has are deleted. After the upload, set ``DATASET_REVISION`` in
``environments/covid-lesion-box/covid_lesion_box/taskset.py`` to the commit this script prints.

    uv run generators/covid-lesion-box/upload_dataset.py --repo-id <user>/covid-lesion-box --dataset ~/covid-lesion-box/dataset
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from huggingface_hub import HfApi

CONFIGS = ("tasks", "hard")
SPLITS = ("train", "validation", "test")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo-id", required=True, help="Target dataset repository, e.g. <user>/covid-lesion-box.")
    parser.add_argument(
        "--dataset", default="~/covid-lesion-box/dataset", help="Directory written by build_dataset.py."
    )
    parser.add_argument("--public", action="store_true", help="Create the repository public (default: private).")
    args = parser.parse_args()

    root = Path(args.dataset).expanduser()
    missing = [name for name in ("README.md", "build_report.json") if not (root / name).exists()]
    missing += [f"{c}/{s}" for c in CONFIGS for s in SPLITS if not list((root / c).glob(f"{s}-*.parquet"))]
    if missing:
        print(f"{root} is missing {missing}; run build_dataset.py and validate_dataset.py first", file=sys.stderr)
        return 1
    if json.loads((root / "build_report.json").read_text()).get("partial"):
        print(f"{root} is a partial build and must not be published", file=sys.stderr)
        return 1
    api = HfApi()
    api.create_repo(args.repo_id, repo_type="dataset", private=not args.public, exist_ok=True)
    commit = api.upload_folder(
        repo_id=args.repo_id,
        repo_type="dataset",
        folder_path=str(root),
        allow_patterns=["README.md", "build_report.json", *(f"{c}/*.parquet" for c in CONFIGS)],
        delete_patterns=[f"{c}/*" for c in CONFIGS],  # a stale shard must not stay behind
        commit_message="Upload covid-lesion-box data",
    )
    print(f"uploaded to https://huggingface.co/datasets/{args.repo_id} ({'public' if args.public else 'private'})")
    print(f"commit: {commit.oid}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
