# /// script
# requires-python = ">=3.12"
# dependencies = ["huggingface_hub>=1.0"]
#
# [tool.uv]
# exclude-newer = "2026-11-01T00:00:00Z"
# ///
"""Upload a built ``lung-nodule-list`` dataset directory to the Hugging Face Hub.

The repository is created private unless ``--public`` is given. Authenticate first with ``hf auth login`` or
``HF_TOKEN``. The data files go up with ``upload_large_folder`` (resumable: rerun after an interruption), then
the card as the last commit. A partial (``--split`` or ``--limit``) build is refused: run ``validate_dataset.py`` and
``mutation_test.py`` on the full build first. Remote files that the local build no longer has are deleted, and the
dataset card's usage snippet is filled in with the target repository id. The script prints the commit it created; set ``DATASET_REVISION`` in the
environment's ``taskset.py`` to that commit.

    uv run generators/lung-nodule-list/upload_dataset.py --repo-id <user>/lung-nodule-list \
        --dataset ~/nodule-build/dataset
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from huggingface_hub import HfApi

REPO_ID_TOKEN = "__REPO_ID__"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo-id", required=True, help="Target dataset repository, e.g. <user>/lung-nodule-list.")
    parser.add_argument("--dataset", default="~/nodule-build/dataset", help="Directory written by build_dataset.py.")
    parser.add_argument("--public", action="store_true", help="Create the repository public (default: private).")
    args = parser.parse_args()

    root = Path(args.dataset).expanduser()
    for required in ("README.md", "build_report.json", "tasks", "hard", "volumes"):
        if not (root / required).exists():
            print(f"{root} is missing {required}; run build_dataset.py and validate_dataset.py first", file=sys.stderr)
            return 1
    if json.loads((root / "build_report.json").read_text()).get("partial"):
        print(f"{root} is a partial (--split or --limit) build and must not be published", file=sys.stderr)
        return 1
    card = (root / "README.md").read_text().replace(REPO_ID_TOKEN, args.repo_id)
    api = HfApi()
    api.create_repo(args.repo_id, repo_type="dataset", private=not args.public, exist_ok=True)
    patterns = ["build_report.json", "tasks/*.parquet", "hard/*.parquet", "volumes/*.npz"]
    local = {str(path.relative_to(root)) for pattern in patterns for path in root.glob(pattern)}
    stale = [
        name
        for name in api.list_repo_files(args.repo_id, repo_type="dataset")
        if name.split("/")[0] in ("tasks", "hard", "volumes") and name not in local
    ]
    if stale:  # a stale file must not stay behind
        api.delete_files(
            args.repo_id, stale, repo_type="dataset", commit_message="Remove files the build no longer has"
        )
    # Resumable and split over several commits: the volumes come to tens of GB.
    api.upload_large_folder(repo_id=args.repo_id, repo_type="dataset", folder_path=str(root), allow_patterns=patterns)
    commit = api.upload_file(
        path_or_fileobj=card.encode(),
        path_in_repo="README.md",
        repo_id=args.repo_id,
        repo_type="dataset",
        commit_message="Add dataset card",
    )
    print(f"uploaded to https://huggingface.co/datasets/{args.repo_id} ({'public' if args.public else 'private'})")
    print(commit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
