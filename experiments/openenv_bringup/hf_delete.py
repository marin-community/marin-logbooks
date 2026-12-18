# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Delete dataset files under a prefix from an in-region Iris task."""

import argparse

from huggingface_hub import HfApi
from rigging.secrets import require_secret


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--prefix", action="append", required=True)
    args = parser.parse_args()
    api = HfApi(token=require_secret("HF_TOKEN"))
    files = [
        f
        for f in api.list_repo_files(repo_id=args.repo, repo_type="dataset")
        if any(f.startswith(prefix) for prefix in args.prefix)
    ]
    for path in files:
        api.delete_file(path_in_repo=path, repo_id=args.repo, repo_type="dataset", commit_message=f"Remove {path}")
        print("deleted", path)
    print("deleted", len(files), "files")


if __name__ == "__main__":
    main()
