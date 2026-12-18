# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Mirror a Hugging Face model snapshot to an in-region S3 prefix.

Runs inside an Iris task; streams every repository file, including large
tensors outside the weight index, without staging the snapshot on local disk.
"""

import argparse
import json

from levanter.model_cache import cache_hf_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--prefix", required=True)
    args = parser.parse_args()
    path = cache_hf_model(args.prefix, args.repo, revision=args.revision)
    print(json.dumps({"repo": args.repo, "revision": args.revision, "path": path}), flush=True)


if __name__ == "__main__":
    main()
