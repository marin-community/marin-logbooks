# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the same sealed L1 screen on a proposed seed corpus sample."""

import argparse

from p1_decon import merge_l1, score_l1
from p1_specialized import seal_screened_proposals
from rigging.filesystem.storage_path import StoragePath


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=StoragePath)
    parser.add_argument("references")
    parser.add_argument("--merge-shards", type=int)
    parser.add_argument("--seal-family")
    args = parser.parse_args()
    if args.seal_family and args.merge_shards is None:
        parser.error("--seal-family requires --merge-shards")
    if args.merge_shards is None:
        score_l1(args.sample, args.references, None)
    else:
        merge_l1(args.sample, args.references, args.merge_shards, None)
        if args.seal_family:
            seal_screened_proposals(args.seal_family, args.sample, StoragePath(args.references))


if __name__ == "__main__":
    main()
