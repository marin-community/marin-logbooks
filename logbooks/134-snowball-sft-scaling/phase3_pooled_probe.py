# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify the canonical pooled export on the actual Phase 3 serving stack."""

import argparse

from phase3_imo import ROOT, serving_candidate, wait_for_root
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=("31623", "max"))
    args = parser.parse_args()
    configure_coreweave_s3()
    identity = f"pooled-n{args.size}"
    wait_for_root(f"phase3-eos-export-{identity}-v2")
    probe = StoragePath(ROOT) / f"exports/pooled/n{args.size}/probe-v2.json"
    with serving_candidate("pooled", args.size, probe):
        print(f"Qualified live EOS receipt: {probe}", flush=True)


if __name__ == "__main__":
    main()
