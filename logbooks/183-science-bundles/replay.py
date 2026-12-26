# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Print local case-study diagnostics after checking all input bytes."""

import argparse
import json
from pathlib import Path

import ecology
import minima
import strain
from inputs import check_inputs


def main(directory: Path) -> None:
    """Compute public study diagnostics without any network or model calls."""
    check_inputs(directory)
    results = {case.__name__: case.evaluate(directory) for case in (minima, ecology, strain)}
    print(json.dumps(results, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    main(parser.parse_args().directory)
