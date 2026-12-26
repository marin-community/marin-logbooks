# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pin small public inputs for offline diagnostics. See notebook.md for scope and credits."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

POINTS_BASE = "https://raw.githubusercontent.com/marin-community/generative-curation/fb59f07a469bbaa86e3dd2e2fd7f9db27cfe2556/sections/sec1_intro"
PENGUINS_BASE = (
    "https://raw.githubusercontent.com/allisonhorst/palmerpenguins/8957207b78d6ccd1b4654a9dd9c9041b657478ab/inst/extdata"
)
STRAIN_BASE = "https://gwosc.org/eventapi/html/GWTC-1-confident/GW150914/v3"
POINTS = "cache/fig1_panel_rerun/points_cache_uncheatable_macro_loss_rerun.json"
INPUTS = {
    "points.json": (f"{POINTS_BASE}/{POINTS}", "7938fadb2d9a61d0b6817f297b13dc5575d9a67075b088d98aa28dcacf613b9d"),
    "register.yaml": (
        f"{POINTS_BASE}/registry.yaml",
        "ec7144654258d9e26f3904ddfbf3f92bcaf1e96ed3b9f07ad92384c5b66239d0",
    ),
    "penguins_raw.csv": (
        f"{PENGUINS_BASE}/penguins_raw.csv",
        "144f623143c9360fd77322a4f86acb06dc198814dbd2669724c63e6457b907bd",
    ),
    "penguins.csv": (
        f"{PENGUINS_BASE}/penguins.csv",
        "f204db2c753b0937caac3cb35258562c14f073e4bbc76be24b4c51ce22767a93",
    ),
}
for detector, digest in [
    ("H", "fefe8717306109460b6c9cff74da6beb9e80ee624824b4b09bdd2c54ce9b4dfc"),
    ("L", "43d30a710d6ed4a8f27d13f45182f3825cbe99f87287b518618c8ff0e25e0d7c"),
]:
    name = f"{detector}-{detector}1_GWOSC_4KHZ_R1-1126259447-32.txt.gz"
    INPUTS[name] = (f"{STRAIN_BASE}/{name}", digest)


def check_inputs(directory: Path) -> None:
    """Check the public inputs without any network access."""
    for filename, (_, expected) in INPUTS.items():
        with (directory / filename).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Input changed: {filename}")


def fetch(directory: Path) -> None:
    """Fetch immutable inputs into an empty local directory, outside the checkout."""
    directory.mkdir(parents=True, exist_ok=False)
    for filename, (url, expected) in INPUTS.items():
        with urlopen(url, timeout=45) as response:
            data = response.read(2_000_000)
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Input changed: {filename}")
        (directory / filename).write_bytes(data)
    check_inputs(directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    fetch(parser.parse_args().directory)
