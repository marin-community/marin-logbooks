"""Snowflake contamination readout: each arm against the same width's clean SFT, same cells as the Mix25 readout.

Reuses the Mix25 analysis (paired differences, 95% bootstrap over the 655 problems) with Snowflake labels. Its plots
keep the Mix25 file names and titles, so write them to a Snowflake-only directory.

Usage: python snowflake_tables.py <results dir> <plots dir> [sizes ...]
"""

import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("ac", Path(__file__).with_name("analyze_contam.py"))
ac = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ac)

ac.ARMS = [("sft", "clean SFT (p=0)", 0.0), ("num25", "numbers 25%", 0.25), ("num50", "numbers 50%", 0.5),
           ("num75", "numbers 75%", 0.75), ("num100", "numbers 100%", 1.0), ("tot1x", "train-on-test 1×", None),
           ("tot4x", "train-on-test 4×", None), ("tot16x", "train-on-test 16×", None)]
ac.SPECIAL_STYLE = {"tot1x": ("#f6b37a", "--"), "tot4x": ("#f08c43", "--"), "tot16x": ("#d4581c", "--")}
ac.label = lambda size, arm: f"snowflake_contam_{size}_{'clean' if arm == 'sft' else arm}"

results, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
for size in sys.argv[3:] or ["d512", "d768"]:
    ac.readout(results, size, out)
