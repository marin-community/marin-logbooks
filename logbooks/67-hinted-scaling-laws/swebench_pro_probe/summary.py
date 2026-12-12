"""Summarize a hinted SWE-bench Pro patch-match run: per hint level, exact match, line F1, file coverage, truncation.

Reads the sampler's CSV and completions; means are over tasks with a 95% bootstrap interval over tasks. Also reports
how replies are formatted (unified diff, SEARCH/REPLACE blocks, tool-call text, other), since exact match needs a diff.

With a pre-fix file cache, also reports the share of replies whose diff applies cleanly to the pre-fix files.

Usage: python -m scratch_swepro.summary <csv> <completions jsonl> [pre-fix file cache dir]
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from scratch_swepro import patch_match

RESAMPLES = 2000


def interval(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    boots = values[rng.integers(0, len(values), size=(RESAMPLES, len(values)))].mean(axis=1)
    return float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def reply_format(text: str) -> str:
    if patch_match.changed_lines(patch_match.diff_text(text)):
        return "diff"
    if "<<<<<<< SEARCH" in text:
        return "search/replace"
    if "<tool_call>" in text or "tool_response" in text:
        return "tool call"
    return "other"


def main() -> None:
    table = pd.read_csv(sys.argv[1], dtype={"passed": str})
    table["exact"] = table["passed"].map(lambda bits: bits.count("1") / len(bits))
    table["any"] = table["passed"].map(lambda bits: float("1" in bits))
    table["cut"] = table["truncated"] / table["passed"].str.len()
    rng = np.random.default_rng(0)
    print(f"tasks: {table['problem_id'].nunique()}, rows: {len(table)}")
    print(f"{'H':>4} {'exact (95% CI)':>26} {'any-of-8':>9} {'line F1 (95% CI)':>24} {'files':>6} {'cut off':>8}")
    for hint, rows in table.groupby("hint"):
        e_lo, e_hi = interval(rows["exact"].to_numpy(), rng)
        f_lo, f_hi = interval(rows["f1"].to_numpy(), rng)
        print(
            f"{hint:>4} {rows['exact'].mean():>8.4f} [{e_lo:.4f}, {e_hi:.4f}] {rows['any'].mean():>9.3f} "
            f"{rows['f1'].mean():>8.4f} [{f_lo:.4f}, {f_hi:.4f}] {rows['files'].mean():>6.3f} {rows['cut'].mean():>8.3f}"
        )
    formats: dict[float, dict[str, int]] = {}
    applies: dict[float, list[bool]] = {}
    cache = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    with open(sys.argv[2]) as handle:
        for line in handle:
            record = json.loads(line)
            counts = formats.setdefault(record["hint"], {})
            files = json.loads((cache / f"{record['problem_id']}.json").read_text()) if cache else None
            for text in record["completions"]:
                kind = reply_format(text)
                counts[kind] = counts.get(kind, 0) + 1
                if files is not None:
                    applies.setdefault(record["hint"], []).append(kind == "diff" and git_applies(files, text))
    print("reply formats (diff = at least one parseable changed line):")
    for hint in sorted(formats):
        total = sum(formats[hint].values())
        print(f"  H={hint}: " + ", ".join(f"{k} {v / total:.0%}" for k, v in sorted(formats[hint].items(), key=lambda kv: -kv[1])))
    for hint in sorted(applies):
        print(f"  H={hint}: applies cleanly to the pre-fix files (git apply --check): {np.mean(applies[hint]):.1%}")


def git_applies(files: dict[str, str], reply: str) -> bool:
    """Whether the reply's diff applies to the pre-fix versions of the gold patch's files (strict git apply)."""
    diff = patch_match.diff_text(reply).rstrip("\n") + "\n"
    with tempfile.TemporaryDirectory() as root:
        for path, text in files.items():
            target = Path(root) / path
            target.parent.mkdir(parents=True, exist_ok=True)
            if text:
                target.write_text(text)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        result = subprocess.run(["git", "apply", "--check", "-"], cwd=root, input=diff, capture_output=True, text=True)
        return result.returncode == 0


if __name__ == "__main__":
    main()
