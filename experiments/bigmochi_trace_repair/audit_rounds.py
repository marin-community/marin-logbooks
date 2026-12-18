# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay Round 3 gates on the frozen checker review files."""

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

from experiments.bigmochi_trace_repair import quality

MESSAGE = re.compile(r"^\[(?:assistant|user|system|tool result)\]\n", re.MULTILINE)


def inspect(
    path: Path, family: str, *, audit_cut: bool = False, new_guards_only: bool = False
) -> tuple[list[str], bool]:
    """Read archived repaired turns and recover an exact pivot end when the continuation is provided."""
    text = path.read_text()
    header, trace = text.split("\n## Repaired trace\n", 1)
    trace = trace.strip().removeprefix("```\n").removesuffix("\n```")
    spans = list(MESSAGE.finditer(trace))
    cutoff = re.search(r"^- cut: (?:message index|assistant turn) (\d+),", header, re.MULTILINE)
    if cutoff is None:
        raise ValueError(f"missing cut metadata in {path}")
    turns = [i for i, m in enumerate(spans) if m.group().startswith("[assistant]")]
    ordinal = int(cutoff[1])
    start = ordinal if "message index" in cutoff[0] else turns[min(ordinal - 1, len(turns) - 1)]
    continued = re.search(r"\n## DeepSeek continued reasoning\n.*?\n~~~\n(.*?)\n~~~", header, re.DOTALL)
    rewritten = re.search(r"\n## Rewritten pivot\n.*?\n~~~\n(.*?)\n~~~", header, re.DOTALL)
    flags = set()
    pivot_found = False
    for i in turns:
        if i < start:
            continue
        end = spans[i + 1].start() if i + 1 < len(spans) else len(trace)
        body = trace[spans[i].end() : end]
        thinking, marker, answer = body.partition("\n(/thinking)\n")
        thinking = thinking.removeprefix("(thinking)\n") if marker else ""
        answer = answer if marker else body
        prompt = "\n".join(
            trace[m.end() : spans[j + 1].start()]
            for j, m in enumerate(spans[:i])
            if m.group().startswith(("[user]", "[system]"))
        )
        pivot_end = None
        if continued:
            tail = continued[1].strip()
            if tail and thinking.rstrip().endswith(tail):
                pivot_end = thinking.rstrip()[: -len(tail)]
                pivot_found = True
        turn_flags = quality.flags(prompt, thinking, answer, family, pivot_end=pivot_end)
        if new_guards_only:
            turn_flags = [
                flag for flag in turn_flags if flag in {quality.MODEL_IDENTITY_ISSUE, quality.LETTER_SPAM_ISSUE}
            ]
        flags.update(turn_flags)
        if audit_cut:
            retained = pivot_end if pivot_end is not None else thinking
            if rewritten and pivot_end is not None and pivot_end.rstrip().endswith(rewritten[1].strip()):
                retained = pivot_end.rstrip()[: -len(rewritten[1].strip())]
            flags.update(
                issue
                for _, issue in quality.early_cut_issues(prompt, retained, family)
                if not new_guards_only or issue == quality.UNKNOWN_OPTION_ISSUE
            )
    return sorted(flags), pivot_found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--new-guards-only", action="store_true")
    args = parser.parse_args()
    for n in (1, 2, 3, 4):
        directory = args.root / f"block-01-round-{n:02}"
        results = defaultdict(lambda: defaultdict(list))
        boundary = defaultdict(int)
        with (directory / "VERDICTS.csv").open(newline="") as file:
            for row in csv.DictReader(file):
                flags, pivot_found = inspect(
                    directory / row["file"], row["family"], audit_cut=True, new_guards_only=args.new_guards_only
                )
                verdict = row["verdict"]
                boundary[verdict] += pivot_found
                groups = [*flags]
                if flags:
                    groups.append("ANY")
                if set(flags) - {"incomplete pivot sentence"}:
                    groups.append("ANY WITHOUT PIVOT PUNCTUATION")
                for flag in groups:
                    results[flag][verdict].append(row["file"].split("-", 1)[0])
        print(f"ROUND {n} pivot boundary available {dict(boundary)}")
        for flag, groups in sorted(results.items()):
            print(
                flag,
                "defect",
                len(groups["DEFECT"]),
                ",".join(groups["DEFECT"]),
                "pass",
                len(groups["PASS"]),
                ",".join(groups["PASS"]),
            )


if __name__ == "__main__":
    main()
