"""Sandbox-free grading of a generated patch against the gold patch (scratch probe for hinted SWE-bench Pro).

A patch is reduced to its changed lines: a multiset of (file, sign, line) with surrounding whitespace stripped and
blank lines dropped. Hunk positions and context lines are ignored. ``exact`` is equality of the two multisets, a
strict proxy for correctness that rejects valid alternative fixes; ``f1`` is their overlap; ``files`` is the share
of gold files the generated patch touches.
"""

import re
from collections import Counter
from dataclasses import dataclass

GIT_HEADER = re.compile(r"^diff --git +a/(.+?) b/(.+)$")
META = ("index ", "new file mode", "deleted file mode", "old mode", "new mode", "similarity index", "rename ", "Binary ")
DIFF_LINE = (" ", "+", "-", "@@", "diff --git", "\\", *META)


@dataclass(frozen=True)
class PatchScore:
    exact: bool
    f1: float
    files: float


def diff_text(reply: str) -> str:
    """The diff inside a reply: from its first diff header up to the first line that is not diff syntax.

    Diff body lines always carry a prefix character (or are empty), so the reply's closing ``` fence or any prose
    after the patch ends it, while fences inside changed content (``+```bash``) stay in the diff. Prose bullets
    (``- item``) after the patch are cut off by the non-diff line that precedes them.
    """
    start = re.search(r"^(?:diff --git |--- )", reply, re.MULTILINE)
    if start is None:
        return ""
    kept = []
    for line in reply[start.start() :].splitlines():
        if line and not line.startswith(DIFF_LINE):
            break
        kept.append(line)
    return "\n".join(kept)


def changed_lines(diff: str) -> Counter:
    """Multiset of (file, sign, stripped line) over a unified diff's added and removed lines."""
    changes: Counter = Counter()
    current = ""
    for line in diff.splitlines():
        header = GIT_HEADER.match(line)
        if header:
            current = header.group(2)
        elif line.startswith("+++ "):
            path = line[4:].split("\t")[0].strip()
            if path != "/dev/null":
                current = path[2:] if path.startswith(("a/", "b/")) else path
        elif line.startswith("--- "):
            path = line[4:].split("\t")[0].strip()
            if path != "/dev/null" and not current:
                current = path[2:] if path.startswith(("a/", "b/")) else path
        elif line.startswith(META) or line.startswith("@@"):
            continue
        elif line[:1] in "+-" and line[1:].strip():
            changes[(current, line[0], line[1:].strip())] += 1
    return changes


def score(gold_diff: str, reply: str) -> PatchScore:
    gold, predicted = changed_lines(gold_diff), changed_lines(diff_text(reply))
    if not gold:
        raise ValueError("gold patch has no changed lines")
    overlap = sum((gold & predicted).values())
    total = sum(gold.values()) + sum(predicted.values())
    gold_files = {f for f, _, _ in gold}
    hit = len(gold_files & {f for f, _, _ in predicted}) / len(gold_files)
    return PatchScore(exact=gold == predicted, f1=2 * overlap / total, files=hit)
