"""Apply the source patches in vllm_patches/ to the installed vLLM, in place, before any engine starts.

Local-only runtime patching (no wheel build). Each patch is a unified diff against one file under the
installed ``vllm`` package; every hunk must match the installed text exactly once or the task fails.
A file that already carries every hunk's result (and none of its original text) is accepted as is.
The patched file replaces the installed one by rename, so a hard-linked package cache shared by later
tasks on the node is left untouched. The file's sha256 is logged before and after.
"""

import hashlib
import importlib.util
import os
import sys
from pathlib import Path

PATCH_DIR = Path(__file__).with_name("vllm_patches")


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def hunks(diff: str) -> tuple[str, list[tuple[str, str]]]:
    target, found, current = None, [], None
    for line in diff.splitlines():
        if line.startswith("+++ "):
            target = line[4:].split("\t")[0].removeprefix("b/")
            continue
        if line.startswith("--- "):
            continue
        if line.startswith("@@"):
            current = ([], [])
            found.append(current)
        elif current is not None:
            tag, body = (line[:1], line[1:]) if line else (" ", "")
            if tag not in " -+":
                raise ValueError(f"unexpected diff line {line!r}")
            if tag in " -":
                current[0].append(body)
            if tag in " +":
                current[1].append(body)
    if target is None or not target.startswith("vllm/") or not found:
        raise ValueError(f"patch must target one file under vllm/, got {target!r} with {len(found)} hunks")
    return target, [("\n".join(old) + "\n", "\n".join(new) + "\n") for old, new in found]


def apply(patch: Path, site: Path) -> None:
    target, changes = hunks(patch.read_text())
    path = site / target
    text = path.read_text()
    before = sha(text)
    if all(text.count(new) == 1 and old not in text for old, new in changes):
        print(f"VLLM_SOURCE_PATCH already applied {patch.name} to {path}: sha256 {before}", flush=True)
        return
    for old, new in changes:
        count = text.count(old)
        if count != 1:
            raise RuntimeError(f"VLLM_SOURCE_PATCH_FAILED {patch.name}: hunk matches {count} times in {path}: {old[:200]!r}")
        text = text.replace(old, new)
    staged = path.with_name(f".{path.name}.patched")
    staged.write_text(text)
    os.replace(staged, path)
    print(
        f"VLLM_SOURCE_PATCH applied {patch.name} to {path}: {len(changes)} hunks, "
        f"sha256 {before} -> {sha(text)}",
        flush=True,
    )


def main() -> None:
    site = Path(importlib.util.find_spec("vllm").origin).parent.parent
    for patch in sorted(PATCH_DIR.glob("*.patch")):
        apply(patch, site)


if __name__ == "__main__":
    sys.exit(main())
