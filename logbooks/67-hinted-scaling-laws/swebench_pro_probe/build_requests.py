"""Build single-turn hinted patch-writing requests for SWE-bench Pro 200 (scratch probe).

For each task: the PR description (instruction.md), the pre-fix contents of every file the gold patch touches
(fetched from the public repo at the fix commit's parent and verified against the diff's pre-image blob ids), and a
truncation hint (the first ``ceil(H * lines)`` lines of the gold patch). The model is asked for a full unified diff.
Writes requests.json.gz for scratch_swepro.sample and prints how many tasks fit the context.

Usage: python -m scratch_swepro.build_requests <tasks dir> <task list> <tokenizer dir> <cache dir> <out dir>
"""

import base64
import gzip
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path

from tokenizers import Tokenizer

from scratch_swepro import patch_match

LEVELS = (0.0, 0.5, 1.0)
ROLLOUTS = 8
CONTEXT = 65536
RESERVE = 512  # chat template and special tokens
INSTANCE = re.compile(r"^instance_(?P<org>.+?)__(?P<repo>.+)-(?P<sha>[0-9a-f]{40})(?:-v|$)")
FILE_HEADER = re.compile(r"^diff --git a/(.+?) b/(.+)$")
INDEX = re.compile(r"^index ([0-9a-f]+)\.\.([0-9a-f]+)")
PREAMBLE = "A code repository is available in the `/app` directory. "


def gh(path: str) -> dict:
    out = subprocess.run(["gh", "api", path], capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def blob_id(content: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()


def gold_files(diff: str) -> list[tuple[str, str]]:
    """(path, pre-image blob id prefix) per file in the patch; an all-zero id marks a new file."""
    files, path = [], None
    for line in diff.splitlines():
        header = FILE_HEADER.match(line)
        if header:
            path = header.group(1)
            continue
        index = INDEX.match(line)
        if index and path is not None:
            files.append((path, index.group(1)))
            path = None
    return files


def pre_fix_files(task: str, diff: str, cache: Path) -> dict[str, str] | None:
    """Pre-fix text of each file the gold patch touches ('' for new files), or None if any cannot be verified."""
    cached = cache / f"{task}.json"
    if cached.exists():
        return json.loads(cached.read_text())
    match = INSTANCE.match(task)
    assert match, task
    repo = f"{match['org']}/{match['repo']}"
    parent = gh(f"repos/{repo}/commits/{match['sha']}")["parents"][0]["sha"]
    contents: dict[str, str] | None = {}
    for path, pre in gold_files(diff):
        if set(pre) == {"0"}:
            contents[path] = ""
            continue
        try:
            entry = gh(f"repos/{repo}/contents/{path}?ref={parent}")
            raw = base64.b64decode(entry["content"])
            text = raw.decode("utf-8")
        except (subprocess.CalledProcessError, UnicodeDecodeError, KeyError) as error:
            print(f"{task}: cannot read {path}: {type(error).__name__}", flush=True)
            contents = None
            break
        if not blob_id(raw).startswith(pre):
            print(f"{task}: {path} pre-image mismatch", flush=True)
            contents = None
            break
        contents[path] = text
    cached.write_text(json.dumps(contents))
    return contents


def hint(diff: str, level: float) -> str:
    lines = diff.splitlines()
    return "\n".join(lines[: math.ceil(level * len(lines))])


def user_message(repo: str, description: str, files: dict[str, str], hint_text: str) -> str:
    parts = [
        f"You are fixing an issue in the repository {repo}. Write a patch in unified diff format, as `git diff` "
        "prints it, that makes the change described below. Reply with the complete patch in one ```diff block and "
        "nothing else.",
        description.strip(),
        "The files the patch changes, as they are now:",
    ]
    for path, text in files.items():
        parts.append(f'<file path="{path}">\n{text}</file>' if text else f'<file path="{path}" status="new file"></file>')
    if hint_text:
        parts.append(f"Hint: the first part of a reference patch (it may be cut off).\n<hint>\n{hint_text}\n</hint>")
    return "\n\n".join(parts)


def main() -> None:
    tasks_dir, task_list, tok_dir, cache, out = (Path(a) for a in sys.argv[1:6])
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
    requests, report = [], []
    for task in task_list.read_text().split():
        diff = (tasks_dir / task / "solution" / "gold_patch.diff").read_text()
        assert patch_match.score(diff, f"```diff\n{diff}\n```").exact, f"{task}: gold does not match itself"
        files = pre_fix_files(task, diff, cache)
        if files is None:
            report.append((task, "unverified", 0, 0))
            continue
        match = INSTANCE.match(task)
        repo = f"{match['org']}/{match['repo']}"
        description = (tasks_dir / task / "instruction.md").read_text().replace(PREAMBLE, "", 1)
        gold_tokens = len(tokenizer.encode(diff).ids)
        max_tokens = min(8192, max(1024, int(1.25 * gold_tokens) + 256))
        prompts = {level: user_message(repo, description, files, hint(diff, level)) for level in LEVELS}
        longest = max(len(tokenizer.encode(p).ids) for p in prompts.values())
        fits = longest + max_tokens + RESERVE <= CONTEXT and int(1.25 * gold_tokens) + 256 <= 8192
        report.append((task, "fits" if fits else "too long", longest, gold_tokens))
        if not fits:
            continue
        for level, prompt in prompts.items():
            requests.append(
                {
                    "method": "none" if level == 0 else "truncation",
                    "hint": level,
                    "problem_id": task,
                    "messages": [{"role": "user", "content": prompt}],
                    "chat_template_kwargs": {"enable_thinking": False},
                    "grading": {"gold_patch": diff},
                    "n": ROLLOUTS,
                    "top_k": -1 if level == 0 else 1000,
                    "max_tokens": max_tokens,
                }
            )
    (out / "requests.json.gz").write_bytes(gzip.compress(json.dumps(requests).encode()))
    (out / "fit_report.json").write_text(json.dumps(report, indent=1))
    counts = {s: sum(1 for _, status, _, _ in report if status == s) for s in ("fits", "too long", "unverified")}
    fit = [(n, g) for _, s, n, g in report if s == "fits"]
    print(counts, "requests:", len(requests))
    if fit:
        prompt_tokens = sorted(n for n, _ in fit)
        gold = sorted(g for _, g in fit)
        print("prompt tokens (H=1) median/max:", prompt_tokens[len(fit) // 2], prompt_tokens[-1])
        print("gold patch tokens median/max:", gold[len(fit) // 2], gold[-1])


if __name__ == "__main__":
    main()
