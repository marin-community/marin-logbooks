"""Build completion-format (no chat template) hinted SWE-bench Pro requests (scratch probe).

Prompt = 3 worked exemplars ("issue + pre-fix files + gold patch") from SWE-bench Pro tasks outside the 200-task
list, then the target issue + files + hint block, then the answer prefilled with ``diff --git `` so generation
starts inside a patch. Exemplars are the smallest candidates by total tokens, one per repository. Generation stops
at the exemplar separator or end of text. Uses the same 150-task population, truncation hints and patch-match
grading as the chat probe (scratch_swepro.build_requests); a task whose prompt no longer fits the context is dropped.

Usage: python -m scratch_swepro.build_completion <tasks dir> <task list> <population fit_report.json> \
    <tokenizer dir> <cache dir> <out dir>
"""

import gzip
import json
import math
import sys
from pathlib import Path

from tokenizers import Tokenizer

from scratch_swepro import patch_match
from scratch_swepro.build_requests import CONTEXT, INSTANCE, LEVELS, PREAMBLE, ROLLOUTS, hint, pre_fix_files

SEPARATOR = "\n\n### END OF EXAMPLE ###\n\n"
# No trailing space: the tokenizer attaches the space to the next token, so a prefill ending in a space makes the
# model write "diff --git  a/..." with two spaces.
PREFILL = "diff --git"
# "=====" occurs inside one gold patch, so the separator is a marker no gold patch contains.
STOPS = ["### END OF EXAMPLE", "<|end_of_text|>"]
EXEMPLARS = 3
CANDIDATES = 40
RESERVE = 64
MAX_OUTPUT = 12288


def repo_name(task: str) -> str:
    match = INSTANCE.match(task)
    assert match, task
    return f"{match['org']}/{match['repo']}"


def block(task: str, description: str, files: dict[str, str], hint_text: str, patch: str | None) -> str:
    parts = [f"### Repository\n{repo_name(task)}", f"### Issue\n{description.strip()}", "### Files before the change"]
    for path, text in files.items():
        parts.append(f'<file path="{path}">\n{text}</file>' if text else f'<file path="{path}" status="new file"></file>')
    if hint_text:
        parts.append(f"### Hint (the first part of the reference patch; it may be cut off)\n{hint_text}")
    head = "\n\n".join(parts) + "\n\n### Patch\n"
    return head + patch.rstrip("\n") if patch is not None else head + PREFILL


def task_parts(tasks_dir: Path, task: str, cache: Path) -> tuple[str, str, dict[str, str]] | None:
    diff = (tasks_dir / task / "solution" / "gold_patch.diff").read_text()
    files = pre_fix_files(task, diff, cache)
    if files is None:
        return None
    description = (tasks_dir / task / "instruction.md").read_text().replace(PREAMBLE, "", 1)
    return diff, description, files


def choose_exemplars(tasks_dir: Path, evaluated: set[str], tokenizer: Tokenizer, cache: Path) -> list[str]:
    pool = []
    for path in sorted(tasks_dir.iterdir()):
        task = path.name
        if task in evaluated or not task.startswith("instance_"):
            continue
        rough = len((path / "solution" / "gold_patch.diff").read_text()) + len((path / "instruction.md").read_text())
        pool.append((rough, task))
    sized = []
    for _, task in sorted(pool)[:CANDIDATES]:
        parts = task_parts(tasks_dir, task, cache)
        if parts is None:
            continue
        diff, description, files = parts
        sized.append((len(tokenizer.encode(block(task, description, files, "", diff)).ids), task))
    chosen, repos = [], set()
    for tokens, task in sorted(sized):
        if repo_name(task) not in repos:
            chosen.append(task)
            repos.add(repo_name(task))
            print(f"exemplar {task[:70]}: {tokens} tokens", flush=True)
        if len(chosen) == EXEMPLARS:
            break
    return chosen


def main() -> None:
    tasks_dir, task_list, report_path, tok_dir, cache, out = (Path(a) for a in sys.argv[1:7])
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
    evaluated = set(task_list.read_text().split())
    population = [task for task, status, _, _ in json.loads(report_path.read_text()) if status == "fits"]
    exemplars = choose_exemplars(tasks_dir, evaluated, tokenizer, cache)
    shots = SEPARATOR.join(
        block(task, description, files, "", diff)
        for task in exemplars
        for diff, description, files in [task_parts(tasks_dir, task, cache)]
    )
    shot_tokens = len(tokenizer.encode(shots).ids)
    print(f"exemplar block: {shot_tokens} tokens", flush=True)
    requests, report = [], []
    for task in population:
        diff, description, files = task_parts(tasks_dir, task, cache)
        gold_tokens = len(tokenizer.encode(diff).ids)
        max_tokens = min(MAX_OUTPUT, 2 * gold_tokens + 1024)
        prompts = {level: shots + SEPARATOR + block(task, description, files, hint(diff, level), None) for level in LEVELS}
        longest = max(len(tokenizer.encode(p).ids) for p in prompts.values())
        fits = longest + max_tokens + RESERVE <= CONTEXT
        report.append((task, "fits" if fits else "too long", longest, gold_tokens))
        if not fits:
            continue
        assert patch_match.score(diff, PREFILL + diff.removeprefix(PREFILL)).exact, task
        for level, prompt in prompts.items():
            requests.append(
                {
                    "method": "none" if level == 0 else "truncation",
                    "hint": level,
                    "problem_id": task,
                    "prompt": prompt,
                    "prefix": PREFILL,
                    "stop": STOPS,
                    "grading": {"gold_patch": diff},
                    "n": ROLLOUTS,
                    "top_k": -1 if level == 0 else 1000,
                    "max_tokens": max_tokens,
                }
            )
    (out / "requests.json.gz").write_bytes(gzip.compress(json.dumps(requests).encode()))
    (out / "fit_report.json").write_text(json.dumps({"exemplars": exemplars, "tasks": report}, indent=1))
    fit = sorted(n for _, s, n, _ in report if s == "fits")
    print(f"population {len(population)}: fits {len(fit)}, dropped {len(population) - len(fit)}; requests {len(requests)}")
    print(f"prompt tokens (H=1) median {fit[len(fit) // 2]}, max {fit[-1]}")
    assert math.isfinite(shot_tokens)


if __name__ == "__main__":
    main()
