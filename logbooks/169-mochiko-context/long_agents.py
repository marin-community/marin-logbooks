# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Held-out tool actions from the public A11 solved SWE-rebench v2.1 traces.

Source (CC BY 4.0): https://huggingface.co/datasets/pupno/swe-rebench-v2.1-deepseek-v4.1-flash-a11-agent-successful-traces
"""

import argparse
import gzip
import hashlib
import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import asdict
from pathlib import Path

from transformers import AutoTokenizer

from experiments.marin_tokenizer import marin_tokenizer

from .corpus import TOKENIZER_REVISION, Example, encode, paired_prompts, parquet_rows, suffix

REPO = "pupno/swe-rebench-v2.1-deepseek-v4.1-flash-a11-agent-successful-traces"
REVISION = "ead47faebbd0a43641acb6f2e94441c5f8588ec0"
MIN_HISTORY_CHARS = 210_000
QWEN_REVISION = "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"
CONTEXT = 65_536
MIN_HISTORY = CONTEXT - 1024
MAX_TARGET = 512

# Skip the entire example if it contains an email address or a likely credential.
_SENSITIVE = re.compile(
    r"[a-zA-Z0-9._+\-]@[A-Za-z0-9.-]{2,128}\.[a-zA-Z]{2,20}\b"
    r"|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"
    r"|(?:gh[pousr]_|github_pat_|hf_|sk-)[a-zA-Z0-9_\-]{24,}|AKIA[A-Z0-9]{16}"
    r"""|(?i:password|passwd|secret|api[_-]?key|token)\s*[:=]\s*['"][^'"]{20,200}['"]"""
)


def agent_turns() -> Iterator[tuple[str, str, str]]:
    """Yield one final substantive tool action and its visible history per solved task.

    Keep the shards in published order. The character cutoff screens for long
    trajectories before the caller applies the exact tokenizer-specific budget.
    """
    for shard in range(2):
        for row in parquet_rows(REPO, REVISION, f"data/train-{shard:05d}-of-00002.parquet"):
            history = []
            candidate = None
            for message in json.loads(row["messages"]):
                role = message["role"].capitalize() + ":"
                parts = [message.get("content") or ""]
                calls = message.get("tool_calls") or ()
                for call in calls:
                    fn = call["function"]
                    args = json.dumps(fn["arguments"], sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                    parts.append(f'{fn["name"]}({args})')
                body = "\n".join(parts).strip()
                if calls and message["role"] == "assistant" and 100 <= len(body) <= 1400:
                    candidate = (len(history), " " + body)
                history.append(f"{role} {body}\n")
            if candidate is None:
                continue
            index, target = candidate
            prompt = "".join(history[:index]) + "Assistant:"
            if len(prompt) >= MIN_HISTORY_CHARS and not _SENSITIVE.search(prompt + target):
                yield row["task_id"], prompt, target


def _window(condition: str) -> int:
    return CONTEXT if condition == "full" else int(condition.removesuffix("k")) * 1024


def panel(turns: Iterable[tuple[str, str, str]], marin, qwen, *, skip: int, count: int) -> list[Example]:
    """Select disjoint slices of the eligible tasks, always in published order."""
    if skip < 0 or count <= 0:
        raise ValueError("Specify a nonnegative skip and positive count")
    seen = set()
    result = []
    for uid, history, target in turns:
        if uid in seen or any(not 0 < len(encode(tok, target)) <= MAX_TARGET for tok in (marin, qwen)):
            continue
        ids = encode(marin, history)
        if len(ids) < MIN_HISTORY:
            continue
        seen.add(uid)
        if len(seen) <= skip:
            continue

        prompt = suffix(marin, ids, MIN_HISTORY)
        prompts = paired_prompts(marin, prompt, CONTEXT)
        qwen_ids = encode(qwen, prompt)
        # Qwen often needs more tokens for tool output. Shorten the same UTF-8
        # suffix for both models and reserve a fixed action budget at each cap.
        for name, text in prompts.items():
            limit = _window(name) - MAX_TARGET
            common = min(text, suffix(marin, ids, limit), suffix(qwen, qwen_ids, limit), key=len)
            if not common or not history.endswith(common):
                raise ValueError(f"Invalid shared prompt boundary for {uid}/{name}")
            prompts[name] = common
        result.append(Example("agent", uid, prompts, target))
        if len(result) == count:
            return result
    raise ValueError(f"Requested {count} tasks after skipping {skip}, found only {len(result)}")


def prompt_range(tok, examples: list[Example]) -> tuple[int, int]:
    """Check all scoring boundaries after retokenization and return full prompt lengths."""
    lengths = []
    for ex in examples:
        target = encode(tok, ex.target)
        if tok.decode(target, clean_up_tokenization_spaces=False) != ex.target:
            raise ValueError(f"Non-reversible target for {ex.uid}")
        for name, text in ex.prompts.items():
            ids = encode(tok, text)
            if tok.decode(ids, clean_up_tokenization_spaces=False) != text or len(ids) + len(target) > _window(name):
                raise ValueError(f"Invalid prompt or token budget for {ex.uid}/{name}")
            if name == "full":
                lengths.append(len(ids))
    return min(lengths), max(lengths)


def write_panel(path: Path, examples: list[Example]) -> str:
    """Write reproducible gzip bytes and return the uncompressed evaluation digest."""
    digest = hashlib.sha256()
    with path.open("xb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as out:
        for item in examples:
            line = (json.dumps(asdict(item), ensure_ascii=False, sort_keys=True) + "\n").encode()
            out.write(line)
            digest.update(line)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--skip", type=int, default=0, help="Number of eligible unique tasks to skip")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    marin = AutoTokenizer.from_pretrained(marin_tokenizer, revision=TOKENIZER_REVISION)
    qwen = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B-Base", revision=QWEN_REVISION)
    qwen.backend_tokenizer.normalizer = None
    examples = panel(agent_turns(), marin, qwen, skip=args.skip, count=args.count)
    for name, tok in (("Marin", marin), ("Qwen", qwen)):
        print(name, "full prompt token range", prompt_range(tok, examples), flush=True)
    print("agent tasks", len(examples), "dataset_hash", write_panel(args.out, examples))


if __name__ == "__main__":
    main()
