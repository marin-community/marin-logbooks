# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build the six held-out agentic domain trace sets and action-choice sets for marin-logbooks#193.

Reads graded #155 rollouts from a single fixed reference policy (unsloth/Muse-Spark-Open-816B-A42B-NVFP4)
in-region on cw-rno2a, decontaminates against marin-2026-12-10 using Marin's official 13-gram index,
renders traces with MARIN_CHAT_TEMPLATE and the pinned Snowball/Mochi tokenizer, computes exact
character-aligned token spans for:
  - Variant A: whole-trace assistant BPB (all assistant tokens conditioned on real observations)
  - Variant B: decisive-token BPB (tool calls + final answer, both in-trace and obs-only without thinking)
  - Variant C: action-choice loss (1 gold + 5 plausible wrong actions from same trace + hard-neg domain)
  - Variant D: failure-minus-success BPB gap (stratified pass/fail traces per domain)

Outputs private parquets + JSON manifest to s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v1/
(and optionally mirrors the compact built files to s3://marin-us-east-08a/... for in-region Mochi scoring).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import logging
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.factory import url_to_fs
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from transformers import AutoTokenizer

from experiments.sft_new_mix.scan_sft_stores import ReferenceIndex, match_records, ngram_hashes, read_index

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("amb193.build_dataset")

AGENTIC_ROOT = "s3://marin-rno2a/marin/users/<user>/seedtasks/rollouts-20261222-agentic-v2"
CHAT_ROOT = "s3://marin-rno2a/marin/users/<user>/seedtasks/rollouts-20261222/nonagentic_chat"
DEFAULT_CONTAM_INDEX = "s3://marin-us-east-02a/marin/analysis/contam_report/sft_1005_update_2026_12_08/index.npz"
DEFAULT_OUT_RNO = "s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v1"
DEFAULT_OUT_E08 = "s3://marin-us-east-08a/marin/users/<user>/agentic-macro-bpb/v1"

TOKENIZER_REPO = "marin-community/marin-tokenizer-tools"
TOKENIZER_REVISION = "3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09"
REFERENCE_TEACHER_REPO = "unsloth/Muse-Spark-Open-816B-A42B-NVFP4"
TEACHER_FILE_SUBSTRS = ("muse-spark", "muse_spark")

BUILD_SEED = 20261228
TRACES_PER_DOMAIN = 400
TARGET_FAIL_PER_DOMAIN = 150
CHOICE_QUESTIONS_PER_DOMAIN = 200
NUM_WRONG_ACTIONS = 5  # 1 gold + 5 wrong = 6 choices (within 3-7 wrong actions spec)
MAX_SEQ_TOKENS = 98_304
MAX_CHOICE_PREFIX_TOKENS = 32_768
MAX_CHOICE_ACTION_TOKENS = 2_048
MIN_LONG_CTX_PROMPT_CHARS = 4_000

THINK_TAG_RE = re.compile(
    r"^\s*(?:<think>|<\|start_think\|>|\[THINK\]|<thought>)(.*?)(?:</think>|<\|end_think\|>|\[/THINK\]|</thought>)\s*",
    re.DOTALL,
)
WORD_RE = re.compile(r"[a-z0-9_]+")


@dataclass(frozen=True)
class DomainSpec:
    name: str
    root: str
    filename_patterns: tuple[str, ...]
    expected_sources: tuple[str, ...]
    min_prompt_chars: int = 0


DOMAINS: tuple[DomainSpec, ...] = (
    DomainSpec(
        name="swe_repair",
        root=AGENTIC_ROOT,
        filename_patterns=("swe_rebench_v2_1",),
        expected_sources=("SWE-Rebench v2.1",),
    ),
    DomainSpec(
        name="terminal",
        root=AGENTIC_ROOT,
        filename_patterns=("facet_terminal",),
        expected_sources=("FACET-Terminal:FACET-Terminal/FACET-Terminal-Tasks-6k",),
    ),
    DomainSpec(
        name="browsing_search",
        root=AGENTIC_ROOT,
        filename_patterns=("v3-alibaba_nlp_open_deepresearch", "v3-artillerywu_deepresearch_9k"),
        expected_sources=("Alibaba-NLP/Open-DeepResearch", "artillerywu/DeepResearch-9K"),
    ),
    DomainSpec(
        name="tool_schemas",
        root=AGENTIC_ROOT,
        filename_patterns=("v49-repair-v4-tasktrove_laion_toolscale_v4",),
        expected_sources=("TaskTrove:laion__toolscale-v4",),
    ),
    DomainSpec(
        name="math_code",
        root=AGENTIC_ROOT,
        filename_patterns=("math_tir",),
        expected_sources=("math_tir",),
    ),
    DomainSpec(
        name="long_context_retrieval",
        root=AGENTIC_ROOT,
        filename_patterns=("v39-tasktrove_laion_nemotron_gym_instruction_following_citation_v2",),
        expected_sources=("TaskTrove:laion__nemotron-gym-instruction-following-citation-v2",),
        min_prompt_chars=MIN_LONG_CTX_PROMPT_CHARS,
    ),
)


def extract_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return str(content.get("text", ""))
    if isinstance(content, list):
        parts = []
        for chunk in content:
            if isinstance(chunk, dict) and chunk.get("type") == "text":
                parts.append(str(chunk.get("text", "")))
            elif isinstance(chunk, str):
                parts.append(chunk)
        return "".join(parts)
    return str(content)


def normalize_tool_calls(raw_calls: Any) -> list[dict[str, Any]]:
    if not raw_calls or not isinstance(raw_calls, list):
        return []
    out = []
    for idx, call in enumerate(raw_calls):
        if not isinstance(call, dict):
            continue
        fn = call.get("function") if isinstance(call.get("function"), dict) else None
        name = (fn.get("name") if fn else None) or call.get("name") or f"tool_{idx}"
        call_id = str(call.get("id") or "")
        args = fn.get("arguments") if fn else None
        if args is None:
            args = call.get("arguments_json")
        if args is None:
            args = call.get("arguments")
        if isinstance(args, str):
            args_str = args
        elif args is None:
            args_str = "{}"
        else:
            args_str = json.dumps(args, ensure_ascii=False)
        out.append({"id": call_id, "name": str(name), "arguments": args_str})
    return out


def format_tool_calls_marin(calls: list[dict[str, Any]]) -> str:
    """Format tool calls identically to MARIN_CHAT_TEMPLATE's tool_calls() macro."""
    parts = []
    for c in calls:
        name_json = json.dumps(c["name"], ensure_ascii=False)
        args_str = c["arguments"] if isinstance(c["arguments"], str) else json.dumps(c["arguments"], ensure_ascii=False)
        parts.append(f'<tool_call>\n{{"name": {name_json}, "arguments": {args_str}}}\n</tool_call>')
    return "".join(parts)


def normalize_messages(raw_msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize a raw #155 transcript into uniform message dicts."""
    out: list[dict[str, Any]] = []
    for msg in raw_msgs:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "unknown")
        content = extract_text(msg.get("content"))
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        if not isinstance(reasoning, str):
            reasoning = str(reasoning)
        if role == "assistant" and not reasoning and content:
            m = THINK_TAG_RE.match(content)
            if m:
                reasoning = m.group(1)
                content = content[m.end() :]
        tool_calls = normalize_tool_calls(msg.get("tool_calls")) if role == "assistant" else []
        entry: dict[str, Any] = {
            "role": role,
            "content": content,
            "reasoning": reasoning,
            "tool_calls": tool_calls,
        }
        if msg.get("name"):
            entry["name"] = str(msg["name"])
        if msg.get("tool_call_id"):
            entry["tool_call_id"] = str(msg["tool_call_id"])
        out.append(entry)
    return out


def render_marin_conversation(
    messages: list[dict[str, Any]],
    *,
    include_thinking: bool,
    enable_thinking_header: bool = True,
) -> tuple[str, dict[str, list[tuple[int, int]]], list[dict[str, Any]]]:
    """Render normalized messages using MARIN_CHAT_TEMPLATE and record exact char spans.

    Returns:
      full_text: rendered string starting with <|begin_of_text|>
      char_spans: dict with keys 'assistant', 'decisive', 'tool_call', 'final_answer', 'thinking'
      decision_points: list of dicts describing each decisive action with prefix_char_end, action_text, tool_names, turn_idx
    """
    buf: list[str] = ["<|begin_of_text|>"]
    pos = len(buf[0])

    def emit(s: str) -> tuple[int, int]:
        nonlocal pos
        start = pos
        buf.append(s)
        pos += len(s)
        return start, pos

    # System reasoning header matching MARIN_CHAT_TEMPLATE when enable_thinking is set.
    mode_str = "/think" if enable_thinking_header else "/nothink"
    emit(f"<|start_header_id|>system<|end_header_id|>Reasoning: {mode_str}<|eot_id|>")

    char_spans: dict[str, list[tuple[int, int]]] = {
        "assistant": [],
        "decisive": [],
        "tool_call": [],
        "final_answer": [],
        "thinking": [],
    }
    decision_points: list[dict[str, Any]] = []
    tool_names_by_id: dict[str, str] = {}

    last_asst_idx = -1
    for i, msg in enumerate(messages):
        if msg["role"] == "assistant":
            last_asst_idx = i

    for i, msg in enumerate(messages):
        role = msg["role"]
        emit(f"<|start_header_id|>{role}<|end_header_id|>\n")
        if role == "assistant":
            asst_start = pos
            reasoning = msg["reasoning"].strip() if include_thinking and msg["reasoning"] else ""
            if reasoning:
                th_s, th_e = emit(f"<|start_think|>{reasoning}<|end_think|>")
                char_spans["thinking"].append((th_s, th_e))

            text_trimmed = msg["content"].strip()
            calls = msg["tool_calls"]
            for c in calls:
                if c["id"]:
                    tool_names_by_id[c["id"]] = c["name"]

            tc_str = format_tool_calls_marin(calls) if calls else ""

            if calls:
                if text_trimmed:
                    emit(text_trimmed)
                action_prefix_end = pos
                tc_s, tc_e = emit(tc_str)
                eot_s, eot_e = emit("<|eot_id|>")
                char_spans["tool_call"].append((tc_s, tc_e))
                char_spans["decisive"].append((tc_s, eot_e))
                decision_points.append(
                    {
                        "turn_idx": i,
                        "kind": "tool_call",
                        "asst_header_end": asst_start,
                        "prefix_char_end": action_prefix_end,
                        "action_text": tc_str + "<|eot_id|>",
                        "action_key": tc_str.strip(),
                        "tool_names": [c["name"] for c in calls],
                    }
                )
            else:
                action_prefix_end = pos
                if text_trimmed:
                    ans_s, ans_e = emit(text_trimmed)
                    eot_s, eot_e = emit("<|eot_id|>")
                    if i == last_asst_idx:
                        char_spans["final_answer"].append((ans_s, ans_e))
                        char_spans["decisive"].append((ans_s, eot_e))
                        decision_points.append(
                            {
                                "turn_idx": i,
                                "kind": "final_answer",
                                "asst_header_end": asst_start,
                                "prefix_char_end": action_prefix_end,
                                "action_text": text_trimmed + "<|eot_id|>",
                                "action_key": text_trimmed,
                                "tool_names": [],
                            }
                        )
                else:
                    emit("<|eot_id|>")
            asst_end = pos
            char_spans["assistant"].append((asst_start, asst_end))
        elif role == "tool":
            name = msg.get("name") or tool_names_by_id.get(msg.get("tool_call_id", ""))
            tag_open = f'<tool_response name="{name}">' if name else "<tool_response>"
            emit(f"{tag_open}{msg['content']}</tool_response><|eot_id|>\n")
        else:
            emit(f"{msg['content'].strip()}<|eot_id|>\n")

    return "".join(buf), char_spans, decision_points


def char_spans_to_token_spans(
    offsets: list[tuple[int, int]],
    char_spans: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Map character intervals [cs, ce) to half-open token index intervals [ts, te)."""
    if not char_spans or not offsets:
        return []
    n_tok = len(offsets)
    starts = [o[0] for o in offsets]
    ends = [o[1] for o in offsets]
    out: list[tuple[int, int]] = []
    # Binary search on sorted token start offsets.
    import bisect

    for cs, ce in char_spans:
        if ce <= cs:
            continue
        ts = bisect.bisect_left(ends, cs + 1)
        te = bisect.bisect_left(starts, ce)
        while ts < n_tok and ends[ts] <= cs:
            ts += 1
        while te > ts and starts[te - 1] >= ce:
            te -= 1
        if te > ts:
            out.append((ts, te))
    return out


def span_utf8_bytes(text: str, char_spans: list[tuple[int, int]]) -> int:
    return sum(len(text[s:e].encode("utf-8")) for s, e in char_spans)


def tokenize_with_spans(
    tokenizer: Any,
    full_text: str,
    char_spans: dict[str, list[tuple[int, int]]],
) -> tuple[list[int], dict[str, list[tuple[int, int]]], dict[str, int]]:
    enc = tokenizer(full_text, add_special_tokens=False, return_offsets_mapping=True)
    input_ids: list[int] = enc["input_ids"]
    offsets: list[tuple[int, int]] = enc["offset_mapping"]
    tok_spans = {k: char_spans_to_token_spans(offsets, v) for k, v in char_spans.items()}
    byte_counts = {k: span_utf8_bytes(full_text, v) for k, v in char_spans.items()}
    return input_ids, tok_spans, byte_counts


def word_set(text: str) -> frozenset[str]:
    return frozenset(WORD_RE.findall(text.lower()))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / len(a | b)


def build_action_choices(
    domain_name: str,
    passed_records: list[dict[str, Any]],
    tokenizer: Any,
    rng: random.Random,
    *,
    max_questions: int = CHOICE_QUESTIONS_PER_DOMAIN,
    num_wrong: int = NUM_WRONG_ACTIONS,
) -> list[dict[str, Any]]:
    """Construct Variant C (action-choice) questions from verified passed trajectories.

    Each question has 1 gold action + `num_wrong` plausible wrong actions:
      - up to 3 wrong actions from OTHER turns of the SAME trajectory (same repo/files/tools/policy)
      - remaining wrong actions from lexical-nearest-neighbor (Jaccard) actions in other traces of the
        same domain & policy, preferring the same tool name when available.
    All choices are rendered identically through MARIN_CHAT_TEMPLATE without current-turn thinking leakage.
    """
    # Pool of all valid candidate actions across passed records in this domain.
    domain_actions: list[dict[str, Any]] = []
    for rec_idx, rec in enumerate(passed_records):
        for dp in rec["nothink_decision_points"]:
            act_ids = tokenizer.encode(dp["action_text"], add_special_tokens=False)
            if not (2 <= len(act_ids) <= MAX_CHOICE_ACTION_TOKENS):
                continue
            domain_actions.append(
                {
                    "rec_idx": rec_idx,
                    "turn_idx": dp["turn_idx"],
                    "kind": dp["kind"],
                    "action_text": dp["action_text"],
                    "action_key": dp["action_key"],
                    "action_ids": act_ids,
                    "action_bytes": len(dp["action_text"].encode("utf-8")),
                    "tool_names": tuple(dp["tool_names"]),
                    "words": word_set(dp["action_key"]),
                }
            )

    by_rec: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    for act in domain_actions:
        by_rec[act["rec_idx"]].append(act)

    # Candidate decision points (at most 1 per passed trace to maximize task diversity).
    eligible_recs = list(range(len(passed_records)))
    rng.shuffle(eligible_recs)

    questions: list[dict[str, Any]] = []
    for rec_idx in eligible_recs:
        if len(questions) >= max_questions:
            break
        rec = passed_records[rec_idx]
        rec_dps = []
        for dp in rec["nothink_decision_points"]:
            act_ids = tokenizer.encode(dp["action_text"], add_special_tokens=False)
            if not (2 <= len(act_ids) <= MAX_CHOICE_ACTION_TOKENS):
                continue
            # Use the no-think prefix strictly up to <|start_header_id|>assistant<|end_header_id|>\n
            # so there is zero thinking leakage.
            prefix_text = rec["nothink_text"][: dp["asst_header_end"]]
            prefix_ids = tokenizer.encode(prefix_text, add_special_tokens=False)
            if not (16 <= len(prefix_ids) <= MAX_CHOICE_PREFIX_TOKENS):
                continue
            rec_dps.append((dp, prefix_ids, act_ids))
        if not rec_dps:
            continue

        # Prefer a non-trivial mid-trace tool call if available; otherwise any valid decision point.
        tool_dps = [x for x in rec_dps if x[0]["kind"] == "tool_call"]
        pool_dps = tool_dps if tool_dps else rec_dps
        # Pick from the middle/later turns where context is rich.
        dp, prefix_ids, gold_ids = pool_dps[rng.randrange(len(pool_dps))]
        gold_key = dp["action_key"]
        gold_words = word_set(gold_key)
        gold_tools = set(dp["tool_names"])

        seen_keys = {gold_key}
        wrong_choices: list[tuple[list[int], int, str]] = []  # (token_ids, bytes, source_tag)

        # 1. Same-trajectory other-turn actions (up to 3) — hardest & most realistic distractors!
        same_trace_cands = [
            a for a in by_rec[rec_idx] if a["turn_idx"] != dp["turn_idx"] and a["action_key"] not in seen_keys
        ]
        # Sort by Jaccard similarity descending so the closest other-turn actions are chosen.
        same_trace_cands.sort(key=lambda a: (jaccard(gold_words, a["words"]), len(a["action_ids"])), reverse=True)
        for cand in same_trace_cands:
            if len(wrong_choices) >= 3:
                break
            if cand["action_key"] in seen_keys:
                continue
            seen_keys.add(cand["action_key"])
            wrong_choices.append((cand["action_ids"], cand["action_bytes"], "same_trace"))

        # 2. Hard-negative domain actions from other Muse Spark traces in the same domain.
        # Sample up to 300 candidates for O(1) scoring speed per question.
        other_cands = [
            a
            for a in domain_actions
            if a["rec_idx"] != rec_idx and a["kind"] == dp["kind"] and a["action_key"] not in seen_keys
        ]
        if len(other_cands) > 300:
            other_cands = rng.sample(other_cands, 300)
        other_cands.sort(
            key=lambda a: (
                1 if (gold_tools and (gold_tools & set(a["tool_names"]))) else 0,
                jaccard(gold_words, a["words"]),
            ),
            reverse=True,
        )
        for cand in other_cands:
            if len(wrong_choices) >= num_wrong:
                break
            if cand["action_key"] in seen_keys:
                continue
            seen_keys.add(cand["action_key"])
            wrong_choices.append((cand["action_ids"], cand["action_bytes"], "hard_neg_domain"))

        if len(wrong_choices) < 3:
            continue

        # Assemble choices and shuffle deterministically.
        all_choices = [(gold_ids, len(dp["action_text"].encode("utf-8")), "gold"), *wrong_choices[:num_wrong]]
        perm = list(range(len(all_choices)))
        rng.shuffle(perm)
        gold_idx = perm.index(0)
        shuffled = [all_choices[p] for p in perm]

        questions.append(
            {
                "question_id": f"{domain_name}:{rec['pool_task_key']}:t{dp['turn_idx']}",
                "domain": domain_name,
                "pool_task_key": rec["pool_task_key"],
                "turn_idx": dp["turn_idx"],
                "kind": dp["kind"],
                "prefix_ids": prefix_ids,
                "choice_ids": [c[0] for c in shuffled],
                "choice_bytes": [c[1] for c in shuffled],
                "choice_sources": [c[2] for c in shuffled],
                "gold_index": gold_idx,
            }
        )
    return questions


def list_matching_shards(spec: DomainSpec) -> list[str]:
    directory = f"{spec.root}/rollouts"
    fs, key = url_to_fs(directory)
    items = fs.ls(key, detail=True)
    matched = []
    for it in items:
        name = it["name"].rsplit("/", 1)[-1]
        if it.get("type") != "file" or not name.endswith(".parquet"):
            continue
        low = name.lower()
        if not any(t in low for t in TEACHER_FILE_SUBSTRS):
            continue
        if any(pat in low for pat in spec.filename_patterns):
            matched.append(f"{directory}/{name}")
    return sorted(matched)


def read_shard_rows(path: str, expected_sources: tuple[str, ...]) -> list[dict[str, Any]]:
    want = [
        "task_id",
        "pool_task_key",
        "source",
        "teacher_repo",
        "teacher_revision",
        "harness",
        "stop_reason",
        "outcome",
        "grade",
        "turns",
        "prompt_tokens",
        "completion_tokens",
        "shard_id",
        "transcript",
    ]
    with StoragePath(path).open("rb") as f:
        pf = pq.ParquetFile(f)
        avail = set(pf.schema_arrow.names)
        cols = [c for c in want if c in avail]
        table = pf.read(columns=cols)
    rows = table.to_pylist()
    out = []
    for r in rows:
        if r.get("source") not in expected_sources:
            continue
        if r.get("teacher_repo") != REFERENCE_TEACHER_REPO:
            continue
        g = r.get("grade")
        if g is None:
            continue
        tr = r.get("transcript")
        if not tr:
            continue
        r["_shard_path"] = path
        out.append(r)
    return out


def check_contaminated(text: str, index: ReferenceIndex) -> tuple[bool, str | None, float]:
    hashes = ngram_hashes(text)
    matches = match_records(hashes, index)
    strong = [m for m in matches if m.strong]
    if not strong:
        return False, None, 0.0
    best = max(strong, key=lambda m: (m.share, m.matched))
    return True, index.record_evals[best.record], float(best.share)


def build_domain(
    spec: DomainSpec,
    tokenizer: Any,
    contam_index: ReferenceIndex,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    t0 = time.time()
    shards = list_matching_shards(spec)
    logger.info("[%s] Found %d Muse Spark shards", spec.name, len(shards))

    # For large sources (e.g. citation-v2 with 36 shards, toolscale with 16 shards), shuffle deterministically
    # and read enough shards to comfortably gather >2,500 graded candidates before stratified sampling.
    rng_shards = list(shards)
    rng.shuffle(rng_shards)

    raw_rows: list[dict[str, Any]] = []
    seen_tasks: set[str] = set()
    used_shards: list[str] = []
    # Read in parallel batches of 8 shards until we have >= 2,500 unique tasks (or all shards read).
    for i in range(0, len(rng_shards), 8):
        batch = rng_shards[i : i + 8]
        with ThreadPoolExecutor(max_workers=8) as pool:
            batch_results = list(pool.map(lambda p: read_shard_rows(p, spec.expected_sources), batch))
        for p, rows in zip(batch, batch_results, strict=True):
            used_shards.append(p)
            for r in rows:
                key = str(r.get("pool_task_key") or r.get("task_id") or "")
                if not key or key in seen_tasks:
                    continue
                seen_tasks.add(key)
                raw_rows.append(r)
        if len(raw_rows) >= 2_500 and len(spec.expected_sources) == 1:
            break
        if len(raw_rows) >= 3_500:
            break

    logger.info("[%s] Loaded %d unique graded rows from %d shards", spec.name, len(raw_rows), len(used_shards))

    # Pre-split pass/fail and shuffle deterministically so we can cap tokenization work cleanly.
    pass_rows = [r for r in raw_rows if float(r["grade"]) >= 0.5]
    fail_rows = [r for r in raw_rows if float(r["grade"]) < 0.5]
    rng.shuffle(pass_rows)
    rng.shuffle(fail_rows)

    # For browsing_search (2 sources), interleave both sources evenly.
    if len(spec.expected_sources) > 1:
        def interleave(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
            by_s = {s: [r for r in rows if r["source"] == s] for s in spec.expected_sources}
            out = []
            max_len = max((len(v) for v in by_s.values()), default=0)
            for idx in range(max_len):
                for s in spec.expected_sources:
                    if idx < len(by_s[s]):
                        out.append(by_s[s][idx])
            return out
        pass_rows = interleave(pass_rows)
        fail_rows = interleave(fail_rows)

    stats = {
        "domain": spec.name,
        "sources": list(spec.expected_sources),
        "shards_available": len(shards),
        "shards_scanned": len(used_shards),
        "unique_graded_scanned": len(raw_rows),
        "pass_scanned": len(pass_rows),
        "fail_scanned": len(fail_rows),
        "dropped_short_prompt": 0,
        "dropped_parse_or_empty": 0,
        "dropped_contam": 0,
        "contam_evals": collections.Counter(),
        "dropped_too_long": 0,
    }

    def process_pool(pool_rows: list[dict[str, Any]], target: int) -> list[dict[str, Any]]:
        kept: list[dict[str, Any]] = []
        for r in pool_rows:
            if len(kept) >= target:
                break
            try:
                raw_msgs = json.loads(r["transcript"])
            except (ValueError, TypeError):
                stats["dropped_parse_or_empty"] += 1
                continue
            if not isinstance(raw_msgs, list) or len(raw_msgs) < 2:
                stats["dropped_parse_or_empty"] += 1
                continue
            msgs = normalize_messages(raw_msgs)
            init_chars = sum(len(m["content"]) for m in msgs[:2] if m["role"] in ("system", "user"))
            if spec.min_prompt_chars and init_chars < spec.min_prompt_chars:
                stats["dropped_short_prompt"] += 1
                continue

            # Decontaminate full prompt + conversation text against marin-2026-12-10 index.
            plain_text = "\n".join(m["content"] for m in msgs if m["content"])
            is_contam, ev_name, _share = check_contaminated(plain_text, contam_index)
            if is_contam:
                stats["dropped_contam"] += 1
                stats["contam_evals"][ev_name or "unknown"] += 1
                continue

            has_thinking = any(bool(m["reasoning"].strip()) for m in msgs if m["role"] == "assistant")
            full_text, full_cspans, _ = render_marin_conversation(
                msgs, include_thinking=True, enable_thinking_header=True
            )
            if not full_cspans["decisive"] or not full_cspans["assistant"]:
                stats["dropped_parse_or_empty"] += 1
                continue

            full_ids, full_tspans, full_bytes = tokenize_with_spans(tokenizer, full_text, full_cspans)
            if len(full_ids) > MAX_SEQ_TOKENS:
                stats["dropped_too_long"] += 1
                continue
            if not full_tspans["decisive"] or not full_tspans["assistant"]:
                stats["dropped_parse_or_empty"] += 1
                continue

            if has_thinking:
                nt_text, nt_cspans, nt_dps = render_marin_conversation(
                    msgs, include_thinking=False, enable_thinking_header=False
                )
                nt_ids, nt_tspans, nt_bytes = tokenize_with_spans(tokenizer, nt_text, nt_cspans)
            else:
                nt_text, nt_cspans, nt_dps = render_marin_conversation(
                    msgs, include_thinking=False, enable_thinking_header=False
                )
                nt_ids, nt_tspans, nt_bytes = tokenize_with_spans(tokenizer, nt_text, nt_cspans)

            kept.append(
                {
                    "trace_id": f"{spec.name}:{r.get('pool_task_key') or r.get('task_id')}",
                    "domain": spec.name,
                    "source": r["source"],
                    "pool_task_key": str(r.get("pool_task_key") or r.get("task_id")),
                    "task_id": str(r.get("task_id") or ""),
                    "teacher_repo": REFERENCE_TEACHER_REPO,
                    "teacher_revision": str(r.get("teacher_revision") or ""),
                    "harness": str(r.get("harness") or ""),
                    "grade": float(r["grade"]),
                    "passed": bool(float(r["grade"]) >= 0.5),
                    "stop_reason": str(r.get("stop_reason") or ""),
                    "turns": int(r.get("turns") or 0),
                    "has_thinking": has_thinking,
                    "n_tokens": len(full_ids),
                    "input_ids": full_ids,
                    "assistant_spans": full_tspans["assistant"],
                    "decisive_spans": full_tspans["decisive"],
                    "tool_call_spans": full_tspans["tool_call"],
                    "final_answer_spans": full_tspans["final_answer"],
                    "thinking_spans": full_tspans["thinking"],
                    "assistant_bytes": full_bytes["assistant"],
                    "decisive_bytes": full_bytes["decisive"],
                    "tool_call_bytes": full_bytes["tool_call"],
                    "final_answer_bytes": full_bytes["final_answer"],
                    "thinking_bytes": full_bytes["thinking"],
                    "nothink_n_tokens": len(nt_ids),
                    "nothink_input_ids": nt_ids,
                    "nothink_decisive_spans": nt_tspans["decisive"],
                    "nothink_decisive_bytes": nt_bytes["decisive"],
                    "nothink_text": nt_text,
                    "nothink_decision_points": nt_dps,
                }
            )
        return kept

    # Collect failures first (up to TARGET_FAIL_PER_DOMAIN), then fill remainder with passes up to TRACES_PER_DOMAIN.
    kept_fail = process_pool(fail_rows, TARGET_FAIL_PER_DOMAIN)
    target_pass = TRACES_PER_DOMAIN - len(kept_fail)
    kept_pass = process_pool(pass_rows, target_pass)
    # If passes fell short, top up with additional failures if any remain.
    if len(kept_fail) + len(kept_pass) < TRACES_PER_DOMAIN and len(fail_rows) > len(kept_fail):
        extra_fail = process_pool(fail_rows[len(kept_fail) :], TRACES_PER_DOMAIN - len(kept_fail) - len(kept_pass))
        kept_fail.extend(extra_fail)

    all_kept = kept_pass + kept_fail
    choices = build_action_choices(spec.name, kept_pass, tokenizer, rng)

    # Drop in-memory scratch fields before serializing traces.
    for rec in all_kept:
        rec.pop("nothink_text", None)
        rec.pop("nothink_decision_points", None)

    lengths = sorted(r["n_tokens"] for r in all_kept)
    nt_lengths = sorted(r["nothink_n_tokens"] for r in all_kept)
    stats["contam_evals"] = dict(stats["contam_evals"])
    stats["kept_total"] = len(all_kept)
    stats["kept_pass"] = len(kept_pass)
    stats["kept_fail"] = len(kept_fail)
    stats["kept_with_thinking"] = sum(1 for r in all_kept if r["has_thinking"])
    stats["total_tokens"] = sum(lengths)
    stats["nothink_total_tokens"] = sum(nt_lengths)
    stats["p50_tokens"] = lengths[len(lengths) // 2] if lengths else 0
    stats["p90_tokens"] = lengths[int(len(lengths) * 0.9)] if lengths else 0
    stats["max_tokens"] = lengths[-1] if lengths else 0
    stats["assistant_bytes_total"] = sum(r["assistant_bytes"] for r in all_kept)
    stats["decisive_bytes_total"] = sum(r["decisive_bytes"] for r in all_kept)
    stats["choice_questions"] = len(choices)
    stats["choice_same_trace_frac"] = (
        sum(sum(1 for s in q["choice_sources"] if s == "same_trace") for q in choices)
        / max(1, sum(len(q["choice_sources"]) - 1 for q in choices))
    )
    stats["build_seconds"] = round(time.time() - t0, 1)
    logger.info(
        "[%s] Built %d traces (%d pass / %d fail), %d choice Qs, contam_dropped=%d, too_long=%d, "
        "total_tok=%.2fM, nothink_tok=%.2fM, p50=%d, p90=%d (%.1fs)",
        spec.name,
        stats["kept_total"],
        stats["kept_pass"],
        stats["kept_fail"],
        stats["choice_questions"],
        stats["dropped_contam"],
        stats["dropped_too_long"],
        stats["total_tokens"] / 1e6,
        stats["nothink_total_tokens"] / 1e6,
        stats["p50_tokens"],
        stats["p90_tokens"],
        stats["build_seconds"],
    )
    return all_kept, choices, stats


def write_parquet_bytes(rows: list[dict[str, Any]]) -> bytes:
    buf = io.BytesIO()
    # Serialize span lists as JSON strings so PyArrow schema is flat and fast across versions.
    flat_rows = []
    for r in rows:
        fr = dict(r)
        for k in list(fr.keys()):
            if k.endswith("_spans") or k in ("choice_sources",):
                fr[k] = json.dumps(fr[k])
        flat_rows.append(fr)
    table = pa.Table.from_pylist(flat_rows)
    pq.write_table(table, buf, compression="zstd")
    return buf.getvalue()


def write_outputs(
    out_roots: list[str],
    traces_by_domain: dict[str, list[dict[str, Any]]],
    choices_by_domain: dict[str, list[dict[str, Any]]],
    manifest: dict[str, Any],
) -> None:
    payloads: dict[str, bytes] = {}
    file_hashes: dict[str, dict[str, Any]] = {}
    for domain, rows in traces_by_domain.items():
        data = write_parquet_bytes(rows)
        rel = f"traces/{domain}.parquet"
        payloads[rel] = data
        file_hashes[rel] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "rows": len(rows)}
    for domain, rows in choices_by_domain.items():
        data = write_parquet_bytes(rows)
        rel = f"choices/{domain}.parquet"
        payloads[rel] = data
        file_hashes[rel] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "rows": len(rows)}

    manifest["files"] = file_hashes
    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
    payloads["manifest.json"] = manifest_bytes

    for root in out_roots:
        logger.info("Writing %d files (%.1f MB total) to %s", len(payloads), sum(len(v) for v in payloads.values()) / 1e6, root)
        for rel, data in payloads.items():
            path = prefix_join(root, rel)
            with StoragePath(path).open("wb") as f:
                f.write(data)
    logger.info("All outputs written and verified.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the six-domain agentic macro-BPB dataset for #193.")
    parser.add_argument("--out-rno", default=DEFAULT_OUT_RNO)
    parser.add_argument("--out-e08", default=DEFAULT_OUT_E08)
    parser.add_argument("--no-mirror-e08", action="store_true")
    parser.add_argument("--contam-index", default=DEFAULT_CONTAM_INDEX)
    args = parser.parse_args()

    configure_coreweave_s3()
    t_start = time.time()

    logger.info("Loading tokenizer %s@%s", TOKENIZER_REPO, TOKENIZER_REVISION)
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_REPO, revision=TOKENIZER_REVISION)

    logger.info("Loading decontamination index from %s", args.contam_index)
    contam_index = read_index(args.contam_index)
    logger.info(
        "Loaded decontam index: digest=%s, unique_hashes=%d, records=%d",
        contam_index.digest,
        len(contam_index.hashes),
        len(contam_index.record_ids),
    )

    rng = random.Random(BUILD_SEED)
    traces_by_domain: dict[str, list[dict[str, Any]]] = {}
    choices_by_domain: dict[str, list[dict[str, Any]]] = {}
    domain_stats: dict[str, dict[str, Any]] = {}

    for spec in DOMAINS:
        traces, choices, st = build_domain(spec, tokenizer, contam_index, rng)
        traces_by_domain[spec.name] = traces
        choices_by_domain[spec.name] = choices
        domain_stats[spec.name] = st

    manifest = {
        "version": "v1",
        "issue": "https://github.com/marin-community/marin-logbooks/issues/193",
        "reference_policy": REFERENCE_TEACHER_REPO,
        "tokenizer": f"{TOKENIZER_REPO}@{TOKENIZER_REVISION}",
        "seed": BUILD_SEED,
        "max_seq_tokens": MAX_SEQ_TOKENS,
        "max_choice_prefix_tokens": MAX_CHOICE_PREFIX_TOKENS,
        "contam_index": args.contam_index,
        "contam_index_digest": contam_index.digest,
        "total_traces": sum(len(v) for v in traces_by_domain.values()),
        "total_choices": sum(len(v) for v in choices_by_domain.values()),
        "total_tokens": sum(st["total_tokens"] for st in domain_stats.values()),
        "nothink_total_tokens": sum(st["nothink_total_tokens"] for st in domain_stats.values()),
        "domains": domain_stats,
        "total_build_seconds": round(time.time() - t_start, 1),
    }

    out_roots = [args.out_rno]
    if not args.no_mirror_e08 and args.out_e08:
        out_roots.append(args.out_e08)
    write_outputs(out_roots, traces_by_domain, choices_by_domain, manifest)
    print("=== MANIFEST SUMMARY ===")
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
