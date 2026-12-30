# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build the Phase 2 unified Variant C (contrastive action-choice) benchmark (#193).

Constructs a tokenizer-agnostic + Marin-pretokenized choice bank from #155 Muse Spark
decontaminated success trajectories across 6 agentic domains:
  - 300 primary questions/domain (1,800 total; 150 dev / 150 held_out per domain, split strictly by pool_task_key)
  - Stratified across early / mid / late turn thirds within each domain
  - Up to 16 structured choices per question (1 gold + 15 distractors across 4 explicit difficulty tiers:
    near_miss [same tool, perturbed argument], same_trace [right action at wrong step],
    hard_domain [Jaccard nearest other-trace], easy_domain [random other-trace])
  - Also builds paired truncated-context (<=4,096 token) prefixes for questions with >4,096 prefix tokens
  - Also collects non-decisive intermediate assistant turns when present (for decisive vs all-steps ablation)
  - Stores raw structured messages (prefix_messages, tools, choice_messages, canonical_text, utf8_bytes)
    so Step 2 can score any outside model with its own tokenizer and chat template.

All output shards stay private in-region on S3; only the manifest (counts & SHA-256 hashes) is committed.
"""

from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
import logging
import random
import re
import time
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from transformers import AutoTokenizer

from pathlib import Path
import sys

from experiments.sft_new_mix.scan_sft_stores import ReferenceIndex, read_index

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_dataset import (
    DEFAULT_CONTAM_INDEX as CONTAM_INDEX_S3,
    DOMAINS,
    REFERENCE_TEACHER_REPO,
    TOKENIZER_REPO,
    TOKENIZER_REVISION,
    check_contaminated,
    format_tool_calls_marin,
    jaccard,
    list_matching_shards,
    normalize_messages,
    read_shard_rows,
    render_marin_conversation,
    word_set,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("build_phase2_choices")

SEED = 20261228
DEFAULT_OUT_ROOT = "s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v2"
DEFAULT_MIRROR_ROOT = "s3://marin-us-east-08a/marin/users/<user>/agentic-macro-bpb/v2"

TARGET_QUESTIONS_PER_DOMAIN = 300
MAX_EXTRA_NONDECISIVE_PER_DOMAIN = 60
MAX_CHOICE_PREFIX_TOKENS = 16_384
TRUNC_PREFIX_TOKENS = 4_096
MAX_CHOICE_ACTION_TOKENS = 768
NUM_DISTRACTORS = 15

NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
PATH_RE = re.compile(r"(?:[A-Za-z0-9_.\-]+/)+[A-Za-z0-9_.\-]+")


def _safe_json_loads(raw: Any) -> Any:
    if isinstance(raw, (dict, list)):
        return raw
    if not isinstance(raw, str):
        return None
    try:
        return json.loads(raw)
    except Exception:
        return None


def _canonical_action_payload(msg: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Return canonical UTF-8 payload string (without EOT) and structured assistant message."""
    calls = msg.get("tool_calls") or []
    content = (msg.get("content") or "").strip()
    if calls:
        tc_str = format_tool_calls_marin(calls)
        clean_msg = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": c.get("id") or f"call_{idx}",
                    "type": "function",
                    "function": {
                        "name": c["name"],
                        "arguments": c["arguments"] if isinstance(c["arguments"], str) else json.dumps(c["arguments"]),
                    },
                }
                for idx, c in enumerate(calls)
            ],
        }
        return tc_str, clean_msg
    clean_msg = {"role": "assistant", "content": content, "tool_calls": []}
    return content, clean_msg


def _extract_trace_entities(messages: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    """Extract file paths and numbers seen in user/tool observations for realistic near-miss perturbations."""
    paths: list[str] = []
    nums: list[str] = []
    seen_p: set[str] = set()
    seen_n: set[str] = set()
    for m in messages:
        if m["role"] in ("user", "tool"):
            txt = m.get("content") or ""
            for p in PATH_RE.findall(txt):
                if p not in seen_p and len(p) <= 120:
                    seen_p.add(p)
                    paths.append(p)
            for n in NUM_RE.findall(txt):
                if n not in seen_n and len(n) <= 12:
                    seen_n.add(n)
                    nums.append(n)
            if len(paths) >= 40 and len(nums) >= 40:
                break
    return paths, nums


def make_near_miss_actions(
    gold_msg: dict[str, Any],
    gold_canonical: str,
    same_trace_actions: list[dict[str, Any]],
    domain_actions_by_tool: dict[str, list[dict[str, Any]]],
    trace_paths: list[str],
    trace_nums: list[str],
    rng: random.Random,
    *,
    max_near_misses: int = 4,
) -> list[tuple[str, dict[str, Any]]]:
    """Construct plausible near-miss wrong actions (same tool with perturbed arguments, or perturbed final answer)."""
    out: list[tuple[str, dict[str, Any]]] = []
    seen = {gold_canonical.strip()}

    def _add(canon: str, msg: dict[str, Any]) -> None:
        key = canon.strip()
        if not key or key in seen:
            return
        seen.add(key)
        out.append((canon, msg))

    calls = gold_msg.get("tool_calls") or []
    if calls:
        first_fn = calls[0]["function"]
        tool_name = first_fn["name"]
        gold_args = _safe_json_loads(first_fn["arguments"])

        # Strategy 1: Same tool from another turn of the SAME trajectory (exact same tool, wrong arguments/step).
        same_tool_trace = [
            a for a in same_trace_actions if a["tool_names"] and a["tool_names"][0] == tool_name
        ]
        for cand in same_tool_trace:
            if len(out) >= 2:
                break
            _add(cand["canonical_text"], cand["action_msg"])

        # Strategy 2: Argument perturbation on the gold tool call using values from other turns or observations.
        if isinstance(gold_args, dict) and gold_args and len(out) < max_near_misses:
            # Collect alternative argument dicts for the same tool from same trace and domain pool.
            donor_dicts: list[dict[str, Any]] = []
            for cand in same_tool_trace[:8]:
                c_calls = cand["action_msg"].get("tool_calls") or []
                if c_calls:
                    d = _safe_json_loads(c_calls[0]["function"]["arguments"])
                    if isinstance(d, dict):
                        donor_dicts.append(d)
            for cand in rng.sample(
                domain_actions_by_tool.get(tool_name, []),
                min(12, len(domain_actions_by_tool.get(tool_name, []))),
            ):
                c_calls = cand["action_msg"].get("tool_calls") or []
                if c_calls:
                    d = _safe_json_loads(c_calls[0]["function"]["arguments"])
                    if isinstance(d, dict):
                        donor_dicts.append(d)

            keys = list(gold_args.keys())
            rng.shuffle(keys)
            for k in keys:
                if len(out) >= max_near_misses:
                    break
                cur_val = gold_args[k]
                # Try swapping this single key from a donor call of the same tool.
                swapped = False
                for d in donor_dicts:
                    if k in d and d[k] != cur_val:
                        new_args = copy.deepcopy(gold_args)
                        new_args[k] = d[k]
                        new_calls = copy.deepcopy(calls)
                        new_calls[0]["function"]["arguments"] = json.dumps(new_args, ensure_ascii=False)
                        canon = format_tool_calls_marin(
                            [
                                {
                                    "id": c.get("id", ""),
                                    "name": c["function"]["name"],
                                    "arguments": c["function"]["arguments"],
                                }
                                for c in new_calls
                            ]
                        )
                        _add(canon, {"role": "assistant", "content": "", "tool_calls": new_calls})
                        swapped = True
                        break
                if swapped:
                    continue
                # Fallback: perturb path or number inside a string/int argument using trace observations.
                if isinstance(cur_val, str):
                    p_matches = PATH_RE.findall(cur_val)
                    alt_paths = [p for p in trace_paths if p not in p_matches]
                    if p_matches and alt_paths:
                        new_args = copy.deepcopy(gold_args)
                        new_args[k] = cur_val.replace(p_matches[0], rng.choice(alt_paths), 1)
                        new_calls = copy.deepcopy(calls)
                        new_calls[0]["function"]["arguments"] = json.dumps(new_args, ensure_ascii=False)
                        canon = format_tool_calls_marin(
                            [
                                {
                                    "id": c.get("id", ""),
                                    "name": c["function"]["name"],
                                    "arguments": c["function"]["arguments"],
                                }
                                for c in new_calls
                            ]
                        )
                        _add(canon, {"role": "assistant", "content": "", "tool_calls": new_calls})
                elif isinstance(cur_val, int) and not isinstance(cur_val, bool):
                    new_args = copy.deepcopy(gold_args)
                    delta = rng.choice([-10, -3, -1, 1, 3, 10])
                    new_args[k] = max(0, cur_val + delta)
                    if new_args[k] != cur_val:
                        new_calls = copy.deepcopy(calls)
                        new_calls[0]["function"]["arguments"] = json.dumps(new_args, ensure_ascii=False)
                        canon = format_tool_calls_marin(
                            [
                                {
                                    "id": c.get("id", ""),
                                    "name": c["function"]["name"],
                                    "arguments": c["function"]["arguments"],
                                }
                                for c in new_calls
                            ]
                        )
                        _add(canon, {"role": "assistant", "content": "", "tool_calls": new_calls})
    else:
        # Final answer / text action: perturb numbers or citations using other numbers from the trace.
        txt = gold_canonical
        nums_in_gold = NUM_RE.findall(txt)
        if nums_in_gold:
            alt_nums = [n for n in trace_nums if n not in nums_in_gold]
            for target_n in nums_in_gold[:max_near_misses]:
                if len(out) >= max_near_misses:
                    break
                if alt_nums:
                    repl = rng.choice(alt_nums)
                else:
                    try:
                        val = float(target_n)
                        repl = str(int(val + rng.choice([-2, -1, 1, 2]))) if "." not in target_n else f"{val * 1.1:.2f}"
                    except ValueError:
                        continue
                if repl == target_n:
                    continue
                new_txt = txt.replace(target_n, repl, 1)
                _add(new_txt, {"role": "assistant", "content": new_txt, "tool_calls": []})

    return out[:max_near_misses]


def strip_thinking_from_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return clean structured messages without reasoning/thinking fields."""
    out = []
    for m in messages:
        clean = {
            "role": m["role"],
            "content": (m.get("content") or "").strip(),
        }
        if m.get("tool_calls"):
            clean["tool_calls"] = [
                {
                    "id": c.get("id") or f"call_{idx}",
                    "type": "function",
                    "function": {
                        "name": c["name"],
                        "arguments": c["arguments"] if isinstance(c["arguments"], str) else json.dumps(c["arguments"]),
                    },
                }
                for idx, c in enumerate(m["tool_calls"])
            ]
        if m["role"] == "tool":
            if m.get("name"):
                clean["name"] = m["name"]
            if m.get("tool_call_id"):
                clean["tool_call_id"] = m["tool_call_id"]
        out.append(clean)
    return out


def _render_marin_prefix_str(prefix_messages: list[dict[str, Any]]) -> str:
    norm = [
        {
            "role": m["role"],
            "content": m.get("content", ""),
            "reasoning": "",
            "tool_calls": [
                {
                    "id": c.get("id", ""),
                    "name": c["function"]["name"],
                    "arguments": c["function"]["arguments"],
                }
                for c in (m.get("tool_calls") or [])
            ],
            "name": m.get("name"),
            "tool_call_id": m.get("tool_call_id"),
        }
        for m in prefix_messages
    ]
    rendered, _, _ = render_marin_conversation(norm, include_thinking=False)
    return rendered + "<|start_header_id|>assistant<|end_header_id|>\n"


def truncate_prefix_messages(
    prefix_messages: list[dict[str, Any]],
    tokenizer: Any,
    max_tokens: int,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Keep system + first user message and drop oldest middle turns until Marin-rendered prefix <= max_tokens."""
    ids = tokenizer.encode(_render_marin_prefix_str(prefix_messages), add_special_tokens=False)
    if len(ids) <= max_tokens:
        return prefix_messages, ids

    head_end = 0
    for idx, m in enumerate(prefix_messages):
        if m["role"] == "user":
            head_end = idx + 1
            break
    head = prefix_messages[:head_end]
    tail = list(prefix_messages[head_end:])

    lo, hi = 0, len(tail)
    best_msgs = head
    best_ids: list[int] = []
    while lo <= hi:
        mid = (lo + hi) // 2
        cand_msgs = head + tail[len(tail) - mid :] if mid > 0 else head
        cand_ids = tokenizer.encode(_render_marin_prefix_str(cand_msgs), add_special_tokens=False)
        if len(cand_ids) <= max_tokens:
            best_msgs = cand_msgs
            best_ids = cand_ids
            lo = mid + 1
        else:
            hi = mid - 1

    if not best_ids:
        best_msgs = copy.deepcopy(head)
        if best_msgs:
            longest_idx = max(range(len(best_msgs)), key=lambda i: len(best_msgs[i].get("content", "")))
            txt = best_msgs[longest_idx]["content"]
            keep_chars = max(512, int(len(txt) * (max_tokens / max(len(ids), 1)) * 0.85))
            best_msgs[longest_idx]["content"] = txt[: keep_chars // 2] + "\n...[truncated]...\n" + txt[-keep_chars // 2 :]
        best_ids = tokenizer.encode(_render_marin_prefix_str(best_msgs), add_special_tokens=False)
        if len(best_ids) > max_tokens:
            best_ids = best_ids[-max_tokens:]

    return best_msgs, best_ids


def build_domain_phase2(
    spec: Any,
    tokenizer: Any,
    contam_index: ReferenceIndex,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    t0 = time.time()
    shards = list_matching_shards(spec)
    rng_shards = list(shards)
    rng.shuffle(rng_shards)

    raw_rows: list[dict[str, Any]] = []
    seen_tasks: set[str] = set()
    for i in range(0, len(rng_shards), 8):
        batch = rng_shards[i : i + 8]
        with ThreadPoolExecutor(max_workers=8) as pool:
            batch_results = list(pool.map(lambda p: read_shard_rows(p, spec.expected_sources), batch))
        for rows in batch_results:
            for r in rows:
                if float(r.get("grade", 0.0)) < 0.5:
                    continue
                key = str(r.get("pool_task_key") or r.get("task_id") or "")
                if not key or key in seen_tasks:
                    continue
                seen_tasks.add(key)
                raw_rows.append(r)
        if len(raw_rows) >= 1_000 and len(spec.expected_sources) == 1:
            break

    # Deterministic shuffle before filtering/decontamination.
    raw_rows.sort(key=lambda r: str(r.get("pool_task_key") or r.get("task_id")))
    rng.shuffle(raw_rows)

    passed_records: list[dict[str, Any]] = []
    dropped_contam = 0
    dropped_short = 0
    dropped_parse = 0
    contam_evals: collections.Counter[str] = collections.Counter()

    # Keep up to 500 clean passed traces per domain (to give a rich donor distractor pool).
    max_pool_traces = 500
    for r in raw_rows:
        if len(passed_records) >= max_pool_traces:
            break
        try:
            raw_msgs = json.loads(r["transcript"])
        except (ValueError, TypeError):
            dropped_parse += 1
            continue
        if not isinstance(raw_msgs, list):
            dropped_parse += 1
            continue
        messages = normalize_messages(raw_msgs)
        tools: list[dict[str, Any]] = []
        if not messages:
            dropped_parse += 1
            continue
        first_user = next((m["content"] for m in messages if m["role"] == "user" and m["content"].strip()), "")
        if spec.min_prompt_chars > 0 and len(first_user) < spec.min_prompt_chars:
            dropped_short += 1
            continue
        is_contam, eval_name, _ = check_contaminated(first_user, contam_index)
        if is_contam:
            dropped_contam += 1
            if eval_name:
                contam_evals[eval_name] += 1
            continue

        clean_msgs = strip_thinking_from_messages(messages)
        asst_indices = [idx for idx, m in enumerate(messages) if m["role"] == "assistant"]
        if not asst_indices:
            dropped_parse += 1
            continue
        last_asst_idx = asst_indices[-1]
        trace_paths, trace_nums = _extract_trace_entities(messages)

        decision_points: list[dict[str, Any]] = []
        for rank_in_asst, msg_idx in enumerate(asst_indices):
            msg = messages[msg_idx]
            canon_text, action_msg = _canonical_action_payload(msg)
            if not canon_text.strip():
                continue
            has_calls = bool(msg.get("tool_calls"))
            if has_calls:
                kind = "tool_call"
                is_decisive = True
            elif msg_idx == last_asst_idx:
                kind = "final_answer"
                is_decisive = True
            else:
                kind = "intermediate_text"
                is_decisive = False

            # Marin action token IDs (include <|eot_id|> to match v1 exact boundary).
            act_ids = tokenizer.encode(canon_text + "<|eot_id|>", add_special_tokens=False)
            if not (2 <= len(act_ids) <= MAX_CHOICE_ACTION_TOKENS):
                continue

            turn_frac = rank_in_asst / max(len(asst_indices) - 1, 1)
            turn_third = "early" if turn_frac < 1 / 3 else ("mid" if turn_frac < 2 / 3 else "late")
            decision_points.append(
                {
                    "msg_idx": msg_idx,
                    "asst_rank": rank_in_asst,
                    "n_asst_turns": len(asst_indices),
                    "turn_frac": round(turn_frac, 4),
                    "turn_third": turn_third,
                    "kind": kind,
                    "is_decisive": is_decisive,
                    "canonical_text": canon_text,
                    "action_msg": action_msg,
                    "action_ids": act_ids,
                    "action_bytes": len(canon_text.encode("utf-8")),
                    "tool_names": tuple(c["name"] for c in (msg.get("tool_calls") or [])),
                    "words": word_set(canon_text),
                }
            )

        if not any(dp["is_decisive"] for dp in decision_points):
            dropped_parse += 1
            continue

        passed_records.append(
            {
                "pool_task_key": str(r.get("pool_task_key") or r.get("task_id")),
                "source": r["source"],
                "harness": r.get("harness") or "",
                "clean_messages": clean_msgs,
                "tools": tools,
                "decision_points": decision_points,
                "trace_paths": trace_paths,
                "trace_nums": trace_nums,
            }
        )

    # Strict 50/50 dev / held_out split by pool_task_key BEFORE question sampling!
    n_recs = len(passed_records)
    split_order = list(range(n_recs))
    rng.shuffle(split_order)
    half = n_recs // 2
    rec_split: dict[int, str] = {}
    for pos, ridx in enumerate(split_order):
        rec_split[ridx] = "dev" if pos < half else "held_out"

    # Build domain-wide candidate action pool (separated by dev/held_out OR shared? Donor distractors are
    # just wrong actions from the same domain, never leaking labels; keeping donor pool within the same split
    # guarantees 100% strict zero-overlap even on distractor text!).
    domain_actions_by_split: dict[str, list[dict[str, Any]]] = {"dev": [], "held_out": []}
    domain_by_tool_split: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    by_rec: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    for ridx, rec in enumerate(passed_records):
        sp = rec_split[ridx]
        for dp in rec["decision_points"]:
            if not dp["is_decisive"]:
                continue
            item = {"rec_idx": ridx, **dp}
            by_rec[ridx].append(item)
            domain_actions_by_split[sp].append(item)
            if dp["tool_names"]:
                domain_by_tool_split[(sp, dp["tool_names"][0])].append(item)

    def _assemble_question(
        ridx: int,
        dp: dict[str, Any],
        *,
        is_primary: bool,
    ) -> dict[str, Any] | None:
        rec = passed_records[ridx]
        sp = rec_split[ridx]
        prefix_raw = rec["clean_messages"][: dp["msg_idx"]]
        if not prefix_raw:
            return None
        prefix_msgs, prefix_ids = truncate_prefix_messages(
            prefix_raw, tokenizer, MAX_CHOICE_PREFIX_TOKENS
        )
        if len(prefix_ids) < 16:
            return None

        # Also prepare a truncated <=4,096-token prefix if full prefix > 4,096 tokens.
        has_trunc = len(prefix_ids) > TRUNC_PREFIX_TOKENS
        if has_trunc:
            trunc_msgs, trunc_ids = truncate_prefix_messages(
                prefix_raw, tokenizer, TRUNC_PREFIX_TOKENS
            )
        else:
            trunc_msgs, trunc_ids = [], []

        gold_canon = dp["canonical_text"]
        gold_words = dp["words"]
        gold_tools = set(dp["tool_names"])
        seen_keys = {gold_canon.strip()}

        # Build 15 distractors across 4 tiers.
        # Each tuple: (canonical_text, action_msg, action_ids, utf8_bytes, tier, tier_rank)
        distractors: list[tuple[str, dict[str, Any], list[int], int, str, int]] = []

        def _try_add(canon: str, msg: dict[str, Any], ids: list[int] | None, tier: str, trank: int) -> bool:
            key = canon.strip()
            if not key or key in seen_keys:
                return False
            act_ids = ids if ids is not None else tokenizer.encode(canon + "<|eot_id|>", add_special_tokens=False)
            if not (2 <= len(act_ids) <= MAX_CHOICE_ACTION_TOKENS):
                return False
            seen_keys.add(key)
            distractors.append((canon, msg, act_ids, len(canon.encode("utf-8")), tier, trank))
            return True

        same_trace_cands = [a for a in by_rec[ridx] if a["msg_idx"] != dp["msg_idx"]]
        same_trace_cands.sort(key=lambda a: (jaccard(gold_words, a["words"]), len(a["action_ids"])), reverse=True)

        # Tier 1: near_miss (up to 4)
        nm_list = make_near_miss_actions(
            dp["action_msg"],
            gold_canon,
            same_trace_cands,
            {k[1]: v for k, v in domain_by_tool_split.items() if k[0] == sp},
            rec["trace_paths"],
            rec["trace_nums"],
            rng,
            max_near_misses=4,
        )
        nm_rank = 0
        for canon, msg in nm_list:
            if _try_add(canon, msg, None, "near_miss", nm_rank):
                nm_rank += 1

        # Tier 2: same_trace (up to 4)
        st_rank = 0
        for cand in same_trace_cands:
            if st_rank >= 4:
                break
            if _try_add(cand["canonical_text"], cand["action_msg"], cand["action_ids"], "same_trace", st_rank):
                st_rank += 1

        # Tier 3: hard_domain (up to 4, highest Jaccard + same tool preferred from same split)
        other_pool = [
            a
            for a in domain_actions_by_split[sp]
            if a["rec_idx"] != ridx and a["kind"] == dp["kind"] and a["canonical_text"].strip() not in seen_keys
        ]
        sample_hard = rng.sample(other_pool, min(400, len(other_pool)))
        sample_hard.sort(
            key=lambda a: (
                1 if (gold_tools and (gold_tools & set(a["tool_names"]))) else 0,
                jaccard(gold_words, a["words"]),
            ),
            reverse=True,
        )
        hd_rank = 0
        for cand in sample_hard:
            if hd_rank >= 4:
                break
            if _try_add(cand["canonical_text"], cand["action_msg"], cand["action_ids"], "hard_domain", hd_rank):
                hd_rank += 1

        # Tier 4: easy_domain (fill up to NUM_DISTRACTORS = 15 with uniform random other-trace actions)
        easy_pool = [
            a
            for a in domain_actions_by_split[sp]
            if a["rec_idx"] != ridx and a["canonical_text"].strip() not in seen_keys
        ]
        rng.shuffle(easy_pool)
        # Prefer low-overlap actions first for true easy end of the graded scale.
        sample_easy = easy_pool[:200]
        sample_easy.sort(key=lambda a: jaccard(gold_words, a["words"]))
        ez_rank = 0
        for cand in sample_easy:
            if len(distractors) >= NUM_DISTRACTORS:
                break
            if _try_add(cand["canonical_text"], cand["action_msg"], cand["action_ids"], "easy_domain", ez_rank):
                ez_rank += 1

        if len(distractors) < 10:
            return None

        # Assemble gold + distractors and shuffle deterministically (record original gold + shuffled index).
        all_items = [
            (gold_canon, dp["action_msg"], dp["action_ids"], dp["action_bytes"], "gold", 0),
            *distractors[:NUM_DISTRACTORS],
        ]
        perm = list(range(len(all_items)))
        rng.shuffle(perm)
        gold_idx = perm.index(0)
        shuffled = [all_items[p] for p in perm]

        return {
            "question_id": f"{spec.name}:{rec['pool_task_key']}:m{dp['msg_idx']}",
            "domain": spec.name,
            "split": sp,
            "pool_task_key": rec["pool_task_key"],
            "source": rec["source"],
            "is_primary": is_primary,
            "is_decisive": dp["is_decisive"],
            "kind": dp["kind"],
            "turn_idx": dp["msg_idx"],
            "turn_frac": dp["turn_frac"],
            "turn_third": dp["turn_third"],
            "n_asst_turns": dp["n_asst_turns"],
            "prefix_messages_json": json.dumps(prefix_msgs, ensure_ascii=False),
            "tools_json": json.dumps(rec["tools"], ensure_ascii=False),
            "prefix_ids": prefix_ids,
            "prefix_tokens": len(prefix_ids),
            "has_trunc_prefix": has_trunc,
            "trunc_prefix_messages_json": json.dumps(trunc_msgs, ensure_ascii=False) if has_trunc else "",
            "trunc_prefix_ids": trunc_ids,
            "choice_canonical_texts": [c[0] for c in shuffled],
            "choice_messages_json": json.dumps([c[1] for c in shuffled], ensure_ascii=False),
            "choice_ids": [c[2] for c in shuffled],
            "choice_bytes": [c[3] for c in shuffled],
            "choice_tiers": [c[4] for c in shuffled],
            "choice_tier_ranks": [c[5] for c in shuffled],
            "gold_index": gold_idx,
            "num_choices": len(shuffled),
        }

    # Sample balanced primary questions: TARGET_QUESTIONS_PER_DOMAIN / 2 per split (150 dev, 150 held_out),
    # stratified evenly across early / mid / late turn thirds!
    questions: list[dict[str, Any]] = []
    target_per_split = TARGET_QUESTIONS_PER_DOMAIN // 2
    for sp in ("dev", "held_out"):
        sp_recs = [ridx for ridx in split_order if rec_split[ridx] == sp]
        sp_questions: list[dict[str, Any]] = []
        used_dps: set[tuple[int, int]] = set()
        third_cycle = ("early", "mid", "late")
        # Pass 1: 1 primary decisive question per trace, cycling preferred turn third.
        for ridx in sp_recs:
            if len(sp_questions) >= target_per_split:
                break
            dec_dps = [dp for dp in passed_records[ridx]["decision_points"] if dp["is_decisive"]]
            tool_dps = [dp for dp in dec_dps if dp["kind"] == "tool_call"]
            pool = tool_dps if tool_dps else dec_dps
            want_third = third_cycle[len(sp_questions) % 3]
            pref = [dp for dp in pool if dp["turn_third"] == want_third]
            chosen_pool = pref if pref else pool
            rng.shuffle(chosen_pool)
            for dp in chosen_pool:
                q = _assemble_question(ridx, dp, is_primary=True)
                if q is not None:
                    sp_questions.append(q)
                    used_dps.add((ridx, dp["msg_idx"]))
                    break

        # Pass 2 (only when fewer distinct traces than target, e.g. terminal with 87 traces/split):
        # sample a well-separated second turn from multi-turn traces within the SAME split.
        if len(sp_questions) < target_per_split:
            for ridx in sp_recs:
                if len(sp_questions) >= target_per_split:
                    break
                dec_dps = [
                    dp
                    for dp in passed_records[ridx]["decision_points"]
                    if dp["is_decisive"] and (ridx, dp["msg_idx"]) not in used_dps
                ]
                if not dec_dps:
                    continue
                want_third = third_cycle[len(sp_questions) % 3]
                pref = [dp for dp in dec_dps if dp["turn_third"] == want_third]
                chosen_pool = pref if pref else dec_dps
                rng.shuffle(chosen_pool)
                for dp in chosen_pool:
                    q = _assemble_question(ridx, dp, is_primary=False)
                    if q is not None:
                        sp_questions.append(q)
                        used_dps.add((ridx, dp["msg_idx"]))
                        break

        # Pass 3: collect up to MAX_EXTRA_NONDECISIVE_PER_DOMAIN // 2 intermediate non-decisive turns for ablation.
        nd_added = 0
        for ridx in sp_recs:
            if nd_added >= MAX_EXTRA_NONDECISIVE_PER_DOMAIN // 2:
                break
            nd_dps = [dp for dp in passed_records[ridx]["decision_points"] if not dp["is_decisive"]]
            if not nd_dps:
                continue
            dp = rng.choice(nd_dps)
            q = _assemble_question(ridx, dp, is_primary=False)
            if q is not None:
                sp_questions.append(q)
                nd_added += 1

        questions.extend(sp_questions)

    tier_counts = collections.Counter(t for q in questions for t in q["choice_tiers"] if t != "gold")
    split_counts = collections.Counter(q["split"] for q in questions if q["is_decisive"])
    third_counts = collections.Counter(q["turn_third"] for q in questions if q["is_decisive"])
    nondec_count = sum(1 for q in questions if not q["is_decisive"])
    trunc_count = sum(1 for q in questions if q["has_trunc_prefix"])

    stats = {
        "domain": spec.name,
        "passed_traces_pool": n_recs,
        "dropped_contam": dropped_contam,
        "contam_evals": dict(contam_evals),
        "dropped_short": dropped_short,
        "dropped_parse": dropped_parse,
        "decisive_questions": sum(split_counts.values()),
        "split_counts_decisive": dict(split_counts),
        "turn_third_counts_decisive": dict(third_counts),
        "nondecisive_questions": nondec_count,
        "trunc_paired_questions": trunc_count,
        "mean_choices": round(sum(q["num_choices"] for q in questions) / max(len(questions), 1), 2),
        "mean_prefix_tokens": round(sum(q["prefix_tokens"] for q in questions) / max(len(questions), 1), 1),
        "distractor_tier_counts": dict(tier_counts),
        "build_seconds": round(time.time() - t0, 1),
    }
    logger.info("[%s] Built %d questions (%s)", spec.name, len(questions), stats)
    return questions, stats


def write_parquet_s3(rows: list[dict[str, Any]], path: str) -> dict[str, Any]:
    table = pa.Table.from_pylist(rows)
    buf = pa.BufferOutputStream()
    pq.write_table(table, buf, compression="zstd")
    raw = buf.getvalue().to_pybytes()
    StoragePath(path).write_bytes(raw)
    return {
        "rows": len(rows),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Phase 2 Variant C choice bank (#193).")
    parser.add_argument("--out-root", default=DEFAULT_OUT_ROOT)
    parser.add_argument("--mirror-root", default=DEFAULT_MIRROR_ROOT)
    parser.add_argument("--contam-index", default=CONTAM_INDEX_S3)
    args = parser.parse_args()

    configure_coreweave_s3()
    t_all = time.time()
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_REPO, revision=TOKENIZER_REVISION, trust_remote_code=False)
    contam_index = read_index(args.contam_index)

    manifest: dict[str, Any] = {
        "version": "v2_phase2_choices",
        "issue": "https://github.com/marin-community/marin-logbooks/issues/193",
        "seed": SEED,
        "reference_policy": REFERENCE_TEACHER_REPO,
        "tokenizer": f"{TOKENIZER_REPO}@{TOKENIZER_REVISION}",
        "contam_index": args.contam_index,
        "contam_index_digest": contam_index.digest,
        "max_choice_prefix_tokens": MAX_CHOICE_PREFIX_TOKENS,
        "trunc_prefix_tokens": TRUNC_PREFIX_TOKENS,
        "num_distractors_target": NUM_DISTRACTORS,
        "domains": {},
        "files": {},
    }

    for idx, spec in enumerate(DOMAINS):
        dom_rng = random.Random(SEED + 1009 * (idx + 1))
        questions, stats = build_domain_phase2(spec, tokenizer, contam_index, dom_rng)
        rel = f"choices/{spec.name}.parquet"
        meta = write_parquet_s3(questions, prefix_join(args.out_root, rel))
        if args.mirror_root:
            write_parquet_s3(questions, prefix_join(args.mirror_root, rel))
        manifest["domains"][spec.name] = stats
        manifest["files"][rel] = meta

    manifest["total_build_seconds"] = round(time.time() - t_all, 1)
    manifest["total_questions"] = sum(f["rows"] for f in manifest["files"].values())

    raw_m = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    StoragePath(prefix_join(args.out_root, "manifest.json")).write_bytes(raw_m)
    if args.mirror_root:
        StoragePath(prefix_join(args.mirror_root, "manifest.json")).write_bytes(raw_m)
    print("=== PHASE 2 CHOICE BANK MANIFEST ===")
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
