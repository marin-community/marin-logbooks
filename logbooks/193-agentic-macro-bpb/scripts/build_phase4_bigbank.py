# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build the Phase 4 (~4x bigger) off-policy choice bank (`v4_bigbank`, #193 Fix 2c).

Constructs ~3,200 mid+late decisive K=6 hard_only questions across the 5 real-env domains
(640/domain: swe_repair, terminal, browsing_search, math_code, long_context_retrieval) from
all available passed #155 Muse-Spark-Open rollouts, 13-gram decontaminated against
marin-2026-12-10. Pre-tokenized with marin-tokenizer-tools for direct Marin scoring.
"""

from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import json
import logging
from pathlib import Path
import random
import sys
import time
from typing import Any

from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from transformers import AutoTokenizer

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
    jaccard,
    list_matching_shards,
    normalize_messages,
    read_shard_rows,
    word_set,
)
from build_phase2_choices import (
    MAX_CHOICE_ACTION_TOKENS,
    MAX_CHOICE_PREFIX_TOKENS,
    _canonical_action_payload,
    _extract_trace_entities,
    make_near_miss_actions,
    strip_thinking_from_messages,
    truncate_prefix_messages,
    write_parquet_s3,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("amb193.build_phase4_bigbank")

SEED = 20261229
FIVE_REAL_DOMAINS = (
    "swe_repair",
    "terminal",
    "browsing_search",
    "math_code",
    "long_context_retrieval",
)
DEFAULT_OUT_ROOT = "s3://marin-rno2a/marin/users/benfeuer/agentic-macro-bpb/v4/bigbank"
DEFAULT_MIRROR_ROOT = "s3://marin-us-east-08a/marin/users/benfeuer/agentic-macro-bpb/v4/bigbank"
TARGET_PER_DOMAIN = 640
NUM_DISTRACTORS = 5  # K = 6 hard_only
MAX_RAW_PASSED_PER_DOMAIN = 4_000
MAX_POOL_TRACES_PER_DOMAIN = 2_500


def build_domain_bigbank(
    spec: Any,
    tokenizer: Any,
    contam_index: ReferenceIndex,
    rng: random.Random,
    *,
    target_questions: int = TARGET_PER_DOMAIN,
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
        if len(raw_rows) >= MAX_RAW_PASSED_PER_DOMAIN:
            break

    raw_rows.sort(key=lambda r: str(r.get("pool_task_key") or r.get("task_id")))
    rng.shuffle(raw_rows)

    passed_records: list[dict[str, Any]] = []
    dropped_contam = 0
    dropped_short = 0
    dropped_parse = 0
    contam_evals: collections.Counter[str] = collections.Counter()

    for r in raw_rows:
        if len(passed_records) >= MAX_POOL_TRACES_PER_DOMAIN:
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
                continue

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

        if not any(dp["turn_third"] in ("mid", "late") for dp in decision_points):
            dropped_parse += 1
            continue

        passed_records.append(
            {
                "pool_task_key": str(r.get("pool_task_key") or r.get("task_id")),
                "source": r["source"],
                "clean_messages": clean_msgs,
                "decision_points": decision_points,
                "trace_paths": trace_paths,
                "trace_nums": trace_nums,
            }
        )

    # Build domain donor action pool
    domain_actions: list[dict[str, Any]] = []
    domain_by_tool: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    by_rec: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    for ridx, rec in enumerate(passed_records):
        for dp in rec["decision_points"]:
            item = {"rec_idx": ridx, **dp}
            by_rec[ridx].append(item)
            domain_actions.append(item)
            if dp["tool_names"]:
                domain_by_tool[dp["tool_names"][0]].append(item)

    def _assemble_question(ridx: int, dp: dict[str, Any], pass_num: int) -> dict[str, Any] | None:
        rec = passed_records[ridx]
        prefix_raw = rec["clean_messages"][: dp["msg_idx"]]
        if not prefix_raw:
            return None
        prefix_msgs, prefix_ids = truncate_prefix_messages(prefix_raw, tokenizer, MAX_CHOICE_PREFIX_TOKENS)
        if len(prefix_ids) < 16:
            return None

        gold_canon = dp["canonical_text"]
        gold_words = dp["words"]
        gold_tools = set(dp["tool_names"])
        seen_keys = {gold_canon.strip()}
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

        # Hard-only K=6 recipe: up to 3 near_miss, up to 2 same_trace, then hard_domain fill to 5 distractors
        nm_list = make_near_miss_actions(
            dp["action_msg"],
            gold_canon,
            same_trace_cands,
            domain_by_tool,
            rec["trace_paths"],
            rec["trace_nums"],
            rng,
            max_near_misses=3,
        )
        nm_rank = 0
        for canon, msg in nm_list:
            if len(distractors) >= NUM_DISTRACTORS:
                break
            if _try_add(canon, msg, None, "near_miss", nm_rank):
                nm_rank += 1

        st_rank = 0
        for cand in same_trace_cands:
            if st_rank >= 2 or len(distractors) >= NUM_DISTRACTORS:
                break
            if _try_add(cand["canonical_text"], cand["action_msg"], cand["action_ids"], "same_trace", st_rank):
                st_rank += 1

        if len(distractors) < NUM_DISTRACTORS:
            other_pool = [
                a
                for a in domain_actions
                if a["rec_idx"] != ridx and a["kind"] == dp["kind"] and a["canonical_text"].strip() not in seen_keys
            ]
            if len(other_pool) < 20:
                other_pool = [
                    a for a in domain_actions if a["rec_idx"] != ridx and a["canonical_text"].strip() not in seen_keys
                ]
            sample_hard = rng.sample(other_pool, min(300, len(other_pool)))
            sample_hard.sort(
                key=lambda a: (
                    1 if (gold_tools and (gold_tools & set(a["tool_names"]))) else 0,
                    jaccard(gold_words, a["words"]),
                ),
                reverse=True,
            )
            hd_rank = 0
            for cand in sample_hard:
                if len(distractors) >= NUM_DISTRACTORS:
                    break
                if _try_add(cand["canonical_text"], cand["action_msg"], cand["action_ids"], "hard_domain", hd_rank):
                    hd_rank += 1

        if len(distractors) < NUM_DISTRACTORS:
            return None

        all_items = [
            (gold_canon, dp["action_msg"], dp["action_ids"], dp["action_bytes"], "gold", 0),
            *distractors[:NUM_DISTRACTORS],
        ]
        perm = list(range(len(all_items)))
        rng.shuffle(perm)
        gold_idx = perm.index(0)
        shuffled = [all_items[p] for p in perm]

        return {
            "question_id": f"bigbank:{spec.name}:{rec['pool_task_key']}:m{dp['msg_idx']}",
            "bank": "v4_bigbank",
            "domain": spec.name,
            "pool_task_key": rec["pool_task_key"],
            "source": rec["source"],
            "pass_num": pass_num,
            "is_decisive": True,
            "kind": dp["kind"],
            "turn_idx": dp["msg_idx"],
            "turn_frac": dp["turn_frac"],
            "turn_third": dp["turn_third"],
            "n_asst_turns": dp["n_asst_turns"],
            "prefix_ids": prefix_ids,
            "prefix_tokens": len(prefix_ids),
            "choice_ids": [c[2] for c in shuffled],
            "choice_bytes": [c[3] for c in shuffled],
            "choice_tiers": [c[4] for c in shuffled],
            "choice_tier_ranks": [c[5] for c in shuffled],
            "gold_index": gold_idx,
            "num_choices": len(shuffled),
        }

    # Multi-pass sampling across mid+late turns: 1 question/trace first, then additional separated turns if needed
    questions: list[dict[str, Any]] = []
    used_dps: set[tuple[int, int]] = set()
    rec_order = list(range(len(passed_records)))
    rng.shuffle(rec_order)
    third_cycle = ("mid", "late")

    for pass_num in range(1, 7):
        if len(questions) >= target_questions:
            break
        added_this_pass = 0
        for ridx in rec_order:
            if len(questions) >= target_questions:
                break
            dps = [
                dp
                for dp in passed_records[ridx]["decision_points"]
                if dp["turn_third"] in ("mid", "late") and (ridx, dp["msg_idx"]) not in used_dps
            ]
            if not dps:
                continue
            want_third = third_cycle[len(questions) % 2]
            pref = [dp for dp in dps if dp["turn_third"] == want_third]
            chosen = pref if pref else dps
            rng.shuffle(chosen)
            for dp in chosen:
                q = _assemble_question(ridx, dp, pass_num=pass_num)
                if q is not None:
                    questions.append(q)
                    used_dps.add((ridx, dp["msg_idx"]))
                    added_this_pass += 1
                    break
        if added_this_pass == 0:
            break

    tier_counts = collections.Counter(t for q in questions for t in q["choice_tiers"] if t != "gold")
    third_counts = collections.Counter(q["turn_third"] for q in questions)
    unique_tasks = len({q["pool_task_key"] for q in questions})
    stats = {
        "domain": spec.name,
        "raw_passed_seen": len(raw_rows),
        "clean_passed_traces": len(passed_records),
        "dropped_contam": dropped_contam,
        "contam_evals": dict(contam_evals),
        "dropped_short": dropped_short,
        "dropped_parse": dropped_parse,
        "questions_built": len(questions),
        "unique_tasks_in_questions": unique_tasks,
        "turn_third_counts": dict(third_counts),
        "distractor_tier_counts": dict(tier_counts),
        "mean_prefix_tokens": round(sum(q["prefix_tokens"] for q in questions) / max(len(questions), 1), 1),
        "build_seconds": round(time.time() - t0, 1),
    }
    logger.info("[%s] Built %d bigbank questions (%s)", spec.name, len(questions), stats)
    return questions, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Phase 4 bigger bank v4_bigbank (#193 Fix 2c).")
    parser.add_argument("--out-root", default=DEFAULT_OUT_ROOT)
    parser.add_argument("--mirror-root", default=DEFAULT_MIRROR_ROOT)
    parser.add_argument("--contam-index", default=CONTAM_INDEX_S3)
    parser.add_argument("--target-per-domain", type=int, default=TARGET_PER_DOMAIN)
    args = parser.parse_args()

    configure_coreweave_s3()
    t_all = time.time()
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_REPO, revision=TOKENIZER_REVISION, trust_remote_code=False)
    contam_index = read_index(args.contam_index)

    manifest: dict[str, Any] = {
        "version": "v4_bigbank_k6_midlate_5dom",
        "issue": "https://github.com/marin-community/marin-logbooks/issues/193",
        "seed": SEED,
        "reference_policy": REFERENCE_TEACHER_REPO,
        "tokenizer": f"{TOKENIZER_REPO}@{TOKENIZER_REVISION}",
        "contam_index": args.contam_index,
        "contam_index_digest": contam_index.digest,
        "target_per_domain": args.target_per_domain,
        "k": NUM_DISTRACTORS + 1,
        "domains": {},
        "files": {},
    }

    five_specs = [s for s in DOMAINS if s.name in FIVE_REAL_DOMAINS]
    for idx, spec in enumerate(five_specs):
        dom_rng = random.Random(SEED + 2027 * (idx + 1))
        questions, stats = build_domain_bigbank(
            spec, tokenizer, contam_index, dom_rng, target_questions=args.target_per_domain
        )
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
    print("=== PHASE 4 BIGBANK MANIFEST ===")
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
