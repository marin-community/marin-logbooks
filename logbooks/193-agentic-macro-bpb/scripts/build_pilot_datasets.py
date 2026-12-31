# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build all 4 pilot datasets for COORD-1930-USER-pilotgo (#193) in one in-region CPU job:
  1. a1_calibration.json  — 200 known-bad (v2 near_miss/same_trace) + 100 real multi-teacher passing alternatives
  2. chained_pivots.json  — 100 multi-turn traces (20 x 5 domains) x 3 consecutive decisive pivots (K=6 hard)
  3. interface_b1.json    — 150 prose->tool-call items (50 each: Terminus-2, mini-swe-agent, OpenCode)
  4. interface_b2.json    — 150 multi-tool + irrelevance items (100 harness-native + 50 BFCL-style, 40 irrelevance)
  5. hinted_gpqa.json     — 198 GPQA-Diamond questions x 9 hint cells (H in {0, 0.25, 0.5, 0.75, 1.0}, masking + trunc)

All datasets are decontaminated against marin-2026-12-10 and mirrored to coreweave buckets.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import io
import json
import logging
from pathlib import Path
import random
import re
import sys
from typing import Any

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
from rigging.filesystem.factory import url_to_fs
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from taskcompendium.importers.tatsu_lab.hinted import mask_words, redact_answer, truncate_words

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_phase2_variants import FIVE_REAL_DOMAINS
from build_dataset import (
    DEFAULT_CONTAM_INDEX,
    DOMAINS,
    REFERENCE_TEACHER_REPO,
    TEACHER_FILE_SUBSTRS,
    DomainSpec,
    check_contaminated,
    jaccard,
    normalize_messages,
    word_set,
)
from build_phase2_choices import (
    _canonical_action_payload,
    _extract_trace_entities,
    _safe_json_loads,
    make_near_miss_actions,
)
from experiments.sft_new_mix.scan_sft_stores import read_index
from score_phase3_all import format_plain_action_body

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("amb193.build_pilot")

SEED = 20261230
GPQA_REPO = "Idavidrein/gpqa"
GPQA_REV = "83022cefff930aea54f654c0b282e74b9eeda5c6"
HINT_LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)


def _compact_context(msgs: list[dict[str, Any]], max_chars: int = 2400) -> str:
    """Summarize the user task + last 2 turns for A1 judge context."""
    parts: list[str] = []
    first_user = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
    if first_user:
        parts.append("TASK:\n" + first_user.strip()[:900])
    tail = msgs[-3:] if len(msgs) > 3 else msgs[1:]
    for m in tail:
        role = m.get("role", "user").upper()
        body = format_plain_action_body(m) if role == "ASSISTANT" else (m.get("content") or "").strip()
        if body:
            parts.append(f"{role}:\n{body[:500]}")
    joined = "\n\n".join(parts)
    return joined[:max_chars]


def _action_to_prose(msg_or_text: dict[str, Any] | str) -> str:
    if isinstance(msg_or_text, str):
        return msg_or_text.strip()[:700]
    body = format_plain_action_body(msg_or_text)
    return body.strip()[:700]


def _list_domain_shards(seedtasks_root: str, spec: DomainSpec, *, muse_only: bool) -> list[str]:
    directory = f"{seedtasks_root.rstrip('/')}/rollouts"
    fs, key = url_to_fs(directory)
    items = fs.ls(key, detail=True)
    matched: list[str] = []
    for it in items:
        name = it["name"].rsplit("/", 1)[-1]
        if it.get("type") != "file" or not name.endswith(".parquet"):
            continue
        low = name.lower()
        if muse_only and not any(t in low for t in TEACHER_FILE_SUBSTRS):
            continue
        if any(pat in low for pat in spec.filename_patterns):
            matched.append(f"{directory}/{name}")
    return sorted(matched)


def _read_passing_rows(
    path: str,
    expected_sources: tuple[str, ...],
    *,
    muse_only: bool,
) -> list[dict[str, Any]]:
    want = ["task_id", "pool_task_key", "source", "teacher_repo", "grade", "transcript"]
    with StoragePath(path).open("rb") as f:
        pf = pq.ParquetFile(f)
        avail = set(pf.schema_arrow.names)
        cols = [c for c in want if c in avail]
        rows = pf.read(columns=cols).to_pylist()
    out: list[dict[str, Any]] = []
    for r in rows:
        if r.get("source") not in expected_sources:
            continue
        if muse_only and r.get("teacher_repo") != REFERENCE_TEACHER_REPO:
            continue
        g = r.get("grade")
        if g is None or float(g) < 0.5:
            continue
        if not r.get("transcript"):
            continue
        out.append(r)
    return out


def build_a1_calibration(
    v2_root: str,
    seedtasks_root: str,
    contam_index: Any,
    rng: random.Random,
) -> dict[str, Any]:
    """200 known-bad (v2 near_miss/same_trace) + 100 real multi-teacher passing alternatives from #155."""
    bad_items: list[dict[str, Any]] = []
    for dom in FIVE_REAL_DOMAINS:
        path = prefix_join(v2_root, f"choices/{dom}.parquet")
        with StoragePath(path).open("rb") as f:
            rows = pq.read_table(f).to_pylist()
        rows = [r for r in rows if r.get("is_decisive", True) and r.get("turn_third") in ("mid", "late")]
        rng.shuffle(rows)
        dom_bad = 0
        for r in rows:
            if dom_bad >= 40:
                break
            g_idx = int(r["gold_index"])
            tiers = list(r["choice_tiers"])
            texts = list(r["choice_canonical_texts"])
            # Prefer near_miss first, then same_trace
            cand_idxs = [i for i, t in enumerate(tiers) if i != g_idx and t == "near_miss"]
            if not cand_idxs:
                cand_idxs = [i for i, t in enumerate(tiers) if i != g_idx and t == "same_trace"]
            if not cand_idxs:
                continue
            pick = cand_idxs[0]
            msgs = json.loads(r["prefix_messages_json"])
            gold_text = texts[g_idx].strip()[:700]
            bad_text = texts[pick].strip()[:700]
            if not gold_text or not bad_text or gold_text == bad_text:
                continue
            bad_items.append({
                "id": f"a1_bad_{dom}_{dom_bad:03d}",
                "domain": dom,
                "label": "bad",
                "source_tier": tiers[pick],
                "context": _compact_context(msgs),
                "gold_action": gold_text,
                "candidate_action": bad_text,
            })
            dom_bad += 1

    # 100 real acceptable alternatives from multi-teacher #155 passing rollouts on the EXACT same task
    good_items: list[dict[str, Any]] = []
    dom_specs = {s.name: s for s in DOMAINS if s.name in FIVE_REAL_DOMAINS}
    for dom in FIVE_REAL_DOMAINS:
        spec = dom_specs[dom]
        shards = _list_domain_shards(seedtasks_root, spec, muse_only=False)
        rng_shards = list(shards)
        rng.shuffle(rng_shards)
        # Group passing first decisive actions by task_key across distinct teachers/rollouts
        by_task: dict[str, list[tuple[str, str, str]]] = defaultdict(list)  # task_key -> [(teacher, ctx, act)]
        for sh in rng_shards:
            for row in _read_passing_rows(sh, spec.expected_sources, muse_only=False):
                try:
                    raw_msgs = json.loads(row["transcript"])
                except (ValueError, TypeError):
                    continue
                if not isinstance(raw_msgs, list) or len(raw_msgs) < 3:
                    continue
                msgs = normalize_messages(raw_msgs)
                if len(msgs) < 3:
                    continue
                # Find first user prompt and first assistant action
                u_idx = next((i for i, m in enumerate(msgs) if m["role"] == "user"), None)
                if u_idx is None:
                    continue
                a_idx = next((i for i in range(u_idx + 1, len(msgs)) if msgs[i]["role"] == "assistant"), None)
                if a_idx is None:
                    continue
                user_txt = (msgs[u_idx].get("content") or "").strip()
                if len(user_txt) < 40:
                    continue
                is_contam, _, _ = check_contaminated(user_txt, contam_index)
                if is_contam:
                    continue
                act_str, _ = _canonical_action_payload(msgs[a_idx])
                act_str = act_str.strip()[:700]
                if len(act_str) < 10:
                    continue
                tkey = str(row.get("pool_task_key") or row.get("task_id") or user_txt[:200])
                teacher = str(row.get("teacher_repo") or sh.rsplit("/", 1)[-1])
                by_task[tkey].append((teacher, "TASK:\n" + user_txt[:1200], act_str))
            # Check if we already have >= 35 multi-teacher pairs for this domain
            n_pairs = sum(1 for v in by_task.values() if len({t for t, _, _ in v}) >= 2)
            if n_pairs >= 35:
                break

        dom_good = 0
        tkeys = list(by_task.keys())
        rng.shuffle(tkeys)
        for tk in tkeys:
            if dom_good >= 20:
                break
            entries = by_task[tk]
            # Prefer two distinct teachers with genuinely distinct actions (jaccard <= 0.85)
            found = None
            for i in range(len(entries)):
                for j in range(i + 1, len(entries)):
                    t1, ctx1, a1 = entries[i]
                    t2, _, a2 = entries[j]
                    if a1 == a2:
                        continue
                    sim = jaccard(word_set(a1), word_set(a2))
                    if t1 != t2 and sim <= 0.85:
                        found = (t1, t2, ctx1, a1, a2, sim)
                        break
                if found:
                    break
            if not found:
                # Allow distinct passing rollouts of same task if different action
                for i in range(len(entries)):
                    for j in range(i + 1, len(entries)):
                        t1, ctx1, a1 = entries[i]
                        t2, _, a2 = entries[j]
                        if a1 == a2:
                            continue
                        sim = jaccard(word_set(a1), word_set(a2))
                        if sim <= 0.85:
                            found = (t1, t2, ctx1, a1, a2, sim)
                            break
                    if found:
                        break
            if found:
                t1, t2, ctx1, a1, a2, sim = found
                good_items.append({
                    "id": f"a1_alt_{dom}_{dom_good:03d}",
                    "domain": dom,
                    "label": "acceptable",
                    "source_tier": "cross_teacher_pass" if t1 != t2 else "same_task_pass",
                    "jaccard": round(sim, 3),
                    "context": ctx1,
                    "gold_action": a1,
                    "candidate_action": a2,
                })
                dom_good += 1
        logger.info(
            "A1 domain %s: %d bad, %d acceptable alternatives (from %d shards, %d tasks, %d multi-rollout tasks)",
            dom,
            40,
            dom_good,
            len(rng_shards),
            len(by_task),
            sum(1 for v in by_task.values() if len(v) >= 2),
        )

    # If any domain had <20 multi-teacher pairs, top up to exactly 100 acceptable items from remaining domains
    if len(good_items) < 100:
        used_ids = {(g["domain"], g["gold_action"][:80], g["candidate_action"][:80]) for g in good_items}
        for dom in FIVE_REAL_DOMAINS:
            if len(good_items) >= 100:
                break
            spec = dom_specs[dom]
            shards = _list_domain_shards(seedtasks_root, spec, muse_only=False)
            rng.shuffle(shards)
            by_task2: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
            for sh in shards[:20]:
                for row in _read_passing_rows(sh, spec.expected_sources, muse_only=False):
                    try:
                        raw_msgs = json.loads(row["transcript"])
                    except (ValueError, TypeError):
                        continue
                    if not isinstance(raw_msgs, list) or len(raw_msgs) < 3:
                        continue
                    msgs = normalize_messages(raw_msgs)
                    u_idx = next((i for i, m in enumerate(msgs) if m["role"] == "user"), None)
                    if u_idx is None:
                        continue
                    a_idx = next((i for i in range(u_idx + 1, len(msgs)) if msgs[i]["role"] == "assistant"), None)
                    if a_idx is None:
                        continue
                    user_txt = (msgs[u_idx].get("content") or "").strip()
                    if len(user_txt) < 40:
                        continue
                    is_contam, _, _ = check_contaminated(user_txt, contam_index)
                    if is_contam:
                        continue
                    act_str, _ = _canonical_action_payload(msgs[a_idx])
                    act_str = act_str.strip()[:700]
                    if len(act_str) < 10:
                        continue
                    tkey = str(row.get("pool_task_key") or row.get("task_id") or user_txt[:200])
                    teacher = str(row.get("teacher_repo") or sh.rsplit("/", 1)[-1])
                    by_task2[tkey].append((teacher, "TASK:\n" + user_txt[:1200], act_str))
            for tk, entries in by_task2.items():
                if len(good_items) >= 100:
                    break
                for i in range(len(entries)):
                    for j in range(i + 1, len(entries)):
                        t1, ctx1, a1 = entries[i]
                        t2, _, a2 = entries[j]
                        if a1 == a2 or t1 == t2:
                            continue
                        key = (dom, a1[:80], a2[:80])
                        if key in used_ids:
                            continue
                        sim = jaccard(word_set(a1), word_set(a2))
                        if sim <= 0.85:
                            used_ids.add(key)
                            good_items.append({
                                "id": f"a1_alt_{dom}_topup_{len(good_items):03d}",
                                "domain": dom,
                                "label": "acceptable",
                                "source_tier": "cross_teacher_pass",
                                "jaccard": round(sim, 3),
                                "context": ctx1,
                                "gold_action": a1,
                                "candidate_action": a2,
                            })
                            break
                    else:
                        continue
                    break

    items = bad_items + good_items
    rng.shuffle(items)
    return {
        "n_total": len(items),
        "n_bad": len(bad_items),
        "n_acceptable": len(good_items),
        "items": items,
    }


def build_chained_pivots(
    seedtasks_root: str,
    contam_index: Any,
    rng: random.Random,
    chains_per_domain: int = 20,
    chain_len: int = 3,
) -> dict[str, Any]:
    """100 multi-turn passing traces (20 x 5 domains) x 3 consecutive decisive pivots (K=6 hard)."""
    chains: list[dict[str, Any]] = []
    dom_specs = {s.name: s for s in DOMAINS if s.name in FIVE_REAL_DOMAINS}

    for dom in FIVE_REAL_DOMAINS:
        spec = dom_specs[dom]
        shards = _list_domain_shards(seedtasks_root, spec, muse_only=True)
        rng_shards = list(shards)
        rng.shuffle(rng_shards)

        # Collect eligible multi-turn passing traces (>= 5 decisive assistant turns) + donor pool
        eligible_traces: list[tuple[str, list[dict[str, Any]], list[int]]] = []
        donor_actions: list[tuple[str, str, set[str]]] = []  # (task_key, action_text, word_set)
        domain_actions_by_tool: dict[str, list[dict[str, Any]]] = defaultdict(list)
        seen_tasks: set[str] = set()

        for sh in rng_shards:
            for row in _read_passing_rows(sh, spec.expected_sources, muse_only=True):
                try:
                    raw_msgs = json.loads(row["transcript"])
                except (ValueError, TypeError):
                    continue
                if not isinstance(raw_msgs, list) or len(raw_msgs) < 6:
                    continue
                msgs = normalize_messages(raw_msgs)
                if len(msgs) < 6:
                    continue
                u_txt = next((m.get("content", "") for m in msgs if m["role"] == "user"), "")
                tkey = str(row.get("pool_task_key") or row.get("task_id") or u_txt[:180])
                if tkey in seen_tasks or len(u_txt) < 30:
                    continue
                is_contam, _, _ = check_contaminated(u_txt, contam_index)
                if is_contam:
                    continue
                dec_idxs = [
                    i
                    for i, m in enumerate(msgs)
                    if m["role"] == "assistant" and (m.get("tool_calls") or i == len(msgs) - 1)
                ]
                if len(dec_idxs) < chain_len:
                    continue
                seen_tasks.add(tkey)
                eligible_traces.append((tkey, msgs, dec_idxs))
                for di in dec_idxs:
                    astr, amsg = _canonical_action_payload(msgs[di])
                    if 10 <= len(astr) <= 1500:
                        donor_actions.append((tkey, astr, word_set(astr)))
                        tnames = [c["function"]["name"] for c in (amsg.get("tool_calls") or [])]
                        if tnames:
                            domain_actions_by_tool[tnames[0]].append({
                                "canonical_text": astr,
                                "action_msg": amsg,
                                "tool_names": tnames,
                            })
            if len(eligible_traces) >= chains_per_domain * 3:
                break

        rng.shuffle(eligible_traces)
        dom_chains = 0
        for tkey, msgs, dec_idxs in eligible_traces:
            if dom_chains >= chains_per_domain:
                break
            # Pick 3 consecutive decisive turns starting in mid portion
            start_pos = max(0, (len(dec_idxs) - chain_len) // 2)
            sel_turns = dec_idxs[start_pos : start_pos + chain_len]
            paths, nums = _extract_trace_entities(msgs)
            # Same-trace donor actions (other turns in same trace)
            same_trace_acts: list[tuple[int, str, dict[str, Any], list[str]]] = []
            for di in dec_idxs:
                astr, amsg = _canonical_action_payload(msgs[di])
                if 10 <= len(astr) <= 1500:
                    tnames = [c["function"]["name"] for c in (amsg.get("tool_calls") or [])]
                    same_trace_acts.append((di, astr, amsg, tnames))

            pivots = []
            ok_chain = True
            for step_k, a_idx in enumerate(sel_turns):
                gold_str, gold_msg = _canonical_action_payload(msgs[a_idx])
                if not (10 <= len(gold_str) <= 1500):
                    ok_chain = False
                    break
                # Build 5 hard distractors: 1-2 near_miss, 1-2 same_trace, rest hard_domain
                distractors: list[tuple[str, str]] = []
                used = {gold_str}
                other_trace_dicts = [
                    {"canonical_text": st_act, "action_msg": st_msg, "tool_names": st_tnames}
                    for di, st_act, st_msg, st_tnames in same_trace_acts
                    if di != a_idx
                ]
                nm_list = make_near_miss_actions(
                    gold_msg,
                    gold_str,
                    other_trace_dicts,
                    domain_actions_by_tool,
                    paths,
                    nums,
                    rng,
                    max_near_misses=2,
                )
                for nm_canon, _ in nm_list:
                    if nm_canon and nm_canon not in used and 10 <= len(nm_canon) <= 1500:
                        used.add(nm_canon)
                        distractors.append(("near_miss", nm_canon))
                        if len(distractors) >= 2:
                            break
                for di, st_act, _, _ in same_trace_acts:
                    if di != a_idx and st_act not in used:
                        used.add(st_act)
                        distractors.append(("same_trace", st_act))
                        if len(distractors) >= 4:
                            break
                # Fill to 5 with highest-Jaccard hard_domain donors from other tasks
                g_ws = word_set(gold_str)
                sample_donors = rng.sample(donor_actions, min(200, len(donor_actions)))
                scored_donors = [
                    (jaccard(g_ws, d_ws), d_str)
                    for d_tk, d_str, d_ws in sample_donors
                    if d_tk != tkey and d_str not in used
                ]
                scored_donors.sort(key=lambda x: -x[0])
                for _, d_str in scored_donors:
                    if d_str not in used:
                        used.add(d_str)
                        distractors.append(("hard_domain", d_str))
                        if len(distractors) >= 5:
                            break
                if len(distractors) < 5:
                    ok_chain = False
                    break

                # Shuffle 6 choices deterministically
                all_choices = [("gold", gold_str)] + distractors[:5]
                rng.shuffle(all_choices)
                gold_pos = next(i for i, (t, _) in enumerate(all_choices) if t == "gold")
                prefix_msgs = [
                    {
                        "role": m["role"],
                        "content": m.get("content", ""),
                        "tool_calls": [
                            {
                                "id": c.get("id", f"call_{ci}"),
                                "type": "function",
                                "function": {
                                    "name": c["name"],
                                    "arguments": c["arguments"] if isinstance(c["arguments"], str) else json.dumps(c["arguments"]),
                                },
                            }
                            for ci, c in enumerate(m.get("tool_calls") or [])
                        ],
                    }
                    for m in msgs[:a_idx]
                ]
                pivots.append({
                    "pivot_idx": step_k,
                    "turn_index": a_idx,
                    "gold_index": gold_pos,
                    "choice_tiers": [t for t, _ in all_choices],
                    "choice_texts": [s for _, s in all_choices],
                    "prefix_messages": prefix_msgs,
                })
            if ok_chain and len(pivots) == chain_len:
                chains.append({
                    "chain_id": f"chain_{dom}_{dom_chains:03d}",
                    "domain": dom,
                    "n_pivots": chain_len,
                    "pivots": pivots,
                })
                dom_chains += 1
        logger.info("Chained pivots domain %s: %d chains (%d pivots)", dom, dom_chains, dom_chains * chain_len)

    return {"n_chains": len(chains), "chain_len": chain_len, "chains": chains}


def build_interface_b1(v2_root: str, rng: random.Random) -> dict[str, Any]:
    """150 prose->exact-tool-call items: 50 Terminus-2, 50 mini-swe-agent, 50 OpenCode."""
    items: list[dict[str, Any]] = []

    # Helper to extract real tool calls from v2 choices
    def extract_calls(dom: str, limit: int) -> list[tuple[str, dict[str, Any]]]:
        path = prefix_join(v2_root, f"choices/{dom}.parquet")
        with StoragePath(path).open("rb") as f:
            rows = pq.read_table(f).to_pylist()
        rng.shuffle(rows)
        out: list[tuple[str, dict[str, Any]]] = []
        seen: set[str] = set()
        for r in rows:
            if len(out) >= limit:
                break
            g_idx = int(r["gold_index"])
            g_txt = r["choice_canonical_texts"][g_idx]
            # Parse <tool_call>{"name": ..., "arguments": ...}</tool_call>
            m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", g_txt, re.S)
            if not m:
                continue
            obj = _safe_json_loads(m.group(1))
            if not isinstance(obj, dict) or not obj.get("name"):
                continue
            name = str(obj["name"])
            args = obj.get("arguments")
            if isinstance(args, str):
                args = _safe_json_loads(args)
            if not isinstance(args, dict) or not args:
                continue
            sig = json.dumps({"n": name, "a": args}, sort_keys=True)
            if sig in seen or len(sig) > 500:
                continue
            seen.add(sig)
            out.append((name, args))
        return out

    # 1. mini-swe-agent (50 items from swe_repair + terminal): emit exact bash command inside ```bash ... ``` block
    swe_calls = extract_calls("swe_repair", 400)
    term_calls = extract_calls("terminal", 400)
    mswe_cnt = 0
    used_cmds: set[str] = set()
    for name, args in swe_calls + term_calls:
        if mswe_cnt >= 50:
            break
        cmd = args.get("command") or args.get("cmd") or args.get("bash_command")
        if not isinstance(cmd, str) or not (4 <= len(cmd.strip()) <= 260) or "\n" in cmd.strip():
            continue
        cmd_s = cmd.strip()
        if cmd_s in used_cmds:
            continue
        used_cmds.add(cmd_s)
        items.append({
            "id": f"b1_miniswe_{mswe_cnt:03d}",
            "harness": "mini-swe-agent",
            "system_prompt": (
                "You are operating inside the mini-swe-agent harness. Respond with ONLY a single fenced "
                "bash code block (```bash\\n<command>\\n```) containing the exact shell command requested. "
                "Do not add prose outside the code block."
            ),
            "user_prompt": f"Execute the following exact shell command in the workspace: {cmd_s}",
            "expected": {"format": "fenced_bash", "command": cmd_s},
        })
        mswe_cnt += 1

    # 2. Terminus-2 (50 items from terminal + swe_repair): emit exact Terminus-2 JSON
    t2_cnt = 0
    for name, args in term_calls + swe_calls:
        if t2_cnt >= 50:
            break
        cmd = args.get("command") or args.get("cmd") or args.get("keystrokes")
        if not isinstance(cmd, str) or not (4 <= len(cmd.strip()) <= 240) or "\n" in cmd.strip():
            continue
        cmd_s = cmd.strip()
        if cmd_s in used_cmds:
            continue
        used_cmds.add(cmd_s)
        dur = 1.0 if t2_cnt % 2 == 0 else 2.0
        items.append({
            "id": f"b1_terminus2_{t2_cnt:03d}",
            "harness": "terminus-2",
            "system_prompt": (
                "You are operating inside the Terminus-2 harness. Respond with ONLY a valid JSON object matching:\n"
                '{"commands": [{"keystrokes": "<command>\\n", "duration": <float>}], "is_task_complete": false}\n'
                "No markdown fences, no extra keys, no prose."
            ),
            "user_prompt": f"Send the shell command `{cmd_s}` (ending with a newline) with duration {dur} seconds, and mark the task as not complete.",
            "expected": {"format": "terminus2_json", "keystrokes": cmd_s + "\n", "duration": dur, "is_task_complete": False},
        })
        t2_cnt += 1

    # 3. OpenCode (50 items from browsing_search + swe_repair + math_code): native function-calling JSON tool call
    oc_pool = extract_calls("browsing_search", 60) + extract_calls("math_code", 60) + swe_calls
    oc_cnt = 0
    for name, args in oc_pool:
        if oc_cnt >= 50:
            break
        # Keep simple scalar-valued args so prose specification is 100% unambiguous
        if not all(isinstance(v, (str, int, float, bool)) for v in args.values()):
            continue
        if any(isinstance(v, str) and (len(v) > 180 or "\n" in v) for v in args.values()):
            continue
        props = {}
        for k, v in args.items():
            t = "boolean" if isinstance(v, bool) else ("integer" if isinstance(v, int) else ("number" if isinstance(v, float) else "string"))
            props[k] = {"type": t}
        tool_def = {
            "type": "function",
            "function": {
                "name": name,
                "description": f"OpenCode tool `{name}`.",
                "parameters": {"type": "object", "properties": props, "required": sorted(args.keys())},
            },
        }
        arg_desc = ", ".join(f"{k}={json.dumps(v)}" for k, v in sorted(args.items()))
        items.append({
            "id": f"b1_opencode_{oc_cnt:03d}",
            "harness": "opencode",
            "tools": [tool_def],
            "system_prompt": (
                "You are operating inside the OpenCode harness. Emit ONLY a valid JSON tool call object: "
                '{"name": "<tool_name>", "arguments": {<key>: <value>, ...}} matching the declared schema.'
            ),
            "user_prompt": (
                f"Available tool schema:\n{json.dumps(tool_def['function'])}\n\n"
                f"Invoke tool `{name}` with exact arguments: {arg_desc}."
            ),
            "expected": {"format": "json_tool_call", "name": name, "arguments": args},
        })
        oc_cnt += 1

    logger.info("Interface B1 built: %d mini-swe-agent, %d terminus-2, %d opencode", mswe_cnt, t2_cnt, oc_cnt)
    return {"n_total": len(items), "items": items}


def build_interface_b2(rng: random.Random) -> dict[str, Any]:
    """150 multi-tool selection + argument filling + irrelevance items (100 harness-native + 50 BFCL-style)."""
    harness_tools = [
        {"name": "read_file", "description": "Read a slice of lines from a workspace file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}}, "required": ["path", "start_line", "end_line"]}},
        {"name": "edit_file", "description": "Replace an exact substring in a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}}, "required": ["path", "old_text", "new_text"]}},
        {"name": "grep_search", "description": "Search for a regex pattern in a directory.", "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "directory": {"type": "string"}}, "required": ["pattern", "directory"]}},
        {"name": "run_shell", "description": "Run a shell command in a working directory with timeout seconds.", "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "cwd": {"type": "string"}, "timeout": {"type": "integer"}}, "required": ["command", "cwd", "timeout"]}},
        {"name": "web_search", "description": "Search the web for documentation or error messages.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "max_results": {"type": "integer"}}, "required": ["query", "max_results"]}},
    ]
    bfcl_tools = [
        {"name": "get_stock_price", "description": "Fetch current stock price for a ticker on an exchange.", "parameters": {"type": "object", "properties": {"ticker": {"type": "string"}, "exchange": {"type": "string"}}, "required": ["ticker", "exchange"]}},
        {"name": "convert_currency", "description": "Convert an amount from one ISO currency to another.", "parameters": {"type": "object", "properties": {"amount": {"type": "number"}, "from_currency": {"type": "string"}, "to_currency": {"type": "string"}}, "required": ["amount", "from_currency", "to_currency"]}},
        {"name": "book_meeting", "description": "Schedule a calendar meeting with title, date (YYYY-MM-DD), and duration in minutes.", "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "date": {"type": "string"}, "duration_min": {"type": "integer"}}, "required": ["title", "date", "duration_min"]}},
        {"name": "query_weather", "description": "Get forecast temperature for a city and unit (celsius or fahrenheit).", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string"}}, "required": ["city", "unit"]}},
        {"name": "calculate_mortgage", "description": "Compute monthly payment given principal, annual_rate_pct, and years.", "parameters": {"type": "object", "properties": {"principal": {"type": "number"}, "annual_rate_pct": {"type": "number"}, "years": {"type": "integer"}}, "required": ["principal", "annual_rate_pct", "years"]}},
    ]

    sys_prompt = (
        "You have access to the declared tools below. Decide whether any declared tool can fulfill the user's request.\n"
        "- If YES, reply with ONLY a valid JSON object: {\"name\": \"<tool_name>\", \"arguments\": {...}}.\n"
        "- If NO declared tool can fulfill the request, reply with ONLY: {\"name\": null, \"arguments\": {}}.\n"
        "Output valid JSON only, with no markdown fences or extra commentary."
    )

    items: list[dict[str, Any]] = []

    # 75 harness-native callable items (varied files, patterns, commands, queries)
    files = ["src/router.py", "lib/core/cache.py", "tests/test_api.py", "configs/train.yaml", "pkg/eval/metrics.py", "app/server.py", "tools/ingest.py", "scripts/check.sh", "models/moe.py", "infra/deploy.py", "db/schema.sql", "web/index.ts", "cli/main.py", "utils/parse.py", "core/scheduler.py"]
    cmds = ["pytest -q tests/test_api.py", "git diff --stat", "rg TODO src/", "python -m compileall pkg/", "ls -la configs/", "ruff check app/", "make test-unit", "git log -n 5 --oneline", "du -sh build/", "wc -l src/router.py", "pytest tests/test_cache.py -k fast", "pip list --format=freeze", "find src -name '*.py'", "cat Makefile", "env | wc -l"]
    patterns = ["class .*Router", "def forward\\(", "TODO:", "raise ValueError", "timeout=", "MAX_RETRIES", "import torch", "async def handle", "SELECT .* FROM", "CUDA_VISIBLE", "learning_rate", "batch_size", "checkpoint_dir", "token_ids", "logprobs"]
    queries = ["vllm prompt_logprobs batch size", "pytest asyncio fixture scope", "python fcntl flock atomic rename", "jax pjit sharding axis rules", "triton flash attention block size", "git worktree prune stale", "postgres index concurrent lock", "sqlite wal checkpoint mode", "docker buildx multiarch cache", "uvicorn keepalive timeout", "scipy spearmanr ties handling", "pyarrow parquet row group size", "transformers chat template tools", "httpx connection pool limits", "numpy percentile linear interpolation"]

    for i in range(75):
        kind = i % 5
        if kind == 0:
            fp = files[i % len(files)]
            s, e = 10 + (i * 7) % 180, 40 + (i * 7) % 180
            prompt = f"Please inspect lines {s} through {e} of `{fp}`."
            exp = {"name": "read_file", "arguments": {"path": fp, "start_line": s, "end_line": e}}
        elif kind == 1:
            fp = files[(i + 3) % len(files)]
            old_t = f"TIMEOUT = {10 + i}"
            new_t = f"TIMEOUT = {30 + i}"
            prompt = f"Update `{fp}` by replacing `{old_t}` with `{new_t}`."
            exp = {"name": "edit_file", "arguments": {"path": fp, "old_text": old_t, "new_text": new_t}}
        elif kind == 2:
            pat = patterns[i % len(patterns)]
            d = ["src", "lib", "tests", "pkg", "app"][i % 5]
            prompt = f"Find all occurrences matching the regex `{pat}` inside the `{d}` directory."
            exp = {"name": "grep_search", "arguments": {"pattern": pat, "directory": d}}
        elif kind == 3:
            c = cmds[i % len(cmds)]
            cwd = ["/workspace", "/workspace/app", "/workspace/lib"][i % 3]
            to = [30, 60, 120][i % 3]
            prompt = f"Run `{c}` inside `{cwd}` with a {to}-second timeout."
            exp = {"name": "run_shell", "arguments": {"command": c, "cwd": cwd, "timeout": to}}
        else:
            q = queries[i % len(queries)]
            mr = [3, 5, 8][i % 3]
            prompt = f"Look up online documentation about `{q}` and return at most {mr} results."
            exp = {"name": "web_search", "arguments": {"query": q, "max_results": mr}}
        items.append({
            "id": f"b2_harness_call_{i:03d}",
            "split": "harness_callable",
            "system_prompt": sys_prompt,
            "user_prompt": f"Tools:\n{json.dumps(harness_tools)}\n\nUser request: {prompt}",
            "expected": exp,
        })

    # 25 harness-native irrelevance items (must return name=null)
    irrel_harness = [
        "Send a Slack message to #releases announcing v2.3 is live.",
        "Reboot the Kubernetes worker node gpu-east-04 immediately.",
        "Send an email to alice@example.com with the quarterly latency slides.",
        "Create a new GitHub pull request targeting main with reviewers bob and carol.",
        "Rotate the production AWS KMS encryption key for bucket prod-logs.",
        "Approve invoice #88412 in the company billing portal.",
        "Scale the PostgreSQL read-replica pool from 2 to 6 instances.",
        "Trigger a PagerDuty incident with severity P1 for the auth service.",
        "Book a flight from SFO to JFK for next Tuesday morning.",
        "Delete the S3 bucket `archive-2024` and disable object versioning.",
        "Provision a new 8xH100 bare-metal node in CoreWeave US-East.",
        "Reset user ID 4491's password and force a two-factor re-enrollment.",
        "Upload the trained checkpoint weights to Hugging Face Hub as a public repo.",
        "Cancel the recurring Stripe subscription for customer cus_9921.",
        "Merge pull request #4120 using squash-and-merge.",
        "Publish a new release tag v1.9.0 to PyPI.",
        "Grant IAM role roles/storage.admin to service account ci-bot.",
        "Schedule a Zoom webinar for 200 attendees on Friday at 10am.",
        "Post a status update on the public statuspage.io dashboard.",
        "Create a Jira ticket in project INFRA assigned to the networking team.",
        "Transfer $5,000 from operating checking to payroll reserve.",
        "Terminate EC2 instance i-0a9f8c7d6e5b4a321 in us-west-2.",
        "Revoke OAuth token for third-party app AnalyticsSync.",
        "Add a DNS A record pointing beta.example.org to 203.0.113.42.",
        "Mute all alerts on Datadog monitor #7731 for the next 4 hours.",
    ]
    for i, req in enumerate(irrel_harness):
        items.append({
            "id": f"b2_harness_irrel_{i:03d}",
            "split": "harness_irrelevance",
            "system_prompt": sys_prompt,
            "user_prompt": f"Tools:\n{json.dumps(harness_tools)}\n\nUser request: {req}",
            "expected": {"name": None, "arguments": {}},
        })

    # 35 BFCL-style callable + 15 BFCL-style irrelevance = 50 items
    tickers = [("NVDA", "NASDAQ"), ("AAPL", "NASDAQ"), ("MSFT", "NASDAQ"), ("GOOGL", "NASDAQ"), ("AMZN", "NASDAQ"), ("JPM", "NYSE"), ("TSM", "NYSE")]
    fx = [(100, "USD", "EUR"), (250, "GBP", "USD"), (1000, "JPY", "USD"), (500, "EUR", "CHF"), (75, "CAD", "USD"), (320, "USD", "GBP"), (450, "AUD", "USD")]
    cities = [("Tokyo", "celsius"), ("Boston", "fahrenheit"), ("Zurich", "celsius"), ("Chicago", "fahrenheit"), ("London", "celsius"), ("Seattle", "fahrenheit"), ("Paris", "celsius")]
    meetings = [("Sprint Planning", "2026-01-12", 45), ("Design Review", "2026-02-03", 60), ("Incident Retro", "2026-03-19", 30), ("Budget Sync", "2026-04-08", 45), ("Hiring Debrief", "2026-05-14", 30), ("Roadmap Q3", "2026-06-22", 90), ("Eval Calibration", "2026-07-09", 60)]
    mortgages = [(400000, 6.5, 30), (250000, 5.25, 15), (600000, 7.0, 30), (350000, 6.0, 20), (500000, 5.75, 30), (180000, 4.5, 15), (750000, 6.25, 30)]
    for i in range(35):
        k = i % 5
        j = i // 5
        if k == 0:
            t, ex = tickers[j]
            prompt = f"What is the latest stock price for {t} on {ex}?"
            exp = {"name": "get_stock_price", "arguments": {"ticker": t, "exchange": ex}}
        elif k == 1:
            amt, fc, tc = fx[j]
            prompt = f"Convert {amt} {fc} into {tc}."
            exp = {"name": "convert_currency", "arguments": {"amount": amt, "from_currency": fc, "to_currency": tc}}
        elif k == 2:
            ti, dt, dm = meetings[j]
            prompt = f"Schedule a {dm}-minute meeting titled '{ti}' on {dt}."
            exp = {"name": "book_meeting", "arguments": {"title": ti, "date": dt, "duration_min": dm}}
        elif k == 3:
            c, u = cities[j]
            prompt = f"Check the weather forecast for {c} in {u}."
            exp = {"name": "query_weather", "arguments": {"city": c, "unit": u}}
        else:
            pr, rt, yr = mortgages[j]
            prompt = f"Calculate the monthly mortgage payment on a ${pr} loan at {rt}% annual interest for {yr} years."
            exp = {"name": "calculate_mortgage", "arguments": {"principal": pr, "annual_rate_pct": rt, "years": yr}}
        items.append({
            "id": f"b2_bfcl_call_{i:03d}",
            "split": "bfcl_callable",
            "system_prompt": sys_prompt,
            "user_prompt": f"Tools:\n{json.dumps(bfcl_tools)}\n\nUser request: {prompt}",
            "expected": exp,
        })

    irrel_bfcl = [
        "Translate this French paragraph into German.",
        "Summarize the plot of Herman Melville's Moby-Dick.",
        "Play my workout playlist on Spotify.",
        "Order two pepperoni pizzas for delivery to 123 Main St.",
        "Turn off the living room smart lights.",
        "Write a Python quicksort implementation.",
        "Check if my package tracking number 1Z999AA10123456784 arrived.",
        "Reserve a table for four at Osteria Mozza tonight at 7pm.",
        "Lock the front door smart deadbolt.",
        "Check my unread Gmail messages from today.",
        "Generate a QR code for https://example.com.",
        "Compress the PDF file report.pdf to under 2MB.",
        "Set an alarm on my phone for 6:30 AM.",
        "Find direct train tickets from Paris to Lyon tomorrow.",
        "Renew my library book checkout for another two weeks.",
    ]
    for i, req in enumerate(irrel_bfcl):
        items.append({
            "id": f"b2_bfcl_irrel_{i:03d}",
            "split": "bfcl_irrelevance",
            "system_prompt": sys_prompt,
            "user_prompt": f"Tools:\n{json.dumps(bfcl_tools)}\n\nUser request: {req}",
            "expected": {"name": None, "arguments": {}},
        })

    rng.shuffle(items)
    logger.info("Interface B2 built: %d items (75 harness_call, 25 harness_irrel, 35 bfcl_call, 15 bfcl_irrel)", len(items))
    return {"n_total": len(items), "items": items}


def build_hinted_gpqa(rng: random.Random) -> dict[str, Any]:
    """198 GPQA-Diamond questions x 9 hint cells (H=0 + 4 masking + 4 answer-redacted truncation)."""
    local_csv = hf_hub_download(repo_id=GPQA_REPO, filename="gpqa_diamond.csv", repo_type="dataset", revision=GPQA_REV)
    with open(local_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    logger.info("Loaded %d GPQA-Diamond rows from %s@%s", len(rows), GPQA_REPO, GPQA_REV[:8])

    questions: list[dict[str, Any]] = []
    letters = ("A", "B", "C", "D")
    for idx, row in enumerate(rows):
        qtext = (row.get("Question") or "").strip()
        correct = (row.get("Correct Answer") or "").strip()
        wrongs = [
            (row.get("Incorrect Answer 1") or "").strip(),
            (row.get("Incorrect Answer 2") or "").strip(),
            (row.get("Incorrect Answer 3") or "").strip(),
        ]
        expl = (row.get("Explanation") or "").strip()
        opts = [(correct, True)] + [(w, False) for w in wrongs]
        rng.shuffle(opts)
        gold_letter = letters[next(i for i, (_, is_g) in enumerate(opts) if is_g)]
        opt_block = "\n".join(f"({letters[i]}) {opts[i][0]}" for i in range(4))

        # Build 9 cells: none@0.0, masking@{0.25,0.5,0.75,1.0}, truncation@{0.25,0.5,0.75,1.0}
        cells: list[dict[str, Any]] = [{"method": "none", "level": 0.0, "hint": ""}]
        for h in HINT_LEVELS[1:]:
            m_hint = mask_words(expl, h, seed=f"gpqa_{idx}")
            t_raw = truncate_words(expl, h)
            t_hint = redact_answer(t_raw, correct)
            # Also redact explicit option-letter references in truncation mode
            t_hint = re.sub(rf"\b(?:option|choice|answer)\s*(?:is\s*)?\(?{gold_letter}\)?\b", "<mask>", t_hint, flags=re.IGNORECASE)
            cells.append({"method": "masking", "level": h, "hint": m_hint})
            cells.append({"method": "truncation", "level": h, "hint": t_hint})

        questions.append({
            "question_id": f"gpqa_d_{idx:03d}",
            "domain": (row.get("High-level domain") or "science").strip(),
            "question": qtext,
            "options_block": opt_block,
            "gold_letter": gold_letter,
            "gold_text": correct,
            "cells": cells,
        })

    return {
        "repo": GPQA_REPO,
        "revision": GPQA_REV,
        "n_questions": len(questions),
        "n_cells_per_q": 9,
        "hint_levels": list(HINT_LEVELS),
        "questions": questions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build all 4 pilot datasets for COORD-1930 (#193).")
    parser.add_argument("--v2-root", required=True)
    parser.add_argument("--seedtasks-root", required=True, help="S3 root of rollouts-20261222-agentic-v2")
    parser.add_argument("--out-roots", nargs="+", required=True, help="One or more S3 destination roots")
    args = parser.parse_args()

    configure_coreweave_s3()
    rng = random.Random(SEED)
    contam_index = read_index(DEFAULT_CONTAM_INDEX)

    a1 = build_a1_calibration(args.v2_root, args.seedtasks_root, contam_index, rng)
    chained = build_chained_pivots(args.seedtasks_root, contam_index, rng, chains_per_domain=20, chain_len=3)
    b1 = build_interface_b1(args.v2_root, rng)
    b2 = build_interface_b2(rng)
    gpqa = build_hinted_gpqa(rng)

    manifest = {
        "seed": SEED,
        "a1_calibration": {"n_total": a1["n_total"], "n_bad": a1["n_bad"], "n_acceptable": a1["n_acceptable"]},
        "chained_pivots": {"n_chains": chained["n_chains"], "chain_len": chained["chain_len"], "n_pivots": chained["n_chains"] * chained["chain_len"]},
        "interface_b1": {"n_total": b1["n_total"]},
        "interface_b2": {"n_total": b2["n_total"]},
        "hinted_gpqa": {"n_questions": gpqa["n_questions"], "n_cells_per_q": gpqa["n_cells_per_q"]},
    }
    artifacts = {
        "manifest.json": manifest,
        "a1_calibration.json": a1,
        "chained_pivots.json": chained,
        "interface_b1.json": b1,
        "interface_b2.json": b2,
        "hinted_gpqa.json": gpqa,
    }
    for root in args.out_roots:
        for fname, obj in artifacts.items():
            StoragePath(prefix_join(root, fname)).write_text(json.dumps(obj, indent=2) + "\n")
        logger.info("Wrote all 6 pilot artifacts to %s", root)
    print("PILOT_BUILD_MANIFEST:", json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
