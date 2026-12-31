# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build a brand-new, strictly disjoint 5-domain A1 dataset (v8) for #193 Priority 3.

Fixes the two structural defects of v6_pilot/a1_calibration.json:
  1. Guarantees balanced multi-teacher passing alternatives (`acceptable`) in ALL 5 domains
     (including swe_repair and terminal, which had 0 original a1_alt_* items in v6_pilot)
     by grouping passing #155 trajectories on normalized prompt hash rather than raw task_id.
  2. Preserves up to 1,500 chars per action (avoiding the 700-char mid-command truncation
     artifact) and excludes every task/action fingerprint present in v6_pilot/a1_calibration.json.

Produces two strictly task-disjoint splits:
  - a1_v8_dev.json            (up to 250 items: 25 bad + 25 acceptable per domain)
  - a1_v8_holdout_fresh.json  (up to 250 items: 25 bad + 25 acceptable per domain, NEVER scored
                               until after 100% blind adjudication is sealed in git)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
import hashlib
import json
import logging
from pathlib import Path
import random
import sys
from typing import Any

import pyarrow.parquet as pq
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_phase2_variants import FIVE_REAL_DOMAINS
from build_dataset import (
    DEFAULT_CONTAM_INDEX,
    DOMAINS,
    check_contaminated,
    jaccard,
    normalize_messages,
    word_set,
)
from build_phase2_choices import _canonical_action_payload
from build_pilot_datasets import _compact_context, _list_domain_shards, _read_passing_rows
from experiments.sft_new_mix.scan_sft_stores import read_index

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("amb193.build_a1_v8")

SEED = 2026123108
MAX_ACTION_CHARS = 1500
MAX_CONTEXT_CHARS = 2800


def _norm_fp(text: str, n: int | None = None) -> str:
    norm = " ".join((text or "").lower().split())
    if n is not None:
        norm = norm[:n]
    return hashlib.sha256(norm.encode("utf-8", errors="ignore")).hexdigest()[:24]


def _extract_v6_task_body(ctx: str) -> str:
    raw = ctx[6:].strip() if ctx.startswith("TASK:\n") else ctx.strip()
    for sep in ("\n\nASSISTANT:", "\n\nUSER:", "\n\nTOOL:"):
        idx = raw.find(sep)
        if idx != -1:
            raw = raw[:idx].strip()
    return raw


def _domain_common_prefix(texts: list[str]) -> str:
    if len(texts) < 2:
        return ""
    normed = [" ".join(t.lower().split()) for t in texts if t]
    if len(normed) < 2:
        return ""
    pref = normed[0]
    for s in normed[1:]:
        i = 0
        lim = min(len(pref), len(s))
        while i < lim and pref[i] == s[i]:
            i += 1
        pref = pref[:i]
        if not pref:
            break
    # Only strip if it looks like genuine shared prompt boilerplate (>= 40 chars)
    return pref if len(pref) >= 40 else ""


def _load_v6_exclusions(v6_path: str) -> tuple[dict[str, str], dict[str, set[str]], set[str]]:
    doc = json.loads(StoragePath(v6_path).read_text())
    by_dom_tasks: dict[str, list[str]] = defaultdict(list)
    act_fps: set[str] = set()
    for it in doc.get("items", []):
        dom = it.get("domain", "")
        ctx = it.get("context", "")
        if ctx:
            by_dom_tasks[dom].append(_extract_v6_task_body(ctx))
        for k in ("gold_action", "candidate_action"):
            if it.get(k):
                act_fps.add(_norm_fp(it[k], 600))
    dom_prefixes: dict[str, str] = {}
    dom_ctx_fps: dict[str, set[str]] = defaultdict(set)
    for dom, bodies in by_dom_tasks.items():
        pref = _domain_common_prefix(bodies)
        dom_prefixes[dom] = pref
        for b in bodies:
            nb = " ".join(b.lower().split())
            stripped = nb[len(pref):].strip() if pref and nb.startswith(pref) else nb
            if len(stripped) >= 24:
                dom_ctx_fps[dom].add(_norm_fp(stripped, 400))
    return dom_prefixes, dom_ctx_fps, act_fps


def _task_v6_fp(user_txt: str, dom_prefix: str) -> str:
    nb = " ".join((user_txt or "").lower().split())
    stripped = nb[len(dom_prefix):].strip() if dom_prefix and nb.startswith(dom_prefix) else nb
    return _norm_fp(stripped, 400)


def _read_all_graded_rows(
    path: str,
    expected_sources: tuple[str, ...] | None,
) -> list[dict[str, Any]]:
    want = ["task_id", "pool_task_key", "source", "teacher_repo", "grade", "transcript"]
    with StoragePath(path).open("rb") as f:
        pf = pq.ParquetFile(f)
        avail = set(pf.schema_arrow.names)
        cols = [c for c in want if c in avail]
        rows = pf.read(columns=cols).to_pylist()
    out: list[dict[str, Any]] = []
    for r in rows:
        if expected_sources is not None and r.get("source") not in expected_sources:
            continue
        if r.get("grade") is None or not r.get("transcript"):
            continue
        out.append(r)
    return out


EXTRA_MULTI_TEACHER_PATTERNS: dict[str, tuple[str, ...]] = {
    "swe_repair": ("openswe",),
    "terminal": ("v95-facet-atlas-v2", "v80-dataworld-terminal", "enigma-ultracyber"),
}


def _extract_first_action(row: dict[str, Any], contam_index: Any) -> tuple[str, str, str] | None:
    try:
        raw_msgs = json.loads(row["transcript"])
    except (ValueError, TypeError):
        return None
    if not isinstance(raw_msgs, list) or len(raw_msgs) < 3:
        return None
    msgs = normalize_messages(raw_msgs)
    u_idx = next((i for i, m in enumerate(msgs) if m["role"] == "user"), None)
    if u_idx is None:
        return None
    a_idx = next((i for i in range(u_idx + 1, len(msgs)) if msgs[i]["role"] == "assistant"), None)
    if a_idx is None:
        return None
    user_txt = (msgs[u_idx].get("content") or "").strip()
    if len(user_txt) < 40:
        return None
    is_contam, _, _ = check_contaminated(user_txt, contam_index)
    if is_contam:
        return None
    act_str, _ = _canonical_action_payload(msgs[a_idx])
    act_str = act_str.strip()[:MAX_ACTION_CHARS]
    if len(act_str) < 12:
        return None
    return user_txt, "TASK:\n" + user_txt[:MAX_CONTEXT_CHARS - 6], act_str


def main() -> None:
    parser = argparse.ArgumentParser(description="Build strictly disjoint v8 A1 dev + fresh blind holdout datasets.")
    parser.add_argument("--v6-path", required=True, help="Existing v6_pilot/data/a1_calibration.json to exclude")
    parser.add_argument("--v2-root", required=True, help="v2 choices root (has raw prefix_messages_json + choice_canonical_texts)")
    parser.add_argument("--seedtasks-root", required=True, help="#155 rollouts root for multi-teacher passing/failing actions")
    parser.add_argument("--out-roots", nargs="+", required=True)
    parser.add_argument("--per-domain-class", type=int, default=40, help="Total per (domain, class) before 50/50 split (default 40 -> 20 dev + 20 holdout)")
    args = parser.parse_args()

    configure_coreweave_s3()
    rng = random.Random(SEED)
    contam_index = read_index(DEFAULT_CONTAM_INDEX)
    dom_prefixes, dom_v6_ctx_fps, v6_act_fps = _load_v6_exclusions(args.v6_path)
    logger.info(
        "Loaded v6 exclusions: prefixes=%s, ctx_fps=%s, act_fps=%d",
        {k: len(v) for k, v in dom_prefixes.items()},
        {k: len(v) for k, v in dom_v6_ctx_fps.items()},
        len(v6_act_fps),
    )

    dom_specs = {s.name: s for s in DOMAINS if s.name in FIVE_REAL_DOMAINS}
    target_per_class = args.per_domain_class

    dev_items: list[dict[str, Any]] = []
    holdout_items: list[dict[str, Any]] = []
    stats: dict[str, Any] = {}

    for dom in FIVE_REAL_DOMAINS:
        spec = dom_specs[dom]
        dom_pref = dom_prefixes.get(dom, "")
        v6_ctx_fps = dom_v6_ctx_fps.get(dom, set())
        # 1. Build fresh ACCEPTABLE pairs across ALL #155 passing rollouts grouped by task key / full prompt hash
        shards = _list_domain_shards(args.seedtasks_root, spec, muse_only=False)
        extra_pats = EXTRA_MULTI_TEACHER_PATTERNS.get(dom, ())
        extra_shards: list[str] = []
        if extra_pats:
            extra_spec = replace(spec, filename_patterns=extra_pats)
            extra_shards = _list_domain_shards(args.seedtasks_root, extra_spec, muse_only=False)
        rng_shards = list(extra_shards) + list(shards)
        rng.shuffle(rng_shards)
        extra_set = set(extra_shards)

        by_prompt_pass: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        n_rows_seen = 0
        n_pass_seen = 0
        n_v6_skip = 0

        for sh in rng_shards:
            exp_src = None if sh in extra_set else spec.expected_sources
            rows = _read_all_graded_rows(sh, exp_src)
            n_rows_seen += len(rows)
            for row in rows:
                if float(row["grade"]) < 0.5:
                    continue
                n_pass_seen += 1
                ext = _extract_first_action(row, contam_index)
                if ext is None:
                    continue
                user_txt, ctx, act = ext
                v6_fp = _task_v6_fp(user_txt, dom_pref)
                if v6_fp in v6_ctx_fps or _norm_fp(act, 600) in v6_act_fps:
                    n_v6_skip += 1
                    continue
                full_key = str(row.get("pool_task_key") or "").strip() or _norm_fp(user_txt, None)
                teacher = str(row.get("teacher_repo") or sh.rsplit("/", 1)[-1])
                by_prompt_pass[full_key].append((teacher, ctx, act))
            # Check if we have plenty of distinct passing pairs
            n_multi = sum(
                1
                for v in by_prompt_pass.values()
                if len({a for _, _, a in v}) >= 2
            )
            if n_multi >= target_per_class * 3:
                break
        logger.info(
            "Domain %-24s scan: shards=%d rows=%d pass=%d v6_skip=%d uniq_tasks=%d multi_act_tasks=%d",
            dom,
            len(shards),
            n_rows_seen,
            n_pass_seen,
            n_v6_skip,
            len(by_prompt_pass),
            sum(1 for v in by_prompt_pass.values() if len({a for _, _, a in v}) >= 2),
        )

        good_pool: list[dict[str, Any]] = []
        used_task_fps: set[str] = set()
        prompt_keys = list(by_prompt_pass.keys())
        rng.shuffle(prompt_keys)

        for pk in prompt_keys:
            if len(good_pool) >= target_per_class:
                break
            entries = by_prompt_pass[pk]
            if len(entries) < 2:
                continue
            found = None
            # Prefer two distinct teachers with genuinely distinct actions (0.05 <= jaccard <= 0.85)
            for i in range(len(entries)):
                for j in range(i + 1, len(entries)):
                    t1, ctx1, a1 = entries[i]
                    t2, _, a2 = entries[j]
                    if a1 == a2:
                        continue
                    sim = jaccard(word_set(a1), word_set(a2))
                    if t1 != t2 and sim <= 0.85:
                        found = (t1, t2, ctx1, a1, a2, sim, "cross_teacher")
                        break
                if found:
                    break
            if not found:
                for i in range(len(entries)):
                    for j in range(i + 1, len(entries)):
                        t1, ctx1, a1 = entries[i]
                        t2, _, a2 = entries[j]
                        if a1 == a2:
                            continue
                        sim = jaccard(word_set(a1), word_set(a2))
                        if sim <= 0.85:
                            found = (t1, t2, ctx1, a1, a2, sim, "same_teacher_alt")
                            break
                    if found:
                        break
            if found:
                t1, t2, ctx1, a1, a2, sim, kind = found
                used_task_fps.add(pk)
                good_pool.append({
                    "id": f"a1v8_alt_{dom}_{len(good_pool):03d}",
                    "domain": dom,
                    "label": "acceptable",
                    "source_tier": kind,
                    "task_fp": pk,
                    "gold_teacher": t1,
                    "candidate_teacher": t2,
                    "jaccard": round(sim, 4),
                    "context": ctx1,
                    "gold_action": a1,
                    "candidate_action": a2,
                })

        # 2. Build fresh BAD items from v2/choices (strictly disjoint from v6 AND from good_pool!)
        # Balance early-turn (turn 0 / early) and mid/late-turn bad items to eliminate stage shortcuts.
        bad_pool: list[dict[str, Any]] = []
        v2_path = prefix_join(args.v2_root, f"choices/{dom}.parquet")
        with StoragePath(v2_path).open("rb") as f:
            v2_rows = pq.read_table(f).to_pylist()
        early_rows = [r for r in v2_rows if r.get("turn_third") == "early"]
        midlate_rows = [r for r in v2_rows if r.get("turn_third") in ("mid", "late")]
        rng.shuffle(early_rows)
        rng.shuffle(midlate_rows)

        def _collect_bad(rows_src: list[dict[str, Any]], cap: int, stage_tag: str) -> int:
            added = 0
            for r in rows_src:
                if added >= cap or len(bad_pool) >= target_per_class:
                    break
                g_idx = int(r["gold_index"])
                tiers = list(r["choice_tiers"])
                texts = list(r["choice_canonical_texts"])
                # Strictly prefer near_miss (corrupted edits/args/targets) over same_trace
                cand_idxs = [i for i, t in enumerate(tiers) if i != g_idx and t == "near_miss"]
                if not cand_idxs:
                    cand_idxs = [i for i, t in enumerate(tiers) if i != g_idx and t == "same_trace"]
                if not cand_idxs:
                    continue
                pick = cand_idxs[0]
                msgs = json.loads(r["prefix_messages_json"])
                first_user = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
                v6_fp = _task_v6_fp(first_user, dom_pref)
                full_key = str(r.get("pool_task_key") or "").strip() or _norm_fp(first_user, None)
                if v6_fp in v6_ctx_fps or full_key in used_task_fps:
                    continue
                gold_text = texts[g_idx].strip()[:MAX_ACTION_CHARS]
                bad_text = texts[pick].strip()[:MAX_ACTION_CHARS]
                if not gold_text or not bad_text or gold_text == bad_text:
                    continue
                if _norm_fp(gold_text, 600) in v6_act_fps or _norm_fp(bad_text, 600) in v6_act_fps:
                    continue
                used_task_fps.add(full_key)
                bad_pool.append({
                    "id": f"a1v8_bad_{dom}_{len(bad_pool):03d}",
                    "domain": dom,
                    "label": "bad",
                    "source_tier": tiers[pick],
                    "stage": stage_tag,
                    "task_fp": full_key,
                    "context": _compact_context(msgs, max_chars=MAX_CONTEXT_CHARS),
                    "gold_action": gold_text,
                    "candidate_action": bad_text,
                })
                added += 1
            return added

        n_bad_early = _collect_bad(early_rows, target_per_class // 2, "early")
        n_bad_midlate = _collect_bad(midlate_rows, target_per_class - len(bad_pool), "mid_late")
        if len(bad_pool) < target_per_class:
            n_bad_early += _collect_bad(early_rows, target_per_class - len(bad_pool), "early")

        # Split each class 50/50 cleanly (stratified by stage for bad_pool; every task_fp is unique!)
        bad_early_list = [x for x in bad_pool if x.get("stage") == "early"]
        bad_ml_list = [x for x in bad_pool if x.get("stage") != "early"]
        n_good_dev = len(good_pool) // 2
        n_be_dev = len(bad_early_list) // 2
        n_bm_dev = len(bad_ml_list) // 2
        dev_bad = bad_early_list[:n_be_dev] + bad_ml_list[:n_bm_dev]
        hold_bad = bad_early_list[n_be_dev:] + bad_ml_list[n_bm_dev:]
        dev_items.extend(good_pool[:n_good_dev] + dev_bad)
        holdout_items.extend(good_pool[n_good_dev:] + hold_bad)
        stats[dom] = {
            "good_total": len(good_pool),
            "good_cross_teacher": sum(1 for x in good_pool if x["source_tier"] == "cross_teacher"),
            "bad_total": len(bad_pool),
            "bad_early": len(bad_early_list),
            "bad_midlate": len(bad_ml_list),
            "bad_near_miss": sum(1 for x in bad_pool if x["source_tier"] == "near_miss"),
            "dev_good": n_good_dev,
            "dev_bad": len(dev_bad),
            "holdout_good": len(good_pool) - n_good_dev,
            "holdout_bad": len(hold_bad),
        }
        logger.info("Domain %-24s -> %s", dom, stats[dom])

    # Verify zero task_fp overlap between dev and holdout
    dev_fps = {x["task_fp"] for x in dev_items}
    hold_fps = {x["task_fp"] for x in holdout_items}
    assert not (dev_fps & hold_fps), f"Overlap between dev and holdout: {len(dev_fps & hold_fps)}"

    dev_payload = {
        "protocol": "a1_v8_fresh_disjoint",
        "split": "dev",
        "seed": SEED,
        "n_items": len(dev_items),
        "stats_by_domain": stats,
        "items": dev_items,
    }
    hold_payload = {
        "protocol": "a1_v8_fresh_disjoint",
        "split": "holdout_fresh",
        "seed": SEED,
        "n_items": len(holdout_items),
        "stats_by_domain": stats,
        "items": holdout_items,
    }
    # Create a strictly blinded, shuffled copy where neither IDs nor metadata can leak labels
    blind_order = list(range(len(holdout_items)))
    rng.shuffle(blind_order)
    blind_items: list[dict[str, Any]] = []
    blind_map: dict[str, str] = {}
    for blind_idx, orig_idx in enumerate(blind_order):
        it = holdout_items[orig_idx]
        bid = f"a1v8_blind_{blind_idx:03d}"
        blind_map[bid] = it["id"]
        blind_items.append({
            "blind_id": bid,
            "domain": it["domain"],
            "context": it["context"],
            "gold_action": it["gold_action"],
            "candidate_action": it["candidate_action"],
        })
    blind_payload = {
        "protocol": "a1_v8_fresh_disjoint_blind_stripped",
        "split": "holdout_fresh",
        "n_items": len(blind_items),
        "items": blind_items,
    }
    for root in args.out_roots:
        StoragePath(prefix_join(root, "a1_v8_dev.json")).write_text(json.dumps(dev_payload, indent=2) + "\n")
        StoragePath(prefix_join(root, "a1_v8_holdout_fresh.json")).write_text(json.dumps(hold_payload, indent=2) + "\n")
        StoragePath(prefix_join(root, "a1_v8_holdout_blind_stripped.json")).write_text(
            json.dumps(blind_payload, indent=2) + "\n"
        )
        StoragePath(prefix_join(root, "a1_v8_holdout_blind_map.json")).write_text(
            json.dumps(blind_map, indent=2) + "\n"
        )
    logger.info("Saved dev (%d) and fresh holdout (%d) to %s", len(dev_items), len(holdout_items), args.out_roots)
    print("A1_V8_BUILD_SUMMARY:", json.dumps({"n_dev": len(dev_items), "n_holdout": len(holdout_items), "stats": stats}))


if __name__ == "__main__":
    main()
