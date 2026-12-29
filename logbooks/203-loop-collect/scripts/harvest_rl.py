# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Parallel in-region CPU harvester for SkyRL FineStore RL run-records (r12, r13, Big Mochi, #105/#115).

Preserves exact native prompt_token_ids, response_token_ids, onset logprobs, and policy_step.
Correctly separates:
  - sft2-rl step 0 (r12 / earlier sft2-rl) -> sft2_unmodified
  - r13 step 0 (Arm D start) -> sft2_edited
  - all policy_step >= 1 and non-SFT2 RL runs -> auxiliary
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
from pathlib import Path
from typing import Any

import rigging.filesystem.factory as fs_factory
from finestore.reader import ReadView
from finestore.rl.rollouts import ROLLOUT_ATTEMPTS_TABLE, iter_rollouts

sys.path.insert(0, str(Path(__file__).resolve().parent))
from classifier import classify_benign_vs_runaway, period_bucket
from detectors_3way import cheap_115_strict, run_all_detectors
from tok_helpers import MOCHI_SFT2_HF_S3, build_pre_onset_and_replay, download_tokenizer

INVENTORY_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/loop-corpus/inventory_v2.json"
SHARDS_PREFIX = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/loop-corpus/shards_v2"

_WORKER_TOK: Any = None


def _init_worker(tok_dir: str) -> None:
    global _WORKER_TOK
    from transformers import AutoTokenizer

    _WORKER_TOK = AutoTokenizer.from_pretrained(tok_dir, local_files_only=True)


def _harvest_one_store(
    records_uri: str,
    source_name: str,
    base_ckpt: str,
    base_tier: str,
    max_rollouts: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    tok = _WORKER_TOK
    stats = {
        "n_turns": 0,
        "n_tokens": 0,
        "n_any_hit": 0,
        "n_real": 0,
        "n_benign": 0,
        "n_with_logprobs": 0,
        "n_errors": 0,
    }
    out: list[dict[str, Any]] = []

    try:
        view = ReadView(records_uri)
        attempt_ids: list[str] = []
        seen_aid: set[str] = set()
        with closing(view.iter_rows(ROLLOUT_ATTEMPTS_TABLE, columns=["attempt_id"])) as rows:
            for row in rows:
                aid = row["attempt_id"]
                if aid not in seen_aid:
                    seen_aid.add(aid)
                    attempt_ids.append(aid)
    except Exception as e:
        print(f"[harvest_rl] Failed to open {records_uri}: {e}", flush=True)
        stats["n_errors"] += 1
        return out, stats

    for aid in attempt_ids:
        try:
            for rec in iter_rollouts(records_uri, attempt_id=aid):
                if max_rollouts > 0 and stats["n_turns"] >= max_rollouts:
                    return out, stats
                att = rec.attempt
                fam = str(
                    getattr(att, "task_source", None)
                    or getattr(att, "dataset", None)
                    or getattr(att, "evaluation", None)
                    or "rl_task"
                )
                pstep = getattr(att, "policy_step", None)
                for conv_i, conv in enumerate(rec.conversations):
                    for msg_i, rmsg in enumerate(conv.messages):
                        gen = rmsg.generation
                        if gen is None or not gen.response_token_ids:
                            continue
                        resp_ids = [int(t) for t in gen.response_token_ids]
                        prompt_ids = [int(t) for t in (gen.prompt_token_ids or [])]
                        resp_text = gen.response_text or (
                            rmsg.message.content if rmsg.message and rmsg.message.content else None
                        )
                        if not resp_text:
                            resp_text = tok.decode(resp_ids, skip_special_tokens=False)

                        stats["n_turns"] += 1
                        stats["n_tokens"] += len(resp_ids)

                        det = run_all_detectors(resp_ids, resp_text)
                        if not (
                            det["skyrl_suffix_8"]["hit"]
                            or det["skyrl_suffix_4"]["hit"]
                            or det["exact_198"]["hit"]
                            or det["jais_4copy_char"]["hit"]
                        ):
                            continue
                        stats["n_any_hit"] += 1

                        fr = str(gen.stop_reason or "unknown")
                        is_len = fr in ("length", "total_turn_timeout", "max_tokens")
                        cheap = cheap_115_strict(resp_text)

                        if det["exact_198"]["hit"]:
                            onset_tok: int | None = int(det["exact_198"]["onset"])
                            proto_start_tok: int | None = int(det["exact_198"]["proto_start"])
                            period_tok: int | None = int(det["exact_198"]["period"])
                            copies = int(det["exact_198"]["copies"] or 0)
                            reaches_end = bool(det["exact_198"]["reaches_end"])
                        elif det["skyrl_suffix_8"]["hit"]:
                            onset_tok = int(det["skyrl_suffix_8"]["onset"])
                            proto_start_tok = int(det["skyrl_suffix_8"]["proto_start"])
                            period_tok = int(det["skyrl_suffix_8"]["period"])
                            copies = int(det["skyrl_suffix_8"]["copies"] or 0)
                            reaches_end = True
                        elif det["skyrl_suffix_4"]["hit"]:
                            onset_tok = int(det["skyrl_suffix_4"]["onset"])
                            proto_start_tok = int(det["skyrl_suffix_4"]["proto_start"])
                            period_tok = int(det["skyrl_suffix_4"]["period"])
                            copies = int(det["skyrl_suffix_4"]["copies"] or 0)
                            reaches_end = True
                        else:
                            onset_tok = None
                            proto_start_tok = None
                            period_tok = None
                            copies = int(det["jais_4copy_char"]["copies"] or 0)
                            reaches_end = bool(det["jais_4copy_char"]["reaches_end"])

                        span_info = build_pre_onset_and_replay(
                            tok,
                            prompt_ids,
                            resp_ids,
                            resp_text,
                            onset_tok,
                            period_tok,
                            det["jais_4copy_char"],
                        )

                        cls_label, cls_reason = classify_benign_vs_runaway(
                            family=fam,
                            is_length_stop=is_len,
                            cheap_115=cheap,
                            detectors=det,
                            unit_text=span_info["unit_text"],
                        )
                        if cls_label == "real_runaway_loop":
                            stats["n_real"] += 1
                        else:
                            stats["n_benign"] += 1

                        has_lp = bool(gen.logprobs)
                        if has_lp:
                            stats["n_with_logprobs"] += 1
                        onset_lp: list[float] = []
                        onset_lp_offset = 0
                        if has_lp and gen.logprobs is not None:
                            oi = onset_tok if onset_tok is not None else 0
                            lo = max(0, oi - 64)
                            hi = min(len(gen.logprobs), oi + 192)
                            onset_lp_offset = lo
                            onset_lp = [round(float(x), 4) for x in gen.logprobs[lo:hi]]

                        eff_ckpt = f"{base_ckpt}-step{pstep}" if pstep is not None else base_ckpt
                        is_step0 = pstep is None or int(pstep) == 0
                        if base_tier == "sft2_unmodified" and is_step0:
                            eff_tier = "sft2_unmodified"
                        elif base_tier == "sft2_edited" and is_step0:
                            eff_tier = "sft2_edited"
                        else:
                            eff_tier = "auxiliary"

                        prompt_id = f"{att.attempt_id}|{att.rollout_id}|c{conv_i}|m{msg_i}"
                        rec_key = f"{eff_tier}|{eff_ckpt}|{fam}|{prompt_id}|{onset_tok}|{period_tok}"
                        record_id = hashlib.sha1(rec_key.encode("utf-8")).hexdigest()[:16]

                        out.append(
                            {
                                "record_id": record_id,
                                "source": f"rl_runrecords/{source_name}",
                                "uri": records_uri,
                                "checkpoint": eff_ckpt,
                                "checkpoint_tier": eff_tier,
                                "policy_step": int(pstep) if pstep is not None else None,
                                "family": fam,
                                "prompt_id": prompt_id,
                                "task_id": str(getattr(att, "task_id", att.rollout_id)),
                                "turn_idx": msg_i,
                                "stop_reason": fr,
                                "is_length_stop": is_len,
                                "n_prompt_tokens": len(prompt_ids),
                                "n_resp_tokens": len(resp_ids),
                                "proto_start_tok": proto_start_tok,
                                "onset_tok": onset_tok,
                                "period_tok": period_tok,
                                "period_bucket": period_bucket(period_tok),
                                "copies": copies,
                                "reaches_end": reaches_end,
                                "classification": cls_label,
                                "classification_reason": cls_reason,
                                "detectors": det,
                                "cheap_115_strict": cheap,
                                "has_native_token_ids": True,
                                "has_reconstructed_token_ids": bool(span_info["replay_token_ids"]),
                                "has_logprobs": has_lp,
                                "onset_logprobs_offset": onset_lp_offset,
                                "onset_logprobs": onset_lp,
                                "pre_onset_n_tokens": span_info["pre_onset_n_tokens"],
                                "pre_onset_token_ids": span_info["pre_onset_token_ids"],
                                "pre_onset_window": span_info["pre_onset_window"],
                                "loop_span": span_info["loop_span"],
                                "replay_prompt_len": span_info["replay_prompt_len"],
                                "replay_onset_resp_offset": span_info["replay_onset_resp_offset"],
                                "replay_token_ids": span_info["replay_token_ids"],
                                "prompt_text": "",
                                "response_text_prefix": resp_text[:4000] if eff_tier == "auxiliary" else "",
                            }
                        )
        except Exception as e:
            print(f"[harvest_rl] Error scanning {records_uri} attempt={aid}: {e}", flush=True)
            stats["n_errors"] += 1
    return out, stats


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory-s3", default=INVENTORY_S3)
    parser.add_argument("--region-filter", default="all", choices=("all", "cw-us-east-08a", "cw-us-east-02a"))
    parser.add_argument("--tier-filter", default="all", choices=("all", "sft2_all", "auxiliary"))
    parser.add_argument("--name-filter", default="", help="Optional substring filter on store name")
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-rollouts-per-store", type=int, default=0, help="0 = unlimited")
    parser.add_argument("--out-prefix", default=SHARDS_PREFIX)
    parser.add_argument("--shard-name", required=True)
    args = parser.parse_args()

    t0 = time.monotonic()
    ifs, ip = fs_factory.url_to_fs(args.inventory_s3)
    with ifs.open(ip, "rb") as f:
        inv = json.loads(f.read().decode("utf-8"))

    targets: list[tuple[str, str, str, str]] = []
    for s in inv["sources"]:
        if s.get("source_kind") != "rl_runrecords":
            continue
        if args.region_filter != "all" and s.get("region") != args.region_filter:
            continue
        tier = s.get("checkpoint_tier", "auxiliary")
        if args.tier_filter == "sft2_all" and tier not in ("sft2_unmodified", "sft2_edited"):
            continue
        if args.tier_filter == "auxiliary" and tier != "auxiliary":
            continue
        if args.name_filter and args.name_filter.lower() not in s["name"].lower():
            continue
        for rr in s.get("run_record_uris", []):
            targets.append((rr, s["name"], s["checkpoint"], tier))

    my_targets = [t for i, t in enumerate(targets) if i % args.num_shards == args.shard_idx]
    print(
        f"[harvest_rl:{args.shard_name}] {len(my_targets)}/{len(targets)} stores "
        f"(region={args.region_filter}, tier={args.tier_filter}, max_rollouts={args.max_rollouts_per_store})",
        flush=True,
    )

    tok_dir = Path(f"/tmp/loopcollect_rl_tok_{args.shard_name}")
    download_tokenizer(MOCHI_SFT2_HF_S3, tok_dir)

    all_recs: list[dict[str, Any]] = []
    tot_stats = Counter()
    by_ckpt = Counter()
    by_fam = Counter()
    by_bucket = Counter()
    by_det = Counter()

    if my_targets:
        with ProcessPoolExecutor(
            max_workers=max(1, min(args.workers, len(my_targets))),
            initializer=_init_worker,
            initargs=(str(tok_dir),),
        ) as pool:
            futs = {
                pool.submit(_harvest_one_store, rr, name, ckpt, tier, args.max_rollouts_per_store): name
                for rr, name, ckpt, tier in my_targets
            }
            for fut in as_completed(futs):
                name = futs[fut]
                recs, st = fut.result()
                all_recs.extend(recs)
                tot_stats.update(st)
                print(
                    f"[harvest_rl:{args.shard_name}] {name}: turns={st['n_turns']} "
                    f"real={st['n_real']} benign={st['n_benign']} lp={st['n_with_logprobs']}",
                    flush=True,
                )
                for r in recs:
                    by_ckpt[(r["checkpoint_tier"], r["checkpoint"], r["classification"])] += 1
                    by_fam[(r["family"], r["classification"])] += 1
                    if r["classification"] == "real_runaway_loop":
                        by_bucket[(r["checkpoint_tier"], r["period_bucket"])] += 1
                    for dname in ("skyrl_suffix_8", "skyrl_suffix_4", "exact_198", "jais_4copy_char"):
                        if r["detectors"][dname]["hit"]:
                            by_det[(dname, r["classification"])] += 1

    ofs, opfx = fs_factory.url_to_fs(args.out_prefix.rstrip("/"))
    jsonl_gz = gzip.compress("\n".join(json.dumps(r) for r in all_recs).encode("utf-8"), compresslevel=5)
    out_jsonl = f"{args.out_prefix.rstrip('/')}/{args.shard_name}.jsonl.gz"
    with ofs.open(f"{opfx}/{args.shard_name}.jsonl.gz", "wb") as f:
        f.write(jsonl_gz)

    summary = {
        "shard_name": args.shard_name,
        "region_filter": args.region_filter,
        "tier_filter": args.tier_filter,
        "stores_scanned": len(my_targets),
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "totals": dict(tot_stats),
        "hits_per_Mtok": {
            dname: round(
                1e6
                * (by_det[(dname, "real_runaway_loop")] + by_det[(dname, "benign_legitimate_repeat")])
                / max(1, tot_stats["n_tokens"]),
                2,
            )
            for dname in ("skyrl_suffix_8", "skyrl_suffix_4", "exact_198", "jais_4copy_char")
        },
        "by_ckpt_class": {f"{t}|{c}|{cl}": v for (t, c, cl), v in sorted(by_ckpt.items())},
        "by_family_class": {f"{f}|{cl}": v for (f, cl), v in sorted(by_fam.items())},
        "real_by_tier_bucket": {f"{t}|{b}": v for (t, b), v in sorted(by_bucket.items())},
        "by_detector_class": {f"{d}|{cl}": v for (d, cl), v in sorted(by_det.items())},
        "out_jsonl_gz": out_jsonl,
    }
    sum_bytes = json.dumps(summary, indent=2).encode("utf-8")
    with ofs.open(f"{opfx}/{args.shard_name}_summary.json", "wb") as f:
        f.write(sum_bytes)
    print("HARVEST_RL_SUMMARY_BEGIN")
    print(sum_bytes.decode("utf-8"))
    print("HARVEST_RL_SUMMARY_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
