# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only Loop Harvester for SkyRL FineStore RL run-records (r12, sft2-rl, #105, #115, Big Mochi).

Reads `rollout_attempts` + `rollout_conversations` directly via FineStore ReadView, preserving
exact native `prompt_token_ids`, `response_token_ids`, `logprobs`, and `policy_step`!
Runs all three detectors side-by-side (SkyRL suffix, #198 exact-period, Jais 4-copy char),
classifies benign vs. real runaway loops, tags checkpoint & tier (sft2_primary vs auxiliary),
and writes gzipped JSONL + summary JSON to 08a S3.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from collections import Counter
from contextlib import closing
from pathlib import Path
from typing import Any

import rigging.filesystem.factory as fs_factory
from finestore.reader import ReadView
from finestore.rl.rollouts import ROLLOUT_ATTEMPTS_TABLE, RolloutAttempt, iter_rollouts

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_loops_worker import _classify_benign_vs_runaway, _period_bucket
from detectors_3way import run_all_detectors
from item1_audit_0CD import _cheap_115_strict
from tok_helpers import MOCHI_SFT2_HF_S3, download_tokenizer

INVENTORY_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/loop_corpus/inventory_v1.json"
CORPUS_PREFIX = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/loop_corpus"


def _harvest_one_run_records(
    records_uri: str,
    source_name: str,
    ckpt: str,
    tier: str,
    tok: Any,
    max_rollouts_per_store: int = 8000,
    max_store_tokens: int = 24576,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    stats = {"n_traces": 0, "n_tokens": 0, "n_any_hit": 0, "n_real": 0, "n_benign": 0, "n_with_logprobs": 0, "n_errors": 0}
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
        print(f"[collect_rl] Failed to open {records_uri}: {e}", flush=True)
        stats["n_errors"] += 1
        return out, stats

    for aid in attempt_ids:
        try:
            for rec in iter_rollouts(records_uri, attempt_id=aid):
                if stats["n_traces"] >= max_rollouts_per_store:
                    return out, stats
                att = rec.attempt
                fam = str(getattr(att, "task_source", None) or getattr(att, "dataset", None) or getattr(att, "evaluation", None) or "rl_task")
                pstep = getattr(att, "policy_step", None)
                # Scan each assistant turn with a ModelGeneration
                for conv_i, conv in enumerate(rec.conversations):
                    for msg_i, rmsg in enumerate(conv.messages):
                        gen = rmsg.generation
                        if gen is None or not gen.response_token_ids:
                            continue
                        resp_ids = list(gen.response_token_ids)
                        prompt_ids = list(gen.prompt_token_ids)
                        resp_text = gen.response_text or (rmsg.message.content if rmsg.message and rmsg.message.content else None)
                        if not resp_text:
                            resp_text = tok.decode(resp_ids, skip_special_tokens=False)
                        stats["n_traces"] += 1
                        stats["n_tokens"] += len(resp_ids)

                        det = run_all_detectors(resp_ids, resp_text)
                        if not (det["skyrl_suffix_8"]["hit"] or det["exact_198"]["hit"] or det["jais_4copy_char"]["hit"]):
                            continue
                        stats["n_any_hit"] += 1

                        fr = str(gen.stop_reason or "unknown")
                        is_len = fr == "length"
                        cheap = _cheap_115_strict(resp_text)

                        if det["exact_198"]["hit"]:
                            onset_tok = int(det["exact_198"]["onset"])
                            period_tok = int(det["exact_198"]["period"])
                            copies = int(det["exact_198"]["copies"] or 0)
                        elif det["skyrl_suffix_8"]["hit"]:
                            onset_tok = int(det["skyrl_suffix_8"]["onset"])
                            period_tok = int(det["skyrl_suffix_8"]["period"])
                            copies = int(det["skyrl_suffix_8"]["copies"] or 0)
                        else:
                            onset_tok = None
                            period_tok = None
                            copies = int(det["jais_4copy_char"]["copies"] or 0)

                        if onset_tok is not None:
                            pre_text = tok.decode(resp_ids[max(0, onset_tok - 256) : onset_tok], skip_special_tokens=False)
                            span_end = min(len(resp_ids), onset_tok + min(max(period_tok or 64, 64) * 2, 512))
                            span_text = tok.decode(resp_ids[onset_tok:span_end], skip_special_tokens=False)
                            unit_text = tok.decode(resp_ids[onset_tok : onset_tok + min(period_tok or 64, 256)], skip_special_tokens=False)
                        else:
                            c_on = int(det["jais_4copy_char"]["onset"] or 0)
                            c_per = int(det["jais_4copy_char"]["period"] or 64)
                            pre_text = resp_text[max(0, c_on - 1000) : c_on]
                            span_text = resp_text[c_on : c_on + min(c_per * 4, 2000)]
                            unit_text = resp_text[c_on : c_on + min(c_per, 1024)]

                        cls_label, cls_reason = _classify_benign_vs_runaway(fam, is_len, cheap, det, unit_text)
                        if cls_label == "real_runaway_loop":
                            stats["n_real"] += 1
                        else:
                            stats["n_benign"] += 1

                        has_lp = bool(gen.logprobs)
                        if has_lp:
                            stats["n_with_logprobs"] += 1

                        # Keep bounded onset window logprobs + full replay token IDs
                        onset_lp = []
                        onset_lp_offset = 0
                        if has_lp and gen.logprobs is not None:
                            oi = onset_tok if onset_tok is not None else 0
                            lo = max(0, oi - 64)
                            hi = min(len(gen.logprobs), oi + 128)
                            onset_lp_offset = lo
                            onset_lp = [round(float(x), 4) for x in gen.logprobs[lo:hi]]

                        replay_resp_end = min(len(resp_ids), (onset_tok + 1024) if onset_tok is not None else len(resp_ids))
                        full_toks = (prompt_ids + resp_ids[:replay_resp_end])[:max_store_tokens]

                        # Tag exact checkpoint including policy step
                        eff_ckpt = f"{ckpt}-step{pstep}" if pstep is not None else ckpt
                        # Only step 0 on sft2-rl is pure unmodified SFT2; steps >= 1 are auxiliary
                        eff_tier = "sft2_primary" if (tier == "sft2_primary" and (pstep is None or int(pstep) == 0)) else "auxiliary"

                        out.append(
                            {
                                "source": f"rl_runrecords/{source_name}",
                                "uri": records_uri,
                                "checkpoint": eff_ckpt,
                                "policy_step": pstep,
                                "tier": eff_tier,
                                "family": fam,
                                "prompt_id": f"{att.attempt_id}|{att.rollout_id}|c{conv_i}|m{msg_i}",
                                "task_id": str(getattr(att, "task_id", att.rollout_id)),
                                "stop_reason": fr,
                                "is_length_stop": is_len,
                                "n_prompt_tokens": len(prompt_ids),
                                "n_resp_tokens": len(resp_ids),
                                "onset_tok": onset_tok,
                                "period_tok": period_tok,
                                "period_bucket": _period_bucket(period_tok),
                                "copies": copies,
                                "classification": cls_label,
                                "classification_reason": cls_reason,
                                "detectors": det,
                                "cheap_115_strict": cheap,
                                "has_native_token_ids": True,
                                "has_reconstructed_token_ids": True,
                                "has_logprobs": has_lp,
                                "onset_logprobs_offset": onset_lp_offset,
                                "onset_logprobs": onset_lp,
                                "pre_onset_window": pre_text[-1200:],
                                "loop_span": span_text[:2000],
                                "replay_prompt_len": min(len(prompt_ids), len(full_toks)),
                                "replay_token_ids": full_toks if cls_label == "real_runaway_loop" else [],
                            }
                        )
        except Exception as e:
            print(f"[collect_rl] Error scanning {records_uri} attempt={aid}: {e}", flush=True)
            stats["n_errors"] += 1
    return out, stats


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory-s3", default=INVENTORY_S3)
    parser.add_argument("--out-prefix", default=CORPUS_PREFIX)
    parser.add_argument("--shard-name", default="rl_runrecords_all")
    parser.add_argument("--max-rollouts-per-store", type=int, default=8000)
    args = parser.parse_args()

    t0 = time.monotonic()
    ifs, ip = fs_factory.url_to_fs(args.inventory_s3)
    with ifs.open(ip, "rb") as f:
        inv = json.loads(f.read().decode("utf-8"))

    rl_targets: list[tuple[str, str, str, str]] = []
    for s in inv["sources"]:
        for rr in s.get("run_record_uris", []):
            if "run-records" in rr:
                rl_targets.append((rr, s["name"], s["checkpoint"], s["tier"]))

    print(f"[collect_rl] Found {len(rl_targets)} RL run-records stores", flush=True)
    tok = download_tokenizer(MOCHI_SFT2_HF_S3, Path("/tmp/collect_rl_tok"))

    all_recs: list[dict[str, Any]] = []
    tot_stats = Counter()
    by_ckpt = Counter()
    by_fam = Counter()
    by_bucket = Counter()
    by_det = Counter()

    for rr, name, ckpt, tier in rl_targets:
        recs, st = _harvest_one_run_records(rr, name, ckpt, tier, tok, max_rollouts_per_store=args.max_rollouts_per_store)
        all_recs.extend(recs)
        tot_stats.update(st)
        print(f"[collect_rl] {name}: traces={st['n_traces']} real={st['n_real']} benign={st['n_benign']} lp={st['n_with_logprobs']}", flush=True)
        for r in recs:
            by_ckpt[(r["tier"], r["checkpoint"], r["classification"])] += 1
            by_fam[(r["family"], r["classification"])] += 1
            if r["classification"] == "real_runaway_loop":
                by_bucket[(r["tier"], r["period_bucket"])] += 1
            for dname in ("skyrl_suffix_8", "exact_198", "jais_4copy_char"):
                if r["detectors"][dname]["hit"]:
                    by_det[(dname, r["classification"])] += 1

    ofs, opfx = fs_factory.url_to_fs(args.out_prefix.rstrip("/"))
    jsonl_gz = gzip.compress("\n".join(json.dumps(r) for r in all_recs).encode("utf-8"), compresslevel=5)
    with ofs.open(f"{opfx}/shards/{args.shard_name}.jsonl.gz", "wb") as f:
        f.write(jsonl_gz)

    summary = {
        "shard_name": args.shard_name,
        "stores_scanned": len(rl_targets),
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "totals": dict(tot_stats),
        "by_ckpt_class": {f"{t}|{c}|{cl}": v for (t, c, cl), v in sorted(by_ckpt.items())},
        "by_family_class": {f"{f}|{cl}": v for (f, cl), v in sorted(by_fam.items())},
        "real_by_tier_bucket": {f"{t}|{b}": v for (t, b), v in sorted(by_bucket.items())},
        "by_detector_class": {f"{d}|{cl}": v for (d, cl), v in sorted(by_det.items())},
        "out_jsonl_gz": f"{args.out_prefix.rstrip('/')}/shards/{args.shard_name}.jsonl.gz",
    }
    sum_bytes = json.dumps(summary, indent=2).encode("utf-8")
    with ofs.open(f"{opfx}/shards/{args.shard_name}_summary.json", "wb") as f:
        f.write(sum_bytes)
    print("COLLECT_RL_SUMMARY_BEGIN")
    print(sum_bytes.decode("utf-8"))
    print("COLLECT_RL_SUMMARY_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
