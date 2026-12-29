# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Parallel in-region CPU harvester for Mochi FineStore evaluation archives (#203 loop-collect).

Reads FineStore eval archives strictly in-region (08a jobs read 08a; 02a jobs read 02a),
scans EVERY assistant turn (single-turn chat + multi-turn agentic benchmarks), runs all three
detectors side-by-side (SkyRL suffix, #198 exact-period, Jais 4-copy char), classifies benign
vs. real runaway loops (calibrated on the 56 finished ARC-AGI-2 grids), emits >=256-token
pre-onset windows + replay_token_ids for BOTH real and benign records, and collects a family-
matched sample of clean non-looping SFT2 controls.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import multiprocessing
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import rigging.filesystem.factory as fs_factory
from evalrecords.records import read_record
from evalrecords.rollout_results import SCORED_OUTCOMES, logical_samples, terminal_attempts
from finestore.reader import ReadView

sys.path.insert(0, str(Path(__file__).resolve().parent))
from classifier import classify_benign_vs_runaway, period_bucket
from detectors_3way import cheap_115_strict, run_all_detectors
from tok_helpers import (
    MAX_REPLAY_TOKENS,
    MOCHI_SFT2_HF_S3,
    build_pre_onset_and_replay,
    download_tokenizer,
    extract_finestore_turns,
)

INVENTORY_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/loop-corpus/inventory_v2.json"
SHARDS_PREFIX = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/loop-corpus/shards_v2"

_WORKER_TOK: Any = None


def _init_worker(tok_dir: str) -> None:
    global _WORKER_TOK
    from transformers import AutoTokenizer

    _WORKER_TOK = AutoTokenizer.from_pretrained(tok_dir, local_files_only=True)


def infer_family(name: str) -> str:
    low = name.lower()
    known = (
        "arc-agi-2",
        "frontierscience-research",
        "frontierscience-olympiad",
        "imo-proofbench",
        "imo-answerbench",
        "swebench-multilingual",
        "swebench-science",
        "supergpqa-2500",
        "supergpqa",
        "genomeqa",
        "gpqa-diamond",
        "ifbench",
        "livecodebench",
        "pdbthink",
        "longbench-v2",
        "longbench",
        "multichallenge",
        "simpleqa",
        "facts-grounding",
        "terminal-bench",
        "tb2",
        "ds-1000",
        "corebench",
        "cybench",
        "paperbench",
        "scicode",
        "bigcodebench",
        "bfcl",
        "mrcr",
        "aime",
        "putnam",
        "minif2f",
        "proofnet",
        "humaneval",
        "financebench",
        "healthbench",
        "frames",
        "browsecomp",
        "frontiermath",
        "hle",
        "olympiad",
        "math",
        "tau",
    )
    for k in known:
        if k in low:
            return k
    return name.split("-")[-1] if "-" in name else name


def _harvest_one_dir(
    entry: dict[str, Any],
    collect_controls: bool,
    max_controls_per_dir: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    tok = _WORKER_TOK
    uri = entry["uri"].rstrip("/")
    name = entry["name"]
    ckpt = entry["checkpoint"]
    tier = entry["checkpoint_tier"]
    src_group = entry["source_group"]
    family = infer_family(name)

    stats = {
        "n_scored_trials": 0,
        "n_turns": 0,
        "n_tokens": 0,
        "n_any_hit": 0,
        "n_real": 0,
        "n_benign": 0,
        "n_controls": 0,
        "n_errors": 0,
    }
    records: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []

    try:
        rec = read_record(f"{uri}/record.json")
        reader = ReadView(rec.results_path or f"{uri}/results")
        attempts = terminal_attempts(reader)
        samples_by_key = {(r["trial_id"], r["doc_id"]): r for r in logical_samples(reader)}
    except Exception:
        try:
            reader = ReadView(f"{uri}/results")
            attempts = terminal_attempts(reader)
            samples_by_key = {(r["trial_id"], r["doc_id"]): r for r in logical_samples(reader)}
        except Exception:
            stats["n_errors"] += 1
            return records, controls, stats

    scored_keys = [k for k, a in sorted(attempts.items()) if a.get("outcome") in SCORED_OUTCOMES]
    if not scored_keys:
        return records, controls, stats

    blob_names = [attempts[k]["result_blob"] for k in scored_keys if attempts[k].get("result_blob")]
    blobs: dict[str, bytes] = {}
    for i in range(0, len(blob_names), 256):
        try:
            blobs.update(reader.read_blobs(blob_names[i : i + 256]))
        except Exception:
            pass

    for k in scored_keys:
        attempt = attempts[k]
        dataset, source_row, trial_num = k
        sample = samples_by_key.get((f"{dataset}/{trial_num}/{attempt['retry']}", attempt["task_id"]))
        if sample is None:
            continue

        raw_obj = None
        bname = attempt.get("result_blob")
        if bname and bname in blobs:
            try:
                raw_obj = json.loads(blobs[bname])
            except Exception:
                raw_obj = None

        att_stop = str(attempt.get("stop_reason") or sample.get("finish_reason") or "unknown")
        turns = extract_finestore_turns(tok, sample, raw_obj, att_stop)
        if not turns:
            continue
        stats["n_scored_trials"] += 1

        prompt_id = f"{dataset}|{source_row}|{trial_num}"
        task_id = str(attempt["task_id"])
        trial_had_hit = False

        for turn in turns:
            resp_ids = turn.response_ids
            resp_text = turn.response_text
            if not resp_ids and not resp_text:
                continue

            stats["n_turns"] += 1
            stats["n_tokens"] += len(resp_ids)

            det = run_all_detectors(resp_ids, resp_text)
            any_hit = bool(
                det["skyrl_suffix_8"]["hit"]
                or det["skyrl_suffix_4"]["hit"]
                or det["exact_198"]["hit"]
                or det["jais_4copy_char"]["hit"]
            )
            if not any_hit:
                continue

            trial_had_hit = True
            stats["n_any_hit"] += 1
            fr = turn.stop_reason
            n_tok = len(resp_ids)
            is_len = (
                fr in ("length", "total_turn_timeout", "max_tokens")
                or (n_tok >= 65472 and "genomeqa" in family)
                or (n_tok >= 131008)
            )
            cheap = cheap_115_strict(resp_text)

            # Canonical coordinates: prefer exact_198 -> skyrl_suffix_8 -> skyrl_suffix_4 -> jais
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
                turn.prompt_ids,
                resp_ids,
                resp_text,
                onset_tok,
                period_tok,
                det["jais_4copy_char"],
            )

            cls_label, cls_reason = classify_benign_vs_runaway(
                family=family,
                is_length_stop=is_len,
                cheap_115=cheap,
                detectors=det,
                unit_text=span_info["unit_text"],
            )
            if cls_label == "real_runaway_loop":
                stats["n_real"] += 1
            else:
                stats["n_benign"] += 1

            onset_lp: list[float] = []
            onset_lp_offset = 0
            if turn.has_logprobs and turn.logprobs is not None:
                oi = onset_tok if onset_tok is not None else 0
                lo = max(0, oi - 64)
                hi = min(len(turn.logprobs), oi + 192)
                onset_lp_offset = lo
                onset_lp = [round(float(x), 4) for x in turn.logprobs[lo:hi]]

            rec_key = f"{tier}|{ckpt}|{family}|{prompt_id}|t{turn.turn_idx}|{onset_tok}|{period_tok}"
            record_id = hashlib.sha1(rec_key.encode("utf-8")).hexdigest()[:16]

            records.append(
                {
                    "record_id": record_id,
                    "source": f"{src_group}/{name}",
                    "uri": uri,
                    "checkpoint": ckpt,
                    "checkpoint_tier": tier,
                    "policy_step": None,
                    "family": family,
                    "prompt_id": prompt_id,
                    "task_id": task_id,
                    "turn_idx": turn.turn_idx,
                    "stop_reason": fr,
                    "is_length_stop": is_len,
                    "n_prompt_tokens": len(turn.prompt_ids),
                    "n_resp_tokens": n_tok,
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
                    "has_native_token_ids": turn.has_native_token_ids,
                    "has_reconstructed_token_ids": bool(span_info["replay_token_ids"]),
                    "has_logprobs": turn.has_logprobs,
                    "onset_logprobs_offset": onset_lp_offset,
                    "onset_logprobs": onset_lp,
                    "pre_onset_n_tokens": span_info["pre_onset_n_tokens"],
                    "pre_onset_token_ids": span_info["pre_onset_token_ids"],
                    "pre_onset_window": span_info["pre_onset_window"],
                    "loop_span": span_info["loop_span"],
                    "replay_prompt_len": span_info["replay_prompt_len"],
                    "replay_onset_resp_offset": span_info["replay_onset_resp_offset"],
                    "replay_token_ids": span_info["replay_token_ids"],
                    "prompt_text": turn.prompt_text,
                    "response_text_prefix": resp_text[:4000] if tier == "auxiliary" else "",
                }
            )

        # Save family-matched clean non-loop SFT2 controls for F1 SAE & F2 probe training
        if (
            collect_controls
            and tier == "sft2_unmodified"
            and not trial_had_hit
            and len(controls) < max_controls_per_dir
            and att_stop in ("stop", "eos", "end_turn", "complete")
        ):
            t0_turn = turns[0]
            if 128 <= len(t0_turn.response_ids) <= 20000:
                full = (t0_turn.prompt_ids + t0_turn.response_ids)[:MAX_REPLAY_TOKENS]
                ctrl_id = hashlib.sha1(f"ctrl|{ckpt}|{family}|{prompt_id}".encode("utf-8")).hexdigest()[:16]
                controls.append(
                    {
                        "record_id": ctrl_id,
                        "source": f"{src_group}/{name}",
                        "uri": uri,
                        "checkpoint": ckpt,
                        "checkpoint_tier": tier,
                        "family": family,
                        "prompt_id": prompt_id,
                        "task_id": task_id,
                        "turn_idx": 0,
                        "stop_reason": att_stop,
                        "n_prompt_tokens": len(t0_turn.prompt_ids),
                        "n_resp_tokens": len(t0_turn.response_ids),
                        "has_native_token_ids": t0_turn.has_native_token_ids,
                        "has_logprobs": t0_turn.has_logprobs,
                        "replay_prompt_len": min(len(t0_turn.prompt_ids), len(full)),
                        "replay_token_ids": full,
                    }
                )
                stats["n_controls"] += 1

    return records, controls, stats


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory-s3", default=INVENTORY_S3)
    parser.add_argument("--region-filter", default="all", choices=("all", "cw-us-east-08a", "cw-us-east-02a"))
    parser.add_argument(
        "--tier-filter",
        default="all",
        choices=("all", "sft2_all", "sft2_unmodified", "sft2_edited", "auxiliary"),
    )
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--max-controls-per-dir", type=int, default=20)
    parser.add_argument("--out-prefix", default=SHARDS_PREFIX)
    parser.add_argument("--shard-name", required=True)
    args = parser.parse_args()

    t0 = time.monotonic()
    ifs, ip = fs_factory.url_to_fs(args.inventory_s3)
    with ifs.open(ip, "rb") as f:
        inv = json.loads(f.read().decode("utf-8"))

    srcs = [s for s in inv["sources"] if s.get("source_kind") == "finestore_eval"]
    if args.region_filter != "all":
        srcs = [s for s in srcs if s.get("region") == args.region_filter]
    if args.tier_filter == "sft2_all":
        srcs = [s for s in srcs if s.get("checkpoint_tier") in ("sft2_unmodified", "sft2_edited")]
    elif args.tier_filter != "all":
        srcs = [s for s in srcs if s.get("checkpoint_tier") == args.tier_filter]

    my_srcs = [s for i, s in enumerate(srcs) if i % args.num_shards == args.shard_idx]
    print(
        f"[harvest_evals:{args.shard_name}] {len(my_srcs)}/{len(srcs)} dirs "
        f"(region={args.region_filter}, tier={args.tier_filter}, workers={args.workers})",
        flush=True,
    )

    tok_dir = Path(f"/tmp/loopcollect_tok_{args.shard_name}")
    download_tokenizer(MOCHI_SFT2_HF_S3, tok_dir)

    # Stream records directly to local gzipped JSONL files so parent RAM stays flat even on huge shards.
    tmp_jsonl = Path(f"/tmp/{args.shard_name}.jsonl.gz")
    tmp_ctrl = Path(f"/tmp/{args.shard_name}_controls.jsonl.gz")
    n_ctrl_written = 0
    tot_stats = Counter()
    by_ckpt = Counter()
    by_fam = Counter()
    by_bucket = Counter()
    by_det = Counter()

    collect_ctrls = args.tier_filter in ("all", "sft2_all", "sft2_unmodified")
    done = 0
    with (
        gzip.open(tmp_jsonl, "wt", encoding="utf-8", compresslevel=5) as gz_recs,
        gzip.open(tmp_ctrl, "wt", encoding="utf-8", compresslevel=5) as gz_ctrls,
        ProcessPoolExecutor(
            max_workers=max(1, min(args.workers, max(1, len(my_srcs)))),
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker,
            initargs=(str(tok_dir),),
        ) as pool,
    ):
        futs = [
            pool.submit(_harvest_one_dir, entry, collect_ctrls, args.max_controls_per_dir)
            for entry in my_srcs
        ]
        for fut in as_completed(futs):
            recs, ctrls, st = fut.result()
            for r in recs:
                gz_recs.write(json.dumps(r) + "\n")
                by_ckpt[(r["checkpoint_tier"], r["checkpoint"], r["classification"])] += 1
                by_fam[(r["family"], r["classification"])] += 1
                if r["classification"] == "real_runaway_loop":
                    by_bucket[(r["checkpoint_tier"], r["period_bucket"])] += 1
                for dname in ("skyrl_suffix_8", "skyrl_suffix_4", "exact_198", "jais_4copy_char"):
                    if r["detectors"][dname]["hit"]:
                        by_det[(dname, r["classification"])] += 1
            for c in ctrls:
                gz_ctrls.write(json.dumps(c) + "\n")
                n_ctrl_written += 1
            tot_stats.update(st)
            done += 1
            if done % 5 == 0 or done == len(my_srcs):
                print(
                    f"[harvest_evals:{args.shard_name}] {done}/{len(my_srcs)} dirs: "
                    f"turns={tot_stats['n_turns']} real={tot_stats['n_real']} benign={tot_stats['n_benign']} "
                    f"ctrls={tot_stats['n_controls']} ({time.monotonic() - t0:.1f}s)",
                    flush=True,
                )

    ofs, opfx = fs_factory.url_to_fs(args.out_prefix.rstrip("/"))
    out_jsonl = f"{args.out_prefix.rstrip('/')}/{args.shard_name}.jsonl.gz"
    with open(tmp_jsonl, "rb") as src, ofs.open(f"{opfx}/{args.shard_name}.jsonl.gz", "wb") as dst:
        while chunk := src.read(4 * 1024 * 1024):
            dst.write(chunk)

    out_ctrl = None
    if n_ctrl_written > 0:
        out_ctrl = f"{args.out_prefix.rstrip('/')}/{args.shard_name}_controls.jsonl.gz"
        with open(tmp_ctrl, "rb") as src, ofs.open(f"{opfx}/{args.shard_name}_controls.jsonl.gz", "wb") as dst:
            while chunk := src.read(4 * 1024 * 1024):
                dst.write(chunk)

    summary = {
        "shard_name": args.shard_name,
        "region_filter": args.region_filter,
        "tier_filter": args.tier_filter,
        "dirs_scanned": len(my_srcs),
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
        "out_controls_gz": out_ctrl,
    }
    sum_bytes = json.dumps(summary, indent=2).encode("utf-8")
    with ofs.open(f"{opfx}/{args.shard_name}_summary.json", "wb") as f:
        f.write(sum_bytes)
    print("HARVEST_EVALS_SUMMARY_BEGIN")
    print(sum_bytes.decode("utf-8"))
    print("HARVEST_EVALS_SUMMARY_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
