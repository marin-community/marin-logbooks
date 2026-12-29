# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only Loop Harvester for #203 (DIRECTIVE-1229-1010).

Scans a shard of existing Mochi FineStore evaluation archives or RL run-records in-region
on cw-us-east-08a (zero generation!), runs all three detectors side-by-side:
  1. SkyRL suffix detector (detect_tail_loop, min_occurrences=8 and 4)
  2. #198 exact-period detector (periods 1..4,096+, including >2,048)
  3. Jais-3 4-copy character detector (periods 1..1,024 chars)

For every hit, classifies benign legitimate repetition (e.g. finished ARC grids) vs. real
runaway loop, preserves token IDs / logprobs where available (flagged explicitly when absent),
extracts pre-onset window + loop span, tags checkpoint + tier (sft2_primary vs auxiliary),
and writes gzipped JSONL + summary JSON to 08a S3.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import rigging.filesystem.factory as fs_factory
from evalrecords.records import read_record
from evalrecords.rollout_results import SCORED_OUTCOMES, logical_samples, terminal_attempts
from finestore.reader import ReadView

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detectors_3way import run_all_detectors
from item1_audit_0CD import _cheap_115_strict
from tok_helpers import MOCHI_SFT2_HF_S3, download_tokenizer, reconstruct_tokens

INVENTORY_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/loop_corpus/inventory_v1.json"
CORPUS_PREFIX = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/loop_corpus"


def _infer_family(name: str) -> str:
    low = name.lower()
    known = (
        "arc-agi-2", "genomeqa", "gpqa-diamond", "ifbench", "livecodebench", "pdbthink",
        "supergpqa", "swe-bench", "swebench", "terminal-bench", "tb2", "aime", "imo",
        "bfcl", "facts-grounding", "multichallenge", "simpleqa", "longbench", "mrcr",
        "olympiad", "putnam", "minif2f", "proofnet", "ds-1000", "humaneval", "math",
        "financebench", "healthbench", "frames", "browsecomp", "frontiermath", "hle",
        "corebench", "cybench", "paperbench", "scicode", "bigcodebench", "tau",
    )
    for k in known:
        if k in low:
            return k
    return name.split("-")[-1] if "-" in name else name


def _period_bucket(period_tok: int | None) -> str:
    if period_tok is None or period_tok <= 0:
        return "char_only"
    if period_tok <= 64:
        return "le_64"
    if period_tok <= 2048:
        return "65_2048"
    return "gt_2048"


def _classify_benign_vs_runaway(
    family: str,
    is_length_stop: bool,
    cheap_115: bool,
    det: dict[str, Any],
    unit_text: str,
) -> tuple[str, str]:
    """Classify a detected repetition as benign_legitimate_repeat vs real_runaway_loop."""
    sky8 = bool(det["skyrl_suffix_8"]["hit"])
    e198 = det["exact_198"]
    jais = det["jais_4copy_char"]

    # Length stop with any detector hit -> real runaway loop
    if is_length_stop:
        return "real_runaway_loop", "length_stop_with_repeat"
    # Sustained 8-copy suffix at tail or #115 cheap strict -> real runaway
    if sky8:
        return "real_runaway_loop", "skyrl_8copy_tail"
    if cheap_115:
        return "real_runaway_loop", "cheap_115_strict"
    # Check ARC-AGI-2 / grid-like finished outputs
    grid_chars = sum(1 for c in unit_text if c in "0123456789[],. \n\t|:-")
    grid_frac = grid_chars / max(1, len(unit_text))
    if ("arc" in family or grid_frac >= 0.85) and not is_length_stop and not cheap_115:
        return "benign_legitimate_repeat", "finished_grid_or_matrix"
    # High-copy exact token repeat (>=5 copies of >=8 tokens) even if eventually stopped
    if e198["hit"] and (e198["copies"] or 0) >= 5 and (e198["period"] or 0) >= 8:
        return "real_runaway_loop", "sustained_exact_repeat_5x"
    # Long-period >2048 exact repeat is always a real degenerate repeat
    if e198["hit"] and (e198["period"] or 0) > 2048:
        return "real_runaway_loop", "long_period_gt2048"
    # Otherwise, finished cleanly without length stop, #115, or 8-copy tail -> benign/structured
    if jais["hit"] and not e198["hit"]:
        return "benign_legitimate_repeat", "finished_char_repeat_only"
    return "benign_legitimate_repeat", "finished_low_copy_repeat"


def _harvest_finestore_dir(
    entry: dict[str, Any],
    tok: Any,
    max_store_tokens: int = 24576,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    uri = entry["uri"].rstrip("/")
    name = entry["name"]
    ckpt = entry["checkpoint"]
    tier = entry["tier"]
    src_group = entry["source_group"]
    family = _infer_family(name)

    stats = {"n_traces": 0, "n_tokens": 0, "n_any_hit": 0, "n_real": 0, "n_benign": 0, "n_errors": 0}
    records: list[dict[str, Any]] = []

    try:
        rec = read_record(f"{uri}/record.json")
        reader = ReadView(rec.results_path or f"{uri}/results")
        attempts = terminal_attempts(reader)
        samples_by_key = {(r["trial_id"], r["doc_id"]): r for r in logical_samples(reader)}
    except Exception:
        # Try direct results/ ReadView if no record.json
        try:
            reader = ReadView(f"{uri}/results")
            attempts = terminal_attempts(reader)
            samples_by_key = {(r["trial_id"], r["doc_id"]): r for r in logical_samples(reader)}
        except Exception:
            stats["n_errors"] += 1
            return records, stats

    scored_keys = [k for k, a in sorted(attempts.items()) if a.get("outcome") in SCORED_OUTCOMES]
    if not scored_keys:
        return records, stats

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

        prompt_ids, resp_ids, _, resp_text = reconstruct_tokens(tok, sample, raw_obj)
        if not resp_ids and not resp_text:
            continue
        if not resp_ids and resp_text:
            resp_ids = tok.encode(resp_text, add_special_tokens=False)
        if not resp_text and resp_ids:
            resp_text = tok.decode(resp_ids, skip_special_tokens=False)

        stats["n_traces"] += 1
        stats["n_tokens"] += len(resp_ids)

        det = run_all_detectors(resp_ids, resp_text)
        if not (det["skyrl_suffix_8"]["hit"] or det["exact_198"]["hit"] or det["jais_4copy_char"]["hit"]):
            continue

        stats["n_any_hit"] += 1
        fr = str(attempt.get("stop_reason") or sample.get("finish_reason") or "unknown")
        comp_tok = attempt.get("completion_tokens")
        n_tok = int(comp_tok) if comp_tok is not None else len(resp_ids)
        is_len = (fr == "length") or (n_tok >= 65472 and "genomeqa" in family) or (n_tok >= 131008)
        cheap = _cheap_115_strict(resp_text)

        # Canonical onset/period/copies (prefer #198 exact_198 -> skyrl_suffix_8 -> jais)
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
            pre_ids = resp_ids[max(0, onset_tok - 256) : onset_tok]
            span_end = min(len(resp_ids), onset_tok + min(max(period_tok or 64, 64) * 2, 512))
            span_ids = resp_ids[onset_tok:span_end]
            pre_text = tok.decode(pre_ids, skip_special_tokens=False)
            span_text = tok.decode(span_ids, skip_special_tokens=False)
            unit_text = tok.decode(resp_ids[onset_tok : onset_tok + min(period_tok or 64, 256)], skip_special_tokens=False)
        else:
            c_on = int(det["jais_4copy_char"]["onset"] or 0)
            c_per = int(det["jais_4copy_char"]["period"] or 64)
            pre_text = resp_text[max(0, c_on - 1000) : c_on]
            span_text = resp_text[c_on : c_on + min(c_per * 4, 2000)]
            unit_text = resp_text[c_on : c_on + min(c_per, 1024)]

        cls_label, cls_reason = _classify_benign_vs_runaway(family, is_len, cheap, det, unit_text)
        if cls_label == "real_runaway_loop":
            stats["n_real"] += 1
        else:
            stats["n_benign"] += 1

        # Check whether raw archive contains stored token IDs / logprobs
        has_native_logprobs = bool(isinstance(raw_obj, dict) and ("logprobs" in raw_obj or "token_logprobs" in raw_obj))
        has_native_tok_ids = bool(
            sample.get("response_token_ids")
            or (isinstance(raw_obj, dict) and ("response_token_ids" in raw_obj or "token_ids" in raw_obj))
        )

        # Keep bounded token IDs for direct SFT2 teacher-forced replay (prompt + response up to onset+1024, max 24576)
        replay_resp_end = min(len(resp_ids), (onset_tok + 1024) if onset_tok is not None else len(resp_ids))
        full_toks = (prompt_ids + resp_ids[:replay_resp_end])[:max_store_tokens]

        records.append(
            {
                "source": f"{src_group}/{name}",
                "uri": uri,
                "checkpoint": ckpt,
                "tier": tier,
                "family": family,
                "prompt_id": f"{dataset}|{source_row}|{trial_num}",
                "task_id": str(attempt["task_id"]),
                "stop_reason": fr,
                "is_length_stop": is_len,
                "n_prompt_tokens": len(prompt_ids),
                "n_resp_tokens": n_tok,
                "onset_tok": onset_tok,
                "period_tok": period_tok,
                "period_bucket": _period_bucket(period_tok),
                "copies": copies,
                "classification": cls_label,
                "classification_reason": cls_reason,
                "detectors": det,
                "cheap_115_strict": cheap,
                "has_native_token_ids": has_native_tok_ids,
                "has_reconstructed_token_ids": bool(full_toks),
                "has_logprobs": has_native_logprobs,
                "pre_onset_window": pre_text[-1200:],
                "loop_span": span_text[:2000],
                "replay_prompt_len": min(len(prompt_ids), len(full_toks)),
                "replay_token_ids": full_toks if cls_label == "real_runaway_loop" else [],
            }
        )
    return records, stats


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory-s3", default=INVENTORY_S3)
    parser.add_argument("--tier-filter", default="all", choices=("all", "sft2_primary", "auxiliary"))
    parser.add_argument("--source-group-filter", default="all")
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--out-prefix", default=CORPUS_PREFIX)
    parser.add_argument("--shard-name", required=True)
    args = parser.parse_args()

    t0 = time.monotonic()
    ifs, ip = fs_factory.url_to_fs(args.inventory_s3)
    with ifs.open(ip, "rb") as f:
        inv = json.loads(f.read().decode("utf-8"))

    all_srcs = [s for s in inv["sources"] if s["source_group"] in ("02a_policy_evals", "198_evals_v1", "203_evals_v1")]
    if args.tier_filter != "all":
        all_srcs = [s for s in all_srcs if s["tier"] == args.tier_filter]
    if args.source_group_filter != "all":
        all_srcs = [s for s in all_srcs if s["source_group"] == args.source_group_filter]
    my_srcs = [s for i, s in enumerate(all_srcs) if i % args.num_shards == args.shard_idx]

    print(f"[collect:{args.shard_name}] scanning {len(my_srcs)}/{len(all_srcs)} eval dirs (tier={args.tier_filter})", flush=True)
    tok = download_tokenizer(MOCHI_SFT2_HF_S3, Path(f"/tmp/collect_tok_{args.shard_idx}"))

    all_recs: list[dict[str, Any]] = []
    tot_stats = Counter()
    by_ckpt = Counter()
    by_fam = Counter()
    by_bucket = Counter()
    by_det = Counter()

    for idx, entry in enumerate(my_srcs, 1):
        recs, st = _harvest_finestore_dir(entry, tok)
        all_recs.extend(recs)
        tot_stats.update(st)
        for r in recs:
            by_ckpt[(r["tier"], r["checkpoint"], r["classification"])] += 1
            by_fam[(r["family"], r["classification"])] += 1
            if r["classification"] == "real_runaway_loop":
                by_bucket[(r["tier"], r["period_bucket"])] += 1
            for dname in ("skyrl_suffix_8", "exact_198", "jais_4copy_char"):
                if r["detectors"][dname]["hit"]:
                    by_det[(dname, r["classification"])] += 1
        if idx % 10 == 0 or idx == len(my_srcs):
            print(
                f"[collect:{args.shard_name}] {idx}/{len(my_srcs)} dirs: traces={tot_stats['n_traces']} "
                f"real={tot_stats['n_real']} benign={tot_stats['n_benign']} ({time.monotonic() - t0:.1f}s)",
                flush=True,
            )

    ofs, opfx = fs_factory.url_to_fs(args.out_prefix.rstrip("/"))
    jsonl_gz = gzip.compress("\n".join(json.dumps(r) for r in all_recs).encode("utf-8"), compresslevel=5)
    with ofs.open(f"{opfx}/shards/{args.shard_name}.jsonl.gz", "wb") as f:
        f.write(jsonl_gz)

    summary = {
        "shard_name": args.shard_name,
        "tier_filter": args.tier_filter,
        "dirs_scanned": len(my_srcs),
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "totals": dict(tot_stats),
        "hits_per_Mtok": {
            dname: round(1e6 * (by_det[(dname, "real_runaway_loop")] + by_det[(dname, "benign_legitimate_repeat")]) / max(1, tot_stats["n_tokens"]), 2)
            for dname in ("skyrl_suffix_8", "exact_198", "jais_4copy_char")
        },
        "by_ckpt_class": {f"{t}|{c}|{cl}": v for (t, c, cl), v in sorted(by_ckpt.items())},
        "by_family_class": {f"{f}|{cl}": v for (f, cl), v in sorted(by_fam.items())},
        "real_by_tier_bucket": {f"{t}|{b}": v for (t, b), v in sorted(by_bucket.items())},
        "by_detector_class": {f"{d}|{cl}": v for (d, cl), v in sorted(by_det.items())},
        "out_jsonl_gz": f"{args.out_prefix.rstrip('/')}/shards/{args.shard_name}.jsonl.gz",
    }
    sum_bytes = json.dumps(summary, indent=2).encode("utf-8")
    with ofs.open(f"{opfx}/shards/{args.shard_name}_summary.json", "wb") as f:
        f.write(sum_bytes)
    print("COLLECT_SHARD_SUMMARY_BEGIN")
    print(sum_bytes.decode("utf-8"))
    print("COLLECT_SHARD_SUMMARY_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
