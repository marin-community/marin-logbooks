# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""CPU harvester for public Hugging Face `open-athena/mochi-*` trace datasets (#203 loop-collect).

Streams parquet/jsonl files from each public HF dataset inside an in-region CPU job on cw-us-east-08a,
tokenizes with the Mochi SFT2 tokenizer when native token IDs are absent (flagged explicitly),
runs all three detectors + benign/runaway classifier, and writes auxiliary records to 08a S3.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import rigging.filesystem.factory as fs_factory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from classifier import classify_benign_vs_runaway, period_bucket
from detectors_3way import cheap_115_strict, run_all_detectors
from inventory import HF_OPEN_ATHENA_TRACE_DATASETS
from tok_helpers import MOCHI_SFT2_HF_S3, build_pre_onset_and_replay, download_tokenizer

SHARDS_PREFIX = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/loop-corpus/shards_v2"


def _extract_row_fields(row: dict[str, Any]) -> tuple[str, str, list[int], list[int], str, str, list[float] | None]:
    """Extract (prompt_text, resp_text, prompt_ids, resp_ids, stop_reason, family, logprobs)."""
    fam = str(
        row.get("family")
        or row.get("benchmark")
        or row.get("dataset")
        or row.get("task_source")
        or row.get("source")
        or "hf_mochi_rl"
    )
    stop_reason = str(row.get("stop_reason") or row.get("finish_reason") or "unknown")
    prompt_ids = [int(t) for t in (row.get("prompt_token_ids") or [])]
    resp_ids = [int(t) for t in (row.get("response_token_ids") or row.get("token_ids") or [])]

    lps = row.get("logprobs") or row.get("token_logprobs")
    if isinstance(lps, list) and lps:
        try:
            lps = [float(x) for x in lps]
        except (TypeError, ValueError):
            lps = None
    else:
        lps = None

    prompt_text = str(row.get("prompt") or row.get("prompt_text") or row.get("question") or "")
    resp_text = str(
        row.get("response")
        or row.get("response_text")
        or row.get("completion")
        or row.get("output")
        or row.get("assistant_text")
        or row.get("text")
        or ""
    )

    # Check messages / conversations arrays if direct text fields are empty
    if not resp_text:
        msgs = row.get("messages") or row.get("conversation") or row.get("conversations")
        if isinstance(msgs, str):
            try:
                msgs = json.loads(msgs)
            except ValueError:
                msgs = None
        if isinstance(msgs, list):
            parts: list[str] = []
            p_parts: list[str] = []
            for m in msgs:
                if not isinstance(m, dict):
                    continue
                role = str(m.get("role") or m.get("from") or "").lower()
                content = str(m.get("content") or m.get("value") or "")
                reasoning = str(m.get("reasoning_content") or m.get("reasoning") or "")
                if role in ("assistant", "gpt", "model"):
                    if reasoning and content:
                        parts.append(f"<think>\n{reasoning}\n</think>\n{content}")
                    elif reasoning:
                        parts.append(f"<think>\n{reasoning}")
                    elif content:
                        parts.append(content)
                elif content:
                    p_parts.append(content)
            if parts:
                resp_text = "\n\n".join(parts)
            if not prompt_text and p_parts:
                prompt_text = "\n\n".join(p_parts)

    return prompt_text, resp_text, prompt_ids, resp_ids, stop_reason, fam, lps


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-prefix", default=SHARDS_PREFIX)
    parser.add_argument("--shard-name", default="hf_open_athena")
    parser.add_argument("--max-rows-per-dataset", type=int, default=15000)
    args = parser.parse_args()

    from datasets import load_dataset

    t0 = time.monotonic()
    tok = download_tokenizer(MOCHI_SFT2_HF_S3, Path(f"/tmp/loopcollect_hf_tok_{args.shard_name}"))

    all_recs: list[dict[str, Any]] = []
    tot_stats = Counter()
    by_repo = {}

    for repo in HF_OPEN_ATHENA_TRACE_DATASETS:
        short = repo.split("/")[-1]
        ckpt = (
            "mochi-micro210"
            if "micro210" in short
            else ("mochi-rl-105-115" if ("105" in short or "115" in short or "loop-judge" in short) else f"hf-{short}")
        )
        st = Counter()
        try:
            ds = load_dataset(repo, split="train", streaming=True)
        except Exception as e:
            print(f"[harvest_hf] Skipping {repo} (load failed): {e}", flush=True)
            st["n_errors"] += 1
            by_repo[repo] = dict(st)
            continue

        try:
            for row_i, row in enumerate(ds):
                if row_i >= args.max_rows_per_dataset:
                    break
                if not isinstance(row, dict):
                    continue
                prompt_text, resp_text, prompt_ids, resp_ids, fr, fam, lps = _extract_row_fields(row)
                if not resp_text and not resp_ids:
                    continue
                has_native_ids = bool(resp_ids)
                if not resp_ids:
                    resp_ids = [int(t) for t in tok(resp_text, add_special_tokens=False)["input_ids"]]
                if not resp_text:
                    resp_text = tok.decode(resp_ids, skip_special_tokens=False)
                if not prompt_ids and prompt_text:
                    prompt_ids = [int(t) for t in tok(prompt_text[:16000], add_special_tokens=True)["input_ids"]]

                st["n_turns"] += 1
                st["n_tokens"] += len(resp_ids)

                det = run_all_detectors(resp_ids, resp_text)
                if not (
                    det["skyrl_suffix_8"]["hit"]
                    or det["skyrl_suffix_4"]["hit"]
                    or det["exact_198"]["hit"]
                    or det["jais_4copy_char"]["hit"]
                ):
                    continue
                st["n_any_hit"] += 1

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
                    st["n_real"] += 1
                else:
                    st["n_benign"] += 1

                onset_lp: list[float] = []
                onset_lp_offset = 0
                if lps:
                    oi = onset_tok if onset_tok is not None else 0
                    lo = max(0, oi - 64)
                    hi = min(len(lps), oi + 192)
                    onset_lp_offset = lo
                    onset_lp = [round(float(x), 4) for x in lps[lo:hi]]

                prompt_id = str(row.get("id") or row.get("task_id") or row.get("rollout_id") or f"{short}:{row_i}")
                rec_key = f"auxiliary|{ckpt}|{fam}|{prompt_id}|{onset_tok}|{period_tok}"
                record_id = hashlib.sha1(rec_key.encode("utf-8")).hexdigest()[:16]

                all_recs.append(
                    {
                        "record_id": record_id,
                        "source": f"hf_open_athena/{short}",
                        "uri": f"hf://datasets/{repo}",
                        "checkpoint": ckpt,
                        "checkpoint_tier": "auxiliary",
                        "policy_step": row.get("policy_step") if isinstance(row.get("policy_step"), int) else None,
                        "family": fam,
                        "prompt_id": prompt_id,
                        "task_id": str(row.get("task_id") or prompt_id),
                        "turn_idx": 0,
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
                        "has_native_token_ids": has_native_ids,
                        "has_reconstructed_token_ids": bool(span_info["replay_token_ids"]),
                        "has_logprobs": bool(lps),
                        "onset_logprobs_offset": onset_lp_offset,
                        "onset_logprobs": onset_lp,
                        "pre_onset_n_tokens": span_info["pre_onset_n_tokens"],
                        "pre_onset_token_ids": span_info["pre_onset_token_ids"],
                        "pre_onset_window": span_info["pre_onset_window"],
                        "loop_span": span_info["loop_span"],
                        "replay_prompt_len": span_info["replay_prompt_len"],
                        "replay_onset_resp_offset": span_info["replay_onset_resp_offset"],
                        "replay_token_ids": span_info["replay_token_ids"],
                        "prompt_text": prompt_text[:8000],
                        "response_text_prefix": resp_text[:4000],
                    }
                )
        except Exception as e:
            print(f"[harvest_hf] Stream error on {repo}: {e}", flush=True)
            st["n_errors"] += 1

        tot_stats.update(st)
        by_repo[repo] = dict(st)
        print(
            f"[harvest_hf] {repo}: turns={st['n_turns']} real={st['n_real']} benign={st['n_benign']} err={st['n_errors']}",
            flush=True,
        )

    ofs, opfx = fs_factory.url_to_fs(args.out_prefix.rstrip("/"))
    jsonl_gz = gzip.compress("\n".join(json.dumps(r) for r in all_recs).encode("utf-8"), compresslevel=5)
    out_jsonl = f"{args.out_prefix.rstrip('/')}/{args.shard_name}.jsonl.gz"
    with ofs.open(f"{opfx}/{args.shard_name}.jsonl.gz", "wb") as f:
        f.write(jsonl_gz)

    summary = {
        "shard_name": args.shard_name,
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "totals": dict(tot_stats),
        "by_repo": by_repo,
        "out_jsonl_gz": out_jsonl,
    }
    sum_bytes = json.dumps(summary, indent=2).encode("utf-8")
    with ofs.open(f"{opfx}/{args.shard_name}_summary.json", "wb") as f:
        f.write(sum_bytes)
    print("HARVEST_HF_SUMMARY_BEGIN")
    print(sum_bytes.decode("utf-8"))
    print("HARVEST_HF_SUMMARY_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
