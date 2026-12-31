# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score Mochiko ladder checkpoints (d512-d1536 x ctx4k/16k/65k/262k/sft) on:
  1. Paloma macro BPB (16 subsets, <=4096 tok windows — identical to Phase 3)
  2. Uncheatable-eval macro BPB (7 subsets, <=4096 tok windows — identical to Phase 3)
  3. C10_plain at matched 4K context (max_prefix_tokens=3072, all 20 checkpoints)
  4. C10_plain at Phase 3 16K context (max_prefix_tokens=14336, all ctx16k/65k/262k/sft)
  5. Templated C10 (MARIN_CHAT_TEMPLATE nothink, 16K context, on SFT checkpoints)

Reuses score_phase3_all.py & score_phase2_choices.py scoring primitives verbatim so
every score is directly comparable to marin-mochi-base and mochi-sft-400407 (#193).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any

import httpx
from iris.rpc import job_pb2
import pyarrow.parquet as pq
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.evaluation.fleet import MARIN_EVAL_HARDWARE
from marin.evaluation.hardware import default_platform
from marin.evaluation.model_config import ModelConfig, ResourceHint, ServeConfig
from marin.evaluation.serving_config import inference_config_for_model
from marin.inference.iris import remote_inference

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_phase2_variants import (
    FIVE_REAL_DOMAINS,
    select_candidate_positions,
)
from score_phase2_choices import (
    TOKENIZER_REPO,
    TOKENIZER_REVISION,
    fetch_prompt_logprobs,
    sum_suffix_ll,
)
from score_phase3_all import (
    probe_tokenizer_bos,
    score_c10_plain_question,
    score_perplexity_suite,
    summarize_c10_plain,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger("amb193.score_mochiko")

# Canonical 4x5 Mochiko HF-BF16 export table (marin#13190 & logbooks#67).
MOCHIKO_CHECKPOINTS: dict[str, dict[str, Any]] = {
    # d512
    "mochiko-d512-ctx4k": {"size": "d512", "stage": "ctx4k", "step": 3930, "max_ctx": 4096, "s3": "s3://marin-us-east-02a/marin/exports/grug/mochiko/d512-ctx4k-step3930/hf-bf16"},
    "mochiko-d512-ctx16k": {"size": "d512", "stage": "ctx16k", "step": 5083, "max_ctx": 16384, "s3": "s3://marin-us-east-02a/marin/exports/grug/mochiko/d512-ctx16k-step5083/hf-bf16"},
    "mochiko-d512-ctx65k": {"size": "d512", "stage": "ctx65k", "step": 5267, "max_ctx": 65536, "s3": "s3://marin-us-east-02a/marin/exports/grug/mochiko/d512-ctx65k-step5267/hf-bf16"},
    "mochiko-d512-ctx262k": {"size": "d512", "stage": "ctx262k", "step": 5300, "max_ctx": 262144, "s3": "s3://marin-us-east-02a/marin/exports/grug/mochiko/d512-ctx262k-step5300/hf-bf16"},
    "mochiko-d512-sft": {"size": "d512", "stage": "sft", "step": 5384, "max_ctx": 262144, "s3": "s3://marin-us-east-02a/marin/exports/grug/mochiko/d512-sft-step5384/hf-bf16"},
    # d768
    "mochiko-d768-ctx4k": {"size": "d768", "stage": "ctx4k", "step": 11420, "max_ctx": 4096, "s3": "s3://marin-us-east-02a/marin/exports/grug/mochiko/d768-ctx4k-step11420/hf-bf16"},
    "mochiko-d768-ctx16k": {"size": "d768", "stage": "ctx16k", "step": 14769, "max_ctx": 16384, "s3": "s3://marin-us-east-02a/marin/exports/grug/mochiko/d768-ctx16k-step14769/hf-bf16"},
    "mochiko-d768-ctx65k": {"size": "d768", "stage": "ctx65k", "step": 15303, "max_ctx": 65536, "s3": "s3://marin-us-east-02a/marin/exports/grug/mochiko/d768-ctx65k-step15303/hf-bf16"},
    "mochiko-d768-ctx262k": {"size": "d768", "stage": "ctx262k", "step": 15398, "max_ctx": 262144, "s3": "s3://marin-us-east-02a/marin/exports/grug/mochiko/d768-ctx262k-step15398/hf-bf16"},
    "mochiko-d768-sft": {"size": "d768", "stage": "sft", "step": 15642, "max_ctx": 262144, "s3": "s3://marin-us-east-02a/marin/exports/grug/mochiko/d768-sft-step15642/hf-bf16"},
    # d1024
    "mochiko-d1024-ctx4k": {"size": "d1024", "stage": "ctx4k", "step": 30552, "max_ctx": 4096, "s3": "s3://marin-us-east-02a/marin/exports/grug/mochiko/d1024-ctx4k-step30552/hf-bf16"},
    "mochiko-d1024-ctx16k": {"size": "d1024", "stage": "ctx16k", "step": 39512, "max_ctx": 16384, "s3": "s3://marin-us-east-02a/marin/exports/grug/mochiko/d1024-ctx16k-step39512/hf-bf16"},
    "mochiko-d1024-ctx65k": {"size": "d1024", "stage": "ctx65k", "step": 40941, "max_ctx": 65536, "s3": "s3://marin-us-east-02a/marin/exports/grug/mochiko/d1024-ctx65k-step40941/hf-bf16"},
    "mochiko-d1024-ctx262k": {"size": "d1024", "stage": "ctx262k", "step": 41195, "max_ctx": 262144, "s3": "s3://marin-us-east-02a/marin/exports/grug/mochiko/d1024-ctx262k-step41195/hf-bf16"},
    "mochiko-d1024-sft": {"size": "d1024", "stage": "sft", "step": 41848, "max_ctx": 262144, "s3": "s3://marin-us-east-02a/marin/exports/grug/mochiko/d1024-sft-step41848/hf-bf16"},
    # d1536
    "mochiko-d1536-ctx4k": {"size": "d1536", "stage": "ctx4k", "step": 90767, "max_ctx": 4096, "s3": "s3://marin-us-east-02a/marin/exports/grug/mochiko/d1536-ctx4k-step90767/hf-bf16"},
    "mochiko-d1536-ctx16k": {"size": "d1536", "stage": "ctx16k", "step": 117386, "max_ctx": 16384, "s3": "s3://marin-us-east-02a/marin/exports/grug/mochiko/d1536-ctx16k-step117386/hf-bf16"},
    "mochiko-d1536-ctx65k": {"size": "d1536", "stage": "ctx65k", "step": 121631, "max_ctx": 65536, "s3": "s3://marin-us-east-02a/marin/exports/grug/mochiko/d1536-ctx65k-step121631/hf-bf16"},
    "mochiko-d1536-ctx262k": {"size": "d1536", "stage": "ctx262k", "step": 122385, "max_ctx": 262144, "s3": "s3://marin-us-east-02a/marin/exports/grug/mochiko/d1536-ctx262k-step122385/hf-bf16"},
    "mochiko-d1536-sft": {"size": "d1536", "stage": "sft", "step": 124326, "max_ctx": 262144, "s3": "s3://marin-us-east-02a/marin/exports/grug/mochiko/d1536-sft-step124326/hf-bf16"},
}

COMPILATION_CONFIG = json.dumps(
    {
        "cudagraph_mode": "PIECEWISE",
        "splitting_ops": [
            "vllm::unified_attention_with_output",
            "vllm::unified_kv_cache_update",
            "vllm::grug_moe_short_conv",
        ],
    },
    separators=(",", ":"),
)


def build_mochiko_model_config(ckpt_id: str, meta: dict[str, Any]) -> ModelConfig:
    serve_max_len = min(16384, int(meta["max_ctx"]))
    mem = "96g" if meta["size"] == "d1536" else "64g"
    return ModelConfig(
        name=ckpt_id,
        location=meta["s3"],
        revision=None,
        apply_chat_template=False,
        tokenizer=TOKENIZER_REPO,
        tokenizer_revision=TOKENIZER_REVISION,
        resource_hint=ResourceHint(gpu={"H100": 1}, memory=mem),
        serve=ServeConfig(
            hf_hub_disable_xet=True,
            tensor_parallel_size=1,
            data_parallel_size=1,
            max_model_len=serve_max_len,
            max_num_batched_tokens=min(8192, serve_max_len),
            max_num_seqs=32,
            auto_overrides=False,
            vllm_extra_args=(f"--compilation-config={COMPILATION_CONFIG}",),
        ),
    )


def score_c10_plain_batch(
    client: httpx.Client,
    base_url: str,
    api_model_name: str,
    questions: list[dict[str, Any]],
    *,
    max_prefix_tokens: int,
    max_seq_len: int,
    explicit_bos_id: int | None,
    concurrency: int,
) -> tuple[list[dict[str, Any]], list[dict[str, str]], dict[str, Any]]:
    results: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = {
            pool.submit(
                score_c10_plain_question,
                client,
                base_url,
                api_model_name,
                q,
                max_prefix_tokens=max_prefix_tokens,
                max_seq_len=max_seq_len,
                explicit_bos_id=explicit_bos_id,
            ): q["question_id"]
            for q in questions
        }
        for idx, fut in enumerate(as_completed(futs), 1):
            qid = futs[fut]
            try:
                res = fut.result()
                res.pop("_sample_prefix_tail", None)
                res.pop("_sample_gold_text", None)
                results.append(res)
            except Exception as e:
                failed.append({"question_id": qid, "error": str(e)[:200]})
            if idx % 200 == 0 or idx == len(futs):
                logger.info(
                    "C10_plain@%d: %d/%d done (%d failed)",
                    max_prefix_tokens,
                    idx,
                    len(futs),
                    len(failed),
                )
    results.sort(key=lambda r: r["question_id"])
    return results, failed, summarize_c10_plain(results)


def score_c10_chat_question(
    client: httpx.Client,
    base_url: str,
    api_model_name: str,
    q: dict[str, Any],
    *,
    max_seq_len: int,
) -> dict[str, Any]:
    gold_orig = int(q["gold_index"])
    tiers = list(q["choice_tiers"])
    tier_ranks = list(q["choice_tier_ranks"])
    sel_orig = select_candidate_positions(gold_orig, tiers, tier_ranks, k=6, pool="hard_only")
    prefix_ids: list[int] = list(q["prefix_ids"])
    all_cids: list[list[int]] = q["choice_ids"]
    all_cbytes: list[int] = list(q["choice_bytes"])

    choice_lls: list[float] = []
    choice_bytes: list[int] = []
    choice_tokens: list[int] = []
    scored_tokens = 0
    for orig_idx in sel_orig:
        cids = list(all_cids[orig_idx])
        p_trim = prefix_ids
        if len(p_trim) + len(cids) + 4 > max_seq_len:
            p_trim = p_trim[-(max_seq_len - len(cids) - 4) :]
        full_ids = p_trim + cids
        plp = fetch_prompt_logprobs(client, base_url, api_model_name, full_ids)
        ll, n_tok = sum_suffix_ll(plp, full_ids, len(p_trim))
        choice_lls.append(round(ll, 6))
        choice_bytes.append(max(1, int(all_cbytes[orig_idx])))
        choice_tokens.append(int(n_tok))
        scored_tokens += len(full_ids)

    return {
        "question_id": q["question_id"],
        "domain": q["domain"],
        "split": q["split"],
        "gold_index": gold_orig,
        "scored_indices": sel_orig,
        "choice_lls": choice_lls,
        "choice_bytes": choice_bytes,
        "choice_tokens": choice_tokens,
        "scored_tokens": scored_tokens,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score one Mochiko checkpoint on Paloma + Uncheatable + C10_plain (+ C10 chat on SFT)."
    )
    parser.add_argument("--checkpoint-id", required=True, choices=sorted(MOCHIKO_CHECKPOINTS.keys()))
    parser.add_argument("--target-cluster", default="cw-us-east-02a")
    parser.add_argument("--ppl-corpus-root", required=True)
    parser.add_argument("--choices-dataset-root", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--priority", choices=("interactive", "batch"), default="interactive")
    parser.add_argument("--concurrency", type=int, default=16)
    args = parser.parse_args()

    configure_coreweave_s3()
    ckpt_id = args.checkpoint_id
    meta = MOCHIKO_CHECKPOINTS[ckpt_id]
    model = build_mochiko_model_config(ckpt_id, meta)
    serve_max_len = int(model.serve.max_model_len)
    priority_val = job_pb2.PRIORITY_BAND_INTERACTIVE if args.priority == "interactive" else job_pb2.PRIORITY_BAND_BATCH

    ppl_manifest = json.loads(StoragePath(prefix_join(args.ppl_corpus_root, "manifest.json")).read_text())
    c10_questions: list[dict[str, Any]] = []
    for d in FIVE_REAL_DOMAINS:
        path = prefix_join(args.choices_dataset_root, f"choices/{d}.parquet")
        with StoragePath(path).open("rb") as f:
            rows = pq.read_table(f).to_pylist()
        c10_questions.extend([r for r in rows if r.get("is_decisive", True) and r.get("turn_third") in ("mid", "late")])
    c10_questions.sort(key=lambda r: -int(r["prefix_tokens"]))
    logger.info("Loaded %d C10 questions for %s (serve_max_len=%d)", len(c10_questions), ckpt_id, serve_max_len)

    accelerator = replace(
        MARIN_EVAL_HARDWARE.select(model, default_platform(model), None),
        target_cluster=args.target_cluster,
    )
    inference = inference_config_for_model(
        model,
        accelerator,
        env_vars={},
        priority=priority_val,
        api_model=ckpt_id,
        secret_refs=("secret/tasks/users/me/hf",),
    )

    t0 = time.time()
    with remote_inference(inference) as session:
        session.wait_until_ready()
        startup_s = time.time() - t0
        base_url = session.model.endpoint.base_url.rstrip("/")
        api_model_name = session.model.endpoint.model
        logger.info("Ready %s in %.1fs at %s", ckpt_id, startup_s, base_url)

        limits = httpx.Limits(max_connections=args.concurrency + 8, max_keepalive_connections=args.concurrency + 4)
        with httpx.Client(limits=limits, timeout=600.0) as client:
            has_auto_bos, anchor_id, explicit_bos_id, explicit_bos_token = probe_tokenizer_bos(
                client, base_url, api_model_name, weights=TOKENIZER_REPO, revision=TOKENIZER_REVISION
            )

            t_ppl = time.time()
            paloma_out = score_perplexity_suite(
                client,
                base_url,
                api_model_name,
                args.ppl_corpus_root,
                ppl_manifest,
                "paloma",
                has_auto_bos=has_auto_bos,
                anchor_id=anchor_id,
                concurrency=args.concurrency,
                max_window_tokens=min(4096, serve_max_len),
            )
            uncheatable_out = score_perplexity_suite(
                client,
                base_url,
                api_model_name,
                args.ppl_corpus_root,
                ppl_manifest,
                "uncheatable",
                has_auto_bos=has_auto_bos,
                anchor_id=anchor_id,
                concurrency=args.concurrency,
                max_window_tokens=min(4096, serve_max_len),
            )
            ppl_s = time.time() - t_ppl
            logger.info(
                "PPL done (%.1fs): paloma=%.5f, uncheatable=%.5f",
                ppl_s,
                paloma_out["macro_bpb"],
                uncheatable_out["macro_bpb"],
            )

            # Matched-4K C10_plain (3072 prefix) on ALL 20 checkpoints
            t_c3 = time.time()
            c3_res, c3_fail, c3_sum = score_c10_plain_batch(
                client,
                base_url,
                api_model_name,
                c10_questions,
                max_prefix_tokens=3072,
                max_seq_len=min(4096, serve_max_len),
                explicit_bos_id=explicit_bos_id,
                concurrency=args.concurrency,
            )
            c3_s = time.time() - t_c3

            # Phase-3-matched 16K C10_plain (14336 prefix) on ctx16k / ctx65k / ctx262k / sft
            c14_sum = None
            c14_fail: list[dict[str, str]] = []
            c14_s = 0.0
            if serve_max_len >= 16384:
                t_c14 = time.time()
                _, c14_fail, c14_sum = score_c10_plain_batch(
                    client,
                    base_url,
                    api_model_name,
                    c10_questions,
                    max_prefix_tokens=14336,
                    max_seq_len=16384,
                    explicit_bos_id=explicit_bos_id,
                    concurrency=args.concurrency,
                )
                c14_s = time.time() - t_c14

            # Templated C10 (MARIN_CHAT_TEMPLATE nothink, pre-tokenized Marin IDs) on SFT checkpoints
            c10_chat_sum = None
            c10_chat_fail: list[dict[str, str]] = []
            c10_chat_s = 0.0
            if meta["stage"] == "sft":
                t_cc = time.time()
                cc_res: list[dict[str, Any]] = []
                with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                    futs = {
                        pool.submit(
                            score_c10_chat_question,
                            client,
                            base_url,
                            api_model_name,
                            q,
                            max_seq_len=16384,
                        ): q["question_id"]
                        for q in c10_questions
                    }
                    for fut in as_completed(futs):
                        qid = futs[fut]
                        try:
                            cc_res.append(fut.result())
                        except Exception as e:
                            c10_chat_fail.append({"question_id": qid, "error": str(e)[:200]})
                c10_chat_sum = summarize_c10_plain(cc_res)
                c10_chat_s = time.time() - t_cc

    total_s = time.time() - t0
    payload = {
        "checkpoint_id": ckpt_id,
        "size": meta["size"],
        "stage": meta["stage"],
        "step": meta["step"],
        "max_ctx": meta["max_ctx"],
        "serve_max_len": serve_max_len,
        "weights": meta["s3"],
        "tokenizer_probe": {
            "has_auto_bos": has_auto_bos,
            "anchor_id": anchor_id,
            "explicit_bos_id": explicit_bos_id,
            "explicit_bos_token": explicit_bos_token,
        },
        "paloma": paloma_out,
        "uncheatable": uncheatable_out,
        "c10_plain_4k": {
            "summary": c3_sum,
            "n_scored": len(c3_res),
            "n_failed": len(c3_fail),
        },
        "c10_plain_16k": {
            "summary": c14_sum,
            "n_failed": len(c14_fail),
        }
        if c14_sum is not None
        else None,
        "c10_chat_16k": {
            "summary": c10_chat_sum,
            "n_failed": len(c10_chat_fail),
        }
        if c10_chat_sum is not None
        else None,
        "timing": {
            "startup_seconds": round(startup_s, 1),
            "ppl_seconds": round(ppl_s, 1),
            "c10_plain_4k_seconds": round(c3_s, 1),
            "c10_plain_16k_seconds": round(c14_s, 1),
            "c10_chat_16k_seconds": round(c10_chat_s, 1),
            "total_seconds": round(total_s, 1),
            "gpu_type": "H100",
            "total_gpus": 1,
            "gpu_hours": round(total_s / 3600.0, 4),
        },
    }
    StoragePath(args.output_path).write_text(json.dumps(payload, indent=2) + "\n")
    logger.info(
        "DONE %s in %.1fs (%.3f H100-hr) | paloma=%.5f unch=%.5f c10p_4k=%.5f c10p_16k=%s c10_chat=%s",
        ckpt_id,
        total_s,
        total_s / 3600.0,
        paloma_out["macro_bpb"],
        uncheatable_out["macro_bpb"],
        c3_sum["full"]["c10_plain_zbits"],
        c14_sum["full"]["c10_plain_zbits"] if c14_sum else "n/a",
        c10_chat_sum["full"]["c10_plain_zbits"] if c10_chat_sum else "n/a",
    )


if __name__ == "__main__":
    main()
