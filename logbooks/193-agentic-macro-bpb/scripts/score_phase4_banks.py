# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Unified GPU scorer for Phase 4 (#193 / COORD-1820).

Scores a Marin checkpoint across one or more pre-tokenized choice banks (e.g. v2, v4_bigbank,
v4_onpolicy) in a SINGLE vLLM launch, recording exact startup_seconds, per-bank scoring_seconds,
and per-bank GPU-hours. Reuses score_phase2_choices's prompt-logprob and serving primitives.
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
from marin.evaluation.model_config import load_model_config
from marin.evaluation.serving_config import inference_config_for_model
from marin.inference.iris import remote_inference

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from score_phase2_choices import (
    ALL_DOMAINS,
    MOCHI_YAML,
    REPO_ROOT,
    SCORES_JSON,
    SNOWBALL_YAML,
    TOKENIZER_REPO,
    TOKENIZER_REVISION,
    fetch_prompt_logprobs,
    sum_suffix_ll,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("amb193.score_phase4_banks")

PREREG_JSON = REPO_ROOT / "logbooks/193-agentic-macro-bpb/data/phase4_preregistration.json"


def resolve_phase4_checkpoint(checkpoint_id: str) -> tuple[Any, str, str, str, str | None]:
    """Resolve checkpoint config from december_scores.json or phase4_preregistration.json."""
    dec = json.loads(SCORES_JSON.read_text())
    spec = next((c for c in dec["checkpoints"] if c["id"] == checkpoint_id), None)
    if spec is not None:
        base_yaml = SNOWBALL_YAML if spec["family"] == "snowball" else MOCHI_YAML
        base = load_model_config(base_yaml)
        model = replace(
            base,
            name=spec["id"],
            location=spec["weights"],
            revision=spec.get("revision"),
            tokenizer=TOKENIZER_REPO,
            tokenizer_revision=TOKENIZER_REVISION,
        )
        return model, spec["family"], spec["cluster"], spec["weights"], spec.get("revision")

    prereg = json.loads(PREREG_JSON.read_text())
    held = next(
        (c for c in prereg["checkpoint_sequences"]["mochi_heldout_multistep_new"] if c["id"] == checkpoint_id),
        None,
    )
    if held is not None:
        base = load_model_config(MOCHI_YAML)
        model = replace(
            base,
            name=held["id"],
            location=held["weights"],
            revision=None,
            tokenizer=TOKENIZER_REPO,
            tokenizer_revision=TOKENIZER_REVISION,
        )
        return model, "mochi", held["cluster"], held["weights"], None

    raise ValueError(f"Unknown Phase 4 checkpoint_id: {checkpoint_id!r}")


def load_bank_questions(bank_root: str) -> list[dict[str, Any]]:
    """Load all parquet shards under <bank_root>/choices/."""
    choices_dir = prefix_join(bank_root, "choices")
    files = sorted(
        str(p) for p in StoragePath(choices_dir).ls() if str(p).endswith(".parquet")
    )
    if not files:
        raise FileNotFoundError(f"No parquet files found under {choices_dir}")
    rows: list[dict[str, Any]] = []
    for fpath in files:
        with StoragePath(fpath).open("rb") as f:
            part = pq.read_table(f).to_pylist()
        rows.extend(part)
        logger.info("Loaded %s: %d rows", fpath.split("/")[-1], len(part))
    rows.sort(key=lambda r: -int(r.get("prefix_tokens") or len(r["prefix_ids"])))
    return rows


def score_pretokenized_question(
    client: httpx.Client,
    base_url: str,
    model_id: str,
    q: dict[str, Any],
    *,
    max_seq_len: int,
) -> dict[str, Any]:
    """Score all pre-tokenized Marin choices for one question sequentially (maximizing prefix cache)."""
    prefix_ids: list[int] = q["prefix_ids"]
    all_cids: list[list[int]] = q["choice_ids"]
    n_choices = len(all_cids)
    choice_lls: list[float] = []
    choice_toks: list[int] = []
    tot_tokens = 0
    for cids in all_cids:
        p_trim = prefix_ids
        if len(p_trim) + len(cids) + 4 > max_seq_len:
            p_trim = p_trim[-(max_seq_len - len(cids) - 4) :]
        full_ids = p_trim + cids
        plp = fetch_prompt_logprobs(client, base_url, model_id, full_ids)
        ll, n_tok = sum_suffix_ll(plp, full_ids, len(p_trim))
        choice_lls.append(ll)
        choice_toks.append(n_tok)
        tot_tokens += len(full_ids)

    return {
        "question_id": q["question_id"],
        "bank": q.get("bank", "v2"),
        "domain": q["domain"],
        "split": q.get("split", "all"),
        "pool_task_key": q.get("pool_task_key", ""),
        "is_primary": bool(q.get("is_primary", True)),
        "is_decisive": bool(q.get("is_decisive", True)),
        "kind": q.get("kind", "tool_call"),
        "turn_frac": float(q.get("turn_frac", 0.5)),
        "turn_third": q.get("turn_third", "mid"),
        "prefix_tokens": int(q.get("prefix_tokens") or len(prefix_ids)),
        "gold_index": int(q["gold_index"]),
        "scored_indices": list(range(n_choices)),
        "choice_lls": choice_lls,
        "choice_tokens": choice_toks,
        "choice_bytes": [int(b) for b in q["choice_bytes"]],
        "choice_tiers": list(q["choice_tiers"]),
        "choice_tier_ranks": [int(r) for r in q["choice_tier_ranks"]],
        "scored_tokens": tot_tokens,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a Marin checkpoint on one or more Phase 4 banks.")
    parser.add_argument("--checkpoint-id", required=True)
    parser.add_argument("--model-name", default=None, help="Output model id (defaults to checkpoint-id)")
    parser.add_argument("--target-cluster", default=None)
    parser.add_argument(
        "--bank",
        action="append",
        required=True,
        help="Repeatable spec: <bank_name>=<dataset_s3_root>=<output_json_s3_path>",
    )
    parser.add_argument("--priority", choices=("interactive", "batch"), default="interactive")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    configure_coreweave_s3()
    model, family, default_cluster, weights, revision = resolve_phase4_checkpoint(args.checkpoint_id)
    model_id = args.model_name or args.checkpoint_id
    target_cluster = args.target_cluster or default_cluster
    priority_val = (
        job_pb2.PRIORITY_BAND_INTERACTIVE if args.priority == "interactive" else job_pb2.PRIORITY_BAND_BATCH
    )
    max_seq_len = int(getattr(model.serve, "max_model_len", None) or 32768)

    bank_specs: list[tuple[str, str, str, list[dict[str, Any]]]] = []
    for raw in args.bank:
        parts = raw.split("=")
        if len(parts) != 3:
            raise ValueError(f"Expected --bank name=dataset_root=output_path, got {raw!r}")
        bname, broot, bout = parts
        if args.skip_existing and StoragePath(bout).exists():
            logger.info("Skipping existing output %s for bank %s", bout, bname)
            continue
        qs = load_bank_questions(broot)
        bank_specs.append((bname, broot, bout, qs))

    if not bank_specs:
        logger.info("All requested banks already exist for %s; exiting cleanly.", model_id)
        return

    accelerator = replace(
        MARIN_EVAL_HARDWARE.select(model, default_platform(model), None),
        target_cluster=target_cluster,
    )
    inference = inference_config_for_model(
        model,
        accelerator,
        env_vars={},
        priority=priority_val,
        api_model=model.name,
        secret_refs=("secret/tasks/users/me/hf",),
    )
    total_gpus = accelerator.gpu_count * (
        inference.iris.serving_geometry.task_count if inference.iris.serving_geometry is not None else 1
    )
    gpu_type = accelerator.gpu_type

    t0 = time.time()
    with remote_inference(inference) as session:
        session.wait_until_ready()
        startup_seconds = time.time() - t0
        endpoint = session.model.endpoint
        base_url = endpoint.base_url.rstrip("/")
        api_model_name = endpoint.model
        logger.info(
            "Server ready at %s in %.1fs (model=%s, cluster=%s, %dx%s)",
            base_url,
            startup_seconds,
            model_id,
            target_cluster,
            total_gpus,
            gpu_type,
        )

        limits = httpx.Limits(max_connections=args.concurrency + 8, max_keepalive_connections=args.concurrency + 4)
        with httpx.Client(limits=limits, timeout=600.0) as client:
            for bname, broot, bout, qs in bank_specs:
                t_b0 = time.time()
                results: list[dict[str, Any]] = []
                failed: list[dict[str, str]] = []
                with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                    futs = {
                        pool.submit(
                            score_pretokenized_question,
                            client,
                            base_url,
                            api_model_name,
                            q,
                            max_seq_len=max_seq_len,
                        ): q["question_id"]
                        for q in qs
                    }
                    done = 0
                    for fut in as_completed(futs):
                        qid = futs[fut]
                        try:
                            results.append(fut.result())
                        except Exception as exc:
                            logger.error("[%s] Failed %s: %s", bname, qid, exc)
                            failed.append({"question_id": qid, "error": str(exc)})
                        done += 1
                        if done % 250 == 0 or done == len(futs):
                            logger.info(
                                "[%s] Scored %d/%d (%.1fs, failed=%d)",
                                bname,
                                done,
                                len(futs),
                                time.time() - t_b0,
                                len(failed),
                            )

                scoring_seconds = time.time() - t_b0
                if len(failed) > max(10, int(0.05 * len(qs))):
                    raise RuntimeError(f"[{bname}] Too many failures ({len(failed)}/{len(qs)}) for {model_id}")

                total_tokens = sum(int(r["scored_tokens"]) for r in results)
                out_doc = {
                    "version": f"v4_{bname}" if bname != "v2" else "v2_phase2_choices",
                    "bank": bname,
                    "model_id": model_id,
                    "catalog_name": model.name,
                    "family": family,
                    "weights": weights,
                    "revision": revision,
                    "target_cluster": target_cluster,
                    "dataset_root": broot,
                    "is_marin_tokenizer": True,
                    "used_chat_template": True,
                    "n_scored": len(results),
                    "n_failed": len(failed),
                    "failed": failed[:50],
                    "timing": {
                        "startup_seconds": round(startup_seconds, 1),
                        "scoring_seconds": round(scoring_seconds, 1),
                        "total_seconds_standalone_est": round(startup_seconds + scoring_seconds, 1),
                        "gpu_type": gpu_type,
                        "total_gpus": total_gpus,
                        "scoring_gpu_hours": round(scoring_seconds * total_gpus / 3600.0, 4),
                        "standalone_gpu_hours": round((startup_seconds + scoring_seconds) * total_gpus / 3600.0, 4),
                        "tokens_scored": total_tokens,
                    },
                    "questions": results,
                }
                StoragePath(bout).write_text(json.dumps(out_doc))
                logger.info(
                    "Wrote %s [%s]: %d scored (%d failed), %.1fM tok, scoring=%.1fs (%.4f GPU-hr, standalone=%.4f GPU-hr)",
                    bout,
                    bname,
                    len(results),
                    len(failed),
                    total_tokens / 1e6,
                    scoring_seconds,
                    out_doc["timing"]["scoring_gpu_hours"],
                    out_doc["timing"]["standalone_gpu_hours"],
                )


if __name__ == "__main__":
    main()
