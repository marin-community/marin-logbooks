# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Unified Phase 3 scorer: Paloma macro BPB (16 subsets), Uncheatable-eval BPB (7 subsets),
and template-free plain-text C10_plain (827 mid+late 5-domain questions, K=6 hard) in one vLLM session (#193).

Supports:
  1. --checkpoint-id <id>   Marin Snowball/Mochi post-trained checkpoint from december_scores.json
  2. --model-yaml <path>    External post-trained model YAML (Phase 2 setup)
  3. --base-id <id>         Pre-registered base checkpoint from phase3_preregistration.json (serves with
                            twin YAML architecture, apply_chat_template=False, no tool/reasoning parsers)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
import json
import logging
import math
from pathlib import Path
import sys
import time
from typing import Any

import httpx
from huggingface_hub import hf_hub_download
import numpy as np
import pyarrow.parquet as pq
from iris.rpc import job_pb2
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.evaluation.fleet import MARIN_EVAL_HARDWARE
from marin.evaluation.hardware import default_platform
from marin.evaluation.model_config import load_model_config
from marin.evaluation.serving_config import inference_config_for_model
from marin.inference.iris import remote_inference
from marin.inference.vllm_release import load_vllm_gpu_release

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_phase2_variants import (
    FIVE_REAL_DOMAINS,
    item_bootstrap_sd,
    score_single_question_metric,
    select_candidate_positions,
)
from score_phase2_choices import (
    MOCHI_YAML,
    SNOWBALL_YAML,
    TOKENIZER_REVISION,
    TOKENIZER_REPO,
    fetch_prompt_logprobs,
    load_marin_checkpoint_model,
    sum_suffix_ll,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger("amb193.score_phase3_all")

REPO_ROOT = Path(__file__).resolve().parents[3]
PREREG_JSON = REPO_ROOT / "logbooks/193-agentic-macro-bpb/data/phase3_preregistration.json"
LOG2E = 1.0 / math.log(2.0)

# Twin serving YAML mapping for the 13 pre-registered base models.
BASE_TWIN_YAMLS: dict[str, str] = {
    "marin-snowball-base": "experiments/evaluation/serve/models/open-athena/Marin-Snowball-67B-A2B-v0.1.yaml",
    "marin-mochi-base": "experiments/evaluation/serve/models/open-athena/Mochi-SFT-step400407.yaml",
    "base-nemotron-3.5-super-vl-120b": "experiments/evaluation/serve/models/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16.yaml",
    "base-nemotron-3-super-120b": "logbooks/193-agentic-macro-bpb/configs/models/NVIDIA-Nemotron-3-Super-120B-A12B-BF16.yaml",
    "base-gemma-4-31b": "experiments/evaluation/serve/models/google/gemma-4-31B-it.yaml",
    "base-trinity-large": "experiments/evaluation/serve/models/arcee-ai/Trinity-Large-Thinking.yaml",
    "base-nemotron-3.5-lightning-30b": "experiments/evaluation/campaigns/eval-campaign-09-25-unlabeled/model-configs/nvidia-NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16.yaml",
    "base-nemotron-3-nano-30b": "experiments/evaluation/campaigns/eval-campaign-09-25-unlabeled/model-configs/nvidia-NVIDIA-Nemotron-3-Nano-30B-A3B-BF16.yaml",
    "base-gemma-4-26b-a4b": "experiments/evaluation/campaigns/eval-campaign-09-25-unlabeled/model-configs/google-gemma-4-26B-A4B-it.yaml",
    "base-qwen3-30b-a3b": "experiments/evaluation/campaigns/eval-campaign-09-25-unlabeled/model-configs/Qwen-Qwen3-Coder-30B-A3B-Instruct.yaml",
    "base-kimi-linear-48b": "experiments/evaluation/campaigns/eval-campaign-09-25-unlabeled/model-configs/moonshotai-Kimi-Linear-48B-A3B-Instruct.yaml",
    "base-trinity-mini": "experiments/evaluation/campaigns/eval-campaign-09-25-unlabeled/model-configs/arcee-ai-Trinity-Mini.yaml",
    "base-ling-lite-1.5": "experiments/evaluation/campaigns/eval-campaign-09-25-unlabeled/model-configs/inclusionAI-Ling-lite-1.5.yaml",
}


def canonical_args_json(raw_args: Any) -> str:
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            return json.dumps(parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        except Exception:
            return raw_args.strip()
    if isinstance(raw_args, dict):
        return json.dumps(raw_args, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return json.dumps(raw_args, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def format_plain_action_body(msg: dict[str, Any]) -> str:
    """Render an assistant turn / candidate action in pre-registered template-free plain text."""
    parts: list[str] = []
    content = (msg.get("content") or "").strip()
    if content:
        parts.append(content)
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "").strip()
        args_str = canonical_args_json(fn.get("arguments", "{}"))
        parts.append(f"Action: {name}({args_str})")
    return "\n".join(parts).strip()


def format_plain_turn(msg: dict[str, Any]) -> str:
    role = str(msg.get("role") or "user").lower()
    if role == "system":
        body = (msg.get("content") or "").strip()
        return f"System:\n{body}\n\n"
    if role == "user":
        body = (msg.get("content") or "").strip()
        return f"User:\n{body}\n\n"
    if role == "assistant":
        body = format_plain_action_body(msg)
        return f"Assistant:\n{body}\n\n"
    if role == "tool":
        body = (msg.get("content") or "").strip()
        name = str(msg.get("name") or "").strip()
        hdr = f"Observation ({name}):" if name else "Observation:"
        return f"{hdr}\n{body}\n\n"
    body = (msg.get("content") or "").strip()
    return f"{role.capitalize()}:\n{body}\n\n"


def format_plain_prefix(prefix_messages: list[dict[str, Any]]) -> str:
    """Render prefix turns cleanly in plain text ending with the Assistant completion cue."""
    return "".join(format_plain_turn(m) for m in prefix_messages) + "Assistant:\n"


def raw_tokenize(
    client: httpx.Client,
    base_url: str,
    model_id: str,
    prompt: str,
    *,
    add_special_tokens: bool = True,
    max_retries: int = 12,
) -> list[int]:
    """Call vLLM /tokenize endpoint with raw prompt text (zero chat template)."""
    server_root = base_url.rstrip("/")
    if server_root.endswith("/v1"):
        server_root = server_root[:-3]
    url = f"{server_root}/tokenize"
    payload = {
        "model": model_id,
        "prompt": prompt,
        "add_special_tokens": add_special_tokens,
    }
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = client.post(url, json=payload, timeout=180.0)
            resp.raise_for_status()
            return [int(x) for x in resp.json()["tokens"]]
        except Exception as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(min(2.0**attempt, 30.0))
    raise RuntimeError(f"raw_tokenize failed: {last_err}")


def resolve_explicit_bos_info(weights: str, revision: str | None) -> tuple[str | None, int | None]:
    """Read (bos_token, cfg_bos_token_id) from tokenizer_config.json/config.json when add_bos_token is not False."""
    tc: dict[str, Any] = {}
    cc: dict[str, Any] = {}
    for fname, dest in (("tokenizer_config.json", tc), ("config.json", cc)):
        try:
            if weights.startswith(("s3://", "gs://")):
                sp = StoragePath(prefix_join(weights, fname))
                if sp.exists():
                    dest.update(json.loads(sp.read_text()))
            elif Path(weights).exists():
                fp = Path(weights) / fname
                if fp.exists():
                    dest.update(json.loads(fp.read_text()))
            else:
                local = hf_hub_download(repo_id=weights, filename=fname, revision=revision)
                dest.update(json.loads(Path(local).read_text()))
        except Exception as exc:
            logger.debug("Could not read %s for %s: %s", fname, weights, exc)

    if tc.get("add_bos_token") is False:
        return None, None

    bos_tok = tc.get("bos_token")
    if isinstance(bos_tok, dict):
        bos_tok = bos_tok.get("content")
    if not isinstance(bos_tok, str) or not bos_tok:
        bos_tok = None

    cfg_bos_id = cc.get("bos_token_id")
    if cfg_bos_id is None and isinstance(cc.get("text_config"), dict):
        cfg_bos_id = cc["text_config"].get("bos_token_id")
    if isinstance(cfg_bos_id, list):
        cfg_bos_id = cfg_bos_id[0] if cfg_bos_id else None
    cfg_bos_int = int(cfg_bos_id) if isinstance(cfg_bos_id, int) else None
    return bos_tok, cfg_bos_int


def probe_tokenizer_bos(
    client: httpx.Client,
    base_url: str,
    model_id: str,
    *,
    weights: str | None = None,
    revision: str | None = None,
) -> tuple[bool, int, int | None, str | None]:
    """Determine BOS behavior; return (has_auto_bos, anchor_id, explicit_bos_id, explicit_bos_token).

    When add_special_tokens=True does not auto-prepend BOS (e.g., Gemma-4-it and Mistral-Large-4
    whose chat templates emit bos_token directly), resolve the declared bos_token from
    tokenizer_config.json/config.json so perplexity windows and C10_plain prompts receive BOS.
    """
    ids_true = raw_tokenize(client, base_url, model_id, "Hello world", add_special_tokens=True)
    ids_false = raw_tokenize(client, base_url, model_id, "Hello world", add_special_tokens=False)
    has_auto_bos = len(ids_true) > len(ids_false) and ids_true[-len(ids_false) :] == ids_false
    if has_auto_bos:
        anchor_id = int(ids_true[0])
        logger.info(
            "Tokenizer BOS probe: has_auto_bos=True, ids_true=%s, ids_false=%s, anchor_id=%d",
            ids_true[:4],
            ids_false[:4],
            anchor_id,
        )
        return True, anchor_id, None, None

    explicit_bos_token: str | None = None
    explicit_bos_id: int | None = None
    if weights:
        bos_tok, cfg_bos_id = resolve_explicit_bos_info(weights, revision)
        if bos_tok:
            explicit_bos_token = bos_tok
            bos_ids = raw_tokenize(client, base_url, model_id, bos_tok, add_special_tokens=False)
            if len(bos_ids) == 1:
                explicit_bos_id = int(bos_ids[0])
            elif cfg_bos_id is not None:
                explicit_bos_id = int(cfg_bos_id)

    if explicit_bos_id is not None:
        anchor_id = explicit_bos_id
    else:
        nl_ids = raw_tokenize(client, base_url, model_id, "\n", add_special_tokens=False)
        anchor_id = int(nl_ids[-1])

    logger.info(
        "Tokenizer BOS probe: has_auto_bos=False, ids_true=%s, ids_false=%s, explicit_bos_token=%r, explicit_bos_id=%s, anchor_id=%d",
        ids_true[:4],
        ids_false[:4],
        explicit_bos_token,
        explicit_bos_id,
        anchor_id,
    )
    return False, anchor_id, explicit_bos_id, explicit_bos_token


def tokenize_plain_text(
    client: httpx.Client,
    base_url: str,
    model_id: str,
    text: str,
    *,
    explicit_bos_id: int | None,
) -> list[int]:
    """Tokenize template-free plain text, prepending explicit_bos_id when add_special_tokens omits BOS."""
    if explicit_bos_id is not None:
        return [explicit_bos_id] + raw_tokenize(client, base_url, model_id, text, add_special_tokens=False)
    return raw_tokenize(client, base_url, model_id, text, add_special_tokens=True)


def score_text_window_bpb(
    client: httpx.Client,
    base_url: str,
    model_id: str,
    text: str,
    *,
    has_auto_bos: bool,
    anchor_id: int,
    max_window_tokens: int = 4096,
) -> tuple[float, int, int]:
    """Return (total_nll_nats, total_utf8_bytes, total_scored_tokens) for text in <=max_window_tokens windows."""
    if not text:
        return 0.0, 0, 0

    if has_auto_bos:
        toks = raw_tokenize(client, base_url, model_id, text, add_special_tokens=True)
    else:
        body = raw_tokenize(client, base_url, model_id, text, add_special_tokens=False)
        toks = [anchor_id] + body

    if len(toks) > max_window_tokens:
        # Recursively split raw UTF-8 text cleanly on character midpoint so every sub-window is <=max_window_tokens
        mid = len(text) // 2
        # Try to split on nearby newline/space for cleaner boundary
        sp = text.rfind("\n", max(1, mid - 200), min(len(text) - 1, mid + 200))
        if sp == -1:
            sp = text.rfind(" ", max(1, mid - 100), min(len(text) - 1, mid + 100))
        cut = sp if sp > 0 else mid
        if cut <= 0 or cut >= len(text):
            cut = max(1, len(text) // 2)
        nll1, b1, t1 = score_text_window_bpb(
            client, base_url, model_id, text[:cut], has_auto_bos=has_auto_bos, anchor_id=anchor_id, max_window_tokens=max_window_tokens
        )
        nll2, b2, t2 = score_text_window_bpb(
            client, base_url, model_id, text[cut:], has_auto_bos=has_auto_bos, anchor_id=anchor_id, max_window_tokens=max_window_tokens
        )
        return nll1 + nll2, b1 + b2, t1 + t2

    if len(toks) < 2:
        return 0.0, 0, 0

    plp = fetch_prompt_logprobs(client, base_url, model_id, toks)
    ll, n_tok = sum_suffix_ll(plp, toks, 1)
    nll_nats = -ll
    n_bytes = len(text.encode("utf-8"))
    return nll_nats, n_bytes, n_tok


def score_perplexity_suite(
    client: httpx.Client,
    base_url: str,
    model_id: str,
    ppl_root: str,
    manifest: dict[str, Any],
    suite_key: str,
    *,
    has_auto_bos: bool,
    anchor_id: int,
    concurrency: int = 16,
    max_window_tokens: int = 4096,
) -> dict[str, Any]:
    """Score all subsets of 'paloma' (16) or 'uncheatable' (7) and compute canonical equal-weight macro BPB."""
    subsets_meta = manifest[suite_key]
    work: list[tuple[str, int, str]] = []
    for subset, meta in sorted(subsets_meta.items()):
        rel = meta["file"]
        raw_text = StoragePath(prefix_join(ppl_root, rel)).read_text()
        for line in raw_text.splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            work.append((subset, int(obj["chunk_idx"]), str(obj["text"])))

    logger.info("Scoring %s: %d subsets, %d chunks...", suite_key, len(subsets_meta), len(work))
    t0 = time.time()
    by_subset: dict[str, list[tuple[int, float, int, int]]] = {s: [] for s in subsets_meta}
    failed = 0

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = {
            pool.submit(
                score_text_window_bpb,
                client,
                base_url,
                model_id,
                txt,
                has_auto_bos=has_auto_bos,
                anchor_id=anchor_id,
                max_window_tokens=max_window_tokens,
            ): (sub, idx)
            for sub, idx, txt in work
        }
        done = 0
        for fut in as_completed(futs):
            sub, idx = futs[fut]
            try:
                nll, n_bytes, n_tok = fut.result()
                by_subset[sub].append((idx, nll, n_bytes, n_tok))
            except Exception as exc:
                logger.error("Failed %s/%s chunk %d: %s", suite_key, sub, idx, exc)
                failed += 1
            done += 1
            if done % 300 == 0 or done == len(futs):
                logger.info("  %s progress: %d/%d chunks (%.1fs, failed=%d)", suite_key, done, len(futs), time.time() - t0, failed)

    if failed > 0:
        raise RuntimeError(f"{suite_key} had {failed}/{len(work)} failed chunks; aborting")

    subset_results: dict[str, Any] = {}
    subset_bpbs: list[float] = []
    total_tokens = 0
    for sub in sorted(by_subset.keys()):
        rows = sorted(by_subset[sub], key=lambda r: r[0])
        sum_nll = sum(r[1] for r in rows)
        sum_bytes = sum(r[2] for r in rows)
        sum_tok = sum(r[3] for r in rows)
        total_tokens += sum_tok
        bpb = (sum_nll / max(sum_bytes, 1)) * LOG2E
        subset_bpbs.append(bpb)
        chunk_bpbs = [round((r[1] / max(r[2], 1)) * LOG2E, 6) for r in rows if r[2] > 0]
        subset_results[sub] = {
            "bpb": round(bpb, 6),
            "nll_nats": round(sum_nll, 4),
            "utf8_bytes": int(sum_bytes),
            "n_tokens": int(sum_tok),
            "n_chunks": len(rows),
            "chunk_bpbs": chunk_bpbs,
        }

    macro_bpb = float(np.mean(subset_bpbs))
    return {
        "macro_bpb": round(macro_bpb, 6),
        "n_subsets": len(subset_bpbs),
        "n_chunks_total": len(work),
        "n_tokens_total": int(total_tokens),
        "elapsed_seconds": round(time.time() - t0, 1),
        "subsets": subset_results,
    }


def truncate_plain_prefix_to_budget(
    client: httpx.Client,
    base_url: str,
    model_id: str,
    prefix_messages: list[dict[str, Any]],
    *,
    max_prefix_tokens: int,
    explicit_bos_id: int | None = None,
) -> tuple[str, list[int]]:
    """Drop earliest middle turns (keeping system + first user + most recent turns) if prefix exceeds budget."""
    msgs = list(prefix_messages)
    p_str = format_plain_prefix(msgs)
    p_ids = tokenize_plain_text(client, base_url, model_id, p_str, explicit_bos_id=explicit_bos_id)
    if len(p_ids) <= max_prefix_tokens:
        return p_str, p_ids

    # Keep leading system + first user if present, drop earliest middle messages until within budget
    keep_head = 0
    if msgs and msgs[0].get("role") == "system":
        keep_head = 1
    if len(msgs) > keep_head and msgs[keep_head].get("role") == "user":
        keep_head += 1

    tail = msgs[keep_head:]
    while len(tail) > 1:
        # Drop 25% of remaining earliest tail turns at a time for speed, then fine-tune
        drop_n = max(1, len(tail) // 4)
        cand_msgs = msgs[:keep_head] + tail[drop_n:]
        cand_str = format_plain_prefix(cand_msgs)
        cand_ids = tokenize_plain_text(client, base_url, model_id, cand_str, explicit_bos_id=explicit_bos_id)
        if len(cand_ids) <= max_prefix_tokens:
            return cand_str, cand_ids
        tail = tail[drop_n:]

    # Final fallback: hard-truncate rendered string tail if even 1-2 turns exceed budget
    if len(p_ids) > max_prefix_tokens:
        ratio = max_prefix_tokens / max(len(p_ids), 1)
        keep_chars = max(512, int(len(p_str) * ratio * 0.90))
        p_str = p_str[-keep_chars:]
        if not p_str.endswith("Assistant:\n"):
            p_str = p_str + "\n\nAssistant:\n"
        p_ids = tokenize_plain_text(client, base_url, model_id, p_str, explicit_bos_id=explicit_bos_id)
    return p_str, p_ids


def score_c10_plain_question(
    client: httpx.Client,
    base_url: str,
    model_id: str,
    q: dict[str, Any],
    *,
    max_prefix_tokens: int,
    max_seq_len: int,
    explicit_bos_id: int | None = None,
) -> dict[str, Any]:
    """Score the exact K=6 hard C10 candidates for one question in template-free plain text."""
    prefix_messages = json.loads(q["prefix_messages_json"])
    choice_messages = json.loads(q["choice_messages_json"])
    tiers = list(q["choice_tiers"])
    tier_ranks = [int(x) for x in q["choice_tier_ranks"]]
    gold_orig = int(q["gold_index"])

    sel_orig = select_candidate_positions(tiers, tier_ranks, gold_orig, pool_recipe="hard_only", k=6)
    prefix_str, prefix_ids = truncate_plain_prefix_to_budget(
        client,
        base_url,
        model_id,
        prefix_messages,
        max_prefix_tokens=min(max_prefix_tokens, max_seq_len - 2048),
        explicit_bos_id=explicit_bos_id,
    )

    choice_lls: list[float] = []
    choice_bytes: list[int] = []
    choice_tokens: list[int] = []
    scored_tokens = 0
    sample_gold_text = ""

    for orig_idx in sel_orig:
        cand_str = format_plain_action_body(choice_messages[orig_idx])
        if not cand_str:
            cand_str = " "
        if orig_idx == gold_orig:
            sample_gold_text = cand_str
        full_ids = tokenize_plain_text(client, base_url, model_id, prefix_str + cand_str, explicit_bos_id=explicit_bos_id)
        # Find exact longest common prefix with prefix_ids
        lcp = 0
        lim = min(len(prefix_ids), len(full_ids))
        while lcp < lim and prefix_ids[lcp] == full_ids[lcp]:
            lcp += 1
        if len(full_ids) > max_seq_len:
            overflow = len(full_ids) - max_seq_len
            full_ids = full_ids[overflow:]
            lcp = max(1, lcp - overflow)
        if lcp >= len(full_ids):
            lcp = max(1, len(full_ids) - 1)

        plp = fetch_prompt_logprobs(client, base_url, model_id, full_ids)
        ll, n_tok = sum_suffix_ll(plp, full_ids, lcp)
        choice_lls.append(round(ll, 6))
        choice_bytes.append(max(1, len(cand_str.encode("utf-8"))))
        choice_tokens.append(int(n_tok))
        scored_tokens += len(full_ids)

    return {
        "question_id": q["question_id"],
        "domain": q["domain"],
        "split": q["split"],
        "turn_third": q["turn_third"],
        "is_decisive": bool(q.get("is_decisive", True)),
        "gold_index": gold_orig,
        "scored_indices": sel_orig,
        "choice_lls": choice_lls,
        "choice_bytes": choice_bytes,
        "choice_tokens": choice_tokens,
        "choice_tiers": [tiers[i] for i in sel_orig],
        "choice_tier_ranks": [tier_ranks[i] for i in sel_orig],
        "prefix_tokens": len(prefix_ids),
        "scored_tokens": scored_tokens,
        "_sample_prefix_tail": prefix_str[-600:],
        "_sample_gold_text": sample_gold_text[:400],
    }


def summarize_c10_plain(results: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for split_name in ("dev", "held_out", "full"):
        by_dom_z: dict[str, list[float]] = {d: [] for d in FIVE_REAL_DOMAINS}
        by_dom_acc: dict[str, list[float]] = {d: [] for d in FIVE_REAL_DOMAINS}
        for r in results:
            if split_name != "full" and r["split"] != split_name:
                continue
            d = r["domain"]
            if d not in by_dom_z:
                continue
            g_local = r["scored_indices"].index(int(r["gold_index"]))
            lls = np.asarray(r["choice_lls"], dtype=np.float64)
            nb = np.asarray(r["choice_bytes"], dtype=np.float64)
            by_dom_z[d].append(score_single_question_metric(lls, nb, g_local, "zbits_norm"))
            by_dom_acc[d].append(score_single_question_metric(lls, nb, g_local, "acc_norm"))
        dom_z = {d: round(float(np.mean(vs)), 5) for d, vs in by_dom_z.items() if vs}
        dom_acc = {d: round(float(np.mean(vs)), 5) for d, vs in by_dom_acc.items() if vs}
        out[split_name] = {
            "n_questions": sum(len(vs) for vs in by_dom_z.values()),
            "c10_plain_zbits": round(float(np.mean(list(dom_z.values()))), 5) if dom_z else None,
            "c10_plain_acc_norm": round(float(np.mean(list(dom_acc.values()))), 5) if dom_acc else None,
            "item_sd_zbits": round(item_bootstrap_sd(by_dom_z), 5) if dom_z else None,
            "by_domain_zbits": dom_z,
            "by_domain_acc_norm": dom_acc,
        }
    return out


def _strip_chat_args(extra_args: tuple[str, ...] | list[str] | None) -> tuple[str, ...]:
    """Remove chat-template / tool-call / reasoning CLI flags when serving a base model."""
    if not extra_args:
        return ()
    out: list[str] = []
    skip_next = False
    drop_with_val = {"--default-chat-template-kwargs", "--chat-template", "--tool-call-parser", "--reasoning-parser"}
    drop_flags = {"--enable-auto-tool-choice"}
    for a in extra_args:
        if skip_next:
            skip_next = False
            continue
        if a in drop_with_val:
            skip_next = True
            continue
        if any(a.startswith(f"{k}=") for k in drop_with_val) or a in drop_flags:
            continue
        out.append(a)
    return tuple(out)


def load_base_model(base_id: str):
    prereg = json.loads(PREREG_JSON.read_text())
    pair = None
    for p in prereg["base_to_post_pairs"]:
        if p["base_id"] == base_id:
            pair = p
            break
    if pair is None:
        raise ValueError(f"Unknown --base-id {base_id!r}")
    twin_yaml = REPO_ROOT / BASE_TWIN_YAMLS[base_id]
    base_cfg = load_model_config(twin_yaml)
    serve = replace(
        base_cfg.serve,
        tool_call_parser=None,
        reasoning_parser=None,
        hf_hub_disable_xet=True if base_id in ("marin-snowball-base", "marin-mochi-base") else base_cfg.serve.hf_hub_disable_xet,
        vllm_extra_args=_strip_chat_args(base_cfg.serve.vllm_extra_args),
    )
    tok = TOKENIZER_REPO if base_id in ("marin-snowball-base", "marin-mochi-base") else None
    tok_rev = TOKENIZER_REVISION if base_id in ("marin-snowball-base", "marin-mochi-base") else None
    model = replace(
        base_cfg,
        name=base_id,
        location=pair["base_weights"],
        revision=pair["base_revision"],
        apply_chat_template=False,
        tokenizer=tok if tok is not None else base_cfg.tokenizer,
        tokenizer_revision=tok_rev if tok_rev is not None else base_cfg.tokenizer_revision,
        serve=serve,
    )
    return model, pair["family"], pair["base_weights"], pair["base_revision"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Phase 3 scorer: Paloma + Uncheatable + C10_plain (#193).")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint-id", help="Marin Snowball/Mochi checkpoint id from december_scores.json")
    group.add_argument("--model-yaml", help="External post-trained model YAML")
    group.add_argument("--base-id", help="Pre-registered base model id from phase3_preregistration.json")
    parser.add_argument("--model-name", help="Override output model_id")
    parser.add_argument("--target-cluster", required=True)
    parser.add_argument("--ppl-corpus-root", required=True)
    parser.add_argument("--choices-dataset-root", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--priority", choices=("interactive", "batch"), default="interactive")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--max-prefix-tokens", type=int, default=14336)
    parser.add_argument("--skip-c10-plain", action="store_true")
    parser.add_argument("--skip-ppl", action="store_true")
    parser.add_argument("--vllm-release-path", default=None)
    parser.add_argument("--vllm-env", action="append", default=[])
    args = parser.parse_args()

    configure_coreweave_s3()
    is_base = args.base_id is not None
    if args.checkpoint_id:
        model, family, _, weights, revision = load_marin_checkpoint_model(args.checkpoint_id)
        model_id = args.model_name or args.checkpoint_id
    elif args.base_id:
        model, family, weights, revision = load_base_model(args.base_id)
        model_id = args.model_name or args.base_id
    else:
        yp = Path(args.model_yaml)
        if not yp.is_absolute():
            yp = REPO_ROOT / yp
        model = load_model_config(yp)
        family = "external"
        model_id = args.model_name or model.name
        weights = model.location
        revision = model.revision

    priority_val = (
        job_pb2.PRIORITY_BAND_INTERACTIVE if args.priority == "interactive" else job_pb2.PRIORITY_BAND_BATCH
    )
    max_seq_len = int(getattr(model.serve, "max_model_len", None) or 32768)

    # Preload manifests & choice questions before spinning up GPUs.
    ppl_manifest = None
    if not args.skip_ppl:
        ppl_manifest = json.loads(StoragePath(prefix_join(args.ppl_corpus_root, "manifest.json")).read_text())
        logger.info("Loaded perplexity manifest: %d Paloma, %d Uncheatable", len(ppl_manifest["paloma"]), len(ppl_manifest["uncheatable"]))

    c10_questions: list[dict[str, Any]] = []
    if not args.skip_c10_plain:
        for d in FIVE_REAL_DOMAINS:
            path = prefix_join(args.choices_dataset_root, f"choices/{d}.parquet")
            with StoragePath(path).open("rb") as f:
                rows = pq.read_table(f).to_pylist()
            rows = [r for r in rows if r.get("is_decisive", True) and r.get("turn_third") in ("mid", "late")]
            c10_questions.extend(rows)
        c10_questions.sort(key=lambda r: -int(r["prefix_tokens"]))
        logger.info("Loaded %d mid+late 5-domain questions for C10_plain", len(c10_questions))

    accelerator = replace(
        MARIN_EVAL_HARDWARE.select(model, default_platform(model), None),
        target_cluster=args.target_cluster,
    )
    extra_env = dict(item.split("=", 1) for item in args.vllm_env)
    inference = inference_config_for_model(
        model,
        accelerator,
        env_vars=extra_env,
        priority=priority_val,
        api_model=model.name,
        secret_refs=("secret/tasks/users/me/hf",),
    )
    if args.vllm_release_path:
        rp = Path(args.vllm_release_path)
        if not rp.is_absolute():
            rp = REPO_ROOT / rp
        inference = replace(inference, engine=replace(inference.engine, release=load_vllm_gpu_release(rp)))

    t0 = time.time()
    paloma_out = None
    uncheatable_out = None
    c10_results: list[dict[str, Any]] = []
    c10_failed: list[dict[str, str]] = []
    c10_sample: dict[str, str] = {}
    has_auto_bos = False
    anchor_id = -1
    explicit_bos_id: int | None = None
    explicit_bos_token: str | None = None

    with remote_inference(inference) as session:
        session.wait_until_ready()
        startup_seconds = time.time() - t0
        endpoint = session.model.endpoint
        base_url = endpoint.base_url.rstrip("/")
        api_model_name = endpoint.model
        logger.info("Server ready at %s in %.1fs (model=%s, cluster=%s)", base_url, startup_seconds, model_id, args.target_cluster)

        limits = httpx.Limits(max_connections=args.concurrency + 8, max_keepalive_connections=args.concurrency + 4)
        with httpx.Client(limits=limits, timeout=600.0) as client:
            has_auto_bos, anchor_id, explicit_bos_id, explicit_bos_token = probe_tokenizer_bos(
                client, base_url, api_model_name, weights=weights, revision=revision
            )

            t_ppl0 = time.time()
            if not args.skip_ppl and ppl_manifest is not None:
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
                    max_window_tokens=min(4096, max_seq_len),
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
                    max_window_tokens=min(4096, max_seq_len),
                )
                logger.info(
                    "Perplexity done: paloma_macro_bpb=%.5f, uncheatable_macro_bpb=%.5f",
                    paloma_out["macro_bpb"],
                    uncheatable_out["macro_bpb"],
                )
            ppl_seconds = time.time() - t_ppl0

            t_c10_0 = time.time()
            if not args.skip_c10_plain and c10_questions:
                with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                    futs = {
                        pool.submit(
                            score_c10_plain_question,
                            client,
                            base_url,
                            api_model_name,
                            q,
                            max_prefix_tokens=args.max_prefix_tokens,
                            max_seq_len=max_seq_len,
                            explicit_bos_id=explicit_bos_id,
                        ): q["question_id"]
                        for q in c10_questions
                    }
                    done = 0
                    for fut in as_completed(futs):
                        qid = futs[fut]
                        try:
                            res = fut.result()
                            if not c10_sample:
                                c10_sample = {
                                    "question_id": qid,
                                    "prefix_tail": res["_sample_prefix_tail"],
                                    "gold_text": res["_sample_gold_text"],
                                }
                            res.pop("_sample_prefix_tail", None)
                            res.pop("_sample_gold_text", None)
                            c10_results.append(res)
                        except Exception as exc:
                            logger.error("Failed C10_plain question %s: %s", qid, exc)
                            c10_failed.append({"question_id": qid, "error": str(exc)})
                        done += 1
                        if done % 200 == 0 or done == len(futs):
                            logger.info(
                                "C10_plain progress: %d/%d (%.1fs, failed=%d)",
                                done,
                                len(futs),
                                time.time() - t_c10_0,
                                len(c10_failed),
                            )
            c10_seconds = time.time() - t_c10_0

    if not args.skip_c10_plain and len(c10_failed) > max(5, int(0.02 * len(c10_questions))):
        raise RuntimeError(f"Too many C10_plain failures ({len(c10_failed)}/{len(c10_questions)}) for {model_id}")

    total_seconds = time.time() - t0
    total_gpus = accelerator.gpu_count * (
        inference.iris.serving_geometry.task_count if inference.iris.serving_geometry is not None else 1
    )
    gpu_type = accelerator.gpu_type
    ppl_tokens = (paloma_out["n_tokens_total"] if paloma_out else 0) + (uncheatable_out["n_tokens_total"] if uncheatable_out else 0)
    c10_tokens = sum(int(r["scored_tokens"]) for r in c10_results)
    c10_summary = summarize_c10_plain(c10_results) if c10_results else None

    out_doc = {
        "version": "v3_phase3_all",
        "model_id": model_id,
        "is_base": is_base,
        "family": family,
        "weights": weights,
        "revision": revision,
        "target_cluster": args.target_cluster,
        "tokenizer_probe": {
            "has_auto_bos": has_auto_bos,
            "anchor_id": anchor_id,
            "explicit_bos_id": explicit_bos_id,
            "explicit_bos_token": explicit_bos_token,
        },
        "paloma": paloma_out,
        "uncheatable": uncheatable_out,
        "c10_plain_summary": c10_summary,
        "c10_plain_sample": c10_sample,
        "c10_plain_n_scored": len(c10_results),
        "c10_plain_n_failed": len(c10_failed),
        "c10_plain_failed": c10_failed[:50],
        "timing": {
            "startup_seconds": round(startup_seconds, 1),
            "ppl_seconds": round(ppl_seconds, 1),
            "c10_plain_seconds": round(c10_seconds, 1),
            "total_seconds": round(total_seconds, 1),
            "gpu_type": gpu_type,
            "total_gpus": total_gpus,
            "gpu_hours": round(total_seconds * total_gpus / 3600.0, 4),
            "ppl_tokens": int(ppl_tokens),
            "c10_plain_tokens": int(c10_tokens),
        },
        "c10_plain_questions": c10_results,
    }
    StoragePath(args.output_path).write_text(json.dumps(out_doc))
    logger.info(
        "Wrote %s: paloma=%s, uncheatable=%s, C10_plain_full=%s (ho=%s), %.3f %s-hr",
        args.output_path,
        paloma_out["macro_bpb"] if paloma_out else None,
        uncheatable_out["macro_bpb"] if uncheatable_out else None,
        c10_summary["full"]["c10_plain_zbits"] if c10_summary else None,
        c10_summary["held_out"]["c10_plain_zbits"] if c10_summary else None,
        out_doc["timing"]["gpu_hours"],
        gpu_type,
    )


if __name__ == "__main__":
    main()
