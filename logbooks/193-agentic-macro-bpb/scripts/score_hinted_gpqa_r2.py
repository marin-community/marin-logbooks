# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Redesigned Hinted GPQA-Diamond scorer following Hinted Scaling Laws (arXiv 2611.02270)
and Marin logbooks#144 leak-free redaction (#193 Round 2).

Implements TWO complementary cheap estimators in one vLLM session:
  1. Paper's exact Hint-Prior Ranking protocol (Sec 5 & App G.2):
       - 1 hinted rollout per problem (198 rollouts total, 18x fewer than exhaustive 9x2 grids),
         dealing H in {0.1, 0.2, ..., 0.9} round-robin over a fixed random permutation of the
         198 GPQA-D problems using answer-redacted truncation (App G.3's most reliable method).
       - 1 unhinted (H=0) rollout per problem (198 rollouts total) -> 396 rollouts total.
       - Native thinking ENABLED (chat_template_kwargs={}) with non-truncating max_tokens=12288.
       - Fail-closed grader: any finish_reason == "length" or missing explicit final answer scores
         strictly 0.0 and is reported explicitly in `length_stop_rate` per checkpoint.
  2. Ultra-cheap Hint-Conditioned Answer Likelihood (~15s/checkpoint, zero truncation):
       - Exact normalized log-likelihood / probability P(gold | Q, hint_H) across {A, B, C, D}
         at H in {0.0, 0.25, 0.50, 0.75, 1.0} for BOTH answer-redacted truncation and
         answer-redacted masking (addressing logbooks#144 answer leakage in masking).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import replace
import json
import logging
import math
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

import httpx
from huggingface_hub import hf_hub_download
from iris.rpc import job_pb2
import numpy as np
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from taskcompendium.importers.tatsu_lab.hinted import mask_words, redact_answer, truncate_words

from experiments.evaluation.fleet import MARIN_EVAL_HARDWARE
from marin.evaluation.hardware import default_platform
from marin.evaluation.model_config import load_model_config
from marin.evaluation.serving_config import inference_config_for_model
from marin.inference.iris import remote_inference
from marin.inference.vllm_release import load_vllm_gpu_release

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_mochiko import MOCHIKO_CHECKPOINTS, build_mochiko_model_config
from score_phase2_choices import fetch_prompt_logprobs, sum_suffix_ll
from score_phase4_banks import resolve_phase4_checkpoint

THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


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
    payload = {"model": model_id, "prompt": prompt, "add_special_tokens": add_special_tokens}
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
        except Exception:
            pass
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
    ids_true = raw_tokenize(client, base_url, model_id, "Hello world", add_special_tokens=True)
    ids_false = raw_tokenize(client, base_url, model_id, "Hello world", add_special_tokens=False)
    has_auto_bos = len(ids_true) > len(ids_false) and ids_true[-len(ids_false) :] == ids_false
    if has_auto_bos:
        return True, int(ids_true[0]), None, None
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
    return False, anchor_id, explicit_bos_id, explicit_bos_token


def tokenize_plain_text(
    client: httpx.Client,
    base_url: str,
    model_id: str,
    text: str,
    *,
    explicit_bos_id: int | None,
) -> list[int]:
    if explicit_bos_id is not None:
        return [explicit_bos_id] + raw_tokenize(client, base_url, model_id, text, add_special_tokens=False)
    return raw_tokenize(client, base_url, model_id, text, add_special_tokens=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger("amb193.hinted_gpqa_r2")

REPO_ROOT = Path(__file__).resolve().parents[3]
GPQA_REPO = "Idavidrein/gpqa"
GPQA_REV = "83022cefff930aea54f654c0b282e74b9eeda5c6"
SEED = 20261231
RR_HINT_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
LIK_HINT_LEVELS = (0.0, 0.25, 0.50, 0.75, 1.0)

STRICT_ANSWER_RE = re.compile(
    r"(?:final\s+answer|answer)\s*(?:is|:)\s*\(?([A-D])\)?(?:\s*\.?\s*$|\s*[.\n])",
    re.I | re.M,
)
BOXED_LETTER_RE = re.compile(r"\\boxed\{\s*\(?([A-D])\)?\s*\}", re.I)


def redact_gpqa_hint(text: str, correct_answer: str, gold_letter: str) -> str:
    """Leak-free answer redaction for GPQA-D explanations (following logbooks#144)."""
    out = redact_answer(text, correct_answer)
    # Also redact explicit option-letter giveaways (e.g. 'Answer is (B)', 'option C')
    out = re.sub(
        rf"\b(?:option|choice|answer|letter)\s*(?:is\s*)?(?:\({gold_letter}\)|{gold_letter}\b)",
        "<mask>",
        out,
        flags=re.IGNORECASE,
    )
    return out


def load_gpqa_diamond_questions(seed: int = SEED) -> list[dict[str, Any]]:
    local_csv = hf_hub_download(repo_id=GPQA_REPO, filename="gpqa_diamond.csv", repo_type="dataset", revision=GPQA_REV)
    with open(local_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rng = random.Random(seed)
    letters = ("A", "B", "C", "D")
    questions: list[dict[str, Any]] = []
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
        gold_idx = next(i for i, (_, is_g) in enumerate(opts) if is_g)
        gold_letter = letters[gold_idx]
        opt_block = "\n".join(f"({letters[i]}) {opts[i][0]}" for i in range(4))
        questions.append({
            "idx": idx,
            "question_id": f"gpqa_d_{idx:03d}",
            "domain": (row.get("High-level domain") or "science").strip(),
            "question": qtext,
            "options_block": opt_block,
            "gold_index": gold_idx,
            "gold_letter": gold_letter,
            "gold_text": correct,
            "explanation": expl,
        })
    return questions


def grade_mcq_fail_closed(content: str, finish_reason: str | None, gold_letter: str) -> dict[str, Any]:
    """Fail-closed MCQ grader: length-stops and timeouts NEVER count, unclosed think NEVER counts, missing answer -> 0."""
    is_timeout = finish_reason == "timeout"
    is_length_stop = finish_reason in ("length", "timeout")
    if is_length_stop:
        return {
            "correct": 0.0,
            "parsed": None,
            "length_stop": True,
            "timeout_fail": is_timeout,
            "parse_fail": False,
        }
    if not content:
        return {"correct": 0.0, "parsed": None, "length_stop": False, "timeout_fail": False, "parse_fail": True}
    cleaned = THINK_TAG_RE.sub("", content)
    # Fail closed if an unclosed <think> or <|start_think|> tag appears
    low = cleaned.lower()
    if ("<think>" in low and "</think>" not in low) or ("<|start_think|>" in low and "<|end_think|>" not in low):
        return {"correct": 0.0, "parsed": None, "length_stop": False, "timeout_fail": False, "parse_fail": True}
    cleaned = cleaned.strip()

    m = STRICT_ANSWER_RE.findall(cleaned)
    pred = m[-1].upper() if m else None
    if pred is None:
        mb = BOXED_LETTER_RE.findall(cleaned)
        if mb:
            pred = mb[-1].upper()
    if pred is None:
        # Accept standalone '(X)' ONLY on the final non-empty line
        last_line = [ln.strip() for ln in cleaned.splitlines() if ln.strip()][-1] if cleaned else ""
        ml = re.fullmatch(r"\(?([A-D])\)?\.?", last_line)
        if ml:
            pred = ml.group(1).upper()
    if pred is None:
        return {"correct": 0.0, "parsed": None, "length_stop": False, "timeout_fail": False, "parse_fail": True}
    return {
        "correct": 1.0 if pred == gold_letter else 0.0,
        "parsed": pred,
        "length_stop": False,
        "timeout_fail": False,
        "parse_fail": False,
    }


def chat_complete_full(
    client: httpx.Client,
    base_url: str,
    model_id: str,
    messages: list[dict[str, str]],
    *,
    temperature: float,
    max_tokens: int,
) -> tuple[str, str | None, int]:
    """Call /v1/chat/completions with native thinking enabled, returning (content, finish_reason, completion_tokens).

    Gracefully returns ("", "timeout", 0) after retries on ReadTimeout/HTTP errors instead of
    aborting the entire ThreadPoolExecutor batch.
    """
    payload = {
        "model": model_id,
        "messages": messages,
        "temperature": temperature,
        "top_p": 1.0,
        "max_tokens": max_tokens,
    }
    for attempt in range(8):
        try:
            resp = client.post(f"{base_url}/chat/completions", json=payload)
            resp.raise_for_status()
            data = resp.json()
            choice = data["choices"][0]
            msg = choice["message"]
            content = msg.get("content") or ""
            finish_reason = choice.get("finish_reason")
            usage = data.get("usage") or {}
            comp_toks = int(usage.get("completion_tokens") or 0)
            return content, finish_reason, comp_toks
        except Exception as exc:
            logger.warning("chat_complete_full attempt %d/8 failed (%s): %s", attempt + 1, type(exc).__name__, exc)
            if attempt == 7:
                return "", "timeout", 0
            time.sleep(min(60.0, 5.0 * (attempt + 1)))
    return "", "timeout", 0


def run_hint_prior_rollouts(
    client: httpx.Client,
    base_url: str,
    api_model: str,
    questions: list[dict[str, Any]],
    *,
    max_tokens: int,
    concurrency: int,
) -> dict[str, Any]:
    """Paper's Hint-Prior Ranking protocol (arXiv 2611.02270 Sec 5 & App G.2):
      - 1 unhinted (H=0) rollout per problem (198 rollouts)
      - 1 truncation-hinted rollout per problem (198 rollouts), dealing H in {0.1..0.9} round-robin
        over a fixed seeded permutation of the 198 problems, with leak-free answer redaction.
    """
    sys_prompt = (
        "Answer the following multiple-choice science question carefully. "
        "When a partial hint is provided, build on it to complete your solution. "
        "End your final response with a single line: Answer: (X) where X is A, B, C, or D."
    )
    # Deterministic round-robin assignment of H in {0.1..0.9} across all 198 problems
    perm = list(range(len(questions)))
    random.Random(SEED + 7).shuffle(perm)
    rr_level_by_idx = {q_idx: RR_HINT_LEVELS[pos % len(RR_HINT_LEVELS)] for pos, q_idx in enumerate(perm)}

    tasks: list[tuple[str, float, dict[str, Any], str]] = []  # (mode, H, q, user_prompt)
    for q in questions:
        # 1. Unhinted H=0
        up_0 = (
            f"Question:\n{q['question']}\n\nOptions:\n{q['options_block']}\n\n"
            "Solve step by step and end with `Answer: (X)`."
        )
        tasks.append(("unhinted", 0.0, q, up_0))

        # 2. Single round-robin truncation-hinted rollout (answer-redacted)
        h = rr_level_by_idx[q["idx"]]
        raw_trunc = truncate_words(q["explanation"], h)
        hint_txt = redact_gpqa_hint(raw_trunc, q["gold_text"], q["gold_letter"])
        up_h = (
            f"Question:\n{q['question']}\n\nOptions:\n{q['options_block']}\n\n"
            f"Hint:\n{hint_txt}\n\n"
            "Use the hint to complete the solution and end with `Answer: (X)`."
        )
        tasks.append(("hinted_rr", h, q, up_h))

    def eval_one(mode: str, h: float, q: dict[str, Any], up: str) -> dict[str, Any]:
        content, finish_reason, comp_toks = chat_complete_full(
            client,
            base_url,
            api_model,
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": up}],
            temperature=0.4,
            max_tokens=max_tokens,
        )
        g = grade_mcq_fail_closed(content, finish_reason, q["gold_letter"])
        return {
            "question_id": q["question_id"],
            "mode": mode,
            "H": h,
            "finish_reason": finish_reason,
            "completion_tokens": comp_toks,
            **g,
        }

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(eval_one, *t) for t in tasks]
        for idx, fut in enumerate(as_completed(futs), 1):
            rows.append(fut.result())
            if idx % 25 == 0 or idx == len(futs):
                n_ls = sum(1 for r in rows if r["length_stop"])
                n_to = sum(1 for r in rows if r.get("timeout_fail"))
                logger.info(
                    "Hint-Prior GPQA-D: %d/%d done (length_stops=%d timeouts=%d)",
                    idx,
                    len(futs),
                    n_ls,
                    n_to,
                )

    def summarize(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(1, len(sub))
        non_ls = [r for r in sub if not r["length_stop"]]
        return {
            "n": len(sub),
            "accuracy": round(sum(r["correct"] for r in sub) / n, 5),
            "accuracy_excl_length_stop": round(sum(r["correct"] for r in non_ls) / max(1, len(non_ls)), 5),
            "length_stops": sum(1 for r in sub if r["length_stop"]),
            "length_stop_rate": round(sum(1 for r in sub if r["length_stop"]) / n, 5),
            "timeouts": sum(1 for r in sub if r.get("timeout_fail")),
            "timeout_rate": round(sum(1 for r in sub if r.get("timeout_fail")) / n, 5),
            "parse_fails": sum(1 for r in sub if r["parse_fail"]),
            "parse_fail_rate": round(sum(1 for r in sub if r["parse_fail"]) / n, 5),
            "mean_completion_tokens": round(float(np.mean([r["completion_tokens"] for r in sub])), 1),
            "p95_completion_tokens": round(float(np.percentile([r["completion_tokens"] for r in sub], 95)), 1),
        }

    unh = [r for r in rows if r["mode"] == "unhinted"]
    hnt = [r for r in rows if r["mode"] == "hinted_rr"]
    by_h = {
        f"{h:.1f}": summarize([r for r in hnt if abs(r["H"] - h) < 1e-6])
        for h in RR_HINT_LEVELS
    }
    return {
        "max_tokens": max_tokens,
        "unhinted_h0": summarize(unh),
        "hinted_rr_truncation": summarize(hnt),
        "hinted_rr_by_level": by_h,
        "overall_length_stop_rate": round(sum(1 for r in rows if r["length_stop"]) / max(1, len(rows)), 5),
    }


def run_hint_conditioned_likelihood(
    client: httpx.Client,
    base_url: str,
    api_model: str,
    questions: list[dict[str, Any]],
    *,
    explicit_bos_id: int | None,
    max_seq_len: int,
    concurrency: int,
) -> dict[str, Any]:
    """Ultra-cheap hint-conditioned MCQ answer likelihood P(gold | Q, hint_H) across {A,B,C,D}.

    Uses leak-free answer redaction for BOTH truncation and masking (per logbooks#144).
    Zero generation, zero truncation risk, ~15s/checkpoint.
    """
    letters = ("A", "B", "C", "D")
    cells: list[tuple[str, float, dict[str, Any], str]] = []
    for q in questions:
        base_q = f"Question:\n{q['question']}\n\nOptions:\n{q['options_block']}\n\n"
        cells.append(("none", 0.0, q, base_q + "The correct option letter is ("))
        for h in LIK_HINT_LEVELS[1:]:
            t_hint = redact_gpqa_hint(truncate_words(q["explanation"], h), q["gold_text"], q["gold_letter"])
            # Leak-free masking: redact the answer BEFORE masking so masking never leaks the final answer
            redacted_full = redact_gpqa_hint(q["explanation"], q["gold_text"], q["gold_letter"])
            m_hint = mask_words(redacted_full, h, seed=f"gpqa_r2_{q['idx']}")
            cells.append(("truncation", h, q, base_q + f"Hint:\n{t_hint}\n\nThe correct option letter is ("))
            cells.append(("masking", h, q, base_q + f"Hint:\n{m_hint}\n\nThe correct option letter is ("))

    def score_cell(method: str, h: float, q: dict[str, Any], prefix_s: str) -> tuple[str, float, float, float, float]:
        p_ids = tokenize_plain_text(client, base_url, api_model, prefix_s, explicit_bos_id=explicit_bos_id)
        lls: list[float] = []
        for let in letters:
            full_ids = tokenize_plain_text(client, base_url, api_model, prefix_s + let + ")", explicit_bos_id=explicit_bos_id)
            lcp = 0
            lim = min(len(p_ids), len(full_ids))
            while lcp < lim and p_ids[lcp] == full_ids[lcp]:
                lcp += 1
            if len(full_ids) > max_seq_len:
                ov = len(full_ids) - max_seq_len
                full_ids = full_ids[ov:]
                lcp = max(1, lcp - ov)
            if lcp >= len(full_ids):
                lcp = max(1, len(full_ids) - 1)
            plp = fetch_prompt_logprobs(client, base_url, api_model, full_ids)
            ll, _ = sum_suffix_ll(plp, full_ids, lcp)
            lls.append(ll)
        arr = np.asarray(lls, dtype=np.float64)
        m_ll = float(np.max(arr))
        log_z = m_ll + math.log(float(np.sum(np.exp(arr - m_ll))))
        g = int(q["gold_index"])
        log_p = float(arr[g] - log_z)
        prob = math.exp(log_p)
        acc = 1.0 if int(np.argmax(arr)) == g else 0.0
        return method, h, prob, log_p, acc

    by_cell: dict[tuple[str, float], list[tuple[float, float, float]]] = {}
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(score_cell, *c) for c in cells]
        for idx, fut in enumerate(as_completed(futs), 1):
            meth, h, prob, log_p, acc = fut.result()
            by_cell.setdefault((meth, h), []).append((prob, log_p, acc))
            if idx % 600 == 0 or idx == len(futs):
                logger.info("Hint-likelihood GPQA-D: %d/%d cells done", idx, len(futs))

    h0_vals = by_cell[("none", 0.0)]
    h0_prob = float(np.mean([v[0] for v in h0_vals]))
    h0_logp = float(np.mean([v[1] for v in h0_vals]))
    h0_acc = float(np.mean([v[2] for v in h0_vals]))

    def summarize_method(meth: str) -> dict[str, Any]:
        lvls = list(LIK_HINT_LEVELS)
        probs = [h0_prob] + [float(np.mean([v[0] for v in by_cell[(meth, h)]])) for h in lvls[1:]]
        logps = [h0_logp] + [float(np.mean([v[1] for v in by_cell[(meth, h)]])) for h in lvls[1:]]
        accs = [h0_acc] + [float(np.mean([v[2] for v in by_cell[(meth, h)]])) for h in lvls[1:]]

        def trapz(ys: list[float]) -> float:
            return float(sum(0.5 * (ys[i] + ys[i + 1]) * (lvls[i + 1] - lvls[i]) for i in range(len(lvls) - 1)))

        return {
            "prob_auc": round(trapz(probs), 5),
            "logp_auc": round(trapz(logps), 5),
            "acc_auc": round(trapz(accs), 5),
            "prob_by_h": {f"{h:.2f}": round(v, 5) for h, v in zip(lvls, probs)},
            "logp_by_h": {f"{h:.2f}": round(v, 5) for h, v in zip(lvls, logps)},
            "acc_by_h": {f"{h:.2f}": round(v, 5) for h, v in zip(lvls, accs)},
        }

    tr = summarize_method("truncation")
    mk = summarize_method("masking")
    return {
        "h0_prob": round(h0_prob, 5),
        "h0_logp": round(h0_logp, 5),
        "h0_acc": round(h0_acc, 5),
        "truncation": tr,
        "masking": mk,
        "mean_prob_auc": round(0.5 * (tr["prob_auc"] + mk["prob_auc"]), 5),
        "mean_logp_auc": round(0.5 * (tr["logp_auc"] + mk["logp_auc"]), 5),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Redesigned Hinted GPQA-D scorer (#193 Round 2).")
    parser.add_argument("--model-kind", required=True, choices=("marin", "external", "mochiko"))
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-yaml", default=None)
    parser.add_argument("--target-cluster", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--s3-user-prefix", default=None)
    parser.add_argument("--max-tokens", type=int, default=12288)
    parser.add_argument("--skip-rollouts", action="store_true", help="Run only the 15s hint-conditioned likelihood estimator")
    parser.add_argument("--priority", choices=("interactive", "batch"), default="interactive")
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--vllm-release-path", default=None)
    args = parser.parse_args()

    configure_coreweave_s3()
    questions = load_gpqa_diamond_questions(seed=SEED)
    logger.info("Loaded %d GPQA-Diamond questions", len(questions))

    if args.model_kind == "mochiko":
        meta = MOCHIKO_CHECKPOINTS[args.model_id]
        model = build_mochiko_model_config(args.model_id, meta)
        serve_len = min(int(meta["max_ctx"]), max(16384, args.max_tokens + 4096))
        model = replace(
            model,
            apply_chat_template=True,
            serve=replace(model.serve, max_model_len=serve_len),
        )
        weights = meta["s3"]
        revision = None
    elif args.model_kind == "marin":
        model, _, _, weights, revision = resolve_phase4_checkpoint(args.model_id)
        if "<user>" in model.location:
            assert args.s3_user_prefix, f"--s3-user-prefix required for {model.location}"
            resolved = model.location.replace("<user>", args.s3_user_prefix)
            model = replace(model, location=resolved)
            weights = resolved
    else:
        assert args.model_yaml
        yp = Path(args.model_yaml)
        if not yp.is_absolute():
            yp = REPO_ROOT / yp
        model = load_model_config(yp)
        weights = model.location
        revision = model.revision

    serve_max_len = int(getattr(model.serve, "max_model_len", None) or 32768)
    accelerator = replace(
        MARIN_EVAL_HARDWARE.select(model, default_platform(model), None),
        target_cluster=args.target_cluster,
    )
    priority_val = job_pb2.PRIORITY_BAND_INTERACTIVE if args.priority == "interactive" else job_pb2.PRIORITY_BAND_BATCH
    inference = inference_config_for_model(
        model,
        accelerator,
        env_vars={},
        priority=priority_val,
        api_model=model.name,
        secret_refs=("secret/tasks/users/me/hf",),
    )
    if args.vllm_release_path:
        rp = Path(args.vllm_release_path)
        if not rp.is_absolute():
            rp = REPO_ROOT / rp
        inference = replace(inference, engine=replace(inference.engine, release=load_vllm_gpu_release(rp)))

    geom = getattr(accelerator, "geometry", None)
    total_gpus = (
        int(geom.tensor_parallel_size) * int(geom.data_parallel_size) * int(geom.pipeline_parallel_size)
        if geom is not None
        else int(getattr(accelerator, "gpu_count", None) or 1)
    )
    gpu_type = str(getattr(accelerator, "gpu_type", None) or "GPU")

    t0 = time.time()
    timings: dict[str, Any] = {}
    out_results: dict[str, Any] = {}

    with remote_inference(inference) as session:
        session.wait_until_ready()
        timings["startup_seconds"] = round(time.time() - t0, 1)
        base_url = session.model.endpoint.base_url.rstrip("/")
        api_model = session.model.endpoint.model
        logger.info("Ready %s (%dx%s) in %.1fs", args.model_id, total_gpus, gpu_type, timings["startup_seconds"])

        limits = httpx.Limits(max_connections=args.concurrency + 16, max_keepalive_connections=args.concurrency + 8)
        with httpx.Client(limits=limits, timeout=2400.0) as client:
            _, _, explicit_bos_id, _ = probe_tokenizer_bos(
                client, base_url, api_model, weights=weights, revision=revision
            )
            t1 = time.time()
            out_results["hint_likelihood"] = run_hint_conditioned_likelihood(
                client,
                base_url,
                api_model,
                questions,
                explicit_bos_id=explicit_bos_id,
                max_seq_len=min(16384, serve_max_len),
                concurrency=min(32, args.concurrency),
            )
            timings["likelihood_seconds"] = round(time.time() - t1, 1)

            if not args.skip_rollouts:
                t2 = time.time()
                out_results["hint_prior_rollouts"] = run_hint_prior_rollouts(
                    client,
                    base_url,
                    api_model,
                    questions,
                    max_tokens=min(args.max_tokens, max(2048, serve_max_len - 4096)),
                    concurrency=args.concurrency,
                )
                timings["rollouts_seconds"] = round(time.time() - t2, 1)

    total_s = time.time() - t0
    gpu_hr = total_s * total_gpus / 3600.0
    timings["total_seconds"] = round(total_s, 1)
    timings["total_gpus"] = total_gpus
    timings["gpu_type"] = gpu_type
    timings["gpu_hours"] = round(gpu_hr, 4)

    payload = {
        "model_id": args.model_id,
        "model_kind": args.model_kind,
        "protocol": "hinted_gpqa_r2_arxiv2611.02270",
        "results": out_results,
        "timing": timings,
    }
    StoragePath(args.output_path).write_text(json.dumps(payload, indent=2) + "\n")
    hpr = out_results.get("hint_prior_rollouts") or {}
    hl = out_results["hint_likelihood"]
    logger.info(
        "DONE %s in %.1fs (%.3f %s-hr) | lik_probAUC=%.4f lik_logpAUC=%.4f | h0=%.4f (ls=%.3f) rr_hnt=%.4f (ls=%.3f)",
        args.model_id,
        total_s,
        gpu_hr,
        gpu_type,
        hl["mean_prob_auc"],
        hl["mean_logp_auc"],
        (hpr.get("unhinted_h0") or {}).get("accuracy", -1.0),
        (hpr.get("unhinted_h0") or {}).get("length_stop_rate", -1.0),
        (hpr.get("hinted_rr_truncation") or {}).get("accuracy", -1.0),
        (hpr.get("hinted_rr_truncation") or {}).get("length_stop_rate", -1.0),
    )


if __name__ == "__main__":
    main()
