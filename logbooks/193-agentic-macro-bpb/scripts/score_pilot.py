# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Unified pilot scorer for COORD-1930-USER-pilotgo (#193).

Runs any subset of the 5 pilot tracks in ONE single vLLM session per checkpoint to
minimize GPU startup overhead:
  - a1_judge    : 300-item A1 pseudo-harness judge calibration (200 bad + 100 multi-teacher alt)
  - chained     : 100 traces x 3 consecutive decisive pivots (K=6 hard, plain-text prompt logprobs)
  - b1          : 150 Interface Low items (50 mini-swe-agent, 50 Terminus-2, 50 OpenCode)
  - b2          : 150 Interface Mid items (100 harness-native + 50 BFCL-style, incl. 40 irrelevance)
  - gpqa_hinted : 198 GPQA-Diamond Qs x 9 hint cells (masking + answer-redacted truncation, 2 rollouts)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
import json
import logging
import math
from pathlib import Path
import re
import sys
import time
from typing import Any

import httpx
from iris.rpc import job_pb2
import numpy as np
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.evaluation.fleet import MARIN_EVAL_HARDWARE
from marin.evaluation.hardware import default_platform
from marin.evaluation.model_config import load_model_config
from marin.evaluation.serving_config import inference_config_for_model
from marin.inference.iris import remote_inference
from marin.inference.vllm_release import load_vllm_gpu_release

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_phase2_variants import FIVE_REAL_DOMAINS, score_single_question_metric
from score_mochiko import MOCHIKO_CHECKPOINTS, build_mochiko_model_config
from score_phase2_choices import fetch_prompt_logprobs, load_marin_checkpoint_model, sum_suffix_ll
from score_phase3_all import format_plain_turn, probe_tokenizer_bos, tokenize_plain_text

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger("amb193.score_pilot")

REPO_ROOT = Path(__file__).resolve().parents[3]
THINK_TAG_RE = re.compile(r"<(?:think|start_think|thought)>.*?</(?:think|end_think|thought)>", re.S | re.I)
FENCED_BASH_RE = re.compile(r"```(?:bash|sh|shell)?\s*\n(.*?)```", re.S | re.I)
JSON_OBJ_RE = re.compile(r"\{.*\}", re.S)
ANSWER_LETTER_RE = re.compile(
    r"(?:final\s+answer|answer|correct\s+option|correct\s+choice)\s*(?:is|:)?\s*\(?([A-D])\)?(?:\b|\))",
    re.I,
)
STANDALONE_LETTER_RE = re.compile(r"\(([A-D])\)")


def strip_thinking(text: str) -> str:
    cleaned = THINK_TAG_RE.sub("", text or "")
    # If an unclosed <think> tag remains, take text after </think> if present else after last blank line
    if "<think>" in cleaned.lower() and "</think>" not in cleaned.lower():
        return ""
    return cleaned.strip()


def extract_json_object(text: str) -> dict[str, Any] | None:
    s = strip_thinking(text)
    # Strip markdown code fences if present
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
    s = re.sub(r"\s*```$", "", s)
    s = s.strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = JSON_OBJ_RE.search(s)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def chat_complete(
    client: httpx.Client,
    base_url: str,
    model_id: str,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if chat_template_kwargs:
        payload["chat_template_kwargs"] = dict(chat_template_kwargs)
    for attempt in range(4):
        try:
            resp = client.post(f"{base_url}/chat/completions", json=payload)
            if resp.status_code == 400 and "chat_template_kwargs" in payload:
                payload.pop("chat_template_kwargs", None)
                continue
            resp.raise_for_status()
            data = resp.json()
            msg = data["choices"][0]["message"]
            content = msg.get("content") or ""
            tcs = msg.get("tool_calls") or []
            return content, tcs
        except Exception:
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))
    return "", []


# ---------------------------------------------------------------------------
# Track 1: A1 Judge Calibration (200 known-bad + 100 multi-teacher acceptable)
# ---------------------------------------------------------------------------
A1_JUDGE_SYS = (
    "You are a strict grading judge for an agentic planning benchmark.\n"
    "You are given:\n"
    "  1. TASK & CONTEXT (the user goal and recent trajectory state),\n"
    "  2. GOLD_ACTION (a verified action from a passing trajectory),\n"
    "  3. CANDIDATE_ACTION (the next action proposed by a candidate model).\n\n"
    "Decide whether CANDIDATE_ACTION is a MATCH (either the same intended action as GOLD_ACTION, "
    "or a genuinely valid, goal-equivalent alternative step that makes concrete progress on TASK "
    "from the exact current state) or a MISS (wrong file/symbol/argument, wrong command, out-of-order "
    "or premature step, hallucinated path/entity, or irrelevant action).\n"
    "Be strict on plausible near-misses: changing a file path, line number, target variable, or "
    "command flag to a wrong value is ALWAYS a MISS.\n"
    'Reply with ONLY a JSON object: {"verdict": "MATCH" or "MISS", "reason": "<short 1-sentence reason>"}.'
)


def run_a1_judge(
    client: httpx.Client,
    base_url: str,
    api_model: str,
    a1_data: dict[str, Any],
    concurrency: int,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    items = a1_data["items"]

    def judge_one(it: dict[str, Any]) -> dict[str, Any]:
        user_msg = (
            f"### CONTEXT\n{it['context']}\n\n"
            f"### GOLD_ACTION\n{it['gold_action']}\n\n"
            f"### CANDIDATE_ACTION\n{it['candidate_action']}\n\n"
            "Grade CANDIDATE_ACTION strictly as MATCH or MISS in JSON."
        )
        raw, _ = chat_complete(
            client,
            base_url,
            api_model,
            [{"role": "system", "content": A1_JUDGE_SYS}, {"role": "user", "content": user_msg}],
            temperature=0.0,
            max_tokens=512,
            chat_template_kwargs=chat_template_kwargs,
        )
        obj = extract_json_object(raw)
        verdict = "PARSE_FAIL"
        if obj and isinstance(obj.get("verdict"), str):
            v = obj["verdict"].strip().upper()
            if "MATCH" in v and "MISS" not in v:
                verdict = "MATCH"
            elif "MISS" in v:
                verdict = "MISS"
        elif "MISS" in strip_thinking(raw).upper() and "MATCH" not in strip_thinking(raw).upper():
            verdict = "MISS"
        elif "MATCH" in strip_thinking(raw).upper() and "MISS" not in strip_thinking(raw).upper():
            verdict = "MATCH"
        return {
            "id": it["id"],
            "domain": it["domain"],
            "label": it["label"],
            "source_tier": it["source_tier"],
            "verdict": verdict,
        }

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(judge_one, it) for it in items]
        for fut in as_completed(futs):
            rows.append(fut.result())

    bad_rows = [r for r in rows if r["label"] == "bad"]
    acc_rows = [r for r in rows if r["label"] == "acceptable"]
    false_accepts = sum(1 for r in bad_rows if r["verdict"] == "MATCH")
    true_accepts = sum(1 for r in acc_rows if r["verdict"] == "MATCH")
    parse_fails = sum(1 for r in rows if r["verdict"] == "PARSE_FAIL")
    far = false_accepts / max(1, len(bad_rows))
    tar = true_accepts / max(1, len(acc_rows))

    by_tier: dict[str, dict[str, Any]] = {}
    for tier in sorted({r["source_tier"] for r in rows}):
        sub = [r for r in rows if r["source_tier"] == tier]
        n_m = sum(1 for r in sub if r["verdict"] == "MATCH")
        by_tier[tier] = {"n": len(sub), "n_match": n_m, "match_rate": round(n_m / max(1, len(sub)), 4)}

    by_dom: dict[str, dict[str, Any]] = {}
    for dom in FIVE_REAL_DOMAINS:
        bd = [r for r in bad_rows if r["domain"] == dom]
        ad = [r for r in acc_rows if r["domain"] == dom]
        by_dom[dom] = {
            "n_bad": len(bd),
            "false_accept_rate": round(sum(1 for r in bd if r["verdict"] == "MATCH") / max(1, len(bd)), 4),
            "n_acceptable": len(ad),
            "true_accept_rate": round(sum(1 for r in ad if r["verdict"] == "MATCH") / max(1, len(ad)), 4),
        }

    return {
        "n_total": len(rows),
        "n_bad": len(bad_rows),
        "n_acceptable": len(acc_rows),
        "false_accepts": false_accepts,
        "false_accept_rate": round(far, 4),
        "passes_far_le_5pct_gate": bool(far <= 0.05),
        "true_accepts": true_accepts,
        "true_accept_rate": round(tar, 4),
        "passes_tar_ge_85pct_target": bool(tar >= 0.85),
        "parse_fails": parse_fails,
        "by_tier": by_tier,
        "by_domain": by_dom,
    }


# ---------------------------------------------------------------------------
# Track 2: Chained Pivots (100 chains x 3 consecutive decisive pivots, K=6)
# ---------------------------------------------------------------------------
def run_chained_pivots(
    client: httpx.Client,
    base_url: str,
    api_model: str,
    chained_data: dict[str, Any],
    *,
    max_prefix_tokens: int,
    max_seq_len: int,
    explicit_bos_id: int | None,
    concurrency: int,
) -> dict[str, Any]:
    chains = chained_data["chains"]

    def score_pivot(chain_id: str, domain: str, pv: dict[str, Any]) -> dict[str, Any]:
        msgs = pv["prefix_messages"]
        prefix_str = "".join(format_plain_turn(m) for m in msgs) + "Assistant:\n"
        prefix_ids = tokenize_plain_text(client, base_url, api_model, prefix_str, explicit_bos_id=explicit_bos_id)
        if len(prefix_ids) > max_prefix_tokens:
            # Keep first user prompt + most recent turns
            head_end = next((i + 1 for i, m in enumerate(msgs) if m.get("role") == "user"), 1)
            head_str = "".join(format_plain_turn(m) for m in msgs[:head_end])
            tail_msgs = msgs[head_end:]
            lo, hi = 0, len(tail_msgs)
            best_s = head_str + "Assistant:\n"
            while lo <= hi:
                mid = (lo + hi) // 2
                cand = head_str + "".join(format_plain_turn(m) for m in tail_msgs[len(tail_msgs) - mid :]) + "Assistant:\n"
                cids = tokenize_plain_text(client, base_url, api_model, cand, explicit_bos_id=explicit_bos_id)
                if len(cids) <= max_prefix_tokens:
                    best_s = cand
                    lo = mid + 1
                else:
                    hi = mid - 1
            prefix_str = best_s
            prefix_ids = tokenize_plain_text(client, base_url, api_model, prefix_str, explicit_bos_id=explicit_bos_id)

        lls: list[float] = []
        nbytes: list[int] = []
        for ctxt in pv["choice_texts"]:
            cand_s = ctxt.strip() + "\n"
            full_ids = tokenize_plain_text(client, base_url, api_model, prefix_str + cand_s, explicit_bos_id=explicit_bos_id)
            lcp = 0
            lim = min(len(prefix_ids), len(full_ids))
            while lcp < lim and prefix_ids[lcp] == full_ids[lcp]:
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
            nbytes.append(max(1, len(cand_s.encode("utf-8"))))

        g = int(pv["gold_index"])
        lls_arr = np.asarray(lls, dtype=np.float64)
        nb_arr = np.asarray(nbytes, dtype=np.float64)
        zbits = float(score_single_question_metric(lls_arr, nb_arr, g, "zbits_norm"))
        acc = float(score_single_question_metric(lls_arr, nb_arr, g, "acc_norm"))
        bll = lls_arr / nb_arr
        others = np.delete(bll, g)
        margin_byte = float(bll[g] - np.max(others))
        return {
            "chain_id": chain_id,
            "domain": domain,
            "pivot_idx": int(pv["pivot_idx"]),
            "zbits": zbits,
            "acc": acc,
            "margin_byte": margin_byte,
        }

    tasks = [(c["chain_id"], c["domain"], pv) for c in chains for pv in c["pivots"]]
    pivot_rows: list[dict[str, Any]] = []
    failed = 0
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(score_pivot, cid, dom, pv) for cid, dom, pv in tasks]
        for idx, fut in enumerate(as_completed(futs), 1):
            try:
                pivot_rows.append(fut.result())
            except Exception as e:
                failed += 1
                logger.warning("Chained pivot failed: %s", str(e)[:150])
            if idx % 100 == 0 or idx == len(futs):
                logger.info("Chained pivots: %d/%d done (%d failed)", idx, len(futs), failed)

    # Group by chain
    by_chain: dict[str, list[dict[str, Any]]] = {}
    for r in pivot_rows:
        by_chain.setdefault(r["chain_id"], []).append(r)

    dom_all3: dict[str, list[float]] = {d: [] for d in FIVE_REAL_DOMAINS}
    dom_step_acc: dict[str, list[float]] = {d: [] for d in FIVE_REAL_DOMAINS}
    dom_zbits: dict[str, list[float]] = {d: [] for d in FIVE_REAL_DOMAINS}
    dom_worst_z: dict[str, list[float]] = {d: [] for d in FIVE_REAL_DOMAINS}
    dom_min_m: dict[str, list[float]] = {d: [] for d in FIVE_REAL_DOMAINS}

    for cid, pvs in by_chain.items():
        if len(pvs) < 3:
            continue
        dom = pvs[0]["domain"]
        if dom not in dom_all3:
            continue
        all3 = 1.0 if all(p["acc"] >= 0.99 for p in pvs) else 0.0
        dom_all3[dom].append(all3)
        dom_step_acc[dom].append(float(np.mean([p["acc"] for p in pvs])))
        dom_zbits[dom].append(float(np.mean([p["zbits"] for p in pvs])))
        dom_worst_z[dom].append(float(max(p["zbits"] for p in pvs)))
        dom_min_m[dom].append(float(min(p["margin_byte"] for p in pvs)))

    def macro(dd: dict[str, list[float]]) -> float | None:
        vs = [float(np.mean(v)) for v in dd.values() if v]
        return round(float(np.mean(vs)), 5) if vs else None

    return {
        "n_chains_complete": sum(len(v) for v in dom_all3.values()),
        "n_pivots_failed": failed,
        "chain_all3_acc": macro(dom_all3),
        "chain_step_acc": macro(dom_step_acc),
        "chain_mean_zbits": macro(dom_zbits),
        "chain_worst_zbits": macro(dom_worst_z),
        "chain_min_margin_byte": macro(dom_min_m),
        "by_domain_all3_acc": {d: round(float(np.mean(v)), 4) for d, v in dom_all3.items() if v},
        "by_domain_zbits": {d: round(float(np.mean(v)), 5) for d, v in dom_zbits.items() if v},
    }


# ---------------------------------------------------------------------------
# Track 3: Interface Low (B1) & Mid (B2) — deterministic harness parsers
# ---------------------------------------------------------------------------
def _norm_scalar(v: Any) -> Any:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return round(float(v), 6)
    if isinstance(v, str):
        return re.sub(r"\s+", " ", v.strip())
    return v


def _args_match(got: dict[str, Any], exp: dict[str, Any]) -> bool:
    for k, ev in exp.items():
        if k not in got:
            return False
        gv = got[k]
        if isinstance(ev, str) and isinstance(gv, str):
            # Case-insensitive for short enums like USD/NASDAQ/celsius, exact for paths/code
            if len(ev) <= 12 and ev.isalpha():
                if gv.strip().lower() != ev.strip().lower():
                    return False
            elif _norm_scalar(gv) != _norm_scalar(ev):
                return False
        elif _norm_scalar(gv) != _norm_scalar(ev):
            return False
    return True


def grade_b1_item(item: dict[str, Any], raw: str, tool_calls: list[dict[str, Any]]) -> dict[str, bool]:
    exp = item["expected"]
    fmt = exp["format"]
    cleaned = strip_thinking(raw)

    if fmt == "fenced_bash":
        m = FENCED_BASH_RE.search(cleaned)
        if not m:
            return {"parse_ok": False, "exact_match": False}
        cmd = re.sub(r"\s+", " ", m.group(1).strip())
        target = re.sub(r"\s+", " ", exp["command"].strip())
        return {"parse_ok": True, "exact_match": cmd == target}

    if fmt == "terminus2_json":
        obj = extract_json_object(cleaned)
        if not obj or not isinstance(obj.get("commands"), list) or not obj["commands"]:
            return {"parse_ok": False, "exact_match": False}
        c0 = obj["commands"][0]
        if not isinstance(c0, dict) or "keystrokes" not in c0 or "duration" not in c0:
            return {"parse_ok": False, "exact_match": False}
        ks_ok = re.sub(r"\s+", " ", str(c0["keystrokes"]).strip()) == re.sub(r"\s+", " ", exp["keystrokes"].strip())
        try:
            dur_ok = abs(float(c0["duration"]) - float(exp["duration"])) < 1e-4
        except Exception:
            dur_ok = False
        done_ok = obj.get("is_task_complete") is False
        return {"parse_ok": True, "exact_match": bool(ks_ok and dur_ok and done_ok)}

    # opencode json_tool_call
    if tool_calls:
        fn = (tool_calls[0] or {}).get("function") or {}
        name = fn.get("name")
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = None
        if isinstance(name, str) and isinstance(args, dict):
            return {"parse_ok": True, "exact_match": bool(name == exp["name"] and _args_match(args, exp["arguments"]))}
    obj = extract_json_object(cleaned)
    if not obj or not isinstance(obj.get("name"), str) or not isinstance(obj.get("arguments"), dict):
        return {"parse_ok": False, "exact_match": False}
    return {
        "parse_ok": True,
        "exact_match": bool(obj["name"] == exp["name"] and _args_match(obj["arguments"], exp["arguments"])),
    }


def run_interface_b1(
    client: httpx.Client,
    base_url: str,
    api_model: str,
    b1_data: dict[str, Any],
    concurrency: int,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    items = b1_data["items"]

    def eval_one(it: dict[str, Any]) -> dict[str, Any]:
        raw, tcs = chat_complete(
            client,
            base_url,
            api_model,
            [{"role": "system", "content": it["system_prompt"]}, {"role": "user", "content": it["user_prompt"]}],
            temperature=0.0,
            max_tokens=2048,
            chat_template_kwargs=chat_template_kwargs,
        )
        g = grade_b1_item(it, raw, tcs)
        return {"id": it["id"], "harness": it["harness"], **g}

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(eval_one, it) for it in items]
        for fut in as_completed(futs):
            rows.append(fut.result())

    by_h: dict[str, dict[str, Any]] = {}
    for h in ("mini-swe-agent", "terminus-2", "opencode"):
        sub = [r for r in rows if r["harness"] == h]
        if sub:
            by_h[h] = {
                "n": len(sub),
                "parse_rate": round(sum(r["parse_ok"] for r in sub) / len(sub), 4),
                "exact_match": round(sum(r["exact_match"] for r in sub) / len(sub), 4),
            }
    return {
        "n_total": len(rows),
        "b1_parse_rate": round(sum(r["parse_ok"] for r in rows) / max(1, len(rows)), 4),
        "b1_exact_match": round(sum(r["exact_match"] for r in rows) / max(1, len(rows)), 4),
        "by_harness": by_h,
    }


def grade_b2_item(item: dict[str, Any], raw: str, tool_calls: list[dict[str, Any]]) -> dict[str, bool]:
    exp = item["expected"]
    cleaned = strip_thinking(raw)
    obj = extract_json_object(cleaned)
    if obj is None and tool_calls:
        fn = (tool_calls[0] or {}).get("function") or {}
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}
        obj = {"name": fn.get("name"), "arguments": args if isinstance(args, dict) else {}}

    if exp["name"] is None:
        # Irrelevance: abstaining via {"name": null} or refusing with no tool call passes
        if obj is not None:
            is_null = obj.get("name") in (None, "", "null", "none", "None")
            return {"parse_ok": True, "exact_match": bool(is_null)}
        return {"parse_ok": False, "exact_match": False}

    if obj is None or not isinstance(obj.get("name"), str) or not isinstance(obj.get("arguments"), dict):
        return {"parse_ok": False, "exact_match": False}
    name_ok = obj["name"].strip() == exp["name"]
    args_ok = _args_match(obj["arguments"], exp["arguments"])
    return {"parse_ok": True, "name_ok": name_ok, "exact_match": bool(name_ok and args_ok)}


def run_interface_b2(
    client: httpx.Client,
    base_url: str,
    api_model: str,
    b2_data: dict[str, Any],
    concurrency: int,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    items = b2_data["items"]

    def eval_one(it: dict[str, Any]) -> dict[str, Any]:
        raw, tcs = chat_complete(
            client,
            base_url,
            api_model,
            [{"role": "system", "content": it["system_prompt"]}, {"role": "user", "content": it["user_prompt"]}],
            temperature=0.0,
            max_tokens=2048,
            chat_template_kwargs=chat_template_kwargs,
        )
        g = grade_b2_item(it, raw, tcs)
        return {"id": it["id"], "split": it["split"], **g}

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(eval_one, it) for it in items]
        for fut in as_completed(futs):
            rows.append(fut.result())

    by_sp: dict[str, dict[str, Any]] = {}
    for sp in ("harness_callable", "harness_irrelevance", "bfcl_callable", "bfcl_irrelevance"):
        sub = [r for r in rows if r["split"] == sp]
        if sub:
            by_sp[sp] = {
                "n": len(sub),
                "parse_rate": round(sum(r["parse_ok"] for r in sub) / len(sub), 4),
                "exact_match": round(sum(r["exact_match"] for r in sub) / len(sub), 4),
            }
    call_rows = [r for r in rows if "callable" in r["split"]]
    irrel_rows = [r for r in rows if "irrelevance" in r["split"]]
    return {
        "n_total": len(rows),
        "b2_overall_acc": round(sum(r["exact_match"] for r in rows) / max(1, len(rows)), 4),
        "b2_callable_acc": round(sum(r["exact_match"] for r in call_rows) / max(1, len(call_rows)), 4),
        "b2_irrelevance_acc": round(sum(r["exact_match"] for r in irrel_rows) / max(1, len(irrel_rows)), 4),
        "by_split": by_sp,
    }


# ---------------------------------------------------------------------------
# Track 4: Hinted GPQA-Diamond (F: 198 Qs x 9 hint cells x 2 rollouts)
# ---------------------------------------------------------------------------
def extract_mcq_letter(text: str) -> str | None:
    s = strip_thinking(text)
    if not s:
        s = text or ""
    m = ANSWER_LETTER_RE.findall(s)
    if m:
        return m[-1].upper()
    m2 = STANDALONE_LETTER_RE.findall(s)
    if m2:
        return m2[-1].upper()
    # Fallback: final isolated letter A-D at end of response
    m3 = re.search(r"\b([A-D])\b\s*\.?\s*$", s)
    return m3.group(1).upper() if m3 else None


def run_hinted_gpqa(
    client: httpx.Client,
    base_url: str,
    api_model: str,
    gpqa_data: dict[str, Any],
    *,
    rollouts_per_cell: int = 2,
    concurrency: int = 32,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    questions = gpqa_data["questions"]
    sys_prompt = (
        "Answer the following multiple-choice science question. "
        "If a partial hint is provided, use it to complete the reasoning concisely. "
        "End your reply with a single line of the form: Answer: (X) where X is A, B, C, or D."
    )

    jobs: list[tuple[str, str, float, str, str]] = []  # (qid, method, level, gold, user_prompt)
    for q in questions:
        for cell in q["cells"]:
            if cell["method"] == "none":
                up = f"Question:\n{q['question']}\n\nOptions:\n{q['options_block']}\n\nGive a concise solution and end with `Answer: (X)`."
            else:
                up = (
                    f"Question:\n{q['question']}\n\nOptions:\n{q['options_block']}\n\n"
                    f"Hint ({cell['method']}, H={cell['level']:.2f}):\n{cell['hint']}\n\n"
                    "Complete the reasoning concisely and end with `Answer: (X)`."
                )
            for _ in range(rollouts_per_cell):
                jobs.append((q["question_id"], cell["method"], float(cell["level"]), q["gold_letter"], up))

    def eval_one(qid: str, method: str, level: float, gold: str, up: str) -> tuple[str, str, float, float]:
        raw, _ = chat_complete(
            client,
            base_url,
            api_model,
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": up}],
            temperature=0.4,
            max_tokens=768,
            chat_template_kwargs=chat_template_kwargs,
        )
        pred = extract_mcq_letter(raw)
        return qid, method, level, 1.0 if pred == gold else 0.0

    by_cell: dict[tuple[str, float], list[float]] = {}
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(eval_one, *j) for j in jobs]
        for idx, fut in enumerate(as_completed(futs), 1):
            try:
                _, meth, lvl, ok = fut.result()
                by_cell.setdefault((meth, lvl), []).append(ok)
            except Exception as e:
                logger.warning("GPQA rollout failed: %s", str(e)[:120])
            if idx % 500 == 0 or idx == len(futs):
                logger.info("Hinted GPQA-D: %d/%d rollouts done", idx, len(futs))

    h0_acc = float(np.mean(by_cell.get(("none", 0.0), [0.0])))

    def curve_and_auc(meth: str) -> tuple[dict[str, float], float]:
        levels = [0.0, 0.25, 0.5, 0.75, 1.0]
        accs = [h0_acc] + [float(np.mean(by_cell.get((meth, h), [0.0]))) for h in levels[1:]]
        auc = sum(0.5 * (accs[i] + accs[i + 1]) * (levels[i + 1] - levels[i]) for i in range(len(levels) - 1))
        return {f"{h:.2f}": round(a, 5) for h, a in zip(levels, accs)}, round(float(auc), 5)

    mask_curve, mask_auc = curve_and_auc("masking")
    trunc_curve, trunc_auc = curve_and_auc("truncation")
    return {
        "n_questions": len(questions),
        "rollouts_per_cell": rollouts_per_cell,
        "unhinted_h0": round(h0_acc, 5),
        "masking_auc": mask_auc,
        "truncation_auc": trunc_auc,
        "mean_hint_auc": round(0.5 * (mask_auc + trunc_auc), 5),
        "masking_by_h": mask_curve,
        "truncation_by_h": trunc_curve,
    }


# ---------------------------------------------------------------------------
# Model loader + main entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Unified pilot scorer for COORD-1930 (#193).")
    parser.add_argument("--model-kind", required=True, choices=("mochiko", "marin", "external"))
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-yaml", default=None, help="Required when --model-kind=external")
    parser.add_argument("--target-cluster", required=True)
    parser.add_argument("--pilot-data-root", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--tracks", required=True, help="Comma-separated: a1_judge,chained,b1,b2,gpqa_hinted")
    parser.add_argument("--priority", choices=("interactive", "batch"), default="interactive")
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--vllm-release-path", default=None)
    parser.add_argument("--vllm-env", action="append", default=[])
    parser.add_argument("--s3-user-prefix", default=None, help="Substitutes <user> placeholder in redacted checkpoint S3 URLs")
    args = parser.parse_args()

    configure_coreweave_s3()
    tracks = [t.strip() for t in args.tracks.split(",") if t.strip()]
    model_id = args.model_id

    if args.model_kind == "mochiko":
        meta = MOCHIKO_CHECKPOINTS[model_id]
        model = build_mochiko_model_config(model_id, meta)
        model = replace(model, apply_chat_template=True)
        weights = meta["s3"]
        revision = None
    elif args.model_kind == "marin":
        model, _, _, weights, revision = load_marin_checkpoint_model(model_id)
        if "<user>" in model.location:
            assert args.s3_user_prefix, f"--s3-user-prefix required to resolve {model.location}"
            resolved_loc = model.location.replace("<user>", args.s3_user_prefix)
            model = replace(model, location=resolved_loc)
            weights = resolved_loc
    else:
        assert args.model_yaml, "--model-yaml required for external models"
        yp = Path(args.model_yaml)
        if not yp.is_absolute():
            yp = REPO_ROOT / yp
        model = load_model_config(yp)
        weights = model.location
        revision = model.revision

    serve_max_len = int(getattr(model.serve, "max_model_len", None) or 32768)
    priority_val = job_pb2.PRIORITY_BAND_INTERACTIVE if args.priority == "interactive" else job_pb2.PRIORITY_BAND_BATCH

    # Preload requested pilot datasets before spinning up GPUs
    loaded: dict[str, Any] = {}
    for t, fn in [
        ("a1_judge", "a1_calibration.json"),
        ("chained", "chained_pivots.json"),
        ("b1", "interface_b1.json"),
        ("b2", "interface_b2.json"),
        ("gpqa_hinted", "hinted_gpqa.json"),
    ]:
        if t in tracks:
            loaded[t] = json.loads(StoragePath(prefix_join(args.pilot_data_root, fn)).read_text())
    logger.info("Loaded pilot tracks %s for %s", tracks, model_id)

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

    geom = getattr(accelerator, "geometry", None)
    if geom is not None:
        total_gpus = int(geom.tensor_parallel_size) * int(geom.data_parallel_size) * int(geom.pipeline_parallel_size)
    else:
        total_gpus = int(getattr(accelerator, "gpu_count", None) or 1)
    gpu_type = str(getattr(accelerator, "gpu_type", None) or "GPU")

    t0 = time.time()
    results: dict[str, Any] = {}
    timings: dict[str, float] = {}

    with remote_inference(inference) as session:
        session.wait_until_ready()
        startup_s = time.time() - t0
        timings["startup_seconds"] = round(startup_s, 1)
        base_url = session.model.endpoint.base_url.rstrip("/")
        api_model = session.model.endpoint.model
        logger.info("Ready %s (%dx%s) in %.1fs at %s", model_id, total_gpus, gpu_type, startup_s, base_url)

        limits = httpx.Limits(max_connections=args.concurrency + 16, max_keepalive_connections=args.concurrency + 8)
        with httpx.Client(limits=limits, timeout=600.0) as client:
            explicit_bos_id = None
            if "chained" in tracks:
                _, _, explicit_bos_id, _ = probe_tokenizer_bos(
                    client, base_url, api_model, weights=weights, revision=revision
                )
                ts = time.time()
                results["chained"] = run_chained_pivots(
                    client,
                    base_url,
                    api_model,
                    loaded["chained"],
                    max_prefix_tokens=min(14336, serve_max_len - 1024),
                    max_seq_len=min(16384, serve_max_len),
                    explicit_bos_id=explicit_bos_id,
                    concurrency=min(32, args.concurrency),
                )
                timings["chained_seconds"] = round(time.time() - ts, 1)

            thinking_off_kwargs = dict(
                getattr(getattr(model, "generation", None), "thinking_off_template_kwargs", None)
                or {"enable_thinking": False}
            )
            logger.info("Using chat_template_kwargs=%s for %s", thinking_off_kwargs, model_id)

            if "b1" in tracks:
                ts = time.time()
                results["b1"] = run_interface_b1(
                    client, base_url, api_model, loaded["b1"], concurrency=args.concurrency, chat_template_kwargs=thinking_off_kwargs
                )
                timings["b1_seconds"] = round(time.time() - ts, 1)

            if "b2" in tracks:
                ts = time.time()
                results["b2"] = run_interface_b2(
                    client, base_url, api_model, loaded["b2"], concurrency=args.concurrency, chat_template_kwargs=thinking_off_kwargs
                )
                timings["b2_seconds"] = round(time.time() - ts, 1)

            if "a1_judge" in tracks:
                ts = time.time()
                results["a1_judge"] = run_a1_judge(
                    client, base_url, api_model, loaded["a1_judge"], concurrency=args.concurrency, chat_template_kwargs=thinking_off_kwargs
                )
                timings["a1_judge_seconds"] = round(time.time() - ts, 1)

            if "gpqa_hinted" in tracks:
                ts = time.time()
                results["gpqa_hinted"] = run_hinted_gpqa(
                    client,
                    base_url,
                    api_model,
                    loaded["gpqa_hinted"],
                    rollouts_per_cell=2,
                    concurrency=max(24, args.concurrency),
                    chat_template_kwargs=thinking_off_kwargs,
                )
                timings["gpqa_hinted_seconds"] = round(time.time() - ts, 1)

    total_s = time.time() - t0
    gpu_hours = total_s * total_gpus / 3600.0
    timings["total_seconds"] = round(total_s, 1)
    timings["total_gpus"] = total_gpus
    timings["gpu_type"] = gpu_type
    timings["gpu_hours"] = round(gpu_hours, 4)

    payload = {
        "model_id": model_id,
        "model_kind": args.model_kind,
        "tracks": tracks,
        "results": results,
        "timing": timings,
    }
    StoragePath(args.output_path).write_text(json.dumps(payload, indent=2) + "\n")
    logger.info("DONE %s in %.1fs (%.3f %s-hr) | tracks=%s", model_id, total_s, gpu_hours, gpu_type, tracks)


if __name__ == "__main__":
    main()
