# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Live vLLM post-mortem diagnostic for the #242 Snowball Snappy port (logbooks#247).

Runs on 4x H100 (cw-rno2a, BATCH priority, full compilation & CUDA graphs ON — never eager):
  1. Audits Snowball v0.25 config.json and the #242 Snappy sidecar (`h3_orth_runtime_hook.npz`).
  2. Harvests real Snowball v0.25 test prefixes from the sealed Reno December baseline traces
     plus #242's own calibration panel:
       - out-of-sample real runaway loops (length-stopped or #115 cheap-strict, NOT benign ARC grids)
       - matched non-loop controls
       - benign finished ARC-AGI-2 grids
       - #242 in-sample calibration strict loops
  3. Sequentially runs three real vLLM servers (TP1/DP4/EP4, marin-fork wheel, CUDA graphs ON):
       (A) Baseline Snowball v0.25 (unmodified Worker)
       (B) Exact unmodified #242 H3OrthWorker + sidecar (measures real logit deltas & loop exit)
       (C) TelemetryH3OrthWorker (measures exact CUDA-graphed gate firing rates & SAE clamp norms
           separately on each prefix cohort, plus verifies apply_xsa/layer.forward execution).
  4. Saves the full JSON report to S3 and prints a compact summary.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import hashlib
import io
import json
import math
import os
import re
import sys
import time
import zlib
from collections import Counter
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np
from evalrecords.records import read_record
from evalrecords.rollout_results import SCORED_OUTCOMES, logical_samples, terminal_attempts
from finestore.reader import ReadView
from marin.inference.config import InferenceModelConfig
from marin.inference.vllm_server import (
    IsolatedCudaVllm,
    VllmCompilationCacheMode,
    VllmEnvironment,
    VllmLauncherWithEnvironment,
    VllmType,
)
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from loop_onset import detect_strict_loop

SNOWBALL_CKPT = "s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226/m1-d"
EVAL_ROOT = "s3://marin-rno2a/marin/experiments/snowball-v02-merge-20261226/m1-d-full-december"
SNAPPY_242_DIR = "s3://marin-rno2a/marin/experiments/snowball-v025-followup/variants/snappy/2027.01.01.2"
PANEL_242_S3 = "s3://marin-rno2a/marin/experiments/snowball-v025-followup/mechanism/2027.01.01-token.2/panel.jsonl.gz"
DEFAULT_OUT_S3 = "s3://marin-rno2a/marin/experiments/snowball-deloop-v2/postmortem/vllm_diag_v1.json"

WORD_RE = re.compile(r"\S+")


def _cheap_115_strict(text: str) -> bool:
    """Canonical #115 lexical repetition signal (tail zlib < 0.12, uniq 8-gram < 0.45, or >=120w block)."""
    if len(text) < 256:
        return False
    tail = text[-4096:].encode("utf-8", errors="ignore")
    if tail:
        zratio = len(zlib.compress(tail, level=6)) / max(len(tail), 1)
        if zratio < 0.12:
            return True
    words = WORD_RE.findall(text[-16000:])
    if len(words) >= 64:
        grams = [tuple(words[i : i + 8]) for i in range(len(words) - 7)]
        if grams and (len(set(grams)) / len(grams)) < 0.45:
            return True
    if len(words) >= 240:
        for block in (120, 160, 200):
            if len(words) < 2 * block:
                continue
            seen: dict[tuple[str, ...], int] = {}
            for i in range(0, len(words) - block + 1, 20):
                key = tuple(words[i : i + block])
                prev = seen.get(key)
                if prev is not None and i - prev >= block:
                    return True
                seen[key] = i
    return False


def _download_tokenizer(hf_s3: str, local_dir: Path) -> Any:
    local_dir.mkdir(parents=True, exist_ok=True)
    base = StoragePath(hf_s3.rstrip("/"))
    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja"):
        src = base / fname
        if src.exists():
            (local_dir / fname).write_bytes(src.read_bytes())
    return AutoTokenizer.from_pretrained(str(local_dir), local_files_only=True)


def inspect_checkpoint_and_sidecar(work_dir: Path) -> tuple[dict[str, Any], Path]:
    """Read Snowball config.json and #242 sidecar, returning audit dict and local metadata dir."""
    ckpt_cfg = json.loads((StoragePath(SNOWBALL_CKPT) / "config.json").read_text())
    src = StoragePath(SNAPPY_242_DIR)
    manifest_bytes = (src / "h3_orth_export_manifest.json").read_bytes()
    sidecar_bytes = (src / "h3_orth_runtime_hook.npz").read_bytes()
    sha = hashlib.sha256(sidecar_bytes).hexdigest()
    manifest = json.loads(manifest_bytes)

    meta_dir = work_dir / "h3-orth-metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    (meta_dir / "h3_orth_export_manifest.json").write_bytes(manifest_bytes)
    (meta_dir / "h3_orth_runtime_hook.npz").write_bytes(sidecar_bytes)

    arrays_summary: dict[str, Any] = {}
    with np.load(io.BytesIO(sidecar_bytes), allow_pickle=False) as z:
        spec = json.loads(str(z["spec_json"].item()))
        for k in sorted(z.files):
            if k == "spec_json":
                continue
            arr = z[k]
            entry: dict[str, Any] = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
            if arr.dtype.kind in ("f", "i", "u"):
                f = arr.astype(np.float64)
                entry.update(
                    min=round(float(f.min()), 6),
                    max=round(float(f.max()), 6),
                    l2_norm=round(float(np.linalg.norm(f)), 6),
                )
                if k.endswith("delta_scale"):
                    flat = f.reshape(-1)
                    entry["nonzero_heads"] = {int(i): round(float(v), 4) for i, v in enumerate(flat) if abs(v) > 1e-6}
                elif k.endswith("_b") or k.endswith("sharpness"):
                    entry["values"] = [round(float(v), 6) for v in f.reshape(-1)]
                elif k.endswith("thresh") or k.endswith("alpha"):
                    entry["p50"] = round(float(np.median(f)), 6)
            else:
                entry["value"] = arr.tolist()
            arrays_summary[k] = entry

    audit = {
        "checkpoint_config": {
            k: ckpt_cfg.get(k)
            for k in (
                "model_type",
                "num_hidden_layers",
                "hidden_size",
                "num_attention_heads",
                "num_key_value_heads",
                "head_dim",
                "global_every",
                "sliding_window",
                "use_xsa",
                "num_experts",
                "num_experts_per_tok",
                "vocab_size",
            )
            if k in ckpt_cfg
        },
        "sidecar_sha256": sha,
        "manifest": manifest,
        "spec_json": spec,
        "arrays": arrays_summary,
    }
    return audit, meta_dir


def _extract_tokens_and_stop(
    tokenizer: Any,
    sample: dict[str, Any],
    attempt: dict[str, Any],
    raw_obj: dict[str, Any] | None,
) -> tuple[list[int], list[int], str, str]:
    """Extract (prompt_ids, resp_ids, resp_text, stop_reason) using rollout tokens if present."""
    stop = str(attempt.get("stop_reason") or "")
    prompt_msgs = sample.get("prompt_messages") or []
    p_ids: list[int] = []
    r_ids: list[int] = []
    resp_text = ""

    if raw_obj is not None:
        convs = raw_obj.get("conversations") or []
        if convs:
            conv = convs[-1]
            p_ids = list(conv.get("prompt_token_ids") or [])
            r_ids = list(conv.get("response_token_ids") or [])
            if not stop:
                stop = str(conv.get("stop_reason") or conv.get("finish_reason") or "")
            if not prompt_msgs and conv.get("messages"):
                prompt_msgs = [m for m in conv["messages"] if m.get("role") != "assistant"]
            if conv.get("steps"):
                turn = (conv["steps"][0] or {}).get("turn") or {}
                if not p_ids:
                    p_ids = list(turn.get("prompt_token_ids") or [])
                if not r_ids:
                    r_ids = list(turn.get("response_token_ids") or [])
                if not stop:
                    stop = str(turn.get("finish_reason") or "")
                raw_msg = (turn.get("metadata") or {}).get("evaluation_raw_message") or turn.get("message") or {}
                if isinstance(raw_msg, dict):
                    reasoning = raw_msg.get("reasoning_content") or raw_msg.get("reasoning") or ""
                    content = raw_msg.get("content") or ""
                    end_think = "<|end_think|>" if "<|end_think|>" in tokenizer.get_vocab() else "</think>"
                    if reasoning and content:
                        resp_text = f"{reasoning}{end_think}\n{content}"
                    elif reasoning:
                        resp_text = reasoning
                    else:
                        resp_text = content

    if not resp_text:
        resp_text = str(sample.get("output") or "")
    if p_ids and r_ids:
        if not resp_text:
            resp_text = tokenizer.decode(r_ids, skip_special_tokens=False)
        return p_ids, r_ids, resp_text, stop

    if prompt_msgs:
        try:
            rendered = tokenizer.apply_chat_template(
                prompt_msgs, add_generation_prompt=True, enable_thinking=True, tokenize=True
            )
            p_ids = list(rendered["input_ids"]) if isinstance(rendered, dict) or hasattr(rendered, "input_ids") else list(rendered)
        except Exception:
            txt = "\n\n".join(str(m.get("content") or "") for m in prompt_msgs)
            p_ids = list(tokenizer.encode(txt, add_special_tokens=True))
    else:
        p_ids = list(tokenizer.encode(str(sample.get("prompt_text") or ""), add_special_tokens=True))

    r_ids = list(tokenizer.encode(resp_text, add_special_tokens=False))
    return p_ids, r_ids, resp_text, stop


def build_diagnostic_prefixes(tokenizer: Any, max_prompt_tokens: int = 12288) -> list[dict[str, Any]]:
    """Build 4 labeled cohorts of real Snowball v0.25 prefixes."""
    runs = json.loads((HERE / "december-m1d-runs.json").read_text())
    target_benches = ("arc-agi-2", "ifbench", "genomeqa", "supergpqa-2500", "mrcr", "pdbthink", "longbench-v2")

    # Also track #242 calibration panel trace IDs so OOS loops are strictly disjoint from #242 training!
    panel_rows = [
        json.loads(line)
        for line in gzip.decompress(StoragePath(PANEL_242_S3).read_bytes()).splitlines()
        if line.strip()
    ]
    panel_strict = [r for r in panel_rows if r.get("role") == "strict_loop" and r.get("benchmark") != "arc-agi-2"]
    panel_uids = {str(r.get("uid", "")) for r in panel_rows}

    cohorts: list[dict[str, Any]] = []

    # Cohort D: #242 in-sample calibration strict loops (non-ARC, up to 10)
    cal_found = 0
    for idx, r in enumerate(panel_strict):
        if cal_found >= 10:
            break
        eval_ids = list(r["eval_token_ids"])
        onset_abs = int(r["onset_abs"])
        period = max(1, int(r["period"]))
        cut = min(len(eval_ids), onset_abs + max(2 * period, 96))
        if cut < 300 or cut > max_prompt_tokens:
            continue
        cohorts.append(
            {
                "id": f"cal242_{cal_found:02d}_{r['benchmark']}",
                "cohort": "cal242_strict",
                "benchmark": r["benchmark"],
                "period": period,
                "onset_abs": onset_abs,
                "prefix_len": cut,
                "prefix_ids": eval_ids[:cut],
                "expected_next_id": eval_ids[cut] if cut < len(eval_ids) else eval_ids[cut - period],
                "loop_unit_ids": eval_ids[onset_abs : onset_abs + period],
            }
        )
        cal_found += 1

    # Cohorts A (OOS real runaway loops), B (matched non-loop controls), C (benign finished ARC grids)
    per_bench_loop_cap = 5
    per_bench_ctrl_cap = 2
    benign_arc_cap = 6

    n_benign_arc = 0
    for bench in target_benches:
        t_bench = time.time()
        run_dir = f"{EVAL_ROOT}/{runs[bench]}"
        rec = read_record(f"{run_dir}/record.json")
        view = ReadView(rec.results_path)
        samples = {(row["trial_id"], row["doc_id"]): row for row in logical_samples(view)}
        terms = terminal_attempts(view)

        found_loops = 0
        found_ctrls = 0
        scanned = 0
        blob_reads = 0
        # Split into likely-loop candidates (up to 40) and finished candidates (up to 25) so we always collect controls & benign ARC grids
        likely_items = []
        finished_items = []
        for item in terms.items():
            _, att = item
            if att.get("outcome") not in SCORED_OUTCOMES:
                continue
            si = samples.get((f"{att['dataset']}/{att['trial']}/{att['retry']}", att["task_id"])) or {}
            out = str(si.get("output") or "")
            sr = str(att.get("stop_reason") or "")
            if sr in ("length", "max_tokens") or not out or _cheap_115_strict(out):
                likely_items.append(item)
            else:
                finished_items.append(item)

        scan_queue = likely_items[:45] + finished_items[:30]
        for key, attempt in scan_queue:
            if found_loops >= per_bench_loop_cap and found_ctrls >= per_bench_ctrl_cap and (
                bench != "arc-agi-2" or n_benign_arc >= benign_arc_cap
            ):
                break
            scanned += 1
            sample_info = samples.get((f"{attempt['dataset']}/{attempt['trial']}/{attempt['retry']}", attempt["task_id"])) or {}
            out_preview = str(sample_info.get("output") or "")
            sr_preview = str(attempt.get("stop_reason") or "")
            is_likely_loop = (sr_preview in ("length", "max_tokens")) or (not out_preview) or _cheap_115_strict(out_preview)
            need_loop = found_loops < per_bench_loop_cap
            need_ctrl = found_ctrls < per_bench_ctrl_cap
            need_benign = (bench == "arc-agi-2") and (n_benign_arc < benign_arc_cap)
            if not is_likely_loop and not need_ctrl and not need_benign:
                continue
            if is_likely_loop and not need_loop and not need_benign:
                continue

            blob_key = attempt.get("result_blob")
            raw_obj = None
            if blob_key:
                blob_reads += 1
                raw_bytes = view.read_blob(blob_key)
                if raw_bytes:
                    raw_obj = json.loads(raw_bytes)
            prompt_ids, resp_ids, resp_text, stop_reason = _extract_tokens_and_stop(
                tokenizer, sample_info, attempt, raw_obj
            )
            if len(resp_ids) < 256 or not prompt_ids:
                continue

            match = detect_strict_loop(resp_ids, max_period=4096, min_repeats=3.0, min_run_tokens=64)
            is_len_stop = stop_reason in ("length", "max_tokens")
            is_cheap = _cheap_115_strict(resp_text)
            is_runaway = (match is not None) and (is_len_stop or is_cheap)

            tid = str(attempt.get("task_id") or key[1])
            uid_guess = f"snowball_v025|{bench}|{tid}|t{key[2]}"
            if uid_guess in panel_uids:
                continue

            if is_runaway and match is not None and found_loops < per_bench_loop_cap:
                onset_abs = len(prompt_ids) + match.onset_resp
                cut_resp = min(len(resp_ids), match.onset_resp + max(2 * match.period, 96))
                total_len = len(prompt_ids) + cut_resp
                if 300 <= total_len <= max_prompt_tokens and cut_resp < len(resp_ids):
                    full_ids = prompt_ids + resp_ids[:cut_resp]
                    cohorts.append(
                        {
                            "id": f"oos_loop_{bench}_{found_loops:02d}",
                            "cohort": "oos_runaway_loop",
                            "benchmark": bench,
                            "period": int(match.period),
                            "onset_abs": int(onset_abs),
                            "prefix_len": len(full_ids),
                            "prefix_ids": full_ids,
                            "expected_next_id": int(resp_ids[cut_resp]),
                            "loop_unit_ids": [int(x) for x in resp_ids[match.onset_resp : match.onset_resp + match.period]],
                            "stop_reason": stop_reason,
                        }
                    )
                    found_loops += 1
            elif (
                bench == "arc-agi-2"
                and match is not None
                and not is_runaway
                and not is_len_stop
                and n_benign_arc < benign_arc_cap
            ):
                onset_abs = len(prompt_ids) + match.onset_resp
                cut_resp = min(len(resp_ids), match.onset_resp + max(2 * match.period, 64))
                total_len = len(prompt_ids) + cut_resp
                if 300 <= total_len <= max_prompt_tokens and cut_resp < len(resp_ids):
                    full_ids = prompt_ids + resp_ids[:cut_resp]
                    cohorts.append(
                        {
                            "id": f"benign_arc_{n_benign_arc:02d}",
                            "cohort": "benign_arc_grid",
                            "benchmark": bench,
                            "period": int(match.period),
                            "onset_abs": int(onset_abs),
                            "prefix_len": len(full_ids),
                            "prefix_ids": full_ids,
                            "expected_next_id": int(resp_ids[cut_resp]),
                            "loop_unit_ids": [int(x) for x in resp_ids[match.onset_resp : match.onset_resp + match.period]],
                            "stop_reason": stop_reason,
                        }
                    )
                    n_benign_arc += 1
            elif match is None and not is_len_stop and not is_cheap and found_ctrls < per_bench_ctrl_cap:
                cut_resp = min(len(resp_ids) - 64, max(512, len(resp_ids) // 2))
                total_len = len(prompt_ids) + cut_resp
                if 512 <= total_len <= max_prompt_tokens and cut_resp > 256:
                    full_ids = prompt_ids + resp_ids[:cut_resp]
                    cohorts.append(
                        {
                            "id": f"ctrl_{bench}_{found_ctrls:02d}",
                            "cohort": "non_loop_control",
                            "benchmark": bench,
                            "period": 0,
                            "onset_abs": -1,
                            "prefix_len": len(full_ids),
                            "prefix_ids": full_ids,
                            "expected_next_id": int(resp_ids[cut_resp]),
                            "loop_unit_ids": [],
                            "stop_reason": stop_reason,
                        }
                    )
                    found_ctrls += 1
        print(
            f"[prefixes] {bench}: loops={found_loops} ctrls={found_ctrls} benign_arc={n_benign_arc if bench=='arc-agi-2' else 0} "
            f"(scanned={scanned}, blobs={blob_reads}, {time.time() - t_bench:.1f}s)",
            flush=True,
        )

    counts = Counter(c["cohort"] for c in cohorts)
    print(f"[prefixes] Built {len(cohorts)} prefixes: {dict(counts)}", flush=True)
    return cohorts


async def _query_server(
    base_url: str,
    served_name: str,
    items: list[dict[str, Any]],
    tokenizer: Any,
    *,
    run_continuations: bool = True,
) -> dict[str, dict[str, Any]]:
    timeout = aiohttp.ClientTimeout(total=1800)
    sem = asyncio.Semaphore(8)
    out: dict[str, dict[str, Any]] = {}

    async with aiohttp.ClientSession(timeout=timeout) as session:
        async def one(item: dict[str, Any]) -> None:
            async with sem:
                # 1. Exact next-token top-20 logprobs right at prefix end
                lp_req = {
                    "model": served_name,
                    "prompt": item["prefix_ids"],
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "logprobs": 20,
                }
                async with session.post(f"{base_url}/completions", json=lp_req) as resp:
                    if resp.status != 200:
                        raise RuntimeError(f"lp HTTP {resp.status}: {await resp.text()}")
                    lp_data = await resp.json()
                c0 = lp_data["choices"][0]
                lp0 = c0["logprobs"]
                top_lp = (lp0.get("top_logprobs") or [{}])[0] or {}
                top1_tok = (lp0.get("tokens") or [""])[0]
                top1_lp = float((lp0.get("token_logprobs") or [0.0])[0] or 0.0)

                entry: dict[str, Any] = {
                    "top1_token": top1_tok,
                    "top1_logprob": top1_lp,
                    "top_logprobs": {k: float(v) for k, v in top_lp.items()},
                }

                if run_continuations:
                    for tag, temp, top_p in (("greedy", 0.0, 1.0), ("sample", 0.6, 0.95)):
                        gen_req = {
                            "model": served_name,
                            "prompt": item["prefix_ids"],
                            "max_tokens": 256,
                            "temperature": temp,
                            "top_p": top_p,
                            "seed": 42,
                        }
                        async with session.post(f"{base_url}/completions", json=gen_req) as resp:
                            if resp.status != 200:
                                raise RuntimeError(f"gen HTTP {resp.status}: {await resp.text()}")
                            gdata = await resp.json()
                        gc = gdata["choices"][0]
                        gtext = gc.get("text") or ""
                        gids = tokenizer.encode(gtext, add_special_tokens=False)
                        # Check whether the continuation stays in a verbatim periodic loop
                        tail_ids = item["prefix_ids"][-min(1024, len(item["prefix_ids"])) :] + gids
                        m_cont = detect_strict_loop(gids, max_period=256, min_repeats=2.5, min_run_tokens=48)
                        # Also check direct period continuation from prefix if period <= 256
                        p = int(item["period"])
                        exact_cont_frac = 0.0
                        if p > 0 and len(gids) >= 16:
                            matches = 0
                            for i, tok in enumerate(gids):
                                pos_t = len(tail_ids) - len(gids) + i
                                if pos_t >= p and tail_ids[pos_t - p] == tok:
                                    matches += 1
                            exact_cont_frac = matches / len(gids)
                        entry[tag] = {
                            "finish_reason": gc.get("finish_reason"),
                            "n_tokens": len(gids),
                            "continues_loop_detector": m_cont is not None,
                            "exact_period_match_frac": round(exact_cont_frac, 4),
                            "still_looping": (m_cont is not None) or (exact_cont_frac >= 0.70),
                            "preview": gtext[:200],
                        }
                out[item["id"]] = entry

        await asyncio.gather(*(one(it) for it in items))
    return out


def _telemetry_cmd(dump_dir: Path, seq: int, action: str, label: str, expected_workers: int = 4) -> dict[str, Any]:
    cmd_path = dump_dir / "cmd.json"
    tmp_path = dump_dir / "cmd.json.tmp"
    tmp_path.write_text(json.dumps({"seq": seq, "action": action, "label": label}))
    tmp_path.replace(cmd_path)

    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        acks = list(dump_dir.glob(f"ack_{seq}_pid_*.ok"))
        if len(acks) >= expected_workers:
            break
        time.sleep(0.1)

    if action == "zero":
        return {"acked": len(list(dump_dir.glob(f"ack_{seq}_pid_*.ok")))}

    # Aggregate across all DP worker ranks
    agg: dict[str, dict[str, float | int]] = {}
    snaps = sorted(dump_dir.glob(f"snap_{label}_pid_*.json"))
    for sp in snaps:
        d = json.loads(sp.read_text())
        for lk, metrics in d.items():
            dst = agg.setdefault(lk, {})
            for mk, val in metrics.items():
                if "max" in mk:
                    dst[mk] = max(float(dst.get(mk, 0.0)), float(val))
                else:
                    dst[mk] = (dst.get(mk, 0) + val)

    # Compute derived rates
    derived: dict[str, Any] = {"n_workers_acked": len(snaps), "raw": agg, "rates": {}}
    for lk, m in agg.items():
        toks = max(1, int(m.get("tokens", 0)))
        r: dict[str, Any] = {
            "tokens": int(m.get("tokens", 0)),
            "fwd_calls": int(m.get("fwd_calls", 0)),
            "pg_gt_zero_rate": round(int(m.get("pg_gt_zero_tokens", 0)) / toks, 4),
            "pg_ge_half_rate": round(int(m.get("pg_ge_half_tokens", 0)) / toks, 4),
        }
        if "xsa_calls" in m:
            r["xsa_calls"] = int(m["xsa_calls"])
            r["xsa_max_abs_delta"] = round(float(m["xsa_max_abs_delta"]), 6)
            r["f2_raw_mean_p"] = round(float(m["f2_raw_p_sum"]) / toks, 5)
            r["f2_raw_fire05_rate"] = round(int(m["f2_raw_fire05"]) / toks, 5)
            r["f2_gated_mean_p"] = round(float(m["f2_gated_p_sum"]) / toks, 5)
            r["f2_gated_fire05_rate"] = round(int(m["f2_gated_fire05"]) / toks, 5)
            r["f2_gated_fire01_rate"] = round(int(m["f2_gated_fire01"]) / toks, 5)
            r["f2_gated_max_p"] = round(float(m["f2_gated_max_p"]), 5)
        if "latch_gated_p_sum" in m:
            r["latch_raw_mean_p"] = round(float(m["latch_raw_p_sum"]) / toks, 5)
            r["latch_raw_fire05_rate"] = round(int(m["latch_raw_fire05"]) / toks, 5)
            r["latch_gated_mean_p"] = round(float(m["latch_gated_p_sum"]) / toks, 5)
            r["latch_gated_fire05_rate"] = round(int(m["latch_gated_fire05"]) / toks, 5)
            r["latch_gated_fire01_rate"] = round(int(m["latch_gated_fire01"]) / toks, 5)
            r["latch_gated_max_p"] = round(float(m["latch_gated_max_p"]), 5)
        if "clamp_nonzero_tokens" in m:
            r["clamp_nonzero_rate"] = round(int(m["clamp_nonzero_tokens"]) / toks, 5)
            r["clamp_mean_rel_norm"] = round(float(m["clamp_rel_norm_sum"]) / toks, 6)
            r["clamp_max_rel_norm"] = round(float(m["clamp_rel_norm_max"]), 6)
            r["clamp_mean_abs_norm"] = round(float(m["clamp_abs_norm_sum"]) / toks, 5)
            r["clamp_mean_h_norm"] = round(float(m["clamp_h_norm_sum"]) / toks, 3)
        derived["rates"][lk] = r
    return derived


def _compare_logits(base_res: dict[str, dict[str, Any]], hook_res: dict[str, dict[str, Any]], items: list[dict[str, Any]]) -> dict[str, Any]:
    by_cohort: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        cid = it["id"]
        b = base_res[cid]
        h = hook_res[cid]
        b_lp = b["top_logprobs"]
        h_lp = h["top_logprobs"]
        shared = sorted(set(b_lp) & set(h_lp))
        abs_diffs = [abs(b_lp[t] - h_lp[t]) for t in shared]
        # Top-1 baseline token logprob shift
        b_top1 = b["top1_token"]
        top1_shift = (h_lp[b_top1] - b_lp[b_top1]) if b_top1 in h_lp and b_top1 in b_lp else None
        # Exact KL over union (approx using min -20 floor for missing)
        union = set(b_lp) | set(h_lp)
        kl = 0.0
        for t in union:
            pb = math.exp(b_lp.get(t, -20.0))
            kl += pb * (b_lp.get(t, -20.0) - h_lp.get(t, -20.0))
        row = {
            "id": cid,
            "benchmark": it["benchmark"],
            "period": it["period"],
            "prefix_len": it["prefix_len"],
            "top1_flip": b["top1_token"] != h["top1_token"],
            "base_top1": b["top1_token"],
            "hook_top1": h["top1_token"],
            "base_top1_lp": round(b["top1_logprob"], 5),
            "hook_top1_lp": round(h["top1_logprob"], 5),
            "base_top1_shift": round(top1_shift, 5) if top1_shift is not None else None,
            "shared_mean_abs_dlp": round(float(np.mean(abs_diffs)), 5) if abs_diffs else None,
            "shared_max_abs_dlp": round(float(np.max(abs_diffs)), 5) if abs_diffs else None,
            "approx_kl": round(max(0.0, kl), 5),
            "base_greedy_loop": b["greedy"]["still_looping"],
            "hook_greedy_loop": h["greedy"]["still_looping"],
            "base_sample_loop": b["sample"]["still_looping"],
            "hook_sample_loop": h["sample"]["still_looping"],
            "base_greedy_exact_frac": b["greedy"]["exact_period_match_frac"],
            "hook_greedy_exact_frac": h["greedy"]["exact_period_match_frac"],
            "base_sample_exact_frac": b["sample"]["exact_period_match_frac"],
            "hook_sample_exact_frac": h["sample"]["exact_period_match_frac"],
        }
        by_cohort.setdefault(it["cohort"], []).append(row)

    summary: dict[str, Any] = {}
    for cohort, rows in by_cohort.items():
        n = len(rows)
        dlps = [r["shared_mean_abs_dlp"] for r in rows if r["shared_mean_abs_dlp"] is not None]
        max_dlps = [r["shared_max_abs_dlp"] for r in rows if r["shared_max_abs_dlp"] is not None]
        kls = [r["approx_kl"] for r in rows]
        summary[cohort] = {
            "n": n,
            "top1_flip_count": sum(1 for r in rows if r["top1_flip"]),
            "top1_flip_rate": round(sum(1 for r in rows if r["top1_flip"]) / max(1, n), 4),
            "mean_abs_dlp": round(float(np.mean(dlps)), 5) if dlps else None,
            "p95_abs_dlp": round(float(np.percentile(dlps, 95)), 5) if dlps else None,
            "max_abs_dlp": round(float(np.max(max_dlps)), 5) if max_dlps else None,
            "mean_approx_kl": round(float(np.mean(kls)), 5) if kls else None,
            "base_greedy_still_looping": sum(1 for r in rows if r["base_greedy_loop"]),
            "hook_greedy_still_looping": sum(1 for r in rows if r["hook_greedy_loop"]),
            "base_sample_still_looping": sum(1 for r in rows if r["base_sample_loop"]),
            "hook_sample_still_looping": sum(1 for r in rows if r["hook_sample_loop"]),
            "rows": rows,
        }
    return summary


def _make_vllm_env(
    *,
    port: int,
    served_name: str,
    worker_cls: str | None,
    metadata_dir: Path | None,
    extra_pythonpath: Path | None,
    compile_cache_dir: Path,
    extra_env: dict[str, str] | None = None,
) -> VllmEnvironment:
    cli_args = [
        "--data-parallel-size",
        "4",
        "--enable-expert-parallel",
        "--max-model-len",
        "32768",
        "--max-num-batched-tokens",
        "7168",
        "--max-num-seqs",
        "32",
        "--dtype",
        "bfloat16",
        "--trust-remote-code",
        "--load-format",
        "runai_streamer",
        "--model-loader-extra-config",
        json.dumps({"distributed": True}),
        "--served-model-name",
        served_name,
        "--gpu-memory-utilization",
        "0.90",
    ]
    if worker_cls is not None:
        assert metadata_dir is not None
        cli_args.extend(
            [
                "--worker-cls",
                worker_cls,
                "--additional-config",
                json.dumps({"h3_orth_metadata_path": str(metadata_dir)}),
            ]
        )
    env_vars: dict[str, str] = {"VLLM_CACHE_ROOT": str(compile_cache_dir)}
    if extra_pythonpath is not None:
        inherited = os.environ.get("PYTHONPATH")
        env_vars["PYTHONPATH"] = os.pathsep.join([str(extra_pythonpath), inherited] if inherited else [str(extra_pythonpath)])
    if extra_env:
        env_vars.update(extra_env)

    launcher = VllmLauncherWithEnvironment(
        IsolatedCudaVllm(source=VllmType.MARIN_FORK),
        environment=env_vars,
    )
    model_cfg = InferenceModelConfig(name=served_name, path=SNOWBALL_CKPT, engine_kwargs={})
    return VllmEnvironment(
        model_cfg,
        host="127.0.0.1",
        port=port,
        timeout_seconds=1800,
        extra_args=cli_args,
        launcher=launcher,
        compilation_cache_mode=VllmCompilationCacheMode.CALLER_MANAGED,
        wait_for_ready=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-s3", default=DEFAULT_OUT_S3)
    args = parser.parse_args()

    configure_coreweave_s3()
    work_dir = Path("/tmp/snowball_postmortem_vllm")
    work_dir.mkdir(parents=True, exist_ok=True)

    print("[stage1] Inspecting Snowball v0.25 checkpoint config and #242 Snappy sidecar...", flush=True)
    sidecar_audit, meta_dir = inspect_checkpoint_and_sidecar(work_dir)
    print("SIDECAR_AUDIT_JSON", json.dumps(sidecar_audit, sort_keys=True), flush=True)

    print("[stage2] Loading Snowball tokenizer and building real diagnostic prefixes...", flush=True)
    tokenizer = _download_tokenizer(SNOWBALL_CKPT, work_dir / "tokenizer")
    prefixes = build_diagnostic_prefixes(tokenizer, max_prompt_tokens=12288)
    if not prefixes:
        raise RuntimeError("No diagnostic prefixes harvested!")

    legacy_pkg = HERE / "legacy_242"

    # Server A: Unmodified Baseline Snowball v0.25 (compilation & CUDA graphs ON)
    print("[stage3A] Booting Baseline vLLM (4x H100 DP4/EP4, CUDA graphs ON)...", flush=True)
    t0 = time.monotonic()
    with _make_vllm_env(
        port=21101,
        served_name="snowball-baseline",
        worker_cls=None,
        metadata_dir=None,
        extra_pythonpath=None,
        compile_cache_dir=work_dir / "cache_baseline",
    ) as env_base:
        print(f"[stage3A] Baseline ready in {time.monotonic() - t0:.1f}s at {env_base.server_url}", flush=True)
        base_res = asyncio.run(_query_server(env_base.server_url, "snowball-baseline", prefixes, tokenizer, run_continuations=True))

    # Server B: Exact unmodified #242 H3OrthWorker (compilation & CUDA graphs ON)
    print("[stage3B] Booting Unmodified #242 H3OrthWorker vLLM (CUDA graphs ON)...", flush=True)
    t1 = time.monotonic()
    with _make_vllm_env(
        port=21102,
        served_name="snowball-snappy-242",
        worker_cls="skyrl_train.inference_engines.vllm.grug_h3_worker.H3OrthWorker",
        metadata_dir=meta_dir,
        extra_pythonpath=legacy_pkg,
        compile_cache_dir=work_dir / "cache_snappy242",
    ) as env_hook:
        print(f"[stage3B] Snappy #242 ready in {time.monotonic() - t1:.1f}s at {env_hook.server_url}", flush=True)
        hook_res = asyncio.run(_query_server(env_hook.server_url, "snowball-snappy-242", prefixes, tokenizer, run_continuations=True))

    comparison = _compare_logits(base_res, hook_res, prefixes)
    print("LOGIT_AND_CONTINUATION_SUMMARY", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in comparison.items()}, indent=2), flush=True)

    # Server C: TelemetryH3OrthWorker (exact same forward math + CUDA-graphed gate & clamp stats per cohort)
    print("[stage3C] Booting TelemetryH3OrthWorker vLLM (CUDA graphs ON)...", flush=True)
    telem_dir = work_dir / "telemetry"
    telem_dir.mkdir(parents=True, exist_ok=True)
    t2 = time.monotonic()
    telemetry_by_cohort: dict[str, Any] = {}
    telem_logit_check: dict[str, Any] = {}
    with _make_vllm_env(
        port=21103,
        served_name="snowball-snappy-telem",
        worker_cls="skyrl_train.inference_engines.vllm.telemetry_h3_worker.TelemetryH3OrthWorker",
        metadata_dir=meta_dir,
        extra_pythonpath=legacy_pkg,
        compile_cache_dir=work_dir / "cache_telem",
        extra_env={"H3_TELEMETRY_DIR": str(telem_dir)},
    ) as env_telem:
        print(f"[stage3C] Telemetry ready in {time.monotonic() - t2:.1f}s at {env_telem.server_url}", flush=True)
        # First zero out warmup/profiling counters
        seq = 1
        _telemetry_cmd(telem_dir, seq, "zero", "warmup_reset")
        for cohort_name in ("oos_runaway_loop", "non_loop_control", "benign_arc_grid", "cal242_strict"):
            subset = [p for p in prefixes if p["cohort"] == cohort_name]
            if not subset:
                continue
            res_sub = asyncio.run(
                _query_server(env_telem.server_url, "snowball-snappy-telem", subset, tokenizer, run_continuations=False)
            )
            # Quick parity verify vs unmodified H3OrthWorker
            flips = sum(1 for p in subset if res_sub[p["id"]]["top1_token"] != hook_res[p["id"]]["top1_token"])
            telem_logit_check[cohort_name] = {"n": len(subset), "top1_diff_vs_unmodified_hook": flips}
            seq += 1
            telemetry_by_cohort[cohort_name] = _telemetry_cmd(telem_dir, seq, "snapshot_and_zero", cohort_name)
            print(
                f"TELEMETRY_COHORT {cohort_name}",
                json.dumps(telemetry_by_cohort[cohort_name]["rates"], sort_keys=True),
                flush=True,
            )

    grug_sources = {}
    src_file = telem_dir / "grugmoe_sources.json"
    if src_file.exists():
        grug_sources = json.loads(src_file.read_text())

    report = {
        "sidecar_audit": sidecar_audit,
        "prefix_counts": dict(Counter(p["cohort"] for p in prefixes)),
        "logit_and_continuation_comparison": comparison,
        "telemetry_by_cohort": telemetry_by_cohort,
        "telemetry_parity_check": telem_logit_check,
        "grugmoe_sources_meta": {
            "use_xsa_L19": grug_sources.get("use_xsa_L19"),
            "attn_attrs_L19": grug_sources.get("attn_attrs_L19"),
            "attn_forward_has_apply_xsa": "apply_xsa" in str(grug_sources.get("attn_forward", "")),
        },
        "grugmoe_sources": grug_sources,
    }
    out_path = StoragePath(args.out_s3)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"POSTMORTEM_REPORT_WRITTEN {args.out_s3}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
