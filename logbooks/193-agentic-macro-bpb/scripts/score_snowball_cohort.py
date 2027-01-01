# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Unified scorer for the COORD-0755 stratified Snowball cohort (#193).

Runs in a single 4xH100 vLLM session per HF-verified Snowball checkpoint:
  1. C10_plain (template-free plain text, 827 mid+late 5-domain questions, K=6 hard)
     and C10_native (model's own chat template, exact same 827 questions & K=6 pool).
  2. Full-length unhinted GPQA-Diamond (198 questions, when --run-gpqa), strictly
     separating infra errors (excluded/invalid) from model length stops (0.0).
  3. Faithful real-harness Terminus-2 A3 evaluation (20 Harbor tasks, k=0% and k=50%,
     when --run-a3), run concurrently with GPQA-D to overlap Daytona container I/O
     with vLLM decoding.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import replace
import json
import logging
import math
from pathlib import Path
import random
import re
import shutil
import sys
from tempfile import TemporaryDirectory
import time
from typing import Any

import httpx
from huggingface_hub import hf_hub_download, snapshot_download
from iris.rpc import job_pb2
import numpy as np
from openai import AsyncOpenAI
import pyarrow.parquet as pq
from rigging.filesystem.factory import open_url
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rolloutengine.agents.terminus.agent import TerminusOptions, TerminusParser, terminus_harness
from rolloutengine.chat import ChatModel
from rolloutengine.engine import RolloutEngine
from rolloutengine.models import RolloutLimits, TaskRolloutSpec, TraceMode
from shellbox.deployment import ShellboxConfig
from shellbox.image import InlineFile, TaskResource
from shellbox.machine import Backend
from shellbox.requirements import MachineRuntimeSpec
from taskcompendium.importers.harbor.package import JobSettings, PackageTests, lower_package
from taskcompendium.models import ConversationInput, Source, TaskSpec, TextMessage

from experiments.evaluation.benchmarks.agentic import OT_TBLITE, TERMINAL_BENCH_2
from experiments.evaluation.benchmarks.harbor import edit_package, image_lock
from experiments.evaluation.fleet import MARIN_EVAL_HARDWARE
from marin.evaluation.hardware import default_platform
from marin.evaluation.model_config import ModelConfig, load_model_config
from marin.evaluation.serving_config import inference_config_for_model
from marin.inference.iris import remote_inference
from marin.inference.vllm_release import load_vllm_gpu_release

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_phase2_choices import (
    SNOWBALL_YAML,
    build_external_choice_sequences,
    fetch_prompt_logprobs,
    sum_suffix_ll,
)

GPQA_REPO = "Idavidrein/gpqa"
GPQA_REV = "83022cefff930aea54f654c0b282e74b9eeda5c6"
GPQA_SEED = 20261231
THINK_TAG_RE = re.compile(
    r"(?:<think>.*?</think>|<\|start_think\|>.*?<\|end_think\|>)",
    re.DOTALL | re.IGNORECASE,
)
STRICT_ANSWER_RE = re.compile(
    r"(?:final\s+answer|answer)\s*(?:is|:)\s*\(?([A-D])\)?(?:\s*\.?\s*$|\s*[.\n])",
    re.I | re.M,
)
BOXED_LETTER_RE = re.compile(r"\\boxed\{\s*\(?([A-D])\)?\s*\}", re.I)


def wait_for_vllm_endpoint(base_url: str, max_wait_seconds: float = 3600.0) -> None:
    """Wait until the vLLM proxy /v1/models endpoint returns HTTP 200 (handles BATCH preemption recovery)."""
    deadline = time.time() + max_wait_seconds
    logged = False
    while time.time() < deadline:
        try:
            resp = httpx.get(f"{base_url.rstrip('/')}/models", timeout=15.0)
            if resp.status_code == 200:
                if logged:
                    logger.info("vLLM endpoint %s recovered and ready", base_url)
                return
        except Exception:
            pass
        if not logged:
            logger.warning("vLLM endpoint %s unavailable (likely BATCH preemption); waiting for worker recovery...", base_url)
            logged = True
        time.sleep(15.0)
    raise RuntimeError(f"vLLM endpoint {base_url} did not recover within {max_wait_seconds:.0f}s")


def raw_tokenize(
    client: httpx.Client,
    base_url: str,
    model_id: str,
    prompt: str,
    *,
    add_special_tokens: bool = True,
    max_retries: int = 16,
) -> list[int]:
    """Call vLLM /tokenize endpoint with raw prompt text (zero chat template), waiting across BATCH preemptions."""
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
            if "503" in str(exc) or "502" in str(exc) or "Connect" in type(exc).__name__:
                wait_for_vllm_endpoint(base_url)
            elif attempt + 1 < max_retries:
                time.sleep(min(2.0**attempt, 30.0))
    raise RuntimeError(f"raw_tokenize failed: {last_err}")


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
        tc: dict[str, Any] = {}
        cc: dict[str, Any] = {}
        for fname, dest in (("tokenizer_config.json", tc), ("config.json", cc)):
            try:
                local = hf_hub_download(repo_id=weights, filename=fname, revision=revision)
                dest.update(json.loads(Path(local).read_text()))
            except Exception:
                pass
        if tc.get("add_bos_token") is not False:
            bos_tok = tc.get("bos_token")
            if isinstance(bos_tok, dict):
                bos_tok = bos_tok.get("content")
            cfg_bos = cc.get("bos_token_id")
            if isinstance(cfg_bos, list):
                cfg_bos = cfg_bos[0] if cfg_bos else None
            if isinstance(bos_tok, str) and bos_tok:
                explicit_bos_token = bos_tok
                bos_ids = raw_tokenize(client, base_url, model_id, bos_tok, add_special_tokens=False)
                if len(bos_ids) == 1:
                    explicit_bos_id = int(bos_ids[0])
                elif isinstance(cfg_bos, int):
                    explicit_bos_id = int(cfg_bos)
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


def load_gpqa_diamond_questions(seed: int = GPQA_SEED) -> list[dict[str, Any]]:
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
        })
    return questions


def grade_mcq_fail_closed(content: str, finish_reason: str | None, gold_letter: str) -> dict[str, Any]:
    """Fail-closed MCQ grader: length stops -> 0, unclosed think -> 0, missing answer -> 0."""
    if finish_reason == "length":
        return {"correct": 0.0, "parsed": None, "length_stop": True, "parse_fail": False}
    if not content:
        return {"correct": 0.0, "parsed": None, "length_stop": False, "parse_fail": True}
    cleaned = THINK_TAG_RE.sub("", content)
    low = cleaned.lower()
    if ("<think>" in low and "</think>" not in low) or ("<|start_think|>" in low and "<|end_think|>" not in low):
        return {"correct": 0.0, "parsed": None, "length_stop": False, "parse_fail": True}
    cleaned = cleaned.strip()

    m = STRICT_ANSWER_RE.findall(cleaned)
    pred = m[-1].upper() if m else None
    if pred is None:
        mb = BOXED_LETTER_RE.findall(cleaned)
        if mb:
            pred = mb[-1].upper()
    if pred is None:
        lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
        last_line = lines[-1] if lines else ""
        ml = re.fullmatch(r"\(?([A-D])\)?\.?", last_line)
        if ml:
            pred = ml.group(1).upper()
    if pred is None:
        return {"correct": 0.0, "parsed": None, "length_stop": False, "parse_fail": True}
    return {"correct": 1.0 if pred == gold_letter else 0.0, "parsed": pred, "length_stop": False, "parse_fail": False}


def _make_prefixed_task(base_task: TaskSpec, k: int, task_rec: dict[str, Any]) -> TaskSpec:
    """Return TaskSpec with live k% gold prefix executed during container setup."""
    if k == 0:
        return base_task
    script = task_rec["k50_script"] if k == 50 else task_rec["k75_script"]
    display = task_rec["k50_display"] if k == 50 else task_rec["k75_display"]
    prefix_res = TaskResource(
        path="setup_files/_a3_prefix.sh",
        source=InlineFile(content_base64=base64.b64encode(script.encode("utf-8")).decode("ascii")),
        mode="0755",
    )
    req = base_task.environment_requirements
    wd = req.working_directory
    run_cmd = (
        f"cd {wd} && bash /setup_files/_a3_prefix.sh && rm -f /setup_files/_a3_prefix.sh"
        if wd
        else "bash /setup_files/_a3_prefix.sh && rm -f /setup_files/_a3_prefix.sh"
    )
    new_req = req.model_copy(update={"setup_commands": (*req.setup_commands, run_cmd)})
    new_res = base_task.resources.model_copy(update={"worker": (*base_task.resources.worker, prefix_res)})
    orig_text = base_task.context.events[0].content
    addon = (
        f"\n\n---\n"
        f"IMPORTANT CONTEXT (resuming from {k}% gold state):\n"
        f"A previous engineer already completed the first {k}% of the work inside this container by executing:\n"
        f"```bash\n{display}\n```\n"
        f"The container is already in the state produced by those commands. Inspect the current workspace and "
        f"complete the remaining work to satisfy all requirements within your turn budget.\n"
    )
    new_ctx = ConversationInput(events=(TextMessage(role="user", content=orig_text + addon),))
    return base_task.model_copy(
        update={
            "id": f"{base_task.id}:k{k}",
            "context": new_ctx,
            "environment_requirements": new_req,
            "resources": new_res,
        }
    )


async def run_a3_episodes(
    base_url: str,
    api_model: str,
    serve_max_len: int,
    interleaved_thinking: bool,
    verified_tasks: list[dict[str, Any]],
    *,
    k_levels: tuple[int, ...],
    max_main_turns: int,
    max_output_tokens: int,
    concurrency: int,
) -> dict[str, Any]:
    """Run real Terminus-2 episodes in Daytona containers across k in k_levels and grade with Harbor tests."""
    ds_meta = {
        "ot-tblite": (OT_TBLITE.source.repo, OT_TBLITE.source.revision, image_lock(OT_TBLITE.image_lock_name), OT_TBLITE.edits),
        "terminal-bench-2.0": (TERMINAL_BENCH_2.source.repo, TERMINAL_BENCH_2.source.revision, image_lock(TERMINAL_BENCH_2.image_lock_name), TERMINAL_BENCH_2.edits),
    }
    needed_ds = sorted({t["dataset"] for t in verified_tasks})
    tmp_dirs: list[TemporaryDirectory] = []
    task_dirs_by_key: dict[tuple[str, str], Path] = {}
    for ds in needed_ds:
        repo, rev, _, _ = ds_meta[ds]
        td = TemporaryDirectory(prefix=f"a3-hf-{ds}-")
        tmp_dirs.append(td)
        root = Path(snapshot_download(repo, repo_type="dataset", revision=rev, local_dir=td.name))
        for p in root.rglob("task.toml"):
            task_dirs_by_key[(ds, p.parent.name)] = p.parent

    base_tasks: dict[str, TaskSpec] = {}
    for rec in verified_tasks:
        ds, tname = rec["dataset"], rec["task_name"]
        _, _, lock, edits = ds_meta[ds]
        with TemporaryDirectory(prefix=f"a3-low-{tname[:20]}-") as tmp:
            work = Path(tmp) / tname
            shutil.copytree(task_dirs_by_key[(ds, tname)], work)
            if edits:
                edit_package(work, edits)
            lowered = lower_package(
                work,
                task_id=rec["task_id"],
                source=Source(dataset=ds, revision="pinned", row=tname, importer_revision="amb193-r2"),
                rule=PackageTests(),
                image_digests=lock,
                job=JobSettings(),
            )
            base_tasks[rec["task_id"]] = lowered.task

    options = TerminusOptions(
        parser=TerminusParser.JSON,
        max_input_tokens=min(serve_max_len - 1024, 65536),
        max_output_tokens=min(max_output_tokens, max(2048, serve_max_len // 4)),
        served_max_model_len=serve_max_len,
        interleaved_thinking=interleaved_thinking,
        max_main_turns=max_main_turns,
        setup_timeout=180.0,
    )
    deployment = ShellboxConfig(
        order=(Backend.DAYTONA,),
        options={Backend.DAYTONA: {"api_key_env": "DAYTONA_EVAL_API_KEY", "image_build": "declarative"}},
    )

    jobs = [(rec, k) for rec in verified_tasks for k in k_levels]
    sem = asyncio.Semaphore(concurrency)

    async with (
        deployment.context(cleanup_timeout=60) as machines,
        AsyncOpenAI(base_url=base_url, api_key="EMPTY", timeout=600.0) as client,
    ):
        model = ChatModel(client, api_model, max_tokens=None)
        engine = RolloutEngine(machines=machines, harnesses={"terminus-2": terminus_harness(options)})

        async def run_one(rec: dict[str, Any], k: int) -> dict[str, Any]:
            async with sem:
                for ep_attempt in range(2):
                    if ep_attempt > 0:
                        await asyncio.to_thread(wait_for_vllm_endpoint, base_url)
                    t_start = time.time()
                    task = _make_prefixed_task(base_tasks[rec["task_id"]], k, rec)
                    req = task.environment_requirements
                    runtime = MachineRuntimeSpec(
                        network=req.network,
                        cpus=req.cpus or 2,
                        memory_mb=req.memory_mb or 4096,
                        storage_mb=req.storage_mb or 10240,
                        gpus=0,
                        startup_timeout=240,
                        cleanup_timeout=60,
                    )
                    limits = RolloutLimits(
                        max_turns=max_main_turns + 4,
                        max_total_tokens=None,
                        model_turn_timeout=300.0,
                        tool_turn_timeout=120.0,
                        total_turn_timeout=None,
                        attempt_timeout=600.0,
                        verifier_timeout=180.0,
                        cleanup_timeout=60.0,
                    )
                    spec = TaskRolloutSpec(
                        task=task,
                        harness="terminus-2",
                        task_machine=runtime,
                        verifier_machine=None,
                        limits=limits,
                        trace=TraceMode.MESSAGES,
                    )
                    try:
                        graded = await engine.run_task(spec, model)
                        rew = float(getattr(graded.grade, "reward", 0.0) or 0.0)
                        solved = 1.0 if rew >= 0.99 else 0.0
                        convs = getattr(graded.rollout, "conversations", ()) or ()
                        turns = sum(len(getattr(c, "steps", ()) or ()) for c in convs)
                        stop_reason = str(getattr(graded.rollout, "stop_reason", ""))
                        outcome = str(getattr(graded.grade, "outcome", "ok"))
                        err = None
                        infra_fail = False
                    except Exception as exc:
                        rew = 0.0
                        solved = 0.0
                        turns = 0
                        stop_reason = "error"
                        outcome = "error"
                        err = f"{type(exc).__name__}: {str(exc)[:180]}"
                        infra_fail = is_infra_error_text(err)
                    elapsed = round(time.time() - t_start, 1)
                    row = {
                        "task_id": rec["task_id"],
                        "dataset": rec["dataset"],
                        "k": k,
                        "reward": round(rew, 4),
                        "solved": solved,
                        "turns": turns,
                        "stop_reason": stop_reason,
                        "outcome": outcome,
                        "infra_fail": infra_fail,
                        "error": err,
                        "seconds": elapsed,
                    }
                    logger.info(
                        "A3 %-38s k=%2d | solved=%.0f rew=%.2f turns=%2d | %.1fs %s",
                        rec["task_id"][:38],
                        k,
                        solved,
                        rew,
                        turns,
                        elapsed,
                        f"ERR={err[:60]}" if err else "",
                    )
                    if not infra_fail or ep_attempt == 1:
                        return row
                return row

        episode_rows = list(await asyncio.gather(*(run_one(rec, k) for rec, k in jobs)))

    for td in tmp_dirs:
        td.cleanup()

    return {
        "n_tasks": len(verified_tasks),
        "k_levels": list(k_levels),
        "max_main_turns": max_main_turns,
        "episodes": episode_rows,
    }

FIVE_REAL_DOMAINS = (
    "swe_repair",
    "terminal",
    "browsing_search",
    "math_code",
    "long_context_retrieval",
)
LOG2E = 1.0 / math.log(2.0)


def select_hard_k6_positions(tiers: list[str], ranks: list[int], gold_pos: int, k: int = 6) -> list[int]:
    """Select gold_pos plus k-1 hardest distractors (exact C10 hard_only pool recipe)."""
    n = len(tiers)
    picked = [gold_pos]
    if k <= 1:
        return picked

    def _by_tier(want: str) -> list[int]:
        items = [(ranks[i], i) for i in range(n) if i != gold_pos and tiers[i] == want]
        items.sort()
        return [i for _, i in items]

    order = _by_tier("near_miss") + _by_tier("same_trace") + _by_tier("hard_domain") + _by_tier("easy_domain")
    for i in order:
        if len(picked) >= k:
            break
        if i not in picked:
            picked.append(i)
    return sorted(picked)


def score_zbits_and_acc_norm(lls: np.ndarray, nbytes: np.ndarray, gold_local_idx: int) -> tuple[float, float]:
    """Return (zbits_norm, acc_norm) identical to analyze_phase2_variants.score_single_question_metric."""
    norm_s = lls / np.maximum(nbytes, 1.0)
    mu = float(np.mean(norm_s))
    sd = float(np.std(norm_s))
    z = (norm_s - mu) / max(sd, 1e-6)
    m = float(np.max(z))
    log_z = m + math.log(float(np.sum(np.exp(z - m))))
    zbits = float((log_z - z[gold_local_idx]) * LOG2E)
    acc = 1.0 if int(np.argmax(norm_s)) == gold_local_idx else 0.0
    return zbits, acc


def item_bootstrap_sd(by_dom: dict[str, list[float]], n_boot: int = 500, seed: int = 20261228) -> float:
    """Bootstrap standard deviation of the equal-weight 5-domain macro mean."""
    doms = [d for d, vs in by_dom.items() if vs]
    if not doms:
        return 0.0
    rng = np.random.default_rng(seed)
    arrs = [np.asarray(by_dom[d], dtype=np.float64) for d in doms]
    means = np.zeros(n_boot, dtype=np.float64)
    for arr in arrs:
        idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
        means += np.mean(arr[idx], axis=1)
    means /= len(arrs)
    return float(np.std(means))


def _canonical_args_json(raw_args: Any) -> str:
    if isinstance(raw_args, str):
        try:
            return json.dumps(json.loads(raw_args), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        except Exception:
            return raw_args.strip()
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
        args_str = _canonical_args_json(fn.get("arguments", "{}"))
        parts.append(f"Action: {name}({args_str})")
    return "\n".join(parts).strip()


def format_plain_prefix(prefix_messages: list[dict[str, Any]]) -> str:
    """Render prefix turns in plain text ending with the Assistant completion cue."""
    out: list[str] = []
    for msg in prefix_messages:
        role = str(msg.get("role") or "user").lower()
        if role == "system":
            out.append(f"System:\n{(msg.get('content') or '').strip()}\n\n")
        elif role == "user":
            out.append(f"User:\n{(msg.get('content') or '').strip()}\n\n")
        elif role == "assistant":
            out.append(f"Assistant:\n{format_plain_action_body(msg)}\n\n")
        elif role == "tool":
            name = str(msg.get("name") or "").strip()
            hdr = f"Observation ({name}):" if name else "Observation:"
            out.append(f"{hdr}\n{(msg.get('content') or '').strip()}\n\n")
        else:
            out.append(f"{role.capitalize()}:\n{(msg.get('content') or '').strip()}\n\n")
    return "".join(out) + "Assistant:\n"


def truncate_plain_prefix_to_budget(
    client: httpx.Client,
    base_url: str,
    model_id: str,
    prefix_messages: list[dict[str, Any]],
    *,
    max_prefix_tokens: int,
    explicit_bos_id: int | None = None,
) -> tuple[str, list[int]]:
    """Drop earliest middle turns if plain prefix exceeds token budget."""
    msgs = list(prefix_messages)
    p_str = format_plain_prefix(msgs)
    p_ids = tokenize_plain_text(client, base_url, model_id, p_str, explicit_bos_id=explicit_bos_id)
    if len(p_ids) <= max_prefix_tokens:
        return p_str, p_ids

    keep_head = 0
    if msgs and msgs[0].get("role") == "system":
        keep_head = 1
    if len(msgs) > keep_head and msgs[keep_head].get("role") == "user":
        keep_head += 1

    tail = msgs[keep_head:]
    while len(tail) > 1:
        drop_n = max(1, len(tail) // 4)
        cand_str = format_plain_prefix(msgs[:keep_head] + tail[drop_n:])
        cand_ids = tokenize_plain_text(client, base_url, model_id, cand_str, explicit_bos_id=explicit_bos_id)
        if len(cand_ids) <= max_prefix_tokens:
            return cand_str, cand_ids
        tail = tail[drop_n:]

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

    sel_orig = select_hard_k6_positions(tiers, tier_ranks, gold_orig, k=6)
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
    for orig_idx in sel_orig:
        cand_str = format_plain_action_body(choice_messages[orig_idx]) or " "
        full_ids = tokenize_plain_text(client, base_url, model_id, prefix_str + cand_str, explicit_bos_id=explicit_bos_id)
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
        "gold_index": gold_orig,
        "scored_indices": sel_orig,
        "choice_lls": choice_lls,
        "choice_bytes": choice_bytes,
        "choice_tokens": choice_tokens,
        "scored_tokens": scored_tokens,
    }


def summarize_c10_results(results: list[dict[str, Any]], key_prefix: str) -> dict[str, Any]:
    """Compute dev/held_out/full equal-weight 5-domain macro zbits_norm and acc_norm."""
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
            zb, ac = score_zbits_and_acc_norm(lls, nb, g_local)
            by_dom_z[d].append(zb)
            by_dom_acc[d].append(ac)
        dom_z = {d: round(float(np.mean(vs)), 5) for d, vs in by_dom_z.items() if vs}
        dom_acc = {d: round(float(np.mean(vs)), 5) for d, vs in by_dom_acc.items() if vs}
        out[split_name] = {
            "n_questions": sum(len(vs) for vs in by_dom_z.values()),
            f"{key_prefix}_zbits": round(float(np.mean(list(dom_z.values()))), 5) if dom_z else None,
            f"{key_prefix}_acc_norm": round(float(np.mean(list(dom_acc.values()))), 5) if dom_acc else None,
            "item_sd_zbits": round(item_bootstrap_sd(by_dom_z), 5) if dom_z else None,
            "by_domain_zbits": dom_z,
            "by_domain_acc_norm": dom_acc,
        }
    return out

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger("amb193.snowball_cohort")

REPO_ROOT = Path(__file__).resolve().parents[3]
FALLBACK_CHAT_TEMPLATE_YAML = (
    REPO_ROOT
    / "experiments/evaluation/campaigns/eval-campaign-09-25-unlabeled"
    / "structure-closure-model-configs"
    / "open-athena-Snowball-67B-A2B-5.7T-Mixed-RLVR-Step38.yaml"
)
INFRA_ERROR_SUBSTRINGS = (
    "daytona",
    "machine",
    "setup",
    "sandbox",
    "environment",
    "connection",
    "timeout",
    "readtimeout",
    "connecterror",
    "httpstatuserror",
    "interrupted",
    "gradedrolloutinterrupted",
    "502",
    "503",
    "504",
    "cancelled",
)
VALID_COVERAGE_THRESHOLD = 0.80


def is_infra_error_text(err: str | None) -> bool:
    """Return True if an exception message indicates infrastructure rather than model failure.

    RolloutEngine raises ``GradedRolloutInterrupted: Rollout interrupted during attempt``
    specifically when ``limits.attempt_timeout`` (600s episode wall-clock budget) expires
    while the model fails to finish the task; that is a model episode timeout (solved=0),
    not an infrastructure outage. In contrast, ``Rollout interrupted during model`` /
    ``during setup`` / ``during verifier`` / ``during cleanup`` indicates worker preemption,
    endpoint outage, or sandbox failure and is strictly excluded.
    """
    if not err:
        return False
    low = err.lower()
    if "rollout interrupted during attempt" in low:
        return False
    return any(tok in low for tok in INFRA_ERROR_SUBSTRINGS)


def detect_tokenizer_capabilities(hf_repo: str, hf_sha: str) -> dict[str, Any]:
    """Inspect tokenizer_config.json (and tokenizer.json added_tokens) for chat_template & grug think tokens."""
    tc: dict[str, Any] = {}
    try:
        local = hf_hub_download(repo_id=hf_repo, filename="tokenizer_config.json", revision=hf_sha)
        tc = json.loads(Path(local).read_text())
    except Exception as exc:
        logger.warning("Could not read tokenizer_config.json for %s@%s: %s", hf_repo, hf_sha[:8], exc)

    ct = tc.get("chat_template")
    has_chat_template = isinstance(ct, str) and bool(ct.strip())
    has_grug_think = "<|start_think|>" in json.dumps(tc)
    if not has_grug_think:
        try:
            tj_path = hf_hub_download(repo_id=hf_repo, filename="tokenizer.json", revision=hf_sha)
            has_grug_think = "<|start_think|>" in Path(tj_path).read_text(errors="ignore")
        except Exception:
            pass
    return {
        "has_chat_template": has_chat_template,
        "has_grug_think": has_grug_think,
    }


def compute_serve_limits(max_position_embeddings: int | None) -> tuple[int, int, int]:
    """Return (serve_max_model_len, gpqa_max_tokens, a3_max_output_tokens) clamped to model context."""
    raw_ctx = int(max_position_embeddings or 32768)
    serve_max_len = min(raw_ctx, 131072)
    gpqa_max_tokens = min(73728, max(2048, serve_max_len - 4096))
    a3_max_output = min(8192, max(2048, serve_max_len // 4))
    return serve_max_len, gpqa_max_tokens, a3_max_output


def build_snowball_model_config(
    rec: dict[str, Any],
    *,
    has_chat_template: bool,
    has_grug_think: bool,
) -> tuple[ModelConfig, int, int, int, bool]:
    """Construct a 4xH100 ModelConfig for any verified Snowball checkpoint."""
    base_cfg = load_model_config(SNOWBALL_YAML)
    serve_max_len, gpqa_max_tokens, a3_max_output = compute_serve_limits(rec.get("max_position_embeddings"))

    fallback_ct = None
    if not has_chat_template:
        fallback_ct = load_model_config(FALLBACK_CHAT_TEMPLATE_YAML).serve.chat_template

    reasoning_parser = "grug" if has_grug_think else None
    serve = replace(
        base_cfg.serve,
        max_model_len=serve_max_len,
        reasoning_parser=reasoning_parser,
        chat_template=fallback_ct if fallback_ct is not None else base_cfg.serve.chat_template,
    )
    model = replace(
        base_cfg,
        name=rec["short_id"],
        location=rec["hf_repo"],
        revision=rec["hf_sha"],
        tokenizer=None,
        tokenizer_revision=None,
        serve=serve,
    )
    return model, serve_max_len, gpqa_max_tokens, a3_max_output, has_grug_think


def score_c10_native_question(
    client: httpx.Client,
    base_url: str,
    model_id: str,
    q: dict[str, Any],
    *,
    max_seq_len: int,
) -> dict[str, Any]:
    """Score the exact K=6 hard C10 candidates using the model's native chat template."""
    tiers = list(q["choice_tiers"])
    tier_ranks = [int(x) for x in q["choice_tier_ranks"]]
    gold_orig = int(q["gold_index"])
    sel_orig = select_hard_k6_positions(tiers, tier_ranks, gold_orig, k=6)

    prefix_msgs = json.loads(q["prefix_messages_json"])
    texts = [q["choice_canonical_texts"][idx] for idx in sel_orig]
    seqs, used_ct = build_external_choice_sequences(
        client, base_url, model_id, prefix_msgs, texts, max_seq_len, use_chat_template=True
    )

    choice_lls: list[float] = []
    choice_bytes: list[int] = []
    choice_tokens: list[int] = []
    scored_tokens = 0
    for txt, (full_ids, start_idx) in zip(texts, seqs, strict=True):
        plp = fetch_prompt_logprobs(client, base_url, model_id, full_ids)
        ll, n_tok = sum_suffix_ll(plp, full_ids, start_idx)
        choice_lls.append(round(ll, 6))
        choice_bytes.append(max(1, len(txt.encode("utf-8"))))
        choice_tokens.append(int(n_tok))
        scored_tokens += len(full_ids)

    return {
        "question_id": q["question_id"],
        "domain": q["domain"],
        "split": q["split"],
        "turn_third": q["turn_third"],
        "gold_index": gold_orig,
        "scored_indices": sel_orig,
        "choice_lls": choice_lls,
        "choice_bytes": choice_bytes,
        "choice_tokens": choice_tokens,
        "used_chat_template": used_ct,
        "scored_tokens": scored_tokens,
    }


def summarize_c10_native(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute dev/held_out/full macro zbits_norm and acc_norm for native C10."""
    return summarize_c10_results(results, "c10_native")


def summarize_gpqa_rows(
    rows: list[dict[str, Any]],
    max_tokens: int,
    *,
    thinking_enabled: bool = True,
) -> dict[str, Any]:
    """Summarize GPQA-D rollout rows, treating infra errors as absent (never 0)."""
    n_att = len(rows)
    valid = [r for r in rows if not r["infra_fail"]]
    n_val = len(valid)
    n_infra = n_att - n_val
    is_valid_run = n_att > 0 and (n_val / n_att) >= VALID_COVERAGE_THRESHOLD
    non_ls = [r for r in valid if not r["length_stop"]]
    comp_toks = [r["completion_tokens"] for r in valid]
    return {
        "max_tokens": max_tokens,
        "gpqa_thinking_enabled": thinking_enabled,
        "n_attempted": n_att,
        "n_valid": n_val,
        "n_infra_fail": n_infra,
        "infra_fail_rate": round(n_infra / max(1, n_att), 5),
        "valid_run": is_valid_run,
        "accuracy_valid": round(sum(r["correct"] for r in valid) / n_val, 5) if (is_valid_run and n_val > 0) else None,
        "accuracy_excl_length_stop": round(sum(r["correct"] for r in non_ls) / len(non_ls), 5) if non_ls else None,
        "length_stops": sum(1 for r in valid if r["length_stop"]),
        "length_stop_rate": round(sum(1 for r in valid if r["length_stop"]) / max(1, n_val), 5),
        "parse_fails": sum(1 for r in valid if r["parse_fail"]),
        "parse_fail_rate": round(sum(1 for r in valid if r["parse_fail"]) / max(1, n_val), 5),
        "mean_completion_tokens": round(float(np.mean(comp_toks)), 1) if comp_toks else 0.0,
        "p95_completion_tokens": round(float(np.percentile(comp_toks, 95)), 1) if comp_toks else 0.0,
    }


def _chat_complete_gpqa(
    client: httpx.Client,
    base_url: str,
    model_id: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
) -> tuple[str, str | None, int, bool, str | None]:
    """Call /v1/chat/completions with enable_thinking=True (matching reasoning.py), returning status."""
    payload = {
        "model": model_id,
        "messages": messages,
        "temperature": 0.6,
        "top_p": 0.95,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    last_err: str | None = None
    for attempt in range(8):
        try:
            resp = client.post(f"{base_url}/chat/completions", json=payload)
            resp.raise_for_status()
            data = resp.json()
            choice = data["choices"][0]
            content = choice["message"].get("content") or ""
            finish_reason = choice.get("finish_reason")
            usage = data.get("usage") or {}
            comp_toks = int(usage.get("completion_tokens") or 0)
            return content, finish_reason, comp_toks, False, None
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {str(exc)[:180]}"
            logger.warning("GPQA request attempt %d/8 failed: %s", attempt + 1, last_err)
            if "503" in last_err or "502" in last_err or "Connect" in type(exc).__name__:
                wait_for_vllm_endpoint(base_url)
            elif attempt < 7:
                time.sleep(min(45.0, 5.0 * (attempt + 1)))
    return "", "infra_error", 0, True, last_err


def run_unhinted_gpqa_diamond(
    base_url: str,
    api_model: str,
    *,
    weights: str,
    revision: str,
    serve_max_len: int,
    max_tokens: int,
    concurrency: int,
) -> dict[str, Any]:
    """Run 198 unhinted full-length GPQA-Diamond rollouts plus H=0 answer likelihood."""
    questions = load_gpqa_diamond_questions(seed=GPQA_SEED)
    sys_prompt = (
        "Answer the following multiple-choice science question carefully. "
        "End your final response with a single line: Answer: (X) where X is A, B, C, or D."
    )
    letters = ("A", "B", "C", "D")
    limits = httpx.Limits(max_connections=concurrency + 16, max_keepalive_connections=concurrency + 8)
    with httpx.Client(limits=limits, timeout=2400.0) as client:
        _, _, explicit_bos_id, _ = probe_tokenizer_bos(
            client, base_url, api_model, weights=weights, revision=revision
        )

        # Ultra-fast H=0 answer likelihood (~8s)
        def score_h0_lik(q: dict[str, Any]) -> tuple[float, float, float]:
            prefix_s = f"Question:\n{q['question']}\n\nOptions:\n{q['options_block']}\n\nThe correct option letter is ("
            p_ids = tokenize_plain_text(client, base_url, api_model, prefix_s, explicit_bos_id=explicit_bos_id)
            lls: list[float] = []
            for let in letters:
                full_ids = tokenize_plain_text(client, base_url, api_model, prefix_s + let + ")", explicit_bos_id=explicit_bos_id)
                lcp = 0
                lim = min(len(p_ids), len(full_ids))
                while lcp < lim and p_ids[lcp] == full_ids[lcp]:
                    lcp += 1
                if len(full_ids) > serve_max_len:
                    ov = len(full_ids) - serve_max_len
                    full_ids = full_ids[ov:]
                    lcp = max(1, lcp - ov)
                lcp = min(max(1, lcp), len(full_ids) - 1)
                plp = fetch_prompt_logprobs(client, base_url, api_model, full_ids)
                ll, _ = sum_suffix_ll(plp, full_ids, lcp)
                lls.append(ll)
            arr = np.asarray(lls, dtype=np.float64)
            m_ll = float(np.max(arr))
            log_z = m_ll + math.log(float(np.sum(np.exp(arr - m_ll))))
            g = int(q["gold_index"])
            log_p = float(arr[g] - log_z)
            return math.exp(log_p), log_p, 1.0 if int(np.argmax(arr)) == g else 0.0

        h0_vals: list[tuple[float, float, float]] = []
        with ThreadPoolExecutor(max_workers=min(24, concurrency)) as pool:
            for res in pool.map(score_h0_lik, questions):
                h0_vals.append(res)

        def eval_one(q: dict[str, Any]) -> dict[str, Any]:
            up = (
                f"Question:\n{q['question']}\n\nOptions:\n{q['options_block']}\n\n"
                "Solve step by step and end with `Answer: (X)`."
            )
            content, finish_reason, comp_toks, infra_fail, err = _chat_complete_gpqa(
                client,
                base_url,
                api_model,
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": up}],
                max_tokens=max_tokens,
            )
            if infra_fail:
                return {
                    "question_id": q["question_id"],
                    "finish_reason": finish_reason,
                    "completion_tokens": 0,
                    "correct": 0.0,
                    "parsed": None,
                    "length_stop": False,
                    "parse_fail": False,
                    "infra_fail": True,
                    "error": err,
                }
            g = grade_mcq_fail_closed(content, finish_reason, q["gold_letter"])
            return {
                "question_id": q["question_id"],
                "finish_reason": finish_reason,
                "completion_tokens": comp_toks,
                "correct": g["correct"],
                "parsed": g["parsed"],
                "length_stop": g["length_stop"],
                "parse_fail": g["parse_fail"],
                "infra_fail": False,
                "error": None,
            }

        rows: list[dict[str, Any]] = []
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [pool.submit(eval_one, q) for q in questions]
            for idx, fut in enumerate(as_completed(futs), 1):
                rows.append(fut.result())
                if idx % 25 == 0 or idx == len(futs):
                    n_ls = sum(1 for r in rows if r["length_stop"])
                    n_inf = sum(1 for r in rows if r["infra_fail"])
                    logger.info(
                        "GPQA-D unhinted: %d/%d done (%.1fs, length_stops=%d infra_fails=%d)",
                        idx,
                        len(futs),
                        time.time() - t0,
                        n_ls,
                        n_inf,
                    )

    summary = summarize_gpqa_rows(rows, max_tokens=max_tokens)
    summary["h0_likelihood"] = {
        "prob": round(float(np.mean([v[0] for v in h0_vals])), 5),
        "logp": round(float(np.mean([v[1] for v in h0_vals])), 5),
        "acc": round(float(np.mean([v[2] for v in h0_vals])), 5),
    }
    return summary


def sanitize_a3_summary(a3_out: dict[str, Any]) -> dict[str, Any]:
    """Re-classify any broad infra errors in A3 episodes and null out k if coverage < 80%."""
    episodes = a3_out.get("episodes") or []
    for ep in episodes:
        if ep.get("error"):
            ep["infra_fail"] = is_infra_error_text(ep["error"])
        else:
            ep["infra_fail"] = bool(ep.get("infra_fail"))
    by_k: dict[str, Any] = {}
    for k in a3_out.get("k_levels") or []:
        sub = [ep for ep in episodes if ep["k"] == k]
        valid = [ep for ep in sub if not ep["infra_fail"]]
        n_att = len(sub)
        n_val = len(valid)
        is_valid = n_att > 0 and (n_val / n_att) >= VALID_COVERAGE_THRESHOLD
        by_k[str(k)] = {
            "n_attempted": n_att,
            "n_scored": n_val,
            "n_infra_fail": n_att - n_val,
            "valid_run": is_valid,
            "solve_rate_scored": round(sum(ep["solved"] for ep in valid) / n_val, 5) if (is_valid and n_val > 0) else None,
            "solve_rate_all": round(sum(ep["solved"] for ep in sub) / max(1, n_att), 5),
            "mean_turns": round(sum(ep["turns"] for ep in valid) / max(1, n_val), 2),
        }
    return {
        "n_tasks": a3_out.get("n_tasks"),
        "k_levels": a3_out.get("k_levels"),
        "max_main_turns": a3_out.get("max_main_turns"),
        "by_k": by_k,
        "episodes": episodes,
    }


def _save_payload(path: str, payload: dict[str, Any]) -> None:
    with open_url(path, "w") as f:
        json.dump(payload, f, indent=2)


def main() -> None:
    ap = argparse.ArgumentParser(description="Score one verified Snowball model for COORD-0755 (#193).")
    ap.add_argument("--manifest-path", required=True, help="S3 path to cohort_manifest_verified.json")
    ap.add_argument("--short-id", required=True)
    ap.add_argument("--target-cluster", required=True)
    ap.add_argument("--choices-dataset-root", required=True)
    ap.add_argument("--a3-tasks-path", required=True)
    ap.add_argument("--output-path", required=True)
    ap.add_argument("--run-gpqa", action="store_true")
    ap.add_argument("--run-a3", action="store_true")
    ap.add_argument("--k-levels", default="0,50")
    ap.add_argument("--max-main-turns", type=int, default=8)
    ap.add_argument("--c10-concurrency", type=int, default=16)
    ap.add_argument("--gpqa-concurrency", type=int, default=16)
    ap.add_argument("--a3-concurrency", type=int, default=6)
    ap.add_argument("--priority", choices=("interactive", "batch"), default="batch")
    ap.add_argument("--vllm-release-path", default=None)
    args = ap.parse_args()

    configure_coreweave_s3()
    with open_url(args.manifest_path, "r") as f:
        manifest = json.load(f)
    rec = next((m for m in manifest["models"] if m["short_id"] == args.short_id), None)
    if rec is None:
        raise ValueError(f"Unknown short_id {args.short_id!r} in {args.manifest_path}")
    if not rec.get("hf_accessible") or not rec.get("hf_sha"):
        raise ValueError(f"Model {args.short_id!r} is not HF-accessible: {rec.get('error')}")

    tok_caps = detect_tokenizer_capabilities(rec["hf_repo"], rec["hf_sha"])
    model, serve_max_len, gpqa_max_tokens, a3_max_output, interleaved = build_snowball_model_config(
        rec,
        has_chat_template=tok_caps["has_chat_template"],
        has_grug_think=tok_caps["has_grug_think"],
    )
    logger.info(
        "Configured %s (%s@%s): serve_max_len=%d gpqa_max_tokens=%d a3_max_out=%d grug_think=%s has_ct=%s",
        rec["short_id"],
        rec["hf_repo"],
        rec["hf_sha"][:8],
        serve_max_len,
        gpqa_max_tokens,
        a3_max_output,
        tok_caps["has_grug_think"],
        tok_caps["has_chat_template"],
    )

    # Preload 827 C10 questions & 20 A3 tasks before starting GPU worker
    c10_questions: list[dict[str, Any]] = []
    for d in FIVE_REAL_DOMAINS:
        path = prefix_join(args.choices_dataset_root, f"choices/{d}.parquet")
        with StoragePath(path).open("rb") as f:
            rows = pq.read_table(f).to_pylist()
        rows = [r for r in rows if r.get("is_decisive", True) and r.get("turn_third") in ("mid", "late")]
        c10_questions.extend(rows)
    c10_questions.sort(key=lambda r: -int(r["prefix_tokens"]))
    logger.info("Loaded %d mid+late 5-domain questions for C10_plain + C10_native", len(c10_questions))

    a3_tasks: list[dict[str, Any]] = []
    if args.run_a3:
        a3_tasks = json.loads(StoragePath(args.a3_tasks_path).read_text())["tasks"]
        logger.info("Loaded %d verified A3 Harbor tasks", len(a3_tasks))

    k_levels = tuple(int(x.strip()) for x in args.k_levels.split(",") if x.strip())
    priority_val = job_pb2.PRIORITY_BAND_INTERACTIVE if args.priority == "interactive" else job_pb2.PRIORITY_BAND_BATCH
    accelerator = replace(
        MARIN_EVAL_HARDWARE.select(model, default_platform(model), None),
        target_cluster=args.target_cluster,
    )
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
        else int(getattr(accelerator, "gpu_count", None) or 4)
    )
    gpu_type = str(getattr(accelerator, "gpu_type", None) or "H100")

    t0 = time.time()
    timings: dict[str, Any] = {"total_gpus": total_gpus, "gpu_type": gpu_type}
    existing: dict[str, Any] = {}
    try:
        sp_out = StoragePath(args.output_path)
        if sp_out.exists():
            existing = json.loads(sp_out.read_text())
            logger.info("Loaded existing partial output from %s for resume", args.output_path)
    except Exception:
        existing = {}

    have_c10 = (
        isinstance(existing.get("c10_plain"), dict)
        and existing["c10_plain"].get("n_scored", 0) >= 800
        and isinstance(existing.get("c10_native"), dict)
        and existing["c10_native"].get("n_scored", 0) >= 800
    )
    have_gpqa = (
        not args.run_gpqa
        or (
            isinstance(existing.get("gpqa_unhinted"), dict)
            and bool(existing["gpqa_unhinted"].get("valid_run"))
        )
    )
    existing_a3_clean = sanitize_a3_summary(existing["a3_real_harness"]) if isinstance(existing.get("a3_real_harness"), dict) else None
    have_a3 = (
        not args.run_a3
        or (
            existing_a3_clean is not None
            and all(
                bool((existing_a3_clean.get("by_k") or {}).get(str(k), {}).get("valid_run"))
                for k in k_levels
            )
        )
    )
    if have_c10 and have_gpqa and have_a3:
        logger.info("All requested stages already complete in %s; skipping GPU allocation!", args.output_path)
        return

    prior_gpu_hr = float((existing.get("timing") or {}).get("gpu_hours") or 0.0)
    payload: dict[str, Any] = {
        "version": "snowball_cohort_v1",
        "short_id": rec["short_id"],
        "hf_repo": rec["hf_repo"],
        "hf_sha": rec["hf_sha"],
        "stratum": rec["stratum"],
        "agentic_exposure_level": rec["agentic_exposure_level"],
        "recipe_note": rec["recipe_note"],
        "max_position_embeddings": rec["max_position_embeddings"],
        "serve_max_len": serve_max_len,
        "tokenizer_capabilities": tok_caps,
        "target_cluster": args.target_cluster,
        "c10_plain": existing.get("c10_plain") if have_c10 else None,
        "c10_native": existing.get("c10_native") if have_c10 else None,
        "gpqa_unhinted": existing.get("gpqa_unhinted") if have_gpqa else None,
        "a3_real_harness": existing.get("a3_real_harness") if have_a3 else None,
        "timing": timings,
    }

    prior_active_gpu_hr = float((existing.get("timing") or {}).get("active_gpu_hours") or 0.0)
    t_ready = t0
    with remote_inference(inference) as session:
        session.wait_until_ready()
        t_ready = time.time()
        timings["startup_seconds"] = round(t_ready - t0, 1)
        base_url = session.model.endpoint.base_url.rstrip("/")
        api_model = session.model.endpoint.model
        logger.info(
            "Ready %s (%dx%s) in %.1fs (need c10=%s gpqa=%s a3=%s)",
            rec["short_id"],
            total_gpus,
            gpu_type,
            timings["startup_seconds"],
            not have_c10,
            not have_gpqa,
            not have_a3,
        )

        # Stage 1: C10_plain + C10_native (skipped if already persisted)
        if not have_c10:
            t_c10 = time.time()
            limits = httpx.Limits(max_connections=args.c10_concurrency + 8, max_keepalive_connections=args.c10_concurrency + 4)
            with httpx.Client(limits=limits, timeout=600.0) as client:
                _, _, explicit_bos_id, _ = probe_tokenizer_bos(
                    client, base_url, api_model, weights=rec["hf_repo"], revision=rec["hf_sha"]
                )
                plain_rows: list[dict[str, Any]] = []
                plain_failed = 0
                max_pref = min(14336, serve_max_len - 2048)
                with ThreadPoolExecutor(max_workers=args.c10_concurrency) as pool:
                    futs = {
                        pool.submit(
                            score_c10_plain_question,
                            client,
                            base_url,
                            api_model,
                            q,
                            max_prefix_tokens=max_pref,
                            max_seq_len=serve_max_len,
                            explicit_bos_id=explicit_bos_id,
                        ): q["question_id"]
                        for q in c10_questions
                    }
                    for done, fut in enumerate(as_completed(futs), 1):
                        try:
                            res = fut.result()
                            res.pop("_sample_prefix_tail", None)
                            res.pop("_sample_gold_text", None)
                            plain_rows.append(res)
                        except Exception as exc:
                            plain_failed += 1
                            logger.error("C10_plain failed %s: %s", futs[fut], exc)
                        if done % 250 == 0 or done == len(futs):
                            logger.info("C10_plain: %d/%d done (failed=%d)", done, len(futs), plain_failed)

                native_rows: list[dict[str, Any]] = []
                native_failed = 0
                with ThreadPoolExecutor(max_workers=args.c10_concurrency) as pool:
                    futs = {
                        pool.submit(
                            score_c10_native_question,
                            client,
                            base_url,
                            api_model,
                            q,
                            max_seq_len=serve_max_len,
                        ): q["question_id"]
                        for q in c10_questions
                    }
                    for done, fut in enumerate(as_completed(futs), 1):
                        try:
                            native_rows.append(fut.result())
                        except Exception as exc:
                            native_failed += 1
                            logger.error("C10_native failed %s: %s", futs[fut], exc)
                        if done % 250 == 0 or done == len(futs):
                            logger.info("C10_native: %d/%d done (failed=%d)", done, len(futs), native_failed)

            timings["c10_seconds"] = round(time.time() - t_c10, 1)
            payload["c10_plain"] = {
                "n_scored": len(plain_rows),
                "n_failed": plain_failed,
                "summary": summarize_c10_results(plain_rows, "c10_plain"),
            }
            payload["c10_native"] = {
                "n_scored": len(native_rows),
                "n_failed": native_failed,
                "used_chat_template_rate": round(
                    sum(1 for r in native_rows if r.get("used_chat_template")) / max(1, len(native_rows)), 4
                ),
                "summary": summarize_c10_native(native_rows),
            }
            _save_payload(args.output_path, payload)
            logger.info(
                "Saved Stage 1 C10 for %s: plain_full=%s native_full=%s (%.1fs)",
                rec["short_id"],
                payload["c10_plain"]["summary"]["full"]["c10_plain_zbits"],
                payload["c10_native"]["summary"]["full"]["c10_native_zbits"],
                timings["c10_seconds"],
            )

        # Stage 2 & 3: GPQA-D unhinted and A3 real harness (concurrent when both needed)
        need_gpqa = not have_gpqa
        need_a3 = not have_a3

        async def _run_stage23() -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
            t23 = time.time()
            await asyncio.to_thread(wait_for_vllm_endpoint, base_url)
            gpqa_task = (
                asyncio.to_thread(
                    run_unhinted_gpqa_diamond,
                    base_url,
                    api_model,
                    weights=rec["hf_repo"],
                    revision=rec["hf_sha"],
                    serve_max_len=serve_max_len,
                    max_tokens=gpqa_max_tokens,
                    concurrency=args.gpqa_concurrency,
                )
                if need_gpqa
                else None
            )
            a3_task = (
                run_a3_episodes(
                    base_url,
                    api_model,
                    serve_max_len,
                    interleaved,
                    a3_tasks,
                    k_levels=k_levels,
                    max_main_turns=args.max_main_turns,
                    max_output_tokens=a3_max_output,
                    concurrency=args.a3_concurrency,
                )
                if need_a3
                else None
            )
            gpqa_res = None
            a3_res = None
            if gpqa_task is not None and a3_task is not None:
                gpqa_res, a3_res = await asyncio.gather(gpqa_task, a3_task)
            elif gpqa_task is not None:
                gpqa_res = await gpqa_task
            elif a3_task is not None:
                a3_res = await a3_task
            timings["gpqa_a3_seconds"] = round(time.time() - t23, 1)
            return gpqa_res, a3_res

        if need_gpqa or need_a3:
            gpqa_res, a3_res = asyncio.run(_run_stage23())
            if gpqa_res is not None:
                payload["gpqa_unhinted"] = gpqa_res
            if a3_res is not None:
                payload["a3_real_harness"] = sanitize_a3_summary(a3_res)

    total_s = time.time() - t0
    active_s = max(0.0, time.time() - t_ready)
    gpu_hr = prior_gpu_hr + total_s * total_gpus / 3600.0
    active_gpu_hr = prior_active_gpu_hr + active_s * total_gpus / 3600.0
    timings["total_seconds"] = round(total_s, 1)
    timings["active_seconds"] = round(active_s, 1)
    timings["gpu_hours"] = round(gpu_hr, 4)
    timings["active_gpu_hours"] = round(active_gpu_hr, 4)
    _save_payload(args.output_path, payload)

    gpqa_acc = payload["gpqa_unhinted"]["accuracy_valid"] if payload["gpqa_unhinted"] else None
    a3_k0 = (
        payload["a3_real_harness"]["by_k"].get("0", {}).get("solve_rate_scored")
        if payload["a3_real_harness"]
        else None
    )
    a3_k50 = (
        payload["a3_real_harness"]["by_k"].get("50", {}).get("solve_rate_scored")
        if payload["a3_real_harness"]
        else None
    )
    logger.info(
        "DONE %s in %.1fs (%.3f %s-hr) | C10p=%s C10n=%s GPQA=%s A3(k0=%s, k50=%s)",
        rec["short_id"],
        total_s,
        gpu_hr,
        gpu_type,
        payload["c10_plain"]["summary"]["full"]["c10_plain_zbits"],
        payload["c10_native"]["summary"]["full"]["c10_native_zbits"],
        gpqa_acc,
        a3_k0,
        a3_k50,
    )


if __name__ == "__main__":
    main()
