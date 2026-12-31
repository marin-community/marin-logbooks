# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Part 3 (A3) scorer: turn-budgeted real-harness completion from gold prefixes (k=0%, 50%, 75%)
using Marin's real Terminus-2 harness + Daytona containers + Harbor verifiers (#193 Round 2).

Optionally also runs Part 2 redesigned Hinted GPQA-D inside the same vLLM session (`--also-hinted-gpqa`)
so 16xGB200 Mochi checkpoints pay vLLM startup only once across Parts 2 and 3.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
from dataclasses import replace
import json
import logging
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import time
from typing import Any

import httpx
from huggingface_hub import snapshot_download
from iris.rpc import job_pb2
from openai import AsyncOpenAI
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
from marin.evaluation.dataset_evaluator import terminus_interleaved_thinking
from marin.evaluation.hardware import default_platform
from marin.evaluation.model_config import load_model_config
from marin.evaluation.serving_config import inference_config_for_model
from marin.inference.iris import remote_inference
from marin.inference.vllm_release import load_vllm_gpu_release

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_hinted_gpqa_r2 import (
    SEED as GPQA_SEED,
    load_gpqa_diamond_questions,
    probe_tokenizer_bos,
    run_hint_conditioned_likelihood,
    run_hint_prior_rollouts,
)
from score_phase2_choices import load_marin_checkpoint_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger("amb193.score_a3")

REPO_ROOT = Path(__file__).resolve().parents[3]


def _make_prefixed_task(base_task: TaskSpec, k: int, task_rec: dict[str, Any]) -> TaskSpec:
    """Return TaskSpec with live k% gold prefix executed during container setup (agent never sees /solution)."""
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
    run_cmd = f"cd {wd} && bash /setup_files/_a3_prefix.sh && rm -f /setup_files/_a3_prefix.sh" if wd else "bash /setup_files/_a3_prefix.sh && rm -f /setup_files/_a3_prefix.sh"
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
    """Run real Terminus-2 episodes in Daytona containers across k in k_levels and grade with real tests/test.sh."""
    # Stage pinned Harbor repositories locally once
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

    # Lower all base tasks once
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
    episode_rows: list[dict[str, Any]] = []

    async with (
        deployment.context(cleanup_timeout=60) as machines,
        AsyncOpenAI(base_url=base_url, api_key="EMPTY", timeout=600.0) as client,
    ):
        model = ChatModel(client, api_model, max_tokens=None)
        engine = RolloutEngine(machines=machines, harnesses={"terminus-2": terminus_harness(options)})

        async def run_one(rec: dict[str, Any], k: int) -> dict[str, Any]:
            async with sem:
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
                    infra_fail = "Daytona" in err or "Machine" in err or "Setup" in err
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
                return row

        episode_rows = list(await asyncio.gather(*(run_one(rec, k) for rec, k in jobs)))

    for td in tmp_dirs:
        td.cleanup()

    by_k: dict[str, dict[str, Any]] = {}
    for k in k_levels:
        sub = [r for r in episode_rows if r["k"] == k]
        non_infra = [r for r in sub if not r["infra_fail"]]
        by_k[str(k)] = {
            "n_attempted": len(sub),
            "n_scored": len(non_infra),
            "n_infra_fail": sum(1 for r in sub if r["infra_fail"]),
            "solve_rate_all": round(sum(r["solved"] for r in sub) / max(1, len(sub)), 5),
            "solve_rate_scored": round(sum(r["solved"] for r in non_infra) / max(1, len(non_infra)), 5),
            "mean_turns": round(sum(r["turns"] for r in sub) / max(1, len(sub)), 2),
        }
    k50_s = by_k.get("50", {}).get("solve_rate_all", 0.0)
    k75_s = by_k.get("75", {}).get("solve_rate_all", 0.0)
    k0_s = by_k.get("0", {}).get("solve_rate_all", 0.0)
    return {
        "n_tasks": len(verified_tasks),
        "k_levels": list(k_levels),
        "max_main_turns": max_main_turns,
        "by_k": by_k,
        "mean_k50_k75": round(0.5 * (k50_s + k75_s), 5),
        "mean_all_k": round((k0_s + k50_s + k75_s) / max(1, len(k_levels)), 5),
        "episodes": episode_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score Part 3 A3 real-harness gold-prefix tasks (+ optional Part 2 GPQA-D).")
    parser.add_argument("--model-kind", required=True, choices=("marin", "external"))
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-yaml", default=None)
    parser.add_argument("--target-cluster", required=True)
    parser.add_argument("--a3-tasks-path", required=True, help="S3 path to a3_verified_tasks.json")
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--gpqa-output-path", default=None, help="Optional S3 path for Part 2 GPQA-D output when --also-hinted-gpqa")
    parser.add_argument("--also-hinted-gpqa", action="store_true")
    parser.add_argument("--s3-user-prefix", default=None)
    parser.add_argument("--k-levels", default="0,50,75")
    parser.add_argument("--max-main-turns", type=int, default=8)
    parser.add_argument("--max-output-tokens", type=int, default=8192)
    parser.add_argument("--gpqa-max-tokens", type=int, default=12288)
    parser.add_argument("--a3-concurrency", type=int, default=15)
    parser.add_argument("--gpqa-concurrency", type=int, default=32)
    parser.add_argument("--priority", choices=("interactive", "batch"), default="interactive")
    parser.add_argument("--vllm-release-path", default=None)
    args = parser.parse_args()

    configure_coreweave_s3()
    a3_data = json.loads(StoragePath(args.a3_tasks_path).read_text())
    verified_tasks = a3_data["tasks"]
    k_levels = tuple(int(x.strip()) for x in args.k_levels.split(",") if x.strip())

    if args.model_kind == "marin":
        model, _, _, weights, revision = load_marin_checkpoint_model(args.model_id)
        if "<user>" in model.location:
            assert args.s3_user_prefix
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
    interleaved = terminus_interleaved_thinking(model)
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
    gpqa_out: dict[str, Any] | None = None

    with remote_inference(inference) as session:
        session.wait_until_ready()
        timings["startup_seconds"] = round(time.time() - t0, 1)
        base_url = session.model.endpoint.base_url.rstrip("/")
        api_model = session.model.endpoint.model
        logger.info("Ready %s (%dx%s) in %.1fs", args.model_id, total_gpus, gpu_type, timings["startup_seconds"])

        def _run_gpqa_sync() -> dict[str, Any]:
            questions = load_gpqa_diamond_questions(seed=GPQA_SEED)
            limits = httpx.Limits(max_connections=args.gpqa_concurrency + 16, max_keepalive_connections=args.gpqa_concurrency + 8)
            with httpx.Client(limits=limits, timeout=1200.0) as client:
                _, _, explicit_bos_id, _ = probe_tokenizer_bos(
                    client, base_url, api_model, weights=weights, revision=revision
                )
                tg1 = time.time()
                hl = run_hint_conditioned_likelihood(
                    client,
                    base_url,
                    api_model,
                    questions,
                    explicit_bos_id=explicit_bos_id,
                    max_seq_len=min(16384, serve_max_len),
                    concurrency=min(32, args.gpqa_concurrency),
                )
                timings["gpqa_likelihood_seconds"] = round(time.time() - tg1, 1)
                tg2 = time.time()
                hpr = run_hint_prior_rollouts(
                    client,
                    base_url,
                    api_model,
                    questions,
                    max_tokens=min(args.gpqa_max_tokens, max(2048, serve_max_len - 4096)),
                    concurrency=args.gpqa_concurrency,
                )
                timings["gpqa_rollouts_seconds"] = round(time.time() - tg2, 1)
                return {"hint_likelihood": hl, "hint_prior_rollouts": hpr}

        async def _run_all() -> tuple[dict[str, Any], dict[str, Any] | None]:
            ta3 = time.time()
            a3_coro = run_a3_episodes(
                base_url,
                api_model,
                serve_max_len,
                interleaved,
                verified_tasks,
                k_levels=k_levels,
                max_main_turns=args.max_main_turns,
                max_output_tokens=args.max_output_tokens,
                concurrency=args.a3_concurrency,
            )
            if args.also_hinted_gpqa:
                a3_res, gpqa_res = await asyncio.gather(a3_coro, asyncio.to_thread(_run_gpqa_sync))
                timings["a3_and_gpqa_concurrent_seconds"] = round(time.time() - ta3, 1)
                return a3_res, gpqa_res
            a3_res = await a3_coro
            timings["a3_seconds"] = round(time.time() - ta3, 1)
            return a3_res, None

        a3_out, gpqa_out = asyncio.run(_run_all())

    total_s = time.time() - t0
    gpu_hr = total_s * total_gpus / 3600.0
    timings["total_seconds"] = round(total_s, 1)
    timings["total_gpus"] = total_gpus
    timings["gpu_type"] = gpu_type
    timings["gpu_hours"] = round(gpu_hr, 4)

    payload = {
        "model_id": args.model_id,
        "model_kind": args.model_kind,
        "a3_real_harness": a3_out,
        "hinted_gpqa_r2": gpqa_out,
        "timing": timings,
    }
    StoragePath(args.output_path).write_text(json.dumps(payload, indent=2) + "\n")
    if gpqa_out is not None and args.gpqa_output_path:
        StoragePath(args.gpqa_output_path).write_text(
            json.dumps(
                {
                    "model_id": args.model_id,
                    "model_kind": args.model_kind,
                    "protocol": "hinted_gpqa_r2_arxiv2611.02270",
                    "results": gpqa_out,
                    "timing": timings,
                },
                indent=2,
            )
            + "\n"
        )
    logger.info(
        "DONE A3 %s in %.1fs (%.3f %s-hr) | k0=%.3f k50=%.3f k75=%.3f",
        args.model_id,
        total_s,
        gpu_hr,
        gpu_type,
        a3_out["by_k"].get("0", {}).get("solve_rate_all", -1.0),
        a3_out["by_k"].get("50", {}).get("solve_rate_all", -1.0),
        a3_out["by_k"].get("75", {}).get("solve_rate_all", -1.0),
    )


if __name__ == "__main__":
    main()
