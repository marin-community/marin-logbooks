# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import asdict
from itertools import zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory

from iris.client.client import iris_ctx
from iris.cluster.client.job_info import get_job_info
from iris.resources.state import JobState
from p0_compare_judges import HOSTED, HOSTED_SECRET, HOSTED_TEACHERS, HOSTED_URL
from p1_grader_probes import PACKET_JUDGE_MODEL, PACKET_JUDGE_URL
from p1_readiness import ProviderReadiness
from p1_quality import (
    AUTHORING_CHECKS,
    DOCUMENT_ONLY,
    VERIFYIT_MODES,
    pilot_verifyit_modes,
    quality_profile,
    verifier_prompt_template,
)
from pydantic import TypeAdapter
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import get_secret, require_secret
from rolloutengine.agents.pi.worker import WORKER_PI_VERSION, _pi_package
from taskforge.driver import SharedDriverPool, run_pool, shared_driver_pool
from taskforge.llm.client import ModelUnavailable
from taskforge.llm.glm_client import GlmClient
from taskforge.llm.policy import EffortPlacement, LLMPolicy, LLMProviderConfig
from taskforge.policy import GRADER_BASE_IMAGE, load_policy
from taskforge.resources.machine_pool import MachinePoolStatistics
from taskforge.wiring import endpoint_source

MODULES = ("numpy", "pandas", "scipy", "sklearn", "matplotlib")
HERE = Path(__file__).parent
P1_COHORT_LIMIT = 6
SANDBOXES_PER_WORKPIECE = 6
RNO_ROUTES = ("/serve/teacher-deepseek-rno2a-188-scale", "/serve/teacher-mistral-rno2a-188-scale")
RNO_MODELS = ("teacher-deepseek-v4.1-flash-1214", "teacher-mistral-5-flash-preview")
POOL_METRICS = re.compile(rb"MACHINE_POOL created=(\d+) reused=(\d+) reset_failures=(\d+) peak=(\d+)")


def load(root, path):
    return json.loads((root / path).read_text())


def agentic_groups(root, encoder_receipt):
    writer = root / "w0/writer-p9-v6"
    rows = load(root, "p0/w0-structural-admission-v2.json")
    images = {item["image"]: item for item in load(root, "p0/image-preflight-v1.json")}
    encoder = load(writer, encoder_receipt)
    flags = frozenset(encoder["flagged_seed_ids"])
    seen = set()
    counts = Counter()
    outcomes = Counter()
    cohorts = defaultdict(list)
    for row in rows:
        family = row["family"]
        if row["reason"]:
            outcomes[f"{family}/{row['reason']}"] += 1
            continue
        image = images.get(row["image"], {})
        if image.get("startup") != "ready":
            outcomes[f"{family}/image_unavailable"] += 1
            continue
        if image.get("guest_pi"):
            outcomes[f"{family}/canonical_pi_lacks_persistent_guest_process"] += 1
            continue
        if family == "ds-1000" and not all(image.get("modules", {}).get(name, False) for name in MODULES):
            outcomes[f"{family}/missing_ds_modules"] += 1
            continue
        if encoder["families"].get(family, {}).get("submitted") != 20:
            outcomes[f"{family}/encoder_pending"] += 1
            continue
        if row["seed"] in flags:
            outcomes[f"{family}/encoder_flagged"] += 1
            continue
        if counts[family] >= 5:
            continue
        resource = StoragePath(row["proposal"].removesuffix(".proposal.json") + ".resources") / "seed/env.json"
        seed = json.loads(resource.read_text())
        identity = (seed["source_id"], seed["task_id"])
        if identity in seen:
            continue
        seen.add(identity)
        role = "deepseek" if counts[family] % 2 == 0 else "mistral"
        cohorts[(family, role, row["image"])].append(row["proposal"])
        counts[family] += 1
    print("P0_AGENTIC_ADMISSION", json.dumps({"selected": counts, "excluded": outcomes}, sort_keys=True), flush=True)
    return cohorts


def chat_groups(root, families):
    cohorts = defaultdict(list)
    for family in families:
        index = root / "p0/chat-briefs-v1" / family / "sample.json"
        supplement = root / "p0/chat-briefs-supplement" / family / "sample.json"
        if supplement.exists():
            index = supplement
        if not index.exists():
            print("P0_CHAT_DEFERRED", family, "awaiting source seed", flush=True)
            continue
        sample = json.loads(index.read_text())["sample"]
        for ordinal, item in enumerate(sample):
            role = "deepseek" if ordinal % 2 == 0 else "mistral"
            cohorts[("chat", role, None)].append(item["proposal"])
    return cohorts


def setup_pi(folder):
    version = subprocess.run(["node", "--version"], check=True, capture_output=True, text=True).stdout.strip()
    packages = [f"@earendil-works/pi-coding-agent@{WORKER_PI_VERSION}"]
    if not version.startswith("v26."):
        packages.insert(0, "node@26.0.0")
    subprocess.run(["npm", "install", "--prefix", str(folder), "--no-audit", "--no-fund", *packages], check=True)
    os.environ["PATH"] = str(folder / "node_modules/.bin") + os.pathsep + os.environ["PATH"]
    _pi_package()


async def transport(root):
    policy = load_policy(Path("lib/taskforge/src/taskforge/policy/defaults"))
    base = {
        key.removeprefix("provider."): value
        for key, value in policy.entries.items()
        if key.startswith("provider.") and key not in ("provider.unavailable_wait", "provider.pool")
    }
    base.update(max_attempts=1, hold_timeout=0)
    key = get_secret("GLM_API_KEY") or "unused"
    messages = [{"role": "user", "content": "Return the single integer 7."}]
    reports = {}
    for role in ("deepseek", "mistral"):
        cfg = json.loads((HERE / "overlays" / f"{role}-author.json").read_text())
        model = cfg["author.model"]
        placement = EffortPlacement(cfg["author.reasoning_effort_placement"])
        source = endpoint_source(None, cfg["author.relay_job"], key, model, "high")
        provider = TypeAdapter(LLMProviderConfig).validate_python({**base, "model": model})
        async with GlmClient(source, provider, limit_output=False, effort=placement) as client:
            try:
                reply = await client.complete(
                    messages,
                    LLMPolicy(max_tokens=2048, max_continuations=0, temperature=0),
                    {"tools": []},
                )
                encoded = await client.tokenize({"messages": messages, "add_generation_prompt": True})
            except ModelUnavailable as error:
                report = {
                    "model": model,
                    "effort_placement": placement,
                    "attempts": [attempt.outcome for attempt in error.attempts],
                }
            else:
                report = {
                    "model": model,
                    "effort_placement": placement,
                    "finish_reason": reply.finish_reason,
                    "answer_is_seven": reply.content.strip().rstrip(".") == "7",
                    "completion_tokens": reply.usage.completion_tokens,
                    "tokenizer_ok": bool(encoded.get("tokens")),
                }
            reports[role] = report
    (root / "p0/transport-v1.json").write_text(json.dumps(reports, sort_keys=True))
    print("P0_TRANSPORT", json.dumps(reports, sort_keys=True), flush=True)


async def sample_sandboxes(output, stop, resume_held, cohort_name):
    job = get_job_info()
    assert job is not None
    client = iris_ctx().client
    prefix = job.job_id.to_wire() + "/shellbox-"
    peak = samples = 0
    while True:
        try:
            jobs = await asyncio.to_thread(client.list_jobs, state=JobState.RUNNING, prefix=prefix, limit=150)
        except Exception as error:
            print("P0_SANDBOX_SAMPLE_UNAVAILABLE", type(error).__name__, flush=True)
        else:
            samples += 1
            peak = max(peak, len(jobs))
        if stop.is_set():
            break
        try:
            await asyncio.wait_for(stop.wait(), timeout=15)
        except TimeoutError:
            continue
    samples_path = output / (f"sandbox-samples-{cohort_name}.json" if cohort_name else "sandbox-samples.json")
    if resume_held and cohort_name is None and samples_path.exists():
        previous = json.loads(samples_path.read_text())
        (output / "sandbox-pre-resume-samples.json").write_text(json.dumps(previous, sort_keys=True))
        peak = max(peak, previous["peak_running_sandboxes_sampled"])
        samples += previous["samples"]
    receipt = {"peak_running_sandboxes_sampled": peak, "samples": samples, "sample_seconds": 15}
    samples_path.write_text(json.dumps(receipt, sort_keys=True))
    print("P0_SANDBOX_PEAK", json.dumps(receipt, sort_keys=True), flush=True)


async def drive(
    root,
    output,
    groups,
    work,
    phase,
    prepare,
    resume_held,
    cohort_name,
    recovery,
    *,
    stage="p0",
    wave=None,
    chat_concurrency=None,
    adversary_bypass_families=frozenset(),
    quality_checks=False,
    preserve_driver_index=False,
    register_missing_cohorts=False,
    ranks=(),
    max_modify_rounds: int | None = None,
    hosted_teachers: bool = False,
    shared_teacher_routes: tuple[str, str] | None = None,
    packet_judge: bool = False,
    together_teachers: bool = False,
    shared_phase_slots: int | None = None,
    daytona_api_key_env: str | None = None,
    shared_teacher_tasks: tuple[str, str] | None = None,
    allowed_verifier_modes: tuple[str, ...] | None = None,
):
    shared_rno = shared_phase_slots is not None and shared_teacher_routes is not None
    if shared_phase_slots is not None and (stage != "p1" or prepare or not (together_teachers or shared_rno)):
        raise ValueError("Shared phase permits require a runnable P1 wave with pinned teacher routing")
    if shared_rno:
        if together_teachers:
            raise ValueError("Shared RNO permits require the pinned non-GLM teacher models")
        if shared_teacher_routes != RNO_ROUTES:
            if shared_teacher_tasks is None:
                raise ValueError("Private broker routes require the verified serving tasks")
            assert shared_teacher_routes is not None
            client = iris_ctx().client
            for route, model, task in zip(shared_teacher_routes, RNO_MODELS, shared_teacher_tasks, strict=True):
                entries = client.list_endpoint_instances(route)
                if len(entries) != 1 or entries[0].task_id != task or entries[0].metadata.get("model") != model:
                    raise ValueError("The private broker route differs from the smoke-checked serving task")
    if daytona_api_key_env and not shared_rno:
        raise ValueError("The Daytona RL deployment is scoped to the shared RNO work roots")
    image_width = chat_concurrency if shared_rno and phase == "agentic" and chat_concurrency else 2
    sandbox_policy = {"sandbox.daytona_api_key_env": daytona_api_key_env} if daytona_api_key_env else {}
    if hosted_teachers and (stage != "p1" or any(image for _, _, image in groups)):
        raise ValueError("Hosted fallback is enabled for machine-free P1 work only")
    if stage == "p0" and phase == "agentic" and not prepare and not resume_held:
        await transport(root)
    gate = asyncio.Semaphore(P1_COHORT_LIMIT if stage == "p1" else 3)
    readiness = (
        ProviderReadiness(dict(load_policy(Path("lib/taskforge/src/taskforge/policy/defaults")).entries))
        if packet_judge and not prepare and not together_teachers and not shared_rno
        else None
    )
    selected = [
        (index, key, proposals)
        for index, (key, proposals) in enumerate(groups.items(), 1)
        if proposals and (cohort_name is None or cohort_name == f"{key[0]}-{key[1]}-{index:02d}")
    ]
    if not selected:
        raise ValueError(f"No cohort named {cohort_name!r}")
    if ranks and len(selected) != 1:
        raise ValueError("Rank-scoped replay requires one cohort")
    if stage == "p1" and phase == "agentic":
        by_family = defaultdict(list)
        for selection in selected:
            by_family[selection[1][0]].append(selection)
        selected = [selection for row in zip_longest(*by_family.values()) for selection in row if selection is not None]

    async def cohort(index, key, proposals, shared: SharedDriverPool | None = None):
        family, role, image = key
        policy = json.loads((HERE / "overlays" / f"{role}-author.json").read_text())
        policy.update(sandbox_policy)
        if shared_teacher_routes is not None:
            deepseek, mistral = shared_teacher_routes
            author, counterpart = (deepseek, mistral) if role == "deepseek" else (mistral, deepseek)
            policy.update(
                {"author.relay_job": author, "solver.relay_job": counterpart, "adversary.relay_job": counterpart}
            )
            if packet_judge:
                # Shared vLLM metrics include other tenants' queues. The broker admits streams
                # after the completion probe, and the driver still enforces its concurrency limit.
                for teacher_role in ("author", "solver", "adversary"):
                    policy[f"{teacher_role}.metrics_url"] = ""
                    if shared_rno:
                        policy[f"{teacher_role}.model_slots"] = 0
        policy.update(
            {
                "proposals.environments": ["container"] if image else ["reasoning"],
                "proposals.verifications": ["code", "decision_model", "answer_in_box"],
                "sandbox.agent_harness": "tools" if together_teachers or shared_rno else "worker-pi",
                "sandbox.task_images": [image or GRADER_BASE_IMAGE],
                "adversary.roster": [] if family in adversary_bypass_families else ["false_accept", "false_reject"],
            }
        )
        if stage == "p1":
            policy["band.use"] = "measurement"
            if phase == "agentic":
                policy["adversary.execution"] = "rollout"
            if max_modify_rounds is not None:
                policy["budget.max_modify_rounds"] = max_modify_rounds
            judge_model, judge_url, judge_secret = (
                (PACKET_JUDGE_MODEL, PACKET_JUDGE_URL, "TOGETHER_API_KEY")
                if packet_judge
                else (HOSTED, HOSTED_URL, HOSTED_SECRET)
            )
            policy.update(
                {
                    "judge.model": judge_model if "judge" in VERIFYIT_MODES[family] else "",
                    "judge.hosted_base_url": judge_url,
                    "judge.hosted_secret_name": judge_secret,
                    "judge.model_slots": 0,
                    "judge.metrics_url": "",
                    "judge.reasoning_effort_placement": "top_level",
                    "judge.relay_job": "",
                }
            )
            if family in {"gpqa-diamond", "longbench-v2"}:
                policy["band.low"] = 0.5
        if phase == "chat" and not image:
            prompts = Path("lib/taskforge/src/taskforge/policy/defaults")
            author_prompt = load_policy(prompts).prompt("author.user").template
            policy["author.user"] = (
                author_prompt
                + "\nFor this reasoning proposal, keep the solver machine-free with no image or shell capability. "
                "The solver returns a chat reply. A verifier that executes code uses its own grader machine "
                "with the allowed Python image. Use a placed stdio verifier for programming answers."
            )
        driver_env = None
        if hosted_teachers or together_teachers:
            if shared is None:
                driver_env = dict(os.environ)
                driver_env.pop("GLM_RELAY_JOB", None)
                base, secret = (
                    (PACKET_JUDGE_URL, "TOGETHER_API_KEY") if together_teachers else (HOSTED_URL, HOSTED_SECRET)
                )
                driver_env.update(GLM_BASE_URL=base, GLM_API_KEY=require_secret(secret))
            counterpart = "mistral" if role == "deepseek" else "deepseek"
            for model_role, teacher in (("author", role), ("solver", counterpart), ("adversary", counterpart)):
                policy[f"{model_role}.model"] = PACKET_JUDGE_MODEL if together_teachers else HOSTED_TEACHERS[teacher]
                policy[f"{model_role}.relay_job"] = ""
                policy[f"{model_role}.metrics_url"] = ""
                policy[f"{model_role}.model_slots"] = 0
                policy[f"{model_role}.reasoning_effort_placement"] = "top_level"
            policy["sampling.top_p"] = 1.0
        if quality_checks:
            policy["quality.require_canonical_reply"] = True
            policy["quality.profile"] = quality_profile(family).value
            policy["quality.enforce"] = True
            policy["quality.document_only"] = family in DOCUMENT_ONLY
            if family in {"longbench-v2", "mrcr"}:
                policy["quality.context_min_tokens"] = 32_768
            prompts = load_policy(Path("lib/taskforge/src/taskforge/policy/defaults"))
            policy["author.user"] = (
                policy.get("author.user", prompts.prompt("author.user").template) + "\n" + AUTHORING_CHECKS
            )
            if family == "mrcr":
                policy["quality.cue_review"] = (
                    prompts.prompt("quality.cue_review").template
                    + "\nIn recall dialogues, selecting an earlier reply by ordinal, adding a specified literal "
                    "prefix and reproducing that reply verbatim are ordinary solver requirements. Flag evaluation "
                    "or grader disclosures, instructions for constructing an evaluation item and answer leaks. "
                    "Apply those rules to the final request as well."
                )
        if stage == "p1":
            modes = pilot_verifyit_modes(family, image)
            if allowed_verifier_modes is not None:
                if not allowed_verifier_modes or not set(allowed_verifier_modes).issubset(modes):
                    raise ValueError(f"Requested verifier modes are outside the pinned contract for {family}")
                modes = allowed_verifier_modes
            policy["quality.verifyit_modes"] = modes
            templates = load_policy(Path("lib/taskforge/src/taskforge/policy/defaults"))
            instructions = verifier_prompt_template(family, modes)
            for prompt in ("author.user", "author.repair", "author.revision"):
                policy[prompt] = policy.get(prompt, templates.prompt(prompt).template) + "\n" + instructions
        name = f"{family}-{role}-{index:02d}"
        if wave:
            name = f"{wave}-{name}"
        folder = work / name
        folder.mkdir()
        overlay = folder / "overlay.json"
        overlay.write_text(json.dumps(policy))
        sample = folder / "sample.json"
        sample.write_text(
            json.dumps({"sample": [{"rank": index, "proposal": uri} for index, uri in enumerate(proposals, 1)]})
        )
        destination = output / name
        index = output / "driver-inputs" if recovery else root / stage / "driver-inputs" / phase
        registered = index / name / "sample.json"
        if preserve_driver_index and (not register_missing_cohorts or registered.exists()):
            if json.loads(registered.read_text()) != json.loads(sample.read_text()):
                raise ValueError(f"Resume would change the original cohort manifest for {name}")
        else:
            registered.write_text(sample.read_text())
        print(f"{stage.upper()}_COHORT", name, len(proposals), flush=True)
        if prepare:
            return
        async with (gate if shared is None else nullcontext()):
            metrics_path = destination / "cohort-metrics.json"
            if (
                preserve_driver_index
                and not resume_held
                and metrics_path.exists()
                and load(destination, "cohort-metrics.json")["exit_code"] == 0
            ):
                return
            previous = json.loads(metrics_path.read_text()) if resume_held and metrics_path.exists() else None
            if previous:
                (destination / "cohort-pre-resume-metrics.json").write_text(json.dumps(previous, sort_keys=True))
            if image:
                pool, concurrency = str(6 * image_width), str(image_width)
            else:
                width = chat_concurrency or (12 if stage == "p1" else 8)
                pool, concurrency = str(6 * width), str(width)
            if readiness is not None and not hosted_teachers:
                await readiness.wait(policy)
            started = time.time()
            failure = None
            stats = {}
            recoveries = 0
            if shared is not None:
                pool_policy = load_policy(Path("lib/taskforge/src/taskforge/policy/defaults"))
                pool_effort = pool_policy.setting("provider.pool", str)
                if shared_rno:
                    model = policy["author.model"]
                    if "glm" in model.casefold():
                        raise ValueError("GLM roles must use Together")
                    source = endpoint_source(None, policy["author.relay_job"], "unused", model, pool_effort)
                else:
                    source = endpoint_source(
                        PACKET_JUDGE_URL, None, require_secret("TOGETHER_API_KEY"), PACKET_JUDGE_MODEL, pool_effort
                    )
                arguments = argparse.Namespace(
                    inputs=str(sample),
                    output=str(destination),
                    policy=str(overlay),
                    work_dir=str(folder / "work"),
                    arm="S",
                    resume_held=resume_held,
                    ranks=ranks,
                    buckets=4096,
                    bucket_range=None,
                    concurrency=int(concurrency),
                    pool=int(pool),
                )
                try:
                    await run_pool(arguments, shared=shared, source=source)
                except Exception as error:
                    failure = error
                status = int(failure is not None)
            else:
                driver = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-m",
                    "taskforge.driver",
                    "run",
                    "--inputs",
                    str(sample),
                    "--output",
                    str(destination),
                    "--policy",
                    str(overlay),
                    "--work-dir",
                    str(folder / "work"),
                    "--arm",
                    "S",
                    "--pool",
                    pool,
                    "--concurrency",
                    concurrency,
                    *(("--resume-held",) if resume_held else ()),
                    *(("--ranks", ",".join(map(str, ranks))) if ranks else ()),
                    env=driver_env,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                    limit=1024 * 1024,
                )
                assert driver.stdout is not None
                async for line in driver.stdout:
                    sys.stdout.buffer.write(line)
                    sys.stdout.buffer.flush()
                    if b"left in availability window, retrying in" in line:
                        recoveries += 1
                    if metrics := POOL_METRICS.search(line):
                        stats = dict(
                            zip(("created", "reused", "reset_failures", "peak"), map(int, metrics.groups()), strict=True)
                        )
                status = await driver.wait()
            receipt = {
                "family": family,
                "author": role,
                "started": started,
                "finished": time.time(),
                "pool_capacity": int(pool),
                "pool": stats,
                "backoff_events": recoveries,
                "exit_code": status,
            }
            if shared is not None:
                receipt["shared_phase_slots"] = shared.workpieces.slots
                receipt["pool_and_backoff_scope"] = "Prior cohort attempts only; shared activity is in the phase pool receipt and job logs"
            if together_teachers:
                receipt["teacher_provider"] = {"base_url": PACKET_JUDGE_URL, "model": PACKET_JUDGE_MODEL}
            if shared_teacher_routes is not None:
                receipt["teacher_routes"] = {
                    "author": policy["author.relay_job"],
                    "counterpart": policy["solver.relay_job"],
                }
            if previous:
                receipt["started"] = min(started, previous["started"])
                receipt["backoff_events"] += previous["backoff_events"]
                receipt["pool"] = {
                    field: stats.get(field, 0) + previous["pool"].get(field, 0)
                    for field in ("created", "reused", "reset_failures")
                }
                receipt["pool"]["peak"] = max(stats.get("peak", 0), previous["pool"].get("peak", 0))
            metrics_path.write_text(json.dumps(receipt, sort_keys=True))
            print(f"{stage.upper()}_COHORT_METRICS", name, json.dumps(receipt, sort_keys=True), flush=True)
            if status:
                raise RuntimeError(f"{stage.upper()} driver failed for {name}") from failure

    async def run_cohorts(shared: SharedDriverPool | None = None):
        return await asyncio.gather(
            *(cohort(index, key, tasks, shared) for index, key, tasks in selected), return_exceptions=True
        )

    stop = asyncio.Event()
    monitor = None if prepare else asyncio.create_task(sample_sandboxes(output, stop, resume_held, cohort_name or wave))
    try:
        if shared_phase_slots is None:
            results = await run_cohorts()
        else:
            cohort_slots = image_width if phase == "agentic" else (chat_concurrency or 12)
            max_slots = min(P1_COHORT_LIMIT, len(selected)) * cohort_slots
            if not 0 < shared_phase_slots <= max_slots:
                raise ValueError(f"Shared {phase} workpiece slots must be within the existing {max_slots}-slot cap")
            configure_coreweave_s3()
            policy = load_policy(Path("lib/taskforge/src/taskforge/policy/defaults")).overlaid(sandbox_policy)
            capacity = SANDBOXES_PER_WORKPIECE * shared_phase_slots
            job = get_job_info()
            if job is None:
                raise ValueError("Shared P1 phase pools require Iris")
            identity = job.job_id.to_wire().rsplit("/", 1)[-1] + f"-{job.attempt_id}"
            aggregate = output / "shared-pools" / f"{identity}.json"
            peak = 0

            def record_pool(statistics: MachinePoolStatistics) -> None:
                record = {
                    "phase": phase, "workpiece_capacity": shared_phase_slots, "workpiece_peak": peak,
                    "machine_capacity": capacity, **asdict(statistics),
                }
                aggregate.write_text(json.dumps(record, sort_keys=True))
                print("P1_SHARED_POOL", json.dumps(record, sort_keys=True), flush=True)

            async with shared_driver_pool(policy, shared_phase_slots, capacity, report_statistics=record_pool) as pool:
                print("P1_SHARED_PERMITS", phase, shared_phase_slots, capacity, flush=True)
                try:
                    results = await run_cohorts(pool)
                finally:
                    peak = pool.workpieces.peak
    finally:
        stop.set()
        if monitor is not None:
            await monitor
    failures = [item for item in results if isinstance(item, Exception)]
    if failures:
        raise ExceptionGroup(f"{stage.upper()} cohorts failed", failures)


def main():
    parser = argparse.ArgumentParser(description="Stage or run an admitted P0 phase")
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--phase", choices=("agentic", "chat"), required=True)
    parser.add_argument("--encoder-receipt")
    parser.add_argument("--chat-families", nargs="*")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--resume-held", action="store_true")
    parser.add_argument("--cohort", help="Resume only the named P0 cohort")
    parser.add_argument("--recovery", action="store_true", help="Record scoped input lists beneath the recovery output")
    args = parser.parse_args()
    if args.cohort and not args.resume_held:
        parser.error("--cohort requires --resume-held")
    root = StoragePath(args.root)
    groups = (
        agentic_groups(root, args.encoder_receipt) if args.phase == "agentic" else chat_groups(root, args.chat_families)
    )
    if not groups:
        raise ValueError(f"No admitted {args.phase} cohort")
    with TemporaryDirectory(prefix="taskforge-188-p0-") as directory:
        work = Path(directory)
        if args.phase == "agentic" and not args.prepare:
            setup_pi(work)
        os.environ["GLM_RELAY_JOB"] = "/serve/teacher-deepseek-west-188"
        asyncio.run(
            drive(
                root,
                StoragePath(args.output),
                groups,
                work,
                args.phase,
                args.prepare,
                args.resume_held,
                args.cohort,
                args.recovery,
            )
        )


if __name__ == "__main__":
    main()
