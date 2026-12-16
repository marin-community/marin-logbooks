# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Phase 3 Agentic Four evaluation pipeline (TB2.1, SWE-bench Pro V2, SWE-bench Science, PaperBench Code-Dev).

Runs full task sets (never subsets) on Marin's native RolloutEngine + Daytona EVAL declarative
image builds, using the Phase 3 Pi harness (no compaction, 131,072 context, 16,384 output/turn,
stdin instruction delivery, and aai-open@31f8d847 v4 sticky finish notices).

All runs execute at BATCH priority with no deadlines, persist incremental FineStore results to S3
so they resume cleanly across BATCH preemptions and 12-hour CoreWeave S3 STS key expiries, and
seal under #10197 rules once >=90% of assigned attempts have valid scored outcomes (infrastructure
errors are never scored).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import gzip
import hashlib
import io
import json
import logging
import re
import tarfile
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import httpx
from evalrecords.rollout_attempts import ATTEMPTS_TABLE, Attempt, AttemptPhase, attempt_from_row
from finestore.eval import ARCHIVE_SAMPLES_TABLE
from finestore.reader import ReadView
from fray.current_client import set_current_client
from fray.local_backend import LocalClient
from levanter.compat.hf_checkpoints import load_tokenizer
from marin.evaluation.runner import _local_endpoint_session
from marin.evaluation.task_worker import (
    DEFAULT_MAX_ATTEMPTS,
    MODEL_REQUEST_RETRIES,
    execution_config,
    model_client,
)
from marin.rollouts.evaluation import (
    EpisodeBudget,
    EvaluationRunConfig,
    HarnessFactory,
    ModelIdentity,
    run_evaluation,
)
from phase3_agentic_pi import FinishNoticePolicy, phase3_pi_harness
from phase3_imo import (
    CONTEXT,
    author_checkout,
    candidate,
    judge,
    model_id,
    serving,
    serving_candidate,
    source_bytes,
    wait_for_inputs,
    wait_for_root,
)
from phase3_inputs import ROOT
from rigging.filesystem.conditional_object import ConditionalWriteError, conditional_object
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.agents.pi.agent import PI_HARNESS, PiOptions, PiThinking, PiThinkingFormat
from rolloutengine.chat import ChatModel
from rolloutengine.completion import CompletionModel
from rolloutengine.harness.core import Harness, HarnessContext
from rolloutengine.models import RolloutLimits
from shellbox.deployment import ShellboxConfig
from shellbox.image import DockerBuildContext, InlineFile, TaskResource
from shellbox.machine import Backend, Command, CommandSemantics, NetworkPolicy
from shellbox.requirements import MachineRuntimeSpec
from taskcompendium.evaluation.spec import (
    AgentEpisode,
    EpisodeAgent,
    EpisodeInputs,
    EpisodeLimits,
    PiAgent,
)
from taskcompendium.grading_result import Outcome
from taskcompendium.importers.harbor.package import AGENT_CAPABILITIES, LOG_DIRECTORIES, JobSettings
from taskcompendium.models import (
    AgentMachine,
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    FileReward,
    PlainText,
    ResourceGroups,
    RewardFile,
    RewardFileFormat,
    ScriptGrader,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline.evaluation import publish_evaluation_corpus
from taskcompendium.pipeline.inputs import ConversionContext, SourceFiles, SourceFormat
from taskcompendium.pipeline.models import IntendedUse, RawRow, SourceRecipe
from zephyr.context import ZephyrContext

from experiments.evaluation.benchmarks import swebench_science
from experiments.evaluation.benchmarks.agentic import TERMINAL_BENCH_2_1, TERMINAL_BENCH_ATTEMPT_TIMEOUT
from experiments.evaluation.benchmarks.harbor import (
    EPISODE_LABEL,
    MODEL_TURN_TIMEOUT,
    PI_MAX_OUTPUT_TOKENS,
    harbor_item,
    harbor_protocol,
    harbor_source,
    pi_install,
)
from experiments.evaluation.benchmarks.swebench_pro import SWEBENCH_PRO, SWEBENCH_PRO_JOB
from experiments.post_training.task_curation.campaign import CampaignRuntime
from experiments.post_training.task_curation.pipeline import (
    CurationRecipe,
    DownloadRequest,
    download_source,
    source_recipe,
)

logger = logging.getLogger(__name__)

SEAL_THRESHOLD = 0.90
PI_VERSION = "0.87.0"
PI_AGENT = PiAgent(version=PI_VERSION, setup_timeout=360)
PI_AGENT_XHIGH = PiAgent(version=PI_VERSION, thinking="xhigh", setup_timeout=360)
# Shellbox's HTTP model relay runs python3 inside the guest container; minimal TB2.1 images may lack it.
PYTHON3_INSTALL = (
    "RUN if ! command -v python3 >/dev/null; then "
    "if command -v apt-get >/dev/null; then apt-get update && DEBIAN_FRONTEND=noninteractive "
    "apt-get install -y --no-install-recommends python3 && rm -rf /var/lib/apt/lists/*; "
    "elif command -v apk >/dev/null; then apk add --no-cache python3; fi; fi\n"
)
# Daytona EVAL enforces a 10 GiB per-sandbox disk limit (Marin #12108).
DAYTONA_EVAL_DISK_MB = 10 * 1024
DAYTONA_EVAL_KEY_ENV = "DAYTONA_EVAL_API_KEY"
FRONTIER_EVALS_COMMIT = "b78dab1d"
PAPERBENCH_BASE_IMAGE = "ubuntu:22.04"
PAPERBENCH_VERSION = "2026.12.15.1"
PAPERBENCH_SNAPSHOT_CMD = (
    "mkdir -p /logs/verifier && cd /home/submission 2>/dev/null && "
    "find . -path ./.git -prune -o -type f -size -10M -print0 | "
    "tar --null -T - -czf /logs/verifier/submission_dir.tar.gz 2>/dev/null || true"
)
PAPERBENCH_TEST_SH = (
    "#!/bin/bash\n"
    "mkdir -p /logs/verifier\n"
    f"{PAPERBENCH_SNAPSHOT_CMD}\n"
    "echo '{\"reward\": 0.0}' > /logs/verifier/reward.json\n"
)
PAPERBENCH_DOCKERFILE_PREFIX = (
    f"FROM {PAPERBENCH_BASE_IMAGE}\n"
    "ENV DEBIAN_FRONTEND=noninteractive\n"
    "RUN apt-get update && apt-get install -y --no-install-recommends "
    "python3 python3-pip python3-venv git build-essential curl ca-certificates poppler-utils "
    "&& rm -rf /var/lib/apt/lists/*\n"
    "RUN pip3 install --no-cache-dir numpy scipy pandas scikit-learn matplotlib pyyaml tqdm pytest\n"
    f"{pi_install(PI_AGENT)}"
    "RUN mkdir -p /home/paper /home/submission /logs/verifier /logs/agent\n"
)

# Universal Pi 0.87.0 installer supporting both Alpine (musl) and Debian/Ubuntu (glibc)
# without modifying any repository's preinstalled Node/Go/Python toolchain.
UNIVERSAL_PI_INSTALL = """\
RUN set -eu; \\
    if [ -f /etc/alpine-release ] || command -v apk >/dev/null 2>&1; then \\
        apk add --no-cache ca-certificates curl libstdc++ libgcc bash python3; \\
        NODE_URL="https://unofficial-builds.nodejs.org/download/release/v22.23.5/node-v22.23.5-linux-x64-musl.tar.gz"; \\
        NODE_SHA="5916fad10a05e47f2dcbd70f993a03967ffd51330f40415ec8afdd9928dc10be"; \\
    else \\
        if ! command -v curl >/dev/null 2>&1 || ! command -v python3 >/dev/null 2>&1; then \\
            if command -v apt-get >/dev/null 2>&1; then \\
                apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \\
                    ca-certificates curl python3 && rm -rf /var/lib/apt/lists/*; \\
            elif command -v dnf >/dev/null 2>&1; then \\
                dnf install -y ca-certificates curl python3; \\
            elif command -v yum >/dev/null 2>&1; then \\
                yum install -y ca-certificates curl python3; \\
            fi; \\
        fi; \\
        NODE_URL="https://nodejs.org/dist/v22.23.5/node-v22.23.5-linux-x64.tar.gz"; \\
        NODE_SHA="c54118104acc524633b5abe106bbf44a53126ec8b4e5fa105cb92b5d7de8a1a1"; \\
    fi; \\
    curl -fsSL -o /tmp/node.tar.gz "$NODE_URL"; \\
    echo "$NODE_SHA  /tmp/node.tar.gz" | sha256sum -c -; \\
    mkdir -p /opt/pi; \\
    tar -xzf /tmp/node.tar.gz -C /opt/pi --strip-components=1 --no-same-owner; \\
    rm /tmp/node.tar.gz; \\
    PATH=/opt/pi/bin:$PATH npm install -g --ignore-scripts @earendil-works/pi-coding-agent@0.87.0; \\
    printf '#!/bin/sh\\nPATH=/opt/pi/bin:$PATH exec /opt/pi/bin/pi "$@"\\n' > /usr/local/bin/pi; \\
    chmod 755 /usr/local/bin/pi; \\
    test "$(pi --version | tail -n 1)" = "0.87.0"
ENV PATH=$PATH:/opt/pi/bin
"""

CORPORA_ROOT = f"{ROOT}/agentic-corpora-v1"
PRO_REPAIRED_CORPUS = f"{CORPORA_ROOT}/swebench-pro-repaired-v1"
PRO_REPAIR_SUBDIR = "repair-77-v1"
PRO_DIAG_PATH = f"{ROOT}/evals-agentic-v2/swebench-pro/diagnose-pro-v2.json"
EVAL_ROOT = f"{ROOT}/evals-agentic-v2"


@dataclass(frozen=True)
class BenchmarkSpec:
    name: str
    title: str
    expected_tasks: int
    trials: int
    concurrency: int
    policy: FinishNoticePolicy
    needs_paperbench_judge: bool = False

    @property
    def expected_attempts(self) -> int:
        return self.expected_tasks * self.trials


BENCHMARKS: dict[str, BenchmarkSpec] = {
    "tb21": BenchmarkSpec(
        name="tb21",
        title="Terminal-Bench 2.1 (89 tasks x 5)",
        expected_tasks=89,
        trials=5,
        concurrency=16,
        policy=FinishNoticePolicy(
            context_window=CONTEXT,
            max_output_tokens=PI_MAX_OUTPUT_TOKENS,
            context_warn_remaining=24_000,
            context_reserve=17_000,
            response_warn_tokens=111_905,
            response_allowance_tokens=17_000,
        ),
    ),
    "swebench-pro": BenchmarkSpec(
        name="swebench-pro",
        title="SWE-bench Pro V2 (642 tasks x 1)",
        expected_tasks=642,
        trials=1,
        concurrency=16,
        policy=FinishNoticePolicy(
            context_window=CONTEXT,
            max_output_tokens=PI_MAX_OUTPUT_TOKENS,
            context_warn_remaining=24_000,
            context_reserve=17_000,
        ),
    ),
    "swebench-science": BenchmarkSpec(
        name="swebench-science",
        title="SWE-bench Science (118 tasks x 4)",
        expected_tasks=118,
        trials=4,
        concurrency=16,
        policy=FinishNoticePolicy(
            context_window=CONTEXT,
            max_output_tokens=PI_MAX_OUTPUT_TOKENS,
            context_warn_remaining=24_000,
            context_reserve=17_000,
        ),
    ),
    "paperbench": BenchmarkSpec(
        name="paperbench",
        title="PaperBench Code-Dev (20 papers x 3)",
        expected_tasks=20,
        trials=3,
        concurrency=10,
        policy=FinishNoticePolicy(
            context_window=CONTEXT,
            max_output_tokens=PI_MAX_OUTPUT_TOKENS,
            context_warn_remaining=24_000,
            context_reserve=17_000,
        ),
        needs_paperbench_judge=True,
    ),
}


def corpus_path(bench: str) -> str:
    return f"{CORPORA_ROOT}/{bench}"


def run_output_path(bench: str, arm: str, size: str) -> str:
    return f"{EVAL_ROOT}/{bench}/{model_id(arm, size)}"


def _resolve_lfs_file(raw_bytes: bytes, rel_repo_path: str) -> bytes:
    """Resolve a Git LFS pointer from openai/frontier-evals@b78dab1d and verify its sha256."""
    if not raw_bytes.startswith(b"version https://git-lfs.github.com/spec/v1"):
        return raw_bytes
    text = raw_bytes.decode("utf-8")
    match = re.search(r"oid sha256:([0-9a-f]{64})", text)
    if match is None:
        raise ValueError(f"Malformed LFS pointer for {rel_repo_path}")
    expected_sha = match.group(1)
    url = f"https://media.githubusercontent.com/media/openai/frontier-evals/{FRONTIER_EVALS_COMMIT}/{rel_repo_path}"
    data = source_bytes(url)
    actual_sha = hashlib.sha256(data).hexdigest()
    if actual_sha != expected_sha:
        raise ValueError(f"LFS sha256 mismatch for {rel_repo_path}: expected {expected_sha}, got {actual_sha}")
    return data


def _extract_frontier_evals(target: Path) -> Path:
    """Download and extract openai/frontier-evals@b78dab1d project/paperbench into ``target``."""
    url = f"https://codeload.github.com/openai/frontier-evals/tar.gz/{FRONTIER_EVALS_COMMIT}"
    raw_tar = source_bytes(url)
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:gz") as tf:
        members = [m for m in tf.getmembers() if "/project/paperbench/" in m.name]
        tf.extractall(target, members=members, filter="data")
    roots = list(target.glob("frontier-evals-*/project/paperbench"))
    if len(roots) != 1:
        raise RuntimeError(f"Expected 1 paperbench root in frontier-evals archive, found {roots}")
    return roots[0]


def _prepare_paperbench_corpus(output_path: str, *, smoke_limit: int | None = None) -> None:
    """Build and publish the 20-paper PaperBench Code-Dev corpus into ``output_path``."""
    with TemporaryDirectory(prefix="paperbench-prep-") as tmp_str:
        tmp = Path(tmp_str)
        pb_root = _extract_frontier_evals(tmp / "frontier")
        with author_checkout(tmp / "aai"):
            from task_synthesis.paperbench import build_tasks as synth_build  # noqa: PLC0415

            instruction_text = synth_build.instruction()
            papers = [p.strip() for p in (pb_root / "experiments/splits/all.txt").read_text().splitlines() if p.strip()]
            if len(papers) != 20:
                raise ValueError(f"Expected 20 PaperBench all-split papers, got {len(papers)}")
            if smoke_limit is not None:
                papers = papers[:smoke_limit]

            staged = tmp / "staged"
            staged.mkdir()
            rows_jsonl = staged / "papers.jsonl"
            records: list[dict[str, Any]] = []
            for pid in papers:
                pdir = pb_root / "data/papers" / pid
                files: dict[str, str] = {}
                for fname in ("paper.md", "paper.pdf", "addendum.md", "blacklist.txt"):
                    rel = f"project/paperbench/data/papers/{pid}/{fname}"
                    content = _resolve_lfs_file((pdir / fname).read_bytes(), rel)
                    files[fname] = base64.b64encode(content).decode("ascii")
                assets_dir = pdir / "assets"
                if assets_dir.is_dir():
                    for asset in sorted(assets_dir.iterdir()):
                        if asset.is_file():
                            rel = f"project/paperbench/data/papers/{pid}/assets/{asset.name}"
                            content = _resolve_lfs_file(asset.read_bytes(), rel)
                            files[f"assets/{asset.name}"] = base64.b64encode(content).decode("ascii")
                records.append({"paper_id": pid, "files": files, "instruction": instruction_text})
            rows_jsonl.write_text("\n".join(json.dumps(r) for r in records) + "\n")

            def convert_paper(row: RawRow, _ctx: ConversionContext) -> TaskSpec:
                pid = row.data["paper_id"]
                files_b64: dict[str, str] = row.data["files"]
                resources = tuple(
                    TaskResource(
                        path=f"paper/{rel}",
                        source=InlineFile(content_base64=b64),
                        mode="0644",
                    )
                    for rel, b64 in sorted(files_b64.items())
                )
                episode = EpisodeInputs(
                    agent_timeout=10_800,
                    verifier_timeout=600,
                    cpus=2,
                    memory_mb=8192,
                    storage_mb=DAYTONA_EVAL_DISK_MB,
                    network=NetworkPolicy.DENY,
                )
                return TaskSpec(
                    id=row.id,
                    source=row.source,
                    context=ConversationInput(events=(TextMessage(role="user", content=row.data["instruction"]),)),
                    environment_requirements=EnvironmentRequirements(
                        capabilities=AGENT_CAPABILITIES,
                        command_semantics=CommandSemantics.LINUX_PROCESS,
                        docker_image=None,
                        docker_build=DockerBuildContext(
                            files=(
                                TaskResource(
                                    path="Dockerfile",
                                    source=InlineFile(
                                        content_base64=base64.b64encode(
                                            (PAPERBENCH_DOCKERFILE_PREFIX + "WORKDIR /home\n").encode("utf-8")
                                        ).decode("ascii")
                                    ),
                                    mode="0644",
                                ),
                            )
                        ),
                        working_directory="/home",
                        setup_commands=(LOG_DIRECTORIES,),
                        environment_variables={},
                    ),
                    answer_type=AnswerType.WORKSPACE_STATE,
                    answer_format=PlainText(),
                    grader=ScriptGrader(
                        argv=("bash", "/tests/test.sh"),
                        cwd="/home",
                        answer_path=None,
                        timeout=600,
                        reward=FileReward(
                            files=(RewardFile(path="/logs/verifier/reward.json", format=RewardFileFormat.JSON),)
                        ),
                        placement=AgentMachine(),
                    ),
                    resources=ResourceGroups(
                        worker=resources,
                        verifier=(
                            TaskResource(
                                path="test.sh",
                                source=InlineFile(
                                    content_base64=base64.b64encode(PAPERBENCH_TEST_SH.encode()).decode("ascii")
                                ),
                                mode="0755",
                            ),
                        ),
                    ),
                    tags=("eval", "paperbench"),
                    labels={"paper_id": pid, EPISODE_LABEL: episode.model_dump_json()},
                )

            episode_spec = AgentEpisode(
                harness=PI_AGENT,
                max_input_tokens=CONTEXT,
                limits=EpisodeLimits(
                    max_turns=None,
                    max_total_tokens=None,
                    model_turn_timeout=MODEL_TURN_TIMEOUT,
                    total_turn_timeout=None,
                    verifier_timeout=600,
                    attempt_timeout=14_400,
                ),
            )
            recipe = SourceRecipe(
                name="paperbench-code-dev-all",
                version=PAPERBENCH_VERSION,
                source=SourceFiles(
                    dataset="openai/frontier-evals",
                    revision=FRONTIER_EVALS_COMMIT,
                    patterns=("papers.jsonl",),
                    format=SourceFormat.JSONL,
                ),
                convert=convert_paper,
                rubric=None,
                controls=None,
                intended_use=IntendedUse.EVAL,
                resource_budget_bytes=128 * 1024 * 1024,
            )
            protocol = harbor_protocol(
                "paperbench-code-dev",
                PAPERBENCH_VERSION,
                max_output_tokens=PI_MAX_OUTPUT_TOKENS,
                requires_judge=False,
                trials=BENCHMARKS["paperbench"].trials,
            )
            with ZephyrContext(
                name="paperbench-corpus",
                client=LocalClient(),
                max_workers=8,
                chunk_storage_prefix=str(tmp / "zephyr"),
            ) as zctx:
                manifest = publish_evaluation_corpus(
                    recipe,
                    protocol,
                    partial(harbor_item, agent=episode_spec),
                    zctx,
                    str(staged),
                    output_path,
                    protocol_name="phase3-pi-132k",
                )
            logger.info("Published PaperBench corpus (%d tasks) -> %s", manifest.rows, output_path)


def _trim_staged_archives(staged: Path, limit: int) -> None:
    """Keep only the first ``limit`` staged task archives for local smoke validation."""
    archives = sorted(staged.rglob("*.tar.gz"))
    for extra in archives[limit:]:
        extra.unlink()


def _prepare_harbor_corpus(bench: str, output_path: str, *, smoke_limit: int | None = None) -> None:
    """Download, lower, and publish TB2.1, SWE-bench Pro V2, or SWE-bench Science to ``output_path``."""
    spec = BENCHMARKS[bench]
    if bench == "tb21":
        source = harbor_source(
            TERMINAL_BENCH_2_1,
            PI_AGENT,
            max_input_tokens=CONTEXT,
            max_output_tokens=PI_MAX_OUTPUT_TOKENS,
            trials=spec.trials,
            job=JobSettings(agent_timeout=7200, agent_install=PYTHON3_INSTALL + pi_install(PI_AGENT)),
            protocol="phase3-pi-132k",
        )
    elif bench == "swebench-pro":
        source = harbor_source(
            SWEBENCH_PRO,
            PI_AGENT,
            max_input_tokens=CONTEXT,
            max_output_tokens=PI_MAX_OUTPUT_TOKENS,
            trials=spec.trials,
            job=replace(SWEBENCH_PRO_JOB, agent_install=UNIVERSAL_PI_INSTALL),
            protocol="phase3-pi-132k",
        )
    elif bench == "swebench-science":
        episode = AgentEpisode(
            harness=PI_AGENT_XHIGH,
            max_input_tokens=CONTEXT,
            limits=EpisodeLimits(
                max_turns=None,
                max_total_tokens=None,
                model_turn_timeout=MODEL_TURN_TIMEOUT,
                total_turn_timeout=None,
                verifier_timeout=None,
                attempt_timeout=10_800,
            ),
        )
        recipe = CurationRecipe(
            name="harbor-swebench-science-phase3-pi",
            version=swebench_science.VERSION,
            intended_use=IntendedUse.EVAL,
            source=swebench_science._source(
                "pi-xhigh", max_input_tokens=CONTEXT, max_output_tokens=PI_MAX_OUTPUT_TOKENS
            ).config.recipe.source,
            convert=swebench_science.convert,
        )
        protocol = harbor_protocol(
            swebench_science.BENCHMARK,
            swebench_science.VERSION,
            max_output_tokens=PI_MAX_OUTPUT_TOKENS,
            requires_judge=False,
            trials=spec.trials,
        )
        with TemporaryDirectory(prefix=f"prep-{bench}-") as tmp_str:
            staged = Path(tmp_str) / "staged"
            download_source(DownloadRequest(recipe.source, str(staged)), campaign=CampaignRuntime())
            if smoke_limit is not None:
                _trim_staged_archives(staged, smoke_limit)
            with ZephyrContext(
                name=f"prep-{bench}",
                client=LocalClient(),
                max_workers=8,
                chunk_storage_prefix=str(Path(tmp_str) / "zephyr"),
            ) as zctx:
                manifest = publish_evaluation_corpus(
                    source_recipe(recipe, {}, None),
                    protocol,
                    partial(harbor_item, agent=episode),
                    zctx,
                    str(staged),
                    output_path,
                    protocol_name="phase3-pi-132k",
                )
            logger.info("Published %s corpus (%d tasks) -> %s", bench, manifest.rows, output_path)
        return
    else:
        raise ValueError(f"Unknown harbor benchmark: {bench}")

    cfg = source.config
    with TemporaryDirectory(prefix=f"prep-{bench}-") as tmp_str:
        staged = Path(tmp_str) / "staged"
        download_source(DownloadRequest(cfg.recipe.source, str(staged)), campaign=CampaignRuntime())
        if smoke_limit is not None:
            _trim_staged_archives(staged, smoke_limit)
        with ZephyrContext(
            name=f"prep-{bench}",
            client=LocalClient(),
            max_workers=8,
            chunk_storage_prefix=str(Path(tmp_str) / "zephyr"),
        ) as zctx:
            manifest = publish_evaluation_corpus(
                source_recipe(cfg.recipe, {}, None),
                cfg.protocol,
                cfg.item_builder,
                zctx,
                str(staged),
                output_path,
                protocol_name=cfg.protocol_name,
            )
        logger.info("Published %s corpus (%d tasks) -> %s", bench, manifest.rows, output_path)


def prepare_corpora(
    benches: list[str],
    *,
    force: bool = False,
    output_root: str | None = None,
    smoke_limit: int | None = None,
) -> None:
    if output_root is None or output_root.startswith("s3://"):
        configure_coreweave_s3()
    with set_current_client(LocalClient()):
        for bench in benches:
            out = f"{output_root.rstrip('/')}/{bench}" if output_root else corpus_path(bench)
            out_sp = StoragePath(out)
            manifest_path = out_sp / "manifest.json"
            if manifest_path.exists() and not force:
                logger.info("Corpus %s already published at %s; skipping", bench, out)
                continue
            if force and out_sp.exists():
                logger.info("Force-replacing existing corpus at %s", out)
                out_sp.rmtree()
            logger.info("Preparing corpus %s -> %s", bench, out)
            if bench == "paperbench":
                _prepare_paperbench_corpus(out, smoke_limit=smoke_limit)
            else:
                _prepare_harbor_corpus(bench, out, smoke_limit=smoke_limit)


def _paperbench_snapshot_callback(output_root: str):
    """Return an async callback that archives /home/submission to S3 before machine teardown."""
    sub_root = StoragePath(output_root) / "submissions"

    async def capture(context: HarnessContext) -> None:
        if context.machine is None:
            return
        await context.machine.run(Command(argv=("bash", "-lc", PAPERBENCH_SNAPSHOT_CMD), timeout=300.0))
        with TemporaryDirectory(prefix="pb-snap-") as tmp_str:
            local_tar = Path(tmp_str) / "submission_dir.tar.gz"
            try:
                await context.machine.download_file("/logs/verifier/submission_dir.tar.gz", local_tar)
            except Exception as exc:
                logger.warning("No submission_dir.tar.gz for %s/%s: %s", context.task.id, context.rollout_id, exc)
                return
            if not local_tar.exists() or local_tar.stat().st_size == 0:
                return
            pid = context.task.labels.get("paper_id", context.task.id)
            dest = sub_root / f"{context.task.id}__{pid}__{context.rollout_id}.tar.gz"
            dest.write_bytes(local_tar.read_bytes())
            logger.info("Saved PaperBench submission snapshot -> %s (%d bytes)", dest, local_tar.stat().st_size)

    return capture


class LocalPromptTokenizer:
    """Count exact prompt tokens in-process with the served model's HF tokenizer.

    Avoids HTTP ``/tokenize`` round-trips through Marin's InferenceProxy (which only
    exposes OpenAI chat/completion routes and returns 404 on ``/tokenize``).
    """

    def __init__(self, tokenizer: Any):
        self._tokenizer = tokenizer

    async def __call__(self, payload: dict[str, Any]) -> dict[str, list[int]]:
        messages = payload.get("messages") or []
        tools = payload.get("tools")
        kwargs: dict[str, Any] = {
            "tokenize": True,
            "add_generation_prompt": bool(payload.get("add_generation_prompt", True)),
        }
        if tools:
            kwargs["tools"] = tools
        template_kwargs = payload.get("chat_template_kwargs")
        if isinstance(template_kwargs, dict):
            kwargs.update(template_kwargs)
        try:
            ids = self._tokenizer.apply_chat_template(messages, **kwargs)
            if isinstance(ids, list):
                return {"tokens": ids}
        except Exception:
            pass
        raw = json.dumps(messages, ensure_ascii=False)
        return {"tokens": list(self._tokenizer.encode(raw, add_special_tokens=True))}


def _build_harnesses(
    config: EvaluationRunConfig,
    tokenizer: Any,
    policy: FinishNoticePolicy,
    *,
    bench: str,
    output_root: str,
) -> dict[str, HarnessFactory]:
    prompt_tokenizer = LocalPromptTokenizer(tokenizer)
    callback = _paperbench_snapshot_callback(output_root) if bench == "paperbench" else None

    def make_pi(agent: EpisodeAgent, budget: EpisodeBudget) -> Harness:
        assert isinstance(agent, PiAgent)
        options = PiOptions(
            model=config.model.name,
            thinking_format=PiThinkingFormat.CHAT_TEMPLATE,
            max_input_tokens=min(budget.max_input_tokens, CONTEXT),
            max_output_tokens=min(budget.max_output_tokens, PI_MAX_OUTPUT_TOKENS),
            version=agent.version,
            thinking=None if agent.thinking is None else PiThinking(agent.thinking),
            setup_timeout=agent.setup_timeout,
        )
        return phase3_pi_harness(options, prompt_tokenizer, policy, on_agent_finished=callback)

    return {PI_HARNESS: make_pi}


def build_run_config(bench: str, model_cfg: Any) -> EvaluationRunConfig:
    """Construct the validated RolloutEngine + Daytona EVAL declarative run config."""
    spec = BENCHMARKS[bench]
    deployment = ShellboxConfig(
        order=(Backend.DAYTONA,),
        options={Backend.DAYTONA: {"api_key_env": DAYTONA_EVAL_KEY_ENV, "image_build": "declarative"}},
    )
    return execution_config(
        EvaluationRunConfig(
            model=ModelIdentity(
                name=model_cfg.name,
                revision=model_cfg.identity or model_cfg.location,
                tokenizer=model_cfg.tokenizer,
                tokenizer_revision=model_cfg.tokenizer_revision or "",
                context_window=CONTEXT,
                serving={"cluster": "cw-rno2a", "max_model_len": str(CONTEXT)},
            ),
            max_tokens=PI_MAX_OUTPUT_TOKENS,
            concurrency=spec.concurrency,
            limits=RolloutLimits(
                max_turns=None,
                max_total_tokens=None,
                model_turn_timeout=MODEL_TURN_TIMEOUT,
                tool_turn_timeout=None,
                total_turn_timeout=None,
                verifier_timeout=None,
                attempt_timeout=TERMINAL_BENCH_ATTEMPT_TIMEOUT if bench == "tb21" else 14_400,
                cleanup_timeout=180,
            ),
            deployment=deployment,
            task_machine=MachineRuntimeSpec(
                network=NetworkPolicy.DENY,
                cpus=None,
                memory_mb=None,
                storage_mb=None,
                gpus=0,
                startup_timeout=600,
                cleanup_timeout=180,
            ),
            pi_thinking_format=PiThinkingFormat.CHAT_TEMPLATE,
        )
    )


def run_benchmark(bench: str, arm: str, size: str, *, wait_prepare: str | None) -> None:
    configure_coreweave_s3()
    spec = BENCHMARKS[bench]
    if wait_prepare:
        wait_for_root(wait_prepare)
    wait_for_inputs(arm, size)

    model_cfg = candidate(arm, size)
    output_root = run_output_path(bench, arm, size)
    cpath = corpus_path(bench)

    # Check if already sealed before spinning up GPUs.
    seal_path = StoragePath(output_root) / "seal.json"
    if seal_path.exists():
        logger.info("Already sealed: %s", seal_path)
        return

    run_cfg = build_run_config(bench, model_cfg)
    tokenizer = load_tokenizer(model_cfg.tokenizer, revision=model_cfg.tokenizer_revision, trust_remote_code=False)
    probe_path = StoragePath(output_root) / "eos-probe.json"

    with serving_candidate(arm, size, probe_path) as endpoint:
        logger.info("Serving %s at %s; running %s -> %s", endpoint.model, endpoint.base_url, bench, output_root)

        async def _execute_once() -> None:
            async with (
                run_cfg.deployment.context(cleanup_timeout=run_cfg.limits.cleanup_timeout) as machines,
                model_client(
                    endpoint.base_url, endpoint.api_key or "EMPTY", run_cfg.limits.model_turn_timeout
                ) as client,
            ):
                harnesses = _build_harnesses(run_cfg, tokenizer, spec.policy, bench=bench, output_root=output_root)
                await run_evaluation(
                    (cpath,),
                    output_root,
                    run_cfg,
                    ChatModel(client, endpoint.model, max_tokens=None),
                    completion_model=CompletionModel(client, endpoint.model),
                    machines=machines,
                    harnesses=harnesses,
                    tokenizer=tokenizer,
                )

        for pass_idx in range(DEFAULT_MAX_ATTEMPTS):
            try:
                asyncio.run(_execute_once())
                break
            except Exception as exc:
                logger.warning("Pass %d/%d raised %s", pass_idx + 1, DEFAULT_MAX_ATTEMPTS, exc)
                if pass_idx + 1 == DEFAULT_MAX_ATTEMPTS:
                    raise

    if not spec.needs_paperbench_judge:
        score_and_seal(bench, arm, size)


def _extract_sample_rewards(
    rows: list[dict[str, Any]],
) -> tuple[dict[tuple[str, int, int], float], dict[tuple[str, int], float]]:
    """Index FineStore ``samples`` rows by ``(task_id, trial, retry)`` and ``(task_id, trial)``."""
    by_attempt: dict[tuple[str, int, int], float] = {}
    by_trial: dict[tuple[str, int], float] = {}
    for row in rows:
        doc_id = row.get("doc_id") or row.get("task_id")
        raw_trial = row.get("trial_id")
        grading = row.get("grading") or {}
        score = grading.get("score") if isinstance(grading, dict) else None
        if score is None and isinstance(grading, dict):
            metrics = grading.get("metrics")
            if isinstance(metrics, dict):
                score = metrics.get("reward")
        if not isinstance(doc_id, str) or not isinstance(score, (int, float)):
            continue
        if isinstance(raw_trial, int):
            by_trial[(doc_id, raw_trial)] = float(score)
        elif isinstance(raw_trial, str):
            parts = raw_trial.split("/")
            if len(parts) >= 3 and parts[1].isdigit() and parts[2].isdigit():
                trial_i, retry_i = int(parts[1]), int(parts[2])
                by_attempt[(doc_id, trial_i, retry_i)] = float(score)
                by_trial[(doc_id, trial_i)] = float(score)
    return by_attempt, by_trial


def _write_seal_once(seal_file: StoragePath, summary: dict[str, Any]) -> bool:
    """Atomically write ``seal.json`` once via conditional-create semantics."""
    payload = json.dumps(summary, indent=2).encode() + b"\n"
    try:
        conditional_object(str(seal_file)).write(payload, expected_version=None)
    except ConditionalWriteError:
        return False
    return True


def prepare_swebench_pro_repaired(
    *, force: bool = False, output_path: str | None = None, smoke_limit: int | None = None
) -> None:
    """Build and publish the repaired 642-task SWE-bench Pro V2 corpus (Alpine+Debian Pi 0.87.0)."""
    target = output_path or PRO_REPAIRED_CORPUS
    if target.startswith("s3://"):
        configure_coreweave_s3()
    manifest = StoragePath(target) / "evaluation_manifest.json"
    if manifest.exists() and not force:
        logger.info("Repaired SWE-bench Pro corpus already published: %s", manifest)
        return
    with set_current_client(LocalClient()):
        _prepare_harbor_corpus("swebench-pro", target, smoke_limit=smoke_limit)


def build_repair_pro_config(model_cfg: Any, repair_rows: tuple[str, ...]) -> EvaluationRunConfig:
    """Build the EvaluationRunConfig for rerunning only the 77 repaired SWE-bench Pro V2 tasks."""
    base_cfg = build_run_config("swebench-pro", model_cfg)
    return base_cfg.model_copy(
        update={
            "source_rows": repair_rows,
            "task_machine": MachineRuntimeSpec(
                network=NetworkPolicy.DENY,
                cpus=2,
                memory_mb=4096,
                storage_mb=DAYTONA_EVAL_DISK_MB,
                gpus=0,
                startup_timeout=600,
                cleanup_timeout=180,
            ),
        }
    )


def repair_swebench_pro(arm: str, size: str, *, wait_prepare: str | None, wait_primary: str | None = None) -> None:
    """Rerun only the 77 repaired Alpine SWE-bench Pro V2 tasks into <model>/repair-77-v1, then score & seal."""
    configure_coreweave_s3()
    if wait_prepare:
        wait_for_root(wait_prepare)
    if wait_primary:
        wait_for_root(wait_primary, require_success=False)
    wait_for_inputs(arm, size)

    output_root = run_output_path("swebench-pro", arm, size)
    seal_path = StoragePath(output_root) / "seal.json"
    if seal_path.exists():
        logger.info("Already sealed: %s", seal_path)
        return

    diag = json.loads(StoragePath(PRO_DIAG_PATH).read_text())
    repair_rows = tuple(sorted(info["source_row"] for info in diag["detailed"].values()))
    if len(repair_rows) != 77:
        raise ValueError(f"Expected 77 repaired SWE-bench Pro source rows, found {len(repair_rows)}")

    spec = BENCHMARKS["swebench-pro"]
    model_cfg = candidate(arm, size)
    run_cfg = build_repair_pro_config(model_cfg, repair_rows)
    tokenizer = load_tokenizer(model_cfg.tokenizer, revision=model_cfg.tokenizer_revision, trust_remote_code=False)
    repair_output = f"{output_root}/{PRO_REPAIR_SUBDIR}"
    probe_path = StoragePath(repair_output) / "eos-probe.json"

    with serving_candidate(arm, size, probe_path) as endpoint:
        logger.info(
            "Serving %s at %s; repairing %d SWE-bench Pro tasks -> %s",
            endpoint.model,
            endpoint.base_url,
            len(repair_rows),
            repair_output,
        )

        async def _execute_once() -> None:
            async with (
                run_cfg.deployment.context(cleanup_timeout=run_cfg.limits.cleanup_timeout) as machines,
                model_client(
                    endpoint.base_url, endpoint.api_key or "EMPTY", run_cfg.limits.model_turn_timeout
                ) as client,
            ):
                harnesses = _build_harnesses(
                    run_cfg, tokenizer, spec.policy, bench="swebench-pro", output_root=repair_output
                )
                await run_evaluation(
                    (PRO_REPAIRED_CORPUS,),
                    repair_output,
                    run_cfg,
                    ChatModel(client, endpoint.model, max_tokens=None),
                    completion_model=CompletionModel(client, endpoint.model),
                    machines=machines,
                    harnesses=harnesses,
                    tokenizer=tokenizer,
                )

        for pass_idx in range(DEFAULT_MAX_ATTEMPTS):
            try:
                asyncio.run(_execute_once())
                break
            except Exception as exc:
                logger.warning("Repair pass %d/%d raised %s", pass_idx + 1, DEFAULT_MAX_ATTEMPTS, exc)
                if pass_idx + 1 == DEFAULT_MAX_ATTEMPTS:
                    raise

    score_and_seal("swebench-pro", arm, size)


def _collect_store_outcomes(store_root: str) -> dict[tuple[str, int], tuple[Attempt, float | None]]:
    """Collect latest ``(Attempt, reward)`` per ``(source_row, trial)`` from one FineStore archive."""
    reader = ReadView(store_root)
    latest: dict[tuple[str, int], Attempt] = {}
    for row in reader.iter_rows(ATTEMPTS_TABLE):
        att = attempt_from_row(row)
        key = (att.source_row, att.trial)
        prev = latest.get(key)
        if prev is None or att.retry > prev.retry or (att.retry == prev.retry and att.phase is AttemptPhase.FINISHED):
            latest[key] = att
    rewards_by_attempt, rewards_by_trial = _extract_sample_rewards(list(reader.iter_rows(ARCHIVE_SAMPLES_TABLE)))
    outcomes: dict[tuple[str, int], tuple[Attempt, float | None]] = {}
    for key, att in latest.items():
        reward = rewards_by_attempt.get((att.task_id, att.trial, att.retry))
        if reward is None:
            reward = rewards_by_trial.get((att.task_id, att.trial))
        outcomes[key] = (att, reward)
    return outcomes


def _merge_outcomes(
    primary: dict[tuple[str, int], tuple[Attempt, float | None]],
    supplement: dict[tuple[str, int], tuple[Attempt, float | None]],
) -> tuple[dict[tuple[str, int], tuple[Attempt, float | None]], int]:
    """Merge repair-store outcomes into primary outcomes without overwriting already-valid graded trials."""
    merged = dict(primary)
    repaired_valid = 0
    for key, (rep_att, rep_reward) in supplement.items():
        existing = merged.get(key)
        already_valid = (
            existing is not None
            and existing[0].phase is AttemptPhase.FINISHED
            and existing[0].outcome is Outcome.GRADED
            and existing[1] is not None
        )
        if already_valid:
            continue
        merged[key] = (rep_att, rep_reward)
        if rep_att.phase is AttemptPhase.FINISHED and rep_att.outcome is Outcome.GRADED and rep_reward is not None:
            repaired_valid += 1
    return merged, repaired_valid


def score_and_seal(bench: str, arm: str, size: str) -> dict[str, Any]:
    """Read FineStore attempts & samples (plus any repair supplement) and write summary.json + seal.json."""
    configure_coreweave_s3()
    spec = BENCHMARKS[bench]
    output_root = run_output_path(bench, arm, size)
    outcomes = _collect_store_outcomes(output_root)

    repaired_valid = 0
    repair_root = f"{output_root}/{PRO_REPAIR_SUBDIR}"
    if bench == "swebench-pro" and list((StoragePath(repair_root) / "*").glob()):
        supplement = _collect_store_outcomes(repair_root)
        outcomes, repaired_valid = _merge_outcomes(outcomes, supplement)

    valid_scores: dict[str, list[float]] = defaultdict(list)
    n_valid = 0
    n_infra = 0
    n_pending = 0
    for (source_row, _trial), (att, reward) in outcomes.items():
        if att.phase is not AttemptPhase.FINISHED:
            n_pending += 1
        elif att.outcome is Outcome.GRADED and reward is not None:
            n_valid += 1
            valid_scores[source_row].append(reward)
        else:
            n_infra += 1

    assigned = spec.expected_attempts
    valid_rate = n_valid / assigned if assigned else 0.0
    per_task_means = [sum(vals) / len(vals) for vals in valid_scores.values() if vals]
    mean_score = sum(per_task_means) / len(per_task_means) if per_task_means else 0.0

    summary: dict[str, Any] = {
        "benchmark": bench,
        "title": spec.title,
        "model": model_id(arm, size),
        "assigned": assigned,
        "valid": n_valid,
        "infra": n_infra,
        "pending": n_pending,
        "valid_rate": round(valid_rate, 6),
        "tasks_with_valid": len(per_task_means),
        "expected_tasks": spec.expected_tasks,
        "mean_pass_at_1": round(mean_score, 6),
        "sealed": valid_rate >= SEAL_THRESHOLD,
        "timestamp_utc": datetime.now(UTC).isoformat(),
    }
    if repaired_valid > 0:
        summary["repair_subdir"] = PRO_REPAIR_SUBDIR
        summary["repaired_valid"] = repaired_valid
    (StoragePath(output_root) / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if valid_rate >= SEAL_THRESHOLD:
        seal_file = StoragePath(output_root) / "seal.json"
        if _write_seal_once(seal_file, summary):
            logger.info("SEALED %s/%s: %.4f (%d/%d valid)", bench, model_id(arm, size), mean_score, n_valid, assigned)
    else:
        logger.warning(
            "NOT SEALED %s/%s: %d/%d valid (%.1f%% < 90%%)",
            bench,
            model_id(arm, size),
            n_valid,
            assigned,
            100.0 * valid_rate,
        )
    return summary


async def _grade_paperbench_async(
    arm: str, size: str, judge_url: str, judge_key: str, judge_name: str
) -> dict[str, Any]:
    """Grade all PaperBench Code-Dev submissions for ``(arm, size)`` using Qwen 3.8 27B SimpleJudge."""
    output_root = run_output_path("paperbench", arm, size)
    grade_root = StoragePath(output_root) / "grades"
    sub_root = StoragePath(output_root) / "submissions"

    with TemporaryDirectory(prefix="pb-grade-") as tmp_str:
        tmp = Path(tmp_str)
        pb_root = _extract_frontier_evals(tmp / "frontier")
        with author_checkout(tmp / "aai"):
            from aa_evals.paperbench import judge as pb_judge  # noqa: PLC0415
            from aa_evals.paperbench import official as pb_official  # noqa: PLC0415
            from huggingface_hub import hf_hub_download  # noqa: PLC0415

            pb_official.RAW = pb_root
            orig_constants = pb_official.constants
            orig_questions = pb_official.task_category_questions
            pb_official.constants = lambda raw=str(pb_root): orig_constants(raw)
            pb_official.task_category_questions = lambda raw=str(pb_root): orig_questions(raw)
            missing_pieces = pb_official.check(str(pb_root))
            if missing_pieces:
                raise RuntimeError(f"PaperBench official.py template mismatch: {missing_pieces}")
            tok_file = hf_hub_download(
                repo_id="Qwen/Qwen3.8-27B-FP8",
                filename="tokenizer.json",
                local_dir=str(tmp / "qwen-tok"),
            )
            tok = pb_judge.Tok.from_file(tok_file)

            async with httpx.AsyncClient(
                base_url=judge_url.rstrip("/"),
                headers={"Authorization": f"Bearer {judge_key or 'EMPTY'}"},
                timeout=httpx.Timeout(600.0, connect=30.0),
            ) as http:

                async def chat(body: dict[str, Any], _key: str | None) -> dict[str, Any]:
                    req = {**body, "model": judge_name}
                    last_err: Exception | None = None
                    for attempt in range(MODEL_REQUEST_RETRIES):
                        try:
                            resp = await http.post("/chat/completions", json=req)
                            if resp.status_code == 200:
                                return resp.json()
                            last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                        except Exception as exc:
                            last_err = exc
                        await asyncio.sleep(min(30.0, 2.0 * (attempt + 1)))
                    raise pb_judge.JudgeInfraError(f"Judge failed after retries: {last_err}")

                body_grade = {
                    "temperature": 0.6,
                    "top_p": 0.95,
                    "max_tokens": 16_384,
                    "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "medium"},
                }
                body_parse = {
                    "temperature": 0.0,
                    "max_tokens": 4_096,
                    "chat_template_kwargs": {"enable_thinking": False},
                }

                # Discover all finished attempts in FineStore.
                reader = ReadView(output_root)
                latest: dict[tuple[str, int], Attempt] = {}
                for row in reader.iter_rows(ATTEMPTS_TABLE):
                    att = attempt_from_row(row)
                    key = (att.task_id, att.trial)
                    prev = latest.get(key)
                    if (
                        prev is None
                        or att.retry > prev.retry
                        or (att.retry == prev.retry and att.phase is AttemptPhase.FINISHED)
                    ):
                        latest[key] = att

                # Resolve paper_id per task_id from the published PaperBench corpus.
                from taskcompendium.evaluation.corpus import EvaluationCorpus  # noqa: PLC0415

                task_to_paper: dict[str, str] = {}
                corpus = EvaluationCorpus(corpus_path("paperbench"))
                for case in corpus.cases():
                    pid = case.task.labels.get("paper_id")
                    if pid:
                        task_to_paper[case.task.id] = pid

                # Resolve LFS paper.md in place for every paper directory before CodeDevJudge reads it.
                for tid in sorted({tid for tid, _ in latest}):
                    pid = task_to_paper.get(tid, tid.removeprefix("pbtest-"))
                    pdir = pb_root / "data/papers" / pid
                    pmd = pdir / "paper.md"
                    if pmd.exists():
                        pmd.write_bytes(
                            _resolve_lfs_file(pmd.read_bytes(), f"project/paperbench/data/papers/{pid}/paper.md")
                        )

                # Index available submission tarballs by task_id.
                subs_by_task: dict[str, list[StoragePath]] = defaultdict(list)
                for path in sorted((sub_root / "*.tar.gz").glob(), key=str):
                    tname = path.name.split("__", 1)[0]
                    subs_by_task[tname].append(path)

                sem = asyncio.Semaphore(4)
                leaf_sem = asyncio.Semaphore(32)
                scores_by_paper: dict[str, list[float]] = defaultdict(list)
                n_valid = 0
                n_infra = 0

                async def grade_one(task_id: str, trial: int) -> None:
                    nonlocal n_valid, n_infra
                    grade_file = grade_root / f"{task_id}__a{trial}.json"
                    if grade_file.exists():
                        rec = json.loads(grade_file.read_text())
                        scores_by_paper[task_id].append(float(rec["score"]))
                        n_valid += 1
                        return
                    pid = task_to_paper.get(task_id, task_id.removeprefix("pbtest-"))
                    pdir = pb_root / "data/papers" / pid

                    tars = subs_by_task.get(task_id, [])
                    if trial >= len(tars):
                        # Official early_exit_grade: no submission snapshot -> score 0 without judge calls.
                        rec = {
                            "task_id": task_id,
                            "paper_id": pid,
                            "trial": trial,
                            "score": 0.0,
                            "empty_submission": True,
                        }
                        grade_file.write_text(json.dumps(rec, indent=2) + "\n")
                        scores_by_paper[task_id].append(0.0)
                        n_valid += 1
                        return

                    async with sem:
                        with TemporaryDirectory(prefix=f"pb-sub-{pid}-") as sub_tmp_str:
                            sub_dir = Path(sub_tmp_str)
                            with tarfile.open(fileobj=io.BytesIO(tars[trial].read_bytes()), mode="r:gz") as tf:
                                tf.extractall(sub_dir, filter="data")
                            grader = pb_judge.CodeDevJudge(
                                paper_dir=pdir,
                                submission=sub_dir,
                                chat=chat,
                                tok=tok,
                                n_ctx=CONTEXT - 16_384,
                                body=body_grade,
                                parse_body=body_parse,
                                key=f"{pid}:{trial}",
                                leaf_semaphore=leaf_sem,
                                paper_id=pid,
                            )
                            try:
                                result = await grader.judge()
                            except pb_judge.JudgeInfraError as exc:
                                logger.warning("Judge infra error on %s a%d: %s", task_id, trial, exc)
                                n_infra += 1
                                return
                            score = float(result["score"])
                            rec = {
                                "task_id": task_id,
                                "paper_id": pid,
                                "trial": trial,
                                "score": score,
                                "num_leaf_nodes": result["num_leaf_nodes"],
                                "num_invalid_leaf_nodes": result["num_invalid_leaf_nodes"],
                                "judge_output_valid": result["judge_output_valid"],
                                "graded_tree": result["graded_tree"],
                            }
                            grade_file.write_text(json.dumps(rec, indent=2) + "\n")
                            leaves_gz = grade_root / f"{task_id}__a{trial}.leaves.jsonl.gz"
                            leaves_gz.write_bytes(
                                gzip.compress(("\n".join(json.dumps(x) for x in grader.records) + "\n").encode("utf-8"))
                            )
                            scores_by_paper[task_id].append(score)
                            n_valid += 1

                await asyncio.gather(*(grade_one(tid, tr) for (tid, tr) in sorted(latest)))

    spec = BENCHMARKS["paperbench"]
    assigned = spec.expected_attempts
    valid_rate = n_valid / assigned if assigned else 0.0
    per_paper = [sum(v) / len(v) for v in scores_by_paper.values() if v]
    mean_score = sum(per_paper) / len(per_paper) if per_paper else 0.0
    summary = {
        "benchmark": "paperbench",
        "title": spec.title,
        "model": model_id(arm, size),
        "assigned": assigned,
        "valid": n_valid,
        "infra": n_infra,
        "valid_rate": round(valid_rate, 6),
        "papers_with_valid": len(per_paper),
        "expected_papers": spec.expected_tasks,
        "mean_score": round(mean_score, 6),
        "sealed": valid_rate >= SEAL_THRESHOLD,
        "timestamp_utc": datetime.now(UTC).isoformat(),
    }
    (StoragePath(output_root) / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if valid_rate >= SEAL_THRESHOLD:
        seal_file = StoragePath(output_root) / "seal.json"
        _write_seal_once(seal_file, summary)
    return summary


def grade_paperbench(arm: str, size: str, *, wait_run: str | None) -> None:
    configure_coreweave_s3()
    if wait_run:
        wait_for_root(wait_run)
    wait_for_root("phase3-stage-judge-v1")
    jmodel = judge()
    with serving(jmodel, "H100x1") as session:
        endpoint = _local_endpoint_session(session).model.endpoint
        summary = asyncio.run(
            _grade_paperbench_async(arm, size, endpoint.base_url, endpoint.api_key or "EMPTY", endpoint.model)
        )
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    prep = sub.add_parser("prepare", help="Prepare immutable Phase 3 Agentic Four corpora on S3")
    prep.add_argument("--benchmarks", nargs="+", choices=sorted(BENCHMARKS), default=list(BENCHMARKS))
    prep.add_argument("--force", action="store_true")
    prep.add_argument("--output-root", default=None, help="Override output root (local smoke testing only)")
    prep.add_argument("--smoke-limit", type=int, default=None, help="Limit tasks per benchmark (local smoke only)")

    run_p = sub.add_parser("run", help="Run one agentic benchmark on one Phase 3 model")
    run_p.add_argument("--benchmark", required=True, choices=sorted(BENCHMARKS))
    run_p.add_argument("--arm", required=True, choices=("base", "pooled", "deepswe"))
    run_p.add_argument("--size", default="1000")
    run_p.add_argument("--wait-prepare", default="phase3-agentic-prepare-v1")

    grade_p = sub.add_parser("grade-paperbench", help="Grade PaperBench Code-Dev submissions with Qwen 3.8 27B")
    grade_p.add_argument("--arm", required=True, choices=("base", "pooled", "deepswe"))
    grade_p.add_argument("--size", default="1000")
    grade_p.add_argument("--wait-run", default=None)

    prep_pro = sub.add_parser("prepare-pro-repaired", help="Build repaired 642-task SWE-bench Pro V2 corpus")
    prep_pro.add_argument("--force", action="store_true")
    prep_pro.add_argument("--output-path", default=None)
    prep_pro.add_argument("--smoke-limit", type=int, default=None)

    rep_pro = sub.add_parser("repair-pro", help="Rerun the 77 repaired SWE-bench Pro V2 tasks and seal")
    rep_pro.add_argument("--arm", required=True, choices=("base", "pooled", "deepswe"))
    rep_pro.add_argument("--size", default="1000")
    rep_pro.add_argument("--wait-prepare", default="phase3-agentic-prepare-pro-repaired-v1")
    rep_pro.add_argument("--wait-primary", default=None)

    score_p = sub.add_parser("score", help="Compute summary.json and #10197 seal.json from FineStore")
    score_p.add_argument("--benchmark", required=True, choices=sorted(BENCHMARKS))
    score_p.add_argument("--arm", required=True, choices=("base", "pooled", "deepswe"))
    score_p.add_argument("--size", default="1000")

    args = parser.parse_args()
    if args.cmd == "prepare":
        prepare_corpora(args.benchmarks, force=args.force, output_root=args.output_root, smoke_limit=args.smoke_limit)
    elif args.cmd == "run":
        run_benchmark(args.benchmark, args.arm, args.size, wait_prepare=args.wait_prepare)
    elif args.cmd == "grade-paperbench":
        grade_paperbench(args.arm, args.size, wait_run=args.wait_run)
    elif args.cmd == "prepare-pro-repaired":
        prepare_swebench_pro_repaired(force=args.force, output_path=args.output_path, smoke_limit=args.smoke_limit)
    elif args.cmd == "repair-pro":
        repair_swebench_pro(args.arm, args.size, wait_prepare=args.wait_prepare, wait_primary=args.wait_primary)
    elif args.cmd == "score":
        summary = score_and_seal(args.benchmark, args.arm, args.size)
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
