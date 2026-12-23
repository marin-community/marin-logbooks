"""Build and run a seed-task calibration shard for each teacher.

The seed-task rollout plan gives each teacher a 500-task mixed sample from its own assignment and
measures batched throughput, mean rollout length and failure rate before replica counts are set.
This script samples that mix from a seed-task pool, writes each teacher's sample as a small
self-contained pool plus one shard manifest row, and optionally runs it through the shard driver
against the teacher's served endpoint.

Run it in-region as an Iris CPU job so the pool read stays next to its bucket. A run reads the
endpoint from the job's EVALUATION_SOLVER_ENDPOINT and EVALUATION_SOLVER_API_KEY secrets.

    python calibrate.py --pool s3://.../seed_tasks.parquet --pool-revision <sha256> \
        --teacher-json deepseek.json --per-teacher 500 --out-root s3://.../calibration

`teacher.json` names the teacher and how its assignment is sampled:

    {"label": "deepseek-v4.1-flash-1214", "repo": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
     "revision": "<commit>", "license": "mit", "context_window": 262144, "agentic": true,
     "region": "rno2a", "nodes_per_replica": 1, "sandbox_org": "data",
     "run_config": "deepseek-run.json"}

The sample pool carries `POOL_TASK_KEY` so the sample does not depend on the production pool build:
the key is the task id when the pool holds it once, and the task id plus the row's content hash when
the pool repeats it. Production shards use the manifest's own keys.
"""

import argparse
import asyncio
import json
import logging
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.evaluation.corpus import parquet_rows
from taskcompendium.identity import canonical_sha256

from levanter.compat.hf_checkpoints import load_tokenizer
from rolloutengine.chat import ChatModel
from rolloutengine.completion import CompletionModel

from marin.evaluation.task_worker import execution_config, model_client
from marin.rollouts import shards
from marin.rollouts.evaluation import EvaluationRunConfig, ModelIdentity
from rolloutengine.agents.pi.agent import PiOptions, PiThinkingFormat, pi_harness
from rolloutengine.agents.pi.install import PiInstall
from rolloutengine.models import RolloutLimits
from shellbox.deployment import ShellboxConfig
from shellbox.machine import Backend, NetworkPolicy
from shellbox.requirements import MachineRuntimeSpec

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("seed-rollout-calibration")

SEED = 20261222
# The pinned Pi bundle the harness installs into task images that ship none.
PI_INSTALL = PiInstall(
    node_url="https://nodejs.org/dist/v22.24.0/node-v22.24.0-linux-x64.tar.xz",
    node_sha256="d97f6cf3dcda8aac8401ffc168b0e6b6debb387a10816752e40e4bc88de33fa2",
    package="@earendil-works/pi-coding-agent@0.87.0",
    version="0.87.0",
)
SHARD_MANIFEST = "{label}-manifest.parquet"
SAMPLE_POOL = "{label}-pool.parquet"
ROLLOUTS = "{label}.parquet"
REPORT = "{label}-report.json"
# Two characters per token is a conservative fit check for a calibration sample; the pool-filter lane
# owns the real eligibility rule for production shards.
CHARS_PER_TOKEN = 2


def key_of(task_id: str, row: dict[str, Any], repeated: bool) -> str:
    """The sample pool's unique key: the task id when it is unique, else the id and the row's content."""
    return f"{task_id}#{canonical_sha256(row)[:16]}" if repeated else task_id


def read_pool(pool: str) -> tuple[list[dict[str, Any]], Counter]:
    """Read every pool row and count the task ids, so a repeated id gets a content key."""
    rows = list(parquet_rows(StoragePath(pool)))
    return rows, Counter(row["TASK_ID"] for row in rows)


def runnable_environment(environment: str | None) -> bool:
    """Whether an environment declares an image or a Dockerfile the shard driver can run."""
    text = (environment or "").strip()
    if not text:
        return False
    if not text.startswith("{"):
        return True
    return json.loads(text).get("type") in ("image", "dockerfile")


def inline_environment_files(files: str | None) -> bool:
    """Whether the setup files are all inline content; external HF trees and tarballs need a resolver."""
    text = (files or "").strip()
    if not text:
        return True
    if not text.startswith("{"):
        return False
    parsed = json.loads(text)
    return isinstance(parsed, dict) and all(isinstance(value, str) for value in parsed.values())


def eligible(row: dict[str, Any], teacher: dict[str, Any]) -> bool:
    """Whether this teacher's assignment can hold the row."""
    agentic = bool(row["ENVIRONMENT"])
    if agentic and not teacher["agentic"]:
        return False
    if agentic and (
        row["HARNESS"] != "pi"
        or not runnable_environment(row["ENVIRONMENT"])
        or not inline_environment_files(row["ENVIRONMENT_FILES"])
    ):
        # Main's TaskSpec path runs pi, and a task needs an image or Dockerfile with inline setup
        # files; opencode rows need the Harbor-package path, a source with no environment needs a
        # special runner, and external setup trees need a resolver the driver does not have yet.
        return False
    return len(row["TASK"] or "") <= teacher["context_window"] * CHARS_PER_TOKEN


def _round_robin(by_source: dict[str, list[dict[str, Any]]], wanted: int) -> list[dict[str, Any]]:
    """Take one row per source in turn, so the sample spans sources instead of one large one."""
    picked: list[dict[str, Any]] = []
    sources = sorted(by_source)
    while wanted > 0 and sources:
        for source in list(sources):
            if wanted == 0:
                break
            if by_source[source]:
                picked.append(by_source[source].pop())
                wanted -= 1
            else:
                sources.remove(source)
    return picked


def stratified_sample(
    rows: list[dict[str, Any]], counts: Counter, teacher: dict[str, Any], count: int
) -> list[dict[str, Any]]:
    """Draw a mixed sample evenly across sources, keeping the teacher's agentic share of its assignment."""
    agentic_rows = [row for row in rows if row["ENVIRONMENT"]]
    plain_rows = [row for row in rows if not row["ENVIRONMENT"]]
    agentic_share = count // 2 if teacher["agentic"] and agentic_rows else 0
    picked: list[dict[str, Any]] = []
    for bucket, wanted in ((agentic_rows, agentic_share), (plain_rows, count - agentic_share)):
        by_source: dict[str, list[dict[str, Any]]] = {}
        for row in bucket:
            if eligible(row, teacher):
                by_source.setdefault(row["SOURCE"], []).append(row)
        for source_rows in by_source.values():
            random.Random(f"{SEED}:{teacher['label']}:{source_rows[0]['SOURCE']}").shuffle(source_rows)
        picked.extend(_round_robin(by_source, wanted))
    if len(picked) < count:
        raise ValueError(f"{teacher['label']} has {len(picked)} eligible tasks for a {count}-task sample")
    unique = [row for row in picked if counts[row["TASK_ID"]] == 1]
    logger.info("%s sample: %d tasks, %d with a repeated pool task id", teacher["label"], len(picked), len(picked) - len(unique))
    return picked


def write_sample_pool(path: str, rows: list[dict[str, Any]], counts: Counter) -> None:
    """Write the teacher's sample rows with their unique keys as a small pool the driver can read."""
    table = pa.Table.from_pylist(
        [{**row, "POOL_TASK_KEY": key_of(row["TASK_ID"], row, counts[row["TASK_ID"]] > 1)} for row in rows]
    )
    StoragePath(path).parent.mkdirs()
    with StoragePath(path).open("wb") as stream:
        pq.write_table(table, stream)


def shard_row(
    teacher: dict[str, Any], sample_pool: str, rows: list[dict[str, Any]], counts: Counter, *, agentic: bool
) -> shards.ShardRow:
    keys = [key_of(row["TASK_ID"], row, counts[row["TASK_ID"]] > 1) for row in rows]
    return shards.ShardRow(
        shard_id=f"calibration-{teacher['label']}-{'agentic' if agentic else 'plain'}",
        source=f"calibration/{'agentic' if agentic else 'nonagentic'}",
        teacher=teacher["label"],
        teacher_repo=teacher["repo"],
        teacher_revision=teacher["revision"],
        teacher_license=teacher["license"],
        region=teacher["region"],
        agentic=agentic,
        harness="pi" if agentic else "chat",
        task_ids=tuple(row["TASK_ID"] for row in rows),
        task_keys=tuple(keys),
        sandbox_org=teacher.get("sandbox_org"),
        pool=sample_pool,
        pool_revision=_sha256(sample_pool),
    )


def _sha256(path: str) -> str:
    import hashlib

    with StoragePath(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_manifest(path: str, row: shards.ShardRow) -> None:
    StoragePath(path).parent.mkdirs()
    with StoragePath(path).open("wb") as stream:
        pq.write_table(pa.Table.from_pylist([row.model_dump(mode="json")]), stream)


def run_config(teacher: dict[str, Any], concurrency: int, agentic: bool) -> EvaluationRunConfig:
    """The calibration run's identity and limits, from the teacher's serving settings."""
    limit = 900.0
    return EvaluationRunConfig(
        model=ModelIdentity(
            name=teacher["served_model"],
            revision=teacher["revision"],
            tokenizer=teacher["repo"],
            tokenizer_revision=teacher["revision"],
            context_window=teacher["context_window"],
            serving={"max_model_len": str(teacher["context_window"])},
        ),
        max_tokens=min(32768, max(1024, teacher["context_window"] // 8)),
        generation_extra_body=dict(teacher["extra_gen_kwargs"]),
        chat_template_kwargs=dict(teacher["chat_template_kwargs"]),
        thinking_off_template_kwargs=dict(teacher["thinking_off_template_kwargs"]),
        agent_extra_body=dict(teacher["agent_extra_body"]),
        pi_thinking_format=PiThinkingFormat(teacher["thinking_format"]),
        terminus_interleaved_thinking=bool(teacher["interleaved_thinking"]),
        concurrency=concurrency,
        limits=RolloutLimits(
            max_turns=None,
            max_total_tokens=None,
            model_turn_timeout=7200,
            tool_turn_timeout=None,
            total_turn_timeout=limit,
            attempt_timeout=limit + 600,
            verifier_timeout=None,
            cleanup_timeout=60,
        ),
        deployment=(
            ShellboxConfig(
                order=(Backend.DAYTONA,),
                options={Backend.DAYTONA: {"api_key_env": "DAYTONA_DATA_API_KEY"}},
            )
            if agentic
            else ShellboxConfig(order=())
        ),
        task_machine=(
            MachineRuntimeSpec(
                network=NetworkPolicy.DENY,
                cpus=4,
                memory_mb=8192,
                # Daytona rejects a sandbox disk request above 10 GB.
                storage_mb=10240,
                gpus=0,
                startup_timeout=900,
                cleanup_timeout=60,
            )
            if agentic
            else None
        ),
    )


def resolve_endpoint(name: str, wait: float) -> tuple[str, str]:
    """The OpenAI base URL of a registered Iris endpoint, waiting up to ``wait`` seconds for it."""
    from iris.client.client import iris_ctx

    client = iris_ctx().client
    deadline = time.monotonic() + wait
    while not (instances := client.list_endpoint_instances(name)):
        if time.monotonic() > deadline:
            raise TimeoutError(f"Endpoint {name} did not register within {wait:.0f} seconds")
        time.sleep(30)
    return instances[0].address.rstrip("/") + "/v1", "unused"


def run_part(teacher: dict[str, Any], row: shards.ShardRow, out_root: StoragePath, concurrency: int) -> dict[str, Any]:
    """Run one sample part through the shard driver and report throughput and rollout measurements."""
    endpoint, api_key = resolve_endpoint(teacher["endpoint"], teacher.get("wait_seconds", 3600))
    logger.info(
        "%s: serving %s at %s with concurrency %d", row.shard_id, teacher["served_model"], teacher["endpoint"], concurrency
    )
    rollout_parquet = str(out_root / "rollouts" / ROLLOUTS.format(label=row.shard_id))
    config = execution_config(run_config(teacher, concurrency, row.agentic))
    tokenizer = load_tokenizer(
        config.model.tokenizer,
        revision=config.model.tokenizer_revision,
        trust_remote_code=bool(teacher.get("trust_remote_code", False)),
    )

    async def run() -> None:
        deployment = config.deployment.context(cleanup_timeout=config.limits.cleanup_timeout)
        async with model_client(endpoint, api_key, config.limits.model_turn_timeout) as client, deployment as machines:
            await shards.run_shard(
                row,
                corpus_root=str(out_root / "corpora"),
                archive_root=str(out_root / "archives"),
                rollout_parquet=rollout_parquet,
                config=config,
                model=ChatModel(client, config.model.name, max_tokens=None),
                machines=machines,
                harnesses=harnesses(config, client),
                completion_model=CompletionModel(client, config.model.name),
                tokenizer=tokenizer,
            )

    started = time.monotonic()
    asyncio.run(run())
    wall = time.monotonic() - started
    stored = list(parquet_rows(StoragePath(rollout_parquet)))
    summary = shards.rollout_summary(stored)
    tokens = sum((row["prompt_tokens"] or 0) + (row["completion_tokens"] or 0) for row in stored)
    nodes = teacher["nodes_per_replica"]
    return {
        "shard": row.shard_id,
        "agentic": row.agentic,
        "tasks": len(row.task_keys),
        "written": len(stored),
        "wall_seconds": wall,
        "total_tokens": tokens,
        "tokens_per_second": tokens / wall if wall else None,
        "tokens_per_second_per_node": tokens / (wall * nodes) if wall and nodes else None,
        **{name: getattr(summary, name) for name in summary.__dataclass_fields__},
    }


def harnesses(config: EvaluationRunConfig, client) -> dict:
    """The shard's harnesses, with Pi installed from the pinned bundle into an image that ships none."""
    from rolloutengine.agents.model_relay import VllmTokenizer

    tokenizer = VllmTokenizer(client, config.model.name)
    assert config.pi_thinking_format is not None
    options = PiOptions(
        model=config.model.name,
        thinking_format=config.pi_thinking_format,
        max_input_tokens=config.model.context_window,
        max_output_tokens=config.max_tokens,
        install=PI_INSTALL if config.task_machine is not None else None,
    )
    return {"pi": lambda agent, budget: pi_harness(options, tokenizer)}


def parts_of(teacher: dict[str, Any], sample: list[dict[str, Any]]) -> list[tuple[bool, list[dict[str, Any]]]]:
    """Split a mixed sample into its one-harness parts."""
    agentic = [row for row in sample if row["ENVIRONMENT"]]
    plain = [row for row in sample if not row["ENVIRONMENT"]]
    return [(is_agentic, part) for is_agentic, part in ((True, agentic), (False, plain)) if part]


def selected(parts: str, agentic: bool) -> bool:
    return parts == "both" or (parts == "agentic") == agentic


def run_parts(teacher: dict[str, Any], out_root: StoragePath, arguments: argparse.Namespace, reports: list) -> None:
    for agentic in (True, False):
        if not selected(arguments.parts, agentic):
            continue
        shard_id = f"calibration-{teacher['label']}-{'agentic' if agentic else 'plain'}"
        manifest = out_root / SHARD_MANIFEST.format(label=shard_id)
        if not manifest.exists():
            logger.info("No manifest at %s; sample first", manifest)
            continue
        row = shards.read_shard_manifest(str(manifest))[0]
        if arguments.tasks:
            row = row.model_copy(
                update={"task_ids": row.task_ids[: arguments.tasks], "task_keys": row.task_keys[: arguments.tasks]}
            )
        report = {"teacher": teacher["label"], **run_part(teacher, row, out_root, arguments.concurrency)}
        (out_root / REPORT.format(label=shard_id)).write_text(json.dumps(report, indent=2))
        reports.append(report)
        print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", help="Seed-task pool parquet; sample only when this is set.")
    parser.add_argument(
        "--teacher-json", required=True, action="append", type=Path, help="Teacher identity and sampling settings."
    )
    parser.add_argument("--per-teacher", type=int, default=500, help="Tasks in each teacher's mixed sample.")
    parser.add_argument("--out-root", required=True, help="Root for sample pools, manifests, archives and reports.")
    parser.add_argument("--run", action="store_true", help="Run each sample part against its Iris endpoint.")
    parser.add_argument("--concurrency", type=int, default=16, help="In-flight requests per replica.")
    parser.add_argument("--tasks", type=int, help="Run only the first N tasks of each part (a pilot).")
    parser.add_argument(
        "--parts", choices=("both", "agentic", "plain"), default="both", help="Which sample parts to write or run."
    )
    arguments = parser.parse_args()
    if not arguments.pool and not arguments.run:
        parser.error("--pool samples a new run; --run executes existing samples; nothing to do")
    configure_coreweave_s3()
    out_root = StoragePath(arguments.out_root)
    reports: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    counts: Counter = Counter()
    if arguments.pool:
        rows, counts = read_pool(arguments.pool)
    for teacher_path in arguments.teacher_json:
        teacher = json.loads(teacher_path.read_text())
        if arguments.pool:
            sample = stratified_sample(rows, counts, teacher, arguments.per_teacher)
            sample_pool = str(out_root / "pools" / SAMPLE_POOL.format(label=teacher["label"]))
            write_sample_pool(sample_pool, sample, counts)
            for agentic, part in parts_of(teacher, sample):
                if not selected(arguments.parts, agentic):
                    continue
                row = shard_row(teacher, sample_pool, part, counts, agentic=agentic)
                manifest = out_root / SHARD_MANIFEST.format(label=row.shard_id)
                write_manifest(str(manifest), row)
                logger.info("Wrote %s with %d tasks", manifest, len(row.task_keys))
        if arguments.run:
            run_parts(teacher, out_root, arguments, reports)
    if arguments.run:
        (out_root / "calibration_summary.json").write_text(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
