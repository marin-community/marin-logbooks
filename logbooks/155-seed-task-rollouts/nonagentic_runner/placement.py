"""Plan the non-agentic shard dispatch: region placement, slot queues and per-teacher run configs.

The non-agentic half of the seed-task rollout program runs every (task, teacher) pair that has no
environment, in the region where that teacher has serving replicas. Each teacher's shards go to its
home region and to west-01a in proportion to its node share (the teacher-fleet rebalance), and each
replica is represented by one slot: a slot is one long-lived Iris job that works through its own
queue of shards, resolving the endpoint in-cluster for every shard.

Run from the marin checkout that carries the shard driver:

    uv run python <this file> --out-root s3://.../nonagentic

It writes the slot queues, the teacher run configs and a local plan summary. Nothing is submitted.
"""

import argparse
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from marin.rollouts.evaluation import EvaluationRunConfig

POOL_ROOT = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222"
SHARDS = f"{POOL_ROOT}/mode_audit/shards.mode.cordon.parquet"
GRADED_POOL = f"{POOL_ROOT}/seed_tasks.filtered.mode.graded.parquet"
GRADED_POOL_REVISION = "c9360f042093d982b6b8c21dfce088a2109884ebf5a57e485e0372757e568def"
JUDGE_MODEL = "zai-org/GLM-5.3-Flash"
TEACHER_ROOT = Path(
    "/Users/benfeuer/Documents/marin-logbooks-nonagentic/logbooks/155-seed-task-rollouts/repro/calibration/teachers"
)
LANE_DIR = Path("/Users/benfeuer/Documents/experiments/active/seed-rollouts/nonagentic-runner")

# The 16 live text-only chat sources after mode-audit + image_input_cordon.
# Held/cordoned sources and the 72+13 old broken started shards of changed sources are excluded.
LIVE_CHAT_SOURCES: frozenset[str] = frozenset({
    "nvidia/Nemotron-RL-Instruction-Following-Structured-Outputs-v2",
    "Nemotron:Nemotron-Cascade-2-RL-data/IF-RL",
    "ricdomolm/caselawqa-8k",
    "wanglab/bioreason-pro-rl-reasoning-data",
    "nvidia/Nemotron-Math-Proofs-v3-RL",
    "EnvCommons/BioActive",
    "EnvCommons/ADME",
    "ByteDance-Seed/DiscoX (fuzzed)",
    "OpenStellarTeam/Chinese-SimpleQA (fuzzed)",
    "abachaa/MEDEC (fuzzed)",
    "cyberagent/AdTEC (fuzzed)",
    "facebook/AdvancedIF (fuzzed)",
    "Ricardo Stage 3",
    "OpenMed/Medical-Reasoning-SFT-Qwen3-Next-80B",
    "nvidia/Nemotron-SFT-Finance-Document-Grounded-Reasoning-v1",
    "nvidia/When2Call",
})
GREEN_NOGRADER_SOURCES: frozenset[str] = frozenset({
    "Ricardo Stage 3",
    "OpenMed/Medical-Reasoning-SFT-Qwen3-Next-80B",
    "nvidia/Nemotron-SFT-Finance-Document-Grounded-Reasoning-v1",
    "nvidia/When2Call",
})

RNO2A = "cw-rno2a"
EAST_02A = "cw-us-east-02a"
WEST_01A = "cw-us-west-01a"
REGION_TAG = {RNO2A: "rno2a", EAST_02A: "02a", WEST_01A: "west"}

CONCURRENCY = 16
# Hy4's KV pool is the smallest in the fleet (0.11M tokens) and its mean completion is 5,048 tokens, so
# at 16 in flight its generations overrun the serving gateway's 180 s forwarding budget and come back as
# 504s. Four in flight keeps a request near 40-60 s on one engine.
CONCURRENCY_BY_TEACHER = {
    # Hy4 is KV-bound, so few requests per replica; it gets its capacity from ten replicas.
    "hy4-nvfp4-h100": 4,
    "inkling-2-small-h100": 48,
}
# Every teacher gets the same 32,768-token output cap. A stop on the length limit scores as a failure,
# so a truncated reply is wasted work; teachers with a 131k window used to run at context//8 = 16,384.
OUTPUT_CAP_CONTEXT = 131_072
# The program's per-rollout deadline: 3600 s, which the plan fixes so long reasoning replies finish.
TURN_DEADLINE = 3600.0
ATTEMPT_DEADLINE = TURN_DEADLINE + 600.0
MAX_TOKENS_CAP = 32768

DEEPSEEK = "deepseek-v4.1-flash-1214"
ERGO = "amazon-ergo-1.0"
MISTRAL = "mistral-5-flash-preview"
KIMI = "kimi-k3.1-pro-reap50-h100"
MUSE = "muse-spark-open-816b-a42b-nvfp4-h100"
INKLING = "inkling-2-small-h100"
GLM = "glm-5.3-awq-int4"
HY4 = "hy4-nvfp4-h100"

# (teacher, region, endpoint, replica count). A count above one names replicas behind one brokered
# endpoint; every replica gets its own slot so each one carries its calibrated concurrency.
SLOT_SPECS: tuple[tuple[str, str, str, int], ...] = (
    (DEEPSEEK, RNO2A, "/serve/teacher-deepseek", 2),
    (ERGO, RNO2A, "/serve/teacher-ergo", 1),
    (MISTRAL, RNO2A, "/serve/teacher-mistral", 2),
    (MUSE, EAST_02A, "/serve/teacher-muse", 1),
    (INKLING, EAST_02A, "/serve/teacher-inkling", 1),
    (GLM, WEST_01A, "/serve/teacher-glm", 10),
    (HY4, WEST_01A, "/serve/teacher-hy4", 10),
    (INKLING, WEST_01A, "/serve/teacher-inkling-west", 4),
    (MISTRAL, WEST_01A, "/serve/teacher-mistral-west", 2),
    (DEEPSEEK, WEST_01A, "/serve/teacher-deepseek-west", 1),
    (MUSE, WEST_01A, "/serve/teacher-muse-w1", 1),
    (MUSE, WEST_01A, "/serve/teacher-muse-w2", 1),
    (MUSE, WEST_01A, "/serve/teacher-muse-w3", 1),
    (ERGO, WEST_01A, "/serve/teacher-ergo-w1", 1),
    (ERGO, WEST_01A, "/serve/teacher-ergo-w2", 1),
    (ERGO, WEST_01A, "/serve/teacher-ergo-w3", 1),
)

# Pulled from #155 on the coordinator's 18:45 ruling: Kimi's unfinished chat shards move to the other
# seven teachers and its endpoint pair is cancelled. Finished Kimi rows stay where they are.
PULLED_TEACHER = KIMI
_TEACHER_FIELDS = (
    "teacher",
    "teacher_display",
    "teacher_slug",
    "teacher_repo",
    "teacher_revision",
    "teacher_license",
    "teacher_config",
    "teacher_config_revision",
    "teacher_max_context",
    "region",
    "execution_region",
)

# Home:west node shares from the teacher-fleet rebalance (STATUS.md, 21:30 ruling).
HOME_SHARES: dict[str, tuple[str, int, int]] = {
    INKLING: (EAST_02A, 1, 4),
    MUSE: (EAST_02A, 2, 6),
    ERGO: (RNO2A, 2, 6),
    DEEPSEEK: (RNO2A, 2, 1),
    MISTRAL: (RNO2A, 2, 2),
    GLM: (WEST_01A, 0, 1),
    HY4: (WEST_01A, 0, 1),
}


@dataclass(frozen=True)
class Slot:
    """One serving replica's share of a teacher's shards, worked by one Iris job."""

    name: str
    teacher: str
    region: str
    endpoint: str


def build_slots() -> tuple[Slot, ...]:
    """Name each slot for its teacher, its region and its replica index within that region."""
    slots = []
    seen: dict[tuple[str, str], int] = defaultdict(int)
    for teacher, region, endpoint, count in SLOT_SPECS:
        for _ in range(count):
            seen[(teacher, region)] += 1
            slots.append(Slot(f"{teacher}-{REGION_TAG[region]}{seen[(teacher, region)]}", teacher, region, endpoint))
    return tuple(slots)


SLOTS = build_slots()
if names := [slot.name for slot in SLOTS]:
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate slot names: {sorted({name for name in names if names.count(name) > 1})}")


def _sha256(path: str) -> str:
    with StoragePath(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def teacher_identity(teacher: str) -> dict:
    """The teacher's serving identity and generation settings, from the calibration JSONs."""
    return json.loads((TEACHER_ROOT / f"{teacher}.json").read_text())


def run_config(teacher: dict) -> dict:
    """The non-agentic shard run config: chat only, no sandbox, maximum reasoning effort, 3600 s, GLM-5.3-Flash judge."""
    context = teacher["context_window"]
    return {
        "model": {
            "name": teacher["served_model"],
            "revision": teacher["revision"],
            "tokenizer": teacher["repo"],
            "tokenizer_revision": teacher["revision"],
            "context_window": context,
            "serving": {"max_model_len": str(context)},
            # Kimi's tokenizer ships custom code; the driver loads it when the identity asks.
            "trust_remote_code": bool(teacher.get("trust_remote_code", False)),
        },
        "judge": {
            "deployment": "together",
            "models": {JUDGE_MODEL: JUDGE_MODEL},
            "default_model": JUDGE_MODEL,
        },
        "max_tokens": MAX_TOKENS_CAP,
        "generation_extra_body": dict(teacher["extra_gen_kwargs"]),
        "chat_template_kwargs": dict(teacher["chat_template_kwargs"]),
        "thinking_off_template_kwargs": dict(teacher["thinking_off_template_kwargs"]),
        "agent_extra_body": dict(teacher["agent_extra_body"]),
        "pi_thinking_format": teacher["thinking_format"],
        "terminus_interleaved_thinking": bool(teacher["interleaved_thinking"]),
        "concurrency": CONCURRENCY_BY_TEACHER.get(teacher["label"], CONCURRENCY),
        "limits": {
            "max_turns": None,
            "max_total_tokens": None,
            "model_turn_timeout": TURN_DEADLINE,
            "tool_turn_timeout": None,
            "total_turn_timeout": TURN_DEADLINE,
            "attempt_timeout": ATTEMPT_DEADLINE,
            "verifier_timeout": None,
            "cleanup_timeout": 60,
        },
        "deployment": {"order": [], "options": {}},
        "task_machine": None,
    }


def _completed_shards(teacher: str) -> set[str]:
    """Shard ids the ledger records as complete for one teacher, so a pulled teacher's rows are kept."""
    ledger = LANE_DIR / "ledger.parquet"
    if not ledger.exists():
        return set()
    table = pq.read_table(ledger, columns=["shard_id", "teacher", "state"])
    return {row["shard_id"] for row in table.to_pylist() if row["teacher"] == teacher and row["state"] == "complete"}


def _reassign_pulled_teacher(rows: list[dict]) -> list[dict]:
    """Move a pulled teacher's unfinished shards onto the remaining teachers, balancing task counts.

    A moved shard takes the target teacher's identity and region, and a ``-kimi`` suffix on its shard id so
    its rollout parquet cannot collide with the pulled teacher's partial one.
    """
    done = _completed_shards(PULLED_TEACHER)
    templates: dict[str, dict] = {}
    for row in rows:
        if row["teacher"] != PULLED_TEACHER and row["teacher"] not in templates:
            templates[row["teacher"]] = row
    targets = sorted(templates)
    load = {target: 0 for target in targets}
    moved_rows: list[dict] = []
    for row in rows:
        if row["teacher"] != PULLED_TEACHER:
            moved_rows.append(row)
            continue
        if row["shard_id"] in done:
            continue
        target = min(targets, key=lambda name: (load[name], name))
        load[target] += int(row["n_tasks"])
        template = templates[target]
        moved = dict(row)
        for field in _TEACHER_FIELDS:
            moved[field] = template[field]
        moved["shard_id"] = (
            row["shard_id"].replace(f"__{row['teacher_slug']}__", f"__{template['teacher_slug']}__") + "-kimi"
        )
        moved_rows.append(moved)
    return moved_rows


def write_chat_graded_manifest(dest_path: str) -> tuple[list[dict], str]:
    """Derive the live text-only chat manifest from the cordon manifest, repointed to the graded pool."""
    import io
    import pyarrow as pa

    with StoragePath(SHARDS).open("rb") as stream:
        table = pq.read_table(stream)
    schema = table.schema
    rows = [
        {**row, "pool": GRADED_POOL, "pool_revision": GRADED_POOL_REVISION}
        for row in table.to_pylist()
        if not row["agentic"]
        and row["runner"] == "shard"
        and row["harness"] == "chat"
        and row["source"] in LIVE_CHAT_SOURCES
        # Exclude the 13 old mixed Ricardo Stage 3 shards from the pre-mode-audit v3 pool.
        and not (row["source"] == "Ricardo Stage 3" and "seed_tasks.filtered.v3.parquet" in row["pool"])
    ]
    rows = _reassign_pulled_teacher(rows)
    # Order pass 1 with small graded shards (<= 64 tasks) first so every teacher's home slot lands
    # graded rows quickly for early verification, then preserve pass/queue_position order.
    rows.sort(
        key=lambda row: (
            row["pass"],
            0 if (row["pass"] == 1 and row["n_tasks"] <= 64 and row["source"] not in GREEN_NOGRADER_SOURCES) else 1,
            row["n_tasks"] if (row["pass"] == 1 and row["n_tasks"] <= 64 and row["source"] not in GREEN_NOGRADER_SOURCES) else 0,
            row["queue_position"],
            row["shard_id"],
        )
    )
    out_table = pa.Table.from_pylist(rows, schema=schema)
    buf = io.BytesIO()
    pq.write_table(out_table, buf)
    payload = buf.getvalue()
    StoragePath(dest_path).write_bytes(payload)
    return rows, hashlib.sha256(payload).hexdigest()


def split_regions(shards: list[dict], teacher: str) -> dict[str, list[dict]]:
    """Split one teacher's ordered shards by node share, evenly across every prefix of the order."""
    home_region, home_nodes, west_nodes = HOME_SHARES[teacher]
    total_weight = home_nodes + west_nodes
    split: dict[str, list[dict]] = defaultdict(list)
    for position, shard in enumerate(shards):
        home_before = position * home_nodes // total_weight
        home_after = (position + 1) * home_nodes // total_weight
        split[home_region if home_after > home_before else WEST_01A].append(shard)
    return split


def assign_queues(split: dict[str, dict[str, list[dict]]]) -> dict[str, list[dict]]:
    """Deal each teacher's regional shards to its slots, keeping the global order and balancing task counts."""
    slots_by_teacher_region: dict[tuple[str, str], list[Slot]] = defaultdict(list)
    for slot in SLOTS:
        slots_by_teacher_region[(slot.teacher, slot.region)].append(slot)
    queues: dict[str, list[dict]] = {slot.name: [] for slot in SLOTS}
    loads: dict[str, int] = {slot.name: 0 for slot in SLOTS}
    for teacher, regions in split.items():
        for region, shards in regions.items():
            candidates = slots_by_teacher_region[(teacher, region)]
            if not candidates:
                raise ValueError(f"{teacher} has {len(shards)} shards in {region} but no slot there")
            for shard in shards:
                slot = min(candidates, key=lambda candidate: (loads[candidate.name], candidate.name))
                queues[slot.name].append(shard)
                loads[slot.name] += shard["n_tasks"]
    return queues


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", default=f"{POOL_ROOT}/nonagentic_chat", help="Root for queues, configs and outputs.")
    parser.add_argument("--plan", default=str(LANE_DIR / "placement.json"), help="Local plan summary to write.")
    arguments = parser.parse_args()
    configure_coreweave_s3()
    root = StoragePath(arguments.out_root)

    derived_manifest = f"{arguments.out_root}/shards.chat.graded.parquet"
    shards, manifest_sha256 = write_chat_graded_manifest(derived_manifest)
    by_teacher: dict[str, list[dict]] = defaultdict(list)
    for shard in shards:
        by_teacher[shard["teacher"]].append(shard)
    if set(by_teacher) != set(HOME_SHARES):
        raise ValueError(f"the manifest's teachers {sorted(by_teacher)} are not the fleet's {sorted(HOME_SHARES)}")

    config_names: dict[str, str] = {}
    for teacher in sorted(by_teacher):
        config = run_config(teacher_identity(teacher))
        EvaluationRunConfig.model_validate(config)
        path = str(root / "configs" / f"{teacher}.json")
        StoragePath(path).write_text(json.dumps(config, indent=1) + "\n")
        config_names[teacher] = path

    split = {teacher: split_regions(rows, teacher) for teacher, rows in by_teacher.items()}
    queues = assign_queues(split)

    summary = {
        "out_root": arguments.out_root,
        "source_manifest": SHARDS,
        "manifest": derived_manifest,
        "manifest_sha256": manifest_sha256,
        "graded_pool": GRADED_POOL,
        "graded_pool_revision": GRADED_POOL_REVISION,
        "manifest_shards": len(shards),
        "manifest_tasks": sum(shard["n_tasks"] for shard in shards),
        "slots": [],
    }
    for slot in SLOTS:
        queue = queues[slot.name]
        if not queue:
            raise ValueError(f"slot {slot.name} received no shards")
        document = {
            "slot": slot.name,
            "teacher": slot.teacher,
            "region": slot.region,
            "endpoint": slot.endpoint,
            "config": config_names[slot.teacher],
            "shards": [
                {"shard_id": shard["shard_id"], "pass": shard["pass"], "n_tasks": shard["n_tasks"]}
                for shard in queue
            ],
        }
        StoragePath(root / "queues" / f"{slot.name}.json").write_text(json.dumps(document, indent=1) + "\n")
        summary["slots"].append(
            {
                "slot": slot.name,
                "teacher": slot.teacher,
                "region": slot.region,
                "endpoint": slot.endpoint,
                "shards": len(queue),
                "tasks": sum(shard["n_tasks"] for shard in queue),
                "first_pass": queue[0]["pass"],
                "last_pass": queue[-1]["pass"],
            }
        )
    Path(arguments.plan).write_text(json.dumps(summary, indent=1) + "\n")

    by_region: dict[str, dict[str, int]] = defaultdict(lambda: {"slots": 0, "shards": 0, "tasks": 0})
    for entry in summary["slots"]:
        bucket = by_region[entry["region"]]
        bucket["slots"] += 1
        bucket["shards"] += entry["shards"]
        bucket["tasks"] += entry["tasks"]
    print(json.dumps({"regions": by_region, "slots": len(summary["slots"]),
                      "shards": summary["manifest_shards"], "tasks": summary["manifest_tasks"]}, indent=1))


if __name__ == "__main__":
    main()
