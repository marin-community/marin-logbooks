# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reconstruct every candidate pivot from the teacher traces inside NVIDIA's PivotRL releases.

Each release row is one pivot that NVIDIA's own student selected: a teacher trajectory's history
up to the start of an assistant turn, plus that turn's action. Rows of one trajectory are
prefixes of each other, so the longest rows hold the teacher trace up to its last selected
pivot. This script keeps the maximal rows of each trajectory (rows whose input is not a prefix of
another row's input) and emits one row per assistant turn in them, in the release's own JSONL
layout, so a new student's pass rates can decide which turns are pivots.

Turns after a trajectory's last selected pivot are not in the release and cannot be recovered.

Candidates whose teacher action cannot serve as a target are dropped and counted by reason
(:class:`Rejection`): empty Terminus-2 answers, empty assistant messages, and tool calls to an
unadvertised tool or with arguments that are not a JSON object. The same rules drop NVIDIA's own
selected pivots, counted under ``rejected_in_release``.

NVIDIA's student-dependent fields (``pass_rate*``, ``qwen_235b_info``, ``num_unique_actions``)
are dropped. ``pivot_reconstruction`` records provenance, whether NVIDIA selected the turn, and
NVIDIA's pass rate for selected turns. Every release row is checked against the candidates; the
outcome goes to ``stats.json`` beside the shards.

Run one source per Iris CPU job::

    python -m experiments.post_training.pivot_reconstruction.reconstruct_pivots \
        --source swe_pivot_v1 --output s3://bucket/prefix
"""

import argparse
import collections
import hashlib
import json
import logging
import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import msgspec
from huggingface_hub import hf_hub_download
from rigging.filesystem.storage_path import StoragePath, prefix_join
from zephyr.writers import write_jsonl_file

logger = logging.getLogger(__name__)

ROWS_PER_SHARD = 2_000
DROPPED_FIELDS = ("pass_rate", "pass_rate_total", "pass_rate_passed", "qwen_235b_info", "num_unique_actions")
ASSISTANT_ITEM_TYPES = frozenset({"reasoning", "function_call"})
ULTRA_REPO = "nvidia/Nemotron-RL-Ultra-Training-Blends"
ULTRA_REVISION = "482392c14c6418e26804ea2e5d10359df9877df4"
ULTRA_BLENDS = ("mopd.jsonl", "rlvr1.jsonl", "rlvr2.jsonl")
ULTRA_PIVOT_COMPONENTS = (
    "swe_pivot_len40k",
    "agent:swe_pivot_single_step_tool_use_with_argument_comparison_agent",
    "ultra_v3_agentic_rl_step73_swe_pivot_v1_len40k",
    "ultra_sft_step3200_swe_pivot_len40k",
    "ultra_sft_step3200_tau_pivot",
    "ultra_sft_step3200_toolcall_schema",
)

_decoder = msgspec.json.Decoder()
_encoder = msgspec.json.Encoder()


def _digest(value: Any) -> bytes:
    return hashlib.blake2b(json.dumps(value, sort_keys=True, ensure_ascii=False).encode(), digest_size=12).digest()


# ---------------------------------------------------------------------------------------------
# Trace layouts
# ---------------------------------------------------------------------------------------------


def _is_assistant_item(item: dict[str, Any]) -> bool:
    kind = item.get("type", "message")
    return kind in ASSISTANT_ITEM_TYPES or (kind == "message" and item.get("role") == "assistant")


def _message_text(content: Any) -> str | None:
    if content is None or isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content if part.get("type") in ("output_text", "input_text"))


def _action_item(action: dict[str, Any]) -> list[dict[str, Any]]:
    """A release ``expected_action`` as Responses items, so it can extend the history."""
    match action["type"]:
        case "function_call":
            return [{"type": "function_call", "name": action["name"], "arguments": action["arguments"]}]
        case "function_call_batch":
            return [{"type": "function_call", "name": c["name"], "arguments": c["arguments"]} for c in action["calls"]]
        case "message":
            return [{"type": "message", "role": "assistant", "content": action["content"]}]
        case unsupported:
            raise ValueError(f"unsupported expected_action type {unsupported!r}")


def _turn_action(turn: list[dict[str, Any]]) -> dict[str, Any] | None:
    """A turn's action as the release writes it: its tool calls, else its assistant text, else None.

    An assistant message with empty text is an action, as in the release; a reasoning-only turn is not.
    """
    calls = [item for item in turn if item.get("type") == "function_call"]
    if len(calls) == 1:
        return {"type": "function_call", "name": calls[0]["name"], "arguments": calls[0]["arguments"]}
    if calls:
        return {
            "type": "function_call_batch",
            "calls": [{"type": "function_call", "name": c["name"], "arguments": c["arguments"]} for c in calls],
        }
    messages = [_message_text(item.get("content")) for item in turn if item.get("type", "message") == "message"]
    if not messages:
        return None
    return {"type": "message", "content": "\n\n".join(text for text in messages if text)}


def _turn_ref_message(turn: list[dict[str, Any]]) -> dict[str, Any]:
    """A turn as the chat message the SWE release stores in ``ref_message``."""
    reasoning = [
        "\n".join(part["text"] for part in [*(item.get("summary") or ()), *(item.get("content") or ())])
        for item in turn
        if item.get("type") == "reasoning"
    ]
    texts = [_message_text(item.get("content")) for item in turn if item.get("type", "message") == "message"]
    calls = [item for item in turn if item.get("type") == "function_call"]
    return {
        "role": "assistant",
        "reasoning_content": "\n\n".join(reasoning) if reasoning else None,
        "content": "\n\n".join(t for t in texts if t) or None,
        "tool_calls": (
            [
                {
                    "id": call.get("call_id"),
                    "type": "function",
                    "function": {"name": call["name"], "arguments": call["arguments"]},
                }
                for call in calls
            ]
            or None
        ),
    }


@dataclass(frozen=True)
class Turn:
    """An assistant turn of a full history: where it starts and the action it takes.

    ``action`` is None for a turn with neither a tool call nor text. ``after_assistant`` marks a
    turn that directly follows another assistant turn; release pivots never start there.
    """

    start: int
    action: dict[str, Any] | None
    items: list[dict[str, Any]]
    after_assistant: bool = False


def _starts_turn(items: list[dict[str, Any]], index: int) -> bool:
    """A new step starts after a user or tool item, and at reasoning that follows a non-reasoning item."""
    if not _is_assistant_item(items[index]):
        return False
    if index == 0 or not _is_assistant_item(items[index - 1]):
        return True
    return items[index].get("type") == "reasoning" and items[index - 1].get("type") != "reasoning"


def responses_turns(items: list[dict[str, Any]]) -> list[Turn]:
    """Assistant steps, split as the release counts ``depth``."""
    starts = [index for index in range(len(items)) if _starts_turn(items, index)]
    turns = []
    for start in starts:
        end = start + 1
        while end < len(items) and _is_assistant_item(items[end]) and not _starts_turn(items, end):
            end += 1
        turn = items[start:end]
        after_assistant = start > 0 and _is_assistant_item(items[start - 1])
        turns.append(Turn(start, _turn_action(turn), turn, after_assistant))
    return turns


def chat_turns(messages: list[dict[str, Any]]) -> list[Turn]:
    """Terminus-2 turns: every assistant message, whose content is the expected answer."""
    return [
        Turn(index, {"expected_answer": message["content"]}, [message])
        for index, message in enumerate(messages)
        if message["role"] == "assistant"
    ]


def responses_position(prefix: list[dict[str, Any]]) -> dict[str, int]:
    """``turn``, ``step`` and ``depth`` of the turn that follows ``prefix``, as the release counts them."""
    users = 0
    steps_since_user = 0
    depth = 0
    for index, item in enumerate(prefix):
        if _starts_turn(prefix, index):
            depth += 1
            steps_since_user += 1
        if item.get("type", "message") == "message" and item.get("role") == "user":
            users += 1
            steps_since_user = 0
    return {"turn": users, "step": steps_since_user + 1, "depth": depth + 1}


# ---------------------------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Layout:
    """How one release stores its history, its action and its position fields."""

    name: str
    history: Callable[[dict[str, Any]], list[dict[str, Any]]]
    action_items: Callable[[dict[str, Any]], list[dict[str, Any]]]
    turns: Callable[[list[dict[str, Any]]], list[Turn]]
    action_key: Callable[[dict[str, Any]], Any]
    build: Callable[[dict[str, Any], list[dict[str, Any]], Turn, int], dict[str, Any]]


def _responses_build(row: dict[str, Any], history: list[dict[str, Any]], turn: Turn, index: int) -> dict[str, Any]:
    out = {key: value for key, value in row.items() if key not in DROPPED_FIELDS}
    out["responses_create_params"] = {**row["responses_create_params"], "input": history[: turn.start]}
    out["expected_action"] = turn.action
    position = responses_position(history[: turn.start])
    if "info" in row:
        out["info"] = position
    if "meta_info" in row:
        # The conversational release counts earlier steps: zero-based step and depth.
        out["meta_info"] = {
            "turn": position["turn"],
            "step": position["step"] - 1,
            "assistant_depth": position["depth"] - 1,
        }
    if "ref_message" in row:
        out["ref_message"] = _turn_ref_message(turn.items)
    if "uuid" in row:
        out["uuid"] = None
    return out


def _terminal_build(row: dict[str, Any], history: list[dict[str, Any]], turn: Turn, index: int) -> dict[str, Any]:
    out = {key: value for key, value in row.items() if key not in DROPPED_FIELDS}
    out["responses_create_params"] = {**row["responses_create_params"], "input": history[: turn.start]}
    out["expected_answer"] = turn.action["expected_answer"]
    out["metadata"] = {**row["metadata"], "pivot_agent_turn_index": index}
    out["uuid"] = None
    return out


RESPONSES = Layout(
    name="responses",
    history=lambda row: row["responses_create_params"]["input"],
    action_items=lambda row: _action_item(row["expected_action"]),
    turns=responses_turns,
    action_key=lambda row: row["expected_action"],
    build=_responses_build,
)

TERMINUS = Layout(
    name="terminus",
    history=lambda row: row["responses_create_params"]["input"],
    action_items=lambda row: [{"role": "assistant", "content": row["expected_answer"]}],
    turns=chat_turns,
    action_key=lambda row: {"expected_answer": row["expected_answer"]},
    build=_terminal_build,
)


@dataclass(frozen=True)
class Source:
    """A pinned release and how to group its rows into trajectories."""

    name: str
    repo: str
    revision: str
    files: tuple[str, ...]
    layout: Layout
    trajectory_key: Callable[[dict[str, Any]], str]
    component: Callable[[dict[str, Any]], str | None] = lambda row: None


def _ultra_component(row: dict[str, Any]) -> str | None:
    component = row.get("dataset") or "agent:" + row["agent_ref"]["name"]
    return component if component in ULTRA_PIVOT_COMPONENTS else None


SOURCES = {
    source.name: source
    for source in (
        Source(
            name="swe_pivot_v1",
            repo="nvidia/Nemotron-RL-Agentic-SWE-Pivot-v1",
            revision="4947a3c8ea803413a65f9eca14a96ef521b2ddf5",
            files=("train.jsonl",),
            layout=RESPONSES,
            trajectory_key=lambda row: str(row["trajectory_id"]),
            component=lambda row: "swe_pivot_v1",
        ),
        Source(
            name="terminal_pivot_v1",
            repo="nvidia/Nemotron-RL-Agentic-Terminal-Pivot-v1",
            revision="eaef26944643644c8a3dbbf361ce6128142f5976",
            files=("atcb_terminal_pivot_release_final_v2.jsonl",),
            layout=TERMINUS,
            trajectory_key=lambda row: row["metadata"]["source_trajectory_uid"],
            component=lambda row: "terminal_pivot_v1",
        ),
        Source(
            name="conversational_tool_use_pivot_v1",
            repo="nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Pivot-v1",
            revision="9643c8103d7bfbc2d7fc4d15991d6739c612ff58",
            files=("train.jsonl",),
            layout=RESPONSES,
            trajectory_key=lambda row: str(row["trajectory_id"]),
            component=lambda row: "conversational_tool_use_pivot_v1",
        ),
        Source(
            name="ultra_blends",
            repo=ULTRA_REPO,
            revision=ULTRA_REVISION,
            files=ULTRA_BLENDS,
            layout=RESPONSES,
            trajectory_key=lambda row: str(row["trajectory_id"]),
            component=_ultra_component,
        ),
    )
}


# ---------------------------------------------------------------------------------------------
# Trajectory grouping
# ---------------------------------------------------------------------------------------------


@dataclass
class History:
    """A maximal release row: its raw line, input item hashes, per-turn action hashes, and source files.

    ``turn_actions`` maps each turn's start index in the full history to its action hash, so a
    shorter row counts as covered only when this history takes the same action at that point.
    """

    line: bytes
    hashes: list[bytes]
    turn_actions: dict[int, bytes]
    files: set[str]


@dataclass
class ReleasePivot:
    """What the self-check needs from every release row."""

    prefix_hash: bytes
    action_hash: bytes
    position: dict[str, int] | None
    pass_rate: float | None


@dataclass
class Trajectory:
    histories: list[History] = field(default_factory=list)
    pivots: list[ReleasePivot] = field(default_factory=list)
    duplicate_rows: int = 0


def _item_hash(item: dict[str, Any]) -> bytes:
    """Hash an item without its ids, which differ between rows of one trajectory."""
    return _digest({key: value for key, value in item.items() if key not in ("id", "call_id", "status")})


def _prefix_hash(hashes: list[bytes]) -> bytes:
    return hashlib.blake2b(b"".join(hashes), digest_size=12).digest()


def _covers(history: History, hashes: list[bytes], action_hash: bytes) -> bool:
    """Whether ``history`` contains this input and takes this action right after it."""
    return history.hashes[: len(hashes)] == hashes and history.turn_actions.get(len(hashes)) == action_hash


def _add_row(trajectory: Trajectory, row: History, action_hash: bytes) -> None:
    """Keep ``row`` unless a history covers it; drop histories that ``row`` covers.

    Rollouts of one task can share a trajectory key and diverge after a common opening, so a row
    whose input is a prefix of a history but whose action differs is a separate branch.
    """
    for history in trajectory.histories:
        if _covers(history, row.hashes, action_hash):
            history.files |= row.files
            if len(history.hashes) == len(row.hashes):
                trajectory.duplicate_rows += 1
            return
    kept = []
    for history in trajectory.histories:
        final_action = history.turn_actions[len(history.hashes)]
        if _covers(row, history.hashes, final_action):
            row.files |= history.files
        else:
            kept.append(history)
    trajectory.histories = [*kept, row]


def group_rows(source: Source, paths: dict[str, str]) -> dict[tuple[str, str], Trajectory]:
    trajectories: dict[tuple[str, str], Trajectory] = collections.defaultdict(Trajectory)
    for file, path in paths.items():
        rows = 0
        with open(path, "rb") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = _decoder.decode(line)
                component = source.component(row)
                if component is None:
                    continue
                rows += 1
                trajectory = trajectories[(component, source.trajectory_key(row))]
                history = source.layout.history(row)
                hashes = [_item_hash(item) for item in history]
                action_hash = _digest(source.layout.action_key(row))
                position = row.get("info") or row.get("meta_info")
                if position is not None and "assistant_depth" in position:
                    position = {
                        "turn": position["turn"],
                        "step": position["step"] + 1,
                        "depth": position["assistant_depth"] + 1,
                    }
                trajectory.pivots.append(ReleasePivot(_prefix_hash(hashes), action_hash, position, row.get("pass_rate")))
                items = history + source.layout.action_items(row)
                turn_actions = {turn.start: _digest(turn.action) for turn in source.layout.turns(items)}
                if turn_actions.get(len(hashes)) != action_hash:
                    raise ValueError(f"{component}: release action does not round-trip through the turn splitter")
                _add_row(trajectory, History(line, hashes, turn_actions, {file}), action_hash)
                if rows % 20_000 == 0:
                    logger.info("%s: %d rows, %d trajectories", file, rows, len(trajectories))
        logger.info("%s: %d pivot rows read", file, rows)
    return trajectories


# ---------------------------------------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------------------------------------


class Rejection(StrEnum):
    """Why a candidate is not written."""

    EMPTY_TEACHER_ANSWER = "empty_teacher_answer"
    EMPTY_ASSISTANT_MESSAGE = "empty_assistant_message"
    BAD_TOOL_CALL = "bad_tool_call"


def _valid_call(call: dict[str, Any], tool_names: set[str]) -> bool:
    """A call to an advertised tool whose arguments are a JSON object."""
    if tool_names and call["name"] not in tool_names:
        return False
    try:
        return isinstance(json.loads(call["arguments"]), dict)
    except json.JSONDecodeError:
        return False


def rejection(out: dict[str, Any]) -> Rejection | None:
    """The reason to drop a candidate whose teacher action cannot serve as a target."""
    if "expected_answer" in out:
        return None if out["expected_answer"].strip() else Rejection.EMPTY_TEACHER_ANSWER
    action = out["expected_action"]
    if action["type"] == "message":
        return None if action["content"].strip() else Rejection.EMPTY_ASSISTANT_MESSAGE
    calls = action["calls"] if action["type"] == "function_call_batch" else [action]
    tool_names = {tool["name"] for tool in out["responses_create_params"].get("tools") or ()}
    return None if all(_valid_call(call, tool_names) for call in calls) else Rejection.BAD_TOOL_CALL


@dataclass
class ComponentStats:
    release_rows: int = 0
    trajectories: int = 0
    histories: int = 0
    trajectories_with_branches: int = 0
    duplicate_release_rows: int = 0
    candidates: int = 0
    candidates_in_release: int = 0
    turns_without_action: int = 0
    turns_after_assistant: int = 0
    rejected: collections.Counter = field(default_factory=collections.Counter)
    rejected_in_release: collections.Counter = field(default_factory=collections.Counter)
    release_rows_reproduced: int = 0
    release_rows_unmatched: int = 0
    release_positions_checked: int = 0
    release_positions_mismatched: int = 0
    action_types: collections.Counter = field(default_factory=collections.Counter)
    turns_per_history: collections.Counter = field(default_factory=collections.Counter)
    unmatched_examples: list[dict[str, Any]] = field(default_factory=list)


def candidates(
    source: Source, component: str, key: str, trajectory: Trajectory, stats: ComponentStats
) -> Iterator[dict[str, Any]]:
    layout = source.layout
    selected = {(p.prefix_hash, p.action_hash): p for p in trajectory.pivots}
    produced: dict[tuple[bytes, bytes], dict[str, int] | None] = {}
    for history_index, history in enumerate(trajectory.histories):
        row = _decoder.decode(history.line)
        items = layout.history(row) + layout.action_items(row)
        turns = layout.turns(items)
        stats.turns_per_history[min(len(turns), 100)] += 1
        for turn_index, turn in enumerate(turns):
            if turn.action is None:
                stats.turns_without_action += 1
                continue
            if turn.after_assistant:
                stats.turns_after_assistant += 1
                continue
            out = layout.build(row, items, turn, turn_index)
            prefix_hash = _prefix_hash(history.hashes[: turn.start])
            action_hash = _digest(turn.action if layout is RESPONSES else {"expected_answer": out["expected_answer"]})
            if (prefix_hash, action_hash) in produced:
                continue
            position = responses_position(items[: turn.start]) if layout is RESPONSES else None
            produced[(prefix_hash, action_hash)] = position
            release = selected.get((prefix_hash, action_hash))
            reason = rejection(out)
            if reason is not None:
                stats.rejected[reason] += 1
                stats.rejected_in_release[reason] += release is not None
                continue
            uuid = hashlib.sha256(
                f"{source.name}/{component}/{key}/{prefix_hash.hex()}/{action_hash.hex()}".encode()
            ).hexdigest()[:32]
            if "uuid" in out:
                out["uuid"] = f"recon_{uuid}"
            out["pivot_reconstruction"] = {
                "source_dataset": source.repo,
                "source_revision": source.revision,
                "source_files": sorted(history.files),
                "component": component,
                "trajectory_key": key,
                "history_index": history_index,
                "turn_index": turn_index,
                "num_turns_in_history": len(turns),
                "prefix_items": turn.start,
                "in_release": release is not None,
                "release_pass_rate": release.pass_rate if release else None,
                "candidate_id": uuid,
            }
            stats.candidates += 1
            stats.candidates_in_release += release is not None
            stats.action_types[turn.action.get("type", "expected_answer")] += 1
            yield out
    for pivot in trajectory.pivots:
        key_pair = (pivot.prefix_hash, pivot.action_hash)
        if key_pair not in produced:
            stats.release_rows_unmatched += 1
            if len(stats.unmatched_examples) < 20:
                stats.unmatched_examples.append({"trajectory_key": key, "position": pivot.position})
            continue
        stats.release_rows_reproduced += 1
        if pivot.position is not None:
            stats.release_positions_checked += 1
            stats.release_positions_mismatched += produced[key_pair] != pivot.position


def _shards(rows: Iterator[dict[str, Any]], output: str) -> Iterator[dict[str, Any]]:
    batch: list[dict[str, Any]] = []
    shard = 0
    for row in rows:
        batch.append(row)
        if len(batch) == ROWS_PER_SHARD:
            yield write_jsonl_file(batch, prefix_join(output, f"candidates-{shard:05d}.jsonl.zst"))
            batch = []
            shard += 1
    if batch:
        yield write_jsonl_file(batch, prefix_join(output, f"candidates-{shard:05d}.jsonl.zst"))


def reconstruct(source: Source, output: str, download_dir: str) -> dict[str, Any]:
    paths = {
        file: hf_hub_download(source.repo, file, repo_type="dataset", revision=source.revision, local_dir=download_dir)
        for file in source.files
    }
    trajectories = group_rows(source, paths)
    by_component: dict[str, list[tuple[str, Trajectory]]] = collections.defaultdict(list)
    for (component, key), trajectory in trajectories.items():
        by_component[component].append((key, trajectory))

    summary: dict[str, Any] = {"source": source.name, "repo": source.repo, "revision": source.revision, "components": {}}
    for component, members in sorted(by_component.items()):
        members.sort(key=lambda member: member[0])
        stats = ComponentStats(trajectories=len(members))
        for _, trajectory in members:
            stats.release_rows += len(trajectory.pivots)
            stats.histories += len(trajectory.histories)
            stats.trajectories_with_branches += len(trajectory.histories) > 1
            stats.duplicate_release_rows += trajectory.duplicate_rows
        component_output = prefix_join(output, component.replace(":", "_"))
        rows = (row for key, trajectory in members for row in candidates(source, component, key, trajectory, stats))
        shards = list(_shards(rows, component_output))
        result = {
            **{name: value for name, value in vars(stats).items() if not isinstance(value, collections.Counter)},
            "action_types": dict(stats.action_types),
            "rejected": dict(stats.rejected),
            "rejected_in_release": dict(stats.rejected_in_release),
            "turns_per_history": dict(sorted(stats.turns_per_history.items())),
            "shards": shards,
        }
        StoragePath(prefix_join(component_output, "stats.json")).write_text(json.dumps(result, indent=2))
        summary["components"][component] = {k: v for k, v in result.items() if k != "shards"}
        logger.info("%s/%s: %s", source.name, component, json.dumps(summary["components"][component])[:2000])
    StoragePath(prefix_join(output, "summary.json")).write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", required=True, choices=sorted(SOURCES))
    parser.add_argument("--output", required=True, help="Output prefix; the source name is appended.")
    parser.add_argument("--download-dir", default=os.environ.get("TMPDIR", "/tmp") + "/pivot_releases")
    args = parser.parse_args()
    source = SOURCES[args.source]
    summary = reconstruct(source, prefix_join(args.output, source.name), args.download_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
