# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Audit sealed Harbor trial timing and response format without exporting trial text."""

import hashlib
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from statistics import median

from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

ROOT = StoragePath("s3://marin-rno2a/marin/experiments/sftscale134")
BENCHMARKS = ("swe100", "tb2")
DOSES = (0, 1000, 94334)
TIMEOUT = "AgentTimeoutError"
PREFIX_WARNING = "Extra text detected before JSON object"
PARSER_ERROR = "Previous response had parsing errors:"
PARSER_WARNING = "Previous response had warnings:"
SALT = "sftscale134-format-audit-v1"


def read_optional(path: StoragePath) -> str | None:
    try:
        return path.read_text()
    except FileNotFoundError:
        return None


def elapsed(start: str | None, end: str | None) -> float | None:
    if start and end:
        return (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()
    return None


def turn_metrics(step: dict, previous_time: str | None) -> dict:
    tool_calls = step.get("tool_calls") or []
    command_calls = [call for call in tool_calls if call["function_name"] == "bash_command"]
    calls = [call["arguments"] for call in command_calls]
    observations = [str(result.get("content") or "") for result in (step.get("observation") or {}).get("results", [])]
    has_error = any(text.startswith(PARSER_ERROR) for text in observations)
    has_warning = any(text.startswith(PARSER_WARNING) for text in observations)
    task_complete = any(call["function_name"] == "mark_task_complete" for call in tool_calls)
    message = str(step.get("message") or "")
    if has_error:
        parsed = False
    elif calls or has_warning or task_complete or message.startswith(("Analysis:", "Plan:")):
        parsed = True
    else:
        parsed = None
    return {
        "step": step["step_id"],
        "output_tokens": (step.get("metrics") or {}).get("completion_tokens"),
        "finish_reason": None,
        "seconds_since_previous_step": elapsed(previous_time, step.get("timestamp")),
        "accepted_json": parsed,
        "prefix_warning": any(PREFIX_WARNING in text.split("\n\n", 1)[0] for text in observations),
        "structured_reasoning_present": bool(step.get("reasoning_content")),
        "literal_open_in_stored_message": "<think>" in message,
        "literal_close_in_stored_message": "</think>" in message,
        "task_complete": task_complete,
        "requested_command_seconds": [call["duration"] for call in calls],
        "requested_blank_command_seconds": [
            call["duration"] for call in calls if not call.get("keystrokes", "").strip()
        ],
        "command_wall_seconds": (step.get("extra") or {}).get("command_wall_seconds"),
    }


def audit_trial(row: dict, result: dict) -> dict:
    archive = StoragePath(row["source"]).parent
    trial_uri = result.get("trial_uri", "")
    path = StoragePath(trial_uri) if trial_uri.startswith(f"{archive}/") else archive
    config = result["config"]
    agent = result["agent_info"]
    execution = result.get("agent_execution") or {}
    metadata = (result.get("agent_result") or {}).get("metadata") or {}
    exception = result.get("exception_info") or {}
    timeout_match = re.search(r"timed out after ([0-9.]+) seconds", exception.get("exception_message") or "")
    trajectory_text = read_optional(path / "agent" / "trajectory.json")
    trial_log = read_optional(path / "trial.log")
    steps = json.loads(trajectory_text).get("steps", []) if trajectory_text else []
    turns = []
    previous_time = None
    for step in steps:
        if step["source"] == "agent" and not step.get("is_copied_context") and step.get("metrics"):
            turns.append(turn_metrics(step, previous_time))
        previous_time = step.get("timestamp") or previous_time
    provider_calls = []
    if config["agent"].get("kwargs", {}).get("enable_episode_logging", False):
        for debug_path in sorted((path / "agent" / "episode-*" / "debug.json").glob(), key=str):
            debug = json.loads(debug_path.read_text())
            response = debug.get("response") or {}
            choices = response.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            message = choice.get("message") or {}
            content = (message.get("content") or "").lstrip()
            prior = [entry for entry in (debug.get("request") or {}).get("messages", []) if entry["role"] == "assistant"]
            provider_calls.append(
                {
                    "episode": debug_path.parent.name,
                    "finish_reason": choice.get("finish_reason"),
                    "output_tokens": (response.get("usage") or {}).get("completion_tokens"),
                    "literal_start": content.startswith("<think>"),
                    "literal_closed": content.startswith("<think>") and "</think>" in content,
                    "literal_start_in_history": any(
                        str(entry.get("content") or "").lstrip().startswith("<think>") for entry in prior
                    ),
                }
            )
    return {
        "traces": row["traces"],
        "benchmark": row["benchmark"],
        "task_id": row["task_id"],
        "trial": row["trial"],
        "score": row["score"],
        "exception": exception.get("exception_type"),
        "harbor_agent_version": agent["version"],
        "agent_timeout_override": config["agent"].get("override_timeout_sec"),
        "timeout_multiplier": config.get("timeout_multiplier"),
        "agent_timeout_multiplier": config.get("agent_timeout_multiplier"),
        "attempt_timeout_seconds": config.get("trial_attempt_timeout_sec"),
        "error_timeout_seconds": float(timeout_match[1]) if timeout_match else None,
        "agent_execution_seconds": elapsed(execution.get("started_at"), execution.get("finished_at")),
        "seconds_after_last_recorded_step": elapsed(previous_time, execution.get("finished_at")),
        "api_request_seconds": [ms / 1000 for ms in metadata.get("api_request_times_msec", [])],
        "episodes_from_agent": metadata.get("n_episodes"),
        "agent_total_output_tokens": (result.get("agent_result") or {}).get("n_output_tokens"),
        "summarizations": metadata.get("summarization_count"),
        "stop_reason": metadata.get("stop_reason"),
        "trajectory_saved": trajectory_text is not None,
        "selected_attempt_nested": path != archive,
        "turns": turns,
        "provider_calls": provider_calls,
        "episode_logging_enabled": config["agent"].get("kwargs", {}).get("enable_episode_logging", False),
        "log_output_length_messages": trial_log.count("Output length exceeded:") if trial_log else None,
        "log_prefix_warning_messages": trial_log.count(PREFIX_WARNING) if trial_log else None,
    }


def read_result(row: dict) -> tuple[dict, dict]:
    data = StoragePath(row["source"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"Trial contents differ from seal: {row['source']}")
    return row, json.loads(data)


def summarize(records: list[dict]) -> dict:
    turns = [turn for trial in records for turn in trial["turns"]]
    provider_calls = [call for trial in records for call in trial["provider_calls"]]
    accepted = Counter(str(turn["accepted_json"]) for turn in turns)
    timed = [trial["agent_execution_seconds"] for trial in records if trial["agent_execution_seconds"] is not None]
    api = [sum(trial["api_request_seconds"]) for trial in records if trial["api_request_seconds"]]
    command_seconds = [
        sum(sum(t["requested_command_seconds"]) for t in trial["turns"])
        for trial in records
        if trial["trajectory_saved"]
    ]
    episodes = [trial["episodes_from_agent"] for trial in records if trial["episodes_from_agent"] is not None]
    tokens = [turn["output_tokens"] for turn in turns if turn["output_tokens"] is not None]
    return {
        "trials": len(records),
        "timeouts": sum(trial["exception"] == TIMEOUT for trial in records),
        "verifier_passes": sum(trial["score"] == 1 for trial in records),
        "trajectory_saved": sum(trial["trajectory_saved"] for trial in records),
        "selected_attempt_nested": sum(trial["selected_attempt_nested"] for trial in records),
        "turns": len(turns),
        "median_episodes_from_agent": median(episodes) if episodes else None,
        "median_turns_per_trial": (
            median([len(trial["turns"]) for trial in records if trial["trajectory_saved"]]) if command_seconds else None
        ),
        "median_output_tokens": median(tokens) if tokens else None,
        "max_output_tokens": max(tokens) if tokens else None,
        "accepted_json": accepted,
        "prefix_warning_turns": sum(turn["prefix_warning"] for turn in turns),
        "literal_open_in_stored_message": sum(turn["literal_open_in_stored_message"] for turn in turns),
        "literal_close_in_stored_message": sum(turn["literal_close_in_stored_message"] for turn in turns),
        "structured_reasoning_turns": sum(turn["structured_reasoning_present"] for turn in turns),
        "provider_finish_reasons": Counter(str(call["finish_reason"]) for call in provider_calls),
        "provider_literal_starts": sum(call["literal_start"] for call in provider_calls),
        "provider_literal_closed": sum(call["literal_closed"] for call in provider_calls),
        "provider_calls_with_literal_history": sum(call["literal_start_in_history"] for call in provider_calls),
        "trials_with_task_complete": sum(any(turn["task_complete"] for turn in trial["turns"]) for trial in records),
        "median_agent_seconds": median(timed) if timed else None,
        "trials_with_api_timing": len(api),
        "median_recorded_api_seconds": median(api) if api else None,
        "median_requested_command_seconds": median(command_seconds) if command_seconds else None,
        "blank_command_seconds_total": sum(sum(turn["requested_blank_command_seconds"]) for turn in turns),
        "recorded_command_wall_seconds": sum(turn["command_wall_seconds"] or 0 for turn in turns),
        "log_output_length_messages": sum(trial["log_output_length_messages"] or 0 for trial in records),
        "log_prefix_warning_messages": sum(trial["log_prefix_warning_messages"] or 0 for trial in records),
    }


def main() -> None:
    configure_coreweave_s3()
    groups = {}
    records = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        for traces in DOSES:
            seal = json.loads((ROOT / f"evals/seals-v1/n{traces}.json").read_text())
            for benchmark in BENCHMARKS:
                rows = [
                    row for row in seal["trials"] if row["benchmark"] == benchmark and (traces == 0 or row["score"] == 0)
                ]
                rows.sort(key=lambda row: hashlib.sha256(f"{SALT}:{row['name']}".encode()).digest())
                if traces == 0:
                    candidates = list(pool.map(read_result, rows[:5]))
                else:
                    candidates = []
                    for start in range(0, len(rows), 12):
                        candidates.extend(
                            (row, result)
                            for row, result in pool.map(read_result, rows[start : start + 12])
                            if (result.get("exception_info") or {}).get("exception_type") == TIMEOUT
                        )
                        if len(candidates) >= 10:
                            break
                    candidates = candidates[:10]
                if len(candidates) != (5 if traces == 0 else 10):
                    raise ValueError(f"Insufficient audit trials for n{traces}/{benchmark}")
                audited = list(pool.map(lambda pair: audit_trial(*pair), candidates))
                groups[f"n{traces}/{benchmark}"] = summarize(audited)
                records.extend(audited)
    audit = ROOT / "format-audit-v2"
    (audit / "trajectories-metrics.json").write_text(json.dumps(records, indent=2) + "\n")
    (audit / "summary.json").write_text(json.dumps(groups, indent=2) + "\n")
    print(json.dumps(groups, indent=2), flush=True)


if __name__ == "__main__":
    main()
