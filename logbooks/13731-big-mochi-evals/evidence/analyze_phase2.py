# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Paired statistical analysis for Phase 2 & Phase 3 shared-vs-isolated benchmark arms.

Reads FineStore evaluation archives from experimental result prefixes, separates graded trials,
submission failures, infra errors, and retries, computes per-episode model vs tool timing from
``turn_timing``, pairs trials by ``(source_row, trial)``, and estimates 95% confidence intervals
via task-clustered paired bootstrap.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from evalrecords.rollout_results import ReadView, terminal_attempts
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath


def _repetition_flag(turns: list[dict[str, Any]]) -> bool:
    """Apply the same repetition screen used in the Big Mochi timeout audit."""
    actions: list[str] = []
    for t in turns:
        msg = t.get("message") or {}
        tool_calls = msg.get("tool_calls") or []
        if tool_calls:
            actions.append(json.dumps([tc.get("function", {}).get("arguments") for tc in tool_calls]))
        else:
            actions.append(t.get("text") or "")
        toks = ((t.get("usage") or {}).get("completion_tokens")) or 0
        text = ((t.get("metadata") or {}).get("reasoning") or "") + (t.get("text") or "")
        if toks >= 4096 and len(text) > 2048:
            chunks = [text[j : j + 64] for j in range(0, len(text) - 63, 64)]
            if chunks and len(set(chunks)) * 2 < len(chunks):
                return True
    for p in (1, 2, 3):
        for j in range(len(actions) - 4 * p + 1):
            if actions[j] and actions[j : j + p] * 4 == actions[j : j + 4 * p]:
                return True
    return False


def load_run_episodes(run_uri: str) -> dict[str, Any]:
    """Read all terminal attempts and rich episode timing/outcome diagnostics for one run."""
    rec_path = StoragePath(f"{run_uri.rstrip('/')}/record.json")
    record = json.loads(rec_path.read_text()) if rec_path.exists() else {}
    reader = ReadView(f"{run_uri.rstrip('/')}/results")
    attempts = list(terminal_attempts(reader).values())
    attempts.sort(key=lambda a: (a["source_row"], a["trial"]))

    outcomes_count: dict[str, int] = defaultdict(int)
    retries_total = 0
    episodes: dict[tuple[str, int], dict[str, Any]] = {}

    batch_size = 16
    for i in range(0, len(attempts), batch_size):
        group = attempts[i : i + batch_size]
        blobs = reader.read_blobs([a["result_blob"] for a in group if a.get("result_blob")])
        for a in group:
            outcome = a.get("outcome") or "unknown"
            outcomes_count[outcome] += 1
            retries_total += max(0, int(a.get("retry") or 0))
            blob_key = a.get("result_blob")
            if not blob_key or blob_key not in blobs:
                continue
            z = json.loads(blobs[blob_key])
            convs = z.get("conversations") or []
            turns = [s["turn"] for c in convs for s in (c.get("steps") or [])]
            toks = [((t.get("usage") or {}).get("completion_tokens") or 0) for t in turns]
            rm = z.get("rollout_metrics") or {}
            attempt_s = float(rm.get("timing/attempt") or 0.0)
            setup_s = float(rm.get("timing/setup") or 0.0)
            grading_s = float(rm.get("timing/grading") or 0.0)
            interaction_s = max(0.001, attempt_s - setup_s - grading_s)
            comp_toks = int(a.get("completion_tokens") or sum(toks))

            # Per-turn timing breakdown from _TurnTimingObserver
            timing_events = z.get("turn_timing") or []
            model_s = sum(float(e.get("duration") or 0.0) for e in timing_events if e.get("type") == "model_turn_completed")
            tool_s = sum(
                float(e.get("duration") or 0.0)
                for e in timing_events
                if e.get("type") in {"transition_completed", "conversation_started"}
            )
            emitted_times = [float(e["emitted_at"]) for e in timing_events if e.get("emitted_at") is not None]

            pending = bool(convs and convs[-1].get("unanswered_request"))
            advance_incomplete = bool(rm.get("advance_incomplete"))
            dead = z.get("stop_reason") == "total_turn_timeout"
            reward = (z.get("grade") or {}).get("reward")
            reward_val = float(reward) if reward is not None else 0.0

            key = (a["source_row"], int(a["trial"]))
            episodes[key] = {
                "source_row": a["source_row"],
                "trial": int(a["trial"]),
                "outcome": outcome,
                "retry": int(a.get("retry") or 0),
                "stop_reason": z.get("stop_reason"),
                "dead": dead,
                "reward": reward_val,
                "positive": reward_val > 0.0,
                "completion_tokens": comp_toks,
                "turns": len(turns),
                "full_32k_turns": toks.count(32768),
                "repetition": _repetition_flag(turns),
                "pending_model": pending,
                "advance_incomplete": advance_incomplete,
                "interaction_s": interaction_s,
                "model_s": model_s if timing_events else None,
                "tool_s": tool_s if timing_events else None,
                "eff_tps": comp_toks / interaction_s if interaction_s > 0 else 0.0,
                "model_tps": (comp_toks / model_s) if (timing_events and model_s > 0) else None,
                "deadline_cap": float((z.get("limits") or {}).get("total_turn_timeout") or 0.0),
                "session_id": z.get("session_id"),
                "t_start_utc": min(emitted_times) if emitted_times else None,
                "t_end_utc": max(emitted_times) if emitted_times else None,
            }

    return {
        "run_uri": run_uri,
        "run_id": record.get("run_id"),
        "model": (record.get("model") or {}).get("name"),
        "status": record.get("status"),
        "jobs": record.get("jobs"),
        "outcomes_count": dict(outcomes_count),
        "retries_total": retries_total,
        "episodes": episodes,
    }


def _task_clustered_bootstrap(
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    metric_fn,
    *,
    n_boot: int = 2000,
    seed: int = 20261221,
) -> dict[str, float | None]:
    """Paired task-clustered bootstrap CI (resamples tasks with replacement, keeping all trials)."""
    by_task: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for a, b in pairs:
        by_task[a["source_row"]].append((a, b))
    tasks = sorted(by_task.keys())
    if not tasks:
        return {"point": None, "ci_lo": None, "ci_hi": None}
    point = metric_fn(pairs)
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(n_boot):
        sampled_tasks = rng.choices(tasks, k=len(tasks))
        sample = [pair for tid in sampled_tasks for pair in by_task[tid]]
        draws.append(metric_fn(sample))
    draws.sort()
    return {
        "point": round(point, 4),
        "ci_lo": round(draws[int(0.025 * len(draws))], 4),
        "ci_hi": round(draws[int(0.975 * len(draws))], 4),
    }


def compare_arms(arm_a: dict[str, Any], arm_b: dict[str, Any], *, label_a: str, label_b: str) -> dict[str, Any]:
    """Paired comparison of arm_b (e.g. isolated) minus arm_a (e.g. shared)."""
    eps_a = arm_a["episodes"]
    eps_b = arm_b["episodes"]
    common_keys = sorted(set(eps_a) & set(eps_b))
    # Scored pairs (graded + submission_failure, matching policy scoring; also track graded-only separately).
    scored_pairs = [
        (eps_a[k], eps_b[k])
        for k in common_keys
        if eps_a[k]["outcome"] in {"graded", "submission_failure"}
        and eps_b[k]["outcome"] in {"graded", "submission_failure"}
    ]

    def _mean_reward_diff_pp(ps: list[tuple[dict, dict]]) -> float:
        return 100.0 * (sum(b["reward"] - a["reward"] for a, b in ps) / len(ps))

    def _timeout_diff_pp(ps: list[tuple[dict, dict]]) -> float:
        return 100.0 * (sum((1 if b["dead"] else 0) - (1 if a["dead"] else 0) for a, b in ps) / len(ps))

    def _median_tps_diff(ps: list[tuple[dict, dict]]) -> float:
        return statistics.median([b["eff_tps"] for _, b in ps]) - statistics.median([a["eff_tps"] for a, _ in ps])

    wins_b = sum(1 for a, b in scored_pairs if b["reward"] > a["reward"] + 1e-9)
    wins_a = sum(1 for a, b in scored_pairs if a["reward"] > b["reward"] + 1e-9)
    ties = len(scored_pairs) - wins_a - wins_b

    recovered_timeouts = sum(1 for a, b in scored_pairs if a["dead"] and not b["dead"])
    introduced_timeouts = sum(1 for a, b in scored_pairs if not a["dead"] and b["dead"])
    both_dead = [(a, b) for a, b in scored_pairs if a["dead"] and b["dead"]]
    both_dead_reward_diff = sum(b["reward"] - a["reward"] for a, b in both_dead)

    def _arm_summary(eps_list: list[dict[str, Any]]) -> dict[str, Any]:
        dead_list = [e for e in eps_list if e["dead"]]
        model_tps_vals = [e["model_tps"] for e in eps_list if e.get("model_tps") is not None]
        model_share_vals = [
            e["model_s"] / (e["model_s"] + e["tool_s"])
            for e in eps_list
            if e.get("model_s") is not None and e.get("tool_s") is not None and (e["model_s"] + e["tool_s"]) > 0
        ]
        return {
            "n_scored": len(eps_list),
            "mean_reward_pct": round(100.0 * statistics.fmean(e["reward"] for e in eps_list), 2) if eps_list else None,
            "timeouts": len(dead_list),
            "timeout_rate_pct": round(100.0 * len(dead_list) / len(eps_list), 2) if eps_list else None,
            "positive_despite_timeout": sum(1 for e in dead_list if e["positive"]),
            "timeout_pending_model": sum(1 for e in dead_list if e["pending_model"]),
            "timeout_advance_incomplete": sum(1 for e in dead_list if e["advance_incomplete"]),
            "median_eff_tps": round(statistics.median(e["eff_tps"] for e in eps_list), 2) if eps_list else None,
            "median_model_tps": round(statistics.median(model_tps_vals), 2) if model_tps_vals else None,
            "median_model_time_share": round(statistics.median(model_share_vals), 3) if model_share_vals else None,
            "median_completion_tokens": round(statistics.median(e["completion_tokens"] for e in eps_list), 1) if eps_list else None,
            "median_turns": round(statistics.median(e["turns"] for e in eps_list), 1) if eps_list else None,
            "episodes_with_32k_turn": sum(1 for e in eps_list if e["full_32k_turns"] > 0),
            "episodes_with_repetition": sum(1 for e in eps_list if e["repetition"]),
        }

    return {
        "label_a": label_a,
        "label_b": label_b,
        "paired_scored_trials": len(scored_pairs),
        "paired_tasks": len({a["source_row"] for a, _ in scored_pairs}),
        "outcomes_a": arm_a["outcomes_count"],
        "outcomes_b": arm_b["outcomes_count"],
        "retries_a": arm_a["retries_total"],
        "retries_b": arm_b["retries_total"],
        "summary_a": _arm_summary([a for a, _ in scored_pairs]),
        "summary_b": _arm_summary([b for _, b in scored_pairs]),
        "reward_diff_pp_b_minus_a": _task_clustered_bootstrap(scored_pairs, _mean_reward_diff_pp),
        "timeout_diff_pp_b_minus_a": _task_clustered_bootstrap(scored_pairs, _timeout_diff_pp),
        "median_tps_diff_b_minus_a": _task_clustered_bootstrap(scored_pairs, _median_tps_diff),
        "paired_wins_b": wins_b,
        "paired_wins_a": wins_a,
        "paired_ties": ties,
        "timeouts_recovered_b": recovered_timeouts,
        "timeouts_introduced_b": introduced_timeouts,
        "both_timeout_count": len(both_dead),
        "both_timeout_net_reward_b_minus_a": round(both_dead_reward_diff, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired comparison of two Phase 2/3 evaluation runs.")
    parser.add_argument("--arm-a", required=True, help="Baseline/shared run S3 URI.")
    parser.add_argument("--arm-b", required=True, help="Comparison/isolated run S3 URI.")
    parser.add_argument("--label-a", default="shared")
    parser.add_argument("--label-b", default="isolated")
    parser.add_argument("--save-json", type=Path, default=None)
    args = parser.parse_args()

    configure_coreweave_s3()
    a = load_run_episodes(args.arm_a)
    b = load_run_episodes(args.arm_b)
    result = compare_arms(a, b, label_a=args.label_a, label_b=args.label_b)
    if args.save_json:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
