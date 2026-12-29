# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reconstruct individual ledger outcomes from returned tools, without retaining conversations."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import islice

from finestore.rl.rollouts import RolloutRecord, iter_rollouts
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rolloutengine.harness.festival.runtime import FestivalSession

from experiments.post_training.festival.corpus import TARGETS, Split, Workflow, workflows


def audit(row: RolloutRecord, workflow: Workflow) -> Counter[str]:
    """Compare each final record to the target and count writes outside the target set."""
    initial = workflow.initial()
    target = workflow.expected(initial)
    observed = initial.model_copy(deep=True)
    tools = FestivalSession(initial).tools
    reads = set()
    counts = Counter(episodes=1)
    for conversation in row.conversations:
        calls = {}
        for entry in conversation.messages:
            message = entry.message
            if message is None:
                continue
            for call in message.tool_calls or ():
                calls[call.id] = call
            if message.role != "tool":
                continue
            call = calls.pop(message.tool_call_id)
            result = json.loads(message.content)
            if "error" in result:
                counts["rejected"] += 1
                continue
            tool = tools[call.name]
            app = tool.app
            if tool.execute is None:
                reads.add(app)
                continue
            counts["writes"] += 1
            if app in observed.services:
                observed.services[app] = result
            else:
                arguments = json.loads(call.arguments_json)
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                observed.attendance[app][arguments["group"]] = result

    source = workflow.update.app
    attendance = observed.attendance[source]
    correct_groups = sum(attendance[group] == target.attendance[source][group] for group in TARGETS)
    orders = {goal.app for goal in workflow.orders}
    correct_orders = sum(observed.services[app] == target.services[app] for app in orders)
    counts["read_all_required_apps"] += int(orders | {source} <= reads)
    counts["both_groups"] += int(correct_groups == 2)
    counts["both_services"] += int(correct_orders == 2)
    counts["any_target"] += int(correct_orders + correct_groups > 0)
    counts["all_targets"] += int(correct_orders + correct_groups == 4)
    counts["unrelated_change"] += int(
        any(attendance[k] != v for k, v in initial.attendance[source].items() if k not in TARGETS)
        or any(observed.services[k] != v for k, v in initial.services.items() if k not in orders)
    )
    counts["exact"] += int(observed == target)
    if row.attempt.outcome.reward != int(observed == target):
        raise ValueError("Reconstructed state and recorded reward disagree")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records")
    parser.add_argument("attempt")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    configure_coreweave_s3()
    population = {w.identity: w for w in workflows() if w.split == Split.TRAIN}
    results = defaultdict(Counter)
    rows = iter_rollouts(args.records, attempt_id=args.attempt)
    for row in islice(rows, args.limit):
        results[row.attempt.policy_step].update(audit(row, population[row.attempt.task_id]))
    print(json.dumps({"total": sum(results.values(), Counter()), "by_policy_step": results}))


if __name__ == "__main__":
    main()
