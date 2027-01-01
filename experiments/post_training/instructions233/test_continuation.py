# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio

from experiments.post_training.instructions233 import action_study, continuation, live, screen


def test_command_form_changes_only_the_write_in_the_visible_history():
    job = action_study.freight(128, False)
    case = job.task
    requests = []

    async def attempt(reading):
        actions = iter([f"RUN {job.followup}", f"RUN cat {case.output_name}", "DONE"])

        async def send(route, body):
            action = next(actions)
            if action == f"RUN {job.followup}":
                requests.append(body["messages"])
            return {
                "choices": [{"message": {"content": action}, "finish_reason": "stop"}],
                "usage": {"completion_tokens": 7},
            }

        staged = continuation.continue_from(continuation.prefix(job, reading), send)
        return await live.episode(
            live.ShellSimMachineFactory(), staged, "check", case, screen.Prompt.NATIVE, continuation.MODE
        )

    for style in continuation.Reading:
        row = asyncio.run(attempt(style))
        assert row["passed"]
        assert sum(t["tokens"] for t in row["trace"] if t["stage"] == 1) == 21
    plain, pipe = requests
    assert plain[:4] == pipe[:4] and plain[5:] == pipe[5:]
    assert plain[4]["content"] == "RUN " + job.initial
    assert f"cat {case.input_name} | awk " in pipe[4]["content"]
