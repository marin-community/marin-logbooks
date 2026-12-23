# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check answers by playing out every feasible start decision one hour at a time."""

import itertools
import re

from experiments.post_training.capabilities172 import scheduling


def _first_finish(text: str) -> int:
    breaks = {
        int(s): range(int(a), int(b))
        for s, a, b in re.findall(r"Station (\d+) has downtime from time (\d+) to time (\d+)", text)
    }
    raw = re.findall(r"Job ([A-G]) takes (\d+) h on station (\d+). Predecessors are ([^.]+)", text)
    assert [k for k, *_ in raw] == list("ABCDEFG"[: len(raw)]) and len(raw) in (6, 7)
    jobs = [(int(n), int(s), [ord(p) - 65 for p in pred.split(", ")] if pred != "none" else []) for _, n, s, pred in raw]
    # 0 means ready to consider, -1 means done, positives are hours left.
    states = {(0,) * len(jobs)}
    for hour in range(max(b.stop for b in breaks.values()) + sum(n for n, _, _ in jobs)):
        next_states = set()
        for state in states:
            busy = {s for (_, s, _), left in zip(jobs, state, strict=True) if left > 0}
            choices = {s: [-1] for s in breaks if s not in busy}
            for i, (n, s, parents) in enumerate(jobs):
                if state[i] or s in busy or any(state[j] != -1 for j in parents):
                    continue
                if all(t not in breaks[s] for t in range(hour, hour + n)):
                    choices[s].append(i)
            for actions in itertools.product(*choices.values()):
                next_state = list(state)
                for i in actions:
                    if i >= 0:
                        next_state[i] = jobs[i][0]
                advanced = tuple(-1 if t == 1 else t - 1 if t > 1 else t for t in next_state)
                if all(t == -1 for t in advanced):
                    return hour + 1
                next_states.add(advanced)
        states = next_states
    raise AssertionError("Infeasible problem")


def test_every_rendered_schedule_has_the_earliest_feasible_finish():
    cases = scheduling.cases("dev") + scheduling.cases("heldout")
    assert len({c.question for c in cases}) == 288
    for case in cases:
        assert _first_finish(case.question) == case.answer, case


def test_relabeling_and_redundant_dependencies_do_not_change_the_split_key():
    job = scheduling.Job
    chain = (job(2, 0, ()), job(3, 0, (0,)), job(1, 1, (1,)))
    equivalent = (job(4, 1, (1, 2)), job(3, 0, ()), job(5, 1, (1,)))
    fork = (job(2, 0, ()), job(3, 0, (0,)), job(1, 1, (0,)))
    assert scheduling._topology(chain) == scheduling._topology(equivalent)
    assert scheduling._topology(chain) != scheduling._topology(fork)
