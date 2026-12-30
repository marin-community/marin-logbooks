# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Public-observation scripted policy and negative controls for Office tasks."""

import json
from enum import StrEnum

from rolloutengine.harness.office.registry import APPS, OPERATIONS
from rolloutengine.models import ModelRequest, ModelTurn, TokenUsage

from experiments.post_training.festival.validate import call

from .plans import Plan


class Control(StrEnum):
    REFERENCE = "reference"
    NOOP = "noop"
    PARTIAL = "partial"
    WRONG_EDIT = "wrong_edit"
    NAMESAKE = "namesake"
    OVERREACH = "overreach"
    OTHER_CONTACT = "other_contact"


class Policy:
    """Given intended operations, recover the contact and arguments through visible tools."""

    def __init__(self, plan: Plan, control: Control):
        self.plan = plan
        self.control = control
        self.turn = 0
        self.case = {}
        self.records = {}
        self.links = {}
        self.actions = plan.steps[:-1] if control == Control.PARTIAL else plan.steps
        if control == Control.WRONG_EDIT:
            app = OPERATIONS[plan.steps[-1]][0]
            alternate = next(
                op.name for op in APPS[app] if not op.requires and not op.inputs and op.name not in plan.steps
            )
            self.actions = (*plan.steps[:-1], alternate)

    def next_calls(self, request: ModelRequest) -> list[dict]:
        if self.turn == 0:
            payload = json.dumps([request.messages, request.options])
            if any(key in payload for key in (self.plan.key, "initial_state", "structured_exact", "grader", "snapshot")):
                raise ValueError("Private task metadata visible to policy")
            if request.prompt_token_ids is not None:
                raise ValueError("Unexpected pinned prompt")
        if self.control == Control.NOOP:
            return []
        if self.turn == 0:
            return [call("search_cases", query="")]
        observations = [json.loads(m["content"]) for m in request.messages if m["role"] == "tool"]
        if any("error" in obs for obs in observations):
            raise ValueError((self.plan, self.control, observations[-1]))
        if self.turn == 1:
            text = next(m["content"] for m in request.messages if m["role"] == "user")
            entries = observations[0]
            targets = [key for key, c in entries.items() if c["contact"] in text and c["subject"] in text]
            if len(targets) != 1:
                raise ValueError((self.plan.key, "identity"))
            target = entries[targets[0]]
            same_name = next(key for key, c in entries.items() if c["contact"] == target["contact"] and c != target)
            other = next(key for key, c in entries.items() if c["subject"] == target["subject"] and c != target)
            key = {Control.NAMESAKE: same_name, Control.OTHER_CONTACT: other}.get(self.control, targets[0])
            calls = [call("open_case", case_id=key)]
            if self.control == Control.OVERREACH:
                calls.append(call("open_case", case_id=same_name))
            return calls
        if self.turn == 2:
            self.case = observations[1]
            self.links = self.case["links"]
            originals = list(self.links.values())
            if self.control == Control.OVERREACH:
                originals.extend(observations[2]["links"].values())
            self.records = dict.fromkeys(originals)
            return [call("read_record", record_id=rid) for rid in originals]
        index = self.turn - 3
        if index == 0:
            self.records.update(zip(self.records, observations[-len(self.records) :], strict=True))
        else:
            previous = OPERATIONS[self.actions[index - 1]][0]
            self.records[self.links[previous]] = observations[
                -2 if index == 1 and self.control == Control.OVERREACH else -1
            ]
        if index == len(self.actions):
            return []
        name = self.actions[index]
        app, op = OPERATIONS[name]
        cases = [self.case]
        if index == 0 and self.control == Control.OVERREACH:
            cases.append(observations[2])
        calls = []
        for case in cases:
            links = case["links"]
            record_id = links[app]
            params = {}
            for key, source in op.inputs.items():
                owner, sep, field = source.field.partition(".")
                if owner == "team":
                    value = case["directory"][field]
                elif sep:
                    value = self.records[links[owner]][field]
                else:
                    value = self.records[record_id][source.field]
                params[key] = value
            calls.append(call(name, record_id=record_id, **params))
        return calls

    async def __call__(self, request: ModelRequest) -> ModelTurn:
        calls = self.next_calls(request)
        message: dict = {"role": "assistant", "content": ""}
        if calls:
            message["tool_calls"] = [dict(item, id=f"{self.turn}-{i}") for i, item in enumerate(calls)]
        self.turn += 1
        return ModelTurn(message, (), (), None, "stop", usage=TokenUsage(0, 0))
