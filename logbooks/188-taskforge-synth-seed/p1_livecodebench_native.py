# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Materialize screened competitive-programming inputs using their native stdin cases."""

import argparse
import ast
import asyncio
import json
import re
from bisect import bisect_right
from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
from itertools import accumulate

from openai import AsyncOpenAI
from p1_1405_author_publish import publish_screened_direct
from p1_1405_writer_reserves import used_sources, verify_published_canary
from p1_decon import read, write
from p1_direct_materialization import CANARY_SLOTS, DirectInput, abandoned_slots, require_same_task, run_materialization
from p1_document_registry import CONTACT_EMAIL
from p1_grader_probes import PACKET_JUDGE_EFFORT, PACKET_JUDGE_MODEL, PACKET_JUDGE_URL
from p1_quality import prompt_findings
from p1_resume_final_ifbench import FINAL_PACKET_SHA
from p1_screened_status import effective_slots
from p1_seeds import authoring_record, qualified_seed_rows
from p1_specialized import render_proposals, seal_proposals
from pyarrow import parquet as pq
from rigging.filesystem.factory import url_to_fs
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import require_secret
from shellbox.machine import NetworkPolicy
from taskcompendium.grader import verifyit_package
from taskcompendium.grading_result import Outcome
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    GraderMachine,
    PlainText,
    ResourceGroups,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
    verifyit_spec,
)
from taskcompendium.runtime.resources import inline_resource
from taskcompendium.submission import final_user_text
from taskforge.driver import WORKPIECE, source_controls
from taskforge.lowering import requirements
from taskforge.model.controls import Candidate, Control, ControlKind, RewardBand
from taskforge.model.workpiece import Terminal
from taskforge.policy import GRADER_BASE_IMAGE
from taskforge.stages.quality import CANONICAL_REPLY
from taskforge.stages.stdio_samples import samples_in_prompt, samples_match_cases, stdio_case_bytes
from verifyit.modes.extract import unwrap_enclosing_fence
from verifyit.spec import Compare, StdioSpec

FAMILY = "livecodebench"
SOURCE = "TaskTrove:laion__codeforces-v3"
MIN_CASES = 5
MAX_SAMPLE_BYTES = 120
CANARY_INPUTS = 2
SCALE_INPUTS = 12
ORACLE_TOKEN_BUDGETS = (8192, 16384)
DELIVERY_PATH = re.compile(r"/(?:app|workspace)/", re.IGNORECASE)
DELIVERY_LINE = re.compile(
    r"^\s*(?:[-*]\s+)?(?:you (?:must|should) )?(?:write|save|place|put|submit|provide)\b",
    re.IGNORECASE,
)
UNSUPPORTED_STATEMENT = re.compile(r"\b(?:interactive problem|exploit|malware|payload|cryptanalysis)\b", re.IGNORECASE)
INSTRUCTIONS = "Read the problem and return only a complete Python 3 program using standard input and output."


def pinned_tasks(rows):
    shards = defaultdict(list)
    for row in rows:
        shards[row["source_uri"]].append(row)
    for uri, candidates in sorted(shards.items()):
        fs, key = url_to_fs(uri)
        with fs.open(key, "rb", cache_type="none") as stream:
            parquet = pq.ParquetFile(stream, pre_buffer=False)
            boundaries = [
                0, *accumulate(parquet.metadata.row_group(index).num_rows for index in range(parquet.num_row_groups))
            ]
            groups = defaultdict(list)
            for candidate in candidates:
                groups[bisect_right(boundaries, candidate["source_row"]) - 1].append(candidate)
            for index, selected in groups.items():
                records = parquet.read_row_group(index, columns=["task_id", "task_json"])
                for seed in selected:
                    row = records.slice(seed["source_row"] - boundaries[index], 1).to_pylist()[0]
                    if str(row["task_id"]) != str(seed["task_id"]):
                        raise ValueError("The native coding source changed at its pinned row")
                    yield seed, TaskSpec.model_validate_json(row["task_json"])


def chat_task(source, identity):
    if not isinstance(source.grader, VerifyitGrader):
        return None
    native = verifyit_spec(source.grader)
    if not isinstance(native, StdioSpec) or native.special_judge or native.compare not in (Compare.EXACT, Compare.TOKENS):
        return None
    pairs = sorted(stdio_case_bytes(source, native), key=lambda item: (len(item[0]) + len(item[1]), item))
    if len({left for left, _ in pairs}) < MIN_CASES or len({tuple(right.split()) for _, right in pairs}) < 2:
        return None
    if any(CONTACT_EMAIL.search(content.decode(errors="replace")) for pair in pairs for content in pair):
        return None
    statement = final_user_text(source.context.events)
    if UNSUPPORTED_STATEMENT.search(statement) or CONTACT_EMAIL.search(statement):
        return None
    lines = []
    for line in statement.splitlines():
        if not DELIVERY_PATH.search(line):
            lines.append(line)
        elif not DELIVERY_LINE.match(line):
            return None
    if len(lines) == len(statement.splitlines()):
        return None
    samples = [
        (left, right) for left, right in pairs if all(
            content.endswith(b"\n") and len(content) <= MAX_SAMPLE_BYTES and b"```" not in content
            for content in (left, right)
        )
    ]
    if not samples:
        return None
    stdin, stdout = samples[0]
    prompt = "\n".join(lines).strip() + (
        f"\n\n### Sample Input 1\n```text\n{stdin.decode()}```\n"
        f"### Sample Output 1\n```text\n{stdout.decode()}```\n\n{INSTRUCTIONS}"
    )
    spec = replace(
        native, command="python3 solution.py", build="", cases="cases", workspace="/app", min_cases=MIN_CASES,
        submission_path="/app/solution.py",
    )
    resources = tuple(
        file for index, (left, right) in enumerate(pairs, 1) for file in (
            inline_resource(f"cases/input_{index}.txt", left),
            inline_resource(f"cases/output_{index}.txt", right),
        )
    )
    placement = GraderMachine(
        environment=requirements(image=GRADER_BASE_IMAGE, workdir="/app").model_copy(
            update={"network": NetworkPolicy.DENY}
        )
    )
    task = TaskSpec(
        id=f"native-lcb-{identity}",
        source=source.source.model_copy(update={"importer_revision": "stdio-chat-v1"}),
        context=ConversationInput(events=(TextMessage(role="user", content=prompt),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=verifyit_package(spec, placement=placement).grader,
        resources=ResourceGroups(verifier=resources),
    )
    visible_samples = samples_in_prompt(task)
    if not visible_samples or not samples_match_cases(task, spec, visible_samples):
        return None
    if prompt_findings(task, FAMILY):
        return None
    return task, stdout.decode()


def parse_oracle_program(content):
    program = unwrap_enclosing_fence(content or "").strip()
    try:
        module = ast.parse(program)
    except SyntaxError:
        return None
    return program if module.body and not CONTACT_EMAIL.search(program) else None


async def oracle_program(client, task):
    for token_budget in ORACLE_TOKEN_BUDGETS:
        reply = await client.chat.completions.create(
            model=PACKET_JUDGE_MODEL,
            messages=[
                {"role": "system", "content": INSTRUCTIONS},
                {"role": "user", "content": final_user_text(task.context.events)},
            ],
            max_tokens=token_budget,
            temperature=0.0,
            extra_body={"reasoning_effort": PACKET_JUDGE_EFFORT},
        )
        choice = reply.choices[0]
        program = parse_oracle_program(choice.message.content) if choice.finish_reason == "stop" else None
        result = "parsed" if program else "truncated" if choice.finish_reason == "length" else "no_program"
        print("P1_NATIVE_STDIO_ORACLE", result, token_budget, PACKET_JUDGE_EFFORT, flush=True)
        if result != "truncated":
            return program
    return None


async def oracle_programs(selected):
    permits = asyncio.Semaphore(CANARY_INPUTS)
    async with AsyncOpenAI(base_url=PACKET_JUDGE_URL, api_key=require_secret("TOGETHER_API_KEY")) as client:
        async def bounded_oracle(task):
            async with permits:
                return await oracle_program(client, task)

        return await asyncio.gather(*(bounded_oracle(task) for _, task, _ in selected))


def controlled_task(task, program, public_output):
    answer = inline_resource(CANONICAL_REPLY, program.encode())
    task = task.model_copy(update={"resources": task.resources.model_copy(update={"oracle": (answer,)})})
    controls = (
        Control(Candidate(program), RewardBand(Outcome.GRADED, reward_min=1), ControlKind.POSITIVE),
        Control(
            Candidate(f"print({public_output!r}, end='')"), RewardBand(Outcome.GRADED, reward_max=0),
            ControlKind.NEGATIVE,
        ),
        Control(Candidate("def ("), RewardBand(Outcome.GRADED, reward_max=0), ControlKind.NEGATIVE),
    )
    return task, controls


def held_inputs(receipt_path, runtime, slots):
    """Revalidate the same source, reference program and tests after a runtime hold."""
    receipt = read(receipt_path)
    if receipt["family"] != FAMILY or receipt["runtime"] != runtime or receipt["packet_sha256"] != FINAL_PACKET_SHA:
        raise ValueError("The native coding checkpoint uses different pins")
    open_slots = iter(reversed(slots))
    for item in receipt["items"]:
        if item["terminal"] != Terminal.HELD:
            continue
        slot = next(open_slots, None)
        if slot is None:
            return
        evidence = StoragePath(item["seed_evidence"])
        if sha256(evidence.read_bytes()).hexdigest() != item["seed_sha256"]:
            raise ValueError("The native coding source differs from its checkpoint")
        piece = WORKPIECE.validate_json(StoragePath(item["workpiece"]).read_bytes())
        if piece.terminal is not Terminal.HELD or piece.submission is None:
            raise ValueError("The requested coding replay is no longer held")
        task = TaskSpec.model_validate_json(StoragePath(item["input"]).read_bytes())
        if not isinstance(task.grader, VerifyitGrader) or not isinstance(verifyit_spec(task.grader), StdioSpec):
            raise ValueError("The held coding input does not use VerifyIt stdio")
        require_same_task(piece.submission.task, task)
        controls = source_controls(item["input"], task)
        if controls != piece.submission.controls:
            raise ValueError("The native coding controls differ from their checkpoint")
        key, status = slot
        yield DirectInput(
            key, status, item["proposal"], status, str(evidence), item["seed_sha256"], item["stratum"], task, controls,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("runtime")
    parser.add_argument("manifest", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--screen", action="store_true")
    mode.add_argument("--replay-held", type=StoragePath)
    mode.add_argument("--scale-from", type=StoragePath, help="Published, fully screened native canary receipt")
    args = parser.parse_args()
    pilot = args.root / "p1/fresh-v11"
    if read(pilot / "launch.json")["packet_sha256"] != FINAL_PACKET_SHA:
        raise ValueError("Native coding validation requires the approved pilot")
    if args.screen:
        publish_screened_direct(pilot, args.output, args.runtime, FAMILY)
        return
    excluded = effective_slots(pilot / "chat")
    slots = [(key, status) for key, status in abandoned_slots(args.root, FAMILY) if status not in excluded]
    if not slots:
        return
    if args.replay_held:
        inputs = tuple(held_inputs(args.replay_held, args.runtime, slots))
        if not inputs:
            raise ValueError("No held coding canary inputs remain eligible for replay")
        run_materialization(args.root, args.output, args.runtime, FAMILY, spare_slots=len(inputs), refill_inputs=inputs)
        return
    if args.scale_from:
        canary = read(args.scale_from)
        if (
            canary["runtime"] != args.runtime
            or canary["packet_sha256"] != FINAL_PACKET_SHA
            or any(row.get("l2_verdict") != "INDEPENDENT" for row in canary["items"])
        ):
            raise ValueError("Native coding scale requires a screened canary on identical pins")
        verify_published_canary(
            args.scale_from, FAMILY,
            {row["final_digest"] for row in excluded.values() if row.get("family") == FAMILY and row.get("final_digest")},
        )
    slots = slots[:SCALE_INPUTS if args.scale_from else CANARY_INPUTS]
    used = used_sources(args.root, FAMILY)
    native = pilot / "direct-materialization" / FAMILY
    for receipt in (native / "*/oracle-source.json").glob():
        if receipt.parent != args.output:
            used.update(row["seed_id"] for row in read(receipt).get("references", ()))
    refill = pilot / "reauthor/refill-1405"
    for sample in (refill / f"{FAMILY}*/writer/{FAMILY}/rendered-sample.json").glob():
        used.update(row["seed_id"] for row in read(sample))
    rows = [
        row for row in qualified_seed_rows(args.manifest, FAMILY)
        if row["source_id"] == SOURCE and row["seed_id"] not in used and not CONTACT_EMAIL.search(row["text"])
    ]
    selected = []
    for seed, source in pinned_tasks(rows):
        if candidate := chat_task(source, seed["seed_id"][:24]):
            selected.append((seed, *candidate))
        if len(selected) == len(slots):
            break
    print("P1_NATIVE_STDIO_ELIGIBLE", len(rows), len(selected), flush=True)
    if not selected:
        return
    programs = asyncio.run(oracle_programs(selected))
    built = [
        (row, *controlled_task(task, program, sample))
        for (row, task, sample), program in zip(selected, programs, strict=True) if program
    ]
    write(args.output / "oracle-source.json", {
        "provider": "Together", "model": PACKET_JUDGE_MODEL,
        "inputs_selected": len(selected), "inputs_with_reference": len(built),
        "attempt_policy": [
            {"max_tokens": budget, "reasoning_effort": PACKET_JUDGE_EFFORT} for budget in ORACLE_TOKEN_BUDGETS
        ],
        "references": [
            {"seed_id": row["seed_id"], "parsed": program is not None}
            for (row, _, _), program in zip(selected, programs, strict=True)
        ],
    })
    if not built:
        print("P1_NATIVE_STDIO_NO_REFERENCE", len(selected), flush=True)
        return
    writer = args.output / "writer"
    rendered, seeds = render_proposals(FAMILY, [authoring_record(row) for row, _, _ in built], INSTRUCTIONS, output=writer)
    seal_proposals(FAMILY, writer / FAMILY, rendered, seeds, set(), primary_count=len(built))
    inputs = []
    for (row, task, controls), (key, status), entry in zip(built, slots[:len(built)], rendered, strict=True):
        proposal = entry["proposal"]
        evidence = StoragePath(proposal.removesuffix(".proposal.json") + ".resources/seed/evidence.json")
        inputs.append(DirectInput(
            key, status, proposal, status, str(evidence), sha256(evidence.read_bytes()).hexdigest(),
            row["category"], task, controls,
        ))
    run_materialization(
        args.root, args.output, args.runtime, FAMILY, spare_slots=min(CANARY_SLOTS, len(inputs)),
        canary_receipt=args.scale_from, refill_inputs=tuple(inputs),
    )


if __name__ == "__main__":
    main()
