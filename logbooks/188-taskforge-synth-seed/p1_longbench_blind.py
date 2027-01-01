# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure document-free LongBench solves on an exact packet."""

import argparse
import asyncio
import json
import re
from hashlib import sha256

from iris.cluster.client.job_info import get_job_info
from openai import APIError, AsyncOpenAI
from overlap import ngrams
from p1_decon import read, write
from p1_grader_audit import current_workpiece
from p1_grader_probes import PACKET_JUDGE_EFFORT, PACKET_JUDGE_MODEL, PACKET_JUDGE_URL
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import require_secret
from taskcompendium.models import TaskSpec, VerifyitGrader, verifyit_spec
from taskcompendium.submission import final_user_text
from taskforge.stages.quality import CHOICES, read_choices, visible_text
from verifyit.spec import McqSpec

V9_SHA = "ce5f21ecd374ca3794a53c58da97256fad5938ef644399f37bda70227184c98d"
SAMPLES = 5
BLIND_SOLVE_LIMIT = 3
BOX = re.compile(r"\s*\\boxed\{\s*([A-D])\s*\}\s*")
PARAGRAPH = re.compile(r"\n[ \t]*\n")
QUESTION = re.compile(r"\?|\b(?:which|what|how|identify|select|determine|find|choose)\b", re.IGNORECASE)
INSTRUCTIONS = (
    "Choose the most likely correct option using the question and options below and your general knowledge. "
    "The source document is unavailable. Always choose exactly one option. "
    r"Reply only with its letter in \boxed{}."
)


def question_only(prompt: str, source: str) -> str:
    """Keep the last actual question paragraph and its four visible options."""
    matches = list(CHOICES.finditer(prompt))
    if len(matches) < 4:
        raise ValueError("Cannot locate four visible answer options")
    options = matches[-4:]
    if tuple(match[1] or match[2] for match in options) != tuple("ABCD"):
        raise ValueError("The final option block is not ordered A to D")
    prefix = prompt[: options[0].start()].strip()
    if (document := source.strip()) and document in prefix:
        prefix = prefix.rsplit(document, 1)[-1].strip()
    paragraphs = [text.strip() for text in PARAGRAPH.split(prefix) if text.strip()]
    candidates = []
    if paragraphs:
        candidates.append(paragraphs[-1])
        candidates.append(paragraphs[-1].splitlines()[-1].strip())
    source_shingles = set(ngrams(source))
    choices = [match[3].strip() for match in options]
    if any(source_shingles.intersection(ngrams(choice)) for choice in choices):
        raise ValueError("Cannot run a document-free control on options that reproduce the source")
    for stem in dict.fromkeys(candidates):
        if len(stem) <= 3500 and QUESTION.search(stem) and not source_shingles.intersection(ngrams(stem)):
            return "\n".join(
                [stem, "", *(f"{letter}. {choice}" for letter, choice in zip("ABCD", choices, strict=True))]
            )
    raise ValueError("Cannot isolate the final question without its source")


async def sample_choice(client: AsyncOpenAI, question: str) -> str | None:
    """Return one valid independent answer and retry a malformed completion."""
    for attempt in range(3):
        try:
            response = await client.chat.completions.create(
                model=PACKET_JUDGE_MODEL,
                messages=[
                    {"role": "system", "content": INSTRUCTIONS},
                    {"role": "user", "content": question},
                ],
                max_tokens=8192,
                temperature=1.0,
                extra_body={"reasoning_effort": PACKET_JUDGE_EFFORT},
            )
        except APIError as error:
            print("R7_BLIND_TRANSPORT", type(error).__name__, flush=True)
            continue
        if match := BOX.fullmatch(response.choices[0].message.content or ""):
            return match[1]
    return None


async def task_control(client: AsyncOpenAI, task: TaskSpec, source: str, digest: str) -> dict:
    """Bind five document-free solves to a fresh full-context LongBench draft."""
    receipt = {
        "submission_sha256": digest,
        "model": PACKET_JUDGE_MODEL,
        "provider": "Together",
        "effort": PACKET_JUDGE_EFFORT,
        "temperature": 1.0,
        "trials": SAMPLES,
        "choices": [],
        "correct": None,
    }
    if not isinstance(task.grader, VerifyitGrader) or task.grader.placement is not None:
        return {**receipt, "status": "invalid_verifier"}
    spec = verifyit_spec(task.grader)
    if not isinstance(spec, McqSpec) or spec.options != 4 or not spec.require_single_answer:
        return {**receipt, "status": "invalid_verifier"}
    visible_choices = read_choices(task)
    if visible_choices is None or not visible_choices.valid:
        return {**receipt, "status": "invalid_visible_choices"}
    source = source.strip()
    if not source or not any(source in text for _, text in visible_text(task)):
        return {**receipt, "status": "missing_document"}
    try:
        question = question_only(final_user_text(task.context.events), source)
    except ValueError:
        return {**receipt, "status": "question_extraction_failed"}
    choices = await asyncio.gather(*(sample_choice(client, question) for _ in range(SAMPLES)))
    return {
        **receipt,
        "question_sha256": sha256(question.encode()).hexdigest(),
        "choices": choices,
        "correct": choices.count(visible_choices.key) if all(choices) else None,
        "status": "graded" if all(choices) else "incomplete",
    }


async def measure(p1: StoragePath, output: StoragePath) -> None:
    job = get_job_info()
    if job is None:
        raise RuntimeError("Document-free solving requires in-region Iris")
    audit = p1 / "human-audit"
    raw = (audit / "review-bundle-v9.json").read_bytes()
    if sha256(raw).hexdigest() != V9_SHA:
        raise ValueError("The LongBench cohort differs from the pinned V9 packet")
    rows = [row for row in json.loads(raw) if row["family"] == "longbench-v2"]
    index = read(audit / "review-unblinding-key-v9.json")
    async with AsyncOpenAI(base_url=PACKET_JUDGE_URL, api_key=require_secret("TOGETHER_API_KEY")) as client:
        for row in rows[job.task_index :: job.num_tasks]:
            identifier = row["blinded_id"]
            entry = index[identifier]
            task = current_workpiece(entry).submission.task
            spec = verifyit_spec(task.grader)
            if not isinstance(spec, McqSpec):
                raise ValueError("Blind LongBench scoring requires an MCQ contract")
            seed = StoragePath(entry["proposal"].removesuffix(".proposal.json") + ".resources/seed/evidence.json")
            source = read(seed)["document"]
            path = output / f"{identifier}.json"
            if path.exists() and read(path)["status"] == "graded":
                continue
            receipt = {
                "submission_sha256": entry["final_digest"],
                "model": PACKET_JUDGE_MODEL,
                "provider": "Together",
                "effort": PACKET_JUDGE_EFFORT,
                "temperature": 1.0,
                "trials": SAMPLES,
            }
            try:
                question = question_only(final_user_text(task.context.events), source)
            except ValueError:
                receipt.update(status="question_extraction_failed", choices=[], correct=None)
            else:
                choices = await asyncio.gather(*(sample_choice(client, question) for _ in range(SAMPLES)))
                status = "graded" if all(choices) else "incomplete"
                receipt.update(
                    status=status,
                    question_sha256=sha256(question.encode()).hexdigest(),
                    choices=choices,
                    correct=choices.count(spec.expected) if status == "graded" else None,
                )
            write(path, receipt)
            print("R7_BLIND", identifier, receipt["status"], receipt["correct"], flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("p1", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    args = parser.parse_args()
    asyncio.run(measure(args.p1, args.output))


if __name__ == "__main__":
    main()
