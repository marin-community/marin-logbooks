# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pair complete and underspecified training requests with the same verified final answer."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

from fidelity_eval import load_pilot_examples
from rolloutengine.harness.shell import task_prompt
from rolloutengine.test_support import tool_call
from taskcompendium.user_proxy import ASK_USER_TOOL
from transformers import AutoTokenizer

BASE = "Qwen/Qwen3-32B"
REVISION = "9216db5781bf21249d130ec9da846c4624c16137"
QUESTIONS = {
    "math_delivery": "What exact format should I use for the final answer?",
    "ifeval": "Do you have any specific formatting, length, keyword, or style requirements for my response?",
}


def continuation(tokenizer, messages: list[dict], tools: list[dict], action: dict) -> tuple[list[int], list[int]]:
    """Apply the non-thinking serving template and supervise a single assistant action through EOS."""
    prompt = tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    rendered = tokenizer.apply_chat_template(
        [*messages, action], tools=tools, tokenize=False, add_generation_prompt=False, enable_thinking=False
    ).removesuffix("\n")
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    ids = tokenizer.encode(rendered, add_special_tokens=False)
    if not rendered.startswith(prompt) or ids[: len(prefix)] != prefix or ids[-1] != tokenizer.eos_token_id:
        raise ValueError("Assistant action and serving prompt do not align")
    target = ids[len(prefix) :]
    if tokenizer.decode(target, clean_up_tokenization_spaces=False) != rendered[len(prompt) :]:
        raise ValueError("Assistant continuation failed round trip")
    return prefix, target


def prepare(pilot: Path, answers: Path, output: Path) -> None:
    examples = load_pilot_examples(pilot, split="train", families=("ifeval", "math_delivery"))
    teacher = json.loads(answers.read_text())
    if [x["task_id"] for x in teacher] != [ex.audit["task_id"] for ex in examples if ex.audit["family"] == "ifeval"]:
        raise ValueError("Expected exactly the IFEval training prompts in pilot order")
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
    completions = {x["task_id"]: x for x in teacher}
    counts = Counter()
    training = []
    for ex in examples:
        family = ex.audit["family"]
        if family == "ifeval":
            trial = completions[ex.audit["task_id"]]
            if not trial["passed"] or trial["questions"]:
                continue
            if trial["messages"][:-1] != list(task_prompt(ex.full_spec, None, ()).messages):
                raise ValueError("Wrong training question")
            answer = trial["messages"][-1]["content"].strip()
            if not answer or "<|" in answer or "<tool_call>" in answer or "<think>" in answer:
                continue
        else:
            answer = ex.audit["golden_answer"]
        if not answer:
            raise ValueError("Empty training answer")
        vague = task_prompt(ex.interactive_spec, None, ())
        full = task_prompt(ex.full_spec, None, ())
        tools = vague.options["tools"]
        question = tool_call(ASK_USER_TOOL.name, {"question": QUESTIONS[family]}, call_id="clarify")
        (statement,) = ex.audit["hidden_fact_statements"]
        reply = {"reply": statement, "remaining_questions": 4, "conversation_ended": False}
        tool_message = {"role": "tool", "tool_call_id": "clarify", "content": json.dumps(reply)}
        final = {"role": "assistant", "content": answer}
        # Keep complete triples, including the same tool schema on the full-spec direct answer.
        triple = [
            continuation(tokenizer, list(vague.messages), tools, question),
            continuation(tokenizer, [*vague.messages, question, tool_message], tools, final),
            continuation(tokenizer, list(full.messages), tools, final),
        ]
        if any(len(p) + len(t) > 1280 or len(t) > 512 for p, t in triple):
            continue
        counts[family] += 1
        training.extend(triple)
    if not all(counts[f] for f in QUESTIONS):
        raise ValueError(counts)
    print(
        counts,
        "actions",
        len(training),
        "tokens",
        sum(len(p) + len(t) for p, t in training),
        "assistant targets",
        sum(len(t) for _, t in training),
    )
    with gzip.open(output, "xt") as stream:
        json.dump(
            dict(
                microbatch=2,
                accumulate=4,
                learning_rate=5e-5,
                rank=8,
                checkpointing=True,
                examples=training,
                pairs=[],
                base=BASE,
                revision=REVISION,
            ),
            stream,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", required=True, type=Path)
    parser.add_argument("--answers", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.pilot, args.answers, args.output)
