# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import random
import string
from pathlib import Path

import pytest
from levanter.tokenizers import load_tokenizer
from rolloutengine.chat_template import MARIN_CHAT_TEMPLATE
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from . import release_native, release_repair, release_risk
from .release_direct import Assessment
from .release_distill import (
    Arm,
    ModeAssignment,
    assign_modes,
    balanced,
    box_focus_template,
    calculator_rows,
    calculator_work,
    check_terse_coverage,
    direct_gsm_rows,
    framed_rows,
    marker_mask_template,
    mode_pair,
    paired_only,
    repeat_short_solutions,
    repeated_span,
    shorter_thinking_rows,
    with_direct_start,
    with_final_cue,
)
from .release_meter import END_THINK, START_THINK


def test_quartiles_are_defined_before_filtering_and_keep_scarce_long_questions():
    rows = [Assessment(i, "usable", {"id": i}) for i in range(16)]
    for i in (12, 13, 14):
        rows[i] = Assessment(i, "cutoff")
    selected, counts = balanced(rows, 10, "test")
    assert counts == [3, 3, 3, 1]
    ids = {item["id"] for item in selected}
    assert 15 in ids and not ids.intersection({12, 13, 14})
    assert len(ids) == 10
    with pytest.raises(ValueError, match="Not enough"):
        balanced(rows, 14, "test")


def test_repetition_filter_counts_nonadjacent_spans():
    phrase = list(range(12))
    ids = [token for gap in range(5) for token in [*phrase, 100 + gap]]
    assert repeated_span(ids)
    assert not repeated_span(ids[:-2])


def test_mode_pair_separates_the_final_box_and_preserves_the_same_work():
    question = {"role": "user", "content": "How many wheels do three cars have?"}
    work = "Each car has four wheels. Three cars have 3 * 4 = 12 wheels."
    answer = r"\boxed{12}"
    original = {"role": "assistant", "content": work + "\nFinal answer: " + answer}
    pair = mode_pair({"messages": [question, original]})
    assert pair is not None
    thinking, direct = pair
    assert thinking["chat_template_kwargs"]["enable_thinking"]
    assert thinking["messages"] == [question, {"role": "assistant", "reasoning_content": work, "content": answer}]
    assert not direct["chat_template_kwargs"]["enable_thinking"]
    assert direct["messages"] == [question, {"role": "assistant", "content": work + "\n" + answer}]
    assert mode_pair(thinking) == pair


def test_mode_pair_excludes_direct_answers_without_work():
    question = {"role": "user", "content": "How many wheels do three cars have?"}
    assert mode_pair({"messages": [question, {"role": "assistant", "content": r"\boxed{12}"}]}) is None


def test_coverage_gain_cannot_hide_higher_joint_token_use():
    missing = Assessment(10, "cutoff")
    original = Assessment(10, "usable", {"id": 1}, 100)
    shorter = Assessment(10, "usable", {"id": 1}, 85)
    new = Assessment(10, "usable", {"id": 2}, 30)
    check_terse_coverage([original, missing], [shorter, new], 2)
    with pytest.raises(ValueError, match="Insufficient usable"):
        check_terse_coverage([original, missing], [shorter, missing], 2)
    with pytest.raises(ValueError, match="No token savings"):
        check_terse_coverage([shorter, missing], [original, new], 2)


def test_framing_only_changes_paired_thinking_work():
    question = {"role": "user", "content": "How many feet in two yards?"}
    work = "2 * 3 = 6"
    reply = {"role": "assistant", "reasoning_content": work, "content": r"\boxed{6}"}
    pair = mode_pair({"messages": [question, reply]})
    assert pair is not None
    thinking, direct = pair
    general = dict(thinking, messages=[dict(question, content="Explain the units."), reply])
    rows = framed_rows([direct, general, thinking])
    assert rows == [
        direct,
        general,
        dict(thinking, messages=[question, dict(reply, reasoning_content="<work>\n2 * 3 = 6\n</work>")]),
    ]
    assert reply["reasoning_content"] == work
    with pytest.raises(ValueError, match="Mismatched"):
        framed_rows([dict(thinking, messages=[question, dict(reply, reasoning_content="other")]), direct])


def test_direct_gsm_changes_only_the_derivation_and_preserves_screened_box():
    question = {"role": "user", "content": "How many wheels do three cars have?"}
    reply = {"role": "assistant", "reasoning_content": "3 * 4 = 12", "content": r"\boxed{12.0}"}
    pair = mode_pair({"messages": [question, reply]})
    assert pair is not None
    thinking, direct = pair
    algebra = dict(direct, messages=[dict(question, content="Compute 3 times 4."), direct["messages"][1]])
    refs = {question["content"]: "Three cars have four wheels each, so 3 * 4 = 12 wheels.\nThe answer is 12."}
    rows = direct_gsm_rows([direct, algebra, thinking], refs)
    assert (
        rows[0]["messages"][1]["content"]
        == "Three cars have four wheels each, so 3 * 4 = 12 wheels.\n" + reply["content"]
    )
    assert rows[1:] == [algebra, thinking]
    assert direct["messages"][1]["content"] == "3 * 4 = 12\n" + reply["content"]


def test_shortest_verified_work_stays_with_its_question_and_mode():
    def example(question: str, work: str, answer: int) -> dict:
        return {
            "messages": [
                {"role": "user", "content": question},
                {"role": "assistant", "reasoning_content": work, "content": rf"\boxed{{{answer}}}"},
            ]
        }

    pair = mode_pair(example("Two dozen eggs?", "Two dozen eggs contain two groups of twelve, giving 24 eggs.", 24))
    assert pair is not None
    thinking, direct = pair
    other = dict(thinking, messages=example("Another question", "A different solution.", 24)["messages"])
    alternatives = [
        example("Another question", "short", 24),
        example("Two dozen eggs?", "2*2", 4),
        example("Two dozen eggs?", "12 + 12 = 24", 24),
        example("Two dozen eggs?", "Two groups of 12 give 24.", 24),
    ]
    rows = shorter_thinking_rows([thinking, other, direct], alternatives, lambda text: list(text.encode()))
    assert rows[0]["messages"][1]["reasoning_content"] == "12 + 12 = 24"
    assert rows[1:] == [other, direct]
    assert thinking["messages"][1]["reasoning_content"].startswith("Two dozen")


def test_paired_only_retains_both_modes_in_their_original_order():
    def row(prompt: str, enabled: bool) -> dict:
        return {"messages": [{"role": "user", "content": prompt}], "chat_template_kwargs": {"enable_thinking": enabled}}

    rows = [row("a", True), row("b", False), row("c", True), row("b", True), row("a", False)]
    assert paired_only(rows) == [rows[0], rows[1], rows[3], rows[4]]


def test_transition_leaves_the_direct_turn_and_final_box_unchanged():
    question = {"role": "user", "content": "How many minutes in three hours?"}
    reply = {"role": "assistant", "reasoning_content": "3 * 60 = 180", "content": r"\boxed{180}"}
    pair = mode_pair({"messages": [question, reply]})
    assert pair is not None
    thinking, direct = pair
    changed = with_final_cue(thinking, Arm.FINAL_CUE)
    assert changed["messages"][1]["reasoning_content"] == "3 * 60 = 180\nReady to give the final answer."
    assert changed["messages"][1]["content"] == reply["content"]
    assert reply["reasoning_content"] == "3 * 60 = 180"
    assert with_final_cue(direct, Arm.FINAL_CUE)["messages"][1]["content"] == "3 * 60 = 180\n" + reply["content"]


def test_direct_heading_preserves_multiline_work_and_leaves_thinking_unmarked():
    question = {"role": "user", "content": "What is half of one third?"}
    reply = {"role": "assistant", "reasoning_content": "2 * 3 = 6\n1 / 6", "content": r"\boxed{\frac{1}{6}}"}
    pair = mode_pair({"messages": [question, reply]})
    assert pair is not None
    thinking, direct = pair
    changed = with_direct_start(direct)
    assert changed["messages"][1]["content"] == "Solution:\n2 * 3 = 6\n1 / 6\n" + reply["content"]
    assert direct["messages"][1]["content"].startswith("2 * 3")
    assert with_direct_start(thinking)["messages"] == [question, reply]


def test_single_mode_selects_once_per_prompt_and_balances_within_length_groups():
    def candidate(index: int, work: str) -> Assessment:
        user = {"role": "user", "content": f"question {index}"}
        reply = {"role": "assistant", "reasoning_content": work, "content": r"\boxed{6}"}
        return Assessment(index, "usable", {"messages": [user, reply]})

    pool = [candidate(i, "2 + 4 = 6" if i % 3 else "Two plus four is six.") for i in range(12)]
    pool.append(candidate(0, "2+4=6"))
    currency = {
        "role": "assistant",
        "content": r"The total cost is six dollars after adding the two prices. \boxed{\$6}",
    }
    pool.append(Assessment(0, "usable", {"messages": [{"role": "user", "content": "currency"}, currency]}))
    rows = assign_modes(pool, 8, lambda text: list(text.encode()), random.Random(23), ModeAssignment.BALANCED)
    for assignment in (ModeAssignment.THINKING, ModeAssignment.DIRECT):
        fixed = assign_modes(pool, 8, lambda text: list(text.encode()), random.Random(23), assignment)
        for control, row in zip(rows, fixed, strict=True):
            assert row["messages"][0] == control["messages"][0]
            control_reply = control["messages"][1]
            work = control_reply.get("reasoning_content", control_reply["content"].splitlines()[0])
            reply = row["messages"][1]
            if assignment == ModeAssignment.THINKING:
                assert row["chat_template_kwargs"]["enable_thinking"]
                assert reply["reasoning_content"] == work
                assert reply["content"] == r"\boxed{6}"
            else:
                assert not row["chat_template_kwargs"]["enable_thinking"]
                assert reply == {"role": "assistant", "content": work + "\n" + r"\boxed{6}"}
    prompts = {row["messages"][0]["content"] for row in rows}
    assert prompts == {f"question {i}" for i in (0, 1, 4, 5, 7, 8, 10, 11)}
    for i in range(0, 8, 2):
        assert {row["chat_template_kwargs"]["enable_thinking"] for row in rows[i : i + 2]} == {False, True}
    first = rows[0]["messages"][1]
    assert first.get("reasoning_content", first["content"].splitlines()[0]) == "2+4=6"
    with pytest.raises(ValueError, match="unique usable solutions"):
        assign_modes(pool * 2, 16, lambda text: list(text.encode()), random.Random(23), ModeAssignment.BALANCED)


@pytest.mark.parametrize(
    ("arm", "transition"),
    [
        (Arm.INNER_BOX, "\n" + r"\boxed{\frac{1}{6}}"),
        (Arm.BOX_PERIOD, "\n" + r"\boxed{\frac{1}{6}}."),
        (Arm.INLINE_BOX, r" The answer is \boxed{\frac{1}{6}}."),
        (Arm.MATH_SPAN, "\n" + r"\(\frac{1}{6}\)."),
    ],
)
def test_thinking_transition_preserves_the_final_box_and_direct_solution(arm: Arm, transition: str):
    question = {"role": "user", "content": "Half of a third?"}
    work = "1/2 * 1/3 = 1/6"
    box = r"\boxed{\frac{1}{6}}"
    reply = {"role": "assistant", "reasoning_content": work, "content": box}
    pair = mode_pair({"messages": [question, reply]})
    assert pair is not None
    thinking, direct = pair
    changed = with_final_cue(thinking, arm)
    assert changed["messages"] == [question, dict(reply, reasoning_content=work + transition)]
    assert reply["reasoning_content"] == work
    assert with_final_cue(direct, arm)["messages"][1]["content"] == work + "\n" + box


def marker_tokenizer(tmp_path: Path):
    vocab = {word: i for i, word in enumerate(["[UNK]", "derive", "result", "question", r"\boxed{6}", r"\boxed{6}."])}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.add_special_tokens(["<|start_think|>", "<|end_think|>", "<|eot_id|>"])
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    return load_tokenizer(str(tmp_path))


def test_direct_repair_keeps_work_but_only_supervises_the_answer_and_end(tmp_path: Path):
    # The space before the box belongs to the supervised span.
    vocab = {char: i for i, char in enumerate(string.printable)}
    tokenizer = Tokenizer(models.BPE(vocab, []))
    tokenizer.decoder = decoders.Fuse()
    tokenizer.add_special_tokens(["<|start_think|>", "<|end_think|>", "<|eot_id|>"])
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    tok = load_tokenizer(str(tmp_path))
    work = tok.encode("derive result.", add_special_tokens=False)
    answer = tok.encode(r"\boxed{6}", add_special_tokens=False)
    ids = [*work, END_THINK, *answer, release_native.TURN_END]
    repaired = release_repair.candidate(ids, "gsm", tok)
    assert repaired is not None
    assert repaired.tokens[: repaired.loss_start] == work
    reply = repaired.row["messages"][-1]
    assert reply["content"] == r"derive result. \boxed{6}"
    chat = [{"role": "user", "content": "question"}, reply]
    masked = tok.apply_chat_template_with_masks(
        [chat], chat_template=repaired.row["chat_template_kwargs"]["chat_template"]
    )
    assert (
        masked["input_ids"] == tok.apply_chat_template_with_masks([chat], chat_template=MARIN_CHAT_TEMPLATE)["input_ids"]
    )
    pairs = zip(masked["input_ids"][0], masked["assistant_masks"][0], strict=True)
    assert tok.decode([i for i, flag in pairs if flag]) == r" \boxed{6}<|eot_id|>"
    assert release_repair.candidate([START_THINK, *ids], "gsm", tok) is None


def test_box_focus_preserves_both_modes_and_masks_only_work(tmp_path: Path):
    tok = marker_tokenizer(tmp_path)
    question = {"role": "user", "content": "question"}
    answer = r"\boxed{6}"
    work = "derive\nresult\n" + answer
    turns = [
        [question, {"role": "assistant", "reasoning_content": work + ".", "content": answer}],
        [question, {"role": "assistant", "content": work}],
    ]
    control = tok.apply_chat_template_with_masks(turns, chat_template=MARIN_CHAT_TEMPLATE)
    masked = tok.apply_chat_template_with_masks(turns, chat_template=box_focus_template())
    assert masked["input_ids"] == control["input_ids"]
    expected = [
        ["<|start_think|>", answer + ".", "<|end_think|>", answer, "<|eot_id|>"],
        [answer, "<|eot_id|>"],
    ]
    for ids, mask, wanted in zip(masked["input_ids"], masked["assistant_masks"], expected, strict=True):
        assert [tok.decode([i]) for i, flag in zip(ids, mask, strict=True) if flag] == wanted


@pytest.mark.parametrize(
    ("arm", "expected"),
    [
        (Arm.ANSWER_LINE, "1/2 * 1/3\n= 1/6\nAnswer: " + r"\boxed{\frac{1}{6}}"),
        (Arm.PLAIN_ANSWER, "1/2 * 1/3\n= 1/6\nAnswer: " + r"\frac{1}{6}"),
        (Arm.DIRECT_SPACE, "1/2 * 1/3\n= 1/6 " + r"\boxed{\frac{1}{6}}"),
        (Arm.BARE_BOX, r"\boxed{\frac{1}{6}}"),
    ],
)
def test_direct_formats_preserve_nested_braces_and_thinking_targets(arm: Arm, expected: str):
    question = {"role": "user", "content": "Half of a third?"}
    work = "1/2 * 1/3\n= 1/6"
    box = r"\boxed{\frac{1}{6}}"
    reply = {"role": "assistant", "reasoning_content": work, "content": box}
    pair = mode_pair({"messages": [question, reply]})
    assert pair is not None
    thinking, direct = pair
    changed = with_final_cue(direct, arm)
    assert changed["messages"] == [question, {"role": "assistant", "content": expected}]
    assert direct["messages"][1]["content"] == work + "\n" + box
    assert with_final_cue(thinking, arm) == with_final_cue(thinking, Arm.BOX_PERIOD)


@pytest.mark.parametrize(
    ("assignment", "fixed_mode", "thinking_per_group"),
    [(ModeAssignment.QUARTER, ModeAssignment.DIRECT, 2), (ModeAssignment.THREE_QUARTER, ModeAssignment.THINKING, 6)],
)
def test_mode_mix_keeps_control_selection_and_shuffle_in_each_quartile(
    assignment: ModeAssignment, fixed_mode: ModeAssignment, thinking_per_group: int
):
    pool = [
        Assessment(
            i,
            "usable",
            {
                "messages": [
                    {"role": "user", "content": f"question {i}"},
                    {"role": "assistant", "reasoning_content": f"{i} + 1", "content": rf"\boxed{{{i+1}}}"},
                ]
            },
        )
        for i in range(32)
    ]

    def select(assignment: ModeAssignment) -> list[dict]:
        rng = random.Random(23)
        rows = assign_modes(pool, 32, lambda text: list(text.encode()), rng, assignment)
        rng.shuffle(rows)
        return rows

    control = select(ModeAssignment.BALANCED)
    fixed = select(fixed_mode)
    mixture = select(assignment)
    counts = [0] * 4
    for row, original, alternate in zip(mixture, control, fixed, strict=True):
        thinking = row["chat_template_kwargs"]["enable_thinking"]
        assert row in (original, alternate)
        index = int(row["messages"][0]["content"].split()[-1])
        counts[index // 8] += int(thinking)
    assert counts == [thinking_per_group] * 4


@pytest.mark.parametrize(
    ("arm", "expected"),
    [
        (Arm.MASK_MARKERS, ["derive", "result", "<|eot_id|>"]),
        (Arm.MASK_CLOSE, ["<|start_think|>", "derive", "result", "<|eot_id|>"]),
    ],
)
def test_marker_mask_preserves_input_and_both_supervised_spans(tmp_path: Path, arm: Arm, expected: list[str]):
    tok = marker_tokenizer(tmp_path)
    question = {"role": "user", "content": "question"}
    reply = {"role": "assistant", "content": "result"}
    turns = [[question, dict(reply, reasoning_content="derive")], [question, reply]]
    control = tok.apply_chat_template_with_masks(turns, chat_template=MARIN_CHAT_TEMPLATE)
    masked = tok.apply_chat_template_with_masks(turns, chat_template=marker_mask_template(arm))
    assert masked["input_ids"] == control["input_ids"]
    assert masked["assistant_masks"][1] == control["assistant_masks"][1]
    ids = masked["input_ids"][0]
    assert [tok.decode([i]) for i, flag in zip(ids, masked["assistant_masks"][0], strict=True) if flag] == expected


def test_repeated_solutions_follow_mode_when_neighboring_pairs_reverse_order():
    rows = [
        {"chat_template_kwargs": {"enable_thinking": mode}, "length": i}
        for i, mode in enumerate([True, False, False, True, True, False, False, True])
    ]
    sampled = repeat_short_solutions(rows)
    assert [row["length"] for row in sampled] == [0, 1, 2, 3, 4, 5, 1, 0]
    with pytest.raises(ValueError, match="four equal"):
        repeat_short_solutions(rows[:-1])


def test_calculator_keeps_exact_decimal_steps_and_both_answer_formats():
    annotation = "cost <<0.1+0.2=0.3>> total <<0.3*10=3>>\n#### 3"
    work = "Take the sum of the two prices and multiply by ten."
    question = {"role": "user", "content": "What was the total?"}
    box = r"\boxed{3}"
    row = {"messages": [question, {"role": "assistant", "reasoning_content": work, "content": box}]}
    pair = mode_pair(row)
    assert pair is not None
    rows = [with_final_cue(r, Arm.BOX_PERIOD) for r in pair]
    thinking, direct = calculator_rows(rows, {question["content"]: annotation}, lambda text: list(text.encode()))
    steps = "0.1+0.2=0.3\n0.3*10=3\n"
    assert thinking["messages"][1] == {"role": "assistant", "reasoning_content": steps + box + ".", "content": box}
    assert direct["messages"][1] == {"role": "assistant", "content": steps + box}
    assert calculator_rows(rows, {question["content"]: annotation}, lambda text: [0]) == rows


@pytest.mark.parametrize("steps", ["<<1+1=4>><<4-1=3>>", "<<1/0=3>>", "<<1+1=2>>", "<<2**0+2=3>>", "<<2+1=3>><<"])
def test_calculator_rejects_corrupt_incomplete_or_unsupported_sequences(steps):
    assert calculator_work(steps + "\n#### 3", "3") is None


def test_risk_selection_requires_a_wrong_answer_and_normalizes_by_exposure():
    history = {
        "often_seen": release_risk.History(total=100, wrong=6),
        "rare": release_risk.History(total=10, wrong=1),
        "mixed": release_risk.History(total=20, wrong=1, direct_faults=2),
        "faults_only": release_risk.History(total=10, direct_faults=5),
    }
    assert release_risk.ranked_keys(list(history), history) == ["mixed", "rare", "often_seen"]
