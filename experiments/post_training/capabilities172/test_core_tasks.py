# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Independent checks for generated capability questions and their answers."""

import collections
import re

from experiments.post_training.capabilities172.core_tasks import CoreCase, answer_match, cases


def independent_answer(case: CoreCase) -> str:
    """Solve a generated question from its visible text, without its expected field."""
    q = case.question
    if case.domain == "arithmetic":
        numbers = [int(x) for x in re.findall(r"\d+", q)]
        if case.level == 1:
            return str(numbers[0] + numbers[1])
        if case.level == 2:
            return str(numbers[0] + numbers[1] - numbers[2])
        return str((numbers[0] - numbers[1]) * numbers[2] + numbers[3])
    if case.domain == "lookup":
        entries = dict(re.findall(r"([ABCD]\d\d) -> ([ABCD]\d\d)", q))
        word = re.search(r"item (A\d\d)", q).group(1)
        for _ in range(case.level):
            word = entries[word]
        return word
    if case.domain == "ordering":
        word = list(re.search(r"(?:Start with |starting label is )([A-Z]{4})", q).group(1))
        if case.level == 1:
            word.reverse()
        elif case.level == 2:
            word.append(word.pop(0))
            word.reverse()
        else:
            word.reverse()
            word.append(word.pop(0))
            word[0], word[1] = word[1], word[0]
        return "".join(word)
    events = re.findall(r"(\d\d):00 ticket ([KJ]) is set to ([A-Z]+)", q)
    return max((int(hour), color) for hour, ticket, color in events if ticket == "K")[1]


def test_questions_have_independently_verified_unique_answers():
    for split, expected_count in (("dev", 12), ("heldout", 24)):
        panel = cases(split)
        assert len({case.case_id for case in panel}) == expected_count * 12
        assert len({case.question for case in panel}) == expected_count * 12
        assert set(collections.Counter((case.domain, case.level) for case in panel).values()) == {expected_count}
        for case in panel:
            assert case.question.endswith("?")
            assert independent_answer(case) == case.expected
            assert case.distractor != case.expected
            assert answer_match(case, case.expected)
            assert not answer_match(case, case.distractor)


def input_signature(case: CoreCase):
    if case.domain == "arithmetic":
        return tuple(re.findall(r"\d+", case.question))
    if case.domain == "ordering":
        return re.search(r"(?:Start with |starting label is )([A-Z]{4})", case.question).group(1)
    if case.domain == "timeline":
        return tuple(sorted(re.findall(r"(\d\d):00 ticket ([KJ]) is set to ([A-Z]+)", case.question)))
    return tuple(sorted(re.findall(r"([ABCD]\d\d) -> ([ABCD]\d\d)", case.question)))


def test_development_and_heldout_inputs_do_not_overlap():
    dev, heldout = cases("dev"), cases("heldout")
    for domain in ("arithmetic", "ordering", "timeline", "lookup"):
        for level in (1, 2, 3):

            dev_input = {input_signature(c) for c in dev if c.domain == domain and c.level == level}
            heldout_input = {input_signature(c) for c in heldout if c.domain == domain and c.level == level}
            assert not dev_input & heldout_input


def test_answer_match_allows_punctuation_but_rejects_prose_and_other_values():
    case = CoreCase("test", "timeline", 1, "What is the value?", "OCHRE", "CORAL")
    for answer in ("OCHRE", "ochre", "(OCHRE)", '"OCHRE".', " OCHRE! "):
        assert answer_match(case, answer)
    for answer in ("", "CORAL", "OCHRE, CORAL", "OCHRE or CORAL", "The answer is OCHRE", "OCHRE1"):
        assert not answer_match(case, answer)
