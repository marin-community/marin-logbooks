# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from itertools import product

from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from .integrity import first_box_stop, inspect_ids
from .release_meter import END_THINK as C
from .release_meter import START_THINK as O
from .release_meter import count_output


def test_unfinished_and_ambiguous_costs():
    nested = inspect_ids([O, 7, O, 8, C, 9], "stop", True)
    orphan = inspect_ids([7, C, 8, 9], "stop", False)
    unfinished = inspect_ids([O, 7, 8], "length", True)
    assert nested.errors == (2,) and nested.bounds == (0, 3)
    assert orphan.errors == (1,) and orphan.bounds == (0, 3)
    assert unfinished.bounds == (2, 2) and unfinished.usage.unclosed
    assert not any(row.mode_ok for row in (nested, orphan, unfinished))


def test_balanced_can_still_violate_mode():
    assert inspect_ids([O, 1, C, 2], "stop", True).mode_ok
    assert inspect_ids([1, 2], "stop", False).mode_ok
    for ids in ([O, C], [1, O, 2, C], [O, 1, C, O, 2, C]):
        row = inspect_ids(ids, "stop", True)
        assert not row.mode_ok and not row.errors
    assert not inspect_ids([O, 1, C, 2], "stop", False).mode_ok


def test_gap_counts_match_meter_on_all_short_sequences():
    for length in range(1, 7):
        for seq in product((O, C, 1), repeat=length):
            for finish in ("stop", "length"):
                assert inspect_ids(list(seq), finish, True).usage == count_output(list(seq), finish)


def test_first_box_finishes_inside_a_token():
    vocabulary = {r"\boxed{": 0, r"\frac{": 1, "1}{2": 2, "}}.": 3, "tail": 4}
    tok = Tokenizer(WordLevel(vocabulary))
    assert first_box_stop([0, 1, 2, 3, 4, 0, 3], tok) == 4
    assert first_box_stop([0, 1, 2], tok) is None


def test_multiple_pairs_can_coexist_with_other_failures():
    result = inspect_ids([C, O, 4, C, O, 5, C, O, 6], "stop", True)
    assert result.errors == (0,)
    assert result.complete_spans == 2
    assert result.usage.unclosed and not result.mode_ok
    assert result.bounds == (0, 3)
