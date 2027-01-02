# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from p1_arc_fresh_capacity import certify


def test_fresh_screen_declines_held_out_grids_even_when_the_answer_is_reproducible():
    examples = [
        (((0, 0, 1), (1, 1, 0)), ((1, 1, 0), (0, 0, 1))),
        (((0, 1, 1), (0, 1, 0)), ((1, 0, 0), (1, 0, 1))),
        (((0, 0, 0), (0, 1, 0)), ((1, 1, 1), (1, 0, 1))),
    ]
    puzzle = ((1, 0, 0), (0, 0, 0))
    answer = ((0, 1, 1), (1, 1, 1))
    witnesses, decline = certify(examples, puzzle, answer, set())
    assert witnesses and decline is None
    for held_out_grid in (examples[0][0], examples[1][1], puzzle, answer):
        assert certify(examples, puzzle, answer, {held_out_grid}) == ([], "grid_holdout_overlap")


def test_fresh_screen_declines_ambiguous_and_repeated_inputs():
    examples = [
        (((0, 1), (1, 0)), ((0, 1), (1, 0))),
        (((1, 0), (0, 1)), ((1, 0), (0, 1))),
    ]
    puzzle = ((1, 0), (0, 0))
    assert certify(examples, puzzle, puzzle, set()) == ([], "no_unique_witness")
    assert certify([*examples, examples[0]], puzzle, puzzle, set()) == ([], "reused_input")
