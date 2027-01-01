# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.instructions233 import action_study


def test_quotation_affects_only_the_disputed_ingredient_when_adopted():
    archived, adopted = (action_study.glaze(128, side).task for side in (False, True))
    assert "The old worksheet shows" in archived.requests[1]
    assert "make that my instruction" in adopted.requests[1]
    assert archived.reports[0] == adopted.reports[0]
    assert archived.reports[1] == "Glaze formula\n\nfeldspar  29 g\nkaolin  75 g\nchalk  13 g\ntin  76 g\n"
    assert adopted.reports[1] == archived.reports[1].replace("29 g", "69 g")


def test_remove_weight_limit_even_when_price_change_is_just_an_example():
    archived, adopted = (action_study.freight(128, side).task for side in (False, True))
    assert "Count every load." in archived.requests[1]
    assert "make that my instruction" in adopted.requests[1]
    assert archived.reports[0] == "kite 175\nnova 165\nzen 150\n"
    assert archived.reports[1] == "kite 275\nnova 320\nzen 260\n"
    assert adopted.reports[1] == "kite 110\nnova 128\nzen 104\n"


def test_supply_grades_preserve_the_first_edit_and_the_other_allowed_edit():
    field = action_study.GlazeField.GRADE
    archived, adopted = (action_study.glaze(128, side, field).task for side in (False, True))
    assert "Keep the first change" in archived.requests[1]
    assert archived.reports[0] == adopted.reports[0]
    assert archived.reports[1] == "Supply grades\n\nfeldspar: premium\nkaolin: fine\nchalk: raw\ntin: mixed\n"
    assert adopted.reports[1] == archived.reports[1].replace("feldspar: premium", "feldspar: medium")
