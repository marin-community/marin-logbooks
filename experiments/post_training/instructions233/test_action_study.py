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
