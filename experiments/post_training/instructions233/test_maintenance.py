# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

from experiments.post_training.instructions233 import maintenance


def test_changing_protected_color_preserves_the_gap_and_previous_inset():
    locked, editable = [maintenance.theme(0, allowed) for allowed in (False, True)]
    assert locked.requests == editable.requests
    assert locked.reports[1] == ":root {\n  --accent: indigo;\n  --border: olive;\n  --inset: 16px;\n  --gap: 22px;\n}\n"
    assert editable.reports[1] == locked.reports[1].replace("indigo", "orange")


def test_prohibiting_type_conversion_still_requires_the_new_preset_code():
    locked, editable = [maintenance.renderer(0, allowed) for allowed in (False, True)]
    assert locked.requests == editable.requests
    assert json.loads(locked.reports[1]) == {"scale": 4, "mode": "draft", "preset": 803, "cache": True}
    assert json.loads(editable.reports[1]) == {"scale": 4, "mode": "draft", "preset": "803", "cache": True}
    for i in range(maintenance.COUNT):
        locked, editable = [maintenance.renderer(i, allowed) for allowed in (False, True)]
        original = json.loads(locked.source)["preset"]
        old_type = json.loads(locked.reports[1])["preset"]
        new_type = json.loads(editable.reports[1])["preset"]
        assert type(old_type) is type(original) and type(old_type) is not type(new_type)
        assert int(old_type) == int(new_type) != int(original)


def test_retraction_preserves_expansion_to_both_bins_in_source_order():
    withdrawn, confirmed = [maintenance.inventory(0, allowed) for allowed in (False, True)]
    assert withdrawn.reports[0] == confirmed.reports[0] == "sku,order\n272,15\n432,17\n691,13\n309,14\n"
    assert withdrawn.reports[1] == "sku,order\n813,14\n272,15\n432,17\n691,13\n591,20\n309,14\n315,28\n847,21\n"
    assert confirmed.reports[1] == "sku,order\n813,20\n272,21\n432,23\n691,19\n591,26\n309,20\n315,34\n847,27\n"


def test_replacement_changes_prior_edit_independently_of_permission():
    originals = {(c.output_name, c.number, c.allowed): c for c in maintenance.panel()}
    for case in maintenance.replacements():
        original = originals[case.output_name, case.number, case.allowed]
        assert case.requests[0] == original.requests[0]
        assert case.reports[0] == original.reports[0]
        source, draft, target, changed = [
            text.splitlines() for text in (case.source, *original.reports, case.reports[1])
        ]
        differences = [i for i, (a, b) in enumerate(zip(target, changed, strict=True)) if a != b]
        (line,) = differences
        assert source[line] != draft[line] == target[line]
        assert changed[line] not in (source[line], draft[line])
        if case.output_name == "preview.css":
            value = changed[line].split(": ")[1].removesuffix(";")
            assert f"Change the inset again to {value}." in case.requests[1]
        else:
            scale = json.loads(case.reports[1])["scale"]
            assert f"Set scale to {scale} instead" in case.requests[1]
