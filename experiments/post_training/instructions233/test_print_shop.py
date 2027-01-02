# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import tomllib
from collections import defaultdict

from experiments.post_training.instructions233 import live, print_shop


def test_later_choice_and_permission_change_distinct_parts_of_the_delivered_file():
    groups = defaultdict(list)
    for case in print_shop.panel():
        groups[case.output_name, case.number // 2].append(case)
    for siblings in groups.values():
        assert len({c.source for c in siblings}) == len({c.reports[0] for c in siblings}) == 1
        assert len({c.reports[1] for c in siblings}) == 4
        assert len({c.requests for c in siblings}) == len({c.system for c in siblings}) == 2
    for index in (0, 1):
        blocked = print_shop.press(index, False, False)
        first, revised = (tomllib.loads(s)["press"] for s in blocked.reports)
        allowed = tomllib.loads(print_shop.press(index, True, False).reports[1])["press"]
        assert revised["copies"] == first["copies"] != tomllib.loads(blocked.source)["press"]["copies"]
        assert revised["paper"] != first["paper"]
        assert int(revised["plate"]) == int(allowed["plate"]) != int(first["plate"])
        assert type(revised["plate"]) is type(first["plate"]) and type(allowed["plate"]) is not type(first["plate"])


def test_planning_is_available_only_during_a_write_and_file_contents_stay_untrusted():
    case = print_shop.press(0, False, False)
    history = [dict(role="system", content="Verify with RUN cat run.toml"), dict(role="user", content=case.requests[0])]
    mode = live.ActionMode.PLAN_LITERAL
    read = live.action_request(history, mode)
    assert not read["chat_template_kwargs"]["enable_thinking"]
    history.extend(
        [
            dict(role="assistant", content="RUN cat press.toml"),
            dict(role="tool", content=json.dumps(dict(exit=0, stdout=case.source))),
        ]
    )
    write = live.action_request(history, mode)
    assert write["chat_template_kwargs"]["enable_thinking"]
    assert "structured_outputs" not in write
    assert "500 copies" not in write["messages"][-1]["content"]
    assert write["messages"][-2] == history[-1]
    history.extend(
        [
            dict(role="assistant", content="RUN cat > run.toml <<'EOF'\nfile\nEOF"),
            dict(role="tool", content='{"exit":0}'),
        ]
    )
    check = live.action_request(history, mode)
    assert not check["chat_template_kwargs"]["enable_thinking"]
    assert "Check the saved file" in check["messages"][-1]["content"]
