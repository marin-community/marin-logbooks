# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from django_conversation import Workspace


def test_repository_tools_only_expose_tracked_source_and_apply_edits_in_order(tmp_path):
    src = tmp_path / "django"
    src.mkdir()
    (src / "feature.py").write_text("def example():\n    return 1\n")
    (tmp_path / "oracle.py").write_text("private tests")
    ws = Workspace.load(tmp_path)
    assert "private" not in ws.apply("search", {"query": "private"})
    assert "private" not in ws.apply("read", {"path": "django/../oracle.py"})
    assert "django/feature.py:2" in ws.apply("search", {"query": "return"})
    path = "django/feature.py"
    ws.apply("edit", {"path": path, "old": "return 1", "new": "return 2"})
    ws.apply("edit", {"path": path, "old": "return 1", "new": "return 3"})
    assert ws.apply("read", {"path": path, "start": "2"}) == "    return 2"
    ws.apply("edit", {"path": path, "old": "return 2", "new": "return 4"})
    assert "-    return 1" in ws.patch()
    assert "+    return 4" in ws.patch()
    assert (src / "feature.py").read_text().endswith("return 1\n")
