# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from django_conversation import Workspace, first_question
from django_regions import regions, replacements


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


def test_editor_preserves_indentation_and_outside_code():
    path = "django/db/models/query.py"
    source = {
        path: "class QuerySet:\n    def bulk_update(self):\n        pass\n\n    def another(self):\n        pass\n"
    }
    target = regions("django__django-14559", source)
    text = "updated\n```python\ndef bulk_update(self):\n    return 5\n```"
    assert replacements(text, target, source) == {path: source[path].replace("pass", "return 5", 1)}
    assert replacements(text + text, target, source) is None


def test_only_the_customer_question_is_forwarded():
    text = "Private draft? <|end_think|>I see. Should I generate an ID?\n\nI'll inspect the source."
    assert first_question(text) == "Should I generate an ID?"
    assert not first_question("Private draft? <|end_think|>No question.")
