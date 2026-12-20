# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""An alternative to tool calling. Give both arms the same manually localized source spans."""

import ast
import textwrap
from dataclasses import dataclass

from artifact_grades import FENCES

HTML = "django/utils/html.py"
FILTERS = "django/template/defaultfilters.py"
TARGETS = {
    "django__django-14089": [("django/utils/datastructures.py", "OrderedSet")],
    "django__django-14539": [(HTML, "urlize")],
    "django__django-14559": [("django/db/models/query.py", "bulk_update")],
    "django__django-15103": [(HTML, "json_script"), (FILTERS, "json_script")],
    "django__django-16116": [("django/core/management/commands/makemigrations.py", "handle")],
    "django__django-16877": [(FILTERS, "safeseq")],
}
EDITOR = """You are a coding agent editing Django. The editor has selected the relevant source for you.
Return one complete replacement for EACH selected region, in the same order, each in its own fenced python block.
Keep existing behavior and decorators. You may add definitions or imports within each block.
The editor will reindent and apply these blocks automatically. Do not output a diff or unrelated code.
Give a short summary of your changes. Do not claim to have run tests."""


@dataclass(frozen=True)
class Region:
    path: str
    original: str
    indent: str


def regions(task: str, source: dict[str, str]) -> list[Region]:
    selected = []
    for path, name in TARGETS[task]:
        code = source[path]
        (node,) = (
            n for n in ast.walk(ast.parse(code)) if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name
        )
        start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
        span = "".join(code.splitlines(keepends=True)[start - 1 : node.end_lineno])
        if code.count(span) != 1:
            raise ValueError(f"Ambiguous {name} in {path}")
        selected.append(Region(path, span, " " * node.col_offset))
    return selected


def editor_prompt(selected: list[Region]) -> str:
    return EDITOR + "".join(f"\n\n{r.path}\n```python\n{textwrap.dedent(r.original)}```" for r in selected)


def replacements(text: str, selected: list[Region], source: dict[str, str]) -> dict[str, str] | None:
    blocks = [body for lang, body in FENCES.findall(text) if lang.lower() in ("python", "py", "")]
    if len(blocks) != len(selected):
        return None
    changed = {}
    for block, r in zip(blocks, selected, strict=True):
        content = textwrap.indent(textwrap.dedent(block).strip() + "\n", r.indent)
        changed[r.path] = source[r.path].replace(r.original, content, 1)
    return changed
