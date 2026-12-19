"""Unit tests for cross-repository Python & Go dependency context builder."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from crossrepo.builder import ParsedRepo, build_dependency_context, build_parsed_repo


class InMemoryRepoProvider:
    def __init__(self, rows: list[dict[str, Any]], language: str) -> None:
        self._repos: dict[int, ParsedRepo] = {}
        for row in rows:
            parsed = build_parsed_repo(row, language)
            if parsed is not None:
                self._repos[parsed.repo_id] = parsed

    def get_repo(self, repo_id: int, language: str) -> ParsedRepo | None:
        repo = self._repos.get(repo_id)
        if repo is not None and repo.language == language:
            return repo
        return None


def test_python_crossrepo_topological_and_license() -> None:
    # Repo 1 (app) imports repo 2 (liba), which imports repo 3 (corelib).
    # Repo 2 also has a GPL file that must be strictly excluded!
    rows = [
        {
            "repo_id": 1,
            "repo_path": "acme/app",
            "commit_id": "1111111111111111111111111111111111111111",
            "files": [
                {
                    "file_path": "app/main.py",
                    "content_id": "c1",
                    "license_type": "permissive",
                    "detected_licenses": ["MIT"],
                    "is_vendor": False,
                    "content": "from liba.client import Client\nfrom .helpers import fmt\n\ndef run():\n    return fmt(Client().fetch())\n",
                },
                {
                    "file_path": "app/helpers.py",
                    "content_id": "c2",
                    "license_type": "permissive",
                    "detected_licenses": ["MIT"],
                    "is_vendor": False,
                    "content": "def fmt(x):\n    return str(x)\n",
                },
            ],
        },
        {
            "repo_id": 2,
            "repo_path": "oss/liba",
            "commit_id": "2222222222222222222222222222222222222222",
            "files": [
                {
                    "file_path": "liba/client.py",
                    "content_id": "c3",
                    "license_type": "permissive",
                    "detected_licenses": ["Apache-2.0"],
                    "is_vendor": False,
                    "content": "from corelib.net import send\n\nclass Client:\n    def fetch(self):\n        return send()\n",
                },
                {
                    "file_path": "liba/banned.py",
                    "content_id": "c_bad",
                    "license_type": "permissive",
                    "detected_licenses": ["GPL-3.0"],
                    "is_vendor": False,
                    "content": "def banned():\n    pass\n",
                },
            ],
        },
        {
            "repo_id": 3,
            "repo_path": "oss/corelib",
            "commit_id": "3333333333333333333333333333333333333333",
            "files": [
                {
                    "file_path": "corelib/net.py",
                    "content_id": "c4",
                    "license_type": "permissive",
                    "detected_licenses": ["BSD-3-Clause"],
                    "is_vendor": False,
                    "content": "def send():\n    return 'ok'\n",
                },
            ],
        },
    ]

    provider = InMemoryRepoProvider(rows, "Python")
    pkg_map = {"liba": 2, "corelib": 3}
    ctx = build_dependency_context(
        root_repo_id=1,
        root_file_path="app/main.py",
        language="Python",
        pkg_to_repo=pkg_map,
        provider=provider,
    )
    assert ctx is not None
    assert ctx.num_repos == 3
    assert ctx.num_files == 4
    assert ctx.dependency_depth == 2
    assert ctx.cross_repo_token_fraction > 0.0

    # Definitions before uses: corelib/net.py before liba/client.py before app/main.py!
    order = [f["file_path"] for f in ctx.included_files]
    assert order.index("corelib/net.py") < order.index("liba/client.py") < order.index("app/main.py")
    assert order.index("app/helpers.py") < order.index("app/main.py")
    assert "liba/banned.py" not in order
    assert "Repository: oss/corelib@3333333333333333333333333333333333333333" in ctx.text
    assert all(f["license"] in ("MIT", "Apache-2.0", "BSD-3-Clause") for f in ctx.included_files)


def test_go_crossrepo_topological() -> None:
    rows = [
        {
            "repo_id": 10,
            "repo_path": "acme/srv",
            "commit_id": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "files": [
                {
                    "file_path": "go.mod",
                    "content_id": "g0",
                    "license_type": "permissive",
                    "detected_licenses": ["MIT"],
                    "is_vendor": False,
                    "content": "module github.com/acme/srv\nrequire github.com/oss/kit v1.0.0\n",
                },
                {
                    "file_path": "cmd/main.go",
                    "content_id": "g1",
                    "license_type": "permissive",
                    "detected_licenses": ["MIT"],
                    "is_vendor": False,
                    "content": 'package main\nimport "github.com/oss/kit/log"\nfunc main() { log.Info("hi") }\n',
                },
            ],
        },
        {
            "repo_id": 20,
            "repo_path": "oss/kit",
            "commit_id": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            "files": [
                {
                    "file_path": "go.mod",
                    "content_id": "g2",
                    "license_type": "permissive",
                    "detected_licenses": ["Apache-2.0"],
                    "is_vendor": False,
                    "content": "module github.com/oss/kit\n",
                },
                {
                    "file_path": "log/logger.go",
                    "content_id": "g3",
                    "license_type": "permissive",
                    "detected_licenses": ["Apache-2.0"],
                    "is_vendor": False,
                    "content": "package log\nfunc Info(msg string) {}\n",
                },
            ],
        },
    ]

    provider = InMemoryRepoProvider(rows, "Go")
    pkg_map = {"github.com/oss/kit": 20}
    ctx = build_dependency_context(
        root_repo_id=10,
        root_file_path="cmd/main.go",
        language="Go",
        pkg_to_repo=pkg_map,
        provider=provider,
    )
    assert ctx is not None
    assert ctx.num_repos == 2
    assert ctx.dependency_depth == 1
    order = [f["file_path"] for f in ctx.included_files]
    assert order == ["log/logger.go", "cmd/main.go"]
    assert "Repository: oss/kit@bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb" in ctx.text
