# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Screen real testing idioms and reserve natural Git ignore exceptions for transfer."""
import argparse
import ast
import gzip
import json
import os
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

IGNORE = "69439cbd0a51cfc2078162a8179bcfba68ceeb42"


def screen_tests():
    counts = Counter()
    for path in sorted(Path("lib").glob("*/tests/**/test_*.py")):
        counts["files"] += 1
        for fn in ast.walk(ast.parse(path.read_text())):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) or not fn.name.startswith("test_"):
                continue
            counts["tests"] += 1
            for i, stmt in enumerate(fn.body):
                if not isinstance(stmt, (ast.With, ast.AsyncWith)):
                    continue
                counts["with"] += 1
                if any(isinstance(a, ast.Assert) for a in ast.walk(stmt)):
                    counts["inside"] += 1
                    if any(isinstance(a, ast.Assert) for a in fn.body[i + 1 :]):
                        counts["also_after"] += 1
                        names = {n.id for n in ast.walk(stmt) if isinstance(n, ast.Name)}
                        if any(
                            names.intersection(n.id for n in ast.walk(a) if isinstance(n, ast.Name))
                            for a in fn.body[i + 1 :]
                            if isinstance(a, ast.Assert)
                        ):
                            counts["name_overlap"] += 1
    print(counts)


def check(root, patterns, paths):
    (root / ".gitignore").write_text("\n".join(patterns) + "\n")
    cmd = ["git", "check-ignore", "--no-index", "--stdin"]
    result = subprocess.run(
        cmd,
        cwd=root,
        env={"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", "PATH": os.environ["PATH"]},
        text=True,
        input="\n".join(paths) + "\n",
        capture_output=True,
    )
    if result.returncode not in (0, 1):
        raise RuntimeError(result.stderr)
    return result.stdout.splitlines()


def exceptions(inputs, out):
    repo = inputs / "ignore.git"
    if not repo.exists():
        subprocess.run(
            [
                "git",
                "clone",
                "--bare",
                "--single-branch",
                "--no-tags",
                "https://github.com/github/gitignore.git",
                str(repo),
            ],
            check=True,
        )
    git = ["git", "-C", str(repo)]
    names = subprocess.check_output([*git, "ls-tree", "-r", "--name-only", IGNORE], text=True).splitlines()
    counts = Counter()
    seen = set()
    with tempfile.TemporaryDirectory() as tmp, gzip.open(out / "ignore.jsonl.gz", "wt") as output:
        root = Path(tmp)
        subprocess.run(["git", "init", "--quiet", "--template="], cwd=tmp, check=True)
        for name in names:
            if not name.endswith(".gitignore"):
                continue
            counts["files"] += 1
            text = subprocess.check_output([*git, "show", f"{IGNORE}:{name}"], text=True)
            rules = [s for s in text.splitlines() if s and not s.startswith("#")]
            for i, rule in enumerate(rules):
                if not rule.startswith("!"):
                    continue
                counts["negations"] += 1
                path = rule[1:].lstrip("/")
                if not re.fullmatch(r"[\w.-]+(?:/[\w.-]+)*", path) or ".." in path.split("/"):
                    continue
                counts["literal"] += 1
                other = path + ".backup"
                paths = [path, other]
                before = check(root, rules, paths)
                after = check(root, rules[:i] + rules[i + 1 :], paths)
                if path in before or path not in after or (other in before) != (other in after):
                    counts["no_selective_flip"] += 1
                    continue
                if name in seen:
                    continue
                seen.add(name)
                branches = []
                for patterns, answer in [(rules, before), (rules[:i] + rules[i + 1 :], after)]:
                    assert check(root, patterns, paths) == answer
                    prompt = (
                        ".gitignore\n"
                        + "\n".join(patterns)
                        + "\nWhich untracked paths does Git ignore?\n"
                        + "\n".join(paths)
                    )
                    branches.append(dict(prompt=prompt, answer=answer))
                print(
                    json.dumps(
                        dict(
                            source="github/gitignore",
                            revision=IGNORE,
                            license="CC0-1.0",
                            doc=name,
                            split="diagnostic",
                            branches=branches,
                        )
                    ),
                    file=output,
                )
    print(counts, len(seen))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    screen_tests()
    exceptions(args.inputs, args.out)
