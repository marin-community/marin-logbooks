# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Pin public inputs. Read archives as data, without extracting paths or running source."""

import argparse
import hashlib
import json
import re
import subprocess
import tarfile
from collections import defaultdict
from pathlib import Path
from urllib.request import urlretrieve

import tinycss2

ARCHIVES = {
    "bootstrap.tgz": (
        "https://codeload.github.com/twbs/bootstrap/tar.gz/refs/tags/v5.3.3",
        "3809d5580cb4735087c445d52c5db1626aef9bab8b7f86d2644d1a2acab7e54b",
    ),
    "bulma.tgz": (
        "https://codeload.github.com/jgthms/bulma/tar.gz/refs/tags/1.0.2",
        "20412ae8b12980fa56a983bede2a73fbafb807ac37e1ab7b0ea7b35b45f134c4",
    ),
    "jan.zst": (
        "https://database.lichess.org/standard/lichess_db_standard_rated_2013-01.pgn.zst",
        "aa40b3671fa3cf1072eb182892cd90b0e1e003a4a5943492f64b77e7f3fd1635",
    ),
}
REPOS = {
    "django": ("django/django", "de3886e0126ca7eaec894471dce073b23ca791a0", "LICENSE"),
    "cargo": ("rust-lang/cargo", "66d2331b9585c8cd024647779500f951a989f24e", "LICENSE-MIT"),
    "ts": ("microsoft/TypeScript", "89f33179f4362995cc4a9d523e49493f52127b31", "LICENSE.txt"),
    "flask": ("pallets/flask", "49943b5a94413a530761350f04e896f76e8d620e", "LICENSE.txt"),
}
# Only literal, non-URL values in simple class rules. Preserve source order.
PROPS = {
    "display": ["flex", "inline-block", "grid", "block", "none"],
    "text-align": ["center", "left", "right", "justify"],
    "font-weight": ["300", "400", "600", "700", "900"],
    "font-style": ["normal", "italic", "oblique"],
    "text-transform": ["uppercase", "lowercase", "capitalize", "none"],
    "position": ["relative", "absolute", "fixed", "static"],
    "white-space": ["nowrap", "pre", "normal", "pre-wrap"],
    "overflow": ["visible", "auto", "scroll", "hidden"],
    "opacity": ["0.2", "0.5", "0.75", "1"],
    "border-radius": ["0px", "4px", "10px", "50%"],
    **{
        p + s: ["0px", "5px", "12px", "23px", "31px"]
        for p in ["padding", "margin"]
        for s in ("-top", "-right", "-bottom", "-left")
    },
}


def rules(css):
    by_class = defaultdict(list)
    for i, rule in enumerate(tinycss2.parse_stylesheet(css, skip_comments=True, skip_whitespace=True)):
        if rule.type != "qualified-rule":
            continue
        for selector in tinycss2.serialize(rule.prelude).split(","):
            selector = selector.strip()
            if not re.fullmatch(r"\.[A-Za-z][\w-]*", selector):
                continue
            for j, decl in enumerate(tinycss2.parse_declaration_list(rule.content)):
                if decl.type != "declaration" or decl.name not in PROPS:
                    continue
                v = tinycss2.serialize(decl.value).strip()
                if re.fullmatch(r"[a-z-]+|(?:\d*\.?\d+)(?:px|rem|em|%)?", v):
                    by_class[selector[1:]].append((i, j, decl.name, selector, v, decl.important))
    return by_class


def fragments(root, dest, project, suffix):
    docs = {}
    with tarfile.open(root / f"{project}.tgz") as archive:
        for item in archive:
            if not item.isfile():
                continue
            path = item.name.split("/", 1)[-1]
            if path == "LICENSE" or path == "docs/LICENSE":
                (dest / f"{project}-{path.replace('/','-')}").write_bytes(archive.extractfile(item).read())
            if path == suffix:
                mapping = rules(archive.extractfile(item).read().decode())
            if (
                path.startswith(("site/content/", "docs/"))
                and path.endswith((".html", ".md"))
                and "/vendor/" not in path
            ):
                docs[path] = archive.extractfile(item).read().decode()
    seen = set()
    with (root / f"{project}.jsonl").open("w") as output:
        for path, text in sorted(docs.items()):
            for match in re.finditer(r'<([a-z]+)\b[^<>]*?\sclass="([a-zA-Z0-9 _-]{1,180})"', text):
                tag, classes = match.groups()
                if (
                    tag not in "div span a p h1 h2 h3 h4 ul ol li button section"
                    " header nav footer main article small strong label form".split()
                ):
                    continue
                key = (tag, " ".join(sorted(set(classes.split()))))
                if key in seen:
                    continue
                seen.add(key)
                groups = defaultdict(list)
                for i, j, p, sel, v, important in sorted(x for c in key[1].split() for x in mapping[c]):
                    groups[p].append([sel, v, important, i, j])
                print(
                    json.dumps(dict(path=path, offset=match.start(), tag=tag, classes=key[1], groups=groups)),
                    file=output,
                )
    print(project, len(docs), len(seen), len(mapping))


def prepare(root, dest, selected):
    root.mkdir(exist_ok=True, parents=True)
    dest.mkdir(exist_ok=True, parents=True)
    for name, (url, digest) in ARCHIVES.items():
        path = root / name
        if not path.exists():
            urlretrieve(url, path)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
    for project, stylesheet in [("bootstrap", "dist/css/bootstrap.css"), ("bulma", "css/bulma.css")]:
        fragments(root, dest, project, stylesheet)
    for name, (repo, rev, notice) in REPOS.items():
        if selected and selected != name:
            continue
        local = root / f"{name}.git"
        if not local.exists():
            subprocess.run(
                ["git", "clone", "--bare", "--single-branch", "--no-tags", f"https://github.com/{repo}.git", str(local)],
                check=True,
            )
        git = ["git", "-C", str(local)]
        (dest / f"{name}-LICENSE").write_bytes(subprocess.check_output([*git, "show", f"{rev}:{notice}"]))
        with (root / f"{name}.log").open("wb") as output:
            subprocess.run(
                [
                    *git,
                    "log",
                    "--first-parent",
                    "--no-renames",
                    "--no-ext-diff",
                    "--no-textconv",
                    "--numstat",
                    "--format=@%H",
                    rev,
                ],
                check=True,
                stdout=output,
            )
    (dest / "inputs.json").write_text(
        json.dumps(dict(archives=ARCHIVES, repositories=REPOS, lichess="CC0-1.0"), indent=2)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("notices", type=Path)
    parser.add_argument("--repo", choices=REPOS)
    args = parser.parse_args()
    prepare(args.inputs, args.notices, args.repo)
