# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Join page styles in raw Stack rows and measure linked-file attrition."""
import argparse
import gzip
import json
import os
import posixpath
import re
import time
from collections import Counter
from html.parser import HTMLParser

import pyarrow.parquet as pq
from inherit import LICENSES, digest
from rigging.filesystem.buckets import filesystem_for

TAGS = {
    "a",
    "button",
    "div",
    "span",
    "p",
    "section",
    "article",
    "main",
    "header",
    "footer",
    "nav",
    "aside",
    "ul",
    "li",
    "strong",
    "em",
    "code",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "label",
    "small",
    "b",
    "i",
    "pre",
    "figure",
    "blockquote",
}
IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_-]{0,55}")
PAGES = (".html", ".htm", ".xhtml", ".vue", ".svelte", ".astro")
MAX_SIZE = 400000


class Page(HTMLParser):
    """Extract references and tag attributes without loading page content."""

    def __init__(self, path):
        super().__init__()
        self.path = path
        self.nodes = set()
        self.styles = []
        self.embedded = False
        self.base = False
        self.links = 0
        self.inline = 0

    def handle_starttag(self, tag, attrs):
        fields = dict(attrs)
        if tag == "base" and fields.get("href"):
            self.base = True
        if tag == "link" and "stylesheet" in (fields.get("rel") or "").lower().split():
            self.links += 1
            href = re.split("[?#]", fields.get("href") or "")[0]
            if re.fullmatch(r"[a-zA-Z0-9_./@+-]+\.css", href) and not href.startswith("/"):
                key = posixpath.normpath(posixpath.join(posixpath.dirname(self.path), href))
                if not key.startswith("../") and "disabled" not in fields and not fields.get("media"):
                    self.styles.append((key, None))
        if tag == "style":
            self.embedded = (
                fields.get("lang", "css") == "css"
                and not fields.get("media")
                and (fields.get("type") or "text/css").lower() == "text/css"
            )
        if tag not in TAGS:
            return
        if fields.get("style"):
            self.inline += 1
        classes = (fields.get("class") or "").split()
        node_id = fields.get("id") or ""
        if (classes or node_id) and len(classes) <= 10 and all(IDENTIFIER.fullmatch(c) for c in classes):
            if not node_id or IDENTIFIER.fullmatch(node_id):
                self.nodes.add((tag, " ".join(classes), node_id))

    def handle_endtag(self, tag):
        if tag == "style":
            self.embedded = False

    def handle_data(self, data):
        if self.embedded and data.strip():
            self.styles.append((self.path, data))


def eligible(f):
    return (
        not f["is_vendor"]
        and f["license_type"] == "permissive"
        and f["detected_licenses"]
        and set(f["detected_licenses"]) <= LICENSES
        and f["content"]
        and len(f["content"]) <= MAX_SIZE
    )


def usable(f):
    return not f["is_vendor"] and f["content"] and len(f["content"]) <= MAX_SIZE


def scan(files, counts, mode):
    include = usable if mode == "markup" else eligible
    unique = {}
    ambiguous = set()
    for f in files:
        path = f["file_path"]
        if not path or not path.lower().endswith((*PAGES, ".css", ".scss", ".jsx", ".tsx")):
            continue
        if path in unique and unique[path]["content_id"] != f["content_id"]:
            ambiguous.add(path)
        unique[path] = f
    for key in ambiguous:
        del unique[key]
    pages = []
    styles = set()
    for path, f in unique.items():
        ext = posixpath.splitext(path)[1].lower()
        counts[ext] += 1
        if ext == ".css":
            styles.add(path)
            counts["eligible_css"] += int(bool(include(f)))
        if ext in PAGES:
            pages.append(path)
    counts["with_css"] += bool(styles)
    counts["with_page"] += bool(pages)
    counts["both"] += bool(styles and pages)
    for path in pages:
        f = unique[path]
        ext = posixpath.splitext(path)[1].lower()
        if not include(f):
            continue
        counts["permitted" + ext] += 1
        if "<style" not in f["content"].lower() and "<link" not in f["content"].lower():
            continue
        page = Page(path)
        try:
            page.feed(f["content"])
            page.close()
        except (AssertionError, ValueError, RecursionError):
            counts["bad_markup"] += 1
            continue
        linked = [k for k, s in page.styles if s is None and k in styles and not page.base]
        counts["parsed"] += 1
        counts["with_link"] += bool(page.links)
        counts["resolved"] += bool(linked)
        counts["embedded"] += any(s is not None for _, s in page.styles)
        counts["inline"] += bool(page.inline)
        counts["eligible_pages"] += 1
        if not page.nodes:
            continue
        sheets = []
        for key, text in page.styles:
            if text is None and (page.base or key not in styles or not include(unique[key])):
                continue
            src = unique[key]
            sheets.append(
                dict(
                    path=digest(key),
                    content_id=src["content_id"],
                    licenses=src["detected_licenses"],
                    license_type=src["license_type"],
                    linked=text is None,
                    css=src["content"] if text is None else text,
                )
            )
        if not sheets or sum(len(s["css"]) for s in sheets) > 800000:
            continue
        counts["usable_linked"] += any(s["linked"] for s in sheets)
        counts["usable_embedded"] += any(not s["linked"] for s in sheets)
        counts["complete_links"] += sum(s["linked"] for s in sheets) == page.links
        counts["joined" + ext] += 1
        yield dict(
            kind=(
                ext[1:]
                if ext in {".vue", ".svelte", ".astro"}
                else ("linked" if any(s["linked"] for s in sheets) else "embedded")
            ),
            page=digest(path),
            html_id=f["content_id"],
            license_type=f["license_type"],
            licenses=f["detected_licenses"],
            nodes=sorted(page.nodes)[:400],
            sheets=sheets,
            links=page.links,
        )

    if mode == "markup":
        return
    for path in sorted(styles):
        f = unique[path]
        if not eligible(f):
            continue
        # A CSS-only control. Bare selectors anchor generated probes, never observed page nodes.
        names = sorted(set(re.findall(r"\.([a-zA-Z_][a-zA-Z0-9_-]{0,55})[ \t]*\{", f["content"])))[:80]
        if not names:
            continue
        yield dict(
            kind="sheet",
            page=digest(path),
            html_id=None,
            licenses=f["detected_licenses"],
            nodes=[("div", name, "") for name in names],
            links=0,
            sheets=[
                dict(
                    path=digest(path),
                    content_id=f["content_id"],
                    licenses=f["detected_licenses"],
                    linked=False,
                    css=f["content"],
                )
            ],
        )


def run(raw, output, n, mode):
    replicas = int(os.environ.get("IRIS_NUM_TASKS", 1))
    index_in_job = 0
    if replicas > 1:
        index_in_job = int(os.environ["IRIS_TASK_ID"].split("/")[-1].split(":")[0])
        assert 0 <= index_in_job < replicas
        output = output.removesuffix(".jsonl.gz") + f"-{index_in_job}.jsonl.gz"
    fs, path = filesystem_for(raw)
    shards = sorted(p for p in fs.find(path) if p.endswith(".parquet"))
    assert len(shards) >= n
    counts = Counter()
    seen = set()
    start = time.monotonic()
    target, key = filesystem_for(output)
    if target.exists(key):
        raise FileExistsError(key)
    with target.open(key, "wb") as stream, gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as out:
        for index in range(index_in_job, n, replicas):
            shard = shards[(2 * index + 1) * len(shards) // (2 * n)]
            with fs.open(shard, "rb") as handle:
                for batch in pq.ParquetFile(handle).iter_batches(
                    batch_size=32, columns=["repo_id", "commit_id", "files"]
                ):
                    for row in batch.to_pylist():
                        counts["repos"] += 1
                        productive = False
                        for page in scan(row["files"], counts, mode):
                            counts["joined"] += 1
                            identity = digest(str((page["nodes"], [digest(s["css"]) for s in page["sheets"]])))
                            if identity in seen:
                                continue
                            seen.add(identity)
                            productive = True
                            counts["distinct"] += 1
                            counts["nodes"] += len(page["nodes"])
                            split = "reserve" if int(digest(str(row["repo_id"]))[:8], 16) % 10 == 0 else "candidate"
                            record = dict(
                                page, id=identity, shard=shard, repo=row["repo_id"], commit=row["commit_id"], split=split
                            )
                            out.write((json.dumps(record) + "\n").encode())
                        counts["productive"] += int(productive)
            print(index, json.dumps(counts), round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw")
    parser.add_argument("count", type=int)
    parser.add_argument("output")
    parser.add_argument("--mode", choices=["markup", "pilot"], required=True)
    args = parser.parse_args()
    run(args.raw, args.output, args.count, args.mode)
