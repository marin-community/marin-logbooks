# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["tiktoken==0.14.0","tinycss2==1.4.0","polib==1.2.0","defusedxml==0.7.1"]
# ///
"""Find direct locale overrides and observed fallback changes between CLDR releases."""
import gzip
import hashlib
import json
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import catalogs
import tiktoken
from defusedxml import ElementTree

RELEASES = {
    "dd5776f650183c9172abe2a57313ed41619d41fb": "c639c2702530aea642e0e17f370f7a3636e766b72b0ad246245aabcf464e8e0f",
    "e1d37acce5dae468c414172be53b666d58d45be8": "ddea68e71c412f65d6bce4a74490430ee89eeaa8930524a8eb4c44597802d04b",
    "2ef784e3a4168bc2a43cd1b5b9839b6636f5899c": "f9e2c7f60b18a5536712ae100a26e813783d1613fe8e20e73106be0b6d98c20f",
}
INHERIT = "↑↑↑"
EXCLUDE = {"en", "es", "pt", "sr", "ar"}


def fields(node, prefix=""):
    if node.tag in {"identity", "alias", "special", "references"} or any(
        k in node.attrib for k in ("alt", "draft", "references")
    ):
        return
    key = prefix + node.tag + "".join(f"[{k}={v}]" for k, v in sorted(node.attrib.items()))
    if len(node):
        for child in node:
            yield from fields(child, key + "/")
    elif node.text and node.text.strip() and len(node.text) <= 80 and node.text != "∅∅∅":
        yield key, node.text


def load(root, sha):
    path = root / "input" / (sha + ".tgz")
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == RELEASES[sha]
    data = {}
    parents = {}
    with tarfile.open(path) as archive:
        for member in archive:
            name = member.name.partition("/")[2]
            if name == "LICENSE":
                (root / (sha + "-LICENSE")).write_bytes(archive.extractfile(member).read())
            elif name == "common/supplemental/supplementalData.xml":
                tree = ElementTree.fromstring(archive.extractfile(member).read())
                for group in tree.findall("parentLocales"):
                    if "component" not in group.attrib:
                        for row in group.findall("parentLocale"):
                            parents.update(dict.fromkeys(row.get("locales").split(), row.get("parent")))
            elif name.startswith("common/main/") and name.endswith(".xml"):
                locale = Path(name).stem
                if locale.split("_")[0] in EXCLUDE or locale == "root":
                    continue
                tree = ElementTree.fromstring(archive.extractfile(member).read())
                data[locale] = {sys.intern(k): v for k, v in fields(tree)}
    result = {}
    for name, child in data.items():
        parent = parents.get(name, name.rpartition("_")[0])
        if parent not in data:
            continue
        result[name, parent] = {
            k: (v, data[parent][k])
            for k, v in child.items()
            if k in data[parent] and data[parent][k] != INHERIT and v != data[parent][k]
        }
    return result


def trace(locale, parent, keys, before, after):
    previous = {k: before[k][0] for k in keys}
    lower = {k: after[k][1] for k in keys}
    outcomes = []
    for drop in keys:
        changes = {k: INHERIT if k == drop else previous[k] for k in keys}
        active = catalogs.catalog({k: v for k, v in changes.items() if v != INHERIT})
        active.add_fallback(catalogs.catalog(lower))
        answer = [active.gettext(k) for k in keys]
        assert answer == [lower[k] if k == drop else previous[k] for k in keys]

        def show(mapping):
            return json.dumps(mapping, ensure_ascii=False)

        prompt = (
            f"Use {locale} before {parent}. {INHERIT} inherits the corresponding entry.\n"
            f"{locale} {show(previous)}\n{parent} {show(lower)}\n"
            f"{locale} revision {show({drop:INHERIT})}\nResolved values in initial order"
        )
        outcomes.append(dict(prompt=prompt, answer=answer))
    return outcomes


def run(root):
    enc = tiktoken.get_encoding("cl100k_base")
    seen = set()
    before = {}
    prior = None
    counts = Counter()
    touched = Counter()
    with gzip.open(root / "locales.jsonl.gz", "wt") as out:
        for sha in RELEASES:
            data = load(root, sha)
            for (locale, parent), after in sorted(data.items()):
                groups = defaultdict(list)
                old = before.get((locale, parent), {})
                for k, (v, w) in sorted(after.items()):
                    if k not in old or old[k][0] == INHERIT:
                        continue
                    if v == INHERIT and old[k][0] != w:
                        groups["drop"].append(k)
                    elif v == old[k][0]:
                        groups["parent" if w != old[k][1] else "stable"].append(k)
                counts["releases_with_keys"] += int(bool(groups["drop"]))
                counts["real_drops"] += len(groups["drop"])
                counts["shadowed"] += len(groups["parent"])
                available = groups["stable"]
                for kind in (["drop", "parent", "stable"] if sha == list(RELEASES)[-1] else ["drop", "parent"]):
                    while groups[kind] and len(available) > int(kind == "stable"):
                        k = groups[kind].pop()
                        sibling = available.pop()
                        keys = sorted([k, sibling])
                        signatures = {(key, old[key][0], after[key][1]) for key in keys}
                        if signatures & seen or len({v for _, a, b in signatures for v in [a, b]}) != 4:
                            continue
                        seen.update(signatures)
                        pair = trace(locale, parent, keys, old, after)
                        observed = keys.index(k) if kind == "drop" else None
                        if observed is not None:
                            assert pair[observed]["answer"] == [
                                after[key][1] if after[key][0] == INHERIT else after[key][0] for key in keys
                            ]
                        uid = hashlib.sha256(str((sha, locale, keys)).encode()).hexdigest()
                        branch = pair[observed if observed is not None else int(uid[0], 16) % 2]
                        text = branch["prompt"] + "\n" + json.dumps(branch["answer"], ensure_ascii=False)
                        out.write(
                            json.dumps(
                                dict(
                                    id=uid,
                                    split="candidate",
                                    revisions=[prior, sha],
                                    locales=[locale, parent],
                                    kind=kind,
                                    observed=observed,
                                    original=[old[key] for key in keys],
                                    branches=pair,
                                    text=text,
                                ),
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        counts[kind] += 1
                        touched[locale] += 1
                        counts["tokens"] += len(enc.encode_ordinary(text))
                        counts["target"] += len(enc.encode_ordinary(text.splitlines()[-1]))
            print(sha, len(data), counts, len(touched), touched.most_common(4), flush=True)
            prior = sha
            before = data


if __name__ == "__main__":
    run(Path(sys.argv[1]))
