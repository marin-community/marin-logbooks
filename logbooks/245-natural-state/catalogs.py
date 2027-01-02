# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["tiktoken==0.14.0","tinycss2==1.4.0","polib==1.2.0"]
# ///
"""Turn successive translated UI revisions into executable gettext overlays."""
import argparse
import gettext
import gzip
import hashlib
import io
import json
import re
import struct
import subprocess
import time
from collections import Counter
from pathlib import Path

import polib
import sources
import tiktoken

TIP = sources.REPOS["django"][1]
ZERO = "0" * 40


def messages(data):
    """Read only plain UTF-8 string pairs. Never interpret third-party catalog metadata."""
    endian = "<" if data[:4] == b"\xde\x12\x04\x95" else ">"
    magic, _, n, keys, values = struct.unpack_from(endian + "5I", data)
    assert magic == 0x950412DE and n < len(data) // 8

    def string(start, i):
        size, offset = struct.unpack_from(endian + "II", data, start + 8 * i)
        assert offset + size <= len(data)
        return data[offset : offset + size].decode("utf-8")

    result = {}
    for i in range(n):
        key = string(keys, i)
        if not key or len(key) > 105 or not key.isprintable():
            continue
        value = string(values, i)
        if (
            0 < len(value) <= 150
            and value.isprintable()
            and key != value
            and not re.search(r"@|https?://|[<>]", key + value)
        ):
            result[key] = value
    return result


def catalog(mapping):
    entries = polib.POFile()
    entries.metadata = {"Content-Type": "text/plain; charset=UTF-8"}
    for name, text in mapping.items():
        entries.append(polib.POEntry(msgid=name, msgstr=text))
    return gettext.GNUTranslations(io.BytesIO(entries.to_binary()))


def branches(first, second, locale):
    order = list(first)

    def display(mapping):
        return json.dumps(mapping, ensure_ascii=False)

    prompt = (
        f"{locale} UI messages. The patch takes precedence over the installed catalog.\n"
        f"Load patch {display(second)}\nLoad installed catalog {display(first)}\n"
    )
    result = []
    base = catalog(first)
    for key in order:
        active = catalog({k: v for k, v in second.items() if k != key})
        active.add_fallback(base)
        answer = [active.gettext(k) for k in order]
        assert answer == [first[k] if k == key else second[k] for k in order]
        result.append(
            dict(
                prompt=prompt + "Withdraw only " + display(key) + " from the patch.\nRender " + display(order),
                answer=answer,
            )
        )
    return result


def revisions(git):
    args = [
        *git,
        "log",
        "--first-parent",
        "--reverse",
        "--no-renames",
        "--no-ext-diff",
        "--no-textconv",
        "--no-abbrev",
        "--raw",
        "--format=@%H",
        TIP,
        "--",
        "django/*/locale/*/LC_MESSAGES/*.mo",
    ]
    for line in subprocess.check_output(args).decode().splitlines():
        if line.startswith("@"):
            rev = line[1:]
        elif line.startswith(":"):
            meta, path = line.split("\t", 1)
            _, _, a, b, _ = meta.split()
            if ZERO not in (a, b) and a != b:
                yield rev, path, a, b


def run(root, out):
    git = ["git", "-C", str(root / "input/django.git")]
    enc = tiktoken.get_encoding("cl100k_base")
    counts = Counter()
    seen = set()
    commits = set()
    labels = set()
    start = time.monotonic()
    with (
        subprocess.Popen([*git, "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc,
        gzip.open(out, "wt") as dest,
    ):

        def read(sha):
            proc.stdin.write((sha + "\n").encode())
            proc.stdin.flush()
            size = int(proc.stdout.readline().split()[-1])
            content = proc.stdout.read(size)
            assert proc.stdout.read(1) == b"\n"
            return messages(content)

        for rev, path, a, b in revisions(git):
            counts["edits"] += 1
            locale = path.split("/")[-3]
            try:
                left, right = read(a), read(b)
            except UnicodeDecodeError:
                counts["encoding"] += 1
                continue
            changed = sorted(k for k in left.keys() & right.keys() if left[k] != right[k])
            counts["changed"] += len(changed)
            for x, y in zip(changed[::2], changed[1::2], strict=False):
                keys = (x, y)
                if len({left[x], left[y], right[x], right[y]}) != 4:
                    continue
                ids = {(key, left[key], right[key]) for key in keys}
                if ids & seen:
                    continue
                seen.update(ids)
                labels.update(keys)
                commits.add(rev)
                pair = branches({k: left[k] for k in keys}, {k: right[k] for k in keys}, locale)
                record = dict(
                    repo="django/django",
                    revision=rev,
                    path=path,
                    old=a,
                    new=b,
                    branches=pair,
                    split="candidate",
                    treatment="counterfactual",
                )
                identity = hashlib.sha256((rev + path + x + y).encode()).hexdigest()
                pick = pair[int(identity[0], 16) % 2]
                text = pick["prompt"] + "\n" + json.dumps(pick["answer"], ensure_ascii=False)
                counts["pairs"] += 1
                counts["tokens"] += len(enc.encode_ordinary(text))
                counts["target"] += len(enc.encode_ordinary(text.splitlines()[-1]))
                dest.write(json.dumps(dict(record, id=identity, text=text), ensure_ascii=False) + "\n")
        proc.stdin.close()
        assert proc.wait() == 0
    print(counts, len(commits), len(labels), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.root, args.output)
