# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["tiktoken==0.14.0","chess==1.11.2","zstandard==0.25.0"]
# ///
"""Append only newly verified traces to the pilot, keeping provenance separate."""
import argparse
import gzip
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

from export import documents
from history import size
from scale import MONTHS, REPOS


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def run(pilot, scale, out, projects):
    seen = set()
    origins = set()
    forbidden = set()
    prompts = set()
    for split in ["train", "diagnostic"]:
        for path in (pilot / split).glob("*.jsonl.gz"):
            if "full" in path.name:
                continue
            for d in documents(path):
                seen.add(d["id"])
                if d["source"] == "lichess":
                    origins.add(d["doc"])
                    if split == "diagnostic":
                        forbidden.add(d["group"])
                prompts.update(digest(b["prompt"]) for b in d["branches"])
    (out / "notices" / "inputs.json").write_text(
        json.dumps(
            dict(months=MONTHS, license="CC0-1.0 (Lichess)", repositories={k: REPOS[k] for k in projects}), indent=2
        )
    )
    report = {}
    for name in [*projects, "games"]:
        stats = Counter()
        openings = Counter()
        game = name == "games"
        sources = sorted(scale.glob("2013-*.jsonl.gz")) if game else [scale / "train" / f"{name}-history.jsonl.gz"]
        if game:
            assert len(sources) == 20
        else:
            for path in scale.glob(f"{name}-*"):
                shutil.copyfile(path, out / "notices" / path.name)
        with (
            gzip.open(out / "text" / f"{name}.jsonl.gz", "wt", compresslevel=2) as text_file,
            gzip.open(out / "sources" / f"{name}.jsonl.gz", "wt", compresslevel=2) as refs,
        ):
            for path in sources:
                if game:
                    counters = json.loads(path.with_name(path.name.replace(".jsonl.gz", ".json")).read_text())
                    for k in (
                        "written",
                        "held",
                        "forced",
                        "illegal",
                        "short_or_annotations",
                        "repeat_prefix",
                        "insufficient_history",
                    ):
                        stats[k] += counters.get(k, 0)
                    stats["examined"] += counters["documents"]
                    stats["worker_seconds"] += counters["seconds"]
                for d in documents(path):
                    key = d["id"]
                    if key in seen or (game and d["doc"] in origins):
                        stats["overlap"] += 1
                        continue
                    if game:
                        assert d["group"] not in forbidden and int(d["group"][:6], 16) % 32 != 0
                        text = d.pop("text")
                        prompt, answer = text.rsplit("\n", 1)
                        metadata = d
                    else:
                        assert d["split"] == "train"
                        b = d["branches"][int(key[:8], 16) % 2]
                        prompt = b["prompt"]
                        answer = b["projected"]
                        stats["value"] += sum(size(str(x)) for _, x in b["answer"])
                        stats["restore_existing"] += int(
                            bool(
                                {line.split("\t")[-1] for line in d["raw"].splitlines()[: -1 - b["distance"]]}
                                & {line.split("\t")[-1] for line in d["raw"].splitlines()[-1 - b["distance"] : -1]}
                            )
                        )
                        text = prompt + "\n" + answer
                        metadata = dict(
                            id=key,
                            commits=d["commits"],
                            source=name,
                            tokens=size(text),
                            label=size(answer),
                            restore=True,
                            distance=b["distance"],
                            features=d["features"],
                        )
                    h = digest(prompt)
                    if h in prompts:
                        stats["repeat_prompt"] += 1
                        continue
                    seen.add(key)
                    prompts.add(h)
                    if game:
                        origins.add(d["doc"])
                        openings[d["group"]] += 1
                    stats["documents"] += 1
                    stats["tokens"] += metadata["tokens"]
                    stats["label"] += metadata["label"]
                    stats["restore"] += metadata["restore"]
                    print(json.dumps(dict(id=key, text=text)), file=text_file)
                    print(json.dumps(metadata, sort_keys=True), file=refs)
        if game:
            stats["openings"] = len(openings)
            stats["top10"] = sum(n for _, n in openings.most_common(10))
        report[name] = stats
        print(name, stats, flush=True)
    (out / "counts.json").write_text(json.dumps(report, indent=2, sort_keys=True))
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (out / "SHA256SUMS").write_text(
        "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out)}\n" for p in files)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pilot", type=Path)
    parser.add_argument("scale", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("projects", nargs="+")
    args = parser.parse_args()
    for directory in ["sources", "text", "notices"]:
        (args.out / directory).mkdir(exist_ok=True, parents=True)
    run(args.pilot, args.scale, args.out, args.projects)
