# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare declared runtime dependencies without executing repository commands."""

import argparse
import base64
import csv
import hashlib
import json
import re
import zlib
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from common import MISSING, ROOT, manifest, read, save
from huggingface_hub import HfFileSystem
from inventory import SUPPLEMENT, batches

CARGO_PATH = "/usr/local/cargo/bin"
SOURCE = "setup_files/taskcompendium-source-input.zlib"
FLAGS = {
    "cargo": r"\bcargo\b",
    "cargo_path": re.escape(CARGO_PATH),
    "cargo_root": r"/root/\.cargo/bin",
    "cargo_prefix": r"^export PATH=/root/\.cargo/bin:/usr/local/cargo/bin:\$PATH && ",
    "workspace_home": r"HOME=/workspace\b",
    "julia": r"\bjulia\b",
    "sbt": r"\bsbt\b",
    "mix": r"\bmix\b",
    "swift": r"\bswift\b",
    "local_hex": r"mix local\.hex",
    "path": r"\bPATH=",
    "dart": r"\bdart\b",
    "flutter": r"\bflutter\b",
}


def observe(counter, command):
    counter["rows"] += 1
    for name, pattern in FLAGS.items():
        if re.search(pattern, command):
            counter[name] += 1


def inspect_package(wrapper):
    files = {
        item["path"]: base64.b64decode(item["source"]["content_base64"])
        for item in wrapper["resources"]["verifier"]
        if item["path"] in ("environment/Dockerfile", SOURCE)
    }
    image = files["environment/Dockerfile"].decode().splitlines()[0].removeprefix("FROM ")
    if SOURCE not in files:
        return image, None, "", None
    payload = json.loads(zlib.decompress(files[SOURCE]))
    config = json.loads(bytes.fromhex(payload["tests"]["config.json"]))
    script = bytes.fromhex(payload["tests"]["test.sh"]).decode()
    # Use the command actually run, since the main release repairs some commands.
    command = script.split("<<'HARBOR_TEST_CMD_EOF'\n", 1)[1].split("\nHARBOR_TEST_CMD_EOF\n", 1)[0]
    return image, config["log_parser"], command, payload["contract"]["native"]["shared_controller_sha256"]


def command_hash(command):
    return hashlib.sha256(command.encode()).hexdigest()


def compare(packages, dest):
    groups = {(r["base"], r["parser"]): r["count"] for r in manifest()["groups"]}
    cases = {pair: Counter() for pair in groups}
    images = {}
    contracts = set()
    commands = set()
    for row in read(ROOT / "converted.json"):
        spec = read(ROOT / "specs" / "one" / (row["key"] + ".json"))
        image, parser, command, controller = inspect_package(spec)
        image = image.replace("ghcr.io/marin-community", "cr.hf.co/open-athena")
        assert image == row["image"] == images.setdefault(row["group"], image)
        assert parser == row["parser"]
        contracts.add(controller)
        pair = row["recipe"], parser
        observe(cases[pair], command)
        commands.add((image, *pair, command_hash(command)))
    main = {}
    bases = {base for base, parser in groups}
    counts = Counter()
    main_images = {}
    controller_counts = Counter()
    source = pq.ParquetFile(packages, pre_buffer=False)
    assert source.metadata.num_rows == 7207
    for batch in source.iter_batches(columns=["task_spec", "task_sha256"], batch_size=4, use_threads=False):
        for row in batch.to_pylist():
            assert command_hash(row["task_spec"]) == row["task_sha256"]
            spec = json.loads(row["task_spec"])
            labels = spec["labels"]
            base = labels["swe_rebench_declared_base"]
            group = labels["swe_rebench_base_group"]
            image, parser, command, controller = inspect_package(spec)
            assert image == main_images.setdefault(group, image)
            pair = base, parser
            controller_counts[controller] += 1
            stats = main.setdefault(pair, Counter())
            observe(stats, command)
            counts["rows"] += 1
            counts["source_input"] += controller is not None
            counts["controller_in_sample"] += controller in contracts
            counts["base_in_population"] += base in bases
            counts["image_in_sample"] += images.get(group) == image
            if pair in groups and images.get(group) == image:
                counts["same_image_base_parser"] += 1
                counts["same_command"] += (image, *pair, command_hash(command)) in commands
                stats["same_command"] += (image, *pair, command_hash(command)) in commands
    assert counts["rows"] == 7207
    counts["population_with_main_pair"] = sum(groups.get(pair, 0) for pair in main)
    report = {
        "totals": counts,
        "panel_images": images,
        "main_images": main_images,
        "panel_controllers": list(contracts),
        "main_controllers": controller_counts,
        "recipes": [
            dict(
                base=a,
                parser=b,
                population=groups.get((a, b), 0),
                panel=cases.get((a, b), {}),
                main=main.get((a, b), {}),
            )
            for a, b in dict.fromkeys([*groups, *main])
        ],
    }
    save(dest / "main-overlap.json", report)
    print(
        counts, "shared digests", images.keys() & main_images.keys(), "per-source digests", len(images), len(main_images)
    )


def count_source(dest):
    expected = {(r["base"], r["parser"]): r["count"] for r in manifest()["groups"]}
    stats = {pair: Counter() for pair in expected}
    seen = set()
    cols = [
        "instance_id",
        "meta.llm_metadata.code",
        "install_config.base_image_name",
        "install_config.log_parser",
        "install_config.test_cmd",
    ]
    for _, offset, batch in batches(HfFileSystem(token=False), "SWE-rebench-V2-PRs", SUPPLEMENT, 3, cols):
        if not offset:
            print("starting shard", len(seen), "distinct IDs so far")
        for row in batch.to_pylist():
            key = row["instance_id"].casefold()
            if key in seen:
                continue
            seen.add(key)
            if ((row["meta"] or {}).get("llm_metadata") or {}).get("code") != "A":
                continue
            cfg = row["install_config"]
            observe(stats[cfg["base_image_name"], cfg["log_parser"]], cfg["test_cmd"] or "")
    assert len(seen) == 122910
    assert {k: c["rows"] for k, c in stats.items()} == expected
    save(dest / "source-commands.json", [dict(base=a, parser=b, counts=c) for (a, b), c in stats.items()])
    print("verified all", sum(expected.values()), "eligible PRs")


def focus(dest, panel):
    """Partition candidate counts by the evidence available for each base and parser."""
    earlier = {
        row["instance_id"]: (row["base_image_name"], row["log_parser"])
        for directory in ("exact-a-pilot", "atlas-sample")
        for row in read(ROOT.parent / directory / "manifest.json")["sample"]
    }
    with panel.open() as stream:
        successes = [r for r in csv.DictReader(stream) if r["status"].startswith("qualified_")]
    assert len(successes) == 88
    seen = Counter(earlier[r["key"]] for r in successes)
    # This is a descriptive triage table. The failures observed in December do not define a language filter.
    repeated = {
        "parse_log_cargo": "cargo unavailable",
        "parse_log_scala_v2": "sbt unavailable",
        "parse_log_scala_v3": "sbt unavailable",
        "parse_log_julia": "julia unavailable",
        "parse_log_elixir": "Hex missing",
        "parse_log_junit": "Swift workspace lock",
    }
    totals = Counter()
    with (ROOT / "by-recipe.csv").open() as source, (dest / "focus.csv").open("w") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "decision",
                "runtime",
                "base",
                "parser",
                "eligible",
                "fresh_draws",
                "fresh_qualified",
                "earlier_qualified",
                "shared_failure",
            ]
        )
        for row in csv.DictReader(source):
            parser = row["parser"]
            previous = seen[row["base"], parser]
            if int(row["qualified"]) or previous:
                action = "working"
            elif parser in MISSING:
                action = "parser"
            elif parser in repeated:
                action = "diagnose"
            else:
                action = "sample"
            totals[action] += int(row["population"])
            writer.writerow(
                [
                    action,
                    row["runtime"],
                    row["base"],
                    parser,
                    row["population"],
                    row["drawn"],
                    row["qualified"],
                    previous,
                    repeated.get(parser, ""),
                ]
            )
    assert sum(totals.values()) == 68608
    print(
        totals,
        "prior qualifiers over 900 seconds",
        sum(max(float(row["reference_seconds"]), float(row["unchanged_seconds"])) > 900 for row in successes),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("dest", type=Path)
    modes = cli.add_mutually_exclusive_group(required=True)
    modes.add_argument("--main", type=Path)
    modes.add_argument("--panel", type=Path)
    modes.add_argument("--supplement", action="store_true")
    args = cli.parse_args()
    if args.main:
        compare(args.main, args.dest)
    elif args.panel:
        focus(args.dest, args.panel)
    else:
        count_source(args.dest)
