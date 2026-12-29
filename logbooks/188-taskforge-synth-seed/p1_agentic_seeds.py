# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage independent proposal cells using the source environments screened in W0."""

import argparse
import itertools
import json
import random
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path, PurePosixPath

from decon_variants import reference_rows, retrieval, scan
from families import FAMILIES
from marin.datakit.decon_keys import text_stream
from p1_quality import verifier_instructions
from p1_seeds import authoring_record, qualified_seed_rows
from propose import proposal
from rigging.filesystem.storage_path import StoragePath
from taskforge.model.content_hash import digest
from taskforge.model.proposal import Grounding, parse, render

ROOT = StoragePath("s3://marin-us-east-02a/marin/users/benfeuer/taskforge-188")
REFERENCES = ROOT / "t6/writer-references-v1"
OUTPUT = ROOT / "p1/agentic-seeds-v1"
W0 = ROOT / "w0/writer-p9-v6"
READY = ("tb2", "ot-tblite")
TARGET = 50
CAPABILITY_BRIEFS = {
    "tb2": {
        "builds": "Build and validate a small local package from checked-in sources.",
        "toolchains": "Work across a compiler, language runtime or build configuration using offline inputs.",
        "systems": "Diagnose process configuration or transform state using standard shell tools.",
        "data": "Build a reproducible local data transformation with explicit edge cases.",
        "machine_learning": "Inspect or transform small supplied model or experiment artifacts without training.",
        "games": "Implement or analyze an original deterministic board or logic game.",
        "defensive_configuration": "Audit or correct an offline configuration against explicit defensive rules.",
    },
    "ot-tblite": {
        "file_transforms": "Read realistic input files and generate precisely specified derived artifacts.",
        "shell_workflow": "Compose available system commands to complete a repeatable local workflow.",
        "application_setup": "Prepare a local application configuration and check a deterministic output.",
        "data_checks": "Find and resolve discrepancies in a small realistic structured input.",
    },
}


def read(path):
    return json.loads(path.read_text())


def seed_info(uri):
    return read(StoragePath(uri.removesuffix(".proposal.json") + ".resources") / "seed/env.json")


def seed_key(seed):
    return seed["source_id"], seed["task_id"]


def previous_run(families):
    used = defaultdict(set)
    weights = defaultdict(lambda: 1.0)
    for sample in (ROOT / "p0/driver-inputs/agentic/*/sample.json").glob():
        for item in read(sample)["sample"]:
            uri = item["proposal"]
            path = PurePosixPath(uri)
            family = path.parent.name
            if family not in READY:
                continue
            seed = seed_info(uri)
            knobs = families[family].knobs
            values = [seed["knobs"][key] for key, _ in knobs]
            leaf = seed["taxonomy_leaf"]
            used[family, seed_key(seed)].add((leaf, *values))
            pref = PurePosixPath(family, path.name.removesuffix(".proposal.json").removeprefix("slot-"))
            run = ROOT / "p0/agentic-v1" / sample.parent.name / str(pref) / "workpiece.json"
            if not run.exists():
                continue
            old = read(run)
            verdict = next((item.get("band") for item in reversed(old["decisions"]) if item["kind"] == "accept"), None)
            if verdict not in ("too_easy", "too_hard"):
                continue
            for index, (_, levels) in enumerate(knobs):
                neighbor = levels.index(values[index]) + (1 if verdict == "too_easy" else -1)
                if 0 <= neighbor < len(levels):
                    cell = list(values)
                    cell[index] = levels[neighbor]
                    weights[family, (leaf, *cell)] += 0.5
    return used, weights


def available_seeds():
    approved = {row["image"] for row in read(ROOT / "p0/image-preflight-v1.json") if row["startup"] == "ready"}
    evidence = {row["id"]: row for row in read(W0 / "seed-screen-input.json")}
    seeds = defaultdict(dict)
    for row in read(ROOT / "p0/w0-structural-admission-v2.json"):
        if row["family"] not in READY or row["reason"] or row["image"] not in approved:
            continue
        seed = seed_info(row["proposal"])
        seeds[row["family"]][seed_key(seed)] = seed, evidence[row["seed"]]
    return seeds


def qualified_proposals(
    name: str, manifest: StoragePath, output: StoragePath, *, images: frozenset[str] = frozenset()
) -> None:
    """Pair prequalified task inspiration with existing Available execution environments."""
    family = next(item for item in FAMILIES if item.name == name)
    root = output / name
    if (root / "sample.json").exists():
        raise ValueError("Qualified agentic proposals already exist at this prefix")
    rows = qualified_seed_rows(manifest, name)
    environments = [
        environment
        for environment, _ in available_seeds()[name].values()
        if not images or environment["docker_image"] in images
    ]
    if len(rows) < TARGET or not environments:
        raise ValueError("The wave requires 50 qualified seeds and an Available execution environment")
    selected = []
    capabilities = CAPABILITY_BRIEFS[name]
    for rank, (row, capability) in enumerate(zip(rows[:TARGET], itertools.cycle(capabilities)), 701):
        environment = environments[(rank - 701) % len(environments)]
        item = proposal(family, rank, environment, repair=False)
        record = {**authoring_record(row), "capability_category": capability}
        header = replace(
            item.header,
            source=replace(item.header.source, ref=row["source_url"], hash=digest(record)),
            resources=(*item.header.resources, "seed/evidence.json"),
            grounding=Grounding.GROUNDED,
        )
        instructions = (
            "Use the task pattern in /seed/evidence.json to design an independent offline task. "
            "The approved image is declared separately in /seed/env.json. "
            f"The required capability is {capability}. {capabilities[capability]} "
            "Use the assigned capability as the central workflow and write its name in the capability_category "
            "task label. Change the setting if the reference pattern does not support the required capability. "
            "Keep the workspace objective, worked oracle and independent controls. " + verifier_instructions(name)
        )
        document = render(replace(item, header=header, body=item.body + "\n\n" + instructions))
        parse(document)
        stem = f"slot-{rank:03d}"
        path = root / f"{stem}.proposal.json"
        evidence = root / f"{stem}.resources/seed"
        path.write_text(document)
        (evidence / "env.json").write_text(json.dumps(environment, sort_keys=True))
        (evidence / "evidence.json").write_text(json.dumps(record, sort_keys=True))
        selected.append({
            "rank": rank,
            "proposal": str(path),
            "seed_id": row["seed_id"],
            "capability_category": capability,
            "seed_qualification": row["seed_qualification"],
        })
    (root / "sample.json").write_text(json.dumps({"sample": selected}))
    print("P1_AGENTIC_QUALIFIED", name, len(selected), len(environments), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume-encoder", action="store_true")
    parser.add_argument("--qualified-family", choices=READY)
    parser.add_argument("--seed-manifest", type=StoragePath)
    parser.add_argument("--output", type=StoragePath)
    parser.add_argument("--image", action="append", default=[], help="Use this checked Available image digest")
    args = parser.parse_args()
    if args.image or any(value is not None for value in (args.qualified_family, args.seed_manifest, args.output)):
        if args.resume_encoder or not all((args.qualified_family, args.seed_manifest, args.output)):
            parser.error("Qualified agentic generation requires the family, seed manifest and output")
        qualified_proposals(args.qualified_family, args.seed_manifest, args.output, images=frozenset(args.image))
        return
    families = {family.name: family for family in FAMILIES}
    leaves = json.loads((Path(__file__).parent / "taxonomies/agentic.json").read_text())
    used, bias = previous_run(families)
    sources = available_seeds()
    rng = random.Random(18801)
    screens = []
    proposals = {}
    for name in READY:
        family = families[name]
        keys, levels = zip(*family.knobs, strict=True)
        cells = tuple(itertools.product(leaves[name], *levels))
        source_rows = list(sources[name].values())
        if not source_rows:
            raise ValueError(f"No checked source environment for {name}")
        ranked = sorted(itertools.product(source_rows, cells), key=lambda item: rng.expovariate(bias[name, item[1]]))
        drawn = [item for item in ranked if item[1] not in used[name, seed_key(item[0][0])]][:80]
        for rank, ((base, evidence), (leaf, *values)) in enumerate(drawn, 101):
            seed = {**base, "taxonomy_leaf": leaf, "knobs": dict(zip(keys, values, strict=True))}
            document = render(proposal(family, rank, seed, repair=False))
            identity = parse(document).header.id
            folder = OUTPUT / "synth" / name
            stem = f"slot-{rank:03d}"
            path = folder / f"{stem}.proposal.json"
            (folder / f"{stem}.resources/seed/env.json").write_text(json.dumps(seed, sort_keys=True))
            path.write_text(document)
            screens.append({**evidence, "id": identity})
            proposals[identity] = {"rank": rank, "proposal": str(path)}
        print("P1A_RENDERED", name, len(drawn), "source_environments", len(source_rows), flush=True)
    (OUTPUT / "seed-screen-input.json").write_text(json.dumps(screens))
    if args.resume_encoder:
        encoded = read(OUTPUT / "seed-decon-encoder-cpu.json")
    else:
        encoded = scan(str(OUTPUT), str(REFERENCES), device="cpu")
    if sum(family["submitted"] for family in encoded["families"].values()) != len(screens):
        raise ValueError("Encoder receipt has a different number of sources")
    flagged = set(encoded["flagged_seed_ids"])
    retrieval(str(OUTPUT), str(REFERENCES))
    heldout_ids, heldout_text = set(), set()
    for entry in read(REFERENCES / "_manifest.json")["benchmarks"]:
        for ref in reference_rows(REFERENCES, entry):
            heldout_ids.add(ref["id"].casefold())
            heldout_text.add(text_stream(ref["text"]))
    samples = defaultdict(list)
    rejected = Counter()
    for row in screens:
        name = row["family"]
        if (
            row["id"] in flagged
            or text_stream(row["text"]) in heldout_text
            or (f"{row['source_id']}:{row['task_id']}".casefold() in heldout_ids)
        ):
            rejected[name] += 1
            continue
        if len(samples[name]) < TARGET:
            samples[name].append(proposals[row["id"]])
    for name, rows in samples.items():
        (OUTPUT / name / "sample.json").write_text(json.dumps({"sample": rows}))
    receipt = {"target": TARGET, "admitted": {name: len(samples[name]) for name in READY}, "excluded": rejected}
    (OUTPUT / "admission.json").write_text(json.dumps(receipt, sort_keys=True))
    print("P1A_ADMISSION", json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
