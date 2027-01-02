# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Matched employee orientation and Slack context panels for one fixed policy."""

import argparse
import json
import logging
from hashlib import sha256
from pathlib import Path

from marin.inference.config import ServedModelConfig
from marin.inference.serve import local_inference
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.festival.browser import desk_catalog
from experiments.post_training.mismatch_probe.metrics import prompt_cluster_bootstrap
from experiments.post_training.office.desk_eval import CHIPS, CONTEXT, SERVER

from .api_transfer import DRAWS, POLICIES
from .desk_sample import History, Panel, fingerprint, score_in_session

CONDITIONS = ("orientation", "handoff", "thread")
CHANNEL = ("dialogue", "interruptions", "corrections")
THREAD_DIGEST = "6948b533b2ce1b055596e8b72862bbe097cee74e5736e854b23d7ebfc665d691"
BASE = "28fc917815fcc888d0edf1f474cf74abe5cd6aa16e7f33a875a17cb2a74b9f93"


def conditions(manifest: dict[str, str]) -> tuple[str, ...]:
    for names in (CONDITIONS, CHANNEL):
        if set(names) == manifest.keys():
            return names
    raise ValueError("Unexpected comparison conditions")


def evaluate(label: str, root: StoragePath, digest: str, weights: StoragePath):
    configure_coreweave_s3()
    manifest = (root / "panels.json").read_bytes()
    if sha256(manifest).hexdigest() != digest:
        raise ValueError("Unexpected panel set")
    panels = json.loads(manifest)
    identity = fingerprint(weights)
    if identity != POLICIES[label]:
        raise ValueError("Unexpected policy")
    config = ServedModelConfig(weights=str(weights), api_model="snowball", tensor_parallel_size=1, max_model_len=CONTEXT)
    with local_inference(config, SERVER, num_chips=CHIPS) as session:
        for condition in conditions(panels):
            directory = root / condition
            output = directory / f"{label}.json"
            panel = Panel(panels[condition], identity, DRAWS)
            if output.exists():
                report = json.loads(output.read_text())
                if (report["archive"], report["fingerprint"], len(report["rows"])) != (
                    panel.archive,
                    identity,
                    120 * DRAWS,
                ):
                    raise ValueError("Unexpected previous output")
                continue
            score_in_session(
                f"{condition}/{label}",
                directory / "shop2.parquet",
                output,
                History.INTERLEAVED,
                panel,
                session.model.endpoint,
                40,
            )


def compare(root: Path):
    manifest = json.loads((root / "panels.json").read_bytes())
    names = conditions(manifest)
    control, digest = ("thread", THREAD_DIGEST) if names == CHANNEL else ("original", BASE)
    tasks = desk_catalog(root / control / "shop2.parquet", digest)
    keys = sorted(tasks)
    labels = [tasks[k].labels["family"] for k in keys]
    assert len(keys) == 120 and len(set(labels)) == 8
    scores = {}
    for condition in (control, *names):
        panel = json.loads((root / condition / "verified_scores.json").read_bytes())
        expected = digest if condition == control else manifest[condition]
        assert panel["archive"] == expected and panel["scores"].keys() == tasks.keys()
        scores[condition] = panel["scores"]
    for model in POLICIES:
        for before, after in (
            (control, names[0]),
            (names[0], names[1]),
            (names[1], names[2]),
            (control, names[1]),
            (names[0], names[2]),
            (control, names[2]),
        ):
            pairs = [(scores[before][key][model], scores[after][key][model]) for key in keys]

            def differences(indices: list[int], pairs=pairs):
                return {"change": sum(pairs[i][1] - pairs[i][0] for i in indices) / (DRAWS * len(indices))}

            estimate = prompt_cluster_bootstrap(labels, differences, seed=206, draws=20000)
            print(model, before, after, estimate.point, estimate.intervals)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="action", required=True)
    run = cmds.add_parser("evaluate")
    run.add_argument("label", choices=POLICIES)
    run.add_argument("root", type=StoragePath)
    run.add_argument("digest")
    run.add_argument("weights", type=StoragePath)
    cmds.add_parser("compare").add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.action == "compare":
        compare(args.directory)
    else:
        evaluate(args.label, args.root, args.digest, args.weights)
