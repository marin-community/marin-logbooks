# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Summarize the frozen pilot, counting every attempt in the resource denominator."""

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime
from statistics import median

import pyarrow as pa
import pyarrow.parquet as pq
from inventory import HERE, OUT
from read_control import evidence


def summary(repair=False, extension=False):
    output = OUT / "scipy-repair" if repair else OUT
    replay = output if repair else OUT / "replay"
    prefix = "p12757s" if repair else "p12757"
    tasks = json.loads((HERE / "pilot.json").read_text())["sample"]
    manifest = HERE / "packaging.json"
    if extension:
        output = OUT / "extension"
        replay = output / "replay"
        manifest = output / "packaging.json"
        samples = json.loads((HERE / "three-repo-extension.json").read_text())["sample"]
        tasks = [r for sample in samples.values() for r in sample]
    totals = []
    mechanical = []
    ids = {r["instance_id"]: r for r in json.loads(manifest.read_text())}
    observed_seconds = []
    setup_seconds = []
    sandbox_ids = set()
    for task in tasks:
        if extension:
            prefix = "p12757-" + task["repository"].split("/")[1]
        key = task["instance_id"]
        if repair and key != "xgcm__xgcm-456":
            continue
        controls = []
        signatures = {"nop": [], "oracle": []}
        for directory in sorted(replay.glob(f"attempt-*/{prefix}-{key.rsplit('-', 1)[1]}-*")):
            name = directory.name
            agent, repeat = name.split("-")[-2:]
            path = directory / "results" / name
            if not (path / "result.json").exists():
                continue
            data = json.loads((path / "result.json").read_text())
            logs = [line.split(" {", maxsplit=1) for line in (directory / "lifecycle.log").read_text().splitlines()]
            events = [
                (datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S,%f"), json.loads("{" + payload)) for stamp, payload in logs
            ]
            lifecycle = {e["event"]: t for t, e in events}
            record = evidence(path, key, agent)
            signature = json.dumps({k: record.get(k) for k in ("reward", "exception", "f2p", "p2p")}, sort_keys=True)
            signatures[agent].append(hashlib.sha256(signature.encode()).hexdigest())
            for _, e in events:
                if e["event"] == "created":
                    assert e["sandbox_id"] not in sandbox_ids
                    sandbox_ids.add(e["sandbox_id"])
            if "deleted" in lifecycle:
                seconds = (lifecycle["deleted"] - lifecycle["create_requested"]).total_seconds()
                observed_seconds.append(seconds)
            else:
                seconds = None
            setup = None
            if data.get("agent_setup") and data.get("environment_setup"):
                setup = (
                    datetime.fromisoformat(data["agent_setup"]["started_at"])
                    - datetime.fromisoformat(data["environment_setup"]["started_at"])
                ).total_seconds()
                setup_seconds.append(setup)
            controls.append(
                dict(
                    agent=agent,
                    repeat=int(repeat),
                    attempt=directory.parent.name,
                    result=record["outcome"],
                    reward=record["reward"],
                    exception=record["exception"],
                    f2p=dict(Counter(record.get("f2p", {}).values())),
                    p2p=dict(Counter(record.get("p2p", {}).values())),
                    other_failed_tests=record.get("other_failures", []),
                    sandbox_seconds=seconds,
                    provision_and_setup_seconds=setup,
                    evidence=str(path.relative_to(OUT)),
                    evidence_sha256={
                        str(f.relative_to(path)): hashlib.sha256(f.read_bytes()).hexdigest()
                        for f in [path / "result.json", *(path / "verifier").glob("*")]
                        if f.is_file()
                    },
                    task_checksum=data["task_checksum"],
                )
            )
        passed = {(c["agent"], c["repeat"]) for c in controls if c["result"] == "pass"}
        repeated = all(len(values) == 2 and len(set(values)) == 1 for values in signatures.values())
        same_package = len({c["task_checksum"] for c in controls}) == 1
        binary_pairs = {
            (c["agent"], c["repeat"])
            for c in controls
            if c["reward"] == (1 if c["agent"] == "oracle" else 0) and not c["exception"]
        }
        verified = (
            len(passed) == 4
            and repeated
            and same_package
            and all(c["result"] == "pass" and c["sandbox_seconds"] is not None for c in controls)
        )
        totals.append(
            dict(
                instance_id=key,
                mechanical_pass=verified,
                binary_rewards_match=len(binary_pairs) == 4,
                same_named_outcomes_on_repeats=repeated,
                same_package=same_package,
                controls=controls,
            )
        )
        if verified:
            blob = (output / "specs" / f"{key}.json").read_bytes()
            if not repair:
                assert hashlib.sha256(blob).hexdigest() == ids[key]["taskspec_sha256"]
            mechanical.append(dict(id=json.loads(blob)["id"], task_spec=blob.decode(), instance_id=key))
    schema = pa.schema([("id", pa.string()), ("task_spec", pa.string()), ("instance_id", pa.string())])
    result = dict(
        sampled=len(totals),
        trials_finished=sum(len(t["controls"]) for t in totals),
        fresh_sandboxes=len(sandbox_ids),
        mechanically_verified=len(mechanical),
        sandbox_request_to_delete_hours=sum(observed_seconds) / 3600,
        median_provision_and_setup_seconds=median(setup_seconds) if setup_seconds else None,
        rows=totals,
    )
    (output / "control-summary.json").write_text(json.dumps(result, indent=2) + "\n")
    pq.write_table(pa.Table.from_pylist(mechanical, schema=schema), output / "mechanically-verified.parquet")
    print({k: v for k, v in result.items() if k != "rows"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scipy-repair", action="store_true")
    parser.add_argument("--extension", action="store_true")
    args = parser.parse_args()
    summary(args.scipy_repair, args.extension)
