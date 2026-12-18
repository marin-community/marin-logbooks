# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify the archived and lowered Rust tasks before dispatch."""

import base64
import hashlib
import json
import os
import subprocess
import zlib
from pathlib import Path

from common import ROOT, read, save
from convert_fresh import REVISION, lower, supplement
from native import checked_task
from rust_path import CARGO_PREFIX, CASES, PREVIOUS

from experiments.post_training.task_curation.datasets.swe_rebench_v2.grader_warmup import (
    SOURCE_INPUT,
    native_grader_test,
)


def protected(root, key, expected):
    data = (root / "specs" / "one" / f"{key}.json").read_bytes()
    assert hashlib.sha256(data).hexdigest() == expected
    resources = json.loads(data)["resources"]["verifier"]
    files = {entry["path"]: base64.b64decode(entry["source"]["content_base64"]) for entry in resources}
    payload = files[SOURCE_INPUT]
    tests = json.loads(zlib.decompress(payload))["tests"]
    cfg = json.loads(bytes.fromhex(tests["config.json"]))
    return files, tests, cfg, native_grader_test(payload)


def main():
    q = Path(os.environ["Q"])
    assert subprocess.check_output(["git", "-C", str(q), "rev-parse", "HEAD"], text=True).strip() == REVISION
    assert Path(supplement.__file__).is_relative_to(q)
    assert not (ROOT / "attempts").exists()
    (ROOT / "converted").mkdir(exist_ok=True)
    items = read(ROOT / "packaging.json")
    assert [item["instance_id"] for item in items] == list(CASES.values())
    baseline = {row["key"]: row for row in read(PREVIOUS / "converted.json")}
    catalog = []
    for item in items:
        key = item["instance_id"]
        original, before, cfg, old = protected(PREVIOUS, key, item["original_taskspec_sha256"])
        changed, after, patched, new = protected(ROOT, key, item["taskspec_sha256"])
        assert new.command == CARGO_PREFIX + old.command and new.test_env == old.test_env
        assert new.grader_uid == old.grader_uid == 10002
        assert patched == {**cfg, "test_cmd": new.command}
        for name in ("instruction.md", "environment/Dockerfile"):
            assert original[name] == changed[name]
        for name in ("grade.py", "test.patch"):
            assert before[name] == after[name]
        row = lower(item)
        for name in ("image", "base", "recipe", "parser", "f2p_count", "p2p_count"):
            assert row[name] == baseline[key][name]
        assert row["spec_sha"] != baseline[key]["spec_sha"]
        task = checked_task(row)
        assert new.command in task.environment_requirements.setup_commands[-1]
        catalog.append(row)
        print("verified", key, "unchanged image, checkout, tests, prompt and grader, matched warm-up")
    save(ROOT / "converted.json", catalog)
    print("catalog sha256", hashlib.sha256((ROOT / "converted.json").read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
