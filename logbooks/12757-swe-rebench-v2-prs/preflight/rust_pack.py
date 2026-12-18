# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build five new packages, changing only the test command's search path."""

import hashlib
import json
from pathlib import Path

import package_pilot
from common import CODE, DRAW_SHA, ROOT, read, save
from fetch_exact_a import check_row
from rust_path import CARGO_PREFIX, CASES, PREVIOUS


def selected():
    manifest = (PREVIOUS / "manifest.json").read_bytes()
    assert hashlib.sha256(manifest).hexdigest() == DRAW_SHA
    seen = set()
    rows = {}
    for item in sorted(json.loads(manifest)["sample"], key=lambda r: r["order_key"]):
        base = item["base_image_name"]
        repo = item["repo"].casefold()
        if item["log_parser"] != "parse_log_cargo" or base in rows or repo in seen:
            continue
        original = PREVIOUS / "attempts" / item["order_key"][:16] / "reference-1"
        if not original.exists():
            continue
        result = read(original / "receipt.json")
        if (
            result["status"] != "no_test_evidence"
            or "cargo: command not found" not in (original / "test_output.log").read_text()
        ):
            continue
        assert result["key"] == item["instance_id"] and result["closed"]
        rows[base] = item
        seen.add(repo)
    assert {base: item["instance_id"] for base, item in rows.items()} == CASES
    return rows.values()


def main():
    assert ROOT.resolve() != PREVIOUS.resolve() and not (ROOT / "attempts").exists()
    fingerprint = hashlib.sha256()
    for path in (Path(package_pilot.__file__), Path(__file__), CODE / "rust_path.py"):
        fingerprint.update(path.read_bytes())
    importer = "sha256:" + fingerprint.hexdigest()
    originals = {x["instance_id"]: x for x in read(PREVIOUS / "packaging.json")}
    specs = ROOT / "specs" / "one"
    specs.mkdir(parents=True, exist_ok=True)
    (ROOT / "rows").mkdir(exist_ok=True)
    records = []
    for item in selected():
        key = item["instance_id"]
        raw = (PREVIOUS / "rows" / f"{key}.json").read_bytes()
        source = json.loads(raw)
        original = originals[key]
        assert original["state"] == "wrapped" and check_row(source, item)
        assert (
            package_pilot.sha(json.dumps(source, sort_keys=True, ensure_ascii=False).encode()) == original["row_sha256"]
        )
        cfg = source["install_config"]
        assert cfg["test_cmd"].startswith("cargo ") and "/usr/local/cargo/bin" not in cfg["test_cmd"]
        # Apply the same prefix that the main tasks use. Each export must run in the test shell itself.
        changed = {**source, "install_config": {**cfg, "test_cmd": CARGO_PREFIX + cfg["test_cmd"]}}
        task, metadata = package_pilot.package(item, changed, importer, language="rust", cpus=1, memory_mb=4096)
        for field in ("base_image", "fail_to_pass", "pass_to_pass", "test_patch_sha256", "test_files"):
            assert metadata[field] == original[field]
        assert metadata["task_id"] != original["task_id"]
        (ROOT / "rows" / f"{key}.json").write_bytes(raw)
        (specs / f"{key}.json").write_text(task)
        records.append(
            {
                **item,
                **metadata,
                "original_row_sha256": original["row_sha256"],
                "original_taskspec_sha256": original["taskspec_sha256"],
            }
        )
        print("packaged", key, item["base_image_name"])
    save(ROOT / "packaging.json", records)


if __name__ == "__main__":
    main()
