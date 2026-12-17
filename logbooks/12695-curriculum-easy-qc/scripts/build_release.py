# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build the repaired curriculum_easy release rows from the pinned selection derivative.

Each repair record declares the task, its action and its edits: the replaced verifier test file
(and optional tests-dir conftest), the corrected ``candidate_modules``, and the new verifier
environment. The new environment keeps the pinned docker_build shape and swaps in the extended
lock, a freshly built runtime archive, and the built environment's files archive. Unrepaired rows
stay byte-identical. Excluded rows are dropped and recorded.
"""

import argparse
import base64
import hashlib
import io
import json
import tarfile
from pathlib import Path

from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.runtime.local import EXECUTABLE_MODE, RUNTIME_PACKAGES, context_files

NEW_LOCK_URL = "s3://marin-us-east-02a/marin/images/env-fc2c155fd0c2eb6c/2026.10.08/requirements.lock"

# short id -> repair action and fields from the authoring passes.
REPAIRABLE = {
    "5e030af33c00": (
        "batch2",
        [
            "__init__",
            "app.__init__",
            "app.whatlies",
            "app.whatlies.language",
            "whatlies",
            "whatlies.language",
            "language",
        ],
    ),
    "cb0200d0d3c2": (
        "batch2",
        [
            "__init__",
            "app.__init__",
            "app.medspacy",
            "app.medspacy.util",
            "app.medspacy.preprocess",
            "medspacy",
            "medspacy.util",
            "medspacy.preprocess",
        ],
    ),
    "02ba41a8ce8a": ("batch2", None),
    "956111c63ce1": ("batch2", None),
    "3fedce8289dc": (
        "batch2",
        [
            "__init__",
            "app.__init__",
            "app.structure",
            "structure",
            "app.ebbef2p",
            "app.ebbef2p.__init__",
            "app.ebbef2p.structure",
            "ebbef2p",
            "ebbef2p.structure",
        ],
    ),
    "9fca091a6c28": ("batch2", None),
    "4590ef2358fa": ("batch2", None),
    "2a585f392b4c": ("batch1", None),
    "5b6203556832": ("batch1", None),
    "8bb8de75d128": ("batch1", None),
    "92b058433341": ("batch1", None),
    "8f79724bf9a7": ("batch1", None),
    "e7ecb480d128": ("batch1", None),
    "55c14d5b441d": (
        "batch1",
        [
            "__init__",
            "app.__init__",
            "app.cogeo",
            "app.profiles",
            "app.rio_cogeo",
            "app.rio_cogeo.__init__",
            "app.rio_cogeo.cogeo",
            "app.rio_cogeo.profiles",
            "cogeo",
            "profiles",
            "rio_cogeo",
            "rio_cogeo.cogeo",
            "rio_cogeo.profiles",
        ],
    ),
    "33770ab648ee": ("batch3", None),
    "be0d2eefdc64": ("batch3", None),
    "c47a3bbf4e48": ("batch3", None),
    "d51c97715a54": ("batch3", None),
    "e05d2b9a6acb": ("batch3", None),
    "e6534fddaecd": ("batch3", None),
    "a4f247d11db5": ("batch3", ["app.solution", "solution"]),
    "bcefaf6e0980": ("batch3", None),
}
EXCLUDED = {
    "00bf63a512b6": "pymc3 imports are intrinsic to the trusted test; Theano-PyMC 1.1.2 cannot build on the pinned Python 3.12 (configparser.SafeConfigParser removed) and conflicts with the environment's numpy 2.x stack, so the grader dependency cannot be pinned (uv pip compile receipt in STATUS.md).",
    "4d61909ec0cb": "prompt and hidden test describe different deliverables: the prompt declares a bash script driven by a fixed path, the test drives an undeclared Python generator generate_conky_manager_script(script_path, liste_path); the import-contract fix cannot reconcile them without inventing semantics the spec does not state.",
    "0494f28a8edd": "the prompt's stated backward traversal contradicts the hidden tests: with all-zero parents and max_sequence_length == max_time the prompt's algorithm follows parent_ids at every step and collapses non-zero beams to beam 0, while the tests expect identity for full-length sequences (batch 1 beam 1: expected 1001,1011,1021,1031, prompt yields 1001,1011,1020,1030); the real TensorFlow-Addons GatherTree kernel disagrees with the expected values as well, so the passing semantics were derived from the tests, not from the spec.",
}


def runtime_archive() -> bytes:
    """A deterministic tar.gz of the verifyit runtime packages, as the verifier image extracts it."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for package in RUNTIME_PACKAGES:
            for file in context_files(package):
                path = package / file.path
                info = tar.gettarinfo(str(path), arcname=f"{package.name}/{file.path}")
                info.mtime = 0
                info.mode = 0o755 if file.mode == EXECUTABLE_MODE else 0o644
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                with path.open("rb") as stream:
                    tar.addfile(info, stream)
    return buffer.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pinned", required=True, type=Path, help="lowered pinned release parquet to repair")
    parser.add_argument("--repairs", required=True, type=Path, help="per-task repair records: <batch>/<short id>/")
    parser.add_argument("--out", required=True, type=Path, help="repaired tasks parquet to write")
    parser.add_argument("--receipt", required=True, type=Path, help="receipt JSON to write")
    args = parser.parse_args()

    configure_coreweave_s3()
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = pq.read_table(args.pinned).to_pylist()
    new_lock = StoragePath(NEW_LOCK_URL).read_bytes()
    new_files = StoragePath(NEW_LOCK_URL.rsplit("/", 1)[0] + "/files.tar").read_bytes()
    new_runtime = runtime_archive()
    print("new lock bytes:", len(new_lock), "| files.tar:", len(new_files), "| runtime.tar.gz:", len(new_runtime))

    changed = {}
    excluded = {}
    kept = []
    seen_repairs = set()
    for row in rows:
        task_id = row["id"]
        short = task_id.rsplit("-", 1)[-1][:12]
        if short in EXCLUDED:
            excluded[task_id] = EXCLUDED[short]
            continue
        if short not in REPAIRABLE:
            kept.append(row)
            continue
        batch, candidates = REPAIRABLE[short]
        repair = args.repairs / batch / short
        spec = json.loads(row["task_spec"])
        verifier_resources = spec["resources"]["verifier"]
        assert len(verifier_resources) == 1 and verifier_resources[0]["path"] == "test_curriculum.py"
        verifier_resources[0]["source"]["content_base64"] = base64.b64encode(
            (repair / "test_curriculum.py").read_bytes()
        ).decode()
        conftest = repair / "conftest.py"
        if conftest.is_file():
            spec["resources"]["verifier"].append(
                {
                    "path": "conftest.py",
                    "source": {
                        "kind": "inline_file",
                        "content_base64": base64.b64encode(conftest.read_bytes()).decode(),
                    },
                }
            )
        if candidates is not None:
            spec["grader"]["parameters"]["candidate_modules"] = candidates
        files = {file["path"]: file for file in spec["grader"]["placement"]["environment"]["docker_build"]["files"]}
        files["requirements.lock"]["source"]["content_base64"] = base64.b64encode(new_lock).decode()
        files["runtime.tar.gz"]["source"]["content_base64"] = base64.b64encode(new_runtime).decode()
        files["files.tar"]["source"]["content_base64"] = base64.b64encode(new_files).decode()
        text = json.dumps(spec, separators=(",", ":"), ensure_ascii=False)
        row["task_spec"] = text
        row["task_sha256"] = hashlib.sha256(text.encode()).hexdigest()
        reason = "verifier test import contract fixed to the declared deliverable"
        if conftest.is_file():
            reason += "; tests-dir conftest restores the mechanical bootstrap the trusted test needs"
        if candidates is not None:
            reason += "; candidate_modules corrected to the declared deliverable"
        reason += "; verifier environment switched to the extended curriculum grader lock env-fc2c155fd0c2eb6c"
        changed[task_id] = reason
        seen_repairs.add(short)
        kept.append(row)
    missing = (set(REPAIRABLE) | set(EXCLUDED)) - seen_repairs - set(EXCLUDED)
    assert not missing, f"repair records without matching rows: {sorted(missing)}"

    table = pa.Table.from_pylist(kept, schema=pq.read_schema(args.pinned))
    out = args.out
    pq.write_table(table, out, compression="zstd")
    sha = hashlib.file_digest(out.open("rb"), "sha256").hexdigest()
    receipt = {
        "source": str(args.pinned),
        "rows": len(kept),
        "source_rows": len(rows),
        "tasks_sha256": sha,
        "changed": changed,
        "excluded": excluded,
    }
    args.receipt.write_text(json.dumps(receipt, indent=1) + "\n")
    print(json.dumps({"rows": len(kept), "changed": len(changed), "excluded": len(excluded), "sha256": sha}))


if __name__ == "__main__":
    main()
