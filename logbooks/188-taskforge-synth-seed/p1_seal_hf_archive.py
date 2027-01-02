# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Write the sealed Taskforge pilot artifacts to its private Hub dataset."""

import argparse
import gzip
import io
import json
import re
import shutil
import tarfile
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from huggingface_hub.errors import HfHubHTTPError
from p1_decon import read, write
from rigging.filesystem.storage_path import StoragePath
from rigging.redaction import redact_prefixed_secrets
from rigging.secrets import require_secret
from taskcompendium.models import TaskSpec

EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
BUFFER = 8 * 1024 * 1024


def checksum(path):
    with path.open("rb") as stream:
        digest = sha256()
        for chunk in iter(lambda: stream.read(BUFFER), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cleaned_text(value):
    return EMAIL.sub("[REDACTED EMAIL]", redact_prefixed_secrets(value))


def cleaned_value(value):
    if isinstance(value, str):
        return cleaned_text(value)
    if isinstance(value, dict):
        return {key: cleaned_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cleaned_value(item) for item in value]
    return value


def sanitize_history(path):
    if path.suffix == ".parquet":
        table = pq.read_table(path)
        original = table.to_pylist()
        sanitized = cleaned_value(original)
        if sanitized != original:
            pq.write_table(pa.Table.from_pylist(sanitized, schema=table.schema), path, compression="zstd")
    elif path.suffix in (".json", ".jsonl", ".csv", ".tsv", ".md"):
        text = path.read_text()
        sanitized = cleaned_text(text)
        if sanitized != text:
            path.write_text(sanitized)


def normalize_code_archive(original, output):
    with (
        tarfile.open(original, "r:gz") as source,
        output.open("wb") as stream,
        gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as compressed,
        tarfile.open(fileobj=compressed, mode="w") as archive,
    ):
        for member in source:
            member.uid = member.gid = 0
            member.uname = member.gname = ""
            if member.isfile():
                with source.extractfile(member) as stream:
                    raw = stream.read()
                try:
                    updated = cleaned_text(raw.decode()).encode()
                except UnicodeDecodeError:
                    updated = raw
                member.size = len(updated)
                archive.addfile(member, io.BytesIO(updated))
            else:
                archive.addfile(member)


def stage(source, local, expected=None):
    local.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as remote, local.open("wb") as stream:
        shutil.copyfileobj(remote, stream, BUFFER)
    observed = checksum(local)
    if expected is not None and observed != expected:
        raise ValueError("A release source differs from its inventory checksum")
    return observed


def history(root, inventory, code, logbooks_commit, release_dir):
    files = {}
    records = []
    for item in inventory["objects"]:
        if item["status"] != "verified":
            raise ValueError("The issue artifact inventory still has missing objects")
        relative = f"history/{item['path']}"
        local = release_dir / relative
        source_sha = stage(root / item["path"], local, expected=item["sha256"])
        sanitize_history(local)
        uploaded_sha = checksum(local)
        files[relative] = local
        records.append({**item, "archive_path": relative, "archive_sha256": uploaded_sha,
                        "redacted": source_sha != uploaded_sha})
    local = release_dir / "code" / "taskforge-188-code.tar.gz"
    local.parent.mkdir(parents=True)
    normalize_code_archive(code, local)
    files["code/taskforge-188-code.tar.gz"] = local
    manifest = release_dir / "archive-inventory.json"
    manifest.write_text(json.dumps({
        **inventory, "objects": records,
        "code_sha256": checksum(local),
        "code_pins": {
            "logbooks/188-taskforge-synth-seed": logbooks_commit,
            "taskforge-188-research-submit-runtime": "0946d97065bb41aa1301bad2f8b3e064ce93514a",
            "taskforge-188-workspace-validity-runtime": "3668e3aa9fcb8b1f449cf1cadad55f787ede181a",
            "taskforge-188-adversary-report-runtime": "e4b465d734529dc1fad72f2ce2118f83e5eb3f45",
            "reviewed_p1_launch": "104e643393ba",
        },
    }, indent=2, sort_keys=True) + "\n")
    files["archive-inventory.json"] = manifest
    return files


def release_files(roster, roster_sha, export_receipt, release_dir):
    receipt = read(export_receipt)
    if receipt.get("release_status") != "sealed" or receipt["source_roster_sha256"] != roster_sha:
        raise ValueError("Hub upload needs the exact sealed TaskSpec export")
    paths = {
        "sealed/roster.json": (roster, roster_sha),
        "sealed/tasks.parquet": (StoragePath(receipt["uri"]), receipt["sha256"]),
        "sealed/export-receipt.json": (export_receipt, None),
    }
    files = {}
    for name, (source, expected) in paths.items():
        local = release_dir / name
        stage(source, local, expected=expected)
        files[name] = local
    cleaned = scrub_task_copy(files["sealed/tasks.parquet"], receipt["rows"])
    receipt_path = release_dir / "sealed" / "archive-copy-receipt.json"
    receipt_path.write_text(json.dumps({
        "source_roster_sha256": roster_sha,
        "source_tasks_sha256": receipt["sha256"],
        "archive_tasks_sha256": checksum(files["sealed/tasks.parquet"]),
        "rows": receipt["rows"],
        "scrubbed_rows": cleaned,
    }, indent=2, sort_keys=True) + "\n")
    files["sealed/archive-copy-receipt.json"] = receipt_path
    card = release_dir / "README.md"
    card.write_text(
        "---\npretty_name: Taskforge #188 P1\n"
        "configs:\n- config_name: sealed\n  data_files: sealed/tasks.parquet\n---\n\n"
        "# Taskforge #188 P1\n\n"
        f"The sealed pilot archive contains {receipt['rows']} accepted TaskSpecs. "
        f"Contact or secret-like text was scrubbed in {cleaned} archived rows. "
        "The export receipt identifies the exact regional TaskSpec file for production RL, "
        "and the archive-copy receipt binds the separately hashed Hub copy. "
        "The archive inventory lists the earlier linked artifacts and the code pins.\n"
    )
    files["README.md"] = card
    return files


def scrub_task_copy(path, expected_rows):
    table = pq.read_table(path)
    if table.num_rows != expected_rows:
        raise ValueError("Sealed TaskSpec upload row count differs from its receipt")
    rows = table.to_pylist()
    cleaned = 0
    for row in rows:
        original = row["task_spec"]
        if sha256(original.encode()).hexdigest() != row["task_sha256"]:
            raise ValueError("A TaskSpec does not match its validated export hash")
        sanitized = cleaned_text(original)
        if sanitized != original:
            TaskSpec.model_validate_json(sanitized)
            row["task_spec"] = sanitized
            row["task_sha256"] = sha256(sanitized.encode()).hexdigest()
            cleaned += 1
    if cleaned:
        pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), path, compression="zstd")
    return cleaned


def publish(repo, files, message):
    token = require_secret("HF_RESTRICTED_WRITE_TOKEN")
    api = HfApi(token=token)
    try:
        info = api.repo_info(repo, repo_type="dataset")
        if not info.private:
            raise ValueError("The #188 archive requires a private Hugging Face dataset")
        commit = api.create_commit(
            repo, repo_type="dataset", commit_message=message,
            operations=[CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(path)) for name, path in files.items()],
        )
        def verify(entry):
            name, expected = entry
            downloaded = hf_hub_download(repo, name, repo_type="dataset", revision=commit.oid, token=token)
            if checksum(Path(downloaded)) != checksum(expected):
                raise ValueError("The Hugging Face artifact readback differs from its staged bytes")
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(verify, files.items()))
        if not api.repo_info(repo, repo_type="dataset", revision=commit.oid).private:
            raise ValueError("The uploaded revision did not verify as private")
    except HfHubHTTPError as error:
        raise SystemExit(f"P1_HF_ARCHIVE_HTTP {error.response.status_code}") from None
    return {"repo": repo, "commit": commit.oid, "verified_files": len(files)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo")
    parser.add_argument("--root", type=StoragePath)
    parser.add_argument("--issue-inventory", type=StoragePath)
    parser.add_argument("--code", type=Path)
    parser.add_argument("--logbooks-commit")
    parser.add_argument("--roster", type=StoragePath)
    parser.add_argument("--export-receipt", type=StoragePath)
    parser.add_argument("--upload-receipt", type=StoragePath, required=True)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="taskforge-188-hf-") as directory:
        release_dir = Path(directory)
        if args.roster:
            result = publish(args.repo, release_files(args.roster, args.roster.name.removesuffix(".json"),
                                                       args.export_receipt, release_dir),
                             "Publish sealed Taskforge P1 roster and TaskSpecs")
        else:
            result = publish(args.repo, history(
                args.root, read(args.issue_inventory), args.code, args.logbooks_commit, release_dir,
            ),
                             "Archive Taskforge P1 issue artifacts and code")
    write(args.upload_receipt, result)
    print("P1_HF_ARCHIVE_VERIFIED", json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
