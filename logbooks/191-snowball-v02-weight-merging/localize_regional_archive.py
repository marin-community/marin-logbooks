# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Publish a local FineStore snapshot over a byte-verified regional archive copy."""

import argparse
import hashlib
import json
import uuid
from datetime import UTC, datetime
from urllib.parse import urlsplit

from finestore.layout import CommitInfo, FineStoreLayout, HeadMetadata, Manifest
from finestore.reader import ReadView
from finestore.store import DataStore
from rigging.filesystem.conditional_object import conditional_object
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from taskcompendium.evaluation.corpus import evaluation_protocol

RECEIPT = ".verified-copy-manifest.json"
RUN_OBJECT = "evaluation/run.json"
ORIGINAL_RUN = "evaluation/original-run-before-corpus-relocation.json"


def localize(destination: str) -> dict:
    """Retain all rows and schemas while making the current snapshot's addresses regional."""
    copy = json.loads(StoragePath(prefix_join(destination, RECEIPT)).read_text())
    origin = copy["source"].rstrip("/")
    if copy["destination"].rstrip("/") != destination or origin == destination:
        raise ValueError("The copy receipt does not identify a separate source archive")
    verified = {item["path"]: item for item in copy["files"]}

    def copied_path(path: str, *, digest: str | None = None) -> str:
        if path.startswith(f"{origin}/"):
            relative = path.removeprefix(f"{origin}/")
            item = verified.get(relative)
            if item is None or (digest is not None and item["sha256"] != digest):
                raise ValueError(f"The copy receipt does not match {relative}")
            return prefix_join(destination, relative)
        if path.startswith(f"{destination}/"):
            return path
        raise ValueError("The archived object path is outside the source and destination")

    layout = FineStoreLayout(destination)
    head_object = conditional_object(layout.head_path)
    current = head_object.read()
    if current is None:
        raise ValueError("The archive copy has no FineStore HEAD")
    head = HeadMetadata.model_validate_json(current.data)
    previous_path = copied_path(head.manifest_path)
    previous_bytes = StoragePath(previous_path).read_bytes()
    if head.manifest_path.startswith(f"{origin}/"):
        relative = head.manifest_path.removeprefix(f"{origin}/")
        if hashlib.sha256(previous_bytes).hexdigest() != verified[relative]["sha256"]:
            raise ValueError("The copied HEAD manifest differs from its verified receipt")
    previous = Manifest.model_validate_json(previous_bytes)
    if (previous.commit_id, previous.sequence) != (head.commit_id, head.sequence):
        raise ValueError("The copied manifest does not match HEAD")
    tables = {
        name: table.model_copy(
            update={
                "metadata_path": copied_path(table.metadata_path),
                "shards": tuple(
                    shard.model_copy(update={"path": copied_path(shard.path, digest=shard.content_sha256)})
                    for shard in table.shards
                ),
            }
        )
        for name, table in previous.tables.items()
    }
    shards = sum(len(table.shards) for table in tables.values())
    if previous_path == head.manifest_path and tables == previous.tables:
        return {"tables": len(tables), "shards": shards, "changed": False}
    sequence = previous.sequence + 1
    localized = previous.model_copy(
        update={
            "commit_id": uuid.uuid4().hex,
            "parent_commit_id": previous.commit_id,
            "sequence": sequence,
            "tables": tables,
            "commit_info": CommitInfo(
                author="archive-relocation",
                message="Use verified regional object addresses",
                sequence=sequence,
                created_at=datetime.now(UTC).isoformat(),
            ),
        }
    )
    manifest_path = layout.manifest_path(localized.commit_id)
    StoragePath(manifest_path).write_text(localized.model_dump_json(indent=2))
    new_head = HeadMetadata(commit_id=localized.commit_id, sequence=sequence, manifest_path=manifest_path)
    head_object.write(new_head.model_dump_json().encode(), expected_version=current.version)
    return {"tables": len(tables), "shards": shards, "changed": True}


def relocate_corpus(archive: str, corpus: str) -> bool:
    """Repoint the copied run at the identical pinned corpus in this region."""
    if urlsplit(archive).netloc != urlsplit(corpus).netloc:
        raise ValueError("The archive and corpus copies must use the same regional bucket")
    view = ReadView(archive)
    original = view.read_blob(ORIGINAL_RUN) or view.read_blob(RUN_OBJECT)
    current = view.read_blob(RUN_OBJECT)
    if original is None or current is None:
        raise ValueError("The archive is missing its stored run descriptor")
    run = json.loads(original)
    (saved,) = run["datasets"]
    copy = json.loads(StoragePath(prefix_join(corpus, RECEIPT)).read_text())
    if copy["source"] != saved["root"] or copy["destination"] != corpus:
        raise ValueError("The copy receipt does not match the saved corpus")
    protocol, manifest = evaluation_protocol(corpus)
    if saved["manifest"] != manifest.model_dump(mode="json", exclude_none=True) or saved[
        "protocol"
    ] != protocol.model_dump(mode="json"):
        raise ValueError("The regional corpus does not reproduce the saved manifest and protocol")
    if json.loads(current)["datasets"][0]["root"] == corpus:
        return False
    if json.loads(current)["datasets"][0]["root"] != saved["root"]:
        raise ValueError("The current archive already points at a different corpus")
    saved["root"] = corpus
    with DataStore.open(archive) as store, store.transaction() as transaction:
        transaction.write_object(ORIGINAL_RUN, original)
        transaction.write_object(RUN_OBJECT, json.dumps(run, allow_nan=False).encode())
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_copy")
    parser.add_argument("--corpus-copy")
    args = parser.parse_args()
    configure_coreweave_s3()
    destination = args.archive_copy.rstrip("/")
    summary = localize(destination)
    if args.corpus_copy:
        summary["corpus_relocated"] = relocate_corpus(destination, args.corpus_copy.rstrip("/"))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
