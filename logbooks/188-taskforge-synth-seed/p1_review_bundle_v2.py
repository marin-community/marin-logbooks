# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Add reviewable verifier and oracle files to the sealed blinded P1 sample."""

import argparse
import json
import re
from base64 import b64encode
from collections import Counter
from hashlib import sha256
from pathlib import PurePosixPath

from export import ORACLE_ANSWER_FILE, with_oracle_answer
from p1_release_index import AUTHOR_MODELS
from p1_review_bundle import IDENTITY, MAX_BUNDLE_BYTES, SECRET, TRUNCATED, clip, encoded, scrub
from p1_verify_review_bundle import FORBIDDEN_KEYS, nested_keys
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.runtime.resources import resource_bytes
from taskforge.model.workpiece import WORKPIECE, Generated

V1_SHA256 = "0a2cdd3ec594c70eb31ba96b3675c8aef4578c3738f54f0be57627b5d0735c76"
V1_NAME = "review-bundle-v1.json"
V2_NAME = "review-bundle-v2.json"
FILE_FIELDS = {"verifier_files", "oracle_files"}
FILE_LIMIT = 20_000
REQUESTED_FAMILIES = ("tb2", "ot-tblite", "imo-answerbench", "imo-proofbench")
RICARDO = re.compile(r"(?:ricdomolm|ricardo|deepseek[-_]synthetic)", re.I)
QUOTED_SECRET = re.compile(
    r"""(?ix)(?P<assignment>\b(?:authorization|x-api-key|[a-z_]*(?:api_key|secret_key|"""
    r"""password|access_token|client_secret|private_key))["']?\s*[:=]\s*)"""
    r"""(?P<quote>["'])(?!\[credential\ removed\])[^"'\r\n]+(?P=quote)"""
)
PRIVATE_FILE = re.compile(r"(?:^\.env(?:\.|$)|^\.netrc$|^id_(?:rsa|ed25519)(?:$|\.key)|^credentials(?:\.|$))", re.I)


def resource_contents(resource, *, include_binary=False):
    if PRIVATE_FILE.search(PurePosixPath(resource.path).name):
        return "[credential file omitted]"
    raw = resource_bytes(resource)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = None
    if text is None or "\0" in text:
        if not include_binary:
            return f"(binary, {len(raw)} bytes)"
        printable = raw.decode("latin-1")
        if SECRET.search(printable) or QUOTED_SECRET.search(printable):
            return "[credential file omitted]"
        if IDENTITY.search(printable):
            return "[identity removed]"
        return {
            "encoding": "base64",
            "bytes": len(raw),
            "sha256": sha256(raw).hexdigest(),
            "data": b64encode(raw).decode("ascii"),
        }
    text = QUOTED_SECRET.sub(r"\g<assignment>\g<quote>[credential removed]\g<quote>", text)
    return scrub(text)


def file_map(resources, expected_names, *, include_binary=False):
    result = {scrub(resource.path): resource_contents(resource, include_binary=include_binary) for resource in resources}
    if list(result) != expected_names or len(result) != len(resources):
        raise ValueError("Resource names differ from the sealed V1 entry")
    return result


def resource_maps(workpiece, row, entry, pins, *, include_binary=False):
    task = workpiece.submission.task
    oracle_task = task
    if not any(resource.path == ORACLE_ANSWER_FILE for resource in task.resources.oracle):
        author = entry["author_role"]
        counterpart = "mistral" if author == "deepseek" else "deepseek"
        roles = {
            name: {"model": AUTHOR_MODELS[role], "revision": pins[role]}
            for name, role in (("author", author), ("validation_judge", counterpart))
        }
        oracle_task = with_oracle_answer(workpiece, {**entry, "roles": roles})
    return {
        "verifier_files": file_map(task.resources.verifier, row["verifier_resources"], include_binary=include_binary),
        "oracle_files": file_map(oracle_task.resources.oracle, row["oracle_resources"], include_binary=include_binary),
    }


def stripped(rows):
    return [{field: value for field, value in row.items() if field not in FILE_FIELDS} for row in rows]


def build(root, pins):
    original = (root / V1_NAME).read_bytes()
    if sha256(original).hexdigest() != V1_SHA256:
        raise ValueError("The V1 review bundle differs from its verified receipt")
    rows = json.loads(original)
    key = json.loads((root / "review-unblinding-key-v1.json").read_bytes())
    if len(rows) != len(key) or len(rows) != 247 or {row["blinded_id"] for row in rows} != key.keys():
        raise ValueError("The sealed V1 IDs differ from the separate key")
    enriched = []
    repairs = []
    counts = {family: Counter() for family in REQUESTED_FAMILIES}
    for row in rows:
        blinded_id = row["blinded_id"]
        entry = key[blinded_id]
        family = row["family"]
        if entry["family"] != family:
            raise ValueError("The blinded family differs from the separate key")
        workpiece = WORKPIECE.validate_json(StoragePath(entry["workpiece"]).read_bytes())
        if workpiece.submission is None or workpiece.submission.digest != entry["final_digest"]:
            raise ValueError("The final submission no longer matches the audit receipt")
        origin = workpiece.origin
        if original_workpiece := entry.get("original_workpiece"):
            origin = WORKPIECE.validate_json(StoragePath(original_workpiece).read_bytes()).origin
        ref = origin.proposal.header.source.ref if isinstance(origin, Generated) else ""
        repair = ref.startswith("repair:") or not isinstance(origin, Generated)
        ricardo = ref.startswith("repair:") and RICARDO.search(ref.removeprefix("repair:"))
        if family in counts:
            counts[family]["repair" if repair else "synthesized"] += 1
        if ricardo:
            repairs.append({"blinded_id": blinded_id, "family": family})
            enriched.append({**row, "verifier_files": {}, "oracle_files": {}})
        else:
            enriched.append({**row, **resource_maps(workpiece, row, entry, pins)})
    limit = FILE_LIMIT
    while limit >= 500:
        bounded = [
            {
                **row,
                **{field: {name: clip(value, limit)[0] for name, value in row[field].items()} for field in FILE_FIELDS},
            }
            for row in enriched
        ]
        payload = encoded(bounded)
        if len(payload) < MAX_BUNDLE_BYTES:
            break
        limit //= 2
    else:
        raise ValueError("The files cannot fit in the review bundle")
    # Reparse the actual wire representation before publishing.
    reviewed = json.loads(payload)
    if stripped(reviewed) != rows:
        raise ValueError("V2 changed a sealed V1 entry")
    repairs_set = {row["blinded_id"] for row in repairs}
    resource_counts = Counter()
    for row in reviewed:
        for field, names in (("verifier_files", "verifier_resources"), ("oracle_files", "oracle_resources")):
            files = row[field]
            if list(files) != ([] if row["blinded_id"] in repairs_set else row[names]):
                raise ValueError("V2 file membership differs from the sealed entry")
            for name, value in files.items():
                if (
                    len(value.encode()) > FILE_LIMIT
                    or SECRET.search(value)
                    or IDENTITY.search(value)
                    or QUOTED_SECRET.search(value)
                    or SECRET.search(name)
                    or IDENTITY.search(name)
                ):
                    raise ValueError("A V2 file failed the size or blinding screen")
                resource_counts[field] += 1
                resource_counts["truncated"] += value.endswith(TRUNCATED)
                resource_counts["binary"] += value.startswith("(binary, ")
    if set(nested_keys(stripped(reviewed))) & FORBIDDEN_KEYS or IDENTITY.search(payload.decode()):
        raise ValueError("V2 failed the blinding screen")
    receipt = {
        "rows": len(reviewed),
        "bytes": len(payload),
        "sha256": sha256(payload).hexdigest(),
        "v1_sha256": V1_SHA256,
        "file_limit": limit,
        "script_graders": sum(row["grader_summary"]["type"] == "script" for row in rows),
        "ricardo_repairs_skipped": len(repairs),
        **resource_counts,
    }
    (root / V2_NAME).write_bytes(payload)
    if (root / V2_NAME).read_bytes() != payload:
        raise ValueError("Stored V2 bytes differ from the verified payload")
    (root / "review-bundle-v2-receipt.json").write_bytes(encoded(receipt))
    print("P1_REVIEW_BUNDLE_V2", json.dumps(receipt, sort_keys=True), flush=True)
    print(
        "P1_REVIEW_RICARDO",
        encoded({"repairs": repairs, "requested_families": counts}).decode(),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("pins", type=StoragePath)
    args = parser.parse_args()
    build(args.root, json.loads(args.pins.read_bytes()))


if __name__ == "__main__":
    main()
