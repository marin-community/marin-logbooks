# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audit Mochi base/HF exports for missing generation_config.json / tokenizer config,
and optionally patch the target Mochi base exports in-region so eos_token_id=[128001, 128008, 128009]
and matching tokenizer config travel with the checkpoint.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download
from levanter.compat.hf_generation_config import export_generation_config
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rolloutengine.chat_template import MARIN_CHAT_TEMPLATE
from transformers import AutoTokenizer

TOKENIZER_ID = "marin-community/marin-tokenizer"
TOKENIZER_REV = "a5ca45f2feb6c959bd87b81689aa7279b5bdcaa2"
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
EXPLICIT_EOS_IDS = [128001, 128008, 128009]  # <|end_of_text|>, <|eom_id|>, <|eot_id|>

SCAN_ROOTS = {
    "02a": (
        "s3://marin-us-east-02a/marin/exports/mochi",
    ),
    "08a": (
        "s3://marin-us-east-08a/marin/users/benfeuer/mochi-bringup/models",
        "s3://marin-us-east-08a/marin/models/mochi-sft",
    ),
}

FIX_TARGETS = {
    "02a": (
        "s3://marin-us-east-02a/marin/exports/mochi/merged/139b752890-cpu-20261118-a1",
        "s3://marin-us-east-02a/marin/exports/mochi/step-393491/468c3103dd-cpu-20261110-schema3-a1",
    ),
    "08a": (
        "s3://marin-us-east-08a/marin/users/benfeuer/mochi-bringup/models/mochi-base-step393491/2026.11.17.1/hf",
    ),
}

HF_REPO_CHECKS = (
    ("open-athena/Marin-Mochi-535B-A23B", "main"),
    ("open-athena/Marin-Mochi-535B-A23B", "merged"),
    ("open-athena/Marin-Mochi-535B-A23B", "step-393491"),
    ("open-athena/Marin-Mochi-535B-A23B", "b666ff3cb4a1"),  # #193 base pin
)


def _find_hf_dirs(root_uri: str, max_depth: int = 4) -> list[str]:
    """Recursively find directories containing config.json up to max_depth."""
    found: list[str] = []

    def _walk(uri: str, depth: int) -> None:
        sp = StoragePath(uri)
        if not sp.exists():
            return
        if StoragePath(prefix_join(uri, "config.json")).exists():
            found.append(uri)
            return
        if depth >= max_depth:
            return
        try:
            children = sp.ls()
        except Exception:
            return
        for child in children:
            c_uri = str(child).rstrip("/")
            if c_uri == uri.rstrip("/"):
                continue
            # Only descend into directory-like children (no common file extensions)
            name = c_uri.rsplit("/", 1)[-1]
            if "." in name and name.rsplit(".", 1)[-1] in ("json", "safetensors", "parquet", "txt", "bin", "md"):
                continue
            _walk(c_uri, depth + 1)

    _walk(root_uri.rstrip("/"), 0)
    return sorted(found)


def _inspect_s3_export(uri: str) -> dict[str, Any]:
    info: dict[str, Any] = {"uri": uri}
    for fname in ("config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json", "export-manifest.json"):
        p = StoragePath(prefix_join(uri, fname))
        if not p.exists():
            info[fname] = None
            continue
        if fname in ("tokenizer.json", "export-manifest.json"):
            info[fname] = "present"
            continue
        try:
            obj = json.loads(p.read_text())
            info[fname] = {
                k: obj.get(k)
                for k in ("eos_token_id", "bos_token_id", "max_position_embeddings", "max_seq_len", "eos_token")
                if k in obj
            }
        except Exception as exc:
            info[fname] = f"error: {exc}"
    return info


def _inspect_hf_repos() -> list[dict[str, Any]]:
    api = HfApi()
    out: list[dict[str, Any]] = []
    for repo_id, rev in HF_REPO_CHECKS:
        row: dict[str, Any] = {"repo": f"{repo_id}@{rev}"}
        try:
            files = set(api.list_repo_files(repo_id=repo_id, revision=rev))
            row["has_config"] = "config.json" in files
            row["has_generation_config"] = "generation_config.json" in files
            row["has_tokenizer_config"] = "tokenizer_config.json" in files
            row["has_tokenizer_json"] = "tokenizer.json" in files
            for fname in ("config.json", "generation_config.json", "tokenizer_config.json"):
                if fname in files:
                    local = hf_hub_download(repo_id=repo_id, filename=fname, revision=rev)
                    obj = json.loads(Path(local).read_text())
                    row[fname] = {
                        k: obj.get(k)
                        for k in ("eos_token_id", "bos_token_id", "max_position_embeddings", "eos_token")
                        if k in obj
                    }
        except Exception as exc:
            row["error"] = str(exc)
        out.append(row)
    return out


def _apply_fix(targets: tuple[str, ...]) -> list[dict[str, Any]]:
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID, revision=TOKENIZER_REV)
    gen_cfg = export_generation_config(
        tokenizer,
        chat_template=MARIN_CHAT_TEMPLATE,
        explicit={"eos_token_id": EXPLICIT_EOS_IDS},
    )
    gen_cfg_text = json.dumps(dict(gen_cfg), indent=2, sort_keys=True) + "\n"

    tok_bytes: dict[str, bytes] = {}
    for fname in TOKENIZER_FILES:
        local = hf_hub_download(repo_id=TOKENIZER_ID, filename=fname, revision=TOKENIZER_REV)
        tok_bytes[fname] = Path(local).read_bytes()

    results: list[dict[str, Any]] = []
    for uri in targets:
        written: list[str] = []
        skipped: list[str] = []
        gen_path = StoragePath(prefix_join(uri, "generation_config.json"))
        gen_path.write_text(gen_cfg_text)
        written.append("generation_config.json")
        for fname, payload in tok_bytes.items():
            dest = StoragePath(prefix_join(uri, fname))
            if dest.exists():
                skipped.append(fname)
            else:
                dest.write_bytes(payload)
                written.append(fname)
        # Verify read-back
        readback = _inspect_s3_export(uri)
        results.append(
            {
                "uri": uri,
                "written": written,
                "skipped_existing": skipped,
                "generation_config_written": gen_cfg,
                "verified_readback": readback,
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", required=True, choices=("02a", "08a"))
    parser.add_argument("--apply", action="store_true", help="Write generation_config.json and tokenizer config to targets")
    parser.add_argument("--check-hf", action="store_true", help="Also audit HuggingFace open-athena/Marin-Mochi-535B-A23B")
    args = parser.parse_args()

    configure_coreweave_s3()
    payload: dict[str, Any] = {"region": args.region}

    scanned: list[dict[str, Any]] = []
    for root in SCAN_ROOTS[args.region]:
        for hf_dir in _find_hf_dirs(root):
            scanned.append(_inspect_s3_export(hf_dir))
    payload["before_audit"] = scanned

    if args.check_hf:
        payload["hf_audit"] = _inspect_hf_repos()

    if args.apply:
        payload["applied_fixes"] = _apply_fix(FIX_TARGETS[args.region])

    print("--- AUDIT_JSON_START ---")
    print(json.dumps(payload, indent=2, sort_keys=True))
    print("--- AUDIT_JSON_END ---")


if __name__ == "__main__":
    main()
