# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""In-region inventory, public HF publishing, and S3 checkpoint cleanup for Lean on Snowball."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import logging
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from levanter.compat.hf_generation_config import GENERATION_CONFIG_FILENAME, export_generation_config
from levanter.tokenizers import load_tokenizer
from marin.inference.generation_config import MARIN_GENERATION_CONFIG_DEFAULTS
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import prefix_join
from rigging.secrets import require_secret
import yaml

logger = logging.getLogger(__name__)

LICENSE_SHA256 = "2ab44b68365473c112f5092211a38f231cb23e50de68b75a13369adbd76a74df"
WARNING = (
    "Research artifact. This model has not been properly tested or evaluated and is not necessarily secure. "
    "Use at your own risk in production settings."
)
RESPONSIBLE_USE = (
    "We release our tools to the public with the intent that they are used safely, ethically, and responsibly. "
    "They are meant to contribute to the public's understanding of science, and aid in its advancement. "
    "By using this Marin model, you agree to comply with all applicable law."
)
BASE_TOKENIZER = "open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21"
BASE_TOKENIZER_REVISION = "fe666478454e79fe6027a0bab0388d9abd68f51a"

CHECKPOINT_ROOTS = (
    "s3://marin-rno2a/marin/checkpoints/lean-snowball",
    "s3://marin-us-east-08a/tmp/ttl=14d/checkpoints-temp/marin-rno2a/marin/checkpoints/lean-snowball",
)


def _list_tree(uri: str) -> list[dict]:
    fs, path = filesystem_for(uri)
    if not fs.exists(path):
        return []
    entries = fs.find(path, detail=True)
    return [
        {"path": k, "rel": k[len(path) :].lstrip("/"), "size": int(v.get("size", 0))}
        for k, v in sorted(entries.items())
        if v.get("type") == "file"
    ]


def cmd_inventory() -> None:
    report: dict[str, dict] = {}
    for root in CHECKPOINT_ROOTS:
        files = _list_tree(root)
        by_prefix: dict[str, dict[str, int]] = {}
        for item in files:
            parts = item["rel"].split("/")
            # Group to run/version/kind/step (up to 4 levels)
            key = "/".join(parts[:4]) if len(parts) >= 4 else "/".join(parts[:-1]) or "."
            bucket = by_prefix.setdefault(key, {"files": 0, "bytes": 0})
            bucket["files"] += 1
            bucket["bytes"] += item["size"]
        total_bytes = sum(v["bytes"] for v in by_prefix.values())
        report[root] = {
            "total_files": len(files),
            "total_gb": round(total_bytes / 1e9, 3),
            "total_tb": round(total_bytes / 1e12, 4),
            "groups": {
                k: {"files": v["files"], "bytes": v["bytes"], "gb": round(v["bytes"] / 1e9, 3)}
                for k, v in sorted(by_prefix.items())
            },
        }
    print(json.dumps(report, indent=2))


def _validate_card_and_license(card_bytes: bytes, license_bytes: bytes) -> None:
    card_text = card_bytes.decode("utf-8")
    if WARNING not in card_text:
        raise ValueError("Model card missing required research-artifact warning.")
    if RESPONSIBLE_USE not in card_text:
        raise ValueError("Model card missing required responsible-use paragraph.")
    parts = card_text.split("---", 2)
    if len(parts) < 3:
        raise ValueError("Model card missing YAML frontmatter.")
    meta = yaml.safe_load(parts[1])
    if meta.get("license") != "openmdw-1.1":
        raise ValueError(f"Expected license: openmdw-1.1, got {meta.get('license')!r}")
    actual_sha = hashlib.sha256(license_bytes).hexdigest()
    if actual_sha != LICENSE_SHA256:
        raise ValueError(f"OpenMDW 1.1 LICENSE SHA256 mismatch: {actual_sha} != {LICENSE_SHA256}")


def cmd_publish(args: argparse.Namespace) -> None:
    card_bytes = args.model_card.read_bytes()
    license_bytes = args.license.read_bytes()
    _validate_card_and_license(card_bytes, license_bytes)

    fs, base_path = filesystem_for(args.checkpoint)
    files = _list_tree(args.checkpoint)
    if not files:
        raise FileNotFoundError(f"No files found at {args.checkpoint}")

    # Filter out any existing README/LICENSE so our validated versions win cleanly.
    upload_items = [f for f in files if f["rel"] not in {"README.md", "LICENSE"}]
    rel_names = {f["rel"] for f in upload_items}
    logger.info("Found %d files (%.2f GB) at %s", len(upload_items), sum(f["size"] for f in upload_items) / 1e9, args.checkpoint)

    extra_files: dict[str, bytes] = {
        "README.md": card_bytes,
        "LICENSE": license_bytes,
    }
    if GENERATION_CONFIG_FILENAME not in rel_names:
        logger.info("Generating %s using %s@%s", GENERATION_CONFIG_FILENAME, BASE_TOKENIZER, BASE_TOKENIZER_REVISION)
        tokenizer = load_tokenizer(BASE_TOKENIZER, revision=BASE_TOKENIZER_REVISION)
        gen_cfg = export_generation_config(tokenizer, MARIN_GENERATION_CONFIG_DEFAULTS)
        extra_files[GENERATION_CONFIG_FILENAME] = (json.dumps(gen_cfg, indent=2) + "\n").encode("utf-8")

    token = require_secret("HF_TOKEN")
    api = HfApi(token=token)
    api.create_repo(args.repo_id, repo_type="model", private=False, exist_ok=True)
    existing = set(api.list_repo_files(args.repo_id, repo_type="model"))
    if existing - {".gitattributes"}:
        raise FileExistsError(f"Refuse to overwrite populated repository: {args.repo_id} ({sorted(existing)[:5]})")

    expected_meta: dict[str, tuple[int, str]] = {}

    def preupload(item: dict) -> CommitOperationAdd:
        payload = fs.cat_file(item["path"])
        if len(payload) != item["size"]:
            raise ValueError(f"Size mismatch for {item['rel']}: {len(payload)} != {item['size']}")
        sha = hashlib.sha256(payload).hexdigest()
        expected_meta[item["rel"]] = (len(payload), sha)
        op = CommitOperationAdd(path_in_repo=item["rel"], path_or_fileobj=payload)
        api.preupload_lfs_files(args.repo_id, additions=[op], repo_type="model", num_threads=1, free_memory=True)
        logger.info("Preuploaded %s (%.1f MB, sha256=%s...)", item["rel"], len(payload) / 1e6, sha[:12])
        return op

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        operations = list(executor.map(preupload, upload_items))

    for name, content in extra_files.items():
        expected_meta[name] = (len(content), hashlib.sha256(content).hexdigest())
        operations.append(CommitOperationAdd(path_in_repo=name, path_or_fileobj=content))

    commit = api.create_commit(
        args.repo_id,
        repo_type="model",
        operations=operations,
        commit_message=args.commit_message,
    )
    logger.info("Committed %d files to %s@%s", len(operations), args.repo_id, commit.oid)

    # Public read-back verification (anonymous, token=False)
    public = HfApi(token=False)
    info = public.model_info(args.repo_id, revision=commit.oid, files_metadata=True)
    if info.private:
        raise RuntimeError(f"Repository {args.repo_id} is private; expected public.")
    siblings = {s.rfilename: s for s in info.siblings}
    for name, (exp_size, exp_sha) in expected_meta.items():
        if name not in siblings:
            raise RuntimeError(f"Missing {name} in published repo {args.repo_id}")
        remote = siblings[name]
        if remote.size != exp_size:
            raise RuntimeError(f"Size mismatch on HF for {name}: {remote.size} != {exp_size}")
        if remote.lfs is not None:
            if remote.lfs.sha256 != exp_sha:
                raise RuntimeError(f"LFS SHA256 mismatch for {name}: {remote.lfs.sha256} != {exp_sha}")
        else:
            local = hf_hub_download(args.repo_id, name, revision=commit.oid, token=False)
            got_sha = hashlib.sha256(Path(local).read_bytes()).hexdigest()
            if got_sha != exp_sha:
                raise RuntimeError(f"Regular file SHA256 mismatch for {name}: {got_sha} != {exp_sha}")

    # Verify required card/license/generation_config contents from public download
    pub_card = Path(hf_hub_download(args.repo_id, "README.md", revision=commit.oid, token=False)).read_bytes()
    pub_lic = Path(hf_hub_download(args.repo_id, "LICENSE", revision=commit.oid, token=False)).read_bytes()
    _validate_card_and_license(pub_card, pub_lic)
    pub_gen = json.loads(
        Path(hf_hub_download(args.repo_id, GENERATION_CONFIG_FILENAME, revision=commit.oid, token=False)).read_text()
    )
    if not pub_gen.get("do_sample") or pub_gen.get("eos_token_id") is None:
        raise RuntimeError(f"Invalid published {GENERATION_CONFIG_FILENAME}: {pub_gen}")

    result = {
        "repo_id": args.repo_id,
        "url": f"https://huggingface.co/{args.repo_id}",
        "commit": commit.oid,
        "public": not info.private,
        "checkpoint": args.checkpoint,
        "files_verified": len(expected_meta),
        "total_gb": round(sum(s for s, _ in expected_meta.values()) / 1e9, 3),
        "generation_config": pub_gen,
        "license_sha256": LICENSE_SHA256,
    }
    print(json.dumps(result, indent=2))


def cmd_delete(args: argparse.Namespace) -> None:
    deleted_summary = []
    total_bytes = 0
    total_files = 0
    for uri in args.paths:
        if "arm3" in uri and not args.allow_arm3:
            raise ValueError(f"Refusing to delete Arm 3 path without --allow-arm3: {uri}")
        fs, path = filesystem_for(uri)
        files = _list_tree(uri)
        n_files = len(files)
        n_bytes = sum(f["size"] for f in files)
        if n_files == 0:
            deleted_summary.append({"uri": uri, "files": 0, "bytes": 0, "gb": 0.0, "status": "already_empty"})
            continue
        fs.rm(path, recursive=True)
        remaining = _list_tree(uri)
        if remaining:
            raise RuntimeError(f"Deletion incomplete for {uri}: {len(remaining)} files remain")
        total_bytes += n_bytes
        total_files += n_files
        deleted_summary.append({"uri": uri, "files": n_files, "bytes": n_bytes, "gb": round(n_bytes / 1e9, 3), "status": "deleted"})
        logger.info("Deleted %s (%d files, %.2f GB)", uri, n_files, n_bytes / 1e9)
    print(
        json.dumps(
            {
                "total_files_deleted": total_files,
                "total_bytes_deleted": total_bytes,
                "total_gb_freed": round(total_bytes / 1e9, 3),
                "total_tb_freed": round(total_bytes / 1e12, 4),
                "paths": deleted_summary,
            },
            indent=2,
        )
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("inventory", help="Inventory all lean-snowball S3 checkpoints and sizes.")

    pub = sub.add_parser("publish", help="Publish one evaluated HF checkpoint to public HF and verify read-back.")
    pub.add_argument("--checkpoint", required=True)
    pub.add_argument("--repo-id", required=True)
    pub.add_argument("--model-card", type=Path, required=True)
    pub.add_argument("--license", type=Path, default=Path("experiments/lean_snowball/LICENSE.OpenMDW-1.1"))
    pub.add_argument("--commit-message", required=True)
    pub.add_argument("--workers", type=int, default=4)

    rm = sub.add_parser("delete", help="Delete specified S3 checkpoint prefixes.")
    rm.add_argument("--paths", nargs="+", required=True)
    rm.add_argument("--allow-arm3", action="store_true", help="Allow deleting Arm 3 checkpoints after HF verification.")

    args = parser.parse_args()
    configure_coreweave_s3()
    if args.cmd == "inventory":
        cmd_inventory()
    elif args.cmd == "publish":
        cmd_publish(args)
    elif args.cmd == "delete":
        cmd_delete(args)


if __name__ == "__main__":
    main()
