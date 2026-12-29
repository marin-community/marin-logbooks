# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Comprehensive COORD-1830 audit & in-place config/tokenizer fixer for Marin S3 and HF exports.

Never modifies model weights. Records exact before/after SHA-256 hashes for every config file
modified and exact HF commit SHAs for every HF branch updated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from levanter.compat.hf_generation_config import export_generation_config
from marin.inference.generation_config import MARIN_GENERATION_CONFIG_DEFAULTS
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.secrets import get_secret
from rolloutengine.chat_template import MARIN_CHAT_TEMPLATE
from transformers import AutoTokenizer

TOKENIZER_ID = "marin-community/marin-tokenizer"
TOKENIZER_REV = "a5ca45f2feb6c959bd87b81689aa7279b5bdcaa2"
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
MARIN_EOT_ID = 128009
MARIN_EOS_IDS = [128001, 128008, 128009]
TRACKED_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "special_tokens_map.json",
)

SCAN_ROOTS: dict[str, tuple[str, ...]] = {
    "02a": (
        "s3://marin-us-east-02a/marin/exports/mochi",
        "s3://marin-us-east-02a/marin/exports/grug",
        "s3://marin-us-east-02a/models",
    ),
    "08a": (
        "s3://marin-us-east-08a/marin/models",
        "s3://marin-us-east-08a/marin/exports",
        "s3://marin-us-east-08a/marin/users/benfeuer/mochi-bringup/models",
        "s3://marin-us-east-08a/marin/users/benfeuer/mochi-long-loop",
    ),
    "rno2a": (
        "s3://marin-rno2a/marin/checkpoints/snowball",
        "s3://marin-rno2a/marin/models",
        "s3://marin-rno2a/marin/exports",
    ),
}

HF_AUTHORS = ("open-athena", "marin-community")
# Only audit actual LLM / model repos (skip tokenizers, datasets, tiny test fixtures)
HF_REPO_SKIP_SUBSTRINGS = ("tokenizer", "eval", "dataset", "reward", "judge", "micro210", "mlx-export-goldens")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _find_hf_dirs(root_uri: str, max_depth: int = 5) -> list[str]:
    """Recursively find directories containing config.json up to max_depth."""
    found: list[str] = []

    def _walk(uri: str, depth: int) -> None:
        sp = StoragePath(uri)
        try:
            if not sp.exists():
                return
        except Exception:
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
            name = c_uri.rsplit("/", 1)[-1]
            if "." in name and name.rsplit(".", 1)[-1] in (
                "json",
                "safetensors",
                "parquet",
                "txt",
                "bin",
                "md",
                "yaml",
                "yml",
                "pt",
                "log",
                "zst",
            ):
                continue
            _walk(c_uri, depth + 1)

    _walk(root_uri.rstrip("/"), 0)
    return sorted(set(found))


def _eos_list(val: Any) -> list[int]:
    if isinstance(val, int) and not isinstance(val, bool):
        return [val]
    if isinstance(val, list):
        return [x for x in val if isinstance(x, int) and not isinstance(x, bool)]
    return []


def _needs_fix(info: dict[str, Any]) -> tuple[bool, str]:
    cfg = info.get("config_summary") or {}
    vocab_size = cfg.get("vocab_size")
    model_type = str(cfg.get("model_type") or "")
    # Only evaluate Llama-3 / Marin-tokenizer family (vocab_size >= 128256 or grug_moe)
    is_marin_llama3 = model_type in ("grug_moe", "llama") and (vocab_size is None or int(vocab_size) >= 128256)
    gen = info.get("generation_config_summary")
    if gen is None:
        return (is_marin_llama3, "missing_generation_config")
    eos = _eos_list(gen.get("eos_token_id"))
    if not eos:
        return (is_marin_llama3, "empty_eos_token_id")
    if is_marin_llama3 and MARIN_EOT_ID not in eos:
        return (True, f"missing_eot_128009(eos={eos})")
    return (False, "ok")


def _inspect_s3_export(uri: str) -> dict[str, Any]:
    info: dict[str, Any] = {"uri": uri, "sha256": {}}
    has_weights = False
    try:
        for child in StoragePath(uri).ls():
            name = str(child).rsplit("/", 1)[-1]
            if name.endswith(".safetensors") or name == "model.safetensors.index.json":
                has_weights = True
                break
    except Exception:
        pass
    info["has_weights"] = has_weights

    for fname in TRACKED_FILES:
        p = StoragePath(prefix_join(uri, fname))
        if not p.exists():
            info["sha256"][fname] = None
            continue
        raw = p.read_bytes()
        info["sha256"][fname] = _sha256_bytes(raw)
        if fname == "config.json":
            try:
                obj = json.loads(raw)
                info["config_summary"] = {
                    k: obj.get(k)
                    for k in ("model_type", "vocab_size", "eos_token_id", "bos_token_id", "max_position_embeddings")
                    if k in obj
                }
            except Exception as exc:
                info["config_summary"] = {"error": str(exc)}
        elif fname == "generation_config.json":
            try:
                obj = json.loads(raw)
                info["generation_config_summary"] = {
                    k: obj.get(k) for k in ("eos_token_id", "bos_token_id", "do_sample", "temperature", "top_p") if k in obj
                }
            except Exception as exc:
                info["generation_config_summary"] = {"error": str(exc)}
        elif fname == "tokenizer_config.json":
            try:
                obj = json.loads(raw)
                info["tokenizer_config_summary"] = {
                    "eos_token": obj.get("eos_token"),
                    "bos_token": obj.get("bos_token"),
                    "has_chat_template": bool(obj.get("chat_template")),
                }
            except Exception as exc:
                info["tokenizer_config_summary"] = {"error": str(exc)}

    needs_fix, reason = _needs_fix(info)
    info["needs_fix"] = needs_fix and has_weights
    info["status"] = reason if has_weights else f"no_weights({reason})"
    return info


def _audit_hf_orgs(api: HfApi, explicit_repos: list[str] | None = None) -> list[dict[str, Any]]:
    repos: list[str] = []
    if explicit_repos:
        repos = sorted(set(explicit_repos))
    else:
        for author in HF_AUTHORS:
            for model in api.list_models(author=author):
                rid = model.id
                low = rid.lower()
                if any(skip in low for skip in HF_REPO_SKIP_SUBSTRINGS):
                    continue
                repos.append(rid)
        repos = sorted(set(repos))

    rows: list[dict[str, Any]] = []
    for repo_id in repos:
        try:
            refs = api.list_repo_refs(repo_id=repo_id, repo_type="model")
            branches = [(b.name, b.target_commit) for b in refs.branches]
        except Exception as exc:
            rows.append({"repo_id": repo_id, "error": f"list_refs_failed: {exc}"})
            continue
        for branch_name, commit_sha in branches:
            row: dict[str, Any] = {
                "repo_id": repo_id,
                "branch": branch_name,
                "commit_sha": commit_sha,
                "sha256": {},
            }
            try:
                files = set(api.list_repo_files(repo_id=repo_id, revision=branch_name))
            except Exception as exc:
                row["error"] = f"list_files_failed: {exc}"
                rows.append(row)
                continue
            has_weights = any(f.endswith(".safetensors") or f == "model.safetensors.index.json" for f in files)
            row["has_weights"] = has_weights
            if "config.json" not in files or not has_weights:
                row["needs_fix"] = False
                row["status"] = "no_config_or_weights"
                rows.append(row)
                continue
            for fname in TRACKED_FILES:
                if fname not in files:
                    row["sha256"][fname] = None
                    continue
                local = hf_hub_download(repo_id=repo_id, filename=fname, revision=commit_sha, token=api.token)
                raw = Path(local).read_bytes()
                row["sha256"][fname] = _sha256_bytes(raw)
                if fname == "config.json":
                    obj = json.loads(raw)
                    row["config_summary"] = {
                        k: obj.get(k)
                        for k in ("model_type", "vocab_size", "eos_token_id", "bos_token_id", "max_position_embeddings")
                        if k in obj
                    }
                elif fname == "generation_config.json":
                    obj = json.loads(raw)
                    row["generation_config_summary"] = {
                        k: obj.get(k)
                        for k in ("eos_token_id", "bos_token_id", "do_sample", "temperature", "top_p")
                        if k in obj
                    }
                elif fname == "tokenizer_config.json":
                    obj = json.loads(raw)
                    row["tokenizer_config_summary"] = {
                        "eos_token": obj.get("eos_token"),
                        "bos_token": obj.get("bos_token"),
                        "has_chat_template": bool(obj.get("chat_template")),
                    }
            needs_fix, reason = _needs_fix(row)
            row["needs_fix"] = needs_fix
            row["status"] = reason
            rows.append(row)
    return rows


def _load_canonical_patch_payloads(*, include_sampling_defaults: bool = False) -> tuple[bytes, dict[str, bytes]]:
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID, revision=TOKENIZER_REV)
    gen_cfg = export_generation_config(
        tokenizer,
        chat_template=MARIN_CHAT_TEMPLATE,
        explicit={"eos_token_id": MARIN_EOS_IDS},
        sampling_defaults=MARIN_GENERATION_CONFIG_DEFAULTS if include_sampling_defaults else None,
    )
    gen_bytes = (json.dumps(dict(gen_cfg), indent=2, sort_keys=True) + "\n").encode("utf-8")
    tok_bytes: dict[str, bytes] = {}
    for fname in TOKENIZER_FILES:
        local = hf_hub_download(repo_id=TOKENIZER_ID, filename=fname, revision=TOKENIZER_REV)
        tok_bytes[fname] = Path(local).read_bytes()
    return gen_bytes, tok_bytes


def _merge_generation_config(existing_raw: bytes | None, default_gen_bytes: bytes) -> bytes:
    """Preserve existing sampling/other fields when generation_config.json exists, adding MARIN_EOS_IDS."""
    if existing_raw is None:
        return default_gen_bytes
    obj = json.loads(existing_raw)
    existing_eos = _eos_list(obj.get("eos_token_id"))
    merged_eos = sorted(set(existing_eos) | set(MARIN_EOS_IDS))
    obj["eos_token_id"] = merged_eos
    obj.setdefault("bos_token_id", 128000)
    return (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _apply_s3_fixes(targets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    default_gen_bytes, tok_bytes = _load_canonical_patch_payloads()
    records: list[dict[str, Any]] = []
    for item in targets:
        uri = item["uri"]
        before_sha = dict(item["sha256"])
        gen_path = StoragePath(prefix_join(uri, "generation_config.json"))
        existing_gen = gen_path.read_bytes() if gen_path.exists() else None
        new_gen_bytes = _merge_generation_config(existing_gen, default_gen_bytes)
        written: list[str] = []
        gen_path.write_bytes(new_gen_bytes)
        written.append("generation_config.json")
        # Only backfill missing tokenizer files (do not clobber existing custom/tool tokenizers)
        if not StoragePath(prefix_join(uri, "tokenizer_config.json")).exists():
            for fname, payload in tok_bytes.items():
                dest = StoragePath(prefix_join(uri, fname))
                if not dest.exists():
                    dest.write_bytes(payload)
                    written.append(fname)
        after = _inspect_s3_export(uri)
        records.append(
            {
                "uri": uri,
                "reason": item["status"],
                "written": written,
                "before_sha256": before_sha,
                "after_sha256": after["sha256"],
                "after_status": after["status"],
                "after_generation_config": after.get("generation_config_summary"),
            }
        )
    return records


def _apply_hf_fixes(api: HfApi, targets: list[dict[str, Any]], *, create_pr_on_403: bool = False) -> list[dict[str, Any]]:
    default_gen_bytes, tok_bytes = _load_canonical_patch_payloads(include_sampling_defaults=True)
    records: list[dict[str, Any]] = []
    for item in targets:
        repo_id = item["repo_id"]
        branch = item["branch"]
        if branch.startswith("backup/"):
            records.append({"repo_id": repo_id, "branch": branch, "skipped": "backup_branch"})
            continue
        before_commit = item["commit_sha"]
        before_sha = dict(item["sha256"])
        files = set(api.list_repo_files(repo_id=repo_id, revision=branch))

        existing_gen = None
        if "generation_config.json" in files:
            local = hf_hub_download(
                repo_id=repo_id, filename="generation_config.json", revision=before_commit, token=api.token
            )
            existing_gen = Path(local).read_bytes()
        new_gen_bytes = _merge_generation_config(existing_gen, default_gen_bytes)

        ops: list[CommitOperationAdd] = [
            CommitOperationAdd(path_in_repo="generation_config.json", path_or_fileobj=new_gen_bytes)
        ]
        written = ["generation_config.json"]
        if "tokenizer_config.json" not in files:
            for fname, payload in tok_bytes.items():
                if fname not in files:
                    ops.append(CommitOperationAdd(path_in_repo=fname, path_or_fileobj=payload))
                    written.append(fname)

        commit_msg = (
            "Add missing generation_config.json with Llama-3/Marin EOS stop tokens [128001, 128008, 128009]"
        )
        pr_url = None
        try:
            commit_info = api.create_commit(
                repo_id=repo_id,
                repo_type="model",
                revision=branch,
                operations=ops,
                commit_message=commit_msg,
            )
            after_commit = commit_info.oid
            time.sleep(0.5)
        except Exception as exc:
            if create_pr_on_403 and "403" in str(exc):
                try:
                    commit_info = api.create_commit(
                        repo_id=repo_id,
                        repo_type="model",
                        revision=branch,
                        operations=ops,
                        commit_message=commit_msg,
                        create_pr=True,
                        commit_description="Add missing generation_config.json (eos_token_id=[128001, 128008, 128009], bos_token_id=128000) so inference servers stop on <|eot_id|>.",
                    )
                    after_commit = commit_info.oid
                    pr_url = getattr(commit_info, "pr_url", None)
                except Exception as pr_exc:
                    records.append(
                        {
                            "repo_id": repo_id,
                            "branch": branch,
                            "before_commit": before_commit,
                            "error": f"direct_and_pr_failed: {exc} | {pr_exc}",
                        }
                    )
                    continue
            else:
                records.append(
                    {
                        "repo_id": repo_id,
                        "branch": branch,
                        "before_commit": before_commit,
                        "error": str(exc),
                    }
                )
                continue
        after_sha = dict(before_sha)
        for op in ops:
            assert isinstance(op.path_or_fileobj, bytes)
            after_sha[op.path_in_repo] = _sha256_bytes(op.path_or_fileobj)
        records.append(
            {
                "repo_id": repo_id,
                "branch": branch,
                "reason": item["status"],
                "before_commit": before_commit,
                "after_commit": after_commit,
                "pr_url": pr_url,
                "written": written,
                "before_sha256": before_sha,
                "after_sha256": after_sha,
                "generation_config_written": json.loads(new_gen_bytes),
            }
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", choices=("02a", "08a", "rno2a"), help="S3 region to scan/fix")
    parser.add_argument("--s3-allow-prefix", action="append", default=[], help="Restrict S3 fixes to these URI prefixes")
    parser.add_argument("--apply-s3", action="store_true", help="Patch broken S3 exports in-place")
    parser.add_argument("--audit-hf", action="store_true", help="Audit open-athena and marin-community HF repos")
    parser.add_argument("--hf-repo", action="append", default=[], help="Restrict HF audit/fix to explicit repo_ids")
    parser.add_argument("--hf-target", action="append", default=[], help="Explicit repo_id@branch targets to fix on HF")
    parser.add_argument("--apply-hf", action="store_true", help="Commit config fixes to broken HF repo branches")
    parser.add_argument("--create-pr-on-403", action="store_true", help="Open a HF PR if direct commit returns 403")
    parser.add_argument("--output-uri", default="", help="Optional S3 URI to write full JSON report")
    args = parser.parse_args()

    configure_coreweave_s3()
    report: dict[str, Any] = {}

    if args.region:
        s3_rows: list[dict[str, Any]] = []
        for root in SCAN_ROOTS[args.region]:
            for hf_dir in _find_hf_dirs(root):
                s3_rows.append(_inspect_s3_export(hf_dir))
        report["region"] = args.region
        report["s3_scanned_count"] = len(s3_rows)
        broken_s3 = [r for r in s3_rows if r["needs_fix"]]
        report["s3_broken_count"] = len(broken_s3)
        report["s3_rows"] = s3_rows
        if args.apply_s3:
            to_fix = broken_s3
            if args.s3_allow_prefix:
                to_fix = [r for r in to_fix if any(r["uri"].startswith(p) for p in args.s3_allow_prefix)]
            report["s3_applied"] = _apply_s3_fixes(to_fix)

    if args.audit_hf or args.apply_hf:
        hf_token = get_secret("HF_RESTRICTED_WRITE_TOKEN") or get_secret("HF_TOKEN")
        api = HfApi(token=hf_token)
        hf_rows = _audit_hf_orgs(api, explicit_repos=args.hf_repo or None)
        broken_hf = [r for r in hf_rows if r.get("needs_fix")]
        report["hf_scanned_count"] = len(hf_rows)
        report["hf_broken_count"] = len(broken_hf)
        report["hf_rows"] = hf_rows
        if args.apply_hf:
            to_fix_hf = broken_hf
            if args.hf_target:
                allowed = set(args.hf_target)
                to_fix_hf = [r for r in to_fix_hf if f"{r['repo_id']}@{r['branch']}" in allowed]
            report["hf_applied"] = _apply_hf_fixes(api, to_fix_hf, create_pr_on_403=args.create_pr_on_403)

    if args.output_uri:
        StoragePath(args.output_uri).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        report["saved_to"] = args.output_uri

    # Print concise summary + full JSON for small outputs
    summary = {
        k: v
        for k, v in report.items()
        if k not in ("s3_rows", "hf_rows")
    }
    summary["s3_broken"] = [
        {"uri": r["uri"], "status": r["status"], "config": r.get("config_summary"), "gen": r.get("generation_config_summary")}
        for r in report.get("s3_rows", [])
        if r.get("needs_fix")
    ]
    summary["s3_ok"] = [
        {"uri": r["uri"], "status": r["status"], "gen": r.get("generation_config_summary")}
        for r in report.get("s3_rows", [])
        if not r.get("needs_fix") and r.get("has_weights")
    ]
    summary["hf_broken"] = [
        {
            "target": f"{r['repo_id']}@{r['branch']}",
            "commit": r.get("commit_sha"),
            "status": r["status"],
            "config": r.get("config_summary"),
            "gen": r.get("generation_config_summary"),
        }
        for r in report.get("hf_rows", [])
        if r.get("needs_fix")
    ]
    summary["hf_ok"] = [
        {
            "target": f"{r['repo_id']}@{r['branch']}",
            "status": r["status"],
            "gen": r.get("generation_config_summary"),
        }
        for r in report.get("hf_rows", [])
        if not r.get("needs_fix") and r.get("has_weights")
    ]
    print("--- COORD1830_SUMMARY_START ---")
    print(json.dumps(summary, indent=2, sort_keys=True))
    print("--- COORD1830_SUMMARY_END ---")


if __name__ == "__main__":
    main()
