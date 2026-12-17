# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""In-region S3 backup of phase2b-eval-seed0-v1's 674 trials + EOS check on 2b models."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import fsspec
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

SRC_ROOT = (
    "s3://marin-rno2a/marin/experiments/sftscale134/phase2b-v1/"
    "sftscale134-phase2b-sft-seed0-v1-swe100-mini-swe-october-afd689fd2b5c52818ea3673c1e131ac7/results"
)
DST_ROOT = "s3://marin-rno2a/marin/experiments/sftscale134/phase2b-v1-backups/seed0-v1-674/results"
MODELS_TO_CHECK = {
    "phase2b-sft-seed0": "s3://marin-rno2a/marin/experiments/sftscale134/phase2b-v1/exports/october-swe-seed-0/hf",
    "phase2b-base-0921": "s3://marin-rno2a/marin/experiments/sftscale134/phase2-v1/base",
}


def _strip_s3(url: str) -> str:
    return url[len("s3://") :] if url.startswith("s3://") else url


def backup_v1() -> dict:
    fs = fsspec.filesystem("s3")
    src_prefix = _strip_s3(SRC_ROOT).rstrip("/")
    dst_prefix = _strip_s3(DST_ROOT).rstrip("/")

    all_src = fs.find(src_prefix)
    # Copy all files using server-side S3 copy in-region.
    pairs: list[tuple[str, str]] = []
    for src_path in all_src:
        rel = src_path[len(src_prefix) :].lstrip("/")
        if not rel:
            continue
        pairs.append((src_path, f"{dst_prefix}/{rel}"))

    def _copy_one(pair: tuple[str, str]) -> str:
        s, d = pair
        fs.cp_file(s, d)
        return d

    with ThreadPoolExecutor(max_workers=32) as pool:
        copied = list(pool.map(_copy_one, pairs))

    dst_result_jsons = [p for p in copied if p.endswith("/result.json")]
    return {
        "src": SRC_ROOT,
        "dst": DST_ROOT,
        "files_copied": len(copied),
        "trial_result_jsons_backed_up": len(dst_result_jsons),
    }


def check_models() -> dict:
    out: dict[str, dict] = {}
    for name, prefix in MODELS_TO_CHECK.items():
        base = StoragePath(prefix)
        info: dict[str, object] = {"prefix": prefix, "exists": base.exists()}
        for fname in ("config.json", "generation_config.json", "tokenizer_config.json"):
            p = base / fname
            if p.exists():
                d = json.loads(p.read_text())
                if fname == "tokenizer_config.json":
                    info[fname] = {
                        "eos_token": d.get("eos_token"),
                        "has_chat_template": bool(d.get("chat_template")),
                    }
                else:
                    info[fname] = {
                        "eos_token_id": d.get("eos_token_id"),
                        "bos_token_id": d.get("bos_token_id"),
                    }
        out[name] = info
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        import s3fs

        assert hasattr(s3fs.S3FileSystem, "cp_file")
        print(json.dumps({"dry_run": True, "src": SRC_ROOT, "dst": DST_ROOT, "models": list(MODELS_TO_CHECK)}, indent=2))
        return
    configure_coreweave_s3()
    report = {
        "backup": backup_v1(),
        "models": check_models(),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
