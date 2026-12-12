# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage an immutable dense Qwen checkpoint and verify frozen-token compatibility in-region."""

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from rigging.filesystem.buckets import filesystem_for
from transformers import AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--catalog", required=True)
    args = parser.parse_args()
    info = HfApi(token=False).model_info(args.model, revision=args.revision)
    assert info.card_data is not None
    assert info.sha == args.revision and info.card_data["license"] == "apache-2.0"
    directory = Path(
        snapshot_download(
            args.model,
            revision=args.revision,
            token=False,
            allow_patterns=["*.json", "*.safetensors", "LICENSE", "README.md", "*.jinja", "merges.txt", "vocab.json"],
        )
    )
    config = json.loads((directory / "config.json").read_text())
    assert config["model_type"] == "qwen3_5"
    assert config["text_config"]["model_type"] == "qwen3_5_text"
    assert not config["text_config"].get("num_experts", 0)
    assert "Apache License" in (directory / "LICENSE").read_text()
    reference = Path("/tmp/reference-tokenizer")
    reference.mkdir(exist_ok=True)
    reference_fs, reference_key = filesystem_for(args.reference)
    for name in ("tokenizer.json", "tokenizer_config.json", "config.json"):
        reference_fs.get_file(reference_key + "/" + name, str(reference / name))
    tokenizer_digest = hashlib.sha256((directory / "tokenizer.json").read_bytes()).hexdigest()
    assert tokenizer_digest == hashlib.sha256((reference / "tokenizer.json").read_bytes()).hexdigest()
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    baseline = AutoTokenizer.from_pretrained(reference, local_files_only=True)
    assert tokenizer.get_vocab() == baseline.get_vocab()
    assert tokenizer.all_special_ids == baseline.all_special_ids
    assert tokenizer.pad_token_id == baseline.pad_token_id and tokenizer.eos_token_id == baseline.eos_token_id
    catalog_fs, catalog_key = filesystem_for(args.catalog)
    catalog_raw = catalog_fs.cat(catalog_key)
    catalog = json.loads(catalog_raw)
    assert len(catalog["runs"]) == 25
    destination_fs, destination_key = filesystem_for(args.destination)
    files = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        relative = str(path.relative_to(directory))
        destination_fs.put_file(str(path), destination_key + "/" + relative)
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        assert destination_fs.size(destination_key + "/" + relative) == path.stat().st_size
        files.append({"path": relative, "bytes": path.stat().st_size, "sha256": digest})
    receipt = {
        "validation": "passed",
        "model": args.model,
        "revision": args.revision,
        "license": "apache-2.0",
        "destination": args.destination,
        "files": files,
        "bytes": sum(file["bytes"] for file in files),
        "reference": args.reference,
        "tokenizer_sha256": tokenizer_digest,
        "tokenizer_vocab_and_special_ids_identical": True,
        "catalog": args.catalog,
        "catalog_sha256": hashlib.sha256(catalog_raw).hexdigest(),
    }
    destination_fs.pipe(destination_key + "/STAGING_COMPLETE.json", json.dumps(receipt, indent=2).encode())
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
