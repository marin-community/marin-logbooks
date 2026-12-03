# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read named Science attempts regionally and run a pinned installed parser on CPU."""

import argparse
import hashlib
import json
import platform
import subprocess
import tempfile
import tomllib
from pathlib import Path

from finestore.reader import ReadView
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.transfer import copy

ARCHIVE = "s3://marin-us-east-02a/marin/evals/pipeline-mochi-sft-step400407-swebench-science-48b46be9448a52ce9820112a4d4079d3-893498dcec77-a1/results"
ARCHIVE_COMMIT = "cf213aadcec94f66ab0b6f7825165816"
TAXONOMY_SHA256 = "efbbd32c97843130fb04b2128892266d35273360de7e499a0cd7c3a0a6758d35"
PLUGIN_SHA256 = "b29b39b3f2ea0ff95e916474abad887129429848a43cbd506624756acaba0219"
CPU_AUDIO_WHEEL = (
    "https://download-r2.pytorch.org/whl/cpu/" "torchaudio-2.11.0%2Bcpu-cp312-cp312-manylinux_2_28_x86_64.whl"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--taxonomy-uri", required=True)
    parser.add_argument("--output-uri", required=True)
    args = parser.parse_args()
    configure_coreweave_s3()
    fs, key = filesystem_for(args.taxonomy_uri)
    taxonomy_bytes = fs.cat(key)
    if hashlib.sha256(taxonomy_bytes).hexdigest() != TAXONOMY_SHA256:
        raise ValueError("Unexpected private taxonomy bytes")
    taxonomy = json.loads(taxonomy_bytes)
    view = ReadView(ARCHIVE)
    if view.token is None or view.token.commit_id != ARCHIVE_COMMIT:
        raise ValueError("Science archive no longer points at the audited snapshot")
    blobs = view.read_blobs([row["source_blob"] for row in taxonomy["rows"]])
    records = []
    for row in taxonomy["rows"]:
        data = blobs[row["source_blob"]]
        if hashlib.sha256(data).hexdigest() != row["attempt_sha256"]:
            raise ValueError(f"Source attempt changed: {row['task_id']}")
        attempt = json.loads(data)
        turns = [step["turn"] for conversation in attempt["conversations"] for step in conversation["steps"]]
        turn = turns[-1]
        if turn["response_token_ids"]:
            raise ValueError("Unexpected raw tokens: revise the original attribution instead of reconstructing")
        records.append(
            {
                "task_id": row["task_id"],
                "content": turn["message"].get("content") or "",
                "reasoning": turn["metadata"].get("reasoning") or "",
                "stop_reason": turn["stop_reason"],
            }
        )
    directory = Path(__file__).resolve().parent
    plugin = directory / "parser_assets/grug_multi_think.py"
    if hashlib.sha256(plugin.read_bytes()).hexdigest() != PLUGIN_SHA256:
        raise ValueError("Pinned historical plugin changed")
    release = tomllib.loads((directory / "parser_assets/gpu.toml").read_text())
    if platform.machine() != "x86_64":
        raise ValueError("This CPU parser qualification pins the x86_64 audio wheel")
    wheel = next(wheel for wheel in release["wheels"] if wheel["architecture"] == platform.machine())
    with tempfile.TemporaryDirectory(prefix="mochi-parser-readiness-") as temporary:
        stage = Path(temporary)
        inputs = stage / "retained-terminal-fields.json"
        inputs.write_text(json.dumps(records))
        output = stage / "parser-replay.json"
        command = [
            "uv",
            "run",
            "--no-project",
            "--prerelease",
            "allow",
            "--python",
            "3.12",
            "--index",
            f"https://download.pytorch.org/whl/{release['torch_backend']}",
            "--index",
            "https://pypi.org/simple",
            "--index-strategy",
            "unsafe-best-match",
            "--with",
            f"vllm @ {wheel['url']}#sha256={wheel['sha256']}",
            "--with",
            f"torch=={release['torch_version']}",
            "--with",
            f"torchaudio @ {CPU_AUDIO_WHEEL}",
            "python",
            str(directory / "tool_parser_replay.py"),
            "--input",
            str(inputs),
            "--plugin",
            str(plugin),
            "--output",
            str(output),
            "--expected-version",
            release["version"],
        ]
        completed = subprocess.run(command, check=False)
        if output.exists():
            if output.stat().st_size > 2**30:
                raise ValueError("Parser receipt exceeds the1GiB output bound")
            copy(str(output), args.output_uri.rstrip("/") + "/parser-replay.json")
        receipt = {
            "archive": ARCHIVE,
            "archive_commit": ARCHIVE_COMMIT,
            "named_attempts": len(records),
            "raw_token_attempts": 0,
            "parser_process_exit_code": completed.returncode,
            "taxonomy_sha256": TAXONOMY_SHA256,
            "plugin_sha256": PLUGIN_SHA256,
            "release_source": release["source_commit"],
            "wheel_url": wheel["url"],
            "promoted_wheel_sha256": wheel["sha256"],
            "wheel_digest_verified": False,
            "scope": (
                "Installed public parser APIs; reconstructed inputs and parser-only schemas. "
                "No generation, weights, optimizer or historical raw replay"
            ),
        }
        path = stage / "receipt.json"
        path.write_text(json.dumps(receipt, indent=2) + "\n")
        copy(str(path), args.output_uri.rstrip("/") + "/receipt.json")
        completed.check_returncode()


if __name__ == "__main__":
    main()
