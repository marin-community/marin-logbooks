# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Sample saved Inkling rollout rows for tool-call parsing work.

Prints the shard schema, then the assistant turns of a few rows: the ``content``
the server returned and the ``tool_calls`` the vLLM Inkling parser emitted for
the same completion.
"""

import argparse
import json

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, list_repo_files

DATASET = "open-athena/openenv-bringup-glm53-20261218"
PREFIX = "phase2/inkling-2-small-h100"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", default="data_analysis_env")
    parser.add_argument("--rows", type=int, default=2)
    parser.add_argument("--dataset", default=DATASET)
    args = parser.parse_args()

    files = sorted(
        name for name in list_repo_files(args.dataset, repo_type="dataset") if name.startswith(f"{PREFIX}/{args.env}/part-")
    )
    if not files:
        raise SystemExit(f"no shards for {args.env}")
    path = hf_hub_download(args.dataset, files[0], repo_type="dataset")
    table = pq.read_table(path)
    print("columns:", table.column_names)
    for row in table.slice(0, args.rows).to_pylist():
        messages = row.get("messages")
        if isinstance(messages, str):
            messages = json.loads(messages)
        assistant = [message for message in messages or [] if message.get("role") == "assistant"]
        summary = {
            "shard": files[0],
            "env": row.get("env_name") or row.get("env"),
            "turns": len(assistant),
            "first_assistant": assistant[0] if assistant else None,
        }
        print(json.dumps(summary, indent=2)[:6000])


if __name__ == "__main__":
    main()
