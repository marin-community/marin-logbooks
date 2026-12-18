# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Publish the OpenEnv rollout archive to a private Hugging Face dataset.

Run inside an in-region Iris task: it reads the S3 prefix there, writes the
files to a temporary directory, and uploads them with the HF write token from
`/run/rigging/secrets`. No object-storage traffic leaves the cluster.
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import get_secret, require_secret

CARD = """---
license: other
task_categories:
  - reinforcement-learning
tags:
  - openenv
  - agentic
  - tool-use
  - rollouts
  - glm-5.3-flash
---

# OpenEnv bring-up rollouts (GLM-5.3-Flash)

Twenty graded episodes from each of seven
[OpenEnv](https://github.com/meta-pytorch/OpenEnv) environments at pin
`5aa41a884fae11344a83667fc8c3bd1284f595b1`, driven by GLM-5.3-Flash
(`zai-org/GLM-5.3-Flash@46a050bec13002ad29ee795c16e61cf4fa3c4a9c`) served with
TP8 on eight H100s at `cw-rno2a`.

Provenance: [marin-logbooks#156](https://github.com/marin-community/marin-logbooks/issues/156),
research branch `codex/156-openenv-bringup`. The source archive is
`s3://marin-rno2a/marin/users/benfeuer/openenv/runs/glm53-20261218/`.

## Files

Each `*.jsonl.gz` holds one JSON record per line: `env`, `episode`, `task`,
`messages` (system/user/assistant/tool, including reasoning content),
`events` (per tool call or action with arguments, observation, reward),
`state`, `reward`, `rewards`, `done`, `turns`, and `elapsed_s`. The matching
`*.summary.json` holds the episode count, mean reward, nonzero count, and total
elapsed seconds.

| File | Environment | Episodes | Mean score |
| --- | --- | --- | --- |
| `data_analysis_env.jsonl.gz` | data analysis (SmolDataEnvs eval_verified) | 20 | 0.95 |
| `finqa_env.jsonl.gz` | FinQA, shipped interaction | 20 | 0.20 |
| `finqa_env_bare_number.jsonl.gz` | FinQA, bare-number answer protocol | 20 | 0.85 |
| `calendar_env.jsonl.gz` | calendar demo scenario | 20 | 0.80 (4/5 SQL checks) |
| `agent_world_model_env.jsonl.gz` | AgentWorldModel-1K | 20 | 0.35 |
| `ortools_env.jsonl.gz` | OR-Tools, level 1, smallest sizes | 20 | 0.35 |
| `sql_optim_env.jsonl.gz` | SQL optimization | 20 | 0.68 |
| `kernrl/kernrl.jsonl.gz` | kernrl GPU kernels | 20 | -0.02 (6/20 faster) |

Model-generation settings: temperature 0.6, `max_tokens` 8192,
`reasoning_effort=low`; OR-Tools and FinQA add the answer protocols described
in the issue. Rewards are the environment's own; no rewards were recomputed
except AWM's `verify` outcome, which the environment emits before its `done`
action.

## Licenses

The OpenEnv code is BSD-3-Clause. Task data belongs to the upstream datasets:
SmolDataEnvs task rows and grader are MIT while the underlying Kaggle files
carry their own licenses; FinQA and AgentWorldModel-1K are dataset-specific;
OR-Tools instances are generated from published benchmark designs. Check each
upstream dataset before redistribution.
"""


def _download_prefix(prefix: str, destination: Path) -> list[str]:
    files: list[str] = []
    for directory, _subdirs, names in StoragePath(prefix).walk():
        for name in names:
            source = directory / name
            relative = str(source).split(prefix.rstrip("/") + "/", 1)[-1]
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            source.download_to(str(target))
            files.append(relative)
    return sorted(files)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s3-prefix", required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--commit-message", default="Upload OpenEnv GLM-5.3-Flash rollouts")
    args = parser.parse_args()
    token = get_secret("HF_WRITE_TOKEN") or require_secret("HF_TOKEN")
    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="dataset", private=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="openenv-hf-"))
    try:
        files = _download_prefix(args.s3_prefix, work)
        (work / "README.md").write_text(CARD)
        manifest = {
            "s3_prefix": args.s3_prefix,
            "files": files,
            "task_issue": "https://github.com/marin-community/marin-logbooks/issues/156",
            "model": "zai-org/GLM-5.3-Flash@46a050bec13002ad29ee795c16e61cf4fa3c4a9c",
            "openenv_pin": "5aa41a884fae11344a83667fc8c3bd1284f595b1",
        }
        (work / "manifest.json").write_text(json.dumps(manifest, indent=2))
        api.upload_folder(
            repo_id=args.repo_id,
            repo_type="dataset",
            folder_path=str(work),
            commit_message=args.commit_message,
        )
        info = api.repo_info(repo_id=args.repo_id, repo_type="dataset")
        if not info.private:
            raise RuntimeError(f"{args.repo_id} is not private")
        print(json.dumps({"repo": args.repo_id, "private": info.private, "sha": info.sha, "files": len(files)}))
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
