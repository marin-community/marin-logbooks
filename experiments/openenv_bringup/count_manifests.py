# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Print episode counts from Phase 2 manifests inside an in-region task."""

import argparse
import json

from huggingface_hub import hf_hub_download
from rigging.secrets import get_secret, require_secret

ENVS = (
    "data_analysis_env",
    "finqa_env",
    "ortools_env",
    "sql_optim_env",
    "calendar_env",
    "agent_world_model_env",
    "kernrl-a",
    "kernrl-b",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="open-athena/openenv-bringup-glm53-20261218")
    parser.add_argument("--prefix", required=True)
    args = parser.parse_args()
    token = get_secret("HF_TOKEN") or require_secret("HF_WRITE_TOKEN")
    total = 0
    for env in ENVS:
        try:
            path = hf_hub_download(
                args.repo,
                f"{args.prefix}/manifest-{env}.json",
                repo_type="dataset",
                token=token,
            )
            episodes = json.load(open(path)).get("episodes", 0)
        except Exception:
            episodes = 0
        total += episodes
        print(json.dumps({"env": env, "episodes": episodes}), flush=True)
    print(json.dumps({"total": total}), flush=True)


if __name__ == "__main__":
    main()
