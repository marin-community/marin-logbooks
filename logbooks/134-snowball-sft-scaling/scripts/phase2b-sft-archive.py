"""Read the Harbor progress counters for the matched October SFT assignment."""

import json
import os
import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace

from marin.evaluation.harbor.driver_config import preflight_harbor_configs
from phase2b_evaluate import (
    COMMAND_OUTPUT_LOST,
    POLICY,
    ROOT,
    RUN_ID,
    compare_arms,
    score_results,
)
from rigging.filesystem.conditional_object import (
    ConditionalWriteError,
    conditional_object,
)
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

response = subprocess.run(
    ["uv", "run", "iris", "--cluster=marin", "auth", "cw-s3-creds"],
    capture_output=True,
    check=True,
)
creds = json.loads(response.stdout)
for field, source in (
    ("AWS_ACCESS_KEY_ID", "AccessKeyId"),
    ("AWS_SECRET_ACCESS_KEY", "SecretAccessKey"),
    ("AWS_SESSION_TOKEN", "SessionToken"),
):
    if value := creds.get(source):
        os.environ[field] = value
configure_coreweave_s3()
output = StoragePath(sys.argv[1])
if not str(output).startswith(
    "s3://marin-rno2a/marin/experiments/sftscale134/phase2b-v1/sftscale134-phase2b-sft-seed0-v1-"
):
    raise ValueError("Unexpected Phase 2b SFT archive path")
paths = list((output / "harbor_jobs/*/result.json").glob())
if not paths:
    sys.exit(1)
(result_path,) = paths
result = json.loads(result_path.read_text())
names = (
    "n_completed_trials",
    "n_errored_trials",
    "n_running_trials",
    "n_pending_trials",
    "n_retries",
)
print(
    json.dumps(
        {
            "updated_at": result["updated_at"],
            "finished_at": result["finished_at"],
            **{key: result["stats"].get(key, 0) for key in names},
        }
    )
)

if "--seal" in sys.argv:
    if not result.get("finished_at") or result.get("n_total_trials") != 800:
        raise ValueError("The SFT archive is not a terminal 800-trial release")
    root = StoragePath(ROOT)
    run_id = "sftscale134-phase2b-sft-seed0-v1"
    receipt = root / run_id
    (configuration,) = preflight_harbor_configs(((POLICY, {}),), judge_model=None)
    taxonomy = configuration.error_taxonomy
    executor = SimpleNamespace(
        config=replace(
            configuration,
            error_taxonomy=replace(
                taxonomy, agent=taxonomy.agent | {COMMAND_OUTPUT_LOST}
            ),
        )
    )
    summary = score_results(executor, str(output), run_id)
    comparison = compare_arms((root / RUN_ID / "summary.json").read_bytes(), summary)
    for filename, value in (("summary.json", summary), ("comparison.json", comparison)):
        destination = conditional_object(str(receipt / filename))
        if destination.read() is None:
            payload = (json.dumps(value, indent=2) + "\n").encode()
            try:
                destination.write(payload, expected_version=None)
            except ConditionalWriteError:
                existing = destination.read()
                if existing is None or existing.data != payload:
                    raise
