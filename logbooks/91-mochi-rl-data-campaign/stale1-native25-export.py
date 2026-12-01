# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Export the terminated stale1 arm's best native25 without a resume."""

import argparse
import dataclasses
import hashlib
import importlib
import importlib.util
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml
from cloud.iris.export_hf_checkpoint import (
    _export_job_spec,
    _training_export_request,
    _with_checkpoint_export_config,
    build_command,
    validate_checkpoint_export,
)
from cloud.iris.launch import hugging_face_models
from cloud.iris.launch_config import load_launch_config, validate_launch_config, validate_launch_driver_config
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

HERE = Path("/Users/benfeuer/Documents/experiments/active/rl-data-campaign/lr-step-count")
SOURCE = "4e278427291ce1accb32e41afd14226fe61601d8"
ROOT = "/benfeuer/mochi-stale1-early-export-25-20261201"
REGISTERED = "1dc3f9ae92b360dea6700a8af631577d"
STEP = 25
parser = argparse.ArgumentParser()
parser.add_argument("--phase", choices=("plan", "submit"), required=True)
args = parser.parse_args()
assert subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() == SOURCE
assert not subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
spec = importlib.util.spec_from_file_location("campaign_operator", HERE.parent / "launch-one-issue91.py")
ops = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ops)
approved = ops.campaign_secret_environment()
os.environ.update(approved)
configure_coreweave_s3()
out = HERE / "stale1-early-export-25"
out.mkdir(exist_ok=True)
resolved_uri = "s3://marin-us-east-08a/marin/users/benfeuer/mochi-long-loop/mochi-lr-steps/lr-1e-4-ratio-stale1/2026.11.30.745/resolved-launch.yaml"
resolved_bytes = StoragePath(resolved_uri).read_bytes()
(out / "consumed-config.json").write_bytes(resolved_bytes)
raw_config = yaml.safe_load(resolved_bytes)["config"]
# The checkpoint predates this explicit runtime field; false preserves BF16 head numerics.
normalizations = []
for role in ("policy", "ref"):
    megatron = raw_config["skyrl"]["trainer"][role]["megatron_config"]
    if "fp32_lm_head" not in megatron:
        megatron["fp32_lm_head"] = False
        normalizations.append(f"skyrl.trainer.{role}.megatron_config.fp32_lm_head=false")
    assert megatron["fp32_lm_head"] is False
source_config = out / "source-native-launch.yaml"
source_config.write_text(yaml.safe_dump(raw_config, sort_keys=False))
config = load_launch_config(source_config)
checkpoint_root = StoragePath(str(config.artifacts.checkpoint_root))
assert str(checkpoint_root).endswith("/lr-1e-4-ratio-stale1/2026.11.30.745/checkpoints")
assert int((checkpoint_root / "latest_ckpt_global_step.txt").read_text()) == 35
assert json.loads((checkpoint_root / "best_checkpoint.json").read_text())["step"] == STEP
for name in ("trainer_state.pt", "data.pt", "policy/metadata.json", "policy/.metadata"):
    assert (checkpoint_root / f"global_step_{STEP}" / name).exists(), name
request = dataclasses.replace(_training_export_request(config, STEP), hf_hub_repo_id=None)
export_spec = dataclasses.replace(
    _export_job_spec(config, request),
    no_wait=True,
    job_name=ROOT.rsplit("/", 1)[1],
    cluster="cw-us-east-08a",
    cluster_config="lib/iris/config/cw-us-east-08a.yaml",
    target_cluster="cw-us-east-08a",
    parent_cluster_config="lib/iris/config/marin.yaml",
    priority="production",
    memory="813GiB",
)
export_spec = _with_checkpoint_export_config(source_config, export_spec)
raw = Path(export_spec.launch_config_path).read_bytes()
launch = out / "launch.yaml"
launch.write_bytes(raw)
export = load_launch_config(launch)
validate_launch_config(export)
assert str(export.run.mode) == "checkpoint_export"
assert str(export.runtime.entrypoint) == "skyrl_train.entrypoints.checkpoint_export"
assert not hugging_face_models(export), "No large Mac staging"
assert not list(export.iris.excluded_nvlink_domains)
export_spec = dataclasses.replace(export_spec, launch_config_path=str(launch))
command = build_command(export_spec, forward_env=("CW_KEY_ID", "CW_KEY_SECRET", "HF_TOKEN", "WANDB_API_KEY"))
plan = dict(
    root=ROOT,
    source=SOURCE,
    registered_message=REGISTERED,
    step=STEP,
    run_stopped_at=35,
    target_steps=50,
    request=dataclasses.asdict(request),
    command=command,
    launch_sha256=hashlib.sha256(raw).hexdigest(),
    mode=str(export.run.mode),
    entrypoint=str(export.runtime.entrypoint),
    nodes=request.num_nodes,
    gpus_per_node=export_spec.allocated_gpus_per_node,
    memory="813GiB",
    priority="production",
    training_resume=False,
    source_checkpoint_writes=False,
)
if args.phase == "plan":
    # The maintained training validator assumes rollout engines; this policy-only
    # export uses the export-specific validator and exact entrypoint import.
    validate_checkpoint_export(config)
    validate_launch_driver_config(export)
    entrypoint = importlib.import_module(str(export.runtime.entrypoint))
    assert callable(entrypoint.run)
    assert export.skyrl.trainer.policy.megatron_config.fp32_lm_head is False
    assert export.skyrl.trainer.ref.megatron_config.fp32_lm_head is False
    gate = dict(
        mode=str(export.run.mode),
        entrypoint=str(export.runtime.entrypoint),
        entrypoint_import="passed",
        launch_validation="passed",
        fp32_lm_head=False,
        nodes=request.num_nodes,
        gpus_per_node=export_spec.allocated_gpus_per_node,
    )
    (out / "export-cpu-gate.json").write_text(json.dumps(gate, indent=2))
    (out / "normalizations.json").write_text(json.dumps(normalizations, indent=2))
    (out / "plan.json").write_text(json.dumps(plan, indent=2, default=str) + "\n")
    print(json.dumps({k: plan[k] for k in ("root", "step", "nodes", "gpus_per_node", "mode", "training_resume")}))
    raise SystemExit(0)
assert REGISTERED != "PENDING", "Await coordinator registration"
assert json.loads((out / "plan.json").read_text()) == plan
if (out / "attempt.json").exists():
    raise RuntimeError("Attempt exists; reconcile before retry")
listing = subprocess.run(
    ["uv", "run", "--no-sync", "iris", "--cluster=cw-us-east-08a", "job", "list", "--prefix", ROOT],
    check=True,
    capture_output=True,
    text=True,
)
assert "No jobs found." in listing.stdout
(out / "absence.txt").write_text(listing.stdout)
policy = StoragePath(request.export_path) / f"global_step_{STEP}/policy"
assert not (policy / ".marinskyrl-model-manifest.json").exists(), "Reconcile an existing completed export"
env = dict(os.environ)
for name in ("UV_PROJECT_ENVIRONMENT", "VIRTUAL_ENV"):
    env.pop(name, None)
env.update(approved)
env.setdefault("AWS_ACCESS_KEY_ID", approved["CW_KEY_ID"])
env.setdefault("AWS_SECRET_ACCESS_KEY", approved["CW_KEY_SECRET"])
receipt = {**plan, "attempt_est": datetime.now(ZoneInfo("America/New_York")).isoformat()}
(out / "attempt.json").write_text(json.dumps(receipt, indent=2, default=str) + "\n")
with (out / "response.json").open("w") as output, (out / "submission.log").open("w") as errors:
    result = subprocess.run([sys.executable, *command[1:]], env=env, stdout=output, stderr=errors)
if result.returncode:
    raise RuntimeError("Export submission failed or is uncertain; reconcile before retry")
response = json.loads((out / "response.json").read_text())
assert response["state"] == "submitted" and response["iris_job_id"] == ROOT
receipt["accepted_est"] = datetime.now(ZoneInfo("America/New_York")).isoformat()
(out / "receipt.json").write_text(json.dumps(receipt, indent=2, default=str) + "\n")
print(json.dumps({k: receipt[k] for k in ("root", "source", "step", "accepted_est")}))
