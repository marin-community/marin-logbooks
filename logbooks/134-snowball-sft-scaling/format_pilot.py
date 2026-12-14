# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Compare literal-think handling on a fixed four-task n94334 diagnostic slice."""

import argparse
import json
import socket
import subprocess
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import yaml
from eos_probe import check_eos_metadata
from format_audit import audit_trial, summarize
from fray.types import JobTags
from iris.rpc.proto_display import priority_band_value
from marin.evaluation.harbor.driver_config import harbor_runtime_command
from marin.evaluation.hardware import Platform
from marin.evaluation.model_config import load_model_config
from marin.evaluation.runner import EndpointRoute
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import require_secret
from shellbox.backends.daytona.connection import DAYTONA_API_URL

from experiments.evaluation.evals import HarborDefinition
from experiments.evaluation.launch import LaunchSpec, prepare_evaluation_batch, run_evaluation_group

LANE = Path(__file__).parent
ROOT = "s3://marin-rno2a/marin/experiments/sftscale134"
TASKS = {
    "swe100": ("astropy__astropy-14508", "astropy__astropy-14995"),
    "tb2": ("largest-eigenval", "regex-chess"),
}
ARMS = ("control", "normalize")
BASE_EOS_IDS = [128001, 128009]


def prepare_policies(directory: Path, version: str) -> tuple[HarborDefinition, ...]:
    cohorts = json.loads((LANE / "cohorts.json").read_text())
    policies = []
    for benchmark, tasks in TASKS.items():
        if not set(tasks).issubset(cohorts[benchmark]):
            raise ValueError(f"Pilot tasks must come from the sealed {benchmark} cohort")
        for arm in ARMS:
            source = yaml.safe_load((LANE / "harbor" / f"{benchmark}.yaml").read_text())
            source["n_attempts"] = 1
            source["n_concurrent_trials"] = len(tasks)
            source["datasets"][0]["task_names"] = list(tasks)
            kwargs = source["agents"][0]["kwargs"]
            kwargs["enable_episode_logging"] = True
            kwargs["llm_call_kwargs"] = {"normalize_literal_think": arm == "normalize"}
            if version == "v3":
                kwargs["llm_call_kwargs"]["extra_body"] = {"stop_token_ids": BASE_EOS_IDS}
            path = directory / f"{benchmark}-{arm}.yaml"
            path.write_text(yaml.safe_dump(source, sort_keys=False))
            policies.append(HarborDefinition(name=f"{benchmark}-{arm}", config_path=path))
    return tuple(policies)


def score(records_prefix: str, evaluations: dict[str, str]) -> None:
    results = {}
    details = {}
    root = StoragePath(records_prefix)
    for variant, run_id in evaluations.items():
        benchmark = variant.split("-", 1)[0]
        paths = sorted((root / run_id / "results/harbor_jobs/*/*/result.json").glob(), key=str)
        trials = []
        task_names = []
        for path in paths:
            trial = json.loads(path.read_text())
            task_name = Path(trial["config"]["task"]["path"]).name
            task_names.append(task_name)
            reward = (trial.get("verifier_result") or {}).get("rewards") or {}
            row = {
                "source": str(path),
                "traces": 94334,
                "benchmark": benchmark,
                "task_id": task_name,
                "trial": 0,
                "score": next(iter(reward.values())) if len(reward) == 1 else None,
            }
            trials.append(audit_trial(row, trial))
        if sorted(task_names) != sorted(TASKS[benchmark]):
            raise ValueError(f"Unexpected pilot result population in {variant}: {sorted(task_names)}")
        results[variant] = summarize(trials)
        details[variant] = trials
    (root.parent / "metrics.json").write_text(json.dumps(details, indent=2) + "\n")
    (root.parent / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2), flush=True)


def main(check: bool, version: str) -> None:
    configure_coreweave_s3()
    records_prefix = f"{ROOT}/format-pilot-{version}/evals"
    model = load_model_config(LANE / "model-n94334.yaml")
    if not check:
        check_eos_metadata(model)
        socket.getaddrinfo(urlsplit(DAYTONA_API_URL).hostname, 443, type=socket.SOCK_STREAM)
    with TemporaryDirectory(prefix="sftscale134-format-pilot-") as directory:
        policies = prepare_policies(Path(directory), version)
        for policy in policies:
            subprocess.run(
                harbor_runtime_command(LANE / "freeze_cohorts.py", "--check-subset", str(policy.config_path)),
                check=True,
            )
        spec = LaunchSpec(
            model=model,
            evals=policies,
            platform=Platform.GPU,
            accelerator="H100x8",
            limit=None,
            records_prefix=records_prefix,
            submission_cluster="cw-rno2a",
            federated_cluster="cw-rno2a",
            priority_band=priority_band_value("batch"),
            max_concurrent=len(policies) if version == "v3" else len(ARMS),
            instances=1,
            seed=134,
            run_id=f"sftscale134-format-pilot-n94334-{version}",
            description="One n94334 checkpoint, four matched tasks, control and literal-think normalization",
            tags=JobTags(category="evaluation", gh_issue="https://github.com/marin-community/marin-logbooks/issues/134"),
        )
        batch = prepare_evaluation_batch(spec)
        if check:
            print("Pilot configuration preflight passed", flush=True)
            return
        batch = replace(
            batch,
            evaluations=tuple(
                replace(evaluation, endpoint_route=EndpointRoute.DIRECT) for evaluation in batch.evaluations
            ),
        )
        for name in batch.secret_env:
            require_secret(name)
        run_evaluation_group(batch)
        score(
            records_prefix,
            {evaluation.identity.eval_ref.name: evaluation.identity.run_id for evaluation in batch.evaluations},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--version", choices=("v1", "v2", "v3"), default="v1")
    args = parser.parse_args()
    main(check=args.check, version=args.version)
