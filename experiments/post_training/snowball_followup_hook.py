# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Seal the shared Snowball H3-orth companion and score update-zero parity."""

import hashlib
import json

import click
from iris.cluster.client.job_info import get_job_info
from rigging.filesystem.storage_path import StoragePath
from rigging.fsutil.verified_copy import COMPLETION_MANIFEST

from experiments.post_training.mismatch_probe.metrics import comparison_metrics
from experiments.post_training.mismatch_probe.report import GENERATION_SCORING, NATIVE_SCORING, load_archive
from experiments.post_training.snowball_followup_rl import regional_path, verify_hook
from vendor.skyrl.marinskyrl.h3_orth_contract import H3_ORTH_EXPORT_MANIFEST, H3_ORTH_SIDECAR
from vendor.skyrl.marinskyrl.model_files import MODEL_MANIFEST_FILENAME
from vendor.skyrl.marinskyrl.model_manifest import ModelManifestFile, build_model_manifest

R14_MEAN_ABS_ERROR = 0.021138
MAX_MEAN_ABS_ERROR = 0.025
EXPECTED_REPLIES = 8


@click.group()
def cli() -> None:
    """Work with the regional Snowball hook export and its parity receipt."""
    if get_job_info() is None:
        raise click.UsageError("Use a regional Iris CPU job")


@cli.command()
@click.option("--model", required=True)
@click.option("--hook", required=True)
@click.option("--hook-sha256", required=True)
def seal(model: str, hook: str, hook_sha256: str) -> None:
    """Bind the verified Snowball weights and the frozen hook to one model manifest."""
    export = StoragePath(regional_path(model, private=False))
    if not hook.startswith("s3://marin-rno2a/marin/experiments/snowball-v025-followup/") or "/private/" in hook:
        raise ValueError("Use the public Snowball calibration artifact")
    data = StoragePath(hook).read_bytes()
    if hashlib.sha256(data).hexdigest() != hook_sha256:
        raise ValueError("The Snowball hook did not match the Reno export digest")

    copy = json.loads((export / COMPLETION_MANIFEST).read_text())
    if copy["destination"] != str(export):
        raise ValueError("The copy receipt does not identify this HF export")
    files = [
        ModelManifestFile(path=row["path"], size=row["size"], sha256=row["sha256"])
        for row in copy["files"]
        if row["path"] != MODEL_MANIFEST_FILENAME
    ]
    companion = {"filename": H3_ORTH_SIDECAR, "sha256": hook_sha256}
    for name, contents in (
        (H3_ORTH_SIDECAR, data),
        (H3_ORTH_EXPORT_MANIFEST, json.dumps({"companion_runtime_hook": companion}, sort_keys=True).encode()),
    ):
        if any(entry.path == name for entry in files):
            raise ValueError("The source weights already contain an intervention sidecar")
        (export / name).write_bytes(contents)
        files.append(ModelManifestFile(path=name, size=len(contents), sha256=hashlib.sha256(contents).hexdigest()))
    manifest = build_model_manifest(tuple(files), None, None).model_dump_json()
    (export / MODEL_MANIFEST_FILENAME).write_text(manifest)
    model_sha256 = verify_hook(str(export), hook_sha256)
    print("SNOWBALL_SHARED_H3_EXPORT", json.dumps({"model_sha256": model_sha256, "hook_sha256": hook_sha256}))


@cli.command()
@click.option("--archive", required=True)
@click.option("--receipt", required=True)
@click.option("--model", required=True)
@click.option("--hook-sha256", required=True)
def check(archive: str, receipt: str, model: str, hook_sha256: str) -> None:
    """Verify exact response and prompt tokens and score the original update-zero logprobs."""
    model_sha256 = verify_hook(regional_path(model, private=False), hook_sha256)
    archived = load_archive(regional_path(archive, private=True))
    rows = archived.probes
    exact = sum(
        row.prompt_token_ids == row.trainer_prompt_ids and row.vllm_output_ids == row.trainer_input_ids for row in rows
    )
    report = {
        "passed": False,
        "hook_sha256": hook_sha256,
        "model_sha256": model_sha256,
        "samples": len(rows),
        "exact": exact,
    }
    if len(rows) == EXPECTED_REPLIES and exact == len(rows) and archived.manifest.scored_updates == [0]:
        native = archived.scores[NATIVE_SCORING]
        generation = archived.scores[GENERATION_SCORING]
        metrics = comparison_metrics(
            [native[row.sample_id].logprobs for row in rows],
            [generation[row.sample_id].logprobs for row in rows],
            [row.loss_mask for row in rows],
        )
        report.update(
            passed=metrics["abs_mean"] <= MAX_MEAN_ABS_ERROR,
            target_mean_abs=MAX_MEAN_ABS_ERROR,
            r14_mean_abs=R14_MEAN_ABS_ERROR,
            tokens=metrics["tokens"],
            mean_abs=metrics["abs_mean"],
            p99_abs=metrics["abs_p99"],
            max_abs=metrics["abs_max"],
        )
    payload = json.dumps(report, sort_keys=True)
    StoragePath(regional_path(receipt, private=True)).write_text(payload)
    print("SNOWBALL_UPDATE_ZERO_PARITY", payload)
    if not report["passed"]:
        raise click.ClickException("Snowball H3-orth update-zero parity failed")


if __name__ == "__main__":
    cli()
