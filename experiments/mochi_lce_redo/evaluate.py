# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Paired 10-benchmark long-context evaluation for Mochi LCE redo (logbooks#202).

Matches the #162 protocol and benchmark selections (mrcr-32k/65k/128k/256k,
ruler-202k, ruler-256k, longbench-v2 no-thinking, aa-lcr with GLM-5.3-Flash,
gpqa-diamond, imo-answerbench with GLM-5.3-Flash), adapted to Mochi 535B-A23B
serving on cw-us-east-08a GB200s (TP1/BF16, DP16/EP16, vLLM compilation and
FULL_AND_PIECEWISE CUDA graphs enabled).
"""

import argparse
from dataclasses import replace

from evalrecords.records import EvaluationSelection
from fray.types import JobTags
from iris.client.client import get_iris_ctx
from iris.rpc.proto_display import priority_band_value
from marin.evaluation.hardware import Platform
from marin.evaluation.model_config import ModelConfig, load_model_config
from marin.evaluation.runner import wait_and_report
from rigging.filesystem.storage_path import prefix_join
from rolloutengine.chat_template import MARIN_CHAT_TEMPLATE

from experiments.evaluation.evals import evaluation_for
from experiments.evaluation.launch import (
    LaunchSpec,
    launch_group,
    prepare_evaluation_batch,
)
from experiments.evaluation.models import MODEL_CATALOG_DIR
from experiments.marin_tokenizer import marin_tokenizer

CLUSTER = "cw-us-east-08a"
REGIONAL_PREFIX = "s3://marin-us-east-08a/marin"
DEFAULT_PRIORITY = "interactive"
PRIORITIES = ("batch", "interactive")
TOKENIZER_REVISION = "a5ca45f2feb6c959bd87b81689aa7279b5bdcaa2"
ISSUE = "https://github.com/marin-community/marin-logbooks/issues/202"
LCE_SEQ_LEN = 262_144

CHECKPOINTS: dict[str, dict[str, str | None]] = {
    "pre_lce": {
        "name": "mochi-base-step390251-merged-eotfix",
        "location": "s3://marin-us-east-02a/marin/exports/mochi/merged/139b752890-cpu-20261118-a1",
        "identity": "hero-ctx65k-merge-hb-avg11:step-390251:139b752890-cpu-20261118-a1:gen-eos-128009",
        # Pre-LCE merged checkpoint config.json has max_position_embeddings=65536;
        # override both max_position_embeddings and max_seq_len so RoPE and vLLM
        # serve 262144 positions identically to post_lce.
        "hf_overrides": '{"max_position_embeddings": 262144, "max_seq_len": 262144}',
    },
    "post_lce": {
        "name": "mochi-base-step393491-eotfix",
        # Byte-identical 08a mirror of s3://marin-us-east-02a/marin/exports/mochi/step-393491/468c3103dd-cpu-20261110-schema3-a1
        "location": "s3://marin-us-east-08a/marin/users/benfeuer/mochi-bringup/models/mochi-base-step393491/2026.11.17.1/hf",
        "identity": "hero-lce-log65536sq-step390k:step-393491:468c3103dd-cpu-20261110-schema3-a1:gen-eos-128009",
        "hf_overrides": None,
    },
    "pre_lce_h3orth": {
        # Exact name matches s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/hooks/mochi-hook-202-pre390k-h3orth.npz
        "name": "mochi-hook-202-pre390k-h3orth",
        "location": "s3://marin-us-east-02a/marin/exports/mochi/merged/139b752890-cpu-20261118-a1",
        "identity": "hero-ctx65k-merge-hb-avg11:step-390251:139b752890-cpu-20261118-a1:gen-eos-128009:h3orth-2643a22e",
        "hf_overrides": '{"max_position_embeddings": 262144, "max_seq_len": 262144}',
    },
    "post_lce_h3orth": {
        # Exact name matches s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/hooks/mochi-hook-202-post393k-h3orth.npz
        "name": "mochi-hook-202-post393k-h3orth",
        "location": "s3://marin-us-east-08a/marin/users/benfeuer/mochi-bringup/models/mochi-base-step393491/2026.11.17.1/hf",
        "identity": "hero-lce-log65536sq-step390k:step-393491:468c3103dd-cpu-20261110-schema3-a1:gen-eos-128009:h3orth-2643a22e",
        "hf_overrides": None,
    },
}


def _strip_default_chat_template_kwargs(args: tuple[str, ...]) -> tuple[str, ...]:
    """Drop SFT-only --default-chat-template-kwargs so base Mochi matches #162 base serving."""
    out: list[str] = []
    skip_next = False
    for arg in args:
        if skip_next:
            skip_next = False
            continue
        if arg == "--default-chat-template-kwargs":
            skip_next = True
            continue
        if arg.startswith("--default-chat-template-kwargs="):
            continue
        out.append(arg)
    return tuple(out)


def evaluation_model(
    checkpoint: str,
    *,
    model_location: str | None = None,
    model_name: str | None = None,
    model_identity: str | None = None,
) -> ModelConfig:
    """Build a TP1/BF16 DP16/EP16 GB200 serving config matching #162's tokenizer and chat template."""
    meta = CHECKPOINTS[checkpoint]
    base = load_model_config(MODEL_CATALOG_DIR / "open-athena/Mochi-SFT-step400407.yaml")
    vllm_extra_args = _strip_default_chat_template_kwargs(base.serve.vllm_extra_args)
    return replace(
        base,
        name=model_name or str(meta["name"]),
        location=model_location or str(meta["location"]),
        identity=model_identity or str(meta["identity"]),
        revision=None,
        tokenizer=marin_tokenizer,
        tokenizer_revision=TOKENIZER_REVISION,
        apply_chat_template=True,
        serve=replace(
            base.serve,
            tensor_parallel_size=1,
            data_parallel_size=16,
            max_model_len=LCE_SEQ_LEN,
            hf_overrides=meta["hf_overrides"],
            chat_template=MARIN_CHAT_TEMPLATE,
            auto_overrides=False,
            vllm_extra_args=vllm_extra_args,
        ),
        evaluation_num_concurrent=24,
    )


def evaluation_spec(
    checkpoint: str,
    secret_refs: tuple[str, ...],
    *,
    plan: bool,
    priority: str = DEFAULT_PRIORITY,
    model_location: str | None = None,
    model_name: str | None = None,
    model_identity: str | None = None,
    only: tuple[str, ...] = (),
    limit: int | None = None,
    run_id_suffix: str = "",
) -> LaunchSpec:
    """Select the identical 10 catalog protocols from #162."""
    model = evaluation_model(
        checkpoint,
        model_location=model_location,
        model_name=model_name,
        model_identity=model_identity,
    )
    all_selected = (
        *(
            EvaluationSelection(label=f"mrcr-{window}", benchmark="mrcr", protocol=window)
            for window in ("32k", "65k", "128k", "256k")
        ),
        EvaluationSelection(label="ruler-202k", benchmark="ruler", protocol="202k"),
        evaluation_for("ruler-256k"),
        EvaluationSelection(label="longbench-v2", benchmark="longbench-v2", protocol="no-thinking"),
        evaluation_for("aa-lcr"),
        evaluation_for("gpqa-diamond"),
        evaluation_for("imo-answerbench"),
    )
    if only:
        wanted = set(only)
        selected = tuple(e for e in all_selected if e.label in wanted)
        missing = sorted(wanted - {e.label for e in selected})
        if missing:
            raise ValueError(f"Unknown evaluation labels: {missing}")
    else:
        selected = all_selected
    run_id = None if plan else f"mochilce-{model.name}{run_id_suffix}"
    return LaunchSpec(
        model=model,
        evals=selected,
        platform=Platform.GPU,
        accelerator="GB200x4",
        limit=limit,
        records_prefix=prefix_join(REGIONAL_PREFIX, "evals"),
        submission_cluster=CLUSTER,
        federated_cluster=CLUSTER,
        priority_band=priority_band_value(priority),
        max_concurrent=2,
        version="mochi-lce-redo-2026.12.29-eotfix",
        run_id=run_id,
        description=f"#202 Mochi 262K LCE redo 10-benchmark evaluation: {model.name}",
        tags=JobTags(category="evaluation", gh_issue=ISSUE),
        secret_refs=secret_refs,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", choices=tuple(CHECKPOINTS))
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--priority", default=DEFAULT_PRIORITY, choices=PRIORITIES)
    parser.add_argument("--model-location", default=None)
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--model-identity", default=None)
    parser.add_argument("--only", default="", help="comma-separated subset of eval labels to run")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--run-id-suffix", default="")
    parser.add_argument("--secret-ref", action="append", default=[])
    args = parser.parse_args()
    only = tuple(label.strip() for label in args.only.split(",") if label.strip())
    spec = evaluation_spec(
        args.checkpoint,
        tuple(args.secret_ref),
        plan=args.plan,
        priority=args.priority,
        model_location=args.model_location,
        model_name=args.model_name,
        model_identity=args.model_identity,
        only=only,
        limit=args.limit,
        run_id_suffix=args.run_id_suffix,
    )
    batch = prepare_evaluation_batch(spec)
    if args.plan:
        print(f"{spec.model.name}: {spec.model.location} ({spec.accelerator}, {spec.federated_cluster})")
        print(f"  max_model_len={spec.model.serve.max_model_len}, hf_overrides={spec.model.serve.hf_overrides}")
        print(f"  records_prefix={spec.records_prefix}, secret_refs={spec.secret_refs}")
        for evaluation in batch.evaluations:
            print(f"  {evaluation.identity.eval_ref.name}")
        return

    ctx = get_iris_ctx()
    if ctx is None or ctx.client is None:
        raise RuntimeError("Run the evaluation through an in-region Iris CPU job.")
    group = launch_group(batch, ctx.client)
    print(f"{group.job.job_id}: {group.records_prefix}", flush=True)
    if not wait_and_report([group]):
        raise RuntimeError(f"Evaluation group {group.group_id} did not finish successfully.")


if __name__ == "__main__":
    main()
