# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Publish the validated loop-rubric sequence regressors from regional S3 to public HF repos."""

import argparse
import hashlib
import json
import os
import shutil
import urllib.request
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import HfApi, hf_hub_download
from levanter.compat.hf_generation_config import END_OF_TURN_TOKENS, export_generation_config, write_generation_config
from marin.inference.generation_config import MARIN_GENERATION_CONFIG_DEFAULTS
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.secrets import require_secret, secret_path
from transformers import AutoTokenizer

from experiments.grug.moe_hero_ep.ops.upload_hf import RESPONSIBLE_USE, WARNING, validate_model_card

ROOT = "s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge"
SIZES = ("0.8B", "2B", "4B")
RECOMMENDED_SIZE = "2B"
COMPLETION_RECEIPT = "COMPLETE.json"
TRAINING_RECEIPT = "TRAINING.json"
COLLECTION_TITLE = "Loop-rubric reward models (Marin)"
EVIDENCE_COMMIT = "ffa5225554e9ccdd651f3ec60e20e17a8623f9ac"
ISSUE = "https://github.com/marin-community/marin-logbooks/issues/130"
LICENSE_URL = (
    "https://raw.githubusercontent.com/OpenMDW/OpenMDW/9067ba54b2f84bc9e15a05734f570ec88e9f445d/"
    "1.1/LICENSE.OpenMDW-1.1"
)
UPSTREAM_LICENSE = "LICENSE.Qwen-Apache-2.0"
PROVENANCE = "MODEL_SOURCE.json"


@dataclass(frozen=True)
class HubVerification:
    revision: str
    private: bool
    files_verified: int
    generation_config: dict


@dataclass(frozen=True)
class UploadedModel:
    size: str
    repo_id: str
    url: str
    expected_files: dict[str, dict]
    source: dict
    verification: HubVerification


def repo_id(size: str) -> str:
    return f"open-athena/loop-rubric-reward-qwen-{size.lower()}-2026.12"


def upstream_notice(base: dict) -> str:
    return (
        f"Derived from {base['model']} at {base['revision']}.\n"
        f"Upstream: https://huggingface.co/{base['model']}\n"
        f"The original Apache-2.0 license is retained verbatim in {UPSTREAM_LICENSE}.\n"
    )


def model_provenance(evidence: dict, comparison: dict, receipt_bytes: bytes) -> dict:
    """Build the immutable source record without training examples."""
    return {
        "checkpoint": evidence["checkpoint"],
        "checkpoint_receipt_sha256": hashlib.sha256(receipt_bytes).hexdigest(),
        "original_checkpoint_files": json.loads(receipt_bytes)["files"],
        "original_license_exported_as": UPSTREAM_LICENSE,
        "base": evidence["backbone"],
        "catalog_sha256": comparison["catalog_sha256"],
        "experimental_code_commit": EVIDENCE_COMMIT,
        "training_code_sha256": evidence["training_code_sha256"],
        "issue": ISSUE,
    }


def render_model_card(size: str, comparison: dict) -> str:
    """Describe the frozen teacher-agreement experiment and this checkpoint's measured results."""
    evidence = comparison["evidence"][size]
    base = evidence["backbone"]
    allocation = evidence["allocation"]
    timer = evidence["training_gpu_hours"]
    lines = [
        "---",
        "license: openmdw-1.1",
        "library_name: transformers",
        "pipeline_tag: text-classification",
        f"base_model: {base['model']}",
        "base_model_relation: finetune",
        "language:",
        "- en",
        "tags:",
        "- marin",
        "- reward-model",
        "- regression",
        "- qwen3_5",
        "---",
        "",
        f"# Loop-rubric reward model — Qwen3.5-{size}",
        "",
        WARNING,
        "",
        RESPONSIBLE_USE,
        "",
        "This checkpoint assigns one raw scalar reward to a rendered rollout trace. It approximates a rubric judge "
        "for looping, rambling, off-policy behavior, repeated tool cycles and long stalls. The text backbone and "
        "scalar regression head were trained; unused vision parameters stayed frozen. Architecture: "
        "`Qwen3_5ForSequenceClassification`, one regression label.",
        "",
        f"Base model: [{base['model']}](https://huggingface.co/{base['model']}) at revision `{base['revision']}`. "
        f"The base Qwen Apache-2.0 license is preserved in `{UPSTREAM_LICENSE}`; the root LICENSE contains the "
        "full official OpenMDW 1.1 agreement. NOTICE records the upstream origin.",
        "",
        f"[Experiment and discussion]({ISSUE}) · "
        f"[Code branch](https://github.com/marin-community/marin-logbooks/tree/codex/130-loop-rubric-reward) · "
        f"[Frozen code and notebook](https://github.com/marin-community/marin-logbooks/blob/{EVIDENCE_COMMIT}/"
        "logbooks/130-loop-rubric-reward/notebook.md)",
        "",
        "## Training data and objective",
        "",
        "Training data consists of rubric-scored coding, tool-use and reasoning rollout traces from Marin "
        "logbook series #105, #115 and #91. The teacher was GLM-5.3-Flash, with archived #105 verdicts reused "
        "for the original criteria where available. Repeated-tool and long-stall signals were added through "
        "the existing VerifyIt judge framework. Any flagged criterion receives -1; otherwise the target is "
        "`0.1 + 0.9 * min(generated_tokens / 32768, 1)`. Errors and incomplete judge inputs have no target. "
        "The released model repository contains model files and descriptive metadata; training traces and "
        "per-trace judgment records remain in their original restricted stores.",
        "",
        "The frozen 25-run catalog contains 17,111 training and 27,078 held-out traces. Entire runs are assigned "
        "to validation when the first 16 hex digits of SHA256(run), interpreted as an integer, are zero modulo "
        "five. Training and validation runs are disjoint; tasks can recur across runs. Whole rendered inputs "
        "above 65,536 Qwen tokens are excluded without truncation. Judge labels and criterion flags are "
        "targets/metadata, not model input features.",
        "",
        "All sizes used one epoch, seed 17, fused AdamW at 2e-5, linear schedule, warmup 0.03, weight decay 0.01 "
        "and effective batch 32, with BF16 autocast, FP32 parameters and gradient checkpointing. Larger fits "
        "used eight-H100 FSDP1 full-shard memory settings. The 0.8B fit resumed its verified step-500 "
        "model/optimizer/scheduler/RNG checkpoint; all final models completed step 535. Evaluation ran in "
        "separate jobs. The frozen catalog SHA256 is "
        f"`{comparison['catalog_sha256']}`.",
        "",
        "## Held-out comparison-v1 metrics",
        "",
        "These measure agreement with the teacher at an unchanged zero sign threshold on raw head outputs. "
        "Negative recall is the fraction of negative teacher targets predicted below zero; clean recall is "
        "the fraction of nonnegative targets predicted at or above zero. Series memberships overlap.",
        "",
        "| Cohort | N | MSE | Sign accuracy | Pearson | Spearman | Negative recall | Clean recall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cohort, metrics in comparison["metrics"][size].items():
        lines.append(
            f"| {cohort} | {metrics['n']:,} | {metrics['mse']:.6f} | {100 * metrics['sign_accuracy']:.3f}% | "
            f"{metrics['pearson']:.6f} | {metrics['spearman']:.6f} | "
            f"{100 * metrics['negative_recall']:.3f}% | {100 * metrics['clean_recall']:.3f}% |"
        )
    lines.extend(
        [
            "",
            "Training-only baselines on the same held-out set: constant MSE 0.220971 / sign accuracy 84.881%; "
            "length-only OLS MSE 0.216680 / sign accuracy 85.479% / Spearman -0.425041. "
            "The length feature is `min(generated_tokens/32768,1)`.",
            "",
            f"Measured retained fit-task cost: **{allocation['retained_lineage_fit_task_gpu_hours']:.4f} H100 "
            f"GPU-hours**. All attempted fit tasks: {allocation['all_fit_task_gpu_hours_including_failed_trials']:.4f}; "
            f"all listed probe/fit/evaluation tasks: {allocation['all_listed_task_gpu_hours']:.4f} GPU-hours. "
            "Queueing, CPU jobs and one-GPU reloads are excluded. Costs include asymmetric checkpoint/recovery "
            "overhead and are observed task runtimes, not provider billing or a pure compute benchmark.",
            (
                "Training-loop GPU-hours: unavailable for the complete resumed 0.8B epoch."
                if timer is None
                else f"Time measured inside Trainer.train: {timer:.4f} H100 GPU-hours, "
                "including recovery-checkpoint I/O and excluding standalone final model publication."
            ),
            "",
            "All seven final source file hashes were verified in an independent reload job; ten real held-out "
            "outputs per model reproduced bit-exactly at the original absolute 0.02 / relative 0.01 and "
            "matching-sign protocol. The comparison independently reconciled all held-out keys/targets, model "
            "and tokenizer pins, runtime and training contracts.",
            "",
            "## Model recommendation and limits",
            "",
            f"**Recommended checkpoint: [{repo_id(RECOMMENDED_SIZE)}]"
            f"(https://huggingface.co/{repo_id(RECOMMENDED_SIZE)}).** "
            "The 2B model has the best overall MSE, sign accuracy, Pearson, Spearman and negative recall. "
            "Relative to 0.8B, MSE improves 2.762% and sign accuracy only 0.0406 percentage points, or 11 "
            "additional correct signs. Negative recall improves on #115 and falls on #105/#91. Its retained "
            "fit-task cost is about 42% higher. The 0.8B model remains a viable lower-cost reference. The 4B "
            "model costs more and loses to 2B on these global metrics; individual #91 metrics have tradeoffs.",
            "",
            "This is one seed and one frozen training subset. Teacher errors, cross-run task overlap, "
            "overlapping series memberships and negative-enriched length exclusions limit interpretation. "
            "Reported teacher agreement does not demonstrate downstream RL gains. The larger prepared 71-run "
            "catalog was not used to train these checkpoints; no full-catalog fit, 9B fit or deployment was run.",
            "",
            "## Scoring and runtime",
            "",
            "Use `AutoTokenizer` and `AutoModelForSequenceClassification` with Transformers 5.12.1. The validated "
            "runtime used Torch 2.13.0+cu132, Accelerate 1.12.0, flash-linear-attention/fla-core 0.6.1 and Triton "
            "3.7.1. Reproduce the recorded renderer, tokenize the rendered trace directly with special tokens, "
            "and enforce the complete-input cap. Read `model(**inputs).logits` as the raw, unbounded reward; "
            "the model does not apply the target formula at inference. Wrapping the rendered trace in another "
            "chat template changes the trained input format. This is a sequence regressor. The supplied "
            "generation_config.json carries standard Marin export sampling/stop-token metadata; scoring uses "
            "the regression forward pass.",
            "",
            f"Exact experimental source: `codex/130-loop-rubric-reward @ {EVIDENCE_COMMIT}`. "
            f"Data preparation, fit/evaluation/reload and analysis commands are linked from [#130]({ISSUE}). "
            "MODEL_SOURCE.json records immutable source hashes and the base revision without training examples.",
            "",
        ]
    )
    return "\n".join(lines)


def verify_hub_files(api: HfApi, repo: str, revision: str, expected: dict[str, dict]) -> HubVerification:
    """Verify Hub file sizes/hashes and read the published card, license and configuration bytes."""
    info = api.model_info(repo, revision=revision, files_metadata=True)
    assert info.siblings is not None and info.sha == revision and info.private is not None
    files = {item.rfilename: item for item in info.siblings}
    readback = {}
    assert set(files) <= set(expected) | {".gitattributes"} and set(expected) <= set(files)
    for name, record in expected.items():
        remote = files[name]
        assert remote.size == record["bytes"], (repo, name)
        if remote.lfs is not None:
            assert remote.lfs.sha256 == record["sha256"], (repo, name)
        if remote.lfs is None or name in {"README.md", "LICENSE", "generation_config.json"}:
            assert not name.endswith(".safetensors"), "Weights require a verifiable Hub LFS SHA256"
            downloaded = hf_hub_download(repo, name, revision=revision, token=api.token, force_download=True)
            data = Path(downloaded).read_bytes()
            assert hashlib.sha256(data).hexdigest() == record["sha256"], (repo, name)
            readback[name] = data
    validate_model_card(readback["README.md"], readback["LICENSE"])
    generation = json.loads(readback["generation_config.json"])
    assert all(generation[key] == value for key, value in MARIN_GENERATION_CONFIG_DEFAULTS.items())
    assert isinstance(generation["eos_token_id"], list) and generation["eos_token_id"]
    return HubVerification(
        revision=revision, private=info.private, files_verified=len(expected), generation_config=generation
    )


def publish_public_collection(api: HfApi) -> dict:
    """Create the requested public collection and verify its anonymous membership view."""
    collection = api.create_collection(
        COLLECTION_TITLE,
        namespace="open-athena",
        private=False,
        exists_ok=True,
        token=api.token,
        description=(
            "Marin loop/stall rubric sequence regressors: 0.8B, 2B (recommended), and 4B. "
            "Frozen 25-run comparison; see marin-logbooks #130."
        ),
    )
    expected_ids = {repo_id(size) for size in SIZES}
    assert all(item.item_type == "model" and item.item_id in expected_ids for item in collection.items)
    for size in SIZES:
        api.add_collection_item(
            collection.slug,
            repo_id(size),
            "model",
            exists_ok=True,
            token=api.token,
            note=(
                "Recommended aggregate scalar reward approximator"
                if size == RECOMMENDED_SIZE
                else "Controlled size-sweep reference"
            ),
        )
    api.update_collection_metadata(collection.slug, private=False, token=api.token)
    collection = HfApi(token=False).get_collection(collection.slug)
    assert collection.private is False and collection.title == COLLECTION_TITLE and collection.owner == "open-athena"
    assert {(item.item_type, item.item_id) for item in collection.items} == {("model", repo) for repo in expected_ids}
    return {"collection_url": collection.url, "collection_slug": collection.slug, "collection_public": True}


def publish(comparison: dict, cards: Path, report_uri: str) -> None:
    """Publish completed fits, verify Hub file metadata, and anonymously read public cards and licenses."""
    assert comparison["validation"] == "passed" and set(comparison["evidence"]) == set(SIZES)
    discovered = set()
    source_fs, source_key = filesystem_for(ROOT)
    for prefix in ("reward-model-v1", "reward-model-scale-v1"):
        for key in source_fs.find(prefix_join(source_key, prefix)):
            if key.endswith(f"/model/{COMPLETION_RECEIPT}") and "/checkpoint-" not in key:
                discovered.add(str(StoragePath(source_fs.unstrip_protocol(key)).parent))
    expected_checkpoints = {record["checkpoint"] for record in comparison["evidence"].values()}
    assert discovered == expected_checkpoints, {
        "additional_final_models": sorted(discovered - expected_checkpoints),
        "missing_final_models": sorted(expected_checkpoints - discovered),
    }
    print(json.dumps({"phase": "source_inventory_verified", "final_models": sorted(discovered)}), flush=True)
    with urllib.request.urlopen(LICENSE_URL) as response:
        license_text = response.read()
    for size in SIZES:
        card = (cards / (size.lower() + ".md")).read_bytes()
        assert card == render_model_card(size, comparison).encode()
        validate_model_card(card, license_text)
    assert os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
    assert secret_path("HF_TOKEN").is_file()
    os.environ["HF_TOKEN"] = require_secret("HF_TOKEN")
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.whoami()
    uploaded: list[UploadedModel] = []
    for size in SIZES:
        evidence = comparison["evidence"][size]
        fs, key = filesystem_for(evidence["checkpoint"])
        receipt_bytes = fs.cat(prefix_join(key, COMPLETION_RECEIPT))
        receipt = json.loads(receipt_bytes)
        training_fs, training_key = filesystem_for(str(StoragePath(evidence["checkpoint"]).parent / TRAINING_RECEIPT))
        assert json.loads(training_fs.cat(training_key))["completed_step"] == 535
        with TemporaryDirectory(prefix="loop-hf-model-") as directory:
            local = Path(directory)
            for record in receipt["files"]:
                path = local / record["path"]
                assert path.resolve().is_relative_to(local.resolve())
                path.parent.mkdir(parents=True, exist_ok=True)
                fs.get_file(prefix_join(key, record["path"]), str(path))
                with path.open("rb") as source:
                    assert hashlib.file_digest(source, "sha256").hexdigest() == record["sha256"]
                assert path.stat().st_size == record["bytes"]
            shutil.move(local / "LICENSE", local / UPSTREAM_LICENSE)
            assert b"Apache License" in (local / UPSTREAM_LICENSE).read_bytes()
            (local / "LICENSE").write_bytes(license_text)
            card = (cards / (size.lower() + ".md")).read_bytes()
            (local / "README.md").write_bytes(card)
            base = evidence["backbone"]
            (local / "NOTICE").write_text(upstream_notice(base))
            tokenizer = AutoTokenizer.from_pretrained(local, local_files_only=True)
            template = tokenizer.get_chat_template()
            generation = export_generation_config(
                tokenizer, chat_template=template, sampling_defaults=MARIN_GENERATION_CONFIG_DEFAULTS
            )
            end_of_turn = {tokenizer.get_vocab()[token] for token in END_OF_TURN_TOKENS if token in template}
            assert end_of_turn and end_of_turn <= set(generation["eos_token_id"])
            write_generation_config(str(local), generation)
            provenance = model_provenance(evidence, comparison, receipt_bytes)
            (local / PROVENANCE).write_text(json.dumps(provenance, indent=2) + "\n")
            expected = {}
            for path in sorted(local.rglob("*")):
                if path.is_file():
                    with path.open("rb") as source:
                        expected[str(path.relative_to(local))] = {
                            "bytes": path.stat().st_size,
                            "sha256": hashlib.file_digest(source, "sha256").hexdigest(),
                        }
            repo = repo_id(size)
            if api.repo_exists(repo):
                existing = set(api.list_repo_files(repo)) - {".gitattributes"}
                if existing:
                    old = json.loads(Path(hf_hub_download(repo, PROVENANCE, token=api.token)).read_bytes())
                    assert old == provenance, "Existing repository belongs to a different source checkpoint"
            api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
            commit = api.upload_folder(
                repo_id=repo,
                folder_path=local,
                repo_type="model",
                allow_patterns=list(expected),
                commit_message="Publish the validated loop-rubric reward checkpoint",
            )
            checked = verify_hub_files(api, repo, commit.oid, expected)
            uploaded.append(
                UploadedModel(
                    size=size,
                    repo_id=repo,
                    url=f"https://huggingface.co/{repo}",
                    expected_files=expected,
                    source=provenance,
                    verification=checked,
                )
            )
            print(
                json.dumps({"phase": "uploaded_and_verified", "size": size, "repo": repo, "revision": commit.oid}),
                flush=True,
            )
    public = HfApi(token=False)
    public_models = []
    for model in uploaded:
        api.update_repo_settings(model.repo_id, private=False, gated=False)
        verification = verify_hub_files(public, model.repo_id, model.verification.revision, model.expected_files)
        assert verification.private is False
        public_models.append(replace(model, verification=verification))
    public_fs, public_key = filesystem_for(str(StoragePath(report_uri).parent / "PUBLIC_MODELS.json"))
    public_fs.pipe(public_key, json.dumps([asdict(model) for model in public_models], indent=2).encode())
    collection = publish_public_collection(api)
    report = {
        "validation": "passed",
        **collection,
        "models": [asdict(model) for model in public_models],
        "completed_final_models_audited": sorted(discovered),
        "official_license_url": LICENSE_URL,
        "license_sha256": hashlib.sha256(license_text).hexdigest(),
        "verification": (
            "Source hashes; Hub file sizes/LFS SHA256; exact README/LICENSE bytes and notices; "
            "generation stop tokens; anonymous public model and collection reads"
        ),
    }
    output_fs, output_key = filesystem_for(report_uri)
    output_fs.pipe(output_key, json.dumps(report, indent=2).encode())
    print(json.dumps(report), flush=True)


def finalize_publication(comparison: dict, cards: Path, report_uri: str) -> None:
    """Complete collection publication using existing public model revisions and metadata only."""
    assert comparison["validation"] == "passed" and set(comparison["evidence"]) == set(SIZES)
    assert os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1" and secret_path("HF_TOKEN").is_file()
    os.environ["HF_TOKEN"] = require_secret("HF_TOKEN")
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.whoami()
    public = HfApi(token=False)
    for size in SIZES:
        assert public.model_info(repo_id(size)).private is False
    collection = publish_public_collection(api)
    print(json.dumps({"phase": "public_collection_created", **collection}), flush=True)
    with urllib.request.urlopen(LICENSE_URL) as response:
        license_text = response.read()
    models = []
    for size in SIZES:
        repo = repo_id(size)
        evidence = comparison["evidence"][size]
        fs, key = filesystem_for(evidence["checkpoint"])
        receipt_bytes = fs.cat(prefix_join(key, COMPLETION_RECEIPT))
        receipt = json.loads(receipt_bytes)
        provenance = model_provenance(evidence, comparison, receipt_bytes)
        expected = {
            UPSTREAM_LICENSE if item["path"] == "LICENSE" else item["path"]: {
                "bytes": item["bytes"],
                "sha256": item["sha256"],
            }
            for item in receipt["files"]
        }
        card = (cards / (size.lower() + ".md")).read_bytes()
        assert card == render_model_card(size, comparison).encode()
        validate_model_card(card, license_text)
        info = public.model_info(repo)
        assert info.sha is not None and info.private is False
        tokenizer = AutoTokenizer.from_pretrained(repo, revision=info.sha, token=False)
        template = tokenizer.get_chat_template()
        generation = export_generation_config(
            tokenizer, chat_template=template, sampling_defaults=MARIN_GENERATION_CONFIG_DEFAULTS
        )
        end_of_turn = {tokenizer.get_vocab()[token] for token in END_OF_TURN_TOKENS if token in template}
        assert end_of_turn and end_of_turn <= set(generation["eos_token_id"])
        with TemporaryDirectory(prefix="loop-hf-metadata-") as directory:
            generation_bytes = write_generation_config(directory, generation).read_bytes()
        additions = {
            "README.md": card,
            "LICENSE": license_text,
            "NOTICE": upstream_notice(evidence["backbone"]).encode(),
            PROVENANCE: (json.dumps(provenance, indent=2) + "\n").encode(),
            "generation_config.json": generation_bytes,
        }
        for name, data in additions.items():
            expected[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        verification = verify_hub_files(public, repo, info.sha, expected)
        assert verification.private is False
        models.append(UploadedModel(size, repo, f"https://huggingface.co/{repo}", expected, provenance, verification))
        print(json.dumps({"phase": "public_model_reverified", "repo": repo, "revision": info.sha}), flush=True)
    report = {
        "validation": "passed",
        **collection,
        "models": [asdict(model) for model in models],
        "completed_final_models_audited": sorted(item["checkpoint"] for item in comparison["evidence"].values()),
        "official_license_url": LICENSE_URL,
        "license_sha256": hashlib.sha256(license_text).hexdigest(),
        "verification": (
            "Anonymous public model/collection reads; source receipt versus Hub sizes/LFS SHA256; "
            "exact cards, licenses, notices, provenance and template-aware generation config"
        ),
        "upload_job": "/benfeuer/loop-rubric-judge-publish-hf-v2",
    }
    output_fs, output_key = filesystem_for(report_uri)
    output_fs.pipe(output_key, json.dumps(report, indent=2).encode())
    print(json.dumps(report), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest="operation", required=True)
    render = operations.add_parser("render-cards")
    render.add_argument("--comparison", type=Path, required=True)
    render.add_argument("--cards", type=Path, required=True)
    for operation in ("publish", "finalize"):
        command = operations.add_parser(operation)
        command.add_argument("--comparison-uri", required=True)
        command.add_argument("--cards", type=Path, required=True)
        command.add_argument("--report-uri", required=True)
    args = parser.parse_args()
    if args.operation == "render-cards":
        comparison = json.loads(args.comparison.read_text())
        args.cards.mkdir(parents=True, exist_ok=True)
        for size in SIZES:
            (args.cards / (size.lower() + ".md")).write_text(render_model_card(size, comparison))
        return
    fs, key = filesystem_for(args.comparison_uri)
    comparison = json.loads(fs.cat(key))
    if args.operation == "finalize":
        finalize_publication(comparison, args.cards, args.report_uri)
        return
    publish(comparison, args.cards, args.report_uri)


if __name__ == "__main__":
    main()
