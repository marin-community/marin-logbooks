# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reconcile controlled reward-model predictions and report size/series metrics in-region."""

import argparse
import gzip
import hashlib
import json
import math
from urllib.parse import quote

import numpy as np
import pyarrow.parquet as pq
from rigging.filesystem.buckets import filesystem_for

from experiments.post_training.loop_rubric_judge.reward_metrics import regression_metrics

CATALOG_SHA256 = "777dd32427ef18f05061ac3977c0bc71ae5297b3743df2e50b881520e14ba068"


def read_json(uri: str) -> dict:
    fs, key = filesystem_for(uri)
    return json.loads(fs.cat(key))


def behavior_metrics(predictions: np.ndarray, targets: np.ndarray) -> dict:
    negative = targets < 0
    clean = ~negative
    return {
        **regression_metrics(predictions, targets),
        "negative_count": int(negative.sum()),
        "clean_count": int(clean.sum()),
        "negative_recall": float(np.mean(predictions[negative] < 0)) if negative.any() else None,
        "clean_recall": float(np.mean(predictions[clean] >= 0)) if clean.any() else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", nargs=2, action="append", required=True, metavar=("SIZE", "RESULTS_URI"))
    parser.add_argument(
        "--allocation", required=True, help="Regional JSON containing measured per-size GPU-hour receipts"
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    candidates = dict(args.candidate)
    assert len(candidates) == len(args.candidate) and "0.8B" in candidates
    baseline = read_json(candidates["0.8B"])
    catalog_uri = baseline["arguments"]["catalog"]
    catalog_fs, catalog_key = filesystem_for(catalog_uri)
    assert hashlib.sha256(catalog_fs.cat(catalog_key)).hexdigest() == CATALOG_SHA256
    catalog = read_json(catalog_uri)
    metadata = {"train": [], "validation": []}
    for run in catalog["runs"]:
        for file in run["preparation"]["files"]:
            fs, key = filesystem_for(file["uri"])
            with fs.open(key, "rb") as source:
                rows = pq.read_table(
                    source, columns=["key", "label", "generated_tokens", "series_memberships"]
                ).to_pylist()
            metadata[run["preparation"]["split"]].extend(rows)
    train = metadata["train"]
    validation = metadata["validation"]
    assert len(train) == 17111 and len(validation) == 27078
    by_key = {row["key"]: row for row in validation}
    assert len(by_key) == len(validation) and not set(by_key) & {row["key"] for row in train}
    keys = sorted(by_key)
    targets = np.asarray([by_key[key]["label"] for key in keys], dtype=np.float64)
    masks = {"overall": np.ones(len(keys), dtype=bool)}
    masks.update(
        {name: np.asarray([name in by_key[key]["series_memberships"] for key in keys]) for name in ("105", "115", "91")}
    )
    train_targets = np.asarray([row["label"] for row in train])
    train_length = np.minimum(np.asarray([row["generated_tokens"] for row in train]) / 32768, 1)
    val_length = np.minimum(np.asarray([by_key[key]["generated_tokens"] for key in keys]) / 32768, 1)
    coefficients = np.linalg.lstsq(np.column_stack((np.ones(len(train)), train_length)), train_targets, rcond=None)[0]
    predictions = {
        "constant": np.full(len(targets), train_targets.mean()),
        "length_only": np.column_stack((np.ones(len(keys)), val_length)) @ coefficients,
    }
    evidence: dict[str, dict] = {}
    allocation = read_json(args.allocation)
    for size, uri in candidates.items():
        result = read_json(uri)
        assert result["data"]["catalog_sha256"] == CATALOG_SHA256
        for name in ("catalog", "seed", "epochs", "learning_rate", "accumulation"):
            assert result["arguments"][name] == baseline["arguments"][name], (size, name)
        assert result["versions"] == baseline["versions"] and result["world_size"] == 8
        root = uri.removesuffix("/RESULTS.json")
        fs, base = filesystem_for(root)
        records = [
            json.loads(line) for line in gzip.decompress(fs.cat(base + "/validation_predictions.jsonl.gz")).splitlines()
        ]
        saved = {row["key"]: row for row in records}
        assert len(saved) == len(records) and saved.keys() == by_key.keys()
        assert all(saved[key]["target"] == by_key[key]["label"] for key in keys)
        values = np.asarray([saved[key]["prediction"] for key in keys], dtype=np.float64)
        actual = regression_metrics(values, targets)
        for name, value in actual.items():
            expected = result["validation"][name]
            assert value == expected if value is None else math.isclose(value, expected, rel_tol=0, abs_tol=1e-10)
        reload = read_json(root + "/RELOAD_VALIDATION.json")
        assert reload["validation"] == "passed" and len(reload["comparisons"]) == 10
        training = read_json(root + "/TRAINING.json")
        assert training["completed_step"] == 535 and training["code_sha256"] == result["training_code_sha256"]
        backbone = result["data"]["model"]
        if size != "0.8B":
            backbone = read_json(training["arguments"]["initial_weights"] + "/STAGING_COMPLETE.json")
            assert backbone["license"] == "apache-2.0" and backbone["validation"] == "passed"
            assert backbone["catalog_sha256"] == CATALOG_SHA256
            assert backbone["tokenizer_vocab_and_special_ids_identical"]
            for name, value in {
                "epochs": 1,
                "learning_rate": 2e-5,
                "warmup_ratio": 0.03,
                "weight_decay": 0.01,
                "global_batch": 32,
                "seed": 17,
                "optimizer": "OptimizerNames.ADAMW_TORCH_FUSED",
                "scheduler": "SchedulerType.LINEAR",
                "eval_strategy": "IntervalStrategy.NO",
            }.items():
                assert training["training_contract"][name] == value, (size, name)
        assert backbone["model"] == f"Qwen/Qwen3.5-{size}"
        predictions[size] = values
        evidence[size] = {
            "backbone": {name: backbone[name] for name in ("model", "revision")},
            "license": "apache-2.0",
            "parameters": reload["parameters"],
            "trainable_parameters": reload["trainable_parameters"],
            "reward_head_parameters": reload["reward_head_parameters"],
            "results": uri,
            "checkpoint": root + "/model",
            "training_gpu_hours": training.get("training_gpu_hours"),
            "allocation": allocation[size],
            "training_code_sha256": training["code_sha256"],
            "reload": root + "/RELOAD_VALIDATION.json",
            "disagreements": result["disagreements"],
        }
    metrics = {
        name: {series: behavior_metrics(values[mask], targets[mask]) for series, mask in masks.items()}
        for name, values in predictions.items()
    }
    result = {
        "validation": "passed",
        "catalog": catalog_uri,
        "catalog_sha256": CATALOG_SHA256,
        "length_baseline_coefficients": coefficients.tolist(),
        "metrics": metrics,
        "evidence": evidence,
    }
    lines = [
        "# Dense Qwen3.5 reward-model size comparison",
        "",
        "Controlled comparison on the immutable 25-run bootstrap catalog: 17,111 train and 27,078 held-out traces. "
        "All runs use seed 17, one epoch, AdamW 2e-5, linear schedule, warmup 0.03, weight decay 0.01 "
        "and effective batch 32. Larger models use full-shard memory settings; fit and evaluation are separate jobs.",
        "",
        "Metrics measure agreement with the loop/stall teacher. Negative means reward<0, using a fixed zero "
        "threshold on raw head outputs. Whole inputs above 65,536 tokens are excluded; series memberships overlap "
        "and tasks may occur across different runs. All saved targets/keys and tokenizer identity are fixed.",
        "",
        "| Model | Series | N | MSE | Sign accuracy | Pearson | Spearman | Negative recall | Clean recall |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, subsets in metrics.items():
        for series, row in subsets.items():
            fields = [
                "n/a" if row[key] is None else f"{row[key]:.6f}"
                for key in ("mse", "sign_accuracy", "pearson", "spearman", "negative_recall", "clean_recall")
            ]
            lines.append("| " + " | ".join([name, series, str(row["n"]), *fields]) + " |")
    lines.extend(
        [
            "",
            "## Cost and provenance",
            "",
            "Training GPU-hours measure Trainer.train wall time multiplied by eight GPUs. Allocation receipts "
            "distinguish task runtime from queueing and include unsuccessful attempts explicitly. The resumed "
            "0.8B counters do not supply a full-epoch training timer; its task-runtime lineage is recorded separately.",
            "",
        ]
    )
    lines.extend(
        [
            "| Model | Training GPU-hours | Retained-lineage fit task GPU-hours | All attempted fit GPU-hours |",
            "|---|---:|---:|---:|",
        ]
    )
    for size, item in evidence.items():
        measured = item["training_gpu_hours"]
        timer = "unavailable (resumed)" if measured is None else f"{measured:.4f}"
        runtime = item["allocation"]
        lines.append(
            f"| {size} | {timer} | {runtime['retained_lineage_fit_task_gpu_hours']:.4f} | "
            f"{runtime['all_fit_task_gpu_hours_including_failed_trials']:.4f} |"
        )
    lines.append("")
    for size, item in evidence.items():
        lines.append(
            f"- {size}: `{item['backbone']['model']}@{item['backbone']['revision']}`, Apache-2.0; "
            f"{item['parameters']:,} total / {item['trainable_parameters']:,} trainable parameters. "
            f"All listed fit/probe/evaluation tasks "
            f"{item['allocation']['all_listed_task_gpu_hours']:.4f} GPU-hours. Results `{item['results']}` "
            f"([Filer](https://filer.marina.oa.dev/#{quote(item['results'], safe='')})); "
            f"checkpoint `{item['checkpoint']}` "
            f"([Filer](https://filer.marina.oa.dev/#{quote(item['checkpoint'], safe='')}))."
        )
    lines.extend(
        [
            "",
            "## Disagreements",
            "",
            "Ten largest wrong-sign scalar errors per trained size; teacher flags describe the teacher verdict. "
            "Full source keys and input hashes remain in each RESULTS.json.",
            "",
            "| Size | Key prefix | Series | Tokens | Judge | Predicted | Teacher flags |",
            "|---|---|---|---:|---:|---:|---|",
        ]
    )
    for size, item in evidence.items():
        for row in item["disagreements"]:
            lines.append(
                f"| {size} | {row['key'][:12]} | {','.join(row['series_memberships'])} | "
                f"{row['generated_tokens']} | {row['judge_reward']:.5f} | {row['predicted_reward']:.5f} | "
                f"{','.join(row['flags']) or 'clean'} |"
            )
    lines.extend(
        [
            "",
            "This single-seed comparison supports a descriptive choice. A full 71-run fit is a proposed follow-up "
            "and has not run. Preserve teacher errors, negative-recall limits, length exclusions and possible "
            "task overlap when interpreting size differences.",
            "",
        ]
    )
    fs, base = filesystem_for(args.output)
    fs.pipe(base + "/COMPARISON.json", json.dumps(result, allow_nan=False, indent=2).encode())
    fs.pipe(base + "/README.md", "\n".join(lines).encode())
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
