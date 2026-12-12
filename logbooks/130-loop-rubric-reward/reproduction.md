# Reproducing the loop/stall judge and reward-model results

The notebook records the decisions and results. This directory and the Marin-derived branch preserve their execution source. The run program is retired after the final comparison; these are historical commands, not a request to launch more fits. Existing output prefixes are evidence and must be preserved.

## Captured commands and source

[launch-records.json](launch-records.json) records each historical root's exact workload argument vector, requested CPUs/memory/disk/device, timeout, priority enum, target peer and immutable workspace bundle ID. It includes failed attempts. It was captured with a bounded controller SELECT over this lane's root jobs; environment and secret fields were excluded. A `<contents of inline_python_source>` argument denotes the complete, base64-encoded, byte-preserved Python `-c` source at the named relative path, with its SHA256. Other arguments retain their original order and values.

The `execution-archive/` base64 files preserve inline entrypoints without allowing text formatters to change their bytes. Decode the carrier before execution. `bundle-source-index.json` maps original bundle IDs and source paths to the base64-encoded, byte-preserved files in `bundle-sources/`; these include temporary inventory/staging scripts that were not in Git. The source-recovery program is [archive_sources.py](archive_sources.py). It checks every workspace bundle SHA256, selects only task Python source, and writes the recovered sources and inventory inside the bundle bucket's region. It never selects job environments or reads secret files. These historical copies retain their original style and are not automatically imported or executed.

To reconstruct one recorded workload argument vector for inspection:

```python
import base64
import hashlib
import json
from pathlib import Path

archive = Path("logbooks/130-loop-rubric-reward")
records = json.loads((archive / "launch-records.json").read_text())["records"]
record = next(row for row in records if row["job"] == "/benfeuer/loop-rubric-judge-rm-scale-fit-4b-v1")
argv = list(record["entrypoint_argv"])
if "inline_python_source" in record:
    code = base64.decodebytes((archive / record["inline_python_source"]).read_bytes())
    assert hashlib.sha256(code).hexdigest() == record["inline_python_sha256"]
    argv[2] = code.decode()
print(json.dumps(argv, indent=2))
```

A script entrypoint such as `scripts/stage_model.py` is reconstructed from that root's bundle ID and source path in `bundle-source-index.json`. Its source hash identifies the archived base64 carrier; decode it to recover the original file bytes. The rest of Marin and its pinned dependencies remain in the research branch and its preserved Git history. Material source revisions are in the notebook; do not run a historical failure against newer code and claim it reproduced the original execution.

All actual object reads/writes ran inside Iris jobs. Large weights were staged from HF directly into regional S3, never through the Mac. Source inventories and snapshots are external inputs: recreating the current head of a private archive is not a replacement for its captured revision. Private source access requires the operator's authorized `SOURCE_ENV` Iris file secret. No credential value is recorded here. RNO jobs use explicit `MARIN_PREFIX=s3://marin-rno2a/marin` and `MARIN_TEMP_PREFIX=s3://marin-rno2a`; source inventory jobs run in their recorded bucket region. The source archive CPU job runs in 02a because the Iris bundle store is there.

## Judge scoring and validation

The entrypoints in `experiments/post_training/loop_rubric_judge/` own the rubric, source readers, archived #105 signal reuse, masked-input recovery, scoring, coverage and reports. [final-audit.py.txt](final-audit.py.txt) and its exact captured audit invocations independently reconcile all source/run/row receipts, scores and source hashes. The archived smoke-review command reproduces sample selection; the notebook preserves the manual review judgments.

1. Inventory/staging roots in the launch records capture the private HF revisions, native Finestore commits, retained ZIP/object plans, immutable decoder and teacher weights. Use the source inventory and per-run coverage receipts as the authoritative original input set.
2. Teacher deployment uses the 16 recorded `glm-replica-00` through `glm-replica-15` roots, eight H100s each, with their distinct endpoints. The failed native DP fleet remains recorded separately. `serve.py` preserves the vLLM command. Upstream vLLM 0.34 selected Torch compilation mode NONE for breakable graphs; FULL_AND_PIECEWISE CUDA graphs and custom-kernel JIT stayed active. No eager override was supplied.
3. The smoke/native/retained/recovery/resume roots preserve the exact source filters, endpoint lists and concurrency. Inline recovery and handoff scripts are in the execution archive. They preserve completed original shards and verify source/input hashes before merging supplements. Re-judging a frozen input can still vary with teacher execution; use stored judgments to reproduce the reported metric tables.
4. `report.py`, the final audits and the archived metadata publication command reproduce coverage, arm/series distributions, schema and completion evidence from those stored rows. They perform object I/O regionally. Archived validation scripts containing `sys.orig_argv` assertions must be passed as Python `-c` source, rather than executed as a file.

## Reward catalog, fit, evaluation and reload

`reward_data.py` supplies the exact `freeze`, partitioned `prepare` and `catalog` commands in the launch records. These reconstruct the rendered judged input, verify its hash, tokenize with the frozen 0.8B tokenizer, exclude whole inputs above 65,536 tokens, and assign runs to the deterministic split. Labels and judge criteria remain targets/metadata, not input features.

The initial catalog command used `--selection ready` while only 25 runs were prepared. Preparation later completed 71 runs. Re-running `ready` now does not recreate that selection. All three reported fits instead read the immutable bootstrap catalog with SHA256 `777dd32427ef18f05061ac3977c0bc71ae5297b3743df2e50b881520e14ba068`: 17,111 train and 27,078 validation examples. The full catalog is a separate untrained input, not a replacement for this comparison.

- `reward_stage.py` stages the larger Apache-2.0 dense HF revisions and verifies license, dense architecture, tokenizer identity and frozen catalog. The initial 0.8B staging source is also captured in the launch archive.
- `reward_runtime.py` installs the pinned runtime additions and invokes torchrun. `reward_train.py` trains the standard sequence-classification scalar head and text backbone with mean MSE; unused vision parameters stay frozen. The exact bootstrap v3/v4 source revisions and checkpoint-500 resume are in the notebook and Git history.
- Larger fit source is `56cd098f01c03821fd4fb372ada53c8500948d61`; the training file SHA256 is `dcd107a2fe46b0c1306188a99945d8ed7092cbff4aa987091740d8729ba7573c`. Both larger models use one epoch, seed 17, fused AdamW 2e-5, linear schedule, warmup 0.03, decay 0.01, microbatch 1, accumulation 4, eight H100s and FSDP1 full-shard. The frozen contracts are in TRAINING.json.
- `submit_evaluation.py` preserves the exact separate evaluation launch. It verifies the training file hash and reads the final checkpoint and training receipt. The real eight-example output/label check precedes the complete held-out pass. Fit uses `eval_strategy=no`.
- [rm-reload.py.txt](rm-reload.py.txt) is the identical baseline/size-sweep reload protocol. The captured reload entrypoints install pinned additions, run this text as Python `-c`, verify every final model file hash and compare ten real held-out predictions at unchanged absolute 0.02 / relative 0.01 tolerances and matching signs. Successful outputs and hashes are in RELOAD_VALIDATION.json. Do not loosen the protocol after observing a mismatch.

For example, the recorded 4B fit workload is exactly:

```text
python -m experiments.post_training.loop_rubric_judge.reward_runtime --processes 8 fit --initial-weights s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/models/Qwen3.5-4B/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --output s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/reward-model-scale-v1/4b/fit-v1 --catalog s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/reward-model-v1/bootstrap-catalog.json --seed 17 --sharding full_shard --epochs 1 --learning-rate 2e-5 --accumulation 4 --save-steps 250
```

Its Iris request was interactive cw-rno2a, H100x8, CPU 32, host/disk 256GiB, timeout 43,200 seconds, GPU extra enabled, explicit regional prefixes and extra resources enabled. `launch-records.json` has the corresponding exact byte/resource/enum values for every root. Published history must be retained; a later authorized experiment needs a distinct output prefix.

## Metrics, baselines and measured cost

`training_cost.py` consumes the bounded controller CSV for exact terminal eight-H100 attempts; the captured comparison entrypoint embeds the same small allocation receipt before regional publication. It separates retained bootstrap fit lineage, failed fit attempts and all listed fit/probe/evaluation task runtime. Queueing, CPU jobs and one-GPU reloads are excluded. Trainer.train timing is recorded separately for larger models; a complete baseline timer is unavailable because it resumed.

`reward_scale_report.py` is the final analysis entrypoint. It independently checks the frozen catalog, all held-out keys/targets, source/contracts/runtime/tokenizer pins and passed reload receipts before recomputing global and per-series MSE, sign accuracy, Pearson, Spearman and negative/clean recalls. It fits the constant and length OLS baselines on training rows only, records the ten largest wrong-sign scalar errors per size, and writes COMPARISON.json plus README.md. The exact final invocation and CPU wrapper are captured in the launch records when the job completes. All three candidate URIs are immutable artifacts linked from the notebook.

The notebook and issue distinguish agreement with the teacher from verified behavioral quality. Series memberships overlap; runs can share tasks; full-input exclusions are enriched for negatives; this is a single-seed comparison. These limitations apply to any reproduction.


## Exact metadata capture and source collection

[launch-metadata.sql](launch-metadata.sql) is the bounded root-job metadata query used for the final command inventory. [capture_launch_records.py](capture_launch_records.py) converts its CSV into the captured argv/resources and byte-preserved inline source carriers. [allocation.sql](allocation.sql) selects only the twelve terminal eight-H100 attempts used in cost accounting. These SELECTs do not include environment or secret fields.

```text
uv run --no-sync iris --cluster marin query <launch-metadata.sql contents> -f csv > launch-metadata.csv
python3 logbooks/130-loop-rubric-reward/capture_launch_records.py --metadata launch-metadata.csv --output logbooks/130-loop-rubric-reward
uv run --no-sync iris --cluster marin job logs /benfeuer/loop-rubric-judge-source-archive-v2 --substring '"kind":' --no-tail --max-lines 10000 > source-archive.log
python3 logbooks/130-loop-rubric-reward/collect_archived_sources.py --log source-archive.log --output logbooks/130-loop-rubric-reward
```

The source collector checks chunk completeness and every decoded source SHA256 before writing the base64 carriers. The completed archival pass recovered 81 unique sources from 47 immutable bundles for the original 106 roots. The original failed plan91 bundle's absent script is recorded as an absence; successful jobs must have all requested scripts. The final command inventory also includes the later reload/comparison/archive jobs, whose code was already published at `3d1f740ad6` (4B reload and first archive) or `2f5150606d` (final comparison and successful archive). Their exact commands are captured even though those later research-tree bundles are not inputs to the original-bundle recovery pass.

Regional source recovery receipt: `s3://marin-us-east-02a/marin/users/benfeuer/loop-rubric-judge/source-archive-v1/SOURCES.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fusers%2Fbenfeuer%2Floop-rubric-judge%2Fsource-archive-v1%2FSOURCES.json)). The same prefix contains raw recovered Python source under `sources/<sha256>.py.txt`. Local Git carriers decode to those exact bytes.
