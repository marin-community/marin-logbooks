---
title: "Snowball within-recipe agentic SFT data scaling"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/134"
related_issues: ["https://github.com/marin-community/marin-logbooks/issues/132", "https://github.com/marin-community/marin/issues/11337"]
research_branch: "codex/134-snowball-sft-scaling"
marin_base_revision: "6206e862e0ede76555e5a7d20f20fd8dee98778a"
archive_template_revision: "312264e00464b8bb28f3cea5e3f48b36b4e46f83"
status: active
---

# Snowball within-recipe agentic SFT data scaling

## Question and decision criteria

Does the OT-Agent recipe-conditional log-linear relationship reproduce on the
10/05 Snowball SFT base? Measure each benchmark independently against log10 of
positive trace counts; the zero-trace base is a separate reference. Report slope
in percentage points per decade, R², RMSE and leave-one-size-out prediction RMSE.
Compare with #132's SWE slopes +14.8/+13.0 and TB2 +5.7/+3.2 pp/decade.
A positive slope with a task-bootstrap CI excluding zero, R² at least 0.9,
and leave-one-size-out RMSE at most 5 pp will be called a strong replication on
that benchmark. Report all metrics even if these criteria fail. A noisy or
infrastructure-incomplete curve is inconclusive. This is one training seed;
evaluation CIs do not measure training-seed uncertainty.

## Baseline

The frozen initializer is
`open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.10.05@ac60d9401820953943f5a56e06f36e13c86b12d6`.
[The baseline record](https://github.com/marin-community/marin/issues/11337#issuecomment-6957063020)
pins this exact revision. Historical Micro210 scores are context only; evaluate
the baseline afresh on this campaign's frozen populations and harness.

## Entries

### 2026-12-12 16:46 UTC — Input selection and regional preparation

The [pinned public card](https://huggingface.co/datasets/open-thoughts/OpenThoughts-Agent-SFT-100K/blob/45fb28fcc38d352133cb28a1c8a43a2f14fea97b/README.md)
identifies this release as the final Top-4 scaling-ladder recipe: SWE-Smith,
SuperUser, synthetic Tezos and IssueTasks, GLM-4.7-AWQ teacher, terminus-2,
100,000 traces with at least five model turns. It declares Apache-2.0. This
matches the clean-fit recipe rather than substituting a different Marin source.
No per-source license audit is asserted by the upstream card's declaration.

`prepare.py` stages immutable HF inputs into Reno S3 from an Iris CPU worker,
then constructs 1,000 / 3,162 / 10,000 / 31,623 / 100,000 nested subsets by a
seeded content-hash ranking. It fails on duplicate conversations, schema drift,
or a wrong corpus size. It records conversation identity and output hashes,
source composition and peak RSS without printing trace content. Raw data and
weights stay outside Git and the Mac.

The original [Exp1 SFT YAML](https://github.com/marin-community/marin/blob/9662fdba02896ffb03fd21066c1750b363e78cb6/experiments/post_training/long_loop/specs/sft.yaml)
uses MuonH (not the current OpenThoughts smoke preset's Adam), LR and Adam LR
5e-5, beta1 0.9062, beta2 0.95, epsilon 3.8339433005718795e-15, momentum
0.95, Nesterov, five quintic steps, Muon epsilon 1e-8, no clipping or decay,
linear LR schedule with floor 0.1, zero warmup, global batch 256, context 262144,
capacity factor 1.0, BF16 compute/weights, z-loss 1e-4, special-token multiplier
5.656854249492381, gradient accumulation 8. Its 746 updates used a 4750-step
schedule, including a 475-step decay setting. Backend and schedule translation
remain under inspection; no training settings are frozen yet.

Compute is limited to 128 H100s total at interactive priority. No artificial
job timeouts. The historical 256-H100 topology requires an explicitly recorded
adaptation. Register every root job and expected child allocation with the
coordinator before submission. Compilation and CUDA graphs stay enabled.

Preparation command (after publication and coordinator registration):

```bash
set -a
source /Users/benfeuer/Documents/secrets.env
set +a
uv run iris --cluster=marin job run --job-name sftscale134-prepare-v1 \
  --target-cluster cw-rno2a --priority interactive --cpu 4 --memory 16GB \
  --disk 32GB --enable-extra-resources --extra cpu --no-wait \
  --tracking-category data-processing \
  --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/134 \
  --description 'Stage pinned Snowball and OT-Agent inputs; construct nested subsets' \
  -e PYTHONPATH . -- python logbooks/134-snowball-sft-scaling/prepare.py \
  --root s3://marin-rno2a/marin/experiments/sftscale134/inputs-v1
```

Source revision, job identity and observed results will be appended after launch.

## Final decision

Pending training, matched Harbor evaluation, and the final fit. No scaling
result is claimed from existing OT-Agent or historical Snowball scores.
