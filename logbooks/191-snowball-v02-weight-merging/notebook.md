---
title: "Snowball v0.2 knowledge and Lean task-vector merging"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/191"
related_issues:
  - "https://github.com/marin-community/marin-logbooks/issues/134"
  - "https://github.com/marin-community/marin-logbooks/issues/152"
research_branch: "codex/191-snowball-v02-weight-merging"
marin_base_revision: "f5d4ef06295fd1e6ca5978988a6879c2e4c8a4bf"
archive_template_revision: "23ecd7f3cd45df92a30a56446cfbdc0d654d3467"
status: active
---

# Snowball v0.2 knowledge and Lean task-vector merging

## Question and decision criteria

Test whether a task vector can recover October 5 SFT knowledge or add Lean
theorem proving to Snowball v0.2. Use a fresh serve of the byte-verified v0.2
snapshot as the matched control. A candidate needs a positive paired 95%
lower bound on a target and a nonnegative upper bound on every retention
benchmark. Results are exploratory and pointwise. [Scores and intervals](results.md)

## Checkpoint pins

| Role | Hugging Face repository | Commit |
|---|---|---|
| v0.2 anchor, RLVR global step 40 | open-athena/Marin-Snowball-67B-A2B-v0.2 | `b6bec6aa5681a117ac511ed92538df652684c877` |
| October 5 SFT | open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.10.05 | `ac60d9401820953943f5a56e06f36e13c86b12d6` |
| Arm A packed SFT, step 654 verified mirror | open-athena/Marin-Snowball-67B-A2B-v0.2-SFT | `d8bb05e65575df3270af16e842b883a6ec445ed7` |
| Lean Arm 3 exact start, September 21 SFT | open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21 | `fe666478454e79fe6027a0bab0388d9abd68f51a` |
| Lean Arm 3 endpoint, step 785 | open-athena/Grug-67B-A2B-Lean-Snowball-Arm3-Both-step785 | `32372570d03acc131d9c38e90566f398844225c3` |

The September 21 and October 5 SFTs branch from LCE-Skew8 step 157,000.
October 5 continues through Arm A 654, Doom math and mixed FTPO stage 15,
then long-context RLVR step 40. The September 21 base is also a v0.1
ancestor through Math FTPO 35, full-window FTPO 45, Antidoom RLVR1 step 12,
Campaign 2 DARE-TIES-02, and Smartie 2026.10.15.32 step 14. v0.2 and the
Lean donor start differ at 93.0074% of indexed scalar positions. [Family tree](https://github.com/marin-community/marin/blob/f5d4ef06295/infra/marina/apps/snowball_family_tree/graph-data.json) [Regional checkpoints and audits](artifacts.md)

## Experiments and findings

- **October 5 knowledge.** Add 0.15 or 0.30 of the October 5 rewind. Subtract
  0.25 or 0.50 of the Arm A training delta. Compare DARE-linear, two-delta
  DARE-TIES, routed experts at 1.0 and 1.5, the three adaptive settings, and
  serial DARE-TIES followed by ISO. No candidate cleared the decision rule.
  The 0.50 inverse Arm A merge improved DS-1000 by 12.00 percentage points
  [5.00, 19.00]. The 0.30 rewind and 0.25 inverse Arm A improved it by 8.00
  [1.50, 14.50] and 8.50 [1.50, 15.00] points. These were gains on a
  regression benchmark, with no resolved knowledge improvement.
- **Routing and sparsity.** Hold 78 attention gate and GatedNorm tensors at
  the v0.2 weights. Choose 24 experts per layer from prefill routing on
  200 held-out GenomeQA and 200 GPQA-style science prompts, excluding scored
  items. The routing audit lists exact source rows, prompt hashes, and counts.
  For Lean, use pinned Goedel training prefixes and exclude the known eval
  overlap. Two-delta DARE-TIES avoids the single-survivor coefficient
  cancellation. The audit records realized per-block scales. The aggressive
  routed and adaptive variants raised GenomeQA and reduced GPQA-Diamond and
  both agent benchmark scores.
- **Historical adaptive and serial recipes.** Reuse the published Campaign 4
  top-28-per-task row support at multipliers 0.50, 0.625, and 1.0. Serial uses
  the Campaign 3 DARE-TIES stage, 0.50 ISO mode keep, and 9.5% support cap.
  The recipient-relative donor is FP32 for adaptive merges and BF16 for serial.
  See [the adaptive recipe](https://github.com/marin-community/marin/issues/9975#issuecomment-6181857767)
  and [the serial recipe](https://github.com/marin-community/marin/issues/9975#issuecomment-6126469879).
- **Lean transfer.** Add the Arm 3 endpoint minus its exact start at 0.25,
  0.50 or 1.0. Compare DARE-TIES, top-24 routing at 1.0, adaptive settings,
  and serial ISO. One-reply miniF2F gains include Adaptive-08 at +7.07
  points [4.87, 9.27], Adaptive-125 at +6.97 [4.87, 9.02], and Routed at
  +3.02 [1.08, 5.07]. Adaptive-08 reduced DS-1000 by 9.50 points
  (paired difference −9.50 [−16.00, −3.00]). Dense scale 1.0 reduced GenomeQA and
  GPQA-Diamond. The Lean decision also requires the compiler suites.

## Step 0 archive reanalysis

The separate paired December reanalysis recomputed GenomeQA with the current
reducer and compared the published parent runs. October 5 exceeded v0.2 by
7.72 points [5.85, 9.58], with paired z = 8.1. Its GPQA-Diamond lead was
5.05 points [1.12, 8.98], z = 2.5. The GPQA-D difference was nominal under
the 92-comparison screen and comparable to repeat-run variation. Length stops
on GenomeQA reached 35.5% for v0.2 and 76.6% for Arm A, versus 0.75% for
October 5. These are associations from the parent runs. A targeted
post-training check can test whether reducing length-limit failures improves
GenomeQA while preserving the other scores. [Step 0 analysis code](step0_paired.py)

## Reproduce

The archive carries the merge and reporting code from Marin contribution
`afeed9f83c6929ca6a881b9be37ffcfa0f111b7b`. The December retry harness was
pinned to `165c7a9bb2543ee44193a804d4f2098d5341f187`. The two Lean modes
use the #152 harness at `04b4b3951d46d456e0d53ce276b7954e9266efc4`, with
mini-swe-agent `2026.12.20.1` for compiler episodes. Initial jobs used batch
on cw-rno2a. Exact run IDs, result archives, calibration manifests, and
checkpoint locations are recorded in [the manifest](artifacts.md). The retired
Arm A S3 export is historical. Stage the pinned verified mirror for replay.

Use a fresh copy and fresh prefixes for any write-producing replay. The
following replaces the two campaign namespace literals in the copied Python
entry points. Use a fresh slug and save the original branch for reading the
published archives.

```bash
replay_slug=snowball-v02-merge-replay-01
log_dir=logbooks/191-snowball-v02-weight-merging
module=experiments.weight_merging.snowball_v02
export replay_slug

python3 - <<'PY'
import os
from pathlib import Path
slug = os.environ["replay_slug"]
for source in Path("experiments/weight_merging/snowball_v02").glob("*.py"):
    text = source.read_text()
    source.write_text(text.replace("snowball-v02-merge-20261226", slug).replace("v02-merge-20261226", slug))
PY

submit() {
  uv run iris --cluster=marin job run --no-wait --target-cluster=cw-rno2a \
    --enable-extra-resources --priority batch "$@"
}
# Set this to the replay-specific regional checkpoint root corresponding
# to the literal ROOT in the edited merge.py.
replay_checkpoint_root=$(sed -n 's/^ROOT = "\(.*\)"/\1/p' experiments/weight_merging/snowball_v02/merge.py)

submit --cpu 8 --memory 64GB --disk 32GB --extra cpu \
  -- python "$log_dir/stage_inputs.py" "$replay_checkpoint_root"
submit --cpu 4 --memory 16GB --disk 32GB --extra cpu \
  -- python -m "$module.verify_anchor"
submit --cpu 4 --memory 16GB --disk 32GB --extra cpu \
  --secret-ref secret/tasks/users/me/evals -- python -m "$module.calibrate"
submit --cpu 4 --memory 12GB --disk 20GB --extra cpu \
  --secret-ref secret/tasks/users/me/evals -- python -m "$module.lean_calibrate"
submit --cpu 16 --memory 128GB --disk 40GB --extra cpu \
  -- python -m "$module.lean_merge" divergence

for variant in m1-a m1-b m1-c m1-d m1-e m1-f m1-g m1-ties; do
  submit --cpu 16 --memory 128GB --disk 32GB --extra cpu \
    -- python -m "$module.merge" "$variant" --threads 16
done
for variant in lean-025 lean-050 lean-100 lean-ties lean-routed; do
  submit --cpu 16 --memory 128GB --disk 40GB --extra cpu \
    -- python -m "$module.lean_merge" "$variant"
done
for track in m1 lean; do
  for family in adaptive-100 adaptive-125 adaptive-08; do
    submit --cpu 16 --memory 128GB --disk 40GB --extra cpu \
      -- python -m "$module.followup" "$track" "$family"
  done
  submit --cpu 16 --memory 128GB --disk 40GB --gpu H100x1 --extra gpu \
    -- python -m "$module.followup" "$track" serial-iso
done

eval_revision=$(git rev-parse HEAD)
for variant in control m1-a m1-b m1-c m1-d m1-e m1-f m1-g m1-ties \
  m1-adaptive-100 m1-adaptive-125 m1-adaptive-08 m1-serial-iso \
  lean-025 lean-050 lean-100 lean-ties lean-routed lean-adaptive-100 \
  lean-adaptive-125 lean-adaptive-08 lean-serial-iso; do
  submit --cpu 2 --memory 8GB --disk 20GB --extra cpu \
    --secret-ref secret/tasks/users/me/evals \
    -- python -m "$module.evaluate" "$variant" --commit "$eval_revision"
done
```

Prepare clean detached compiler and one-reply checkouts at the same pinned
harness commit. Copy the retargeted `lean_protocol.py` into each. Apply the
Daytona overlay only to the one-reply checkout. Compiler evaluation uses the
original 262K settings with concurrency 24 per suite. One-reply uses the
Lean v4.34.1 image and a 10 GiB Daytona disk with concurrency 8.

```bash
replay_tree=$(pwd)
lean_revision=04b4b3951d46d456e0d53ce276b7954e9266efc4
for mode in compiler one-reply; do
  checkout="../snowball-lean-replay-$mode"
  git worktree add --detach "$checkout" "$lean_revision"
  mkdir -p "$checkout/experiments/weight_merging/snowball_v02"
  cp experiments/weight_merging/snowball_v02/lean_protocol.py \
    "$checkout/experiments/weight_merging/snowball_v02/"
  if test "$mode" = one-reply; then
    git -C "$checkout" apply --unidiff-zero \
      "$replay_tree/experiments/weight_merging/snowball_v02/lean_one_reply_daytona.patch"
  fi
  (
    cd "$checkout"
    for variant in control lean-025 lean-050 lean-100 lean-ties lean-routed \
      lean-adaptive-100 lean-adaptive-125 lean-adaptive-08 lean-serial-iso; do
      submit --cpu 2 --memory 8GB --disk 20GB \
        --secret-ref secret/tasks/users/me/evals \
        --include experiments/weight_merging/snowball_v02/lean_protocol.py \
        -- python -m "$module.lean_protocol" "$variant" "$mode"
    done
  )
done

submit --cpu 4 --memory 32GB --disk 32GB --extra cpu \
  -- python -m "$module.report" --wait
submit --cpu 2 --memory 32GB --disk 20GB --extra cpu \
  -- python -m "$module.followup_report"
```

Resume an interrupted family from its original manifest and run ID by passing
`--resume-families` with the exact family labels and submitting at interactive
priority. For historical December resumes, apply
[the exact orchestration overlay](december-resume.patch) with `git apply --unidiff-zero` to the pinned
December checkout and pass its full commit SHA as `--commit`. Resume the
Lean harness from its pinned checkout and matching overlay. It checks that
the protocol revision, archive prefix, and run IDs match before continuing.
Keep compilation and CUDA graphs enabled. The regional report pairs trials
by dataset, source row, and repeat and resamples by item cluster.

To repeat the Step 0 analysis, run `step0_paired.py` in the region holding
the selected archives. Set `regional_records_prefix` to the applicable
Step 0 prefix in [the artifact manifest](artifacts.md).

```bash
uv run iris --cluster=marin job run --no-wait --target-cluster=cw-us-east-02a \
  --enable-extra-resources --priority batch --cpu 8 --memory 32GB --extra cpu \
  -- python -c 'import runpy, sys; from rigging.filesystem.s3_compat import configure_coreweave_s3; configure_coreweave_s3(); main = runpy.run_path(sys.argv[1])["main"]; main.__globals__["ROOTS"] = (sys.argv[2],); main()' \
  "$log_dir/step0_paired.py" "$regional_records_prefix"
```

## Decision after the four-family screen

Retain the control for the December knowledge benchmarks. Keep the
DS-1000 gains as a hypothesis for a separately confirmed objective.
The compiler results are needed for the overall Lean recommendation.
The companion [Marin contribution](https://github.com/marin-community/marin/pull/13925)
remains a draft.

## Full December follow-up for M1-d

M1-d's DS-1000 gain motivated an assessment across all 23 December card families. Use the card's standard harness at `f9f27e6461a3efd7fff090ec690c49a7529d4046` for 15 families and its Together DeepSeek-V4.1-Flash-1017 harness at `dce69fcc80d8dff3dcff7f3fe4dd89555eee893a` for the eight judged families. The runner takes the historical serving config directly from each checkout and uses the tokenizer from the pinned v0.2 release. The historical card tokenizer repository returned an authorization error. The four original M1-d runs were excluded by the frozen verifier's clean-checkout rule, so the follow-up runs all 23 families.

In each detached card checkout, copy [the launcher](m1d_full_december.py) to
`experiments/post_training/m1d_full_december.py`. Use the applicable policy and
family list below.

```bash
policy=marin-2026-12-10
families=arc-agi-2,ds-1000,genomeqa,gpqa-diamond,ifbench,livecodebench,longbench-v2,mrcr,ot-tblite,pdbthink,supergpqa-2500,swebench-multilingual,swebench-pro-hard,swebench-science,tb2
# At dce69fcc80d8, use these instead:
# policy=marin-2026-12-10-together
# families=facts-grounding-v2,frontierscience-olympiad,frontierscience-research,imo-answerbench,imo-proofbench,multichallenge,physics-verified,simpleqa-verified
uv run iris --cluster=marin job run --target-cluster=cw-rno2a \
  --priority interactive --no-wait --enable-extra-resources --cpu 2 --memory 8GB --disk 20GB --extra cpu \
  --secret-ref secret/tasks/users/me/evals --tracking-category evaluation \
  --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/191 \
  --include experiments/post_training/m1d_full_december.py -- \
  python -m experiments.post_training.m1d_full_december "$policy" "$(git rev-parse HEAD)" "$families"
```

An audit run with `--status` prints the frozen verifier's decisions. After a
failed group, pass its exact invalid family names to the same launcher at the
same pin. It keeps compliant runs and opens a new attempt for invalid runs.
The [card run manifest](december-card-runs.json) pins the comparison records.
Export per-trial primary scores with [the paired analysis](m1d_paired.py) in
the region holding each run. The comparison reads only the two compact score
exports. It pairs matching trials, resamples by item, handles best-of trials
before resampling, and averages the paired draws across benchmarks for the
macro interval.

The [checkpoint retention table](https://github.com/marin-community/marin-logbooks/issues/191#issuecomment-8148876590)
records the four-family classifications. The [retirement script](retire_knowledge_checkpoints.py)
requires that published classification and a regional object inventory, and
checks each exact prefix after deletion.

## December 29 full-policy result

The frozen verifier accepted all 23 M1-d records. The equally weighted paired
mean change was +2.67 pp (95% CI +1.60 to +3.75), with five wins, zero losses,
and 18 ties at pointwise 95% intervals. GPQA-Diamond improved, while the
GenomeQA interval included zero. DS-1000 moved from a +12.00 pp lead in the
screen to −1.00 pp on the frozen comparison. The full suite supports keeping
M1-d for release review. [Paired results](results.md#m1-d-full-december-comparison)

SuperGPQA resumed from its original run ID. The original SWE-Bench Science
evaluator recovered its remaining trials through the harness retry rounds.
GenomeQA finished on its original evaluator. The
comparison uses the exact [M1-d run manifest](december-m1d-runs.json) and
[card run manifest](december-card-runs.json).

## December 29 ProofNet screening and throughput pilot

The ProofNet screen keeps arms whose paired 95% interval is strictly above zero
on one-reply or compiler miniF2F. TIES and Serial ISO showed no significant gain
on either protocol. The standalone retries were cancelled using the control's
1,686 available compiler grades. After the control sealed all 1,952 grades,
`seal_proofnet_screen.py` recorded the full paired intervals and preserved the
provisional comparison. Run it in a Reno CPU job from the archived checkout.

```bash
uv run python logbooks/191-snowball-v02-weight-merging/seal_proofnet_screen.py
```

[Screening results](results.md#proofnet-screening-on-december-29)

### Replay the stopped ProofNet analysis

The user stopped the ProofNet graders on December 29 to free the GPUs. The
primary Lean results are the sealed compiler and one-reply miniF2F evaluations.
The partial ProofNet report compares the available terminal grades and keeps the
matching item and repeat IDs together in the paired bootstrap. The first run
pins the FineStore commit for each archive. Subsequent runs use those commits.
Run the analysis in a Reno CPU job from the archived checkout.

```bash
uv run python logbooks/191-snowball-v02-weight-merging/partial_proofnet.py
```

[Partial ProofNet table](results.md#partial-proofnet-screen) and
[final issue update](https://github.com/marin-community/marin-logbooks/issues/191#issuecomment-8198642663).

The Lean 1.00 throughput pilot uses the same compiler protocol checkout and
ordinary resume command, with `--resume-families proofnet-verified-compiler-avg8
--proofnet-concurrency 48 --inference-instances 2`. The launcher checks that
the generated manifest equals the original before acquiring the evaluation
lease. Inference replicas use the same serving configuration and weights.
The comparison starts from 39 grades per hour on the original H100×8 replica.

### Replay the concurrency tuning

Apply [the broker admission patch](proofnet-broker-admission.patch) in the
pinned compiler worktree and copy the archived `lean_protocol.py` into its
experiment directory. The patch raises candidate broker admission
and pending-request capacity when the trial concurrency requires it. It
also lets the evaluator use already-running regional replicas.
The evaluator, seed, model, sampling parameters, and vLLM engine are pinned
by the original protocol.

Use the compiler resume command with `--proofnet-concurrency 128` or
`--proofnet-concurrency 256` and `--inference-instances 2`. Include
`lib/marin/src/marin/evaluation/runner.py` and the experiment's
`lean_protocol.py` in the Iris workspace bundle. Add
`--wait-for-predecessor <previous-root-name>` to stage the CPU launcher.
It compares the run manifest to the original, then waits for the prior
root to finish before allocating inference replicas. The unchanged run ID
lets the evaluator reuse every finished trial in the existing archive.

### Replay the 08a Lean 0.25 pilot

Use the same pinned compiler checkout and runner patch. Copy
`lean_regional_serving.py` beside `lean_protocol.py` before bundling the
regional serving and evaluator jobs. Stage the weights in an 08a CPU job
at batch priority. The serving roots wait for the verified manifest.

```bash
weights=s3://marin-us-east-08a/tmp/ttl=14d/checkpoints-temp/marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226/lean-025
source=s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226/lean-025
fsutil verified-copy "$source" "$weights" --workers 8
python -m experiments.weight_merging.snowball_v02.lean_regional_serving lean-025 "$weights" \
  --wait-for-stage-root sv02m-lean025-stage-08a-i1
```

Launch the serving command twice as separate batch-priority roots on
`cw-us-east-08a`. Each root uses two GB200×4 tasks, with TP1, DP8, and
expert parallelism. Collect the two endpoint names from the readiness
markers. The public Iris route requested a Cloudflare sign-in from the
Reno evaluator. Launch the grader in 08a and use the servers' local Iris
endpoints.

```bash
run=sv02m-lean-025-compiler-proofnet-verified-compiler-avg8-72d9a2ed47d954c4b7fe8712a0370d6d
original=s3://marin-rno2a/marin/experiments/snowball-v02-merge-20261226/lean-evals
replica=s3://marin-us-east-08a/tmp/ttl=14d/eval-replay/snowball-v02-merge-20261226/lean-evals
fsutil verified-copy "$original/$run/results" "$replica/$run/results" --workers 48
fsutil cp "$original/launch/lean-025-compiler.json" "$replica/launch/lean-025-compiler.json"
python localize_regional_archive.py "$replica/$run/results"
python -m experiments.weight_merging.snowball_v02.lean_protocol lean-025 compiler \
  --resume-families proofnet-verified-compiler-avg8 --proofnet-concurrency 128 \
  --regional-candidates "$endpoint_0" "$endpoint_1" \
  --wait-for-archive-root sv02m-lean025-archive-08a-i2
```

Run the archive copy in an 08a CPU job. The evaluator verifies the copy
manifest and original run ID before using the replicated archive. The
[localization script](localize_regional_archive.py) checks every relocated
current shard against the verified copy and publishes a FineStore snapshot
whose paths point to 08a. The original archive and shard contents are
preserved. Submit
the evaluator with `-e MARIN_PREFIX s3://marin-us-east-08a/marin` to resolve
the original ProofNet corpus path and conversion manifest. It uses the regular
evaluation secret and distributes requests between the two 08a replicas.
The run ID, finished trials, scoring policy, seed, and vLLM settings follow
the original protocol.

### Replay the 02a H100 fallback

The 08a inference roots reached readiness. The frozen local Lean grader
requires amd64 OCI support, and its 08a pod attempts could not satisfy that
requirement. The 02a fallback uses the same H100×8 replica layout as Reno.
Run the 02a copy commands in a batch-priority CPU task.

```bash
original=s3://marin-rno2a/marin/experiments/snowball-v02-merge-20261226/lean-evals
replica=s3://marin-us-east-02a/tmp/ttl=14d/eval-replay/snowball-v02-merge-20261226/lean-evals
prefix=s3://marin-us-east-02a/tmp/ttl=14d/eval-corpus-replay/snowball-v02-merge-20261226/marin
corpus_suffix=data/eval/lean-proofnet-verified-eval-compiler-4862acffe5cc1731/2026.11.28
run=sv02m-lean-025-compiler-proofnet-verified-compiler-avg8-72d9a2ed47d954c4b7fe8712a0370d6d
source=s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226/lean-025
weights=s3://marin-us-east-02a/tmp/ttl=14d/checkpoints-temp/marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226/lean-025
fsutil verified-copy "s3://marin-us-east-08a/marin/$corpus_suffix" "$prefix/$corpus_suffix" --workers 16
fsutil verified-copy "$original/$run/results" "$replica/$run/results" --workers 48
fsutil cp "$original/launch/lean-025-compiler.json" "$replica/launch/lean-025-compiler.json"
fsutil verified-copy "$source" "$weights" --workers 8
python localize_regional_archive.py "$replica/$run/results" --corpus-copy "$prefix/$corpus_suffix"
```

Launch two copies of `lean_regional_serving lean-025 "$weights" --cluster cw-us-east-02a`
at batch priority. Pass `--regional-cluster cw-us-east-02a`, both local
endpoints, and the 02a archive-copy root to the 128-slot evaluator. Set
`MARIN_PREFIX` to the corpus-copy prefix above. The localization script
checks the relocated corpus's full manifest and protocol against the saved
run before updating the copied descriptor's corpus address.
