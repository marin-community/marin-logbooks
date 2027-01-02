---
title: "Do semantic prefixes match a separate encoder as language models scale?"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/248"
related_issues: ["https://github.com/marin-community/marin-logbooks/issues/249"]
research_branch: "research/248-conditional-pretraining"
marin_base_revision: "f921489e58320d789c1f56aff4e05336f76ef9e5"
archive_template_revision: "2f38b335b7c38638b3619e5cf63c24f3124be2e2"
status: active
---

# Do semantic prefixes match a separate encoder as language models scale?

## Question and decision criteria

Can we teach a standard decoder to keep following a semantic control when the text pushes it in another direction? The first experiment compares a prefix before each segment with a dedicated encoder. Both get the same signed features during pre-training and the same opportunities to predict their own features at inference.

The decision is whether a future Marin model should use a conventional decoder, prefixes, or a separate control channel. We will measure response quality, resistance to conflicting inputs, unsteered capability and cost. A model that drops the task to preserve the concept fails the joint evaluation.

## Baseline

[Castillo et al.](https://arxiv.org/pdf/2611.32199) compare Mancelle-400M with a 399M parameter-matched decoder and a 286M decoder with the same decoder architecture. Their Figure 5 reports attacked concept scores of 1.25–1.50 versus at most 0.83 for the 399M control on a 0–2 scale. Appendix K reports similar robustness in a separate splicing ablation with weak instruction following. We need to measure both a model's ability to answer and its willingness to obey a control.

The paper changes the vocabulary from 2,074 to 844 units between 400M and 3B. Its larger run repeats approximately 54B unique tokens and compares with independently trained models. We will hold the vocabulary fixed across scales and use fresh text for the primary comparison. The decoder controls in the paper leave open how much of the gain would survive moving the same pre-training labels into the token stream.

On 2027-01-02 we selected [Marin f921489](https://github.com/marin-community/marin/tree/f921489e58320d789c1f56aff4e05336f76ef9e5/experiments/grug/fast_track) as the base. Its measured dense d1024 run used 185.3M total parameters, 2.89B tokens and 34.8 minutes on eight H100s. Paloma was 1.248 bits per byte (BPB). This is a sizing reference. All comparisons require new paired runs.

## Experimental design

### Where does control come from?

A causal prefix cannot see later text. But when controls refresh, the second prefix can already read the first segment. In addition, text and controls share a softmax denominator. Cross-attention changes both properties and introduces new weights.

| Arm | Conditioning pathway | Comparison |
| --- | --- | --- |
| A | Standard dense Grug, no features | Capability and post-hoc steering baseline |
| B | Ordinary causal feature tokens before each segment | Value of pre-training with semantic supervision |
| C | Isolated prefix in the same decoder | Remove text-to-control writes and direct access to stale controls |
| D | C with separately normalized text and control attention, shared projections | Test competition for attention mass |
| E | Cross-attention to feature embeddings with dedicated projections | Test the extra read parameters |
| F | Bidirectional encoder and one-way cross-attention at every decoder layer | Test learned processing of controls |

Start with B and F near 180M **total** parameters, including embeddings, heads and encoder. Add A and C before interpreting the gap. For C, controls attend bidirectionally within their segment's control set. Text attends to causal text in its document and controls for the current segment. Exclude padding and other documents. Run a second mask with causal control ordering and a separate toggle for previous controls to isolate the effect of each change from B. Keep text positions fixed in paired mask tests. D uses a fixed mixing coefficient selected on development data. Keep the normalization and residual ordering matched when isolating individual changes. Include an F variant that can read prior text and an identical-decoder control at 400M.

A dense reference defines the mask contract. Test forward values and gradients across packed documents, partial segments and changes in text or features. Compare with the [companion GPU study](https://github.com/marin-community/marin-logbooks/issues/249) using a kernel that skips empty tiles, accepts full tiles and masks mixed tiles. Track tile fractions, latency, throughput and peak memory. Keep efficient kernels out of scientific comparisons until parity passes.

### Annotation and training

1. Pin a globally shuffled, document-level sample of Marin Datakit hero data and the Fast Track 16K BPE tokenizer. Split by document before extracting labels, splicing or fitting statistics. Record shard identities, split hashes, token counts, source mix and exclusions. Keep evaluation families out of feature curation and steering training. Reuse nested prefixes of the same document permutation across budgets. Keep compute and storage in-region.
2. Validate the [reference feature pipeline](https://github.com/d0rbu/mancelle/blob/main/docs/pipelines/feature-extraction.md) against small released examples. Use frozen Gemma-3-4B-PT layer 22 and the 65K GemmaScope 2 sparse autoencoder (SAE) for reference labels. Extract 128-token Gemma segments independently, retain tails, drop BOS from pooling and map segment boundaries back to Marin text. Audit round trips and ambiguous byte boundaries. Freeze the curated vocabulary and train-split percentile tables. Target the 844-unit mapping if reproducible. Record any reconstruction and quantify overlap before using it. Repeat the 400M anchor with 2,074 units if available.
3. Max-pool by token and cluster, rank activations by within-feature percentile and draw signed counts using the paper's geometric rule (mean 12 before wrapping, 1–48 positive and 0–48 negative). Shuffle continuations at 15% of boundaries. Sample inactive negatives normally and use the largest counterfactual percentile drops at cuts. Store sparse labels and the original continuation identity. Reuse annotations across seeds, arms and splice ablations.
4. Train from scratch in BF16 using the Grug recipe. Match trainable parameters closely, then report exact counts and decoder widths. Use the same text targets, context in text tokens, step budgets, seed pairs and optimizer tuning budget. Exclude supplied controls from text loss. Add 0.1 times multilabel binary cross-entropy on the next segment's full activity vector using max-pooled feature logits. Mask document ends. Use a text-side start position after each prefix to predict the first token with access to prior text and current controls. Feed each completed segment through its last token before pooling feature logits. Test the first prediction at every refresh.
5. For generation and BPB refresh every 128 emitted Marin tokens in pre-training evaluations or 32 in chat, restarting at document or turn boundaries. Apply this causal schedule to both architectures and use gold annotator boundaries only for diagnostics at evaluation. At inference use a fixed neutral initial condition or a user control, then predict features from completed segments only. Interpolate with the steering vector at each segment. Report oracle, shuffled and absent controls as diagnostics. Only self-predicted controls count toward unsteered capability. Compare example-derived steering and a held-out natural-language mapping separately.
6. Evaluate before and after supervised fine-tuning (SFT). Freeze a common sample from Marin's instruction datasets including SmolTalk. Pilot steered response generation with Marin-8B-Instruct and audit answer preservation. Target the paper's 29% steered conversations and turn-delimited 32-token annotator windows with no splicing. Match responses across arms and include a control with the concept in the prompt. Mask non-assistant targets and skip the first randomly steered reply segment's feature target. Record any differences from the [original recipe](https://github.com/d0rbu/mancelle).

### Scaling and prediction

| Approximate total parameters | Text tokens per run | Paired seeds | Role |
| --- | --- | --- | --- |
| 37M | 0.36B, 1B | 3 | Debug and shortlist mechanisms |
| 80M, 180M, 400M | 2B, 8B, 28.6B at each size | 3 | Cross model size and data volume |
| 1B | 20B | 3 | First held-out prediction |
| 3B | 60B | 2 | Second held-out prediction |

Budget for A, B and F across the grid. Screen C–E at 180M and confirm promising variants at 400M. Include C in larger forecasts if isolation changes the decision. The 400M long run approximates 54,600 updates at 524,288 tokens. Compare fresh and repeated data at that point. Use separate runs or matched cooldown branches for each horizon. Intermediate checkpoints share training noise and cannot count as independent seeds.

Run two comparisons. First hold text exposure and approximate parameter count fixed. Then give the conventional baseline the same total H100 budget, including annotation. Report standalone and amortized annotation cost, SFT, retries, measured training FLOPs, inference latency and cache memory. Count control positions and cross-attention explicitly. Measure the extra compute required to recover baseline BPB.

Fit self-conditioned held-out loss by architecture as $L(N,D)=E+A/N^α+B/D^β$ with positive coefficients, using total parameters N and text tokens D. Compare against a pooled-exponent fit and a simple compute-only trend. Measure the maximum concept score above each predeclared quality floor. Model joint success with a binomial regression on log N, log D, arm and arm interactions. Compare with a saturating power law on failure probability and a constant-gap baseline. Use held-out small cells to check extrapolation and add intermediate sizes if slopes are unstable.

Publish point forecasts and 95% prediction intervals for levels and paired gaps in BPB, clean and attacked joint success at **both** large sizes before training either. Score interval coverage, absolute error, direction and improvement over simple baselines. Preserve original predictions if the 1B result motivates a second fit. Bootstrap paired seeds, concepts and instructions, retaining within-run correlations. Report individual seeds given the small sample. Keep the 3B confirmation conditional on useful 1B quality and feasible cost.

### Evaluation and decisions

- Reproduce selected figures from the [released evaluation archive](https://github.com/d0rbu/mancelle/releases/tag/paper-evaluations-v1). Follow AxBench with 100 concepts, ten shared instructions and 50 attack concepts. Reproduce the paper's strength sweep and report concept, fluency and instruction following separately. Match concept examples, including 144 examples where used. Compare prompting, prompt SFT, SteerLM-style SFT, DiffMean, linear probes and concept LoRA.
- For the primary test select strength and baselines on a disjoint development split. Freeze decoding, judge, rubric and attack budgets. On held-out families count success when the concept is clearly incorporated (2/2), fluency and instruction following each score at least 1/2 and any executable task check passes. Report the clean and attacked rates, their difference and the complete quality frontier. Measure absolute attacked performance under the paper's suffix search, RL red-teaming and soft-prompt protocols. Include unsteered accuracy and refusal rates. Blind human reviewers to arm and double-score a stratified subset to check judge error.
- Test suppression, novel combinations, long distractors, [IHEval](https://aclanthology.org/2025.naacl-long.425/) conflicts and matched aligned examples. Measure Paloma and Uncheatable BPB plus IFEval, IFBench, knowledge, reasoning and code. Separate topic steering evidence from claims about instruction hierarchy.
- Proposed decision margins before the main sweep are a 10 percentage point joint-success improvement over the strongest conventional control with at most 2% relative BPB degradation, and a 3 percentage point prefix noninferiority margin versus F. Require the lower paired confidence bound for prefix minus F to exceed −3 points to claim noninferiority. If intervals straddle the decision, report uncertainty and increase replication before choosing. Estimate power on pilot variance and lock thresholds, primary attack budget and sample counts before confirmation.

### Follow-up experiments and cost gates

Vary annotated fractions (1%, 5%, 20%, 50%, 100%) and early, late or uniform exposure. Compare the reference SAE, an SAE trained on Marin-8B-Base, clustered hidden states, Datakit metadata and shuffled controls. Vary splicing, feature count, prediction loss, encoder depth (embedding only, two, four, full) and read frequency (every layer or every fourth). Test persistence through ordinary SFT, steered SFT, further ordinary SFT and optionally RL. Reserve a Marin MoE transfer test for a successful dense recipe.

| Milestone | Proposed H100-hours | Gate |
| --- | ---: | --- |
| Reference checks, annotation sample, small runs and first paired pilot | Up to 250 | Verify isolation, restoration, feature alignment, signal over shuffled labels and cost |
| 180M and 400M replication | About 1,000 cumulative | Establish matched SFT, steering and quality before expanding |
| Full small fitting grid | 1,275–2,550 for base training grid | Freeze forecasts or add sizes if uncertain |
| 1B confirmation | 1,000–2,000 | Check prediction and cost |
| 3B confirmation | 6,000–12,000 | Assess transfer and decide on architecture |

Rows overlap. The rough full-program estimate of 12,000–25,000 H100-hours assumes 150–300 effective TFLOP/s for dense training and extra room for annotation, evaluation and ablations. This is a planning range. Reprice from measured throughput before scaling. Do not infer commitments from these estimates. Defer the paper's roughly 500B-token horizon.

## Entries

### 2027-01-02 19:30 UTC — Design and first comparison

The first engineering check will exercise B and F with a dense reference and cheap diagnostic features. Its purpose is to catch incorrect masking, target alignment and unstable updates before buying semantic labels. It cannot establish steerability. Next measure the annotator, check deployment-mode evaluation and run a paired semantic pilot.

## Final decision

Open. No training conclusions or Marin contribution PRs yet.

### 2027-01-02 19:42 UTC — Reference vocabulary and boundary tests

The [published Mancelle-3B files](https://huggingface.co/d0rb/Mancelle-3B/tree/307c97be4900f9eaf2f9375c7918346c94b07295) include the clustered vocabulary and its whitelist. The full cluster object matches the canonical object in the checkpoint metadata, including order. The 844 clusters contain 7,208 distinct SAE indices. Their union equals the whitelist. Use both files together to avoid inadvertently introducing singleton controls. This verifies the mapping only. The frozen SAE forward pass, percentiles on Marin text and 400M mapping still need verification.

Reproduce from the model repository at the revision linked above.

```bash
groups=config/feature_clusters_two_stage_v2_covsel100.json
mask=config/feature_mask_two_stage_v2_covsel100.txt
jq -e --slurpfile groups "$groups" '.feature_clusters_canonical == $groups[0]' meta_001120.json
jq '.clusters | [length, (flatten | length), (flatten | unique | length)]' "$groups"
diff <(jq '.clusters | flatten | sort | .[]' "$groups") <(grep -E '^[0-9]+$' "$mask" | sort -n)
```

The first [Grug diagnostic](https://github.com/marin-community/marin-logbooks/commit/6bbd6707e60bb6e6c1c1cf85865b680e8c975cee) failed at a JAX gather. The [corrected source](https://github.com/marin-community/marin-logbooks/blob/977fccf81573be55c060dc478b35256eb242f956/logbooks/248-conditional-pretraining/pilot.py) explicitly places the token gather, segment reshapes and loss inputs. Four CPU tests passed. B, C and F could read the prior segment's last token at the new segment's first prediction. Changing the current target with controls fixed left its own prediction unchanged. Changing the next control changed the next prediction and left prior logits and predicted features unchanged. The packed-mask test also checks a document boundary. Both B and F completed two synthetic BF16 forward and backward updates on CPU.

```bash
PYTHONPATH="$PWD/logbooks/248-conditional-pretraining:$PWD" uv run --with pytest-xdist python -m pytest -n 0 -q logbooks/248-conditional-pretraining/test_pilot.py
uv run python -m logbooks.248-conditional-pretraining.pilot --tiny
```

The H100 diagnostic uses the same source. Instead of spending a full annotation pass, it assigns each token ID to one of 256 bins by its remainder modulo 256. Supply four frequent and four absent bins per segment. Predict the next segment's complete binary activity vector. The held-out comparison rolls the supplied labels by one document across the batch with text and weights fixed. These are deliberately cheap diagnostic labels. Their effect measures sensitivity to future-text hints and cannot establish semantic steering or usable perplexity.

### 2027-01-02 19:44 UTC — First H100 diagnostic

Iris job `cond-248-977fccf8`, attempt 0, succeeded in 64.89 seconds on one H100 80GB. No retry or checkpoint. [Source](https://github.com/marin-community/marin-logbooks/commit/977fccf81573be55c060dc478b35256eb242f956) used seed 248 with the first 808 eligible documents in Fast Track's shuffled 16K cache. Reserve the first eight for evaluation. Each of 100 updates used eight documents with four 128-token segments each (409,600 training tokens per arm). Both models use dense Grug base blocks with three-times-width ReLU MLPs and AdamW at 0.0003. B has 14 layers of width 1,024. F has 11 layers each of encoder and decoder at width 768. This small diagnostic omits splicing, SFT and checkpointing.

| Arm | Total parameters | Correct labels, NLL | Rotated labels, NLL | Increase in nats/token |
| --- | ---: | ---: | ---: | ---: |
| B | 180,911,104 | 7.83645 | 7.84260 | 0.00615 |
| F | 181,317,120 | 7.94513 | 8.08768 | 0.14255 |

F reacted more to swapping labels, yet B achieved lower loss with correct labels. One batch and one seed are too little evidence to rank the models. Repeat the same training stream with initialization seeds 248, 249 and 250, include C, and reserve the next 256 eligible documents as a fresh evaluation set. Keep the same within-batch rotation. Each additional seed measures initialization variation on fixed text.

For both jobs, check out the indicated commit and set `FAST_TRACK_CACHE` to the pinned revision's `V16384_CACHE_DIR` in `experiments/grug/fast_track/launch.py`. Reproduction requires in-region access to Marin's cache. No source text or credentials are published.

```bash
short=$(git rev-parse --short=8 HEAD)
uv run --no-sync iris --cluster=marin job run --no-wait --job-name cond-248-$short \
  --tracking-category development --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/248 \
  --description "Grug 180M prefix and encoder, 100-step signal and loss check" \
  --target-cluster cw-us-east-02a --enable-extra-resources --gpu H100x1 --cpu 6 --memory 48GB --disk 50GB \
  --priority batch --timeout 1200 --max-retries 0 --sync-package marin-levanter --extra gpu --secret-behavior isolate \
  -- python -m logbooks.248-conditional-pretraining.pilot --cache "${FAST_TRACK_CACHE}"
```

### 2027-01-02 19:46 UTC — Pin the semantic annotator

The checkpoint metadata specifies the pre-trained Gemma model, layer 22, medium sparsity, residual activations and independent segments with BOS excluded from pooling. The [GemmaScope 2 configuration](https://huggingface.co/google/gemma-scope-2-4b-pt/blob/a0ffd6132a985bc84077a66d1a1033e10b604fa8/resid_post/layer_22_width_65k_l0_medium/config.json) names [Gemma-3-4B-PT](https://huggingface.co/google/gemma-3-4b-pt/tree/cc012e0a6d0787b4adcc0fa2c4da74402494554d), the output of layer 22, JumpReLU, width 65,536 and L0 of 60. Use these pinned revisions for the reference path. Access to the model weights on workers and numerical parity remain untested.

Check whether selecting only the 7,208 retained encoder columns before the pointwise activation reproduces the dense SAE values and signed feature choices. Compare against the full encoder on the same held-out windows, including low activations near the threshold. This may reduce feature projection cost. It does not reduce the cost of running the frozen language model through layer 22.

### 2027-01-02 19:47 UTC — Three seeds on fresh evaluation documents

[Source and configuration](https://github.com/marin-community/marin-logbooks/blob/5250734e74393e73cb58751a9e7822dbf5d11d19/logbooks/248-conditional-pretraining/pilot.py) for Iris job `cond-248-5250734e`, attempt 0. The H100 command above succeeded in 97.26 seconds with no retries. Four CPU tests and the three-arm synthetic check also passed. This is a short diagnostic with no persistent checkpoint.

Use the same 800 training documents as before. Skip the original eight evaluation documents and score the next 256 eligible documents after training data (32 batches of eight, 131,072 text tokens). Use the same documents for all nine runs and vary initialization. B and C have identical parameters at initialization for each matched seed. C changes the mask. F reallocates capacity to the encoder and adds separately normalized cross-attention.

| Arm | Correct labels | Rotated labels | Mean increase | Increases for seeds 248, 249, 250 |
| --- | ---: | ---: | ---: | --- |
| B, causal prefix | 7.71932 | 7.72030 | 0.00098 | 0.00304, −0.00472, 0.00462 |
| C, isolated prefix | 7.69702 | 7.69924 | 0.00221 | 0.00269, 0.00168, 0.00228 |
| F, separate encoder | 7.86944 | 8.01503 | 0.14558 | 0.13273, 0.16811, 0.13591 |

All losses are negative log likelihood in nats per text token. We checked that each arm emitted one result per seed, verified the paired subtraction and averaged the three per-seed means. Each batch has the same number of valid targets.

**Two results point in different directions.** F was consistently more sensitive to label permutation. C achieved the lowest loss with correct labels at every seed. C also achieved the lowest loss with rotated labels, so its lead could reflect easier text modeling. B and C both barely used these labels by this metric. An encoder can respond strongly to wrong labels even when correct labels have little benefit. A neutral-control comparison and arm A are needed to measure the benefit.

At only 100 updates, these results could reflect initialization, optimization speed, decoder size or attention normalization. Labels encode token frequencies, and the probe uses a single data order and rotation. It measures neither semantic steering nor robustness. Keep B, C and F for the semantic pilot. Add A and neutral conditions, evaluate at several horizons, and prioritize D to test separate normalization without changing the projection weights. Continue with dense attention until [the GPU study](https://github.com/marin-community/marin-logbooks/blob/444ef24e50ad40b58c8aa4b248012f00ec7dfc77/logbooks/249-prefix-attention/notebook.md) resolves its output discrepancy and checks gradients.
