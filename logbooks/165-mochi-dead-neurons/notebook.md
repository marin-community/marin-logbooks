---
title: "Why do routed neurons shrink in Mochi?"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/165"
related_issues: []
research_branch: "codex/165-mochi-dead-neurons"
marin_base_revision: "c87f9c54fa2ad387bc7ecd8a671f8d330ed4b7b3"
archive_template_revision: "56c182b3c3229220e2b28ff4c418ca331cb7b12f"
status: active
---

# Why do routed neurons shrink in Mochi?

**Preventing small weight norms left the early routed branch nearly dispensable.** In a 24-layer proxy, increasing Newton–Schulz iterations from five to ten reduced the count under 0.3 from 384,233 to 50. Muting the branch still barely changed held-out loss. We should measure what the branch contributes when testing a fix.

## Question and decision criteria

Can a cheap proxy reproduce both the early loss of routed contribution and the subsequent shrinkage of individual neurons? Require replication across seeds, weak early gain, persistent small weights concentrated more in the first layer than the middle, and a small held-out penalty for muting the early routed branch. Check the actual change in the weights and the optimizer intervention before inferring a shared mechanism. These tests can support a mechanism for persistence while leaving the initiating cause open.

For hidden coordinate *j* of one routed expert, take the gate and up input vectors and down output vector. The neuron's contribution before routing weights is `SiLU(x·gate_j) (x·up_j) down_j`. We count joint L2 norm below 0.3 across the three vectors. The **strict** count requires each vector separately below 0.01. Neither count alone proves inactivity. Gain means RMS of the learned latent RMSNorm scale. Layers are zero-indexed.

## Baseline and reproduction

The [Marin source](https://github.com/marin-community/marin/tree/c87f9c54fa2ad387bc7ecd8a671f8d330ed4b7b3/experiments/grug/moe_hero_ep) is unchanged. The experiments preceding this archive used external configuration wrappers. [fast.py](fast.py) consolidates the equivalent 24-layer configurations and parameterizes input paths. Exact replay requires access to the regional caches. Checkpoints and document content stay in their original stores.

Use the d512 H100 ladder config (SHA-256 `f775df2aadb5b91933993025d60037f5bfe2c578076119ad2ee981fd607b80e1`) as LADDER_CONFIG. Set REPLAY_ROOT to the regional Harrier replay sample dated 2026-12-14, MARIN_PREFIX to the regional output prefix, RUN_ROOT to the parent of the run directories and PALOMA_ROOT to the Paloma cache. Use the first mixture only, renormalized over 199 available cells. The missing c22q0 cell has weight below 5e−8.

Run from the source root in a synced Marin environment. Supply fresh run names and ports. The training launcher previews by default. Appending `--submit` launches one batch job on four GB200s. Probe commands submit batch jobs immediately. They write CSV summaries to the Iris output directory.

```bash
book=logbooks/165-mochi-dead-neurons
run=mochi-reproduction-seed0
bash "$book/fast.sh" "$run" 0 4096 1 host 3 base 256,768,1536,3072,3073,4096,5120 33301
# After training
bash "$book/probe.sh" "$run-count" measure "$run:256,768,1536,3072,4096,5120"
bash "$book/probe.sh" "$run-loss" ablate "$run:24:256:2048:3072,5120"
bash "$book/probe.sh" "$run-activity" activity "$run:24:5120"
bash "$book/probe.sh" "$run-step" dynamics "$run"
bash "$book/probe.sh" "$run-replay" counterfactual "$run"
bash "$book/probe.sh" "$run-path" trajectory "$run"
```

Arguments after the name are seed, sequence length, multiplier for both peak rates, master storage, expert waves, intervention, saves ending at the stopping step and coordinator port. Use `ns10`, `per` or `capacity` in place of `base` for the three controls. Use the adjacent-step decomposition only with a layer-wide radius. Include ns10 in the run name when replaying a ten-iteration run.

## Entries

### 2026-12-20 — Where does the signal start?

In the 535B exports, sample one expert from each contiguous group of 64 per layer with NumPy seed 8435 and reuse the indices. At 6k steps there are zero joint crossings in 884,736 sampled neurons. Layers 1 and 0 have the lowest gains (0.463 and 0.593). At 12k those layers account for 15,666 of 15,796 crossings. At 393,491 the sample has 145,207 joint crossings (16.41%), including 17,727 of 18,432 in layer 0 (96.18%). These are cluster samples by expert. Depth alone also predicts which two layers go first.

Snowball's sampled signal was confined to the final layer. The same 55 positions of expert 182 crossed at 39k and 157k. Only two experts per layer were followed there. Small d512 and d768 replays had peak model-wide joint fractions of 0.1414% and 0.0142%. Larger ladder checkpoints showed a late-layer cluster and a small early signal by d2048. Sparse expert sampling cannot establish absence elsewhere.

### 2026-12-21 — Can depth expose the same sequence?

At width 512, compare 6 and 24 layers at batch 32 on eight GB200s. At 768 updates the deeper model had 1.14% below 0.3 in layer 0. Muting its routed output cost 0.00046 nats/token versus 0.00409 in layer 12. The shallow model still paid 0.01561 in layer 0 at step 2,304 despite 6.38% below threshold. Halving the latent width alone produced widespread shrinkage across depth and made the expert matrices rectangular. We kept 24 layers and square 256 × 256 experts to preserve Mochi's shape ratio.

### 2026-12-21 — A faster screen

Target at most ten minutes from submission through checkpoint completion on a single four-GB200 node. Keep 24 layers, 384 routed experts, top eight, two shared experts and the same schedule. Compare FP32 masters on device, one wave, 4,096 or 2,048 tokens and a moderate increase in both peak rates. Check the layer contrast, held-out effect, optimizer response and stability against the longer controls. Time the training recipe separately from follow-up analysis. A falling gain alone fails the test.
