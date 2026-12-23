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

**The first three MLPs matter. Most of the measured contribution comes from the shared path.** In five GB200 controls, muting the first three routed outputs costs 0.00021 nats/token. Muting the shared outputs instead costs 0.02815, and muting both costs 0.02970. At layers 9–11 and 12–14, the routed path matters more in every seed. These comparisons use short held-out excerpts.

The [five-seed analysis](five-seeds.md), [prefix curves](prefix-loss.html) and [isolated windows](isolated-loss.html) cover the current proxy results. The original capacity-limited experiments below remain as history. We exclude those runs from the comparisons and keep production checkpoints as frozen references.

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

### 2026-12-21 — How a small neuron stays small

Each of two seeds reached 5,120 updates in under 24 minutes on one node. The model is d512 with 24 layers, eight sequences of 4,096 tokens per update, a 2,048 local attention window, 384 routed experts with eight selected, two shared experts, learned latent gain and quantile bias updates. Use the d512 ladder peak rates (MuonH 0.013226, Adam 0.003052) at batch eight with the 12,288-step schedule. Each seed saw 167.8M tokens. Expert matrices are square, as in the 535B model. Newton–Schulz acts separately on each expert, while the subsequent norm constraint spans the expert bank of each projection in a layer. Those two operations have different scopes.

| Update | Seed | Gain L0 / L12 | Joint L0 / L12 | Strict L0 / L12 | Loss increase muting L0 / L12 |
| --- | --- | --- | --- | --- | --- |
| 1,536 | 0 | 0.227 / 1.169 | 4.02% / 0.70% | 0 / 0 | 0.00005 / 0.00587 |
| 1,536 | 1 | 0.235 / 0.981 | 4.93% / 1.27% | 0 / 0 | 0.00003 / 0.00330 |
| 3,072 | 0 | 0.061 / 1.013 | 8.72% / 3.08% | 2.78% / 0.10% | 0.00007 / 0.00682 |
| 3,072 | 1 | 0.052 / 0.883 | 12.73% / 5.63% | 3.75% / 0.26% | −0.00007 / 0.00527 |
| 5,120 | 0 | 0.016 / 1.009 | 46.81% / 5.17% | 6.29% / 1.68% | 0.00004 / 0.00851 |
| 5,120 | 1 | 0.031 / 0.847 | 46.10% / 9.99% | 7.06% / 3.32% | 0.00045 / 0.00438 |

[Paired losses](paired.md) are nats/token from native dropless evaluation on the first 32 documents at least 1,024 tokens long in each Paloma C4 English and Dolma programming languages validation cache (2026-06-28, Llama 3 tokenizer). Use the first 1,024 tokens per document. Zero only the routed expansion of one layer. Downstream routing can adapt. At 5,120, seed 1 has a small positive L0 effect. Resetting gain to RMS one at evaluation cost 0.954 and 5.967 nats/token. This screen cannot justify pruning, especially for long context, tools or RL.

All 2,731 and 3,687 L0 strict neurons at 3,072 were still strict at both subsequent measured saves (4,096 and 5,120). At 5,120 every strict neuron measured on routed code and C4 tokens had activation RMS below 5% of the layer reference (median of neurons with joint norm at least 0.5). C4 excluded seven and one experts with fewer than 32 routed tokens. Code covered every expert. This separates persistent weakness from occasional token-level sparsity.

[Adjacent-step reconstruction](dynamics.py) at 3,072 → 3,073 gives middle-to-first down-gradient ratios of 138 and 204 from momentum differences. All 3,677 and 4,695 L0 neurons below 0.03 joint norm shrank, with median changes of −0.144% and −0.143%. Solve the two possible radial scales from the known step length and FP32 masters. FP32 replay of the direction picks one with under 3% relative error versus at least 27% for the other. The median squared norm change before projection was below 0.0001% of starting squared norm in magnitude. The projection accounts for almost all the decline. Over the next 2,048 steps, median gate norm for strict neurons fell by factors of 13.7 and 11.7 with median direction cosine above 0.9999.

For small SwiGLU weights the output scales approximately cubically if all three vectors shrink together. The derivatives then scale quadratically at fixed input and upstream signal. [Within-expert fits](counterfactual.py) of log gradient norm against log joint norm gave slopes 2.03–2.23 across projections and seeds, for experts with at least eight neurons under 0.3. This supports a feedback mechanism. It leaves open why the early gain or contribution fell initially.

### 2026-12-21 — What can we rule out?

All comparisons below use seed 0 and 5,120 updates. Each layer contains 98,304 neurons, with 2,359,296 in the model. Seed 1 independently had 383,004 joint crossings in the baseline. The similar aggregate to 535B hides a much milder first layer and an additional affected band around layers 7–8.

| Single change | Model joint count | L0 strict count | L0 gain | Mute L0 | Mute L12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 384,233 | 6,187 | 0.016 | +0.00004 | +0.00851 |
| Ten Newton–Schulz iterations | 50 | 0 | 0.083 | −0.00005 | +0.00672 |
| Radius per expert | 354,492 | 4,945 | 0.031 | +0.00003 | +0.00852 |
| More dispatch capacity | 382,950 | 5,728 | 0.037 | +0.00001 | +0.01149 |

- Doubling iterations for **all** MuonH leaves prevents almost all joint crossings. The intact model's paired loss difference was −0.00349 ± 0.00934. There is no clear quality win. Because gain and contribution remain low, the tiny rows alone cannot explain a weak branch.
- Per-expert projection retains the problem. Sharing a radius across experts is unnecessary here. Within-expert competition remains possible.
- Raising capacity to 4 and pooled transport capacity to 2 reduced the final L0 overflow reading from 9.23% to zero. All 2,608 early strict neurons persisted. This weakens the routing-drop hypothesis, though the last batch cannot establish overflow throughout training. Reselecting without the learned bias retained only 29–45% of slots in the two baseline seeds and domains at 5,120. Bias dependence could be a consequence of weak specialization.

The main training identifiers are `mp-x24-b8-w2048-s{0,1}-1220` and `mp-{ns10,per,cap}-x24-b8-w2048-s0-1220`. Earlier comparisons used `mp-depth{6,24}-1220`, `mp-d48-z256-s0-1220` and `mp-d24-z128-s0-1220`. The worker is named `grug-train-<run>` under `<run>-coord`. Probes include `mp-fn-{a..g}-1220`, `mp-dyn-{a,b}-1220`, `mp-act-{a..c}-1220`, `mp-replay-a-1220` and `mp-path-a-1220`. Tracking was offline.

Next compare a gain constraint from initialization and a shorter early attention window separately. Judge them on held-out loss and the routed contribution. For revival, split the live donor's down vector between donor and clone, then compare exact duplicates with symmetry-breaking perturbations and an untouched continuation. Require sustained distinct activity and a loss benefit. Merely duplicating neurons changes the count instantly.

### 2026-12-21 — A faster screen

Target at most ten minutes from submission through checkpoint completion on a single four-GB200 node. Keep 24 layers, 384 routed experts, top eight, two shared experts and the same schedule. Compare FP32 masters on device, one wave, 4,096 or 2,048 tokens and a moderate increase in both peak rates. Check the layer contrast, held-out effect, optimizer response and stability against the longer controls. Time the training recipe separately from follow-up analysis. A falling gain alone fails the test.

### 2026-12-21 03:35 UTC — Shorter sequences expose a confound

![First and middle layer gain, strict fraction and paired ablation loss for two 5,120-step seeds](proxy.png)

The figure above shows the longer baseline. Early gain and contribution separate from the middle before the strict counts do. Points are measured saves, lines connect them, and bars cover ±1.96 document-level standard errors. To regenerate it, collect per-run measure CSVs and name the ablation files `mp-fn-*.csv` in a local directory. Run [figure.py](figure.py) with that directory, the two baseline run IDs in seed order and an output PNG path.

We used [the published launcher](https://github.com/marin-community/marin-logbooks/blob/9da2f83ee8a2fe3b1e5462dca14677ed5ebc370d/logbooks/165-mochi-dead-neurons/fast.sh) on four GB200s per run. Timings below run from Iris coordinator submission to successful exit, including scheduling, compilation, checkpoint writes and teardown. Validation probes are separate. Each row is seed 0. Host uses three expert waves and device uses one, so that comparison changes both. Trial identifiers take the form `mf-<ID>-1221`. For 2k19 save at 384, 1,152 and 1,664. For the other rows save at 512, 1,536 and 2,048.

| ID | Tokens/sequence | Rate | Master | Seconds | Joint % L0 / L12 | Strict count L0 / L12 / L23 |
| --- | ---: | ---: | --- | ---: | --- | --- |
| 2k10 | 2,048 | 1× | Device | 568.5 | 4.22 / 2.08 | 88 / 0 / 7 |
| 2k16 | 2,048 | 1.6× | Device | 566.9 | 33.32 / 5.94 | 6,539 / 3,752 / 8,588 |
| 2k19 | 2,048 | 1.9× | Device | 502.6 | 31.14 / 16.06 | 7,733 / 7,091 / 10,804 |
| 4k16 | 4,096 | 1.6× | Device | 609.6 | 55.47 / 7.38 | 8,831 / 3,802 / 6,258 |
| h416 | 4,096 | 1.6× | Host | 682.0 | 43.22 / 7.37 | 6,687 / 3,750 / 6,580 |

Shortening to 2,048 makes local and global attention span the same effective context. At higher rates the last layer had more strict cases than the first. At 1.9× the first and middle strict counts were similar. These runs meet the time target, but they give weaker evidence of an early-layer problem.

At 4,096 and 1.6×, all 4,092 strict L0 cases at 1,536 remained strict at 2,048. The L0 muting cost at 1,536 was +0.000012 ± 0.000169 versus +0.003319 ± 0.001164 in L12. The run missed ten minutes by 9.6 seconds. Try stopping at 1,792, repeat across seeds and check an adjacent step. Also compare 1.4× and the ten-iteration controls. We have not isolated the individual effects of the MuonH and Adam rate changes.

### 2026-12-21 — Evidence boundary for the larger models

The original 535B analysis reports 48 layer fractions that average 16.5075% below 0.3. The first three are 96.90%, 84.12% and 65.76%. We could recompute that mean and a log momentum versus log up-norm slope of 1.93 from its plotted values. Momentum versus one vector and our proxy gradient versus the joint norm are different regressions. The reported 65K-context ablations on two evaluations lack the per-document observations needed for a paired reanalysis. We have not independently established their effect at full scale.

The independent scan sampled six of 384 experts per layer at 27 saves. It found 53,904 positions strict at all of 96k, 108k and 120k. We observed no exits from the strict set between sampled saves through 390,251. Seven positions left it by 393,491. Persistent weakness is measurable, and absolute irreversibility remains unproven. The sampling issue matters even at small scale. In d2048 at 15k the first two sampled experts in L0 had seven of 2,048 joint crossings. Extending to eight gave 166 of 8,192, with 152 of those in just two experts.

### 2026-12-21 03:44 UTC — A replicated sub-ten-minute screen

**Use 1,792 updates at 4,096 context and 1.6× both peak rates for mechanism screens.** This gives the early contribution and shrinkage signals in two seeds. Confirm promising quality results with the original learning rates. Both timing runs include four saves with optimizer state.

| Measurement | Seed 0 | Seed 1 |
| --- | ---: | ---: |
| Submission to successful coordinator exit | 556.295 s | 525.873 s |
| Including local invocation, rounded up | 561 s | 531 s |
| L0 gain at 512 → 1,792 | 0.474 → 0.037 | 0.492 → 0.027 |
| L12 gain at 1,792 | 0.729 | 0.682 |
| Joint fraction L0 / L12 | 50.31% / 6.84% | 45.54% / 8.31% |
| Strict count L0 / L12 | 8,162 / 3,047 | 7,433 / 3,453 |
| Strict at 1,536 and still strict at 1,792 in L0 | 4,569 / 4,569 | 5,734 / 5,734 |
| Intact loss at 512 → 1,792 | 5.222 → 4.557 | 5.264 → 4.513 |
| Mute L0 at 1,792 | +0.000002 ± 0.000147 | +0.000101 ± 0.000163 |
| Mute L12 at 1,792 | +0.001857 ± 0.001027 | +0.001759 ± 0.001019 |

Both layers had zero strict cases at 512 in both seeds. For C4 and code at both subsequent measured steps, all strict L0 neurons with enough routed tokens had activation RMS below 5% of the reference. At the final step the minimum of 32 assignments excluded three experts per seed in C4 and zero and one in code. The activation probe casts to BF16 while the device-master counts use FP32. Borderline cases can differ. Loss units and uncertainty follow the 64-document protocol above.

**Why the mechanism looks similar.** At 1,536 → 1,537 the L12/L0 down-gradient ratios were 31.4 and 88.4. All 5,618 and 6,355 L0 neurons below 0.03 joint norm shrank. Median norm changes were −0.565% and −0.647%. The median squared norm change before projection was below 0.0001% of the starting value. Replay error was below 2.7% for the selected scale and above 49% for the alternative. Within-expert log gradient slopes ranged from 2.03 to 2.14. These runs accelerate a similar feedback loop. They do not establish an identical initiating cause in the full model.

**Control.** At the common step 1,536 with seed 0, ten Newton–Schulz iterations left six L0 joint crossings and no strict cases anywhere, versus 4,569 strict in L0 alone. Muting L0 still changed loss by only −0.000034 ± 0.000188 versus +0.002570 ± 0.000834 for L12. Intact loss differed by −0.00266 ± 0.03311. This control ran to 2,048 steps, so we compare at a shared save. Only the two positive runs above establish the short recipe's timing.

**Sensitivity.** With eight sequences of 2,048, 1.6× increased held-out loss by 0.358 ± 0.046 against 1× at 2,048 steps. Muting L12 cost only 0.00017 ± 0.00065. This is a poor proxy. At 4,096 and 1.4×, 1,984 updates took 606.9 and 579.7 seconds. All 8,862 L0 strict cases from 1,664 persisted. The longer 1.6× trials at 2,048 steps took 609.6 and 581.2 seconds. Repeats of nominally the same seed vary. Across two 1.6× seed-0 launches the L0 joint fraction at 1,536 was 11.45% and 30.26%. Use the full sequence of observations, including the adjacent update and a functional probe, when assessing a change. The last layer also has thousands of strict cases. The proxy exaggerates some effects and is unsuitable for predicting production incidence.

#### Reproduce the timing runs

Use the [source snapshot](https://github.com/marin-community/marin-logbooks/tree/f56e88fa51154526850fc50745e0b8d3851bab81/logbooks/165-mochi-dead-neurons) and the [training configuration from the d512 release](https://huggingface.co/open-athena/Marin-Mochi-Ladder-Base-d512-H100/blob/0c4335e4ce8955be02656f322dc369b6e2632652/training-config.json). Each run saw 58,720,256 tokens and saved about 61.5 GiB. The scheduler measures from submission to successful exit, including queueing, compilation and checkpoint writes. Expect variation with cluster load. Analysis jobs run separately. The example uses fresh names and previews training unless you append `--submit` to each training line.

```bash
book=logbooks/165-mochi-dead-neurons
a=mochi-fast-test0
b=mochi-fast-test1
bash "$book/fast.sh" "$a" 0 4096 1.6 device 1 base 512,1536,1537,1792 33311
bash "$book/fast.sh" "$b" 1 4096 1.6 device 1 base 512,1536,1537,1792 33312
# After both runs finish
export COHORT_STEP=1536 RATE=1.6 PARAMS_KEY=params
bash "$book/probe.sh" "$a-count" measure "$a:512,1536,1792" "$b:512,1536,1792"
bash "$book/probe.sh" "$a-dyn" dynamics "$a" "$b"
bash "$book/probe.sh" "$a-slope" counterfactual "$a" "$b"
bash "$book/probe.sh" "$a-loss" ablate "$a:24:256:2048:512,1536,1792" "$b:24:256:2048:512,1536,1792"
bash "$book/probe.sh" "$a-act" activity "$a:24:1536,1792" "$b:24:1536,1792"
```

The measured runs were `mf-fast{0,1}-1221`. Comparisons used `mf-{4k14a,4k14b,4k16b,4k14ns10,4k16ns10}-1221`. The 1.4× runs saved at 512, 1,664 and 1,984, adding 1,665 in the five-iteration arms. The 1.6× comparisons saved at 512, 1,536 and 2,048, adding 1,537 in the second five-iteration seed. Probes were `mf-count-{a..e}-1221`, `mf-fn-{a..d}-1221`, `mf-dyn-{a,b}-1221`, `mf-replay-b-1221` and `mf-act-b-1221`. The extra diagnostics took roughly one to two minutes each on CPU or one GB200, sometimes longer while waiting for a checkpoint.

**Next decision.** Compare early gain constraints and shorter local attention windows separately. Require a contribution increase and evaluate paired loss at equal compute. For revival, first test whether donor and clone diverge on a longer continuation. No production changes follow from this screen.

### 2026-12-21 — How much does the 0.3 cutoff matter?

The fraction depends strongly on the cutoff. Layer 0 still has more small neurons than layer 12 at every measured cutoff in both fast runs. We use 0.3 to compare with the original Mochi analysis. A neuron below that cutoff may still activate.

At step 1,536, sum the [dynamics probe](dynamics.py) counts in bins ending at or below each cutoff and divide by 98,304 neurons per layer. These are percentages from the full FP32 weights for `mf-fast{0,1}-1221` in `mf-dyn-{a,b}-1221`. The joint norm combines the gate, up and down vectors.

| Joint norm below | Seed 0 L0 | Seed 0 L12 | Seed 1 L0 | Seed 1 L12 |
| --- | ---: | ---: | ---: | ---: |
| 0.03 | 5.71% | 2.51% | 6.46% | 2.78% |
| 0.1 | 11.20% | 3.88% | 8.27% | 4.35% |
| 0.2 | 20.89% | 4.80% | 11.57% | 5.49% |
| 0.3 | 30.26% | 5.70% | 17.42% | 6.65% |
| 0.5 | 46.50% | 11.01% | 35.81% | 12.76% |

At step 1,792, the [activation probe](activity.py) for `mf-act-b-1221` gives a separate check. It uses BF16 weights in layer 0 and excludes experts with fewer than 32 assignments per domain. Across the two seeds and two domains, 20–32% of eligible neurons fell below 0.1, 35–44% below 0.2 and 45–50% below 0.3. Compute each percentage within a seed and domain, excluding the overlapping strict row.

How often did activation RMS fall below 5% of the median for neurons with joint norm at least 0.5? Using the probe’s `below5pct_large` column weighted by bin counts, the answer was over 99.9% below 0.1, 94–95% in [0.1, 0.2), 48–62% in [0.2, 0.3) and 5–15% in [0.3, 0.5). These are relative activations on the sampled documents. They cannot establish permanent inactivity.

For the next comparisons, report several cutoffs and track persistence under the strict criterion. The primary measure of branch reliance remains the [paired loss change](paired.md) from muting all routed output in a layer. It uses no neuron cutoff.

### 2026-12-21 — First round design

Does a temporary local attention window or a constraint on latent gain make early routed experts useful? Following [Starved by Attention](https://arxiv.org/html/2612.17604v1#S4.SS3), use the 1,792-step recipe above with seeds 0 and 1 and four arms per seed. The baseline uses the usual 2,048-token window. The local arm lets layer 0 see only the current and preceding 15 tokens through update 256. The gain arm renormalizes the learned latent scales of layers 0–2 separately to RMS one after every Adam update. The combined arm applies both. This round modifies the model and training step on the research branch. CPU tests check the window transition and gain projection.

Use matching initializations and training data within each seed. The primary comparison is the change in held-out loss from muting the routed outputs of layers 0–2 together at step 1,792, paired by document against the corresponding baseline. Check intact loss, each domain, each early layer and layer 12 separately. Earlier saves track the onset and the adjacent pair lets us separate the proposed optimizer step from rescaling. A larger muting penalty alone does not establish a quality improvement.

```bash
book=logbooks/165-mochi-dead-neurons
port=34400
for seed in 0 1; do
  for arm in base local16 gain both; do
    bash "$book/fast.sh" "mr1-$arm-s$seed-1221" "$seed" 4096 1.6 device 1 "$arm" 512,1536,1537,1792 "$port"
    port=$((port+1))
  done
  port=34410
done
```

This previews both waves. Use fresh run names, append `--submit` to the training command and wait for each wave of four jobs to finish before launching the next.

#### First round probes

Training source [5600f0b](https://github.com/marin-community/marin-logbooks/commit/5600f0ba2ee). Run the probes on each pair of runs after saving all four checkpoints. [Ablation](ablate.py) scores the intact and jointly or individually muted outputs per document, reconstructs the fraction of layer-0 attention on the last 16 positions including self, and measures the mean head gate and latent input RMS. The gate scales the attention output after exclusive self attention. A local attention pattern can coexist with little contribution. The [discussion on Marin #8818](https://github.com/marin-community/marin/issues/8818#issuecomment-5520889983) suggests early MLP weakness could precede loss of attention. Checkpoints after removing the intervention cannot establish the order of events inside the first 256 steps.

[Weights](measure.py) include raw norms and a layer-relative lower tail. [Dynamics](dynamics.py) groups neurons by joint norm at step 1,536 in layers 0, 1, 2 and 12 and follows the same groups through 1,537 and 1,792. Set the environment variables in the timing recipe above.

```bash
a=mr1-base-s0-1221
b=mr1-local16-s0-1221
bash "$book/probe.sh" mr1-eval-s0-a ablate "$a:24:256:2048:512,1536,1792" "$b:24:256:2048:512,1536,1792"
bash "$book/probe.sh" mr1-count-s0-a measure "$a:512,1536,1792" "$b:512,1536,1792"
bash "$book/probe.sh" mr1-dyn-s0-a dynamics "$a" "$b"
```

### 2026-12-21 — Does the final Hyperball projection drive weight shrinkage?

Cross two update directions (five-iteration Muon and Adam) with final norm restoration on or off. Only the scanned routed gate, up and down banks change. Reuse both first-round baselines for MuonH. For each layer and projection, normalize each raw direction to the same scheduled fraction of its current bank norm across all experts. Only the projected variants then restore the previous bank norm. All arms have zero weight decay on these banks. The Adam variants use the recipe’s β₁ = 0.9, β₂ = 0.999 and ε ≈ 7.58 × 10⁻¹⁶. These are Adam directions with matched relative step sizes. A stock Adam learning-rate schedule or a larger ε could behave differently.

Use identical seeds, batches, evaluation samples and saves. Check both absolute weight norms and the 10th percentile divided by the layer RMS because the unprojected bank norm can drift. Report joint muting and intact losses separately. More shrinkage with projection for both directions would implicate the shared rescaling. An effect confined to one direction would suggest an interaction. Neither outcome establishes the cause of low reliance without an accompanying change in the loss penalty.

```bash
book=logbooks/165-mochi-dead-neurons
for seed in 0 1; do
  port=$((34500+10*seed))
  for arm in muon adam adamh; do
    bash "$book/fast.sh" "mr2-$arm-s$seed-1221" "$seed" 4096 1.6 device 1 "$arm" 512,1536,1537,1792 "$port"
    port=$((port+1))
  done
done
```

Use fresh names and append `--submit` to launch. Repeat the first-round ablation and weight probes for the new runs. The MuonH-specific reconstruction in `dynamics.py` assumes a constant radius and Muon momentum.

#### Checking the proposed step in each optimizer arm

For layer 0 and layer 12 at updates 1,536 and 1,537 use the same [dynamics probe](dynamics.py) with the new run names. Reconstruct the Adam direction from its stored first and second moments, including the second moment bias correction before adding ε. The first moment correction cancels when normalizing the step. For either direction the unprojected arms give the actual step directly. For projected arms use the saved moments to select the radial factor consistent with the update. Compare the reconstruction error with the alternative root before interpreting the result.

#### Additional sensitivity check

After seeing the first seed’s weak joint penalty and uncertain layer-12 control, compare a matched three-layer ablation. At 1,792 rerun the same documents for each first-round checkpoint, adding a pass that mutes only routed outputs in layers 12–14. Like layers 0–2, all three are local attention layers. Compare the penalties within document and within checkpoint. Check that the original joint penalty reproduces. This exploratory control tests whether the sample detects reliance elsewhere. A detectable middle penalty cannot rule out a smaller early effect.

Use the same ablation command with only 1,792 in each step list. The optimizer comparison includes this control directly.

### 2026-12-21 — Local attention and unit gain changed the mechanism without improving reliance

All eight runs finished in 8m37s–9m30s apiece. Training used [5600f0b](https://github.com/marin-community/marin-logbooks/commit/5600f0ba2ee) for seed 0 and [0991471](https://github.com/marin-community/marin-logbooks/commit/0991471cccb) for seed 1, which added diagnostics. The [paired results](round-1.md) include individual branches, domains, strict counts, norm deciles and the [matched control](https://github.com/marin-community/marin-logbooks/commit/6f381660129). Job names were `mr1-{base,local16,gain,both}-s{0,1}-1221-coord`, `mr1-{ablate,measure,dynamics}-s{0,1}-p{0,1}-1221` and `mr1-middle-s{0,1}-1221`.

- The intervention changed attention well after the normal window returned. At step 1,792 the layer-0 mass on the most recent 16 positions was 60% and 56% with the temporary window, versus 8% and 12% in the matched controls. The mean head multipliers rose from 0.23 and 0.22 to 0.74 in both seeds.
- Holding gain at unit RMS raised measured input RMS from 0.031 and 0.016 to about 0.52. The final recorded layer-0 down-projection gradient norms were 121× and 565× the corresponding control readings. The down-projection gradient depends directly on activation scale. Larger gradients alone need not improve predictions.
- Both interventions together raised the fraction at or above joint norm 0.3 across layers 0–2 from 82.4% and 92.7% to 97.2% and 96.1%. Yet muting all three routed outputs changed loss by −0.00037 and −0.00101 nats/token, compared with +0.00010 and +0.00014 in the controls. The average absolute change per document increased. This can reflect greater influence without a net benefit.
- Muting layers 12–14 cost +0.01139 and +0.00903 in the controls. The early penalty stayed close to zero when repeated. Per-document differences across evaluations and training variation make small signed effects hard to interpret.

**How stable is the proxy?** With identical training settings, the two earlier timing runs had 50.31% and 45.54% below 0.3 in layer 0 at step 1,792. The two fresh controls had 13.44% and 8.96%. All four were between 1.8% and 3.4% at 512. The corresponding strict counts at 1,792 ranged from 5.2% to 8.3%, and all four gains fell below 0.04. The manifests agree on seeds, data, rates, schedule and shape. Both new interventions were off. The new code carries a layer index through the scan. We have not isolated code-path effects from repeat variability. Use contemporaneous controls and avoid treating absolute incidence as a precise estimate.

**Decision.** Neither intervention reliably increased the joint penalty or improved intact loss. This weakens the hypothesis that this particular local window or gain constraint suffices. It leaves open whether direct early supervision helps, whether a longer intervention matters, and what happens at normal rates. The optimizer comparison targets persistence of shrinkage separately.

### 2026-12-21 — Recheck the earlier long controls, then repeat at 5,120 steps

Job `mr1-long-control-1221` evaluated existing checkpoints in 97 seconds. Each entry is the mean change in nats/token ± 1.96 document standard errors on the same 64 documents. The middle minus early contrast is paired. The stronger middle penalty already appears by step 1,536. The measurements cannot tell whether early experts helped before that.

| Run | Step | Intact | Mute 0–2 | Mute 12–14 | Middle minus early | Mute 0 | Mute 12 | L0 input RMS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mp-x24-b8-w2048-s0-1220 | 1536 | 4.2908 | +0.00014 ± 0.00023 | +0.02087 ± 0.00424 | +0.02072 ± 0.00421 | +0.00024 ± 0.00019 | +0.00610 ± 0.00174 | 0.11496 |
| mp-x24-b8-w2048-s0-1220 | 3072 | 4.0319 | -0.00001 ± 0.00020 | +0.02454 ± 0.00426 | +0.02455 ± 0.00429 | +0.00002 ± 0.00018 | +0.00698 ± 0.00167 | 0.04509 |
| mp-x24-b8-w2048-s0-1220 | 5120 | 3.805 | +0.00005 ± 0.00021 | +0.02544 ± 0.00508 | +0.02539 ± 0.00510 | +0.00003 ± 0.00019 | +0.00850 ± 0.00199 | 0.01613 |
| mp-x24-b8-w2048-s1-1220 | 1536 | 4.3243 | +0.00005 ± 0.00020 | +0.01454 ± 0.00357 | +0.01449 ± 0.00361 | +0.00011 ± 0.00015 | +0.00337 ± 0.00154 | 0.11919 |
| mp-x24-b8-w2048-s1-1220 | 3072 | 4.0056 | -0.00002 ± 0.00016 | +0.01661 ± 0.00381 | +0.01663 ± 0.00378 | -0.00007 ± 0.00015 | +0.00516 ± 0.00135 | 0.03454 |
| mp-x24-b8-w2048-s1-1220 | 5120 | 3.7753 | +0.00037 ± 0.00036 | +0.01754 ± 0.00385 | +0.01717 ± 0.00383 | +0.00038 ± 0.00037 | +0.00436 ± 0.00132 | 0.05318 |

Repeat the two-seed attention × gain comparison from scratch at 1× rates with FP32 host masters and three waves. Apply the gain constraint to the FP32 master before casting to BF16. Keep the local treatment at 256 steps. Compare against fresh controls, with muting and norm checks at 512, 1,536, 3,072 and 5,120 and a replay at 3,072→3,073. This checks robustness across recipes. The longer schedule, lower rates and precision settings change together, so the comparison between recipes cannot isolate duration.

```bash
# Use the same environment as the short runs. Assign distinct ports to concurrent jobs.
bash "$book/fast.sh" "ml5-$arm-s$seed-1221" "$seed" 4096 1 host 3 "$arm" 512,1536,3072,3073,5120 "$port" --submit
export PARAMS_KEY=master_params COHORT_STEP=3072 RATE=1
```

### 2026-12-21 — AdamH also shrinks neurons, across depth

All six optimizer arms completed. The [paired comparisons](round-2.md) reuse the fresh round-one MuonH controls. Training source [6f38166](https://github.com/marin-community/marin-logbooks/commit/6f381660129), jobs `mr2-{muon,adam,adamh}-s{0,1}-1221-coord` and `mr2-{ablate,measure,dynamics}-s{0,1}-p{0,1}-1221`. These are matched relative updates on the routed weights. The Adam direction uses an unusually small epsilon and the same relative rate as Muon. This test cannot predict how an independently tuned Adam run would do.

- With AdamH, 99.34% and 99.54% of layer 0 fell below 0.3. The fraction below one tenth of layer RMS was 89.6% and 94.4%. Strict counts differed sharply (0 vs 27,006). Layer 12 also showed severe shrinkage. Muting layers 12–14 gave −0.00060 and −0.00045 nats/token versus +0.01139 and +0.00903 in repeated MuonH controls. Intact loss rose by 0.013 and 0.045. This resembles loss of routed contribution across depth.
- At step 1,536→1,537 the median raw change in squared norm for the bottom layer-0 decile was within 0.00001% of zero under AdamH. Projection took away 0.16% and 0.45%. Every neuron in this decile shrank. Its median final norm ratio was 0.762 and 0.654. The Adam direction replay error was below 0.000005 across the sampled matrices. Projection can sustain shrinkage without Newton–Schulz.
- Both unprojected arms kept every neuron above 0.3, but the layer-0 gate bank norm grew from about 109 to over ten million with Muon and over 15,000 with Adam. Intact losses worsened by about 1 and 4.2 nats/token respectively. Large muting effects in these unstable models do not imply useful recovery. Removing projection leaves a step proportional to a growing radius.

**Decision.** The experiment identifies a contribution from projection once a neuron is quiet. It leaves the trigger of early weakness unresolved. Repeat at the original rates, checking for growth before interpreting either relative tails or muting. Training source [c745f62](https://github.com/marin-community/marin-logbooks/commit/c745f62b58e), same command as above for `muon`, `adam` and `adamh` with saves at `3072,3073,5120`.

### 2026-12-21 — What competes with the early route?

For the 5,120-step runs measure the loss cost of muting the shared path in layers 0–2 alone and with the routed branch. Subtract the shared-only loss from the double mute. A large incremental penalty despite a tiny routed-only penalty is consistent with redundancy. A large shared-only effect and a small increment would suggest the trained routed path offers little immediate backup. These ablations are off-distribution and cannot establish which path learned first.

Run three further one-factor tests with the same two seeds and 1× settings. Track the same intact and muted loss measures relative to the fresh control. Require a reproducible increase in reliance without worse intact prediction before prioritizing a change.

- `bias` uses half the centered quantile offsets in layers 0–2 throughout training and evaluation. Expert weights still use the unbiased scores. Compare the layer-0 share of top-eight slots also selected without bias and the overlap with the previous occurrence of the same token in a document. Check overflow for displaced traffic.
- `aux` adds 0.1 times next-token loss through the layer-0 post-attention residual for the first 256 updates. The existing readout, final normalization and input embedding are detached on this path, so the extra gradient reaches only the first attention branch and its input normalization. This tests one specific form of direct supervision. Check local attention and input RMS after removal.
- `wide` changes latent width from 256 to 512, retaining both latent projections, normalization and 256 hidden units per expert. This changes parameter count and matrix aspect ratio. Use scale-relative tails and layer differences. The proxy cannot establish a production scaling law.

Use the preceding training command with saves `512,3072,5120` for bias and auxiliary supervision and `3072,5120` for width. For evaluation, pass the actual latent width to the ablation probe. The half-bias arm is identified by the `-bias-` substring in its run name.

### 2026-12-21 — Intervene on neurons at a common checkpoint

Use each fresh 5,120-step control as the source for four 300-step continuations with the same data offset, optimizer buffers and schedule. Target layers 0 and 12 separately in the analysis. The normalization after the first update can move untreated neurons too. Compare identical indices in the unchanged continuation and check untouched neighbors.

- `control` resumes normally. In `shrink`, scale gate, up and down by 0.1 for index 0 modulo 16 and 0.3 for index 1 modulo 16. Measure gradient and update norms on the next step from FP32 momentum differences. Track initially live units (joint norm at least 0.5) against control, including treatment survival and the cost of muting treated slots.
- `floor` starts with the same shrink intervention, then restores joint norms below 0.3 in the treated slots to 0.3 after each optimizer update. This modifies the bank radius and includes quiet slots. Treat a higher norm alone as mechanical. Look for improvement in muting penalties and intact quality.
- In `split`, each adjacent even–odd pair within an expert qualifies if the first norm is at least 0.5 and the second below 0.3. Copy the first gate and up vectors to the second and split the down vector 51/49. This conserves the donor contribution in exact arithmetic. It discards the previous recipient contribution and retains both slots’ original moments. Check direction divergence, quality against the unchanged continuation and the cost of folding both down vectors onto either member at one and 300 steps. A larger cost both ways and better intact prediction would motivate a larger test.

Use the same 1× host training command with these arm names, seeds 0 and 1 and saves `5121,5420`. The source identifier is `ml5-base-s$seed-1221`. The first step includes both the edit and one training update. Compare the two seeds independently.

```bash
export RATE=1 PARAMS_KEY=master_params
base="ml5-base-s$seed-1221"
COHORT_STEP=5120 bash "$book/probe.sh" "$job-motion" dynamics "$base"
COHORT_STEP=5120 bash "$book/probe.sh" "$job-fold" ablate "$base"
COHORT_STEP=4096 bash "$book/probe.sh" "$job-long" ablate "$base"
```

The last probe uses 32 web and 32 code documents long enough to fill 4,096 tokens. Compare intact, all low-norm units removed, and early or middle routed outputs muted. Measure mean loss, last 128 targets and retrieval. For retrieval, repeat the 32 tokens at offsets 64–95 at the end and compare the next-token logit for position 96 with a distractor from position 192, omitting ties in token identity. This is a proxy for sensitivity to distant repetitions. Testing production context lengths, tools and RL rewards requires the corresponding model and tasks.

### 2026-12-21 — Fresh control at 512 and 1,536 steps, seed 0

The first interim probes (`ml5-{ablate,measure}-s0-p9-1221`, [ee33e41](https://github.com/marin-community/marin-logbooks/commit/ee33e419521)) read the new 1× control and temporary-window checkpoints. These measurements precede final training. Penalties are nats/token ±1.96 paired document standard errors. Conditional means the added cost of removing routed outputs after the early shared path was already muted.

| Arm | Step | Below 0.3 in L0–2 | L0 gain RMS | Mute routed 0–2 | Mute shared 0–2 | Conditional routed | Mute routed 12–14 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 512 | 559 / 294,912 | 0.668 | −0.00013 ± 0.00105 | +0.01754 ± 0.00673 | +0.00502 ± 0.00163 | +0.00812 ± 0.00227 |
| Base | 1,536 | 10,212 / 294,912 | 0.235 | +0.00021 ± 0.00021 | +0.02125 ± 0.00494 | +0.00037 ± 0.00029 | +0.01956 ± 0.00443 |
| Local16 | 512 | 2 / 294,912 | 0.826 | +0.00117 ± 0.00111 | +0.00713 ± 0.00333 | +0.00514 ± 0.00133 | +0.00618 ± 0.00161 |
| Local16 | 1,536 | 2,714 / 294,912 | 0.353 | +0.00008 ± 0.00043 | +0.01960 ± 0.00544 | +0.00165 ± 0.00048 | +0.01509 ± 0.00343 |

At 512 the interaction (conditional minus normal routed penalty) is +0.00515 ± 0.00149 in the control. This is consistent with a useful backup path early in training. By 1,536 the interaction is +0.00016 ± 0.00032. Weak ordinary reliance appeared before widespread weight shrinkage. Gain had already declined by the first measurement, so this leaves the order of the gain decline and functional weakness open. Check the independent seed before generalizing.

### 2026-12-21 — Adjust saves and long-document sample before the remaining comparisons

The first 4,096-token probe stopped before scoring because only 13 web documents met the length requirement. Use the first 12 qualifying documents per domain (three complete batches) for both seeds. Keep all 64 documents for the 1,024-token tests.

The two earlier ladder histories occupy 0.390 TB. Counting those alongside the proxy campaign, retain just step 5,120 for bias, auxiliary supervision and width, and just 5,420 for the floor continuation. This preserves both seeds within the storage allocation. Only the unfloored shrink arm measures the initial gradient after induced shrinkage. We lose the intermediate trajectory for the three additional from-scratch arms. Their comparisons measure lasting effects.

### 2026-12-21 — Long optimizer and context comparisons, two seeds

The [optimizer comparison](long-2.md) repeated at the original rates. Sources were [c745f62](https://github.com/marin-community/marin-logbooks/commit/c745f62b58e) for the first seed and [bf99639](https://github.com/marin-community/marin-logbooks/commit/bf996397dc5) for the second, with additional interventions disabled. Probes used [ee33e41](https://github.com/marin-community/marin-logbooks/commit/ee33e419521) or later, including [the sample adjustment](https://github.com/marin-community/marin-logbooks/commit/25b5d5f7a5a). Job names are `ml5-{ablate,measure,dynamics}-s{0,1}-p{0,1,2,3}-1221`. Groups 0 through 3 pair base/local, gain/both, Muon/Adam and AdamH alone. The first two saves for group 0 of seed 0 used group 9. One seed-1 group-3 CPU probe was repackaged after a local file moved during packaging, before submission.

- **Projection sustains shrinkage with either direction.** On the 3,072→3,073 update, projection reduced median squared norm relative to starting squared norm by 0.257% and 0.279% in the smallest layer-0 decile under MuonH and by 0.035% and 0.080% under AdamH. The corresponding raw medians were all smaller than 0.002% in absolute value. Tracking that cohort to 5,120, the median individual norm ratios were 0.091 and 0.104 for MuonH, 0.449 and 0.472 for AdamH.
- **The absolute threshold is sensitive to optimizer choice.** With AdamH, 99.4% and 99.0% of layer 0 were below 0.3, yet neither seed had any layer-0 units with all three norms below 0.01. Muting layers 0–2 changed loss by +0.00008 and +0.00016. The middle penalty recovered to +0.03934 and +0.01882. Intact loss changed by −0.01885 and −0.00737 versus MuonH. The model-wide failure seen in the short AdamH runs did not transfer to the original rates.
- **The unprojected comparison is unstable.** Muon ended with layer-0 gate bank norms around 4.9 million and intact losses above 6.5. Adam ended with norms of 4,371 and 12,510 and losses of 3.87 and 6.95. The relative schedule compounds norm growth. This provides no clean estimate of the benefit of removing projection at comparable scale.

The [4,096-token probe](context.md) (`ml5-longctx-s{0,1}-p7-1221`) found no clear mean cost of either mask on 24 documents. Middle muting cost about 0.015 nats/token in each seed. Neither early nor low-norm masking changed aggregate two-choice accuracy on 23 eligible passages. Middle masking cost one net correct answer in the second seed. This small sample cannot establish safety for rare tasks or longer production contexts.

### 2026-12-21 — Temporary local attention reduced shrinkage at 5,120 steps

See the [two-seed comparisons](long-1.md). The two controls had 43.2% and 33.6% below joint norm 0.3 across layers 0–2. The temporary local window reduced this to 13.4% and 20.0%. Gain alone gave 6.2% and 6.4%, and combining them gave 2.0% and 2.3%. In the combined arm, the smallest layer-0 decile at 3,072 kept median individual norm ratios of 1.08 and 0.97 by 5,120. The equivalent control ratios were 0.09 and 0.10.

- At step 512 the controls paid −0.00013 and +0.00308 nats/token for early muting. With the shared path already off they paid +0.00502 and +0.00721. By 1,536 all four penalties were below 0.0004 in magnitude. Fewer than 5% of layer-0 neurons were below 0.3 at that point. Low reliance can precede widespread shrinkage.
- The temporary window left about 74% of layer-0 attention on the last 16 positions, versus 27% and 21% in the controls. Intact loss fell by 0.0143 and 0.0109 nats/token. Early muting cost an additional 0.00052 ± 0.00042 and 0.00036 ± 0.00044. This small effect merits replication. The middle penalties were about 0.022.
- With both interventions, intact loss fell by 0.0227 and 0.0114. The ordinary early muting penalty barely moved. With shared paths off, the early routed contribution increased by 0.0072 and 0.0099 relative to controls. A useful backup under this intervention does not demonstrate that the intact model used it to improve quality. Gains in intact loss could originate elsewhere.

**Decision.** Prefer the longer controls for intervention tests. Use joint and conditional ablations alongside weight counts. The temporary window is worth a larger quality comparison if the effect holds across more independent runs. Neither early pruning nor restoring the gain at an existing production checkpoint follows from this test.

### 2026-12-21 — Lasting effects of bias, shallow supervision and width

The [final comparisons](long-3.md) use the two fresh controls. Each trial saved only the endpoint. The [training and evaluation revision](https://github.com/marin-community/marin-logbooks/commit/25b5d5f7a5a) also covers the continuation trials below. Run names appear in the tables. Probe groups 4 and 5 in `ml5-{measure,ablate}-s{0,1}-p{4,5}-1221` correspond to bias/auxiliary and width.

- **Half bias concentrated load.** The last layer-0 route histograms assigned 35.2% and 36.5% of slots to the busiest eight experts, versus 4.7% and 5.4% in controls. There were 62 and 9 empty bins versus 1 and 0. These are single tracker snapshots. Overflow rose from 8.9% and 12.0% to 71.1% and 69.9%. On held-out documents, overlap with the previous occurrence of the same token reached 98.6% and 99.3%. Concentrated traffic can also increase this measure. Early shrinkage worsened and reliance did not improve. Reject this bias setting. A cleaner test would match load concentration across arms.
- **The auxiliary loss increased conditional dependence.** With the shared paths off, routed layers 0–2 were worth 0.010 and 0.050 nats/token. Muting just the shared paths was itself unusually costly, particularly in seed 1 (+0.305). Under ordinary routing the early penalties were +0.00040 and −0.00007. Local attention and neuron survival did not improve consistently. This short auxiliary objective is insufficient evidence for a durable recovery.
- **Wider inputs improved intact loss by 0.0266 and 0.0146**, with larger routed matrices and the same token budget. The early muting effects remained effectively zero. The fraction below 0.3 in layer 0 fell from 54.2% and 52.8% to 29.7% and 34.3%. Across layers 0–2 the effect reversed in one seed. The weight scale changes with width. Even the relative tail improved clearly in only one seed. A quality comparison at matched compute and a production scale comparison remain open.

### 2026-12-21 — Neuron copies survived without clear evidence of useful new capacity

The [paired continuation results](forks.md) cover `ml5-{control,shrink,floor,split}-s{0,1}-1221`, with `ml5-{fold,recovery}-s{0,1}-p7-1221` for diagnostics. Each seed resumed its own step-5,120 control for 300 updates. Treatments affected layers 0 and 12 together. Intact loss changes therefore combine their effects.

- **Shrinkage has the predicted gradient effect.** Scaling three vectors of initially live layer-0 units to 0.1× reduced their median next gradient to about 1% of control in both seeds. At 0.3× it was about 9%. The first raw Muon step at 0.1× was still about 93% of control. The optimizer inherited momentum, so a much smaller current gradient does not immediately imply a proportionally smaller step. Only 38.5% and 34.8% of the 0.1× group reached 0.3 after 300 updates, versus 100% of the same indices in control. Repeated flooring put roughly 98% at or above the threshold. Muting the treated slots gave no consistent gain in contribution.
- **All 20,724 layer-0 recipients and 6,443 layer-12 recipients finished at or above 0.3.** Median gate/up cosine similarity between donors and copies fell from one at the edit to 0.828 and 0.883 in layer 0. They diverged despite starting from identical incoming weights. Their retained moments differed, as did the outgoing split.
- **Neither fold reliably hurt predictions.** After 300 steps every mean merge penalty in either layer lay within 0.00012 nats/token of zero. Intact loss relative to unchanged training moved by +0.00111 ± 0.00156 and −0.00159 ± 0.00158. This does not resolve a small added-capacity effect. The split tested adjacent eligible pairs, leaving many quiet slots untouched.

**Decision.** Prefer the temporary local window for a follow-up quality study. Learn whether a longer continuation changes the fold penalty before considering a production split. The optimizer evidence explains one way small units can stay small. The temporal and conditional tests favor early weakness preceding broad shrinkage, without identifying why gain falls initially. Production pruning still needs long-context, tool and reward checks.

The long campaign ran 20 full proxy arms and eight continuations, all at batch priority. Counting a training coordinator as four reserved GPUs even during setup or queueing and each GPU probe as one gives an upper bound of 32.7 GB200-hours, with a peak of 31 queued or running. The proxy study occupied 4.562 decimal TB of permanent run directories. Including the two separate ladder histories gave 4.952 TB. The failed first context probe stopped during document selection and was replaced by the balanced 12-per-domain runs.

### 2026-12-21 — How far can we mute the routed path?

At each of the [64 proxy endpoints](prefix-runs.txt) evaluate every integer prefix from zero to the model depth. In layers 0 through N−1 set the routed output projection to zero, preserving shared experts, attention and residual connections. Recompute the whole forward pass for each N. Compare absolute loss and the change from N=0 on 32 web and 32 code excerpts of length 1,024 using the existing dropless evaluation. Each document contributes its mean over 1,023 next-token targets. Compare the two seeds separately as well as their mean. Prefix effects can interact and cannot be attributed to a single layer.

Use the same regional checkpoint and validation roots as before. The manifest gives run, depth, latent width, window and final step. Pass groups of up to four lines as separate arguments.

```bash
mapfile -t runs < "$book/prefix-runs.txt"
COHORT_STEP=3072 bash "$book/probe.sh" "$job" ablate prefix "${runs[@]:0:4}"
```

### 2026-12-21 — The temporary window moved the rise in loss earlier

Download [the interactive figures](prefix-loss.html) and open the file locally. Each figure shows loss over the full depth and a close-up of the paired change from the intact model. The file includes seed and domain filters and exports the checkpoint means as CSV. For each seed and N, subtract the intact loss on each document, then average the differences. For a two-seed mean, average the seeds within each document first. Error bars span 1.96 standard errors across documents at fixed weights.

- The 5,120-step baseline had a mean penalty of 0.00010 nats/token at N = 3, 0.00029 at N = 6 and 0.02751 at N = 12. Repeated evaluations at 158 overlapping points across all runs differed by up to 0.00023 in mean loss with norm projection and 0.0161 without it. The tiny early effects are hard to resolve.
- With temporary local attention, the mean penalty reached 0.01 at N = 8, versus 11 for the baseline. The individual crossings were 8 and 9 versus 10 and 11. This descriptive threshold helps locate where the curves rise. The data do not isolate the effect of any single layer.
- At N = 12, the mean penalty was 0.04337 with temporary local attention, 0.04242 with the window and unit gain together and 0.02905 with unit gain alone. Splitting live neurons into low-norm slots gave 0.02703 after 300 steps versus 0.02724 for the unchanged continuation. The strongest reason to follow up on the window is still its intact loss. Include the full curve alongside the three-layer check in further comparisons.

The [evaluation revision](https://github.com/marin-community/marin-logbooks/commit/f6656236eb00db081b6c16c3f3bf60b6b32034fd) ran as 17 single-GB200 batch jobs named `mncurve-00-1221` through `mncurve-16-1221`. They consumed 0.57 GB200-hours from job start to finish and wrote no checkpoints. The first 15 jobs processed four manifest entries each, then three entries and one. All 1,606 checkpoint and mask combinations have 64 document losses. The figures retain aggregate statistics after the seven-day task outputs expire.

### 2026-12-21 — Where does the model rely on routing?

We reanalyzed the [prefix sweep](prefix-loss.html) without further training or inference. The table uses the first integer N at which the two-seed mean penalty reaches each threshold. The last column scales the threshold by each model's own penalty for muting all routed outputs. These are descriptive summaries chosen after seeing the curves.

| 5,120-step arm | 0.005 nats/token | 0.010 | 0.020 | 10% of full penalty |
| --- | ---: | ---: | ---: | ---: |
| MuonH | 9 | 11 | 12 | 12 |
| Temporary window | 7 | 8 | 10 | 10 |
| Unit gain | 9 | 10 | 12 | 12 |
| Window and unit gain | 8 | 8 | 10 | 10 |
| Half bias | 9 | 10 | 12 | 12 |
| Auxiliary loss | 9 | 10 | 12 | 12 |
| Wider latent input | 9 | 10 | 12 | 11 |
| AdamH | 11 | 11 | 12 | 12 |

The temporary window moved the rise earlier across thresholds. At N = 9 its penalty exceeded the baseline by 0.01236 ± 0.00254 nats/token, versus 0.00298 ± 0.00158 for wider routed inputs. For each document we subtracted the baseline penalty from the treatment penalty, then averaged seeds before estimating the paired error as above. In the single-seed 6-, 24- and 48-layer pilots at 3,072 updates the 0.01 crossings were 1, 6 and 16. These comparisons change parameter count and compute. The width intervention changed only the latent dimension at fixed residual width.

AdamH had lower intact loss in both seeds. Its two-seed mean was slightly higher at N = 15 and 16. The increase from N = 18 to 24 was 0.00701 and 0.01491 under AdamH versus 0.05437 and 0.07284 under MuonH. Averaging the six per-layer gain RMS values in layers 18–23 from [measure.py](measure.py) at 5,120 gave 0.092 and 0.162 versus 1.086 and 1.163. The corresponding fractions above or at 0.3 were 9.2% and 15.7% versus 97.6% and 97.5%.

**Next check.** Mute just the last six routed outputs with the preceding 18 active, then move a fixed-width mask across depth. This separates a weak tail from one that needs earlier routed features. Keep the unprojected relative updates out of quality comparisons because their step lengths grew with their bank norms.

### 2026-12-21 — Choose a dropless transport for the replication

Port the ragged transport and tests from Marin [#13408](https://github.com/marin-community/marin/pull/13408) and [#13563](https://github.com/marin-community/marin/pull/13563) onto the experiment revision without changing attention. Compare the old fixed pooled wave path with pooled ragged dispatch, two extra rows per token per overflow round, and the same rounds plus six shadow experts with one row per token. Use the original host master schedule and four GB200s per trial. The three ragged paths also get a half-bias trial. Compare step times after compilation, peak allocation on rank zero, and dropped assignments. Abort if any dropless step drops a valid assignment. Use the same transport across treatments and keep a paired capped control. Save no training checkpoints for this sweep.

```bash
# Set transport to fixed, pooled, rounds or shadow. Variant is base or bias.
bash "$book/fast.sh" "$name" 0 4096 1 host 3 "$variant" 128 "$port" --submit "$transport"
```

### 2026-12-21 — Pooled dispatch was fastest among dropless options

The [benchmark revision](https://github.com/marin-community/marin-logbooks/commit/3534906a2a70e9e07c3a1d71b1fa0640586cc7d8) ran as `mdp-b-{pooled,rounds,shadow}-{base,bias}-1221` and `mdp-b-fixed-base-1221`. On steps 33–128 the original capped baseline took a median 155 ms and pooled ragged took 183 ms, with rank-zero allocator peaks of 7.21 and 7.03 GiB. The pooled half-bias run took 190 ms. Both pooled trials had zero drops. Overflow rounds with or without shadow experts took about 240–250 ms over the first warm measurements. The short trials do not establish how skewed loads will become later.

Use pooled ragged dispatch for eight treatments and finite-capacity ragged dispatch for paired baseline and half-bias controls. The finite setting at 1.15 also changes receiver chunking. This comparison measures the dispatch policy as a whole. Keep 5,120 steps at the prior 1× rates and data order for seeds 0 and 1. The arms are base, local16, gain, bias, wide, adamh, adamh16 and ns10. The combined adamh16 arm changes the routed direction and restricts layer-zero attention for the first 256 updates.

Evaluate at 512, 1,536, 3,072 and 5,120 from live parameters before releasing them. Use the first 64 eligible Paloma excerpts of each domain (first 32 match earlier evaluations). Record per-document loss on intact, cumulative, sliding three-layer and last-six masks. Record gain and joint norm counts on the training parameter copy at compute precision and activation RMS, gradients, load and drops on the preceding minibatch. The 0.3 counts can differ slightly from earlier FP32 master measurements. Use local dropless evaluation for every arm. Retain only JSON summaries under each run's dev directory and no checkpoints. Verify the entire path first with two short runs.

```bash
# Smoke runs use 16 steps and variants adamh16 (pooled) and bias (capped).
bash "$book/fast.sh" "$name" "$seed" 4096 1 host 3 "$variant" 5120 "$port" --submit "$transport"
```

### 2026-12-21 — Snowball and Mochiko rely on the first routed layer

[Download the companion figures](snowball-mochiko-prefix-loss.html) and open the file locally. The CSV control exports the 1,014 estimates for combined, web and code data. The figures use the original 64 Paloma documents and score 1,023 targets per excerpt with dropless BF16 computation. Every checkpoint crossed a mean penalty of +0.01 nats/token at N = 1. For comparison the original 5,120-step two-seed MuonH proxy reached it at N = 11.

| Checkpoint | Layers | Intact | Δ at 1 | Δ at 3 | Δ at full depth |
| --- | ---: | ---: | ---: | ---: | ---: |
| Snowball base, step 42,150 | 26 | 1.7644 | 0.0235 | 0.2341 | 3.2135 |
| Snowball thinking SFT | 26 | 1.8021 | 0.0197 | 0.1789 | 3.0564 |
| Snowball agentic SFT | 26 | 1.8195 | 0.0226 | 0.1862 | 2.9791 |
| Snowball Datakit SFT | 26 | 1.6803 | 0.0489 | 0.6247 | 3.1250 |
| Mochiko d512, 4K | 6 | 2.6324 | 0.1534 | 1.2031 | 1.5760 |
| Mochiko d768, 4K | 8 | 2.3527 | 0.2646 | 1.1709 | 1.6936 |
| Mochiko d1024, 4K | 12 | 2.1472 | 0.1035 | 0.5488 | 1.6326 |
| Mochiko d1536, 4K | 16 | 1.9628 | 0.0318 | 0.2159 | 1.4170 |

At 26 layers Snowball is a counterexample to the idea that deep MoEs universally have a flat early curve. The layer-zero penalty falls between the 4K and 16K stages for each Mochiko width. The 4K values peak at d768. These models vary in width, training budget, data and architecture. This comparison cannot isolate any one factor or establish an optimal curve. Future controls should hold width and token budget fixed when varying depth. The stage labels refer to training context. Every evaluation here uses 1,024 tokens.

**Reproduction.** The five batch jobs used [Marin revision 6ff93627710](https://github.com/marin-community/marin/tree/6ff93627710d989d02c6f39d5717564158edf46f) with the [standalone evaluator and checkpoint manifest](comparison/eval_prefix.py). Use that revision with the companion directory from this logbook and access to the regional checkpoint and Paloma caches. The evaluator mutes the routed latent expansion in Mochiko and the routed expert down projections in Snowball. Each prefix keeps attention, shared experts and residuals. The four single-GB200 jobs were named `sm-prefix-mochiko-{d512,d768,d1024,d1536}-1221`. The four-GB200 job was `sm-prefix-snowball-1221`. We excluded Mochiko d2048 and Snowball exports outside the region. The report includes all 24 evaluated checkpoints. Recomputing means and paired document errors from 21,632 scores reproduced the displayed data.

```bash
# Set src to the companion directory. Append --submit to run after checking capacity.
bash "$src/submit.sh" "$job" 1 mochiko-d512
bash "$src/submit.sh" "$snowball_job" 4 snowball-all
# Repeat for the three other widths and capture all five worker logs locally.
uv run python "$src/build_report.py" logs/*.log --captions-json "$src/captions.json" --out-dir out
```

### 2026-12-21 — Snowball's smallest four-layer increase starts at N = 11

For each checkpoint and all 23 starting positions, subtract the mean loss at N from the mean at N + 4 in the [comparison](snowball-mochiko-prefix-loss.html). The minimum occurs at N = 11 for all four checkpoints. This interval was selected after looking at the curves. The checkpoints have related training histories.

| Additional routed outputs muted (zero-based) | Base | Thinking | Agentic | Datakit |
| --- | ---: | ---: | ---: | ---: |
| 7–10 | 0.5640 | 0.5735 | 0.5751 | 0.5220 |
| 11–14 | 0.0403 | 0.0649 | 0.0699 | −0.0304 |
| 15–18 | 0.7371 | 0.6991 | 0.6669 | 0.4765 |

The rise after the plateau occurs on both web and code at all four checkpoints. At the base checkpoint the change for layers 11–14 versus 15–18 is 0.0135 versus 0.6860 on web and 0.0672 versus 0.7882 on code. Each four-layer interval starts at a global attention layer in the [Snowball schedule](https://github.com/marin-community/marin/blob/6ff93627710d989d02c6f39d5717564158edf46f/lib/levanter/src/levanter/models/snowball.py#L864-L867). This regular spacing alone cannot explain why one interval is different.

Base loss already rises from 1.7644 to 3.4913 by N = 11. To test whether layers 11–14 rely on earlier routed features, mute only their routed outputs on the intact model. Compare that penalty with 0.0403 on the damaged prefix and with isolated controls at 7–10 and 15–18. A large isolated effect would favor dependence on earlier features. A small isolated effect would support weak marginal reliance or redundancy. This analysis alone cannot identify dead neurons.

### 2026-12-21 — Isolate the middle of Snowball

For each of the same four Snowball checkpoints start each forward pass from the unmodified model. Mute one routed output at each of 26 positions, then four adjacent routed outputs at each of 23 positions. Recompute the intact reference and prefixes of 11 and 15 layers on the original 64 excerpts. Compare the isolated 11–14 penalty to the incremental penalty after removing 0–10. Match the four-layer window to the observed plateau and compare with adjacent windows. Compute differences within document. The earlier plateau motivated this choice so treat the comparisons as exploratory.

Use the companion evaluator on the same source revision and mesh as the previous Snowball run. Supply each checkpoint identifier from the manifest separately. The task writes start-inclusive, stop-exclusive intervals to windows.csv.

```bash
bash "$src/submit.sh" "$job" 4 "$checkpoint" --windows --submit
```

### 2026-12-21 — Where the proxy uses routed capacity after removing drops

[Isolated windows](isolated-loss.html) · [Results by seed and training step](dropless.md)

The 20-run comparison used [the inline evaluation revision](https://github.com/marin-community/marin-logbooks/commit/1353c7a8e58c6ba8e1ba87c591f0d8abe259f1a2) and the pooled dispatch command above. For each of the ten recipes set seed to 0 and 1. Use the run name `mdp-{p,c}-{variant}-s{seed}-1221` with p for pooled and c for capped. Each job used four GB200s with batch priority in the data region. The first six coordinators used the launcher's default identity. We set and verified the requested identity explicitly for the rest. We retained measurements without new training checkpoints.

For each excerpt average both seeds' paired loss differences, then average the 128 excerpts. Half-widths are 1.96 standard errors across excerpts at fixed weights. A loss advantage that reverses across seeds needs replication regardless of the document interval.

- **AdamH concentrates reliance in the middle.** Muting only routed outputs at 18–23 cost 0.00726 ± 0.00074 with AdamH versus 0.06768 ± 0.00515 with MuonH. The paired difference was −0.06041 ± 0.00483. This isolates the tail from the effects of damaging the early prefix. At 9–11 the corresponding costs were 0.08065 versus 0.02865. At 12–14 they were 0.04792 versus 0.04324. AdamH changed only the routed bank optimizer. Intact loss changed by −0.00352 ± 0.00558, too small to conclude that this redistribution helps.
- **The weak tail precedes extensive early shrinkage under AdamH.** At step 512 muting the last six already cost just 0.00809 versus 0.04803. At that point fewer than 0.1% of AdamH neurons in the last six layers were below 0.3 in either seed, and its intact loss was 0.24212 higher on average. By step 1,536 the tail fraction reached 66.85% and 66.50%. At step 5,120 the fractions were 88.12% and 87.25% under AdamH versus 3.59% and 3.56% under MuonH. This timing alone cannot identify why the tail is weak.
- **Temporary local attention moves reliance earlier.** For the first nine positions the penalty increased from 0.02050 to 0.03787, a paired change of +0.01736 ± 0.00316. For the first three the change was small, from 0.00138 to 0.00111. Layer-zero shrinkage fell from 51% and 43% to 14% and 16%. The intact gain was concentrated in seed 0. Widening the latent input improved seed 0 and hurt seed 1.
- **The effect of drops on half bias remains uncertain.** Halving the bias changed intact loss by +0.00015 ± 0.00588 with pooled dispatch. The change under the cap minus the change under pooled dispatch was +0.00502 ± 0.00823. The two policies also differ in chunking. These runs do not establish how much of the earlier fixed-dispatch effect was caused by dropped assignments.
- **Unit gain protects norms more than contribution.** The two runs ended with 7.7% and 9.6% below 0.3 at layer zero. Muting layers 0–2 cost −0.00010 on average. The intact difference from baseline was +0.00022 ± 0.00414.
- **Ten Newton-Schulz iterations nearly eliminate shrinkage.** Only about 0.1% of layer-zero neurons were below 0.3 in either run. Muting 0–2 cost just 0.00026 on average. Intact loss improved in seed 0 and barely changed in seed 1. Keeping neurons above the threshold does not guarantee that the model needs their output.

The 20 training workers used about 31.8 GB200-hours from start to finish, including compilation and inline scoring. The comparison supports retaining isolated masks and direct loss measurements alongside weight norms.

### 2026-12-21 — How much does the Snowball middle contribute in isolation?

[Open the interactive report locally](isolated-loss.html). Muting [11, 15) means zeroing the routed outputs of layers 11, 12, 13 and 14. Each isolated penalty starts with all other routed layers active. The comparison after a prefix starts with 0–10 already muted. Attention, shared experts, residuals and subsequent routing stay active. Each column reports a paired difference in nats/token ±1.96 document standard errors over 64 excerpts. The last column ranks the 11–14 penalty among the 23 isolated windows, smallest first.

| Snowball | 7–10 alone | 11–14 alone | 15–18 alone | 11–14 after 0–10 | Alone minus after | Rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | +0.2097 ± 0.0300 | +0.1023 ± 0.0149 | +0.2255 ± 0.0295 | +0.0399 ± 0.0216 | +0.0624 ± 0.0266 | 1 |
| Thinking | +0.1219 ± 0.0213 | +0.0859 ± 0.0148 | +0.2289 ± 0.0294 | +0.0657 ± 0.0226 | +0.0203 ± 0.0271 | 1 |
| Agentic | +0.1161 ± 0.0210 | +0.0805 ± 0.0149 | +0.2338 ± 0.0320 | +0.0696 ± 0.0255 | +0.0109 ± 0.0314 | 1 |
| Datakit | +0.3070 ± 0.0414 | +0.1374 ± 0.0211 | +0.2832 ± 0.0406 | -0.0305 ± 0.0413 | +0.1679 ± 0.0475 | 1 |

In all four Snowball checkpoints, 11–14 had the smallest isolated four-layer penalty and 11 had the smallest single-layer penalty. The group still mattered. In Base, muting it alone cost 0.102 versus 0.040 after removing 0–10. In Datakit the corresponding penalties were +0.137 and −0.031. The prefix experiment understated reliance in these two checkpoints.

The paired gaps for Thinking and Agentic include zero within their document intervals. The Base gap was larger on web than code (0.093 versus 0.032). The Datakit gap was larger on code (0.222 versus 0.114). Earlier routing changes the marginal effect of this interval, but these measurements cannot tell which upstream features it uses.

The repeated scores differed slightly. Across the 20 repeated masks the largest absolute drift was 0.0172 per excerpt and 0.00079 per mask mean. Each difference uses operands from a single job. The table and plots use the new same-job comparison for 11–14 and for windows starting at zero. Other prefix increments use the original sweep. The four frozen jobs used about 2.8 GB200-hours in total.

The four single-layer penalties in Base sum to 0.0486. Removing all four together costs 0.1023, an excess of 0.0537 ± 0.0074 over the sum. Several branches may compensate for one another, or joint removal may disrupt downstream computation nonlinearly. Use both isolated masks and prefix increments. A prefix plateau alone cannot establish weak marginal reliance. Even a low isolated cost cannot identify neuron death.

These are related checkpoints and a visually selected interval. The neighboring windows overlap heavily in the full sweep, so the exact minimum may move with sampling. The non-overlapping controls at 7–10 and 15–18 are more informative than the rank alone. A focused follow-up would compare the effect of 11–14 under removal of individual earlier four-layer windows. Match upstream damage by loss and compare with independent corruptions to distinguish feature dependence from generally degraded inputs.

**Reproduction.** Four frozen batch jobs named `sm-win-{base,thinking,agentic,datakit}-1221` used four GB200s each. Use the [submitted evaluator](https://github.com/marin-community/marin-logbooks/tree/2230e0e7c1d41e340103f251b07c3e545ebcda98/logbooks/165-mochi-dead-neurons/comparison) with [Marin 6ff93627710](https://github.com/marin-community/marin/tree/6ff93627710d989d02c6f39d5717564158edf46f) and the command above. Each checkpoint produced 52 masks × 64 scores, including five overlaps with the earlier sweep. To rebuild from the same inputs, combine the original Snowball prefix scores, the four task output files and the 80 inline proxy summaries named `{run}-{step}.json` in the proxy directory. The interactive report embeds the aggregate values and exports them as CSV.

```bash
uv run python "$src/build_windows.py" --prefix out/raw_doc_losses.csv \
  --windows results/sm-win-*/windows.csv --proxy proxy --output isolated-loss.html
```

### 2026-12-21 — Compare the prefix sweeps on the same documents

The [prefix report](prefix-loss.html) opens on the 16 dropless runs and four capped controls. The step selector switches between 512, 1,536, 3,072 and 5,120 updates. Use Shared 64 to compare against the original 64 checkpoints on the same 32 web and 32 code excerpts. Full 128 matches the isolated-window report. The first N crossing +0.01 nats/token is a descriptive threshold.

At 5,120 steps on Shared 64 the two-seed baseline first crosses +0.01 at N = 11 in the original sweep and N = 8 under both new dispatch policies. The two new policies give similar penalties at N = 9 (0.02425 pooled and 0.02221 capped). The shift across rounds cannot be assigned to removal of drops alone. Within the pooled runs, temporary local attention moves the crossing from 8 to 7 and increases the N = 9 penalty to 0.04060. It leaves the N = 3 penalty small (0.00107 versus 0.00143). The wider arm doubles routed latent width, holding residual width and depth fixed. On Shared 64 it crosses at N = 8 and costs 0.01988 at N = 9. This does not establish that increasing model width restores early reliance.

The report embeds the original sweeps and all aggregated inline measurements. Refresh the latter with the same 80 JSON summaries described above.

```bash
uv run python "$src/build_prefix.py" --proxy proxy --report "$book/prefix-loss.html"
```

### 2026-12-21 — Would a deep dense model use less MLP capacity near the input?

Three measurements answer different questions. A neuron can stay quiet even if its layer matters. Removing an entire MLP can damage a trained model even if the model could have learned the same function with fewer hidden units. The relevant architecture test is whether moving a fixed number of units from early to middle layers improves intact loss after training.

**Underuse in dense models.** [Voita, Ferrando and Nalmpantis, §3 and Figure 1](https://aclanthology.org/2024.findings-acl.75.pdf#page=3) found that over 70% of ReLU neurons in some OPT-66B layers never activated on their sample of over 20M tokens. The effect concentrates in the lower half. They suggest early features may have fewer concepts to represent per available neuron. [Dewulf et al., §3.3 and Figure 8](https://arxiv.org/html/2606.27715v1#S3.SS3) found low momentum leverage and low activation in early MLPs of the dense 8.3B Rnj-1, a Muon-trained GeGLU model. Beyond layer ten less than 0.1% met their criterion per layer. They estimated momentum on frozen weights. Both definitions differ from our weight-norm cutoff. In particular, converting square routed experts to a wide dense MLP changes the matrix geometry seen by Muon.

**What might an early MLP store?** [Geva et al.](https://aclanthology.org/2021.emnlp-main.446/) found more surface patterns early and more semantic patterns later. Early token patterns could still require substantial capacity. [Yu et al.](https://arxiv.org/html/2411.07191v1) found that removing a single weight in an early MLP down projection could severely damage some dense models. An essential computation could occupy a small fraction of the available neurons.

**From-scratch width allocation gives mixed results.**

- [Ikeda et al., Tables 1–2](https://arxiv.org/html/2508.17734v1#S5) removed entire FFNs and widened the remainder at fixed parameter count in dense SwiGLU models. Keeping the central 70% scored best in the 24-layer 570M comparison. In the 40-layer 570M group keeping the first 90% narrowly led the central 70%. Among three 70% layouts in the 40-layer 1.2B comparison, the middle layout had the highest average relative improvement (+1.29% across metrics). Their Figure 5 derives importance from group reallocations, so it cannot substitute for direct ablations.
- [Bayat et al., Figure 2](https://arxiv.org/html/2606.23670v1#S1) held the residual width and overall MLP budget fixed. In a 440M model held-out perplexity was 15.96 for wider early layers, 16.28 for uniform, 16.61 for wider middle layers and 17.29 for wider late layers. They varied thirds of the stack. Moving capacity out of the first three layers could behave differently. [Geometry-guided allocation, §§3–4](https://arxiv.org/html/2608.02064v1) also found successful early-heavy schedules and identified local departures from a monotone taper.

[OpenELM, §2](https://arxiv.org/html/2404.14619v1#S2) uses a ramp, but changes attention heads and MLP width together. Exclude the Crown, Frame, Reverse results from the width comparison for the reason recorded below.

**Proposed discriminating test.** Start from a 24-layer, d512 dense SwiGLU with uniform intermediate width 1,536. Keep 18 layers unchanged. Give layers 0–2 width 1,024 and 9–11 width 2,048. Reverse these widths in a third arm. The two swaps have identical width distributions, parameter counts and nominal MLP compute. Keep attention, data, optimizer recipe, residual scaling, tokens and seed pairs fixed. Compare intact validation loss and measure isolated MLP penalties and relative norm tails across depth. If moving width to the middle beats both controls, test a gradual ramp. If the uniform model has weak early ablations but the swap fails, weak reliance alone was a poor guide to reallocating width. No dense runs have been launched.

### 2026-12-21 — The existing proxy already distinguishes shared and routed use

The [original 5,120-step comparison](long-1.md#shared-paths) provides a useful control for the dense hypothesis. With all other computation active, muting the two always-on MLPs in layers 0–2 cost 0.02405 and 0.03548 nats/token on the two baseline seeds. Removing only the routed outputs cost −0.00007 and +0.00010 on the same probe. Removing both cost 0.02411 and 0.03745. These were the original capped training runs, with dropless evaluation on 64 excerpts. The data establish dependence on early shared computation even in a model that barely uses early routing. They cannot show how much additional width would have helped.

[DeepSeekMoE §5.1.2](https://arxiv.org/html/2401.06066v1#S5.SS1.SSS2) reports slow convergence of first-layer load balancing as its reason for retaining a dense first layer. [DeepSeek-V2](https://arxiv.org/html/2405.04434v5#S4) retains one dense layer and [DeepSeek-V3](https://arxiv.org/html/2412.19437v1#S4) retains three. These choices motivate testing early specialization directly. They leave open whether general lexical computation favors a shared path or whether early routing is simply harder to train.

### 2026-12-21 — Do different regularizers explain the ablation results?

The dense ablations span different training recipes. [Llama 2](https://arxiv.org/html/2307.09288v2#S2.SS2) used AdamW with weight decay 0.1. Its pretraining description gives no dropout rate. [OPT](https://arxiv.org/pdf/2205.01068#page=2) used AdamW with weight decay 0.1 and dropout 0.1 outside the embeddings. [Tapered Language Models](https://arxiv.org/html/2606.23670v1#S3.SS1) used AdamW with weight decay 0.1 for all their allocations. Those cross-model comparisons do not isolate regularization.

The [proxy optimizer](https://github.com/marin-community/marin-logbooks/blob/1353c7a8e58c6ba8e1ba87c591f0d8abe259f1a2/experiments/grug/moe_hero_ep/optimizer.py#L325-L352) projects shared and routed MLP matrices to fixed Frobenius norms without applying the inherited weight decay setting to them. That constraint can still shrink individual units. [A controlled study of 1.2B models, Table 2](https://arxiv.org/html/2603.15389v1#S4.SS1.SSS1) reported that increasing AdamW decay from 0 to 0.1 increased the fraction of layers sensitive to replacement by a fitted linear map from 0.75 to 0.81. The study measured whole-layer nonlinearity across depth, leaving early MLP specialization open.

To separate concentration within a layer from reliance on a layer, compare matched random and targeted unit masks at several fractions with full branch removal. Select targets on separate calibration examples. Use identical masks across the held-out excerpts. A large full-branch penalty alone does not identify the concentration of computation. Compare decay settings within an otherwise matched optimizer and test activation dropout separately.

### 2026-12-21 — Correction and a closer control for the dense comparison

**Correction.** I previously cited the 18-layer comparison in Crown, Frame, Reverse without checking the authors' [data-loader warning](https://arxiv.org/abs/2509.06518). The loader read 32-bit tokens as pairs of 16-bit values, inserting a zero after every token. This changes exactly the short-range patterns of interest. Exclude those perplexities from the architecture decision.

[MobileLLM-125M](https://arxiv.org/html/2402.14905v1) is a close dense precedent at 30 layers and residual width 576. The paper reports Adam with weight decay 0.1. Its model-level results cannot tell us what removing individual early MLPs costs. [OLMoE §4.1.3 and Figure 22](https://arxiv.org/html/2409.02060v1) used no shared experts in the main model and observed strong domain specialization in layer zero despite slower stabilization of early routing. Its shared-expert comparison found similar overall performance. Specialization alone gives no measure of how much the model relies on that layer.

For Mochi, the more direct question is whether the shared branch changes what routed experts learn. Compare the normal proxy against one trained without shared outputs in 0–2. Keep all later layers, tokens and the routed bank unchanged in this first test. This reduces total active compute, so also measure intact loss and include a matched-budget control before drawing design conclusions. Increased routed reliance alone could reflect forced substitution. Evidence for improved allocation would require competitive intact quality. A dense width swap addresses a separate question about the value of extra MLP capacity.

### 2026-12-21 — Separating early routing, shared computation and dense width

Test whether the shared path crowds out early routing, whether moving conditional parameters deeper helps, and whether extra dense width has a higher return in the middle. Compare intact loss first. A larger penalty after disabling the only remaining path could reflect forced substitution.

Use the two existing pooled controls at the same seeds. Train d512, 24 blocks, batch 8 × 4,096, 5,120 steps of the 12,288-step schedule, rate multiplier 1, FP32 master weights, MuonH with five Newton–Schulz iterations and the same regional replay recipe. At 512, 1,536, 3,072 and 5,120 steps evaluate 128 paired 1,024-token Paloma excerpts, 64 each from web and code. Keep only per-document losses and diagnostics. No checkpoints.

| Run | Layers 0–2 | Layers 9–11 | Other layers |
| --- | --- | --- | --- |
| Pooled control | 384 routed plus two shared | Same | Same |
| noshare | 384 routed only | Control | Control |
| sharedonly | Two dense shared experts | Control | Control |
| realloc | Two dense shared experts | 440 routed plus two shared | 440 routed plus two shared |
| dense | 1,536 | 1,536 | 1,536 |
| densemid | 1,024 | 2,048 | 1,536 |
| denseearly | 2,048 | 1,024 | 1,536 |

The first three interventions mask the omitted branch at the residual sum upstream of short convolution, so it receives zero loss gradient. The scan still computes its tensors. Ignore diagnostics from inactive routes. The reallocation has 21 × 440 = 9,240 participating routed experts versus 24 × 384 = 9,216, within 0.27% in expert count at top-8. Changing the bank shape also changes initialization and load per expert. The early dense layers retain the two existing width-256 shared MLPs. The comparison tests a functional allocation, without estimating deployment speed.

For the dense controls a single SwiGLU replaces both paths in every block. The trainer keeps inactive router bookkeeping but bypasses dispatch. All arms have 36,864 active intermediate units across layers. To keep a static scan shape, pad to 2,048 by zeroing gate, up and down together and verify padding is still zero at each measurement. Exclude padding from norm counts. Width 1,536 matches the three main active MLP matmuls of the unmodified proxy, excluding latent projections, routing and communication. Keep comparisons paired within each family. Device counts differ between the two families.

Use the pooled replay environment from the worktree root. These commands record the launches, including the two failed pilots. Skip the failed pilots for reproduction.

The six MoE arms and the first dense pilot used [d62eb69](https://github.com/marin-community/marin-logbooks/commit/d62eb69734fe9b66a7cb19c583b78675f044ba03). The pilot failed in Newton–Schulz on the singleton mesh. A CPU example reproduced the ambiguous contraction with one logical device and passed with two. [0b948bd](https://github.com/marin-community/marin-logbooks/commit/0b948bd99725425aaa648ded77ef2c704c8314f3) changes only the dense allocation to two GPUs. The second attempt hit a pinned-host parameter buffer mismatch. The dense comparison therefore uses device-resident FP32 parameters and BF16 compute throughout. Treat absolute cross-family differences as descriptive. Neither failed pilot supplies data.

Run IDs correspond to Iris batch coordinators with `-coord` appended and a single training task per coordinator in `cw-us-east-08a`. Results use the existing `$RUN_ROOT/<run>/dev/ablation-<step>.json` convention. Ports below distinguish the actual launches. For each command set up `MARIN_PREFIX`, `REPLAY_ROOT` and `LADDER_CONFIG` as for the pooled controls.

~~~bash
bash logbooks/165-mochi-dead-neurons/fast.sh mda-noshare-s0-1221 0 4096 1 host 3 noshare 5120 37201 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mda-dense-s0-1221 0 4096 1 host 3 dense 5120 37202 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mda-realloc-s0-1221 0 4096 1 host 3 realloc 5120 37203 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mda-sharedonly-s0-1221 0 4096 1 host 3 sharedonly 5120 37204 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mda-noshare-s1-1221 1 4096 1 host 3 noshare 5120 37207 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mda-realloc-s1-1221 1 4096 1 host 3 realloc 5120 37209 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mda-sharedonly-s1-1221 1 4096 1 host 3 sharedonly 5120 37210 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mda-dense-s0-1221b 0 4096 1 host 3 dense 5120 37302 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mda-dense-s0-1221c 0 4096 1 device 3 dense 5120 37402 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mda-densemid-s0-1221c 0 4096 1 device 3 densemid 5120 37405 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mda-denseearly-s0-1221c 0 4096 1 device 3 denseearly 5120 37406 --submit pooled
~~~

[Download the offline architecture explorer](mochi-architecture.html) and open the saved file in a browser. The Full and Proxy tabs use the 48-layer training recipe and the unmodified 24-layer pooled control respectively. The masking interventions above are separate runs.

At step 1,536, both seeds without the early shared branch were worse on intact held-out loss by 0.0108 nats/token. The early routed removal penalty rose from 0.00035 to 0.00250, with a layer-zero fraction below 0.3 of 6.81% versus 4.23% in the baseline. The penalty for removing the remaining shared path in sharedonly was 0.01274. The apparent benefit of reallocating parameters at step 512 had disappeared by step 1,536. Treat these as intermediate observations. See [paired measurements](architecture.md).

### 2026-12-21 — Compare the three model families on the same excerpts

[Download the combined prefix report](prefix-loss.html) and open it locally. Compare pairs the two-seed 5,120-step dropless baseline with Snowball base step 42,150 and the four Mochiko 4K base checkpoints. Each uses the first 32 eligible examples per domain. The proxy crosses +0.01 nats/token at N = 8. All five other base models cross at N = 1. With only layers 0–2 muted, the proxy penalty is 0.00143 and Snowball’s is 0.23409.

The Snowball exports all have 26 layers, a local window of 2,048 and full causal attention at zero-based layers 3, 7, 11, 15, 19, 23 and 25. See the [layer mask](https://github.com/marin-community/marin/blob/6ff93627710d989d02c6f39d5717564158edf46f/lib/levanter/src/levanter/models/snowball.py#L864-L868). Both masks span the full 1,024-token examples. The positional encoding still differs. These measurements cannot isolate how longer attention range affects routing.

All source measurements in both reports are unchanged. The family tabs provide the original 12 groups, all 168 evaluated model states, paired errors and a single CSV. The combined comparison excludes the separate architecture interventions. Verified all groups, the shared 64-excerpt and full 128-excerpt options, keyboard selection and 17,832 CSV rows in offline Chromium on desktop and mobile.

Compare now opens at N = 0–26. Fraction places each measurement at N divided by that model’s depth. For a selected percentage the table and markers use the nearest whole layer count and show the actual fraction, rounding half layers up. At 50%, the loss penalties are 0.07307 for the 24-layer proxy and 1.74679 for 26-layer Snowball. Dividing by depth aligns positions and leaves the models’ different training histories and intact quality unchanged.

The independent y-axis control divides the observed difference at N by the difference at full depth, on the same domain and model. At half depth, the proxy reaches 18.2% of its full penalty versus 54.4% for Snowball and 76.3%, 80.0%, 60.8% and 46.2% for Mochiko d512 through d1536. The denominator ranges from 0.40048 to 3.21353 nats/token. Normalization lets us compare the shape of the curves while hiding this scale difference. Prefix interventions interact, so these ratios cannot allocate credit to individual layers. The table retains paired document errors in nats/token. The rings still refer to the original +0.01 nats/token threshold.

### 2026-12-21 — Architecture comparison at 5,120 steps

[Per-seed loss differences, ablations and norm counts](architecture.md) · [Layer profiles](architecture-comparison.png)

The same two-seed dropless controls underlie all MoE comparisons. We reused their recorded losses and compared mean per-document differences across the same 128 excerpts. The error bars reflect variation across documents at fixed weights. With two seeds, a difference that changes sign between seeds is weak evidence of a training benefit.

**The shared path contributes to early routing weakness.** Without shared experts in layers 0–2, the layer-zero fraction below norm 0.3 fell from 51.1% to 24.9% and from 43.3% to 27.1%. Muting those three routed outputs cost 0.00780 and 0.00037 nats/token, up from 0.00277 and approximately zero. One seed drives most of the functional change. Early shared computation appears to compete with routing, yet routing can still be almost dispensable when it is the only MLP path. Removing the shared branch also reduces active computation. The intact loss difference of +0.00229 varied in sign, so the 1,536-step quality disadvantage did not persist reliably.

**Moving early routed capacity deeper was competitive.** Leaving only the two shared MLPs in layers 0–2 cost +0.00462 on average. Giving each later layer 440 experts brought the difference from the original model to −0.00059. Both seeds favored reallocating over simply omitting experts, by 0.00052 and 0.00988. The two seeds disagreed on which layout beat the original model. A larger, physically compact implementation would need to demonstrate actual throughput or memory savings.

**Low norms also arise in dense MLPs.** In the uniform dense model, 50.98% of layer-zero units fell below 0.3. Muting the first three MLPs together raised loss by 0.02085, compared with 0.05072 for 9–11. Individually the first three cost 0.0009, 0.0014 and 0.0132. This is evidence that low norms can emerge without routing. The dense ablation removes the whole MLP. It leaves open how much the low-norm units themselves contribute.

**The width swap gave no reliable reason to narrow the first three MLPs.** Relative to uniform, transferring 512 units per layer from 0–2 to 9–11 changed loss by −0.00685 and +0.01824. The reverse transfer changed loss by −0.00166 and −0.00332, small relative to uncertainty across documents. At widths 1,024, 1,536 and 2,048 the early layers averaged 710, 805 and 945 units at or above 0.3, versus 849, 971 and 1,061 in the middle. Widening either region increased the absolute number above threshold even as the fraction above threshold fell. The experiment couples the two regions, so it cannot estimate the return to widening either one independently.

All 12 runs completed. The 48 summaries passed checks for shape, inactive gradients and padding. No checkpoints were written. Partial neuron masks and a whole-stack ramp remain untested. I would prioritize isolating the shrinkage mechanism over testing a full width ramp.

The remaining three launches used [efba08a](https://github.com/marin-community/marin-logbooks/commit/efba08afbfedccf45e4595e70ba25e27f9dcca2c).

~~~bash
bash logbooks/165-mochi-dead-neurons/fast.sh mda-dense-s1-1221c 1 4096 1 device 3 dense 5120 37408 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mda-denseearly-s1-1221c 1 4096 1 device 3 denseearly 5120 37412 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mda-densemid-s1-1221c 1 4096 1 device 3 densemid 5120 37411 --submit pooled
~~~

### 2026-12-21 — Full Mochi at base step 393,491

[Compare the seven reference curves or open Full Mochi](prefix-loss.html). Download the HTML and open it locally. The CSV export includes all 49 prefix lengths for the 535B base checkpoint, with combined, web and code results.

| Sample | Intact | Δ at 1 | Δ at 3 | Δ at 24 | Δ at 48 | First N at +0.01 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Both | 1.50554 | +0.00094 ± 0.00070 | +0.00200 ± 0.00129 | +0.89723 ± 0.12675 | +2.90371 ± 0.29662 | 6 |
| Web | 2.16889 | +0.00047 ± 0.00092 | +0.00078 ± 0.00100 | +1.06434 ± 0.10908 | +3.19306 ± 0.17359 | 6 |
| Code | 0.84220 | +0.00141 ± 0.00105 | +0.00322 ± 0.00232 | +0.73013 ± 0.21558 | +2.61436 ± 0.55383 | 6 |

Loss is in nats per token. Subtract the intact loss within each document, then average. The ± values are 1.96 standard errors over documents at fixed weights. Crossing +0.01 describes the measured mean. It does not test statistical significance. Use caution with small changes and differences between adjacent prefixes.

We evaluated the BF16 base export after context extension, before SFT and RL. [Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexports%2Fmochi%2Fstep-393491%2F468c3103dd-cpu-20261110-schema3-a1) · `s3://marin-us-east-02a/marin/exports/mochi/step-393491/468c3103dd-cpu-20261110-schema3-a1`. The matched evaluation contains the same first 32 C4 web and 32 Dolma code excerpts as the comparison curves, with 1,023 next-token targets per excerpt. The 262K training stage label refers to the checkpoint. Evaluation context is 1,024.

The [evaluator](https://github.com/marin-community/marin-logbooks/blob/5b302b0dd9728a5f4c36d1332abce11156d573fe/logbooks/165-mochi-dead-neurons/comparison/full_prefix.py) zeros the routed output projection in blocks 0 through N−1. It preserves the shared paths, attention and residuals. It reads each layer once and reuses its all-muted input for every longer prefix. Each shorter prefix then evolves independently, giving 1,224 block calls. In a four-layer CPU check using a synthetic BF16 export, all five sets of per-document losses matched separate forward passes exactly.

Run from the root of [the evaluation revision](https://github.com/marin-community/marin-logbooks/commit/5b302b0dd9728a5f4c36d1332abce11156d573fe) with an Iris identity configured and the data in region. The batch job used four GB200s in cw-us-east-08a. The timed evaluation including weight streaming took 619.6 seconds, excluding job setup. Only losses and progress returned through the logs. There was no checkpoint write.

~~~bash
bash logbooks/165-mochi-dead-neurons/comparison/full_prefix.sh full-prefix-393491-1221
~~~

**Interpretation.** The early penalty is small and measurable on this sample. Both domains first crossed +0.01 at N = 6. The combined penalty rose from 0.00443 at N = 5 to 0.01531 at N = 6. The proxy captures weak early routing, but its crossing comes later relative to depth (8/24 versus 6/48). At half depth the cumulative penalty is 30.9% of the full-stack penalty for Mochi, 18.2% for the proxy and 54.4% for Snowball. The denominator for the proxy is much smaller, 0.40048 versus 2.90371 for Mochi. An absolute threshold therefore captures both scale and shape.

Muting the last routed output after all earlier outputs are already absent lowers loss relative to N = 47. This conditional effect says little about the final layer with its usual inputs. Use isolated ablations for that question. The short-context base result leaves pruning during SFT, RL and long-context inference open.

The offline report passed browser checks at desktop and mobile widths. The export contains 17,979 rows including 147 for full Mochi. Every full-model mean, change and paired error matched the per-document results to the displayed CSV precision.

### 2026-12-21 — Dense controls in the prefix report

Open [the report](prefix-loss.html) locally and select Dense proxy. Prefix, Leave one out and Leave three out use the saved ablations for all three width allocations, four steps and two seeds. Each isolated window starts at the zero-based layer on the x axis. Earlier layers stay intact. Reference curves use uniform width at the same step, seed selection and sample.

Compare includes the uniform dense proxy as a dashed line. MoE curves retain shared experts while the dense intervention removes the entire MLP output. Relative depth and loss normalization leave this difference in place.

On the matched 64 excerpts at 5,120 steps, muting the first three dense MLPs raised loss by 0.02202 nats/token for uniform width, 0.09718 for narrower early layers and 0.03053 for wider early layers. The +0.01 crossing occurred at N = 3, 1 and 2 respectively. The MoE proxy crossed at N = 8. Switching to Full 128 recovers the [architecture study](architecture.md) means. These are two subsets of the same experiment.

The prefix CSV contains 21,579 rows. Either isolated view exports all 6,624 dense window rows with the start and width specified. The original 17,979 prefix rows were unchanged. We checked all 10,224 added rows against the per-document losses and tested the controls in offline Chromium at desktop and mobile widths. No retraining or checkpoint reads were needed.

### 2026-12-21 — Restrict the active comparison to dropless proxy training

**Evidence correction.** The old prefix report combined 64 original proxy checkpoints and four finite-capacity controls with the dropless study. Dropless evaluation leaves training-time assignment drops in their learning histories. Exclude that original sweep and the four controls from current inference, figures and CSV exports. Treat earlier conclusions about treatments measured only with those recipes, including the neuron continuations, as historical until they replicate. The older notebook entries preserve what ran. Retire the timing and accelerated screens. The capacity-only intervention maps to the unlimited pooled baseline. The two newer finite-capacity controls have existing dropless matches. Mochi, Snowball and Mochiko remain frozen references with their own training recipes.

The [prefix report](prefix-loss.html) and [isolated windows](isolated-loss.html) now retain the eight dropless MoE proxy recipes with 64 step evaluations. The dense study and frozen references are unchanged. We checked browser controls and CSV exports offline. The exports contain 14,361 prefix rows and 6,924 isolated comparison rows.

**Five-seed plan.** Use seeds 0–4, at 5,120 steps with pooled dispatch, preserving all existing dropless matches. Add the joint attention and gain intervention, shallow supervision, per-expert radii, Adam and Muon without projection. Carry over the three architecture changes and three dense controls. Start four continuations from a common dropless state per seed. Compare intact loss with paired seeds and report treatment effects by seed. Keep post-training and production models out of this campaign.

The first seven jobs used [5c3b897](https://github.com/marin-community/marin-logbooks/commit/5c3b897f3a90f26c266295e9ccb510fdc3d2a273) and the pooled replay environment above. Each used one four-GB200 worker at batch priority. Only inline evaluation summaries are retained.

~~~bash
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-aux-s0-1221 0 4096 1 host 3 aux 5120 38202 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-aux-s1-1221 1 4096 1 host 3 aux 5120 38205 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-both-s0-1221 0 4096 1 host 3 both 5120 38201 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-both-s1-1221 1 4096 1 host 3 both 5120 38204 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-muon-s0-1221 0 4096 1 host 3 muon 5120 38207 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-per-s0-1221 0 4096 1 host 3 per 5120 38203 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-per-s1-1221 1 4096 1 host 3 per 5120 38206 --submit pooled
~~~

### 2026-12-21 — Branch at step 5,120 without writing checkpoints

The dropless baseline runs to 5,120 in each seed. Copy the FP32 master weights, model, optimizer and pending router state in memory, then advance all four paths on each of the same next 300 batches. The original state continues unchanged. The other paths split a donor, shrink fixed indices, or apply the same shrink and then enforce a minimum joint norm of 0.3 on those indices after each optimizer step. Use the same eligibility and perturbation rules as the earlier run, on layers 0 and 12. Recompute eligibility on the new FP32 baseline. Score both ways of folding split pairs, fixed-index masks and routing ablations after one step and after 300. This avoids starting from the old capacity-limited checkpoints. Keep only summaries. The step 5,120 measurements from these jobs supply the baseline for seeds 2–4. Preserve the existing baselines for seeds 0–1 in training comparisons and use the same-job unchanged continuations for every neuron intervention.

A small CPU check on two logical devices exercised donated training states for all four branches, the norm floor and the donor and copy folds. The per-step failure check now covers the new job prefix too. We will verify the first seven jobs using the unlimited dispatch configuration and sampled counts. Score changes on all 128 excerpts, with a separate matched 64-excerpt view.

Planned remaining launches from the root of this revision, each through the batch-only launcher in the same regional replay environment. The first two seeds reuse all prior dropless treatments. The commands include five fresh baseline trajectories needed for the continuations. The scheduler reserves 2 devices for dense jobs and 4 for MoE jobs, counting pending coordinators and workers once each per run, keeping total allocations strictly below 32.

~~~bash
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-branches-s0-1221 0 4096 1 host 3 branches 5420 38301 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-adam-s0-1221 0 4096 1 host 3 adam 5120 38302 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-branches-s1-1221 1 4096 1 host 3 branches 5420 38303 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-muon-s1-1221 1 4096 1 host 3 muon 5120 38304 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-adam-s1-1221 1 4096 1 host 3 adam 5120 38305 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-branches-s2-1221 2 4096 1 host 3 branches 5420 38306 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-local16-s2-1221 2 4096 1 host 3 local16 5120 38307 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-gain-s2-1221 2 4096 1 host 3 gain 5120 38308 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-ns10-s2-1221 2 4096 1 host 3 ns10 5120 38309 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-bias-s2-1221 2 4096 1 host 3 bias 5120 38310 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-wide-s2-1221 2 4096 1 host 3 wide 5120 38311 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-adamh-s2-1221 2 4096 1 host 3 adamh 5120 38312 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-adamh16-s2-1221 2 4096 1 host 3 adamh16 5120 38313 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-noshare-s2-1221 2 4096 1 host 3 noshare 5120 38314 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-sharedonly-s2-1221 2 4096 1 host 3 sharedonly 5120 38315 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-realloc-s2-1221 2 4096 1 host 3 realloc 5120 38316 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-dense-s2-1221 2 4096 1 device 3 dense 5120 38317 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-densemid-s2-1221 2 4096 1 device 3 densemid 5120 38318 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-denseearly-s2-1221 2 4096 1 device 3 denseearly 5120 38319 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-both-s2-1221 2 4096 1 host 3 both 5120 38320 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-aux-s2-1221 2 4096 1 host 3 aux 5120 38321 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-per-s2-1221 2 4096 1 host 3 per 5120 38322 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-muon-s2-1221 2 4096 1 host 3 muon 5120 38323 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-adam-s2-1221 2 4096 1 host 3 adam 5120 38324 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-branches-s3-1221 3 4096 1 host 3 branches 5420 38325 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-local16-s3-1221 3 4096 1 host 3 local16 5120 38326 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-gain-s3-1221 3 4096 1 host 3 gain 5120 38327 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-ns10-s3-1221 3 4096 1 host 3 ns10 5120 38328 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-bias-s3-1221 3 4096 1 host 3 bias 5120 38329 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-wide-s3-1221 3 4096 1 host 3 wide 5120 38330 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-adamh-s3-1221 3 4096 1 host 3 adamh 5120 38331 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-adamh16-s3-1221 3 4096 1 host 3 adamh16 5120 38332 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-noshare-s3-1221 3 4096 1 host 3 noshare 5120 38333 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-sharedonly-s3-1221 3 4096 1 host 3 sharedonly 5120 38334 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-realloc-s3-1221 3 4096 1 host 3 realloc 5120 38335 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-dense-s3-1221 3 4096 1 device 3 dense 5120 38336 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-densemid-s3-1221 3 4096 1 device 3 densemid 5120 38337 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-denseearly-s3-1221 3 4096 1 device 3 denseearly 5120 38338 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-both-s3-1221 3 4096 1 host 3 both 5120 38339 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-aux-s3-1221 3 4096 1 host 3 aux 5120 38340 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-per-s3-1221 3 4096 1 host 3 per 5120 38341 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-muon-s3-1221 3 4096 1 host 3 muon 5120 38342 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-adam-s3-1221 3 4096 1 host 3 adam 5120 38343 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-branches-s4-1221 4 4096 1 host 3 branches 5420 38344 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-local16-s4-1221 4 4096 1 host 3 local16 5120 38345 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-gain-s4-1221 4 4096 1 host 3 gain 5120 38346 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-ns10-s4-1221 4 4096 1 host 3 ns10 5120 38347 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-bias-s4-1221 4 4096 1 host 3 bias 5120 38348 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-wide-s4-1221 4 4096 1 host 3 wide 5120 38349 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-adamh-s4-1221 4 4096 1 host 3 adamh 5120 38350 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-adamh16-s4-1221 4 4096 1 host 3 adamh16 5120 38351 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-noshare-s4-1221 4 4096 1 host 3 noshare 5120 38352 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-sharedonly-s4-1221 4 4096 1 host 3 sharedonly 5120 38353 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-realloc-s4-1221 4 4096 1 host 3 realloc 5120 38354 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-dense-s4-1221 4 4096 1 device 3 dense 5120 38355 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-densemid-s4-1221 4 4096 1 device 3 densemid 5120 38356 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-denseearly-s4-1221 4 4096 1 device 3 denseearly 5120 38357 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-both-s4-1221 4 4096 1 host 3 both 5120 38358 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-aux-s4-1221 4 4096 1 host 3 aux 5120 38359 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-per-s4-1221 4 4096 1 host 3 per 5120 38360 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-muon-s4-1221 4 4096 1 host 3 muon 5120 38361 --submit pooled
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-adam-s4-1221 4 4096 1 host 3 adam 5120 38362 --submit pooled
~~~

### 2026-12-21 — Five-seed campaign in progress

The [branching revision](https://github.com/marin-community/marin-logbooks/commit/88539b1b953876d158599c418aab167c88fd1a94) contains the exact remaining launch commands. The scheduler counts a queued coordinator against its full worker request until the job ends. It admits at most 30 GPUs, including two-GPU dense workers. The first seven reruns all reported zero drops at steps 512 and 1,536.

The [prefix report](prefix-loss.html) and [isolated windows](isolated-loss.html) now include the earlier two-seed dropless architecture arms. Under Mochi proxy, Architecture shows where disabling a training path forces the first three points to vanish. The reference models and controls are unchanged. Both reports passed offline browser checks, including the matched means and errors for each selected seed. The earlier isolated report retained a stale sentence about finite capacity after those curves were removed. This version corrects the caption.

### 2026-12-21 — How much of the curve repeats across seeds?

The [prefix report](prefix-loss.html) and [isolated windows](isolated-loss.html) now overlay thin seed traces on each bold proxy mean. Each seed uses its own intact loss on the same excerpts. Single-seed views show document uncertainty. The prefix report’s **Right plot → Shape %** divides each seed's penalty by its own N = 24 penalty and averages those percentages. The reported gap is the largest difference between seeds at any one N. Both crossing counts use the first measured point to reach the threshold. Noise near a threshold can move that point even when the rest of the curve agrees. Compare stays fixed at seeds 0 and 1 for the two proxy baselines.

At step 5,120 on all 128 excerpts, both original MoE baseline seeds reach +0.01 nats/token at N = 8. They reach half of their respective full penalties at N = 16 and 17, and the widest gap between their normalized curves is 3.4 percentage points at N = 12. Uniform dense now has three seeds. They first cross +0.01 at N = 4, 3 and 2, and reach halfway at N = 21, 17 and 20. Their widest gap is 17.2 points at N = 12. The third dense seed reaches a larger full penalty of 0.942 versus 0.780 and 0.753. These are descriptive checks. A range can widen simply because we add more seeds, and dense ablations remove the whole MLP while MoE ablations remove only the routed path.

The new two-seed runs for local attention plus gain, shallow supervision and a separate radius per expert are now included. Their first +0.01 crossings are respectively 7/8, 9/8 and 9/9. All six reach 50% at N = 16. The five-seed study continues.

### 2026-12-21 — Third seed and neuron continuations

The [prefix report](prefix-loss.html) includes all 19 proxy configurations with at least two seeds each, plus three seeds for each continuation. The [isolated report](isolated-loss.html) includes all 16 MoE training configurations. Seed changes affect training data order and initialization. The 128 validation excerpts stay fixed. Treat comparisons across differing seed counts as descriptive.

- Baseline seeds 0/1/2 cross +0.01 at N = 8/8/9. Temporary local attention crosses at 7/8/7. At N = 9, the respective penalties are 0.0235/0.0175/0.0149 and 0.0490/0.0267/0.0504 nats/token. The first three remain weak in both. Layer-0 fractions below norm 0.3 fall from 51/43/51% to 14/16/17%.
- After 300 steps all 30,044 copies in layer 0 and 8,881 in layer 12 remain at or above norm 0.3. The split arm beats its matched in-memory control by 0.00058/0.00019/0.00007 nats/token. Folding the pair back onto one member changes loss by less than 0.0001 in either direction in every case. Survival is clear. The evidence for useful additional capacity is weak. These controls use fresh baseline trajectories, so compare within a fork.
- The Adam run without projection at seed 0 took 613 seconds between the step 3,072 update and probe log. Seed 1 took 13 seconds. The cause of the delay is unclear. Both runs completed all four evaluations. Seed 0 reached step 5,120 with intact loss 3.79684.

### 2026-12-21 — Hardware validation in progress

Repeat the GB200 baseline for seeds 0/1 and local attention and AdamH for seed 0 on four H100s apiece. The Hopper implementation uses ring routing with unrestricted assignments and the Sonic evaluation kernel. Match all 128 excerpts and the full training recipe per seed. These repeats do not count as additional seeds. Both 16-step smoke tests completed with zero drops.

Before pooling any new treatment runs, require matched absolute differences of at most 0.020 nats/token for intact loss, 0.005/0.020/0.050 at N = 3/9/24, 0.05 RMSE for curves divided by their own full penalties, two layers at the +0.01 crossing, and 10 percentage points for layer 0 below 0.3. Require the absolute mean signed intact shift to be at most 0.010, a larger N = 9 penalty under local attention than AdamH, and at least 10 percentage points less layer-0 death under local attention than baseline. This is a check on reproducing the phenomenon. Small loss contrasts still need a control on the same hardware.

### 2026-12-21 — Does depth alone extend the weak region of a dense model?

Train five seeds of a uniform 48-layer d512 model with the 24-layer dense control's 1,536 active SwiGLU units per block. Both use the same 2,048-wide padded kernel. Keep batch size 8, length 4,096, optimizer, replay recipe, attention pattern, seed and 5,120-step stopping point fixed. Extra depth increases parameters and training compute. Each seed uses two GB200s with no model saves.

Compare the first eighth of each stack on 128 fixed excerpts. Compute Δ6/Δ48 at 48 layers and Δ3/Δ24 at 24 layers per seed. A repeated drop below 1% with small isolated penalties would strengthen the case for weak early dense layers. Check absolute penalties, isolated single MLPs and triples, where later layers matter, and the fraction of active units below 0.3. A doubling of the first N at +0.01 with a stable fractional profile would be consistent with a simple stretch. MoE ablations keep the shared path, so even a shape match alone cannot identify a common mechanism.

~~~bash
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-dense48-s0-1221 0 4096 1 device 3 dense 5120 38400 --submit pooled 48
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-dense48-s1-1221 1 4096 1 device 3 dense 5120 38401 --submit pooled 48
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-dense48-s2-1221 2 4096 1 device 3 dense 5120 38402 --submit pooled 48
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-dense48-s3-1221 3 4096 1 device 3 dense 5120 38403 --submit pooled 48
bash logbooks/165-mochi-dead-neurons/fast.sh mdu-dense48-s4-1221 4 4096 1 device 3 dense 5120 38404 --submit pooled 48
~~~

### 2026-12-21 — H100 validation and decision

The four validation runs completed 5,120 steps each on four H100s per run with zero dropped assignments. Workers took 28–30 minutes. The same 128 Paloma excerpts are evaluated at 512, 1,536, 3,072 and 5,120 steps. The pretraining recipe reads the same Harrier replay sample through CoreWeave's caching endpoint. No dataset or checkpoint copies were made.

Differences below are H100 minus the original GB200 proxy at step 5,120. Shape error is the RMSE of the 25 cumulative penalties, each divided by its own N = 24 penalty. Norm changes are in percentage points. All loss columns are nats per token.

| Treatment, seed | Intact | Δ3 | Δ9 | Δ24 | Shape RMSE | Layer 0 below 0.3 | Change in crossing N |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline, 0 | +0.00078 | −0.00244 | −0.00389 | −0.00921 | 0.00814 | −11.57 | 0 |
| Baseline, 1 | +0.01485 | +0.00016 | −0.00153 | −0.00707 | 0.00767 | −3.17 | 0 |
| Temporary local attention, 0 | −0.01065 | +0.00026 | −0.00321 | −0.00970 | 0.00772 | −0.52 | 0 |
| AdamH, 0 | −0.00166 | −0.00001 | +0.01288 | −0.01299 | 0.04148 | +0.28 | −1 |

**One criterion failed.** The 11.57-point shift in baseline seed 0 exceeded the 10-point tolerance. The absolute mean signed intact shift was 0.00083. All curve and contrast checks passed. In an additional comparison, the repeat GB200 baseline used for the neuron continuations gave 39.14% below threshold on that seed, versus 39.51% on H100 and 51.08% on the original GB200. This 11.94-point GB200 spread covers the observed discrepancy. The repeat used the later training revision, so this check cannot isolate numerical noise from revision effects. The averages across layers 0–2 were 37.20%, 37.39% and 38.37% respectively.

**Decision.** Proceed with matched H100 blocks for MoE seeds 3 and 4. Each has its own H100 baseline. Report the original failed criterion and keep hardware identifiable. Seeds 0–2 use GB200s. Hardware and seed are confounded across these blocks. Use paired differences within seeds and check consistency by hardware before interpreting small effects. Dense models and all four continuations stay on GB200s. The new H100 runs supersede the earlier planned GB200 treatment launches at seeds 3 and 4. Validation repeats never increase the seed count.

Use the same replay variables as the GB200 runs. The H100 command takes run name, seed, treatment, steps, port and GPU count. Run without the final submission flag to inspect the configuration. The validation run IDs are `mdh-{base-s0,base-s1,local16-s0,adamh-s0}-1221`. The 32 assigned runs use these commands at batch priority, four H100s each, with no persistent model weights.

~~~bash
port=39301
for seed in 3 4; do
  for arm in base local16 gain ns10 bias wide adamh adamh16 both aux per muon adam noshare sharedonly realloc; do
    bash logbooks/165-mochi-dead-neurons/fast_h100.sh "mdh-${arm}-s${seed}-1221" "$seed" "$arm" 5120 "$port" 4 --submit
    port=$((port + 1))
  done
done
~~~

### 2026-12-21 — Five seeds separate loss of contribution from neuron shrinkage

The [paired results](five-seeds.md) cover 16 MoE configurations, four dense configurations and four 300-step continuations at five seeds each. The [prefix curves](prefix-loss.html) and [isolated windows](isolated-loss.html) show the mean and individual seeds. In Compare the two proxy anchors still use their first two seeds and the same 64 excerpts as the frozen models. Use the other tabs for all five seeds on 128 excerpts. Earlier experiments with token drops have no weight in these results.

**Where does the MLP work happen?** The five GB200 baselines that start the continuations also support a direct comparison of the two paths. Before editing any weights, muting both paths at layers 0–2 costs 0.02970 nats/token, close to the uniform dense penalty of 0.03239. The shared path alone accounts for most of the early sensitivity. The ordering reverses at 9–11 and 12–14 in every seed. The main MoE grid uses different baseline realizations for four seeds, which is why its routed penalty of 0.00134 differs from 0.00021 in the joint check. Training without the early shared path raises the first-three routed penalty in all five pairs, by 0.00292 on average. Shared experts appear to absorb some early work. The remaining small penalty still needs an explanation.

**What did depth change?** The uniform 48-layer model reaches +0.01 nats/token at N = 1 or 2 in every seed. None passes the proposed first-eighth screen. Seed 4 has a large penalty when muting six MLPs jointly, with a smaller penalty after muting seven. Single-layer masks miss this joint sensitivity. Deprioritize a deeper dense sweep. A more informative comparison would control active compute while moving early capacity between shared and routed paths.

**What affects the count?** At step 1,536 the mean gain in layer 0 is already 0.225 and only 4.1% of neurons are below 0.3. The count reaches 46.0% by step 5,120. Ten Newton–Schulz iterations cut this to 0.1%, and unit gain cuts it to 7.6%. Neither setting makes muting routed outputs 0–2 costly. Ten iterations and temporary local attention with unit gain each raise the N = 9 penalty on all five pairs. Ten iterations improved intact loss in four pairs. Check this at matched compute and on new documents before drawing a quality conclusion. The wider routed input does not move the mean crossing earlier.

**What survives?** The donor supplied its gate and up vectors. The pair kept 51% and 49% of its down vector, overwriting the old low-norm unit. After 300 steps all 49,006 copies at layer 0 and 17,712 at layer 12 were above the counting threshold. The split beats the unchanged continuation by 0.00031 nats/token on average. All five pairs favor the split, with the small improvement concentrated in code. Merging the two down vectors back onto either member, one layer at a time, has no clear cost. Defer full-model rehydration until a longer continuation on independent documents shows both a reproducible improvement and a penalty for merging.

**Provenance.** The d512 depth extension uses revision `b08d2b555cd`. The hardware validation and replication commands are recorded above. One H100 job, `mdh-per-s3-1221`, failed with a rank-zero segmentation fault. The replacement below contributes all four observations for that run. No measurements from the failed attempt or hardware validation repeats enter the means. The unprojected Adam seed 0 GB200 worker stalled during evaluation and recovered without a restart. We retained it.

~~~bash
bash logbooks/165-mochi-dead-neurons/fast_h100.sh mdh-per-s3-1221r1 3 per 5120 39333 4 --submit
~~~

The expansion used about 59.81 GB200-hours across 44 workers and 74.44 H100-hours across 39 workers, including smoke tests, validation and the failed attempt. These estimates multiply each worker’s start-to-finish time by its GPU count. They exclude earlier runs reused in the grid. No new model checkpoints were stored.

We checked all 440 selected evaluation summaries for unique run and step identities, 128 finite losses per mask and zero reported drops. When the per-expert seed 4 finished before seed 3, an offline browser check caught an indexing error in the isolated seed selector. The corrected selector uses the actual seed ID. Both reports passed desktop and mobile checks with all five seeds.

### 2026-12-21 — Where does the prefix curve bend?

The [prefix](prefix-loss.html) and [isolated](isolated-loss.html) reports now show the baseline architecture and training recipe. The MoE proxy has 24 layers of width 512. It selects eight of 384 routed experts per token and keeps two shared experts active. Opening the architecture panel shows attention, MLP dimensions, training length and links to the implementation. Browser checks on desktop and mobile produced identical CSVs before and after this change.

**Two different questions.** How many routed outputs can we mute before mean loss rises by 0.01 nats/token? How far into the stack does the slow initial rise extend relative to the rest of the curve? The first is an absolute cutoff. For the second, we tried a descriptive fit after seeing the curves.

Fit the mean cumulative penalty at every integer N with `a × max(0, N − k)`. For each integer k from zero through depth minus two, compute the least-squares slope through the origin, then pick the k with the smallest sum of squared errors. Fit all points with equal weight. Error below is the root mean square residual divided by the observed full-stack penalty. The straight-line comparison fixes k at zero. The fit deliberately approximates the shallow initial slope by zero. Its bend gives a rough description of the curve and cannot identify a dispensable set of layers.

| Model or intervention | First N ≥ +0.01 | Fitted k | Error | Straight-line error |
|---|---:|---:|---:|---:|
| Mochi base, 48 layers | 6 | 16 | 3.5% | 15.5% |
| MoE baseline, 24 layers | 8 | 9 | 2.0% | 15.8% |
| Temporary local attention | 7 | 7 | 2.0% | 13.4% |
| Ten Newton–Schulz iterations | 7 | 8 | 2.6% | 14.8% |
| Half balancing bias | 7 | 9 | 2.2% | 15.1% |
| AdamH | 10 | 7 | 10.2% | 17.7% |
| Uniform dense, 24 layers | 2 | 7 | 7.3% | 10.2% |
| Uniform dense, 48 layers | 1 | 13 | 8.8% | 9.7% |
| Snowball base, 26 layers | 1 | 0 | 5.4% | 5.4% |

Frozen models use 64 excerpts. Proxies use the five-seed mean on 128 excerpts at step 5,120. The MoE baseline still gives k = 9 on the same 64 excerpts as the frozen models, including with just the two seeds in Compare. Dense ablations remove the whole MLP. MoE ablations remove only routed outputs.

- Mochi goes from +0.00443 at N = 5 to +0.01531 at 6. The proxy goes from +0.00687 at 7 to +0.01190 at 8. The fitted bends occur at similar fractions of depth, 16/48 and 9/24. The five proxy seeds give 9, 9, 9, 9 and 10. Limiting the fit to the first three quarters of the stack gives 16 and 10. A later bend than the absolute cutoff is consistent with a small positive slope early on.
- Temporary local attention shifts the fitted bend most among the three interventions that cross at 7. Halving the bias produces individual crossings of 8, 5, 8, 5 and 3, yet k = 9 on every seed. On the shared 64 excerpts its mean crosses at 6. AdamH changes the late curve substantially and the simple fit misses the late plateau.
- The dense 24-layer fit varies from 3 to 9 across seeds and moves to 3 when fit through three quarters of the stack. At 48 layers, fitting through three quarters moves k from 13 to 0. The dense curves provide little support for a reproducible long flat prefix. All four Snowball checkpoints and all 20 Mochiko checkpoints cross the fixed threshold at N = 1 and give fitted bends of 0 or 1.
- This check uses cumulative interventions. The incremental cost of the next layer depends on every earlier removal. Use isolated windows for questions about the value of a particular middle layer.

### 2026-12-21 — Collect matched routed, shared and joint sweeps

Do the shared and routed MLP paths trade places smoothly with depth? The old shared and joint measurements cover three windows. Collect every contiguous three-layer window and every prefix on the same 1,024-token Paloma excerpts, with attention and residuals intact. A joint mask zeroes both outputs directly. Additivity is an empirical question. Compute the effect of a window after a prefix by differencing two prefixes with the same path selection.

Use five fresh 24-layer d512 controls because the prior runs saved summaries without model weights. Report these baselines separately from earlier runs. Use the existing GB200 replay environment with four GPUs per job. Measure the 128 excerpts at 512, 1,536, 3,072 and 5,120 updates. For full Mochi use the 64 matched excerpts, the same BF16 step 393491 export, four GB200s and a single in-region pass. Run at batch priority with at most 24 GB200s in this sweep. Keep summaries only.

~~~bash
for seed in 0 1 2 3 4; do
  bash logbooks/165-mochi-dead-neurons/fast.sh "mdu-paths-s${seed}-1221" "$seed" 4096 1 host 3 base 5120 "$((39500+seed))" --submit pooled
done
bash logbooks/165-mochi-dead-neurons/comparison/full_prefix.sh full-paths-393491-1221
~~~

For each path, the streamed evaluator branches from the longest muted prefix and starts a fresh three-layer window from the intact state at each eligible layer. Window 0–2 reuses prefix 3. The full run requires 280 distinct masks including intact. A six-layer synthetic BF16 CPU check found exact agreement on eight sequences across all 28 masks between the streaming evaluator, the inline proxy scorer and separate full forward passes.

### 2026-12-21. Stronger temporary local attention, whole-block supervision and redistribution

Can changing early training increase reliance on the routed path after the intervention ends? Does allocating fewer experts to the first eight layers improve quality at fixed parameter count? The primary measure is intact held-out loss at step 5,120. Pair five seeds by hardware with the fresh GB200 path baselines for seeds 0–2 and H100 base for seeds 3–4. Report individual differences, web and code, and whether the direction holds across seeds. An earlier +0.01 crossing or fewer small neurons alone would be insufficient. The earlier H100 controls include routed curves and selected shared and joint windows. Use the fresh five GB200 controls for the complete descriptive path profiles. All runs use 24 layers, d512, a 256-wide latent, top eight, two shared experts, 4,096 tokens × eight examples, uncapped routing, MuonH and identical replay seeds. The jobs retain evaluation summaries only.

Two variants separate depth and duration. Compare each with the previous layer-0 window of 16 for 256 updates and the unchanged baseline. `local3` extends this to layers 0–2. `local1k` extends the layer-0 intervention to 1,024 updates. Global layers retain full causal attention. Evaluation always uses the standard 2,048 local window, including the step-512 probe in the longer arm.

~~~bash
for variant in local3 local1k llal shift128; do
  case "$variant" in
    local3) port=39510 ;;
    local1k) port=39520 ;;
    llal) port=39530 ;;
    shift128) port=39540 ;;
  esac
  for seed in 0 1 2; do
    bash logbooks/165-mochi-dead-neurons/fast.sh "mdu-$variant-s$seed-1221" "$seed" 4096 1 host 3 "$variant" 5120 "$((port+seed))" --submit pooled
  done
  for seed in 3 4; do
    bash logbooks/165-mochi-dead-neurons/fast_h100.sh "mdh-$variant-s$seed-1221" "$seed" "$variant" 5120 "$((port+seed))" 4 --submit
  done
done
~~~

Run only the reviewed variants at each pin, in waves of at most seven concurrent GB200 jobs, including those in the queue. The first pin implements the two local variants.

The second pin implements all four variants. The two additional changes are separate experiments.

* `llal` supervises the output of the whole first block. An independent RMSNorm and the shared prediction matrix give a token loss with auxiliary gradients stopped at the matrix. Its coefficient is 0.1 × max(1 − completed_steps / 512, 0). Evaluation omits the auxiliary. This adapts the [lower-layer loss](https://arxiv.org/pdf/2612.17604#page=4) to this proxy and applies the training recipe’s log-sum-exp penalty. The previous shallow intervention used a fixed coefficient, a shorter schedule and an attention-only tap. Their difference cannot isolate tap position.
* `shift128` physically allocates 128 experts to layers 0–7 and 512 to layers 8–23 in two stacks. This preserves 9,216 slots, all router parameters by count, and eight routed selections per token. Each early expert now receives three times the assignments in expectation under balanced routing, each later one receives three quarters. The stack split can affect throughput. Normalize low-norm counts by 32,768 neurons per early layer and 131,072 per later layer. Earlier `realloc` suppressed routed computation in the first three layers with a uniform 440-expert allocation and is a different comparison.

CPU checks cover the attention schedule, post-block loss and gradient paths, the parameter and FLOP budgets, grouped bias updates, MuonH normalization and masks crossing the boundary between layers 7 and 8. Test the first allocation seed in training before expanding to the other seeds.

### 2026-12-21. The proxy captures weak routed outputs but misses the joint ablation

[Prefix plots](prefix-loss.html) and [isolated plots](isolated-loss.html) include three paths. Open the HTML locally, select Full Mochi or the MoE proxy MLP paths, then toggle the lines. The Paths CSV includes all three interventions and paired document uncertainty. Source pin `7e3465fde65`. All five training replays and the full checkpoint evaluation succeeded in 8.82 allocated GB200-hours including setup. The replay jobs ran for 23–25 minutes apiece. No assignment drops were recorded.

Held-out loss increase in nats/token for the first three layers, with attention and residuals intact. Half-widths are 1.96 paired document SE, averaging seeds within each document. These intervals exclude training variability.

| Model | Excerpts | Mute routed | Mute shared | Mute both |
|---|---:|---:|---:|---:|
| Full Mochi base 393491 | 64 | +0.00136 ± 0.00138 | +0.01935 ± 0.00620 | +1.44220 ± 0.13607 |
| Five fresh GB200 replays, step 5120 | 128 | +0.00080 ± 0.00025 | +0.02778 ± 0.00168 | +0.02978 ± 0.00186 |
| Same replays on matched subset | 64 | +0.00088 | +0.02822 | +0.03032 |

On full Mochi all 64 excerpts incur a joint penalty. Muting routed outputs when shared outputs are already absent costs an additional 1.423 nats/token. With shared outputs present it costs only 0.00136. The corresponding contrast in the proxy is 0.00201 versus 0.00080. The full-model interaction could reflect downstream failure on unusual hidden states. A small routed-only penalty provides weak evidence about what the routed path can do when other paths change.

Full Mochi is strikingly nonmonotonic. Muting the shared path in layer 0 alone costs 1.17467. Extending that mask to layer 1 reduces the cost to 0.01971. Joint penalties at N = 1, 2 and 3 are 6.52071, 2.87759 and 1.44220. Test layer 1 in isolation and inspect residual outliers before interpreting this as compensation. The streamed and independent forward passes agreed on a small synthetic CPU model. The full sweeps use BF16, with a maximum absolute difference of 0.00066 in mean loss across the 49 overlapping intact and routed points against the prior pass. Both passes first cross +0.01 at six.

In the replays, the mean routed penalty at N = 8 is 0.009986, barely under the 0.01 cutoff. Individual first crossings are 9, 9, 8, 6 and 9. The earlier grid had 8, 8, 9, 8 and 8. Treat a one-layer movement cautiously. The isolated windows are more consistent. All five replays rely more on shared outputs in layers 0–2 and more on routed outputs for every three-layer window starting from 6 through 19. At layers 9–11, the final routed and shared penalties are 0.02871 and 0.01022. The same ordering is visible by step 1,536 (0.02023 and 0.00426). This is a depth comparison within a checkpoint. It does not show the same layers switching roles during training.

The stronger interventions use `e9a049618ee` for the first local seeds (0, 3, 4) and `fda373f5831` for the remaining seeds and both other families. Thirteen focused tests passed on the integrated source. The initial combined test invocation forced four CPU devices on two one-device attention fixtures. Running the tests with their declared device scopes resolved that harness error.

### 2026-12-21. Three layers of temporary local attention move the elbow

**Result.** With a 16-token window in layers 0–2 for the first 256 steps, every seed first crosses +0.01 at one or two muted routed layers. Controls cross at eight or nine. The intervention increased the penalty for muting layers 0–2 in every seed, by 0.01537 ± 0.00681 nats/token on average. Four times as long in layer 0 alone had little effect on that penalty. The three-layer arm changed intact loss by −0.00486 ± 0.01110, a smaller and less consistent effect. No intervention established a quality improvement on this sample.

**Reading the tables.** At step 5,120, score 64 web and 64 code excerpts with 1,023 targets each. All loss values are nats/token. Δ3 and Δ9 are costs of muting a path in the indicated prefix relative to the same intact model. First N uses the mean routed penalty before rounding. The second table gives treatment minus control on intact loss, where negative favors treatment. The approximate 95% intervals use paired seed differences, a Student t multiplier with four degrees of freedom and fixed documents. Treat them as descriptive given the small sample and multiple comparisons.

The matched comparison pairs GB200 seeds 0–2 with the fresh path replays and H100 seeds 3–4 with the original H100 base. The complete baseline path plots use all five GB200 replays because the H100 controls lack some masks. This explains the small difference in baseline Δ3. Use the Run selector in the MLP paths plots of [prefix loss](prefix-loss.html) and [isolated loss](isolated-loss.html) for the new treatments. The earlier routed grid includes the prior layer-0 intervention. Its comparison here uses the new matched controls.

| Run | Intact | Paired Δ intact | Routed Δ3 | Routed Δ9 | First N | N by seed | L0 below 0.3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched control | 3.68454 | — | 0.00094 | 0.01724 | 9 | 9, 9, 8, 8, 8 | 44.1% |
| Layer 0 × 256, prior | 3.68195 | -0.00259 ± 0.00735 | 0.00085 | 0.04013 | 7 | 7, 8, 7, 7, 9 | 17.6% |
| Layers 0–2 × 256 | 3.67967 | -0.00486 ± 0.01110 | 0.01632 | 0.09837 | 2 | 2, 2, 1, 2, 2 | 26.2% |
| Layer 0 × 1,024 | 3.68267 | -0.00187 ± 0.01312 | 0.00120 | 0.06119 | 7 | 7, 7, 7, 6, 7 | 18.1% |
| Whole-block LLAL | 3.68311 | -0.00143 ± 0.01960 | 0.00391 | 0.03380 | 6 | 8, 7, 5, 6, 5 | 9.8% |
| 128 then 512 experts | 3.69024 | +0.00570 ± 0.01080 | 0.00128 | 0.03060 | 6 | 6, 6, 8, 4, 4 | 15.0% |

| Run | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean web | Mean code |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Layer 0 × 256, prior | -0.00721 | -0.00770 | -0.00568 | +0.00440 | +0.00325 | -0.00275 | -0.00242 |
| Layers 0–2 × 256 | -0.01851 | -0.00887 | -0.00192 | +0.00205 | +0.00295 | -0.00522 | -0.00451 |
| Layer 0 × 1,024 | -0.01384 | -0.01226 | +0.00773 | +0.00779 | +0.00125 | -0.00303 | -0.00070 |
| Whole-block LLAL | -0.00048 | -0.01833 | -0.00602 | +0.02430 | -0.00662 | -0.00135 | -0.00150 |
| 128 then 512 experts | +0.00418 | +0.00497 | +0.00373 | +0.01980 | -0.00416 | +0.00086 | +0.01055 |

| Run | Shared Δ3 | Joint Δ3 | Gain RMS in L0 | Below 0.3 across routed units | Mean GB200 minutes | Mean H100 minutes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched control | 0.02687 | 0.03016 | 0.04995 | 15.65% | — | — |
| Layers 0–2 × 256 | 0.03337 | 0.07600 | 0.20257 | 5.87% | 24.2 | 31.8 |
| Layer 0 × 1,024 | 0.04891 | 0.05945 | 0.12252 | 8.39% | 24.4 | 32.0 |
| Whole-block LLAL | 0.03640 | 0.04689 | 0.17321 | 11.63% | 24.4 | 32.2 |
| 128 then 512 experts | 0.01467 | 0.02120 | 0.16255 | 9.48% | 25.7 | 33.5 |

The 20 batch jobs used 19.74 GB200-hours and 17.26 H100-hours. Times include worker startup, compilation and the probes. All 80 treatment summaries passed the checks for finite loss, correct expert counts and zero recorded drops. No checkpoint writes.

**What changed.** In the three-layer condition, the mean first-three routed penalty was already higher at 1,536. At 3,072 the penalty was +0.01214 versus +0.00075 despite *more* low-norm units in layer 0 (14.9% versus 13.2%). By 5,120 there were fewer. The norm threshold alone would have missed the earlier change. LLAL had the fewest small layer-0 neurons and increased Δ3 by +0.00296 ± 0.00214 across the five seeds. The longer single-layer intervention moved more of the early penalty onto the shared path. Redistribution reduced the number of small neurons, left routed Δ3 near control and worsened intact loss in four seeds. The mean difference came mostly from code.

**Decision.** Use three-layer temporary local attention as a positive control for changing early reliance. Keep the unmodified model as the quality control. The three-layer arm improved intact loss on all three GB200 pairs and lost on both H100 pairs. Hardware, backend and seed are confounded. A useful next check is a crossover of these seeds across hardware on fresh held-out documents. Defer a production change and deprioritize this particular redistribution. The full-model joint ablation remains much larger than any proxy joint penalty.

**Reproduction.** The commands above describe the run names. For `local3` and `local1k` seeds 0, 3 and 4 used `e9a049618ee`. Seeds 1 and 2 of `local3`, seed 1 of `local1k`, seeds 0, 3 and 4 of `llal`, and seed 0 of `shift128` used `fda373f5831`. The remaining jobs used `a658f392d9e`, whose only differences are the notebook and two HTML files. All used four GPUs per job. The first redistributed seed passed step 512 with the expected expert denominators before the other four launched.

The [paired summary script](interventions.py) defines the exact control, prior and treatment IDs in `run_name`. Place each run's `$RUN_ROOT/<run>/dev/ablation-<step>.json` in a local directory as `<run>-<step>.json` and run `uv run python logbooks/165-mochi-dead-neurons/interventions.py DIRECTORY --step 5120`. The script also accepts 512, 1536 and 3072. Throughput figures use Iris worker start and finish times.

### 2026-12-22. Paired comparisons and complete control masks

**Intact held-out loss is the primary outcome.** An architecture can allocate fewer parameters to early layers and improve intact quality while those layers remain cheap to mute. The ablation and low-norm measurements help explain differences. We do not optimize for a shorter flat prefix or a lower count by itself.

The **Vs baseline** tabs in the [prefix report](prefix-loss.html) and [isolated report](isolated-loss.html) show the paired intact-loss difference first. Negative values favor treatment. Expand the depth table to see how frequently the norm falls below 0.3 in the eight early and sixteen later routed banks. The prefix view shows the treatment minus control loss at each N and the change in muting penalty after subtracting each model's intact loss. The isolated view shows the difference in penalty between paired runs for a window alone and for that same window after a prefix. A positive change in penalty means removal hurts more. The routed view can include one earlier comparator and switch between original and replayed H100 controls. Shared and joint curves use the complete masks.

**Control reruns.** The earlier H100 controls retained only selected shared and joint masks. Reproduce their complete sweeps at source `49a3b6e54cf77cf2d1a3f7a88d8c62512902aeaf` in the same replay environment.

~~~bash
for seed in 3 4; do
  bash logbooks/165-mochi-dead-neurons/fast_h100.sh "mdh-paths-s${seed}-1222" "$seed" base 5120 "$((39550+seed))" 4 --submit
done
~~~

Both four-H100 batch jobs finished on cw-rno2a in 4.27 H100-hours combined, without checkpoints. All eight probe summaries had zero drops and 162 masks × 128 finite losses. Use the same local summary filenames described above and pass `--control replay` to [interventions.py](interventions.py). The script retains `--control base` for the prior comparison. GB200 controls for seeds 0–2 are unchanged. Repeats of seeds 3 and 4 are sensitivity checks, so each comparison still has five seeds.

H100 intact losses changed by +0.00247 and +0.01036. That moved the five-seed reference from 3.68454 to 3.68710. The point estimate for every treatment shifted by the same −0.00257. The intervals below are approximate 95% paired t intervals across five seeds on the fixed documents. The treatment runs are identical in both comparisons.

| Intact loss change at 5,120 | Original H100 controls | Replayed H100 controls |
|---|---:|---:|
| Local × 256 in layers 0–2 | −0.00486 ± 0.01110 | −0.00743 ± 0.00887 |
| Local × 1,024 in layer 0 | −0.00187 ± 0.01312 | −0.00443 ± 0.01264 |
| Whole-block LLAL | −0.00143 ± 0.01960 | −0.00400 ± 0.02019 |
| 128 then 512 experts | +0.00570 ± 0.01080 | +0.00314 ± 0.01413 |

**Allocation.** Each late bank in the 128/512 layout holds four times the routed weights of an early one and one third more than a uniform bank. The 9,216 total expert slots match. With replayed controls the early low-norm fraction fell from 31.2% to 22.3% across layers 0–7, lower in all five seeds. Layers 8–23 went from 7.7% to 7.9%. The overall rate fell from 15.5% to 9.5%, partly because early layers carry a smaller share of all neurons. Intact loss was worse in four pairs. The sample cannot rule out a small gain.

**Next questions, on hold.** Keep the step at layer 8. In the original matched controls, a continuous two-line fit through the origin to all 25 prefix points selects a bend at N=10, while a two-mean fit to the 24 adjacent increments selects layer 11. Isolated three-layer penalties already cross 0.01 in windows starting at layer 6 or 7. These descriptive fits do not identify the marginal value of another expert. An early cut alone (128/384) and late expansion alone (384/512) would separate the two changes in the earlier fixed-budget arm, while varying total parameters in the diagnostics. For quality, ten Newton–Schulz steps remain a candidate for independent replication with fresh seeds and documents at matched GPU time. The same existing treatment beats the original and replayed H100 comparison sets by 0.00992 and 0.01249 nats/token, respectively. Neither comparison is an independent replication.

### 2026-12-22 · Redistribute routed width at fixed expert count

Does moving half the early routed hidden units to later layers lower **intact held-out loss**? The previous experiment changed how many experts compete for each token. Here the router always selects 8 of 384. Both arms split the scan at layer 8. The new control uses routed SwiGLU intermediate width 256 throughout. The treatment uses 128 in layers 0–7 and 320 in 8–23. The latent width stays 256. Two shared experts, attention, MuonH with five Newton–Schulz steps, the data order within pairs and the training schedule stay fixed.

Both arms have 2,359,296 routed units, 1,811,939,328 weights across routed gate, up and down matrices, and equal total selected-expert matrix multiply work per token. The allocation changes per-layer compute and matrix geometry. Actual routing, optimizer dynamics and wall time can change. The proxy uses 24 layers at d512, 8 sequences of 4,096 tokens per step and 5,120 updates (167,772,160 token positions per run).

Compare treatment minus control on the same 128 Paloma excerpts (64 C4 web, 64 Dolma code, 1,023 targets each). Average within seed at step 5,120 first, then report the five paired differences and their mean with a 95% Student t interval over seeds. Negative favors redistribution. An interval spanning zero leaves the quality benefit unresolved. Report GPU time separately. The fractions below norm 0.3 and prefix and isolated muting penalties are secondary diagnostics. Use each region’s actual neuron count. Each control layer has 98,304 units, each early treatment layer 49,152 and each late treatment layer 122,880.

Use the Harrier replay and Paloma roots above. Seeds 0–2 use four GB200s each with pooled dispatch. Seeds 3–4 use four H100s each with ring dispatch. All jobs run at batch priority without checkpoints. Check seed 0 and 3 pairs at step 512 before submitting the remaining pairs. Each run stores four small summaries at `$RUN_ROOT/<run>/dev/ablation-{512,1536,3072,5120}.json`.

```bash
book=logbooks/165-mochi-dead-neurons
for seed in 0 3 1 2 4; do
  for width in 128 256; do
    variant=width$width
    port=39560
    if [ "$width" = 128 ]; then port=39570; fi
    if [ "$seed" -lt 3 ]; then
      bash "$book/fast.sh" "mdu-$variant-s$seed-1222" "$seed" 4096 1 host 3 "$variant" 5120 "$((port+seed))" --submit pooled
    else
      bash "$book/fast_h100.sh" "mdh-$variant-s$seed-1222" "$seed" "$variant" 5120 "$((port+seed))" 4 --submit
    fi
  done
done
# Save each summary locally as <run>-<step>.json in the results directory.
uv run "$book/interventions.py" results --control width256
```

Preflight using the actual recipe on an abstract EP4 mesh gave 1,995,640,832 parameter entries and 5,217,781,284,864 analytic training FLOPs per 4,096-token example for each arm on each backend. In a small CPU comparison with the original single stack, the split control matched initial weights, first-step loss, routing counts and gradient diagnostics. An exploratory elementwise check after two updates found a maximum absolute difference of 0.000368 in one parameter tensor. The exact source of that difference is unresolved. Use the new split control for every width comparison.

### 2026-12-22 · Five paired width results

[Training code and protocol](https://github.com/marin-community/marin-logbooks/tree/629a260be5ffb68e0e4e0bb42769e32772eeeb47/logbooks/165-mochi-dead-neurons). The ten jobs completed. In either HTML report choose **Vs baseline → Study → Routed width** for paired results. The paths view lists the uniform control and the 128/320 treatment separately.

**Redistributing hidden width did not demonstrate a gain in intact loss.** Treatment minus control was +0.001484 nats/token with a 95% paired t interval of [−0.001903, +0.004872] over five seeds on a fixed set of excerpts. This interval admits a small benefit as well as a quality cost. The individual differences in seed order were +0.004496, +0.002607, +0.002910, −0.002283 and −0.000309. The first three were GB200 pairs. Seeds, hardware, dispatch backend and retry status are confounded, so the split in signs does not establish a hardware effect.

| At 5,120 updates | Uniform 256 | 128 then 320 |
| --- | ---: | ---: |
| Intact loss, nats/token | 3.686823 | 3.688307 |
| Web loss | 4.552307 | 4.557743 |
| Code loss | 2.821339 | 2.818871 |
| Below norm 0.3 in layers 0–7 | 31.62% | 3.86% |
| Below norm 0.3 in layers 8–23 | 7.53% | 21.66% |
| Below norm 0.3 across all routed units | 15.56% | 18.70% |
| First N where mean routed prefix penalty reaches +0.01 | 8 | 8 |

The early fraction fell, the late fraction rose and the model-wide fraction rose in **every pair**. For the aggregate we sum counts before dividing by the total number of neurons. The low-norm statistic responds strongly to matrix width. Its improvement in early layers alone is poor evidence for a quality gain. The unchanged crossing also leaves the early muted prefix broadly intact. This comparison cannot separate matrix geometry, per-layer compute and learned routing responses. Keep uniform width as the reference.

**Failures and cost.** Both H100 treatment jobs failed on their first attempts with non-finite training loss, seed 3 at step 954 and seed 4 at 1,488. The automatic retries under the original configuration succeeded. Replace the two original step-512 summaries with their retry versions, giving −0.001402 nats/token at step 512 instead of the provisional +0.000711. All reported points refer to completed attempts. We have no diagnosis for the failures. The GB200-only intact difference averaged +0.003338. No GB200 run or H100 control restarted. Successful workers took 25.0–26.0 minutes on GB200 and 31.0–32.2 minutes on H100. Including 1.28 H100-hours on failed attempts, the study used 10.12 GB200-hours and 9.66 H100-hours. No model checkpoints were written. All 40 summaries pass checks on neuron counts, 384 expert bins and 262,144 assignments per layer, zero drops and 162 finite loss vectors of length 128 each.

### 2026-12-22 · Progressive residual warmup

Does warming the lower layers first improve intact validation loss on the 24-layer d512 proxy? If depth order matters, linear shallow-first should beat the simultaneous and reversed schedules. If smooth overlapping activation matters, a staggered sigmoid may outperform the linear reference. A sigmoid with a 0.1 floor tests whether keeping a minimum early contribution helps. The comparison uses the schedule family in [Chen et al., Tables 5–6](https://arxiv.org/pdf/2603.05369#page=6). The two sigmoid variants are new tests here.

Use the same predetermined scalar on the attention output and on the combined routed and shared MLP output, after any convolution and immediately before each addition. The skip connections keep coefficient one. Denote the one-based training update by t and layer number by j = 1,…,24. All coefficients equal one from t = 960. At evaluation every gate equals one, even for the step-512 probe during warmup.

| Variant | Coefficient during training | Mean sum of (1 − coefficient) per layer |
| --- | --- | ---: |
| resbase | 1 | 0 |
| reslin | min(1, t / (40j)) | 249.50 |
| ressig | sigmoid((t − 20j) / 30) | 250.66 |
| resfloor | 0.1 + 0.9 × ressig | 225.59 |
| resequal | min(1, t / 500) | 249.50 |
| resrev | min(1, t / (40(25 − j))) | 249.50 |

The last column sums the gate deficit over training and averages across the 24 layers. It matches linear, uniform and reverse exactly and the sigmoid within 0.5%. The floor preserves the sigmoid timing. The coefficient determines the forward contribution. A small coefficient need not produce a proportionally small MuonH update. Keep all layers and optimizer updates active for all 5,120 steps. These experiments give no savings from skipping layers.

Keep d512, 24 layers, top-8 of 384, two shared experts, 256 latent and intermediate dimensions, MuonH with five Newton–Schulz iterations, 8 × 4,096 positions per update and the Harrier replay identical to the baseline. Use a fresh control and match seed and hardware within each comparison. The primary outcome is treatment minus fresh control in intact nats/token at 5,120 updates. Average over the fixed 128 Paloma excerpts (64 web and 64 code) within seed, then report each paired difference and mean with an approximate 95% t interval across five seeds. Lower is better. Treat the five contrasts as exploratory. Also compare linear against reverse and uniform, sigmoid against linear, and the floor against the plain sigmoid. Check wall time separately. Secondary diagnostics include the mean isolated routed muting penalty across four nonoverlapping triples in layers 0–11, the first triple alone and the fraction below norm 0.3. Greater reliance on early routing without an intact quality gain is insufficient for adoption.

Use the replay and evaluation roots above. All runs use batch priority, four GPUs per worker, no dropped assignments and no persistent checkpoints. Each run stores 162 masks × 128 per-excerpt losses and statistics at `$RUN_ROOT/<run>/dev/ablation-{512,1536,3072,5120}.json`. Check the first GB200 and H100 seed blocks at 512 updates. Submit each later block only with free allocation headroom.

```bash
book=logbooks/165-mochi-dead-neurons
# Run one seed block at a time as capacity permits.
run_warmup_seed() {
  seed=$1
  offset=39600
  for variant in resbase reslin ressig resfloor resequal resrev; do
    if [ "$seed" -lt 3 ]; then
      bash "$book/fast.sh" "mdu-$variant-s$seed-1222" "$seed" 4096 1 host 3 "$variant" 5120 "$((offset+seed))" --submit pooled
    else
      bash "$book/fast_h100.sh" "mdh-$variant-s$seed-1222" "$seed" "$variant" 5120 "$((offset+seed))" 4 --submit
    fi
    offset=$((offset+10))
  done
}
# Seed order 0 and 3, then 4, 1 and 2.
# Save each summary locally as <run>-<step>.json in the results directory.
uv run "$book/interventions.py" results --control resbase
```

### 2026-12-23 UTC · H100 input access

Both CPU batch checks, `mdcheck-west-01a-1222` and `mdcheck-east-02a-1222`, used the study's existing CoreWeave east-02a roots. They built the 199-component H100 ring recipe for seed 3 at [the training revision](https://github.com/marin-community/marin-logbooks/tree/e004669c42bbfb4c15a45f415efc45378983cc49/logbooks/165-mochi-dead-neurons), loaded the 128 × 1,024 Paloma token IDs using `_proxy_documents` and fetched training examples 0–7 using `build_train_dataset` with the trainer's data key. Combined config and input time after imports was 9.3 seconds on west-01a and 5.2 on east-02a. Both returned identical SHA-256 digests of row-major little-endian int32 IDs.

| Input | Digest |
| --- | --- |
| Paloma | `8d1f378ae8f771ed7159cc9103df63287b4dfc74cb1a688192ab3bbcbfc6eaa9` |
| First 8 × 4,096 train tokens | `09e226c0f5afa8bce660f76a27e586709907fe0ab55143f664077d4d6f8c7ab0` |

Use the existing input roots. No data was copied. These checks cover the sampled inputs only. GPU kernels and sustained throughput remain untested on these two clusters for this recipe. On future H100 launches pass the assigned cluster as the eighth argument to `fast_h100.sh` after `--submit`. It accepts `cw-us-west-01a`, `cw-us-east-02a` and `cw-rno2a`. Omitting it reproduces the Reno placement of the historical commands.

### 2026-12-23 UTC · Confirmation seeds

Keep the original seeds 0–4 as exploratory evidence. The first confirmation block evaluates seeds 5–11 with a fresh control, a uniform 500-update ramp, the staggered sigmoid and temporary window 16 in layers 0–2 for 256 updates. All four arms share each seed's initialization and training data order. Use H100 EP4 on a single node per run, the same 5,120-step protocol, four probes, no checkpoints, the same 128 Paloma excerpts and the [regional launcher](https://github.com/marin-community/marin-logbooks/tree/dfebae22ec9ba7bee30df34f606b02b959322ca5/logbooks/165-mochi-dead-neurons). Preserve pairs within region where possible.

Primary outcome is each treatment's intact loss minus its seed-matched control at 5,120 steps. Estimate the mean and a paired t interval using seeds as independent observations. Adjust for the three control contrasts when assessing evidence of a gain. Keep the direct sigmoid minus uniform comparison separate. Use the web and code splits, early-layer routed ablations and low-norm counts as secondary diagnostics. The interval describes training variation on this fixed evaluation set. Exclude an incomplete pair from that comparison until it finishes. Count only the successful attempt and disclose interruptions. Avoid choosing the stopping point by looking at the effects.

Fix the main confirmation sample at 28 fresh seeds (5–32) per arm. At a paired standard deviation of 0.015 nats/token, a two-sided paired t test at 0.05/3 has about 83% power for a true difference of 0.010. Report the three simultaneous Bonferroni intervals and the unadjusted direct comparison. Plan 16 fresh seeds (5–20) for the secondary schedule, local-attention, auxiliary-loss and allocation contrasts. Reuse controls on identical seeds except for the two-stack width treatment, which requires its own two-stack control. Report the secondary contrasts separately with uncertainty. Treat an inconclusive interval as uncertainty about the effect, including when the point estimate is near zero.

H100 confirmation IDs are `mdh-confirm-{variant}-s{seed}-1223`. The primary variants are resbase, resequal, ressig and local3. The additional H100 variants on seeds 5–20 are reslin, resrev, resfloor, local16, local1k, llal and shift128. The two GB200 width variants use `mdu-confirm-{width256,width128}-s{seed}-1223` for those same 16 seeds. These are 256 planned runs at four GPUs per job with roughly 0.5 GB of summaries in total. Each block is subject to batch capacity. Use the same roots, steps, probe file names and launch commands as above with the new run IDs, variant and seed. All initial confirmation launches use the revision linked above.

### 2026-12-23 UTC · Five exploratory seeds for residual warmup

[Source and protocol](https://github.com/marin-community/marin-logbooks/tree/e004669c42bbfb4c15a45f415efc45378983cc49/logbooks/165-mochi-dead-neurons). The uniform ramp gave the lowest average intact loss. It beat the staggered sigmoid on all five seeds. The largest uniform gain over control came on seed 1 (−0.03153 nats/token). Removing that seed leaves a mean of −0.00264. Every single treatment's paired interval against control includes zero. Use the fresh comparisons above to assess whether the advantage holds up.

| Schedule | Intact | Paired change ± 95% half-width | Routed 0–2 penalty | Mean isolated penalty in 0–11 | First N at +0.01 | Below 0.3 in 0–11 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform | 3.67340 | −0.00842 ± 0.01654 | 0.00224 | 0.02118 | 5 | 12.52% |
| Staggered sigmoid | 3.67957 | −0.00225 ± 0.02194 | 0.02017 | 0.02593 | 2 | 9.64% |
| Shallow-first linear | 3.68154 | −0.00028 ± 0.01797 | 0.01143 | 0.02520 | 3 | 10.88% |
| Full-strength control | 3.68181 | reference | 0.00035 | 0.00999 | 9 | 27.34% |
| Deep-first linear | 3.68210 | +0.00029 ± 0.01503 | 0.00042 | 0.00574 | 9 | 25.84% |
| Sigmoid with floor | 3.68229 | +0.00047 ± 0.01631 | 0.01380 | 0.02894 | 3 | 9.16% |

Losses are nats/token on 128 fixed excerpts. Intervals are unadjusted paired t intervals on seeds 0–4. N is the first crossing of the mean routed prefix penalty. The isolated column averages four separate three-layer ablations. The last column uses joint neuron weight norm.

**Depth order changes where the model relies on experts.** Reversing the linear ramp holds the aggregate schedule fixed. Shallow-first increased the mean isolated penalty by 0.01946 ± 0.00538 compared with deep-first. Their intact difference was −0.00057 ± 0.00995. Against the uniform ramp the shallow-first linear schedule cost +0.00814 ± 0.00558. Sigmoid minus linear gave −0.00197 ± 0.00627. Adding the floor changed sigmoid loss by +0.00272 ± 0.00778. These contrasts are exploratory. They give no reason to select a schedule by neuron counts alone.

All 30 jobs completed. The 120 summaries passed the finite-loss and assignment checks. Each contains 162 masks × 128 examples. Twenty-two H100 attempts were preempted. For all affected jobs use the summaries from the successful attempt, including the repeated step-512 probes. Worker time was about 29.75 GB200-hours and 31.92 H100-hours including preemptions. In either HTML report use **Vs baseline → Residual warmup** for paired curves or **MLP paths** for individual arms.

### 2026-12-23 UTC · Uniform warmup improves intact loss in 28 fresh seed pairs

**Advance the uniform ramp to a scale check.** Scaling both residual writes by min(1, t / 500) at update t improved intact held-out loss by 0.00539 nats/token on this proxy. The staggered sigmoid worsened it by 0.00946 even though it made the early routed outputs more important. A lower fraction of small weights and greater sensitivity to ablation are insufficient criteria for selecting a recipe.

| Arm | Intact | Δ intact vs control | Simultaneous 95% interval | Lower loss | Routed 0–2 penalty | Mean isolated penalty in 0–11 | Below norm 0.3 in 0–11 |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Uniform ramp | 3.67016 | −0.00539 | [−0.00861, −0.00217] | 24/28 | 0.00257 | 0.02110 | 12.07% |
| Local 0–2, 256 steps | 3.67337 | −0.00218 | [−0.00694, +0.00257] | 16/28 | 0.01656 | 0.02123 | 9.41% |
| Control | 3.67555 | 0 | reference | — | 0.00092 | 0.01146 | 25.69% |
| Staggered sigmoid | 3.68501 | +0.00946 | [+0.00471, +0.01421] | 4/28 | 0.02363 | 0.03025 | 8.33% |

Uniform beat sigmoid on **28/28** seeds. The mean paired difference was −0.01485 nats/token (unadjusted 95% interval [−0.01806, −0.01164]). Uniform versus control improved web by 0.00753 and code by 0.00326. Sigmoid worsened web by 0.00522 and code by 0.01369. Local attention showed an early advantage of 0.06214 at step 512 that had disappeared at 1,536. Its final interval is consistent with a modest gain or a small loss. These secondary observations use the same fixed documents.

This independent-seed replication used the [specified sample sizes](https://github.com/marin-community/marin-logbooks/tree/b5238c5fa08/logbooks/165-mochi-dead-neurons), seeds 5–25 on west-01a and 26–32 on Reno. Within each seed all four arms used the same H100 backend and region. Uniform beat control on average within each region (−0.00642 and −0.00233). Seeds and regions vary together, so this split cannot estimate a region effect. The original five seeds are excluded. The 28-seed endpoint is fixed despite interim monitoring. All 112 runs and 448 probe summaries passed the checks. Ten Reno runs had 18 preempted attempts in total. Use only the successful attempts. All four arms executed every layer for 5,120 updates. No claim of speedup, generalization beyond the fixed 128 excerpts or transfer to larger models follows from this study.

To reproduce, save the four JSON summaries per run as `<run>-<step>.json` in one directory. Use `uv run logbooks/165-mochi-dead-neurons/replication.py results --partial` while secondary pairs are arriving. Both HTML reports include **Fresh seeds** with individual observations and a CSV.

### 2026-12-23 04:59 UTC · Secondary hardware amendment and failure accounting

The six fresh width pairs on seeds 5–10 used GB200s. After several hours without spare GB200 hosts, the plan for seeds 11–20 is to use H100s for both the uniform two-stack control and the redistributed width. These seeds use the same mdh naming convention as the other H100 arms. Both backends ran these widths in the exploratory study. Report the pooled within-seed contrast and both hardware strata separately. Hardware and seed range vary together. The primary study is complete and unchanged.

Record nonfinite attempts separately even when an automatic retry succeeds. Keep the successful attempt for the planned endpoint analysis and show a sensitivity estimate excluding those retries. If both attempts fail, leave the endpoint missing and count the failure. Retain that seed for unrelated comparisons. Do not replace failed seeds. The first two observed nonfinite losses in expert-count redistribution occurred on seed 10 at update 321 and seed 11 at update 231. Seed 11 failed again at update 2,692.

### 2026-12-23 UTC · The short screen reverses the ranking

The step-512 comparison favors temporary local attention, while the planned endpoint favors uniform residual warmup. Both use the same 28 fresh training seeds and fixed evaluation data. The reference is the intact control at the same step. All evaluations use the standard attention windows and fully open gates. Early probes are exploratory. Use the short screen to detect a weak routed path and the full proxy to rank training recipes.

| Δ nats/token | Step 512 | Step 1,536 | Step 3,072 | Step 5,120 |
| --- | ---: | ---: | ---: | ---: |
| Uniform ramp | +0.03404 | −0.00029 | −0.00190 | −0.00539 |
| Local 0–2 | −0.06214 | +0.00139 | −0.00445 | −0.00218 |
| Staggered sigmoid | +0.13484 | +0.02579 | +0.01065 | +0.00946 |

Use `pairs(folder, arm, "resbase", step, partial=False)` in [replication.py](replication.py) to reproduce each row. The secondary study remains incomplete. Expert-count redistribution also produced a nonfinite loss on the first attempt of seed 14 at update 2,856. Failures appeared in both Reno and East. See the fresh-seed panel in either report for attempt outcomes and sensitivity to including successful retries.

### 2026-12-23 UTC · Do the residual warmup curves cross later?

The 5,120-step screen stopped about 42% of the way through a 12,288-step schedule. On the first nine common fresh seeds (5–13), at 5,120 updates, removing only routed outputs in layers 18–23 raised loss by 0.07738 in control, 0.03779 with uniform warmup, 0.02958 with linear ProRes and 0.02100 with staggered sigmoid. This could reflect either a delay or a persistent shift in which layers perform the work. The early runs saved probe summaries only, so restart all four arms from initialization for an equal-compute comparison.

Keep the 24-layer d512 architecture, seed and data order within each group, optimizer schedule, batch of eight 4,096-token sequences, and all three warmup durations fixed in updates. Use H100 EP4, ring transport without assignment drops, all layers and both residual writes at every step. The four variants are resbase (control), resequal (500-step uniform ramp), reslin (linear ProRes, 40 updates times the one-based layer index), and ressig (sigmoid with midpoint 20 times layer index and scale 30, fully open from 960). Each arm sees 402,653,184 tokens. Run IDs follow `mdh-long-{variant}-s{seed}-1223`. Start with seeds 5–9. Use the same seed IDs as the short runs to compare trajectories, counting each new trajectory once.

Score the same 128 fixed Paloma excerpts at 512, 1,536 and every multiple of 1,024 through 12,288. All gates are open during evaluation. Use the final paired intact loss differences for each staggered treatment versus uniform warmup as the two main contrasts, with Bonferroni-adjusted paired t intervals. Show all arms versus standard training as well. Measure catch-up by the paired change in the gap between updates 5,120 and 12,288 within these reruns. Report crossings as descriptive. Check whether they persist at the next probe and through the endpoint. Examine isolated routed ablations including layers 18–23 to distinguish better loss from a shift in where computation occurs. Report nonfinite attempts and exclude only comparisons missing endpoints.

Example with the region allocated for a batch run, after setting the same data paths as above.

```bash
bash logbooks/165-mochi-dead-neurons/fast_h100.sh mdh-long-resbase-s5-1223 5 resbase 12288 42001 4 --submit "$REGION"
```

### 2026-12-23 UTC · Linear ProRes caught uniform warmup by the end of training

**All three warmups beat control on all five seeds at 12,288 steps.** At 5,120 steps the staggered sigmoid still trailed control on average. The short screen understated the value of the two staggered schedules. The final loss comparison gives no clear reason to prefer either one over the uniform ramp.

| Schedule | Loss at 5,120 | Loss at 12,288 | Final Δ vs control | Final Δ vs uniform | Lower than uniform |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control | 3.681330 | 2.991444 | 0 | +0.010622 | 0/5 |
| Uniform | 3.675151 | 2.980823 | −0.010622 | 0 | — |
| Linear ProRes | 3.679544 | 2.980777 | −0.010668 | −0.000046 | 3/5 |
| Staggered sigmoid | 3.682519 | 2.982344 | −0.009101 | +0.001521 | 1/5 |

Means use the same five new trajectories for each arm at both times. The main paired differences in nats/token have simultaneous 95% intervals of [−0.01515, +0.01505] for linear minus uniform and [−0.00143, +0.00447] for sigmoid minus uniform. Three linear-minus-uniform differences were within ±0.00022. Seeds 8 and 9 gave opposite effects of +0.01365 and −0.01367. The means are close and the uncertainty is too wide to establish equivalence. The final differences versus control have individual 95% intervals of [−0.01700, −0.00424] for uniform, [−0.01715, −0.00419] for linear and [−0.01475, −0.00345] for sigmoid. All three improved both web and code means. All inference concerns seed variation on the same fixed 128 excerpts.

**The mean curves crossed.** Starting from linear minus uniform of +0.00439 at step 5,120, the gap fluctuated, then stayed slightly negative for the last three probes (−0.00043, −0.00004, −0.00005). The change in the gap from step 5,120 to 12,288 was −0.00444, with an exploratory paired 95% interval of [−0.00857, −0.00031]. Sigmoid narrowed the gap by 0.00585 on average but never overtook uniform after step 5,120. The interval on its change spans zero [−0.01475, +0.00306].

| Schedule | Routed 18–23 penalty at 5,120 | Routed 18–23 penalty at 12,288 | Mean single-layer penalty in 12–23 at 12,288 | Routed 0–2 penalty at 12,288 | Low norm in 0–11 at 12,288 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control | 0.08249 | 0.17853 | 0.01232 | 0.00060 | 38.58% |
| Uniform | 0.03546 | 0.08854 | 0.00728 | 0.00353 | 19.21% |
| Linear ProRes | 0.02915 | 0.07109 | 0.00590 | 0.01877 | 13.97% |
| Staggered sigmoid | 0.02066 | 0.05143 | 0.00494 | 0.03476 | 11.82% |

The penalty for muting late routed outputs grew in every arm. Its ordering persisted in both the six-layer and single-layer probes. Linear ProRes and uniform reached similar mean loss with different reliance on early and late experts. Delayed learning could help explain the early deficit. These ablations cannot show that the later layers caused the catch-up.

All 20 workers finished on West in one attempt, with 98.03 H100-hours in total. The first worker started at 17:27:26 UTC and the last finished at 18:42:52 UTC. Median duration was 73.54 minutes. All 280 summaries passed the zero-drop and finite-loss checks for 162 masks × 128 excerpts each. No model checkpoints were retained. The older secondary screen is separate. It now has 11 fresh seeds through seed 15, including a successful retry on shift128 seed 14 and one missing shift128 endpoint on seed 11. Width has eight pairs through seed 12.

Use the [pinned launcher](https://github.com/marin-community/marin-logbooks/tree/f8248e2ffa2/logbooks/165-mochi-dead-neurons) and the schedule above. To reproduce the analysis, save each summary as `<run>-<step>.json` in a single directory. Run `uv run logbooks/165-mochi-dead-neurons/warmup_horizon.py results --csv trajectories.csv`. In either HTML report, expand **Longer training** to see the paired curves and download the CSV.

### 2026-12-23 — Early collapse at d2048 in a second Mochi run

The 32-layer d2048 run already has 61.6% of layer 0 below a joint norm of 0.3 at its first permanent save. Layers 0 and 1 account for 93.9% of all crossings in that checkpoint. At the second save 313,099 of those 323,106 low-norm layer-0 units still meet the criterion. We missed the onset in this run. The fraction of low-norm units in layer 0 of the 22-layer model stays near 4% from step 6,000 onward.

| Run | Step | Tokens (B) | L0 gain RMS | L0 below 0.3 | L1 below 0.3 | L2 below 0.3 | L0 all three below 0.01 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 22L | 3,000 | 138.4 | 0.6055 | 3.418% | 0.005% | 0.000% | 0.059% |
| 22L | 6,000 | 276.8 | 0.5351 | 4.048% | 0.010% | 0.000% | 2.411% |
| 22L | 9,000 | 415.2 | 0.5243 | 4.016% | 0.012% | 0.001% | 3.327% |
| 22L | 12,000 | 553.6 | 0.5294 | 3.935% | 0.011% | 0.001% | 3.591% |
| 22L | 15,000 | 692.1 | 0.5404 | 3.885% | 0.010% | 0.001% | 3.670% |
| 32L | 16,136 | 270.7 | 0.0515 | 61.628% | 24.258% | 3.562% | 51.179% |
| 32L | 32,272 | 541.4 | 0.0593 | 62.458% | 24.563% | 3.778% | 57.630% |

In the 32-layer run 315 of 512 layer-0 experts have a majority of their units below the joint threshold at step 16,136. At step 32,272 that number is 322. The fraction with each of the three norms under 0.01 rises by 6.45 percentage points. The first threshold alone understates how much the small vectors continue to shrink.

The 22-layer rung had a smaller but widespread signal. At step 15,000 its eight-expert estimate of 2.03% becomes 3.88% over all 384 experts. The two integer counts agree exactly with the earlier public-export sample for all 226 expert and checkpoint combinations. We read the authoritative FP32 weights and rounded them to BF16 to compare to that export.

Compare the [original d2048 ladder](https://huggingface.co/open-athena/Marin-Mochi-Ladder-Base-d2048) and [BF16 run 1 of Mochi vs Belay](https://github.com/marin-community/marin/issues/13705). The two runs use 384 vs 512 routed experts, batch 11,264 vs 4,096 at sequence length 4,096, different learning rates, and different Harrier builds and schedules. The original has 22 layers and the second has 32. Fixed token counts give the deeper run 2.75 times as many updates. The comparison cannot identify a causal effect of depth.

The CPU counts ran from a working copy before archival. [Archived source](https://github.com/marin-community/marin-logbooks/tree/8eb2e8b9414/logbooks/165-mochi-dead-neurons/ladder) includes formatting and portable job arguments. Use the two permanent checkpoint series in the script and collect the small per-expert summaries from the attempt outputs. The old run was preempted once and Iris retried it. Repeated rows agree. No new training.

```bash
study=logbooks/165-mochi-dead-neurons/ladder
bash "$study/count.sh" old md-ladder-old-count-1223
bash "$study/count.sh" new md-ladder-new-count-1223
```

### 2026-12-23 · When do individual routed neurons start shrinking?

The [32-layer training history](https://wandb.ai/marin-community/marin_moe/runs/mvb-d2048-1-mochi) puts the steepest early decline in routed gradient signal well before any saved weights. In layer 0, routed down-projection gradient norm relative to layer 16 falls from 1.66 at step 400 to 0.088 at step 1,000. The first shared expert still has a ratio of 1.44 at 1,000. These are 11-point centered medians of ratios at ten-step intervals. The latent RMSNorm gain peaks around step 350 and its RMS falls to 0.67 by step 1,200. Model-wide dropped assignment fraction averages 0.49% over steps 400–999. Whole-bank parameter norms under MuonH say little about individual neurons.

**Test.** Replay steps 0–1,200 (20.13B tokens) of [run 1](https://github.com/marin-community/marin/issues/13705) on one rack. Keep seed 0, 4,096 sequences of length 4,096 per update, EP64, 512 experts, the original 1.15 receiver capacity, optimizer, clip, the August 16 Harrier store with the August 18 mix and the full 80,680-step schedule. Compare with the original two-rack traces before interpreting onset. One rack doubles the tokens per expert group and can change drops and gradients. Numerical equivalence is unverified.

Count all 524,288 routed units per layer every ten updates, including initialization and the final state, at joint norms below 0.1 to 1.0 in 0.1 increments. Count separately units with all three norms below 0.01. Round weights to BF16 and reduce in FP32. Join each pre-update snapshot to loss, gradients and per-layer assignment drops for that batch. The final state has no subsequent batch. If the left tail shifts while the 0.3 count stays at zero, identify the early shift separately. If both stay flat, the gradient decline precedes detectable shrinkage within this window. Neither ordering establishes causality.

**Prepared, awaiting capacity.** One batch job, 16 hosts of four GB200s each, estimated 3–4 hours from admission. No checkpoints. The CPU preflight matched original model, data and optimizer configs and compared sharded counts with a NumPy reference. A CPU shape trace with reference attention and generic matrix products verified the watch keys and per-layer drop shapes. GPU memory fit and kernels remain untested at this batch per device.

From a Marin checkout, set `study` to the absolute path of this logbook's `ladder` directory and `IRIS_USER` to your authorized identity. Use a fresh archive for the original training code. The command below runs CPU checks only. The launch takes a separate `--submit` after allocation.

```bash
replay=$(mktemp -d)
export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
git archive 6a904a52e706a0474157964ba51f1ce80b2bbc64 | tar -x -C "$replay"
cd "$replay"
git apply "$study/replay.patch"
bash "$study/replay.sh" md-replay32-1223
```

Use `watch_source.py` to recover the training history. Place the small `dev/neurons-*.json` summaries under `replay/` beside the two history files and run `replay_readout.py` to produce per-layer paired measurements.

### 2026-12-23 · Full Mochi is weak before threshold crossings, while d2048 retains useful routed outputs

**Decision.** Use the 32-layer d2048 replay to study timing of norm shrinkage. Its early ablations give little support for using this rung to predict the functional effect of removing early experts from full Mochi. A training intervention that rescues norms alone still needs an intact-loss test.

Each number below is a mean loss increase in nats/token on the same 64 Paloma excerpts. Mute only the routed outputs in layers 0–2 or, in a separate pass, the three layers starting halfway through the network. The last column gives the paired difference ±1.96 standard errors across excerpts. A positive difference means the middle window matters more. One seed per model leaves training variance unmeasured.

| Model | Step | L0 below 0.3 | Intact loss | Early Δ | Middle Δ | Middle minus early |
|---|---:|---:|---:|---:|---:|---:|
| d2048 22L | 6,000 | 4.05% | 2.06140 | 0.21414 | 0.06864 | −0.14550 ± 0.03311 |
| d2048 32L | 16,136 | 61.63% | 2.00332 | 0.06145 | 0.06591 | +0.00446 ± 0.00910 |
| Mochi 48L | 6,000 | 0% | 1.91225 | 0.00164 | 0.02221 | +0.02056 ± 0.00354 |
| d2048 22L | 12,000 | 3.94% | 1.96019 | 0.10353 | 0.06998 | −0.03355 ± 0.01584 |
| d2048 32L | 32,272 | 62.46% | 1.93861 | 0.07202 | 0.05973 | −0.01229 ± 0.01063 |
| Mochi 48L | 12,000 | 50.36% | 1.80561 | 0.00272 | 0.02013 | +0.01740 ± 0.00286 |

**Mochi.** Zero out of 3,538,944 routed neurons in layers 0–2 fell below 0.3 at step 6,000. By 12,000, the respective fractions were 50.36%, 26.95% and 0.61%. All 384 experts in each of layers 0 and 1 had crossings. Zero units in layers 0–2 or 24–26 met the stricter criterion at either save. The drop in functional contribution relative to the middle is already visible before any observed 0.3 crossings. This rules out a requirement for concurrent threshold crossings. It cannot rule out earlier changes above the threshold or transient events between saves. At these early saves even joint routed plus shared ablation costs little (+0.00474 and +0.00600). The large joint penalty seen at the end of training is absent here.

**d2048.** Both 32-layer checkpoints show substantial early routed penalties on web and code separately. The first +0.01 crossing is at N=1 then N=2. On the 22-layer ladder, all five saves cross at N=1. Both Mochi saves first cross at N=5. At step 6,000 the +0.01002 penalty at N=5 is borderline. At step 12,000 it goes from +0.07795 at N=5 down to +0.01988 at N=6, so cumulative ablation is sensitive to interactions.

**Reproduction.** Both 4-H100 BATCH jobs succeeded on East-02a in about 14 minutes each including setup. Source [2f92f9e4bb3](https://github.com/marin-community/marin-logbooks/tree/2f92f9e4bb3/logbooks/165-mochi-dead-neurons/ladder). The [prefix](prefix-loss.html?study=ladder) and [isolated](isolated-loss.html?study=ladder) reports include all nine checkpoints, per-domain measurements and all three mask types. Compared all 9 × 34 × 64 losses in the logs against the result archives exactly. Cross-checked the earlier six-expert subsample counts against both full exports in each measured layer. The sampled layer-0 estimate at 12,000 was 53.75%. The early token view uses all experts, while the longitudinal view holds the sample fixed across 27 saves.

```bash
study=logbooks/165-mochi-dead-neurons/ladder
bash "$study/eval.sh" us-east-02a md-ladder-a-1223 4 old:6000 new:16136 full:6000 old:3000 old:9000
bash "$study/eval.sh" us-east-02a md-ladder-b-1223 4 old:12000 new:32272 full:12000 old:15000
```

The separate one-rack replay entered the BATCH queue at 21:18 UTC as `md-replay32-1223-coord/grug-train-md-replay32-1223`. It retains capacity factor 1.15 to match the historical baseline. Any future dropless comparison should use the same one-rack setup.
