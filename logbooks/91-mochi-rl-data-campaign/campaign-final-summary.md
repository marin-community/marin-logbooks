# Mochi RL campaign wrap-up — 2026-12-01

All campaign training is terminal. The Dec1 09:00 EST freeze remains in force for this study; no new training, restart, resume or probe is planned. The last two canonical wrap-up evals are sealed: **L3r best-EMA75=0.572184289201743 (433/434)** and **scale2 native25=0.5991257580665698 (430/434)**. Model manifests match the submitted exports; both use frozen Micro210 policy9d850b9f. Scores below are pooled by scored-row counts, not benchmark-macro averages.

## LR, duration and sampling conclusions

**A moderate LR improved validation on the training mix; longer training did not show a clear further gain.** Validation is a fixed in-training subset, not an independent holdout: the200-row selection usually attempted194 rows, with variable scored coverage. The .715 control has no val curve. All legacy LR arms share seed20261020 and the exp3-v5 SFT2100 initializer; S50 replication measures rollout/async variation under that shared seed.

At step50, paired scored-row bootstrap (10,000 resamples, seed20261130) gives 3e-5 versus1e-5 +0.065574,95%CI[0.010929,0.120219],n183. Low3e-6 versus ratio3e-5 gives +0.092711,[0.027268,0.158210],n183. Trunk-only versus ratio-preserving3e-5 is0.000000,[-0.060109,0.060109],n183. These intervals describe row sampling, not replicated training runs. Original L3/L10 held ordinary Adam fixed, contrary to #12103’s fixed Adam/Muon ratio; r-arms restore13:3. Matched drift scales approximately0.3x/1x/3x with LR on ratio arms; trunk-onlyL3 moves Muon groups3.06–3.10x and ordinary Adam1x.

S50→100 is +0.027322,[-0.021858,0.076503],n183. L3r50→100 is−0.021858,[-0.076503,0.032787],n183; its unseen-at-both subset is−0.023256,[-0.081395,0.034884],n172. L3r50→75 is+0.000055,[-0.054536,0.049290],n183; unseen-at-both+0.005780,[-0.046387,0.057803],n173. Thus the evidence does not establish a benefit beyond50. Complete exposure history is unavailable for S/L3/low; unseen comparisons there are unavailable. L3r additionally has a step0 anchor, EMA5 and an extra step25 eval-drain, unlike the earlier50-step comparisons.

The1e-4 arms degraded severely. L10r reward13→16 fell about0.39→0.08 while mismatch KL reached0.83; stale1 later reached KL1.93, reward26–35=0.000591 and val25=0. Canonical Micro210 confirms collapse. A10x update plus staleness is a plausible mechanism, but the staleness1 run also collapsed and changed layout/runtime, so causality is not isolated. Legal max-length OOMs are separately recorded as trainer layout defects. Router entropy/expert concentration and gradient-clipped fraction were not logged as scalar series; PPO clip fraction is a different statistic.

## LR arms: final state and Micro210

| Arm / execution | Training disposition | Evaluated checkpoint; Micro210 (scored) |
|---|---|---|
| Control .715,1e-5 | finished50; no val |50;0.611890421 (422/434)|
| S .731,1e-5 | ended early full116, final native115, cgroup leak |50 replicate0.598958414 (432/434); best1000.598656736 (431/434)|
| L3 .732,3e-5 trunk | finished50 |50;0.566711317 (432/434)|
| L10 .733,1e-4 trunk | full32; legal-length CUDA OOM on update33; no resume |native30;0.023153633 (432/434)|
| L3r .735,3e-5 ratio | stopped full150 on host/Ray failure; planned250 uncompleted |raw-best50:0.594390293 (432/434); EMA-best75:0.572184289 (433/434)|
| L10r .736,1e-4 ratio | terminated early full16 for degradation; native15; separate layout OOM |15;0.009259259 (432/434)|
| Low .737,3e-6 ratio | finished50 |50;0.590970127 (431/434)|
| Stale1 .738/.742/.743 | each full2; host-kill/ephemeral infra, no native |not evaluated; fresh infra retries preceded final745|
| Shape1 .741→.744,3e-5 ratio |741evicted full5;744full-state resumed and finished50 |50;0.609667759 (430/434)|
| Stale1 .745,1e-4 ratio | terminated early full35 for degradation; best25/final35 kept |25;0.000000000 (433/434)|
| Scale2 .739,128x16 | full26; update27 P2P receive stride overflow; no resume |25;0.599125758 (430/434)|
| Scale4 .740,256x32 | unrun/unqualified: cache-fix probe still host OOM |none|

Micro210 did not select the same LR as mix validation: control.715 and shape1 are the strongest observed transfer scores here, with differing scored coverage and no repeated-training uncertainty estimate. Scale2 val25=0.53125 is encouraging but has no matched-budget proof of improvement; it uses4x samples/update and ended after26steps. Scale4 was not silently downscaled.

## Validation by step

Values are unshaped verifier score (scored/194), except where stated. An unlogged score is unavailable; no anchor is reconstructed.

| Execution | Step: score (scored) |
|---|---|
|.731 lr-s-150|50: 0.464480874 (183); 100: 0.491803279 (183)|
|.732 lr-3e-5|50: 0.527173913 (184)|
|.735 lr-3e-5-ratio|0: 0.453551913 (183); 25: 0.480874317 (183); 50: 0.530054645 (183); 75: 0.527228261 (184); 100: 0.505434783 (184); 125: 0.477011494 (174) ineligible|
|.737 lr-3e-6-ratio|50: 0.434966356 (184)|
|.739 lr-3e-5-ratio-scale2|0: 0.442708333 (192); 25: 0.531250000 (192)|
|.744 lr-3e-5-ratio-shape1|0: 0.427083333 (192); 5: 0.445595855 (193); 25: 0.492146597 (191); 50: 0.515957447 (188)|
|.745 lr-1e-4-ratio-stale1|25: 0.000000000 (193)|
|.715/.726 controls|no val curve|
|.733/.736|no logged val score found, despite consumed eval-before-train flag|

L3r EMA5 at25/50/75/100:0.480874317/0.510382514/0.518362078/0.512992278; selected75. Raw-best is50 (0.530054645). Val125 is coverage-ineligible (174<180); val150 is unsealed. Shape1 composite shaped scores at5/25/50 are0.279792746/0.376963351/0.436170213, distinct from verifier0.445595855/0.492146597/0.515957447; EMA5 selects50 (0.493625264). Scale2 verifier and composite coincide at0/25. Earlier data-mix runs did not record comparable val curves.

## Data sweep final states

| Mix | Full steps / disposition | Micro210 (scored) |
|---|---|---|
|v2-mix-033|50; finished50|0.586227660 (431/434)|
|v2-mix-009|34; both712/717 reached34, OOM hold; no eval|not evaluated|
|v2-mix-017|50; finished50; Calibforge-contaminated|0.601954503 (429/434)|
|v2-mix-019|50; finished50|0.561378518 (432/434)|
|v2-mix-028|49; host OOM at49/50; native45 evaluated, recovery734 abandoned|0.570434874 (431/434)|
|v3-mix-014|50; finished50|0.601401000 (425/434)|
|v3-mix-048|50; finished50|0.572771096 (429/434)|
|v3-mix-007|3; 533stop-arm held at3; protected|not evaluated|
|v2-mix-043|50; finished50|0.599764268 (428/434)|
|v2-mix-026|50; finished50|0.611890421 (422/434)|
|v3-mix-036|50; finished50|0.584294312 (433/434)|

Calibforge finding:742/787 sampled trajectories failed because /tests/test.sh was missing. Affected mixes require the campaign contamination notes; .728 must not be treated as a clean Calibforge comparison. Mix028 had steady reward near0.644 before host OOM; its evaluated45 score is0.570434874 (431/434), not a completed50 result.

## Infrastructure findings and adopted fixes

- Export-manifest binding and old consumed-config keys caused eval/export handoff failures; wrap-ups used sealed native-to-HF exports and the canonical coordinator eval path with required judge secret preflight.
- Dying sandbox cgroups consumed host memory; bounded reuse/teardown passed66.2minutes and94k lifetimes. S ended early. Pinned host cache release20642114c6 and private OCI overlay4e27842729 address separate RAM/2TiB ephemeral failures; /tmp was about1GiB after overlay versus117GiB before. .735’s later Ray host failure is recorded separately; its272.53GB process belonged to its container, but exact allocator/program was not preserved.
- Legal max131072context/98304response disqualifiedPP16/CP4 at8.18% headroom. PP24/CP4/TP1/BF16/EP4 qualified with13.12% worst margin; sizing guard enabled,176 vs144 totalGPUs. Chunking failed the unchanged numerical tolerance. This LR qualification does not qualify closure FTPO/CP1.
- Full-minibatch GPU staging failed scale2; bounded1F1B streaming342037afe4 qualified scale2 at12% worst GPU margin. Scale4 still hit host/Ray95% pressure (909.34/955.71GB) on the cache-fix probe. The BF16 head probe failed an a2a Q48/KV6/CP4 geometry assertion, so no numerical head comparison completed.
- OptimizerPP16→PP24 conversionr2 restored exact start state. A/A unconverted updates also differed on64/64 ranks, up to6.1e-5 BF16: backward/update numerics are not bit-repeatable on this setup; conversion exonerated. Recovery734 was abandoned on cost/benefit grounds; no more reshard proofs.
- Scale2’s update27 failure is `Stride calculation overflowed` in PP23/SP2 forward receive allocation (actor94); receive shape values were not preserved. Upstream cause is unresolved; no hardware/OOM/collapse attribution. [Incident1139](https://marina.oa.dev/echo/wiki/1139).

## Unrun work and evidence

Unrun: scale4, .734 recovery, the remaining data-ablation queue, and the remaining100steps of L3r’s250-step plan. No AdamW or Snowball grid was run. All other zero-step rows remain held; their exact names and states are preserved in the final typed tracker snapshot. No follow-on training is implied by this wrap-up. New structure-closure work is separately authorized under logbooks#104.

Sources: frozen EvalDash sealed records/model manifests; Iris terminal children; Finelog hub training/eval telemetry; native best-checkpoint/selection receipts; existing dumped-eval paired analysis. Exact score and coverage summaries and the typed final tracker are stored under `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/lr-step-results/20261201-wrap/`. Small receipts and raw traces remain evidence. A subsequent user-approved cleanup will back up the top3 Micro210 models to gated private HF, then remove data-sweep/LR checkpoints; it excludes SFT, Doom/loop-guard and #104 inputs. The cleanup worker owns verification and the deletion ledger; this report does not claim those deletions completed. No large data was downloaded locally.
