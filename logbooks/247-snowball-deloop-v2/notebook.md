# Logbook #247: Snowball v0.25 De-Loop v2 (Post-Mortem & Mechanistic Redo)

- **Coordinating issue:** `marin-community/marin-logbooks#247`
- **Prior work:** `marin-community/marin-logbooks#242` (failed Snowball Snappy port), `#203` (Mochi Snappy `H3-orth-posgate128`), `#198`, `#208`
- **Target model:** `open-athena/Marin-Snowball-67B-A2B-v0.25` (M1-d merge, Grug MoE: 26 layers, hidden size 2560, 20 Q heads, 5 KV heads, `head_dim=128`, `global_every=4`, `sliding_window=2048`, 256 experts / top-4)
- **Baseline checkpoint (`cw-rno2a`):** `s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226/m1-d`
- **Prior `#242` Snappy sidecar (`cw-rno2a`):** `s3://marin-rno2a/marin/experiments/snowball-v025-followup/exports/snappy/h3_orth_runtime_hook.npz` (`sha256: 07a3f0c7ef2bbc07a26604bbd684259da7860629fa214f50cdc7260ae051335b`)

---

## Stage 1: Post-Mortem of the Failed `#242` Snowball Snappy Port

On 19 jointly sealed December-policy benchmarks (`n = 7,347` matched trials per arm; `stage2-interim-paired.md`), the `#242` Snowball interventions performed as follows:

| Arm | Equal-bench Primary Score | Runaway Loops | Exact Repeats | Notable Regressions |
| --- | ---: | ---: | ---: | --- |
| Baseline (`m1-d`) | 32.46% | 159 | 246 | — |
| Static brake (`L19H03 +1.0, L22H07 +1.0, L23H17 +0.5`) | 32.56% | **267 (+67.9%)** | **321 (+30.5%)** | `mrcr` −2.74 pp (`[-4.88, -0.61]`); `arc-agi-2` loops `100 -> 176`; `longbench-v2` `3 -> 21`; `mrcr` `8 -> 31` |
| Snappy (`H3-orth-posgate128`) | 32.71% | **151 (−5.0%)** | **240 (−2.4%)** | `arc-agi-2` **−1.11 pp (`1.67% -> 0.56%`, 95% CI `[-2.49, -0.14]`)** |

### Executive Root-Cause Summary

Live vLLM instrumentation (`postmortem-vllm-03`, 4× H100 `DP4/EP4` with `torch.compile` and CUDA graphs enabled) and full audit of `#242`'s training logs and sidecar establish that **the hook did load and execute inside vLLM's compiled CUDA graphs**—it was not a deployment no-op. Instead, `#242` failed due to five compounding mechanistic and data defects:

1. **Tiny, contaminated trace dataset (65 loops total; 27.5% benign ARC grids mislabeled as loops):** Reusing `#198`'s `<=600` row / `<=14` pair cap discarded ~96% of Snowball's 1,621 baseline December runaway loops, labeled 14 benign finished `arc-agi-2` grids as training "strict loops", and left a single-benchmark validation set (`14/14` from `ifbench`) with **zero `P > 2048` validation loops**.
2. **Wrong intervention architecture (zero copier cuts; only positive scaling on heads that made loops +68% worse):** Unlike Mochi Snappy—which cut 8 global copier heads by `−0.50` to `−0.80`—Snowball `#242` cut **zero** copier heads, leaving Snowball's dominant global gas-pedal copier `L19H00` (`signed_eff = +0.0947`, 4× larger than any brake) untouched, while gating only positive boosts (`L19H03 +1.0, L22H07 +1.0, L23H17 +0.5`) to the exact three heads whose static boost **increased runaway loops by +68%**.
3. **Low held-out probe recall and noisy SAE features:** At the deployed `p995` threshold (with sharp `sharpness = 8.0`), the `L21` probe—which doubles as the shared `f1_latch` for both SAE clamps—had only **28.5% onset TPR / 45.9% in-loop TPR** on the 14-trace `ifbench` val set (`L22` probe: **23.3% / 33.9%**). Exported SAE features had weak validation AUCs (`L22`: `0.59–0.84`, p99 recall `3%–28%`; `L23`: max `0.757`, down to `0.346` below chance) and were placed at `L22, L23` instead of Snowball's `L[-3], L[-2]` (`L23, L24`).
4. **Live vLLM firing and logit effect too weak to exit real loops (`0/17` top-1 flips; 73–79% stay looping):** When real out-of-sample Snowball December runaway prefixes (`n = 17`) are replayed through unmodified `#242` `H3OrthWorker` in vLLM with CUDA graphs ON, `layer.forward` and `apply_xsa` execute on 100% of calls, `L19`/`L22` gates fire on `7.3%`/`7.0%` of prefix tokens (vs `0.25%`/`0.03%` on controls), and `L23` collapses to `1.19%`. Logprobs shift (`mean |Δlogprob| = 1.60`, `max = 13.28`, `KL = 0.048`), yet next-token top-1 flips are **`0/17` (0%)** and **73.3% greedy (`11/15`) / 78.6% sampled (`11/14`) continuations remain stuck in the exact loop** (vs 50–70% exit on `#242`'s own in-sample calibration traces).
5. **No pre-eval loop-exit replay gate:** `#242`'s parity job (`h3-parity-05`) only tested 4 clean Eval Lite prompts (4,096 tokens) where gates barely fired, and `trigger-replay-01` only checked whether any single token per trace crossed `p >= 0.5`.

---

### Detailed Evidence

#### 1. Trace Counts and Dataset Contamination (`calibration-replay-02`, `shared-fit-probes-01`, `mech-rank-readback-01`)

| Split / Cohort | `#242` Trace Count | Token Count | Source / Notes |
| --- | ---: | ---: | --- |
| Strict loops (train) | **51** | 19,407 pos (onset+in-loop) | **14/51 (27.5%) are benign finished `arc-agi-2` grids** (`unit='4, '`, `[7,7,7]\n[7,0,7]\n`, etc.) |
| Strict loops (val) | **14** | 7,815 loop | **100% from one benchmark (`ifbench`)**; `0` from `gpqa-diamond`/`imo-proofbench`/`pdbthink`; **`0` with `P > 2048`** |
| Non-loop controls | **65** (51 tr / 14 val) | 6,272 val clean + 1,344 val benign | Matched pairs from the same capped scan |
| Rambling loops | **32** (20 tr / 12 val) | — | Only `1/12` (8.3%) val rambling traces crossed `latch >= 0.5` in onset/in-loop |
| Legitimate copy controls | **200** (149 tr / 51 val) | 11,611 val copy | Synthetic copy panel |
| **Total calibration panel** | **362** | **115,306** (`75,538` probe train; `87,507` SAE train / `27,799` val) | Discarded ~96% of the **1,621 runaway loops** (1,788 exact repeats) in Snowball's 23 baseline December runs |

Training probes and SAEs to treat benign `arc-agi-2` grid rows as "strict loops" directly explains why Snappy regressed `arc-agi-2` primary score (`1.67% -> 0.56%`, `−1.11 pp`, 95% CI `[-2.49, -0.14]`) while leaving `arc-agi-2` runaway loops essentially flat (`100 -> 98`).

#### 2. Selected Layers, Heads, Directions, and Features (`mech-rank-readback-01`, `shared-fit-probes-01`, `shared-fit-sae-22/23-03`, `SIDECAR_AUDIT_JSON`)

**OV Scan (`mech-rank-readback-01`) — Gas-Pedal Copiers (ALL OMITTED by `#242`) vs. Brakes (ONLY ones `#242` boosted):**

| Role | Head | Global? | `signed_eff` | `ov_margin` | `did_copy` | `gt2k` | `norm` | `#242` `delta_scale` |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gas (copier)** | `L19H00` | Yes | **+0.0947** | +0.0413 | **0.3292** | **0.2575** | 6.97 | **0.0 (omitted)** |
| **Gas (copier)** | `L18H04` | No | **+0.0291** | +0.0720 | 0.1368 | 0.0000 | 2.95 | **0.0 (omitted)** |
| **Gas (copier)** | `L19H01` | Yes | **+0.0228** | +0.0242 | 0.1799 | 0.1644 | 5.24 | **0.0 (omitted)** |
| **Gas (copier)** | `L19H14` | Yes | **+0.0130** | +0.0401 | 0.1133 | 0.1162 | 2.85 | **0.0 (omitted)** |
| **Gas (copier)** | `L22H06` | No | **+0.0124** | +0.0533 | 0.0801 | 0.0000 | 2.91 | **0.0 (omitted)** |
| **Gas (copier)** | `L22H05` | No | **+0.0076** | +0.0489 | 0.0801 | 0.0000 | 1.94 | **0.0 (omitted)** |
| **Gas (copier)** | `L19H07` | Yes | **+0.0064** | +0.0101 | 0.1953 | 0.1642 | 3.22 | **0.0 (omitted)** |
| Brake? | `L19H03` | Yes (KV-grp 0) | −0.0233 | −0.0662 | 0.0978 | 0.0956 | 3.61 | **+1.0** |
| Brake? | `L22H07` | No | −0.0076 | −0.0851 | 0.0369 | 0.0000 | 2.41 | **+1.0** |
| Brake? | `L23H17` | Yes | −0.0065 | −0.0409 | 0.0343 | 0.0296 | 4.63 | **+0.5** |

Notice that `L19H03` shares GQA KV-group 0 (`H00..H03`, group size 4) with the #1 and #3 copiers (`L19H00`, `L19H01`), and static scaling of `{L19H03, L22H07, L23H17}` **increased runaway loops by +67.9% (`159 -> 267`)**, proving this head set is causally counterproductive when boosted without cutting copiers.

**F2 Linear Probes (`shared-fit-probes-01`, held-out `ifbench` val set, `sharpness = 8.0`, `pos_gate = [128, 256]`):**

| Probe (Target Layer) | Sidecar `‖w‖₂`, `b` | `p995` Thr | Val AUC (onset / in-loop / `>2k`) | `@p995` Onset TPR | `@p995` In-loop TPR | `@p995` Clean / ARC / Copy FPR |
| --- | --- | ---: | --- | ---: | ---: | --- |
| `L18` (`f2_L19`) | `5.806`, `−1.498` | 2.5256 | `0.9924 / 0.9977 / 0.5000 (empty)` | **42.1%** | **64.7%** | `0.03% / 0.00% / 0.00%` |
| `L21` (`f2_L22` & **`f1_latch`**) | `4.193`, `−1.014` | 2.4421 | `0.9874 / 0.9961 / 0.5000 (empty)` | **28.5%** | **45.9%** | `0.03% / 0.00% / 0.00%` |
| `L22` (`f2_L23`) | `3.643`, `−0.832` | 2.4832 | `0.9839 / 0.9947 / 0.5000 (empty)` | **23.3%** | **33.9%** | `0.02% / 0.00% / 0.00%` |
| `AND(L18, L21, L22)` | — | `p995` | — | **20.5%** | **31.0%** | `0.016% / 0.00% / 0.00%` |

**F1 JumpReLU SAE Clamps (`shared-fit-sae-22-03`, `shared-fit-sae-23-03`, `alpha = 8.0`, exit-orthogonalized):**

| Layer | Recipe | Val Cos | Val Mean L0 | Exported Features | Feature Val AUC (min / med / max) | `@p99` Recall / Precision |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `L22` | Raw residual (`d = 16384`) | 0.9004 | 157.3 | 16 | `0.592 / 0.703 / 0.837` | Recall `3.0%–27.9%`; Precision `49.8%–79.3%` |
| `L23` | `unit_rms` (`d = 8192`) | 0.9085 | 268.3 | 12 | `0.346 / ~0.61 / 0.757` | Several exported features **below chance (`0.35–0.51`)** |

#### 3 & 4. Live vLLM Gate Firing, Logit Deltas, and Continuation Loop-Exit (`postmortem-vllm-03`)

Measured directly on `cw-rno2a` (`4× H100`, `DP4/EP4`, `torch.compile` + CUDA graphs ON, `postmortem_vllm_diag.py`, output `s3://marin-rno2a/marin/experiments/snowball-deloop-v2/postmortem/vllm_diag_v3.json`) comparing:
- **Server A:** Baseline Snowball v0.25
- **Server B:** Exact unmodified `#242` `H3OrthWorker` + sidecar `07a3f0c7...`
- **Server C:** `TelemetryH3OrthWorker` (identical forward math + CUDA-graph-safe counter buffers)

**Live vLLM Execution & Gate Firing Rates (Server C, all prefix tokens):**

| Cohort (`n`, total tokens) | Layer | `xsa_calls / fwd_calls` | Gate `p >= 0.5` Rate | Gate Mean `p` | Clamp Nonzero Rate | Clamp Mean Rel `‖Δh‖/‖h‖` | Clamp Max Rel `‖Δh‖/‖h‖` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `oos_runaway_loop` (17, 89,847 tok) | `L19` | `55 / 55` | **7.34%** | 0.0741 | — | — | — |
| `oos_runaway_loop` (17, 89,847 tok) | `L22` (`f1_latch`) | `55 / 55` | **6.96%** | 0.0707 | 19.67% | 4.17% | 175.6% |
| `oos_runaway_loop` (17, 89,847 tok) | `L23` | `55 / 55` | **1.19%** | 0.0128 | 13.65% | **0.74%** | 77.1% |
| `cal242_strict` (10, 55,029 tok) | `L19 / L22 / L23` | `47 / 47` | `3.63% / 3.57% / 0.74%` | `0.038 / 0.037 / 0.008` | `— / 24.1% / 9.9%` | `— / 2.17% / 0.25%` | `— / 148% / 66.8%` |
| `non_loop_control` (7, 36,047 tok) | `L19 / L22 / L23` | `73 / 73` | `0.25% / 0.03% / 0.01%` | `0.003 / 0.0005 / 0.0002` | `— / 2.5% / 1.0%` | `— / 0.004% / 0.0004%` | `— / 26.4% / 3.3%` |

**Live vLLM Logit Deltas & 128-Token Continuation Loop Exit (Server A Baseline vs. Server B Unmodified `#242` `H3OrthWorker`):**

| Cohort | `n` | Next-Token Top-1 Flips | Mean `\|Δlogprob\|` (p95 / max) | Mean Approx KL | Greedy Still Looping (Base -> `#242`) | Sampled (`T=0.6, p=0.95`) Still Looping (Base -> `#242`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `oos_runaway_loop` (real Dec OOS) | 17 | **0 / 17 (0.0%)** | `1.60` (`6.33` / `13.28`) | `0.0484` | **`15 -> 11` (26.7% exit; 73.3% stuck)** | **`14 -> 11` (21.4% exit; 78.6% stuck)** |
| `cal242_strict` (`#242` in-sample) | 10 | **0 / 10 (0.0%)** | `1.03` (`3.15` / `5.36`) | `0.0525` | `10 -> 5` (50.0% exit) | `10 -> 3` (70.0% exit) |
| `non_loop_control` | 7 | `0 / 7 (0.0%)` | `0.115` (`0.223` / `0.615`) | `0.00038` | `0 -> 0` | `0 -> 0` |

#### 5. Hook Loading in Production East 02A Eval Runs

Inspection of East 02A Snappy inference worker logs (`snowball-v025-242-snappy-east02-recovery-02/.../inference-worker-*`) confirms:
- `worker_cls: 'skyrl_train.inference_engines.vllm.grug_h3_worker.H3OrthWorker'`
- `additional_config: {'h3_orth_metadata_path': '/tmp/vllm_server_.../h3-orth-metadata'}`
- Sidecar manifest and SHA-256 `07a3f0c7ef2bbc07a26604bbd684259da7860629fa214f50cdc7260ae051335b` match identically.
- `torch.compile` and CUDA graph capture (`0.16 GiB`) ran with `hook-compile-cache`.
- The absence of `Loaded frozen H3-orth probes` in worker stdout was only because `grug_h3_worker.py` logs on `skyrl_train.*`, which has no console handler under vLLM's logger setup. Server B/C above prove `H3OrthWorker` genuinely executes both `layer.forward` and `apply_xsa` inside the compiled graph.

---

## Plan for Stages 2–4 (Redo With Proof)

1. **Stage 2 (Large, Clean, Family-Disjoint Corpus):** Harvest all 23 sealed Reno baseline December runs (17,698 trials, ~1,621 runaways) plus East 02A Snappy/Static traces (in-region CPU job on `cw-us-east-02a`) using the canonical `#198`/`#203` 3-way detector (`detectors_3way` + `classifier` separating benign finished ARC grids from real runaways), and generate additional Snowball v0.25 multi-seed rollouts on loop-prone benchmarks if needed to reach **thousands of distinct loop onsets** across all period buckets (`<=64`, `65..2048`, `>2048`). Hold out entire benchmark families (`ifbench`, `mrcr`, `pdbthink`, `gpqa-diamond`, `livecodebench`) so selection never sees eval families, while keeping `>2048` loops, benign ARC grids, and disjoint Item 3 copy controls in both train and val.
2. **Stage 3 (Real Mechanism + Pre-Eval Verification Gates):**
   - Run a clean full-26-layer Snowball v0.25 OV scan + causal single-head/group ablation on the new corpus: directly test **cutting Snowball's gas-pedal copiers (`L19H00/H01/H14/H07`, `L18H04`, `L22H05/H06`, and any newly discovered copiers across all 26 layers)** and identify why boosting `L19H03/L22H07/L23H17` made loops +68% worse.
   - Train hard-negative-aware F2 probes (explicitly upweighting benign ARC grids + Item 3 copy controls) and JumpReLU SAEs on `>=300k–500k` tokens across late layers (including `L23, L24 = L[-3], L[-2]`) with exit-subspace orthogonalization.
   - Pass **all three gates** before spending December eval compute: (a) pytest unit tests for hook math & synthetic gate behavior, (b) vLLM vs. Megatron same-token parity on **both clean AND active-gate loop-onset prefixes**, and (c) live vLLM replay test (compilation & CUDA graphs ON) proving high gate firing on held-out-family loop onsets, **most continuations exiting the loop**, and controls + Item 3 copy preserved.
3. **Stage 4 (Matched December-Policy Proof):** Run matched tasks & seeds on `marin-2026-12-10` in `cw-rno2a` (BATCH, compilation & CUDA graphs ON), proving `>=50%` runaway-loop reduction (paired 95% CI excluding `<50%`), reduced exact repeats, and no significant overall primary-score regression.
