---
title: "Push Mochi SFT2 looping below Arm D: long, short, and residual loops"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/203"
related_issues:
  - "https://github.com/marin-community/marin-logbooks/issues/198"
  - "https://github.com/marin-community/marin-logbooks/issues/115"
  - "https://github.com/marin-community/marin-logbooks/issues/77"
research_branch: "codex/203-mochi-loop-v2"
marin_base_revision: "a9b155a824d9ca51c035233256e2f77fb5c3c422"
archive_template_revision: "23ecd7f3cd45df92a30a56446cfbdc0d654d3467"
status: active
---

# Push Mochi SFT2 looping below Arm D: long, short, and residual loops

## Question and decision criteria

- Goal and why it matters: Follow up on `#198` (`Arm D`, 6-head static attention rescaling that cut Mochi SFT2 runaway verbatim loops from `43.2% -> 22.1%` and raised the 4-benchmark average score `+10.6` points to `53.4%`) to diagnose and reduce the remaining 171 exact-repeat items across three distinct buckets:
  1. **Long loops (period > 2,048 tokens):** `54 -> 58` items under Arm D, outside Layer 46's 2,048-token sliding window and therefore governed by the 12 global no-RoPE layers (`3, 7, ..., 47`).
  2. **Short loops (period ≤ 64 tokens):** `50 -> 51` items (48 on `arc-agi-2`). Determine first whether these are genuine runaway loops or legitimately repetitive grid outputs (comparing repeated spans against gold reference grids and stop reasons), and target only real degenerate loops.
  3. **Residual medium loops (period 65–2,048 tokens):** `146 -> 62` items. Identify what drives the remaining 62 loops (Layer 46 scale strength, per-head `attn_gate` closure on neighboring brakes, other KV groups, neighboring layers) and test refined static edits (or a small conditional gate if static edits harm non-loop accuracy).
- Baseline and alternatives:
  - **Arm 0 (Baseline):** Unmodified Mochi SFT2 (`step-404731`, `s3://marin-us-east-08a/marin/models/mochi-sft2/ricardo-lean-repair-books/step-404731/hf`).
  - **Arm D (#198 Winner):** 6-head OV push-pull (`L46H02/03, L43H00 × 0.5`; `L46H00, L35H01 × 2.0`; `L46H01 × 1.5`).
  - **Alternatives to test:**
    - **Static head edits (Arms E, F, G):** Global-layer OV-signed edits stacked on Arm D (Arm E); stronger Layer 46 + neighboring-layer local edits + global edits (Arm F); aggressive push-pull boundary test (Arm G).
    - **Arm F1 (SAE / transcoder feature intervention, DIRECTIVE-1229-0920):** Train sparse autoencoders on Mochi SFT2 token-level residual activations at layers 43–46 plus implicated global layers (`L35, L39, L43`), identify features that separate loop onset and in-loop states from controls across held-out benchmarks, and intervene by clamping/ablating the top loop features at inference inside a CUDA-graph-safe vLLM hook.
    - **Arm F2 (Probe-gated conditional intervention, DIRECTIVE-1229-0920):** Use the `#198` pre-onset residual probes (`L43–L45`, AUC `0.94–0.98` at `128–256` tokens pre-onset) or retrained versions to conditionally trigger head scaling (Arm D / refined) or F1 feature clamping only when the probe predicts an imminent loop, using branchless CUDA-graph-safe tensor gating inside vLLM (`FULL_AND_PIECEWISE` CUDA graphs ON).
- Evidence needed to choose:
  - Production BF16 vLLM (`TP1/DP16/EP16`, `FULL_AND_PIECEWISE` CUDA graphs enabled) paired evaluations on the same 4 benchmarks (`genomeqa`, `arc-agi-2`, `ifbench`, `gpqa-diamond`, `limit=80`) plus at least one held-out benchmark not used for head selection (`livecodebench`, `pdbthink`, or `supergpqa-2500`).
  - 2-seed confirmation on the final candidate(s) vs. Arm 0 and Arm D.
  - Period-bucket table, runaway strict / `#115` strict / length-stop rates, primary score, paired W/L with McNemar p-values, and rambling checks (including R9+G1 LLM judge if Together secret is available).
- Constraints:
  - Compute: GB200 on `cw-us-east-08a` at `BATCH` priority, job prefix `/benfeuer/loopv2-`, no artificial job timeouts, temporary `.safetensors` shards purged after evals seal.
  - Reuse `#198` traces (`traces/v2`), activations (`activations/v2`), and sealed evals (`evals/v1`) under `s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/`.
  - All new checkpoints, evals, and analyses stored under `s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/`.

## Baseline

- Date: 2026-12-29
- Published source revision: `a9b155a824d9ca51c035233256e2f77fb5c3c422` (Marin `main`)
- Reference `#198` Arm 0 vs. Arm D (560 paired trials, `seed=0`, commit `46631050673`):
  - **Arm 0:** Macro primary `42.81%`, runaway strict `43.23%`, `#115` strict `45.05%`, length stops `44.12%`, non-strict length stops `0.16%`; period counts `P<=64: 50`, `65..2048: 146`, `>2048: 54` (`250` total exact repeats).
  - **Arm D:** Macro primary `53.38%` (`+10.57pp`), runaway strict `22.14%` (`-21.09pp`), `#115` strict `23.80%`, length stops `24.74%`, non-strict length stops `0.94%`; period counts `P<=64: 51`, `65..2048: 62`, `>2048: 58` (`171` total exact repeats, `115` on `arc-agi-2`).

## Entries

### 2026-12-29 - Program kickoff and Phase 1 diagnostic design

- Created coordinating issue `marin-community/marin-logbooks#203` and cross-linked `#198`.
- Initialized research branch `codex/203-mochi-loop-v2` from Marin `a9b155a824d` with inherited workflows removed.
- Next: run two fast in-region CPU diagnostic jobs on `cw-us-east-08a` reusing `#198` artifacts:
  1. Complete 48-layer OV-sign scan (`L0..47`) joined with Step 2 activations, focusing on (a) all 12 global no-RoPE layers restricted to `P > 2048` onsets & in-loop, and (b) Layer 46 + neighboring-layer anatomy for residual medium loops (`65..2048`).
  2. Complete audit of all 51 Arm D short-period (`P <= 64`) hits against gold answers/grids and stop reasons, plus Arm 0 -> Arm D period-bucket transition matrix and residual medium/long loop forensics.

### 2026-12-29 - Phase 1 complete: global P>2048 OV scan, ARC-AGI-2 gold-grid audit, and residual medium-loop anatomy

- Published source revisions: `93c76664e40` (Phase 1A/1B), `421038ff34c` (Phase 1C + Arm D/E/F/G configs).
- Jobs (all `succeeded` on `cw-us-east-08a`, `BATCH`):
  - `/benfeuer/loopv2-check-evals-secret`: verified OpenBao `secret/tasks/users/me/evals` provides `TOGETHER_API_KEY` for the R9+G1 LLM judge.
  - `/benfeuer/loopv2-phase1a-ov-scan` (1m34s): full 48-layer (2,304-head) OV direct-logit + residual-trace (`tr(W_V W_O)`) scan joined with `#198` Step 2 activations (`activations/v2`). Output: `s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/analysis/phase1a_ov_scan_all48.json`.
  - `/benfeuer/loopv2-phase1b-audit-armD` (3m12s): full Arm 0 -> Arm D period-bucket transition matrix, short-loop audit, and residual medium/long loop forensics over `#198` sealed FineStore evals (`evals/v1`). Output: `s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/analysis/phase1b_armD_loop_audit.json` (`phase1b_summary.json`).
  - `/benfeuer/loopv2-phase1c-gold-grid` (54s): exact gold-grid match of all Arm D & Arm 0 `arc-agi-2` short (`P<=64`) and residual medium (`65..2048`) hits against pinned `ARC-AGI-2` (`f3283f72`). Output: `s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/analysis/phase1c_gold_grid_check.json` (`phase1c_gold_summary.json`).

#### Key findings

1. **Short loops (`P <= 64`: 50 -> 51 in Arm D) — mostly legitimate ARC-AGI-2 grids, not runaway loops:**
   - Arm D already cut real runaway short-period hits by **69%** (`29 -> 9` across 560 items; `genomeqa 15->2`, `ifbench 2->1`, `gpqa 1->0`, `arc-agi-2 11->6`, and only **3** items total—2 `genomeqa`, 1 `ifbench`—are sustained short-period runaway loops).
   - Of Arm D's 48 `arc-agi-2` short hits, **42/48 (87.5%) finished cleanly** (`!length_stop`, `!#115 cheap strict`), **30/48 (62.5%)** match a repeated span in the exact **gold reference output grid** (`29/48` ≥3× in gold), and 4 are exact-match correct answers. The raw count stayed flat (`50 -> 51`) solely because Arm D unblocked 21 more `arc-agi-2` items to finish thinking and print their final grids.
   - The same effect explains **14/33** of Arm D's `arc-agi-2` medium hits (`P = 67..90`, `3 tokens/cell × 24..30 grid columns`): 14/33 finished cleanly (6/14 match gold ≥2×), whereas 0/19 runaway `arc-agi-2` medium loops match gold.
   - Across all 171 Arm D exact-repeat hits: **56 (33%) are benign finished ARC-AGI-2 grids**, and **115 (67%) are real runaway loops** (`58` long `P>2048`, `48` real medium `65..2048`, `9` short length-stops).

2. **Long loops (`P > 2048`: 54 -> 58 in Arm D) — 100% genuine runaways, 57% escaped from shorter loops, driven by global KV-group 0 (`L35`, `L39`, `L43`):**
   - All `58/58` hit the length cap (`57/58` `#115` cheap strict; median period `2,580`, right above Layer 46's 2,048-token window).
   - Arm 0 -> Arm D origin of the 58 long loops: `26` came from Arm 0 medium loops (`65..2048`), `7` from short loops, `16` stayed `>2048` (Arm D fixed `22` of Arm 0's `54`), and `9` from clean.
   - Scanning all 12 global layers (`3, 7, ..., 47`) on `P > 2048` pairs (`n=22`, identical ranking across train and held-out val) shows early global layers (`L03–L23`) are gated off (`gate 0.00–0.13`) and `L47` has near-zero copy mass (`0.003`). Almost all signed global drive sits in **KV-group 0 (`H00–H03`) of `L35`, `L39`, and `L43`**:
     - *Global gas pedals:* `L43H00` (`seff=+0.0196`, `ov=+0.0794`, already `×0.5`), `L35H02` (`gt2k=+0.347`, `gate +0.34`, `seff=+0.0125`, `teff=+0.0069`, untouched!), `L39H01` (`seff=+0.0052`, `tr=+3.49`), `L35H03` (`gt2k=+0.169`, `seff=+0.0039`, `teff=+0.0067`), `L39H02/03` (`seff=+0.0036/+0.0026`).
     - *Global brakes:* `L35H01` (`gt2k=+0.219`, `ov=-0.0313`, `tr=-5.27`, already `×2.0`), `L35H00` (`gt2k=+0.068`, `ov=-0.0152`, `tr=-6.73`, untouched!), `L43H03` (`ov=-0.0380`, `bot1=12%`, strongest direct-logit negative global OV, untouched!), `L31H02` (`gt2k=+0.063`, `tr=-4.39`).
   - Post-Arm-D global `P > 2048` net push-pull balance is still positive (`+0.0460` gas vs `-0.0363` brake = `+0.0097` net).

3. **Residual medium loops (`65..2048`: 48 real runaways left in Arm D) — 82.5% of remaining medium-loop copying drive is STILL `L46H02/03`:**
   - Post-Arm-D medium-loop push-pull balance across all 48 layers: `pos=+0.5482`, `neg=-0.1880`, `net=+0.3602` — of which Layer 46 alone accounts for `net=+0.2972` (**82.5%**): `L46H02` at `×0.5` still supplies `+0.3624` and `L46H03` supplies `+0.0721`!
   - Non-L46 medium backup gas pedals: `L41H21` (`kv=5`, `ov=+0.0736`, `top1=41%`, `seff=+0.0101`, low `ctrl_norm=1.45`), `L35H02` (`+0.0075`), `L45H26/24` (`kv=6`, `+0.0051/+0.0042`).
   - Gate-closing anti-copy brakes in neighboring layers: `L45H27` (`dgate=-0.30`, `ov=-0.0843`, `bot1=33%`), `L40H27` (`dgate=-0.21`, `ov=-0.0755`, `bot1=44%`), `L46H12` (`dgate=-0.39`, `ov=-0.0169`).

#### Parallel Phase 2 execution plan (Head edits + F1 + F2)

1. **Static head-edit screening (`seed=0`, 4 core + 2 held-out benchmarks `livecodebench` & `pdbthink`):**
   - `Arm D ref` (6 heads), `Arm E` (13 heads: Arm D L46 + global `L35/39/43` KV-group-0 surgery), `Arm F` (16 heads: Arm E + stronger `L46H02/03 ×0.25`, `L46H00 ×2.5`, `L41H21 ×0.5`, `L45H27/L40H27 ×2.0`), `Arm G` (19 heads: aggressive static frontier test).
2. **Arm F1 (SAE / transcoder features):**
   - Collect ~400k token-level residual activations on `#198` `traces/v2` (strict, matched control, and rambling) at `L35, L39, L43, L44, L45, L46` via a 6-minute 16× GB200 teacher-forced Megatron pass.
   - Train sparse autoencoders (starting small `d=4096` on `L45`/`L46`, scaling to `d=16384` across `L35/L43/L45/L46` once signal is verified), rank loop-separating features on train vs held-out benchmarks, and evaluate branchless CUDA-graph-safe feature ablation/clamping in production BF16 vLLM.
3. **Arm F2 (Probe-gated conditional intervention):**
   - Wire branchless per-token linear probe gating (`L45` / `L43` / `L35` pre-onset probes from `#198`) directly into `GrugMoe` inside vLLM (`FULL_AND_PIECEWISE` CUDA graphs ON, zero `.item()` syncs), triggering Arm D (or refined) head scaling / F1 feature clamping only when the probe predicts an imminent loop, and compare directly against static Arm D on score, loop rate, and non-loop collateral damage.

### 2026-12-29 - Arms F1 (SAEs) & F2 (single-token onset probes) trained; CUDA-graph-safe vLLM hook wired

- Published source revision: `a003d265ba4` (`codex/203-mochi-loop-v2`).
- **Token-level residual activation collection (`/benfeuer/loopv2-f1-collect-tokens-v1`, 4× `gb200-4x` = 16 GB200s, `BATCH`, succeeded in 6m06s):**
  - Collected `239,166` single-token residual vectors (`189,582` train across 10 benchmarks, `49,584` held-out val across `gpqa-diamond`, `ifbench`, `imo-proofbench`) across 8 target layers (`L34, 35, 39, 42, 43, 44, 45, 46`, 2.94 GB/layer fp16) covering `pre_far`, `pre_256`, `pre_128`, `pre_64`, `onset_1st`, `in_loop`, and `uniform_bg` across all 372 `#198` `v2` traces (170 strict, 170 matched controls, 32 rambling).
  - Stored at `s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/f1_activations/v1/`.

#### Arm F1 — TopK Sparse Autoencoder scaling results (trained strictly on 10 train benchmarks, evaluated on 3 held-out val benchmarks)

| Layer | Dict (`d_sae`) | Sparsity (`L0`) | Val MSE | Val $R^2$ | Val Cos | Dead Frac | Train-Val Feature Rank $\rho$ | Top Held-Out Loop Feature (`vaAUC` / `P>2k AUC` / `in-loop` vs `ctrl` fire) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `L45` (pilot) | 4,096 | 64 | 0.1652 | 0.6692 | 0.8961 | 0.00% | 0.968 | `f2172`: `0.696` / **`0.930`** (`54%` vs `1%`); `f2686`: `0.763` / `0.872` (`69%` vs `2%`); `f3451`: `44%` vs `0.0%` |
| `L35` (global) | 16,384 | 96 | 0.1861 | 0.6883 | 0.8805 | 0.32% | 0.973 | `f764`: `0.660` / `0.704` (`51%` vs `11%`); `f479`: `d2k=+1.17` (`24%` vs `3%`) |
| `L39` (global) | 16,384 | 96 | 0.2169 | 0.6357 | 0.8721 | 0.08% | 0.937 | `f10830`: `0.641` / **`0.799`** (`43%` vs `3%`); `f14701`: `0.631` / `0.714` (`41%` vs `2%`) |
| `L43` (global) | 16,384 | 96 | 0.2083 | 0.6450 | 0.8809 | 0.00% | 0.970 | `f6055`: `0.699` / **`0.860`** (`59%` vs `1%`); `f13683`: `0.622` / `0.719` (`33%` vs `1%`) |
| `L45` (local) | 16,384 | 96 | 0.1451 | 0.7094 | 0.9090 | 0.00% | 0.969 | `f4947`: `0.768` / **`0.941`** (`75%` vs `2%`); `f8587`: `0.669` / `0.852` (`48%` vs `1%`) |
| `L46` (local) | 16,384 | 96 | 0.0029 | 0.9953 | 0.9429 | 66.65% | 0.988 | `f7045`: **`0.836`** / **`0.910`** (`95%` vs `39%`); `f13365`: `0.810` / `0.902` |

- Assembled multi-layer JumpReLU sparse clamping hook `mochi-sft2-armF1-sae-clamp.npz` (`L35:12, L39:12, L43:12, L45:16` at `alpha=1.5`, `L46:4` at `alpha=1.0`, all thresholded at 99th-percentile control activation `p99` so `99%` of normal tokens get zero delta).

#### Arm F2 — Single-token onset probe calibration (`/benfeuer/loopv2-f2-train-probes`, held-out val benchmarks)

| Probe Layer (gates layer) | Group CV AUC | Val Ctrl FPR (mean $p$) | `pre_256` AUC | `pre_128` AUC (TPR) | `pre_64` AUC (TPR) | `onset_1st` AUC (TPR) | `in_loop` AUC (TPR) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `L34` (`-> L35`) | 0.9594 | 2.1% (`0.033`) | 0.916 | 0.944 (`63%`) | 0.969 (`74%`) | 0.9940 (`95%`) | 0.9977 (`99%`) |
| `L42` (`-> L43`) | 0.9581 | 2.1% (`0.034`) | 0.921 | 0.950 (`67%`) | 0.973 (`78%`) | 0.9959 (`97%`) | 0.9981 (`99%`) |
| `L45` (`-> L46`) | 0.9561 | 2.3% (`0.041`) | 0.922 | 0.948 (`71%`) | 0.969 (`81%`) | **0.9960 (`98%`)** | **0.9985 (`100%`)** |

- Exported two branchless CUDA-graph-safe hooks on S3 (`hooks/`): `mochi-sft2-armF2-probe-armD.npz` (conditional Arm D 6-head scaling) and `mochi-sft2-armF2-probe-armF.npz` (conditional strong L46 + global L35/L43 scaling).
- **Serving change (`FULL_AND_PIECEWISE` CUDA graphs ON, never eager):** Added opt-in `lib/marin/src/marin/inference/mochi_loop_hook.py` activated via `vllm_wheel_entrypoint.py` + in-region S3 staging in `vllm_server.py` (only for served names starting with `mochi-sft2-armF1` or `mochi-sft2-armF2`). Uses pure static-shape registered buffers + branchless tensor ops (`F.linear`, `sigmoid`, `torch.where`), disabling only the shared compilation cache when a hook is active so hooked graphs compile cleanly without colliding with unmodified Mochi.

#### Baseline R9+G1 LLM judge (`/benfeuer/loopv2-r9-judge-arm0-armD-core4`, `GLM-5.3-Flash` via `secret/tasks/users/me/evals`, `n=30/bench`)

- **Arm 0:** R9+G1 macro strict `43.85%`, rambling `11.07%`, any-loop `54.92%`.
- **Arm D:** R9+G1 macro strict **`20.83%`** (`−23.0pp`), rambling `28.69%`, any-loop `49.52%`. Note: `gpqa-diamond` Arm D rambling had wide CI (`[16.5%, 95.3%]`) because `passed` holds `199/240` population weight with only `n=5` sampled; final judge runs will use `sample_per_bench=60`.

### 2026-12-29 - Adoption of #208 controls (`DIRECTIVE-1229-1000`) and pre-registered confirmation loss bounds

- Live 8-arm Phase 2 `seed=0` screen (`arm0/D held-out`, `armE/F/G`, `armF1-sae-clamp`, `armF2-probe-armD`, `armF2-probe-armF`) verified compiling cleanly (`51–56s`) with `FULL_AND_PIECEWISE` CUDA graphs ON across all 16 GB200s per server (fixed `VllmCompilationCacheMode.CALLER_MANAGED` in `vllm_server.py` @ `9654d662329` and CUDA-device buffer registration in `mochi_loop_hook.py` @ `88f5896fd71`).
- Adopted seven `#208`-derived controls and scale-up experiments (execution order: Items 1 & 5 now -> Items 2 & 3 before ranking `E/F/G` -> Items 4, 6, 7 next; FTPO/RL-return arms remain separate user decisions):
  1. **Zero-compute `0 / C / D` trial-by-trial + GPQA rambling + `#110` extraction audit.**
  2. **Decoding (`T`/top-p), fixed-budget `B` with reserved answer allowance `R` inside `B` (for `0/C/D`), and matched random head-edit controls.**
  3. **400-prompt legitimate-copy protection suite (`#208 §6.2`):** 40 paired examples × 5 families (scientific tables, derivations, code edits, structured extraction, tool retries) spanning `<2,048`, `2,048–4,096`, and `>4,096` look-back distances, calibrated on the 56 benign ARC-AGI-2 grids.
  4. **Branch-replay prevention vs. escape test** on frozen baseline prefixes (rebuilding KV cache), plus legitimate-copy prefixes.
  5. **F2 observation-only clean-generation pass + hysteresis + CUDA-graph serving telemetry (`tok/s`, latency, memory).**
  6. **Big Mochi RL-200 replication** of locked `0 / C / D` (`ordinary` and `+reserve`) on fresh prompts.
  7. **Scale-up loop panel (≥2,000 fresh prompts × 3 temperatures across `0 / C / D / best new arm`)**, side-by-side 3-detector audit (SkyRL suffix, `#198` exact-period, Jais 4-copy char), and reusable mined loop-onset corpus with aligned token IDs & top-k logprobs.
- **Citation housekeeping:** Marked arXiv:2505.13514 (*Induction Head Toxicity*) **WITHDRAWN** on arXiv and removed it as motivation for F2; added *Beyond Loop Escape* (arXiv:2612.19633) and *When Can One Neuron Fix Repetition Loops in LLMs?* (arXiv:2606.13705).
- **Dev vs. confirmation split & pre-registered acceptable loss bounds (frozen prior to confirmation):**
  - All arm selection, decoding/reserve `R`, and F2 hysteresis thresholds are chosen strictly on the dev slice and frozen before fresh-prompt / fresh-seed confirmation.
  - Pre-registered maximum acceptable losses (lower 95% paired-bootstrap bound on confirmation) for any adopted intervention vs. unmodified baseline:
    - **Legitimate-copy fidelity (400-prompt suite):** `≤ 2.0 pp` regression overall and `≤ 3.0 pp` on any individual copy family.
    - **Scientific correctness & task completion (confirmation benchmarks):** `≤ 1.0 pp` macro regression on non-looping baseline items (and net positive overall primary score or `≥ 15%` token/compute reduction at matched quality within `±0.5 pp`).
    - **Serving overhead (for any runtime hook F1/F2):** `≤ 5%` decode throughput (`tok/s`) loss and `≤ 5%` memory overhead with `FULL_AND_PIECEWISE` CUDA graphs ON; simpler static edit preferred whenever quality and copy fidelity are indistinguishable.

### 2026-12-29 - Item 1 complete (zero-compute 0/C/D trial join, n=70 GPQA R9+G1 judge, and #110 extraction audit)

- Jobs (CPU-only on `cw-us-east-08a`, `BATCH`, both `succeeded`):
  - `/benfeuer/loopv2-item1-audit-0CD-v2`: exact trial-by-trial join of `#198` sealed `arm0-baseline`, `armC-brake-boost` (3-head), and `armD-pushpull-L46` (6-head) across all 560 trials + `#110` answer-extraction check across all 1,680 trials (`item1_audit_0CD.json`).
  - `/benfeuer/loopv2-item1-r9-judge-0CD` (`72.7s`, `GLM-5.3-Flash`, `n=70/bench` = 280 trials/arm = 840 total): resolved the `n=5` passing GPQA-Diamond variance from the `n=30` pilot (`r9_judge_0CD_core4_n70.json`).

#### Key findings

1. **Direct trial-by-trial `C` (3-head) vs `D` (6-head) comparison (`n=560` paired trials):**
   - Exact `(0, C, D)` pass/fail counts: all pass `222`, all fail `211`, both `C&D` rescue baseline `36`, **only `D` rescues `34`**, **only `C` rescues `24`**, both break baseline `7`, `C` keeps / `D` breaks `13`, `D` keeps / `C` breaks `13`.
   - Direct `C vs D` head-to-head: **`37` wins unique to `C`** vs **`47` wins unique to `D`** (net `D - C = +10` trials, McNemar `p = 0.326`, not statistically distinguishable at `n=560`; `+8` on `gpqa-diamond` `p=0.200`, `+3` on `genomeqa`, `+1` on `ifbench`, `-2` on `arc-agi-2`). Both `C` and `D` have identical baseline-pass loss (`20` each).
   - Output tokens across 560 trials: Arm 0 `29.02M`, Arm C `22.57M` (`-22.24%`), Arm D `21.55M` (`-25.76%`).
2. **GPQA-Diamond passing rambling resolved at `n=70/bench` (no trial-weighted reversal):**
   - Arm D GPQA-Diamond rambling fell from the noisy `55.9% [16.5%, 95.3%]` (`n=5` passing items) to **`11.1% [3.9%, 18.3%]`**, matching Arm 0 (`9.2% [0.0%, 20.6%]`) and Arm C (`8.0% [1.0%, 15.0%]`).
   - Full `n=70/bench` R9+G1 macro rates: Arm 0 **`45.15%` strict / `9.32%` rambling / `54.47%` any** (`50.4%` trial-weighted) -> Arm C **`31.60%` / `17.38%` / `48.97%`** (`44.0%` trial-weighted) -> Arm D **`27.49%` / `16.44%` / `43.92%`** (`39.2%` trial-weighted). Arm D beats Arm C on strict, rambling, and total loops across every benchmark.
3. **Independent `#110` answer-extraction verification (`1,680` trials):**
   - **`0 / 1,680`** reasoning-delimiter token merges (`merged_110 = 0`), **`0 / 1,680`** empty final-content non-length-stop failures, and **`631 / 631` (`100.0%`)** exact agreement between an independent rendered-text GPQA letter parser and the stored grader across `0`, `C`, and `D`.
- Decision: Keep **both** `C` (3-head, simpler) and `D` (6-head, lower loops & tokens) in contention through Items 2, 3, 6, and 7; `C vs D` accuracy difference (`+10` trials, `p=0.326`) is not yet decisive on 560 trials alone, though `D` leads clearly on R9+G1 loop reduction (`-10.6pp` vs `-5.5pp`) and token savings (`-25.8%` vs `-22.2%`).

### 2026-12-29 - Item 5 (F2 observe-only + hysteresis), Held-Out `0 vs D` (`livecodebench` + `pdbthink`), & 4-Lane Burndown Split

- Published source revisions: `55706a84266` (`codex/203-mochi-loop-v2` on `marin-community/marin-logbooks`).
- Jobs (all `succeeded` on `cw-us-east-08a`, `BATCH`):
  - `/benfeuer/loopv2-item5-f2-obs-v1` (182.4s, 16× GB200): observation-only forward pass of unmodified Mochi SFT2 (`step-404731`) over 306 complete traces (`240` clean Arm 0 responses, `12` benign finished ARC-AGI-2 grids, `54` real runaway loops; `2.80M` response tokens). Report: `item5_f2_obs_report.json`.
  - `/benfeuer/loopv2-eval-arm0-heldout-s0-r2` & `/benfeuer/loopv2-eval-armD-heldout-s0-r2`, scored by `/benfeuer/loopv2-score-heldout-0D-v2` (`score_heldout_0D.json`) and audited by `/benfeuer/loopv2-audit-heldout-ifbench-v2` (`audit_heldout_and_ifbench.json`).
  - `/benfeuer/loopv2-regression-audit-0CD` (`regression_audit_0CD.json`) & `/benfeuer/loopv2-collect-inventory` (`3,303` Mochi archive dirs cataloged at `loop_corpus/inventory_v1.json`).

#### Key findings

1. **Item 5 (F2 observation-only + hysteresis calibration on 306 complete traces / 2.80M response tokens):**
   - Without hysteresis (`act=0.0, k=1`), single-token probes over-fire heavily on normal text: `L45->L46` fires on **`86.7%`** of clean Arm 0 responses (`180.5` ep/10k tok, `3.47%` active tokens) and **`100.0%`** of benign finished ARC-AGI-2 grids (`14.67%` active tokens).
   - Adding sustained-evidence hysteresis (`act=2.0, rel=0.50, sustain_k=16, max_dur=256`):
     - `L45->L46`: clean response FPR **`86.7% -> 1.25%`** (`0.07` ep/10k, `0.040%` active tokens), benign ARC-grid FPR **`100.0% -> 0.0%`** (`0.000%` active tokens), real-loop recall **`94.4%`** (`+5` tok median lead).
     - `L42->L43`: clean response FPR **`1.25%`** (`0.018%` active tokens), benign ARC-grid FPR **`0.0%`**, real-loop recall **`94.4%`** (`+53` tok median lead).
     - `L45->L46` (`act=1.5, rel=0.25, k=16`): clean FPR `2.08%`, benign ARC `8.3%`, real-loop recall `94.4%` at **`+471` tok lead**.
   - Decision: Freeze `(act=2.0, rel=0.50, k=16, max_dur=256)` as the Round-2 **F2 v2 hysteresis** target once the current v1 single-token screen (`armF2-probe-armD`, `armF2-probe-armF`) completes.

2. **Held-out `livecodebench` (`n=80` easy-head slice) + `pdbthink` (`n=240`, `80/88` items) paired Arm 0 vs Arm D (`seed=0`):**
   - **Sampling caveat (`CohortOrder.SOURCE` head-of-file audit across all 6 screen benchmarks, `/benfeuer/loopv2-build-stratified-yaml-v6`, `stratified_panel_audit.json`):** All 6 benchmarks default to `CohortOrder.SOURCE`, so `--limit=80` selected head-of-file rows with severe skew on multiple benchmarks:
     - `livecodebench` (`80/1,055`): **easy-head subset** (`test.jsonl:0..79`: `easy=27, medium=40, hard=13` — half the normal hard share vs. full `easy=322, medium=383, hard=350`, and all from 2023 `test.jsonl`), where Arm 0 scores `98.75%` vs. SFT2's December-policy **`82.7%`** on all `1,055` — **not representative**.
     - `genomeqa` (`80/5,200`): **single-subtask head subset** — **80/80 (100%)** in `binary:1_enhancer_vs_promoter` (`0` rows from the other 11 `binary`/`mcq` subtasks).
     - `ifbench` (`80/300`): **constraint-grouped head subset** (`53` `count`, `16` `format`, `7` `words`, `5` `repeat`, `2` `sentence`).
     - `pdbthink` (`80/88 = 90.9%`): omitted `family:S09` (4) and `family:T01` (4); `gpqa-diamond` (`80/198`: `Bio=9, Chem=37, Phys=34`); `arc-agi-2` (`80/167` tar order).
     - **Fix (`seed=20261229`):** Removed silent `--limit=80` default from `scripts/launch_eval.py` (refuses `--limit` without `--allow-head-limit`); generated validated `configs/evaluations_stratified_screen.yaml` (`livecodebench n=180` [`easy=55, medium=65, hard=60`], `genomeqa n=180` [all 12 binary+MCQ strata], `ifbench FULL 300`, `pdbthink FULL 88`, `gpqa-diamond n=99` [`Bio=10, Chem=46, Phys=43`], `arc-agi-2 n=84`) and `configs/evaluations_confirm_full.yaml` (FULL `livecodebench 1,055` + `strat300` [`92/109/99`], FULL `pdbthink 88`, `arc-agi-2 167`, `gpqa-diamond 198`, `ifbench 300`, stratified `genomeqa 300`).
   - **`pdbthink` (`80/88` items, `n=240` trials):** Arm 0 `47.71%` primary (`22.50%` = `54/240` runaway strict: `15` `P≤64`, `33` `P 65–2048`, `6` `P>2048`) -> Arm D **`56.54%` primary (`+8.82 pp`, `41 W / 20 L`, McNemar `p=0.0099`)**, runaway strict cut in half **`11.25%` (`27/240`, `p=0.00058`: `7` `P≤64`, `15` `P 65–2048`, `5` `P>2048`)**, mean tokens `-16%`. Confirms global `P>2048` loops resist L46-only edits (`6 -> 5`).
   - **`livecodebench` (`limit=80` easy-head subset of `1,055`; full Dec-policy SFT2 = `82.7%`):** Arm 0 **`98.75%` (`79/80`), `0.00%` loops** -> Arm D **`95.00%` (`76/80`, `-3.75 pp`, `1 W / 4 L`, `p=0.375`), `5.00%` (`4/80`) NEW runaway strict loops** (`3` of `4` losses are new Arm D loops + `1` clean wrong; mean tokens doubled `5,989 -> 11,850`). Direct proof that always-on static edits can destabilize clean coding tasks and induce new loops, even on easy problems.
   - **Combined 6-benchmark Round-1 screen slice (`n=880` paired trials):** Arm 0 `52.95%` primary / `32.57%` runaway strict -> Arm D **`60.84%` (`+7.89 pp`) / `17.47%` runaway strict** (`146` real runaways left: `17` `≤64`, `65` `65–2048`, `64` `>2048`).

3. **4-Lane Ownership Split & Burndown (`BURNDOWN.md`, `#203` comment `8189904295`):**
   - Per user order, split `#203` into 4 parallel lanes all targeting **Mochi SFT2 `step-404731` exclusively**: `mochi-loop-v2` (integrator: `E/F/G` head edits, `F2` incl. observe-only & hysteresis v2, live 8-arm screen, `#203` body/Decision Log/`BURNDOWN.md`), `loop-collect` (clean fixed CPU-only loop corpus after cancelling 9 legacy `loopv2-collect-*` shards), `loop-regress` (deep regression forensics + `tb2-gap` 23-family MXFP8 Arm D vs SFT2 diff), and `loop-sae` (Arm `F1` sparse SAE/transcoder clamping).
   - Stopping rule frozen in `BURNDOWN.md`: stop on 2-seed Success (`≤1.0%` macro strict, `≤2.0%` any bench, `≤1.0%` `P>2048`, clean-item loss `≤1.0 pp`, `≤5%` tok/s overhead) OR Plateau after Round-1 + ≤2 targeted Round-2 cycles.
