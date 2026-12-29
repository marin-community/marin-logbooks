---
title: "Mochi SFT attention-gate imbalance investigation (#203)"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/203"
related_issues:
  - "https://github.com/marin-community/marin-logbooks/issues/198"
  - "https://github.com/marin-community/marin-logbooks/issues/181"
  - "https://github.com/marin-community/marin-logbooks/issues/115"
  - "https://github.com/marin-community/marin-logbooks/issues/77"
  - "https://github.com/marin-community/marin/issues/8818"
  - "https://github.com/marin-community/marin/pull/8833"
  - "https://github.com/marin-community/marin/issues/8089"
  - "https://github.com/marin-community/marin/issues/12586"
  - "https://github.com/marin-community/marin/issues/12738"
research_branch: "codex/203-mochi-gate-sft"
marin_base_revision: "a9b155a824d9ca51c035233256e2f77fb5c3c422"
archive_template_revision: "23ecd7f3cd45df92a30a56446cfbdc0d654d3467"
status: completed
---

# Mochi SFT attention-gate imbalance investigation

## Question and decision criteria

- **Goal and why it matters:** Determine whether Mochi's SFT recipe or SFT data creates or amplifies the learned per-head `attn_gate` imbalance found in `#198` (during strict loops in Mochi SFT2 `step-404731`, `attn_gate` opens on copying head `L46H02` by `+0.34` and closes on anti-copy brake heads `L46H00` `-0.30`, `L45H27` `-0.35`, `L40H27` `-0.24`, `L46H12` `-0.46`; statically rescaling 6 heads halved strict loops).
- **Scope boundary:** Peer lane `mochi-loop-v2` (`codex/203-mochi-loop-v2`) owns the inference-time circuit and intervention work on `#203`. This lane (`mochi-gate-sft`) owns only the training-cause investigation.
- **Lineage checkpoints measured (frozen `#198` v2 trace set, 372 traces = 170 strict/control pairs + 32 rambling):**
  1. `pre_lce_390251`: `s3://marin-us-east-02a/marin/exports/mochi/merged/139b752890-cpu-20261118-a1`
  2. `post_lce_393491`: `s3://marin-us-east-08a/marin/users/benfeuer/mochi-bringup/models/mochi-base-step393491/2026.11.17.1/hf`
  3. `sft1_400407`: `s3://marin-us-east-08a/marin/models/mochi-sft/hero-sft-fullab-step393k-v2/step-400407/2af3f828aa-cpu-a1`
  4. `sft2_404731`: `s3://marin-us-east-08a/marin/models/mochi-sft2/ricardo-lean-repair-books/step-404731/hf` (activations reused directly from `#198` `activations/v2`)
  5. `rl_200`: `s3://marin-us-east-02a/marin/users/dlwh/checkpoints/mochi-rl/train-long-levanter-10rack-b0b13b7b6d-in-59542a09-resume-step-160/2026.11.25/exports/global_step_200/policy`

## Baseline

- **Date:** 2026-12-29
- **Frozen trace set (`#198` v2):** `s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/traces/v2/trace_set.jsonl.gz` (SHA-256 uncompressed `004d22622192103e63c9f7844408033285ab7c8e4f9f09303cb749d756068435`; 372 traces, `max_eval_len=24,576`).
- **Known `#115` December-policy 23-benchmark loop rates (R9+G1 stratified judge):**
  - Mochi SFT1 (`step-400407`): `32.7%` any-loop macro (`24.2%` strict, `8.4%` rambling; `21.4%` lex-confirmed strict).
  - Mochi SFT2 (`step-404731`): `32.0%` any-loop macro (`22.0%` strict, `10.0%` rambling; `18.5%` lex-confirmed strict).
  - Big Mochi RL (`step-200`): `25.7%` any-loop macro (`8.2%` strict, `17.5%` rambling).

## Entries

### 2026-12-29 12:55 UTC - Milestone 1: 5-checkpoint lineage gate measurement & recipe audit

- **Question:** Does the copier-vs-brake `attn_gate` asymmetry originate in pretraining and grow during SFT, appear only in SFT, or grow at SFT2? What happens under Big Mochi RL step 200? Which recipe settings differ across pretraining, LCE, SFT1, SFT2, and RL?
- **Published source revisions:**
  - Probe & forward runner: `981b933128e`
  - 5-checkpoint paired analysis: `20bafefc5fd`
- **Jobs executed (all in-region `cw-us-east-08a`, `BATCH`, TP1/EP16/BF16 for GPU):**
  - `/benfeuer/gatesft-probe-weights-v1` (CPU, succeeded 86.9s): byte-range extraction of all 48×48×6144 `attn_gate.weight` tensors across all 5 checkpoints -> `s3://marin-us-east-08a/marin/experiments/mochi-gate-sft/weights/lineage_gate_weights.json`.
  - `/benfeuer/gatesft-fwd-pre-lce-390251` (16× GB200, succeeded 250.0s) -> `s3://marin-us-east-08a/marin/experiments/mochi-gate-sft/activations/pre_lce_390251/attn_gates_v1.npz`.
  - `/benfeuer/gatesft-fwd-post-lce-393491` (16× GB200, succeeded 268.9s) -> `.../activations/post_lce_393491/attn_gates_v1.npz`.
  - `/benfeuer/gatesft-fwd-sft1-400407` (16× GB200, succeeded 245.7s) -> `.../activations/sft1_400407/attn_gates_v1.npz`.
  - `/benfeuer/gatesft-fwd-rl-200` (16× GB200, succeeded ~250s) -> `.../activations/rl_200/attn_gates_v1.npz`.
  - `/benfeuer/gatesft-analyze-lineage-v2` (CPU, succeeded 7.4s) -> `s3://marin-us-east-08a/marin/experiments/mochi-gate-sft/analysis/lineage_gate_report_v2.json`.

#### Result 1: Per-head gate DiD, absolute gate operating point, and LM entropy across the 5-checkpoint lineage (`n = 170` matched strict/control pairs)

| Checkpoint | `L46H02` DiD (copier) | `L46H00` DiD (brake) | `L45H27` DiD (brake) | `L40H27` DiD (brake) | `L46H12` DiD (brake) | Core Asym (`H02 − 4 brakes`) | Onset Asym | Global `P>2k` Asym | `L46H02` abs (`ctrl -> loop`) | `L46H00` abs (`ctrl -> loop`) | Abs Loop Gap (`H02 − H00`) | `in_loop` Entropy | `#115` Strict Loop |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pre-LCE base (`390251`)** | `+0.257` | `-0.302` | `-0.283` | `-0.288` | `-0.432` | **`+0.583`** | `+0.353` | `-0.243` | `1.288 -> 1.667` | `1.194 -> 0.852` | `+0.815` | `0.00901` | — |
| **Post-LCE base (`393491`)** | `+0.274` | `-0.321` | `-0.292` | `-0.286` | `-0.440` | **`+0.609`** | `+0.367` | `-0.257` | `1.269 -> 1.661` | `1.202 -> 0.838` | `+0.823` | `0.00866` | — |
| **SFT1 (`400407`)** | `+0.322` | `-0.331` | `-0.288` | `-0.266` | `-0.441` | **`+0.654`** | `+0.376` | `-0.200` | `1.198 -> 1.623` | `1.272 -> 0.911` | `+0.712` | `0.00862` | `24.2%` |
| **SFT2 (`404731`)** | `+0.342` | `-0.300` | `-0.352` | `-0.241` | `-0.458` | **`+0.680`** | `+0.416` | `-0.154` | `1.196 -> 1.672` | `1.203 -> 0.828` | **`+0.844`** | **`0.00445`** | `22.0%` |
| **Big Mochi RL (`200`)** | `+0.388` | `-0.317` | `-0.287` | `-0.260` | `-0.418` | `+0.709` | `+0.391` | `-0.195` | **`1.040 -> 1.543`** | **`1.394 -> 1.055`** | **`+0.488`** | **`0.01862`** | **`8.2%`** |

Paired transition tests (`n = 170` pairs):
- `pre_lce -> post_lce`: Core Asym `+0.0257 ± 0.0070` (`p = 2.3e-11`), `L46H02` `+0.0171` (`p = 7.4e-8`), global `P>2k` `-0.0138` (`p = 0.022`), `in_loop` entropy `-0.00035` (`p = 0.25`, NS).
- `post_lce -> sft1`: Core Asym **`+0.0451 ± 0.0276` (`p = 1.6e-3`)**, `L46H02` **`+0.0484` (`p = 2.5e-5`)**, global `P>2k` **`+0.0575` (`p = 1.9e-5`)**, `in_loop` entropy `-0.00003` (`p = 0.93`).
- `sft1 -> sft2`: Core Asym `+0.0260 ± 0.0279` (`p = 0.070`), `L46H02` `+0.0196` (`p = 0.087`), global `P>2k` **`+0.0458` (`p = 1.4e-4`)**, **`in_loop` entropy `-0.00417` (`p = 2.5e-7`, cut in half!)**, absolute in-loop `L46H02 − L46H00` gap worsens `+0.712 -> +0.844` (`+0.132`!), onset asymmetry jumps `+0.376 -> +0.416`.
- `pre_lce -> sft2` (cumulative): Core Asym **`+0.0968 ± 0.0296` (`p = 1.4e-9`, +16.6%)**, `L46H02` **`+0.0852` (`p = 8.1e-10`, +33.1%)**, global `P>2k` **`+0.0895` (`p = 2.2e-6`)**, `in_loop` entropy `-0.00456` (`p = 3.5e-8`, -51%).
- `sft1 -> rl_200`: `L46H02` baseline gate drops `-0.158` (`1.198 -> 1.040`) and in-loop drops `-0.080` (`1.623 -> 1.543`); `L46H00` brake baseline gate rises `+0.122` (`1.272 -> 1.394`) and in-loop rises `+0.144` (`0.911 -> 1.055`); absolute in-loop `L46H02 − L46H00` gap drops **`-0.224`** (`+0.712 -> +0.488`); **`in_loop` entropy more than doubles (`+0.01000`, `p = 5.0e-24`)**! (Note: `L46H02` *DiD* rises `+0.066` only because RL lowered the baseline `pre_far` gate even more than the in-loop ceiling.)

#### Result 2: `attn_gate.weight` parameter norms and transition rotations

| Checkpoint / Transition | Whole L2 / Diff | Mean Head L2 / Cos | `L46` Mean L2 / Rel Diff | `L46H02` | `L46H00` | `L45H27` | `L46H12` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pre_lce_390251` | `309.00` | `5.2447` | `0.7606` | `0.6422` | `0.6996` | `0.6945` | `0.6476` |
| `post_lce_393491` | `308.99` | `5.2430` | `0.7582` | `0.6412` | `0.6972` | `0.6947` | `0.6429` |
| `sft1_400407` | `309.08` | `5.2429` | `0.7706` | `0.6491` | `0.7155` | `0.7193` | `0.6480` |
| `sft2_404731` | `309.09` | `5.2430` | `0.7706` | `0.6502` | `0.7158` | `0.7203` | `0.6487` |
| `rl_200` | `309.08` | `5.2429` | `0.7707` | `0.6492` | `0.7154` | `0.7193` | `0.6481` |
| *`pre_lce -> post_lce`* | `3.87 (1.25%)` | `cos 0.9995` | `rel 6.20%` | `rel 4.91%` | `rel 4.40%` | `rel 6.28%` | `rel 5.69%` |
| *`post_lce -> sft1`* | **`8.60 (2.78%)`** | `cos 0.9956` | **`rel 19.45%`** | **`14.86%`** | **`15.46%`** | **`20.07%`** | **`18.86%`** |
| *`sft1 -> sft2`* | `1.60 (0.52%)` | `cos 0.9998` | `rel 4.71%` | `5.45%` | `5.16%` | `4.66%` | `4.25%` |
| *`sft1 -> rl_200`* | **`0.31 (0.10%)`** | `cos 1.0000` | **`rel 0.44%`** | `0.66%` | `0.44%` | `0.46%` | `0.51%` |

Key structural insight:
1. Whole-tensor `attn_gate` norm barely grows after pretraining (`309.00 -> 309.09`, dominated by early layers `L1–L5` with L2 ~8–10 vs `L46` with L2 `0.76`).
2. **In Layer 45–46, SFT1 rotated `attn_gate.weight` by `14.9%–20.1%` (`~4×` larger than LCE or SFT2)** — directly explained by SFT1's `4.33×` elevated `adam_lr = 3.2905e-5` with `warmup=0` and `WD=0`.
3. **In `rl_200`, `attn_gate.weight` moved by only `0.44%` (`cos = 1.0000`), yet RL shifted the Layer 46 gate operating point dramatically (`L46H02` `-0.158` ctrl / `-0.080` loop, `L46H00` `+0.122` ctrl / `+0.144` loop, `in_loop` entropy `2.16×` higher)!** That proves the gate operating point is strongly controlled by the **upstream residual stream `x`** entering `2*sigmoid(x @ attn_gate)` as well as by `attn_gate` itself.

#### Result 3: Complete Recipe Audit (Pretraining vs LCE vs SFT1 vs SFT2 vs RL-200)

| Knob | Pretraining (`0 -> 390251`) | LCE (`390251 -> 393491`) | SFT1 (`393491 -> 400407`, `hero-sft-fullab-step393k-v2`) | SFT2 (`400407 -> 404731`, `ricardo-lean-repair-books`) | Big Mochi RL (`step 200`) |
|---|---|---|---|---|---|
| **`attn_gate` optimizer** | Unconstrained `Adam` (matrices on Frobenius-hyperball `MuonH`) | Unconstrained `Adam` | Unconstrained `Adam` (restored pretrain moments, `β2=0.95, ε=6.04e-15`) | Unconstrained `Adam` (restored SFT1 moments, `β2=0.95, ε=6.04e-15`) | Unconstrained `Adam` (fresh moments, `β2=0.95, ε=1e-8`) |
| **MuonH peak LR** | `3.2905e-3` -> `1.645e-4` (5%) | `1.645e-4` -> `3.2905e-5` (1%) | `3.2905e-5` -> `3.29e-6` (10% linear decay) | `1.4030e-5` (sqrt-scaled for 5.5× smaller batch) -> `1.40e-6` | `1.0e-5` |
| **Adam peak LR (`attn_gate`)** | `7.5935e-4` (`muon / 4.333`) -> `3.797e-5` | `3.797e-5` -> `7.5935e-6` | **`3.2905e-5` (`= muon_lr`, 4.33× higher ratio; instant 4.33× jump from LCE end!)** | `3.2377e-6` (`muon / 4.333`, **10.16× lower than SFT1**) | `2.3077e-6` (`muon / 4.333`) |
| **Warmup** | Pretrain warmup | None | **None (`warmup=0`)** | 2% `ResumeWarmup` (86 steps from `0.1×`) | N/A |
| **Gate/Router WD** | `0.02` linear -> `0.0` (on from step 58k, PR #8833; hits `0.0` at 390,251) | `0.0` (past `num_train_steps`) | **`0.0`** | **`0.0`** | `0.0` |
| **Gate init** | `zeros((D, H))` (`gate = 1.0`) | Inherited | Inherited | Inherited | Inherited |
| **Loss masking** | All-position | All-position | **ALL-POSITION (`TextLmDatasetFormat`, `loss_weight = 1` on prompts, tool outputs, file dumps!)** | **Assistant-only** (`ChatLmDatasetFormat(mask_user_turns=True)`) on 90% SFT; all-pos on 10% clean books | RL policy gradient on sampled assistant tokens only |
| **Packing & cross-doc mask** | `block_cross_document_attention=True` (default); unpacked stream | `block_cross_document_attention=True`; length-skewed 4× `>65k` | `block_cross_document_attention=True`, `pack=262,144`; **pre-#12784** (last token still predicted next doc's BOS) | `block_cross_document_attention=True`, `pack=256`, `lookahead=128`; **post-#12784** (zero cross-segment loss) | Sample packing (`flash_attn`), cross-doc isolated |
| **Context vs SW=2048** | `4K -> 16K -> 65K`; 36 local (`SW=2048`) + 12 global no-RoPE | `262,144` (log-scaling floor 65,536, `α=0.1, p=2.0`) | `262,144` (`128×` SW=2048; same log-scaling) | `262,144` (`128×` SW=2048; same log-scaling) | `65,536` (`16K` max new tokens/turn) |
| **z-loss / regularizers** | `z_loss=1e-4`, `clip=1.0` (from step 356k), router bias `UPDATE` | `z_loss=1e-4`, `clip=1.0`, router bias `UPDATE` | `z_loss=1e-4`, `clip=1.0`, `router_bias=FROZEN`, `CF=1.625` (0.58–0.94% drops), special-token LM-head LR `√32×` | `z_loss=1e-4`, `clip=1.0`, `router_bias=FROZEN`, `CF=1.625`, `reseed_special_tokens=False` | TIS off-policy correction, `moe_router_replay=True`, no clip |
| **Tokens / Epochs** | 18T tokens (`<= 8` epochs/cell) | 149.5B tokens (3,240 × 176 × 262k) | 319.1B tokens (6,916 × 176 × 262k): **1.0 epoch** of 216 10.05 stores (79.6%) + 20.4% Harrier replay | 36.27B tokens (4,324 × 32 × 262k): **5.17 epochs** of 6.32B unique SFT tokens (90%) + 0.30 epochs clean books (10%) | 200 RL updates (online rollouts) |

- **Next action:** Complete SFT1/SFT2 data scan (`/benfeuer/gatesft-scan-sft-data-v3`), rank all hypotheses by evidence, and propose 1–3 cheap SFT continuation tests.

### 2026-12-29 13:05 UTC - Milestone 2: SFT1 & SFT2 data audit, ranked hypotheses, and proposed continuation tests

- **Question:** How much verbatim looping, length truncation, and duplication exists per source in SFT1 and SFT2? Putting lineage measurements, recipe diffs, and data scans together, which mechanisms explain the `attn_gate` imbalance, and what 1–3 cheap SFT continuation tests should be run next?
- **Published source revision:** `6e5833320e5` (`scripts/scan_sft_data.py`, 24-worker parallelized exact `#198` period detector `detect_strict_loop`, `max_period=4096, min_repeats=3.0, min_run_tokens=64`).
- **Job executed:** `/benfeuer/gatesft-scan-sft-data-v3` (`cw-us-east-08a` 32 CPU, BATCH, succeeded in `225.6s`) -> `s3://marin-us-east-08a/marin/experiments/mochi-gate-sft/data_audit/sft_data_audit_v1.json`.
  - Scanned all 7/7 SFT2 components (`100%` of mix, up to 2,000 docs/source = 14,000 docs) and top 25/216 SFT1 stores (`77.9%` of SFT1 packed sequences, 400 docs/store = 10,000 docs).

#### Result 4: Per-source SFT2 data audit (`100%` of mix)

| SFT2 Source | Mix Share | Epochs | Schema | Full-Doc Verbatim Loop | Assistant-Turn Loop (Tail) | Missing EOT / Unclosed Think | Within-Source Near-Dup (MinHash ≥0.8) | Same-128-Tok Prefix |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `phase3-pooled-nmax` | `48.79%` | `5.17×` | `input_ids + assistant_masks` | `4.85%` | `0.10%` (`0.00%`) | `0.00%` / `0.00%` | `0.00%` | `21.65%` |
| `lean-arm3-goedel` | `13.12%` | `5.17×` | `input_ids + assistant_masks` | `8.10%` | `0.50%` (`0.00%`) | `0.50%` / `0.00%` | `0.00%` | `100.00%` |
| `phase3-terminal-bench` | `10.55%` | `5.17×` | `input_ids + assistant_masks` | `11.60%` | `0.20%` (`0.00%`) | `0.00%` / `0.00%` | `0.00%` | `100.00%` |
| `replay/clean-books` | `10.00%` | `0.30×` | `input_ids` | `0.00%` | — | `0.00%` / `0.00%` | `0.00%` | `0.20%` |
| `lean-arm3-nemotron` | `8.63%` | `5.17×` | `input_ids + assistant_masks` | `0.60%` | `0.40%` (`0.05%`) | `0.00%` / `0.00%` | `0.00%` | `1.60%` |
| `phase3-tb-science-lite` | `8.08%` | `5.17×` | `input_ids + assistant_masks` | `20.70%` | `0.10%` (`0.00%`) | `0.00%` / `0.00%` | `0.00%` | `100.00%` |
| `bigmochi-trace-repair` | `0.82%` | `5.17×` | `input_ids + assistant_masks` | `5.90%` | `1.60%` (`0.00%`) | `0.00%` / `0.05%` | `0.00%` | `79.55%` |
| **SFT2 Weighted Total (90% SFT)** | **`100%` (`90%`)** | **`5.17×` SFT** | **Masked (`assistant_masks`)** | **`6.43%` (`7.14%`)** | **`0.21%` (`0.005%` tail)** | **`0.07%` / `0.00%`** | **`0.00%`** | **`43.1%` (`47.9%`)** |

*Note: `100%` prefix-128 sharing on `lean-arm3-goedel`, `phase3-terminal-bench`, and `phase3-tb-science-lite` reflects shared system prompts; exact-doc and MinHash-0.80 near-dups within each source are `0.00%`, while **cross-epoch repeats are `5.17×` across 100% of the 90% SFT pool**. `61.4%` of SFT2 docs are `>= 16k` tokens and `51.2%` are `>= 32k` tokens (vs `50.2%` / `31.0%` in SFT1).*

#### Result 5: Per-source SFT1 data audit (top 25/216 stores = `77.9%` of packed sequences; **ALL 25 stores have ONLY `input_ids` and trained with ALL-POSITION LOSS!**)

| SFT1 Store (selected highlights + weighted total) | SFT1 Share | Full-Doc Loop (**trained on!**) | Assistant-Turn Loop | Missing EOT / Unclosed Think | Near-Dup (MinHash ≥0.8) |
|---|---:|---:|---:|---:|---:|
| `nemotron_sft_v3/math_v3/train` | `20.36%` | `0.75%` | `0.00%` | `0.00%` / `0.00%` | `0.00%` |
| `nemotron_sft_v3/math_v2/high` | `6.93%` | `0.25%` | `0.00%` | `0.00%` / `0.00%` | `0.00%` |
| `nemotron_sft_v3/competitive_programming_v2/python` | `5.86%` | `0.25%` | `0.25%` | `0.00%` / `0.00%` | `0.00%` |
| `nemotron_sft_v3/competitive_programming_v2/cpp` | `5.82%` | `0.00%` | `0.00%` | `0.00%` / `0.00%` | `0.00%` |
| `nemotron_sft_v3/math_proofs_v1/lean` | `4.03%` | `2.50%` | `1.75%` (`0.25%` tail) | `0.00%` / `0.00%` | `0.00%` |
| **`nemotron_sft_v3/finance_v1/train`** | **`3.94%`** | **`69.75%`** | `0.50%` | `0.00%` / `0.00%` | **`11.75%`** |
| `nemotron_sft_v3/science_v2/vendor` | `3.68%` | `0.00%` | `0.00%` | `0.00%` / `0.00%` | `0.00%` |
| `agenttrove` | `2.06%` | `3.75%` | `0.75%` (`0.25%` tail) | `0.00%` / `0.00%` | `0.00%` |
| **`openthoughts4-code-glm-5.2-n4`** | `1.73%` | `4.25%` | **`4.00%`** | `0.00%` / `0.00%` | `0.00%` |
| **`open_swe_traces` (6 top stores combined)** | **`7.97%`** | **`10.25%–41.75%`** | `0.00%–0.75%` | `0.00%` / `0.00%` | `0.00%` |
| **`nemotron_sft_v3/swe_v1/r2e_gym` + `swe_v2/openhands_swe`** | **`1.95%`** | **`27.50%–30.25%`** | `0.00%` | `0.00%` / `0.00%` | `0.00%` |
| **SFT1 Top-25 Weighted (`77.9%` coverage, 1.0× epoch)** | **`77.87%`** | **`7.45%`** (`8.44%` doc-tok) | **`0.28%`** (`0.02%` tail) | **`0.00%` / `0.00%`** | **`0.59%`** |

Key data finding: In BOTH SFT1 and SFT2, assistant turns have very few exact verbatim loops (`0.28%` SFT1, `0.21%` SFT2; `<= 0.02%` terminal) and essentially zero length truncation (`0.00%` SFT1, `0.07%` SFT2). However, **user/tool observations contain heavy verbatim repeats (`7.45%` weighted across SFT1; `69.75%` in `finance_v1`, `10%–42%` across SWE/agent traces)** — and **SFT1 charged full next-token loss on ALL of those tokens** because it trained with `TextLmDatasetFormat()` and zero `assistant_masks`! Meanwhile, SFT2 masked those turns out properly, but repeated its long synthetic traces (`51.2% >= 32k` tokens) **`5.17×` epochs**.

#### Result 6: Ranked Hypotheses by Evidence

1. **[Rank 1 — Primary origin, ~86% of gate DiD] 18T-token pretraining naturally builds the copier-open / brake-close `attn_gate` circuit.**
   - *Evidence:* Pre-LCE base `step-390251` already shows `L46H02 +0.257`, 4 brakes `-0.28..-0.43`, core asymmetry `+0.583` (`86%` of SFT2's `+0.680`), in-loop gap `L46H02 − L46H00 = +0.815`, `in_loop` entropy `0.0090`, and `r = 0.944` correlation with SFT2 across all 2,304 heads. Next-token cross-entropy on web/code repetitions directly rewards opening the copier gate and closing anti-copy brakes whenever verbatim text repeats.
2. **[Rank 2 — Primary SFT1 amplifier] SFT1's `4.33×` elevated `adam_lr` (`3.29e-5 = muon_lr`, `warmup=0`, `WD=0`) + ALL-POSITION loss on `7.45%` verbatim-repeating user/tool/table traces.**
   - *Evidence:* `post_lce -> sft1` produced the largest single-stage Layer 46 `attn_gate.weight` shift (`14.9%–20.1%`, `4×` larger than LCE/SFT2), the largest `L46H02` DiD jump (`+0.048`, `p = 2.5e-5`), the largest `BRIEF_asym` jump (`+0.045`, `p = 1.6e-3`), and the largest global `P > 2,048` shift (`+0.058`, `p = 1.9e-5`). All 25 top SFT1 caches lacked `assistant_masks`, so SFT1 directly trained `attn_gate` on verbatim repeated spans in `finance_v1` (`69.8%`) and SWE logs (`10%–42%`).
3. **[Rank 3 — Primary SFT2 amplifier] Multi-epoch over-sharpening (`5.17` epochs, `WD=0`) on ultra-long (`51.2% >= 32k`) synthetic reasoning traces.**
   - *Evidence:* Despite fixing `adam_lr` (`10.2×` lower), warmup, and assistant-only loss (`0.21%` assistant loops, `0.00%` within-source near-dups), and barely rotating `attn_gate.weight` (`4.7%`), SFT2 cut `in_loop` entropy in half (`0.0086 -> 0.0045`, `p = 2.5e-7`), drove the absolute in-loop gap `L46H02 − L46H00` to its lineage worst (`+0.844` vs `+0.712` in SFT1), shifted onset asymmetry `+0.040`, and pushed global `P > 2,048` asymmetry another `+0.046` (`p = 1.4e-4`).
4. **[Rank 4 — Secondary] Long-context extension (`262K` vs `SW = 2,048`) and zero `gate_router_weight_decay` post-pretraining.**
   - *Evidence:* LCE added a modest local bump (`BRIEF_asym +0.026`, `p = 2.3e-11`, `L46` weight shift `6.2%`). Zero WD after step 390,251 did not blow up global gate norms (`309.00 -> 309.09`), though `L45–L46` norms rose `+2%–3.5%` in SFT1.
5. **[Rank 5 — Ruled out] Cross-document attention leakage in packing & truncated/looping assistant SFT traces.**
   - *Evidence:* `block_cross_document_attention=True` isolated documents in both attention and ShortConv across pretraining, LCE, SFT1, and SFT2. Assistant-turn strict loops are `<= 0.28%` (`<= 0.02%` terminal) and length truncation is `<= 0.07%`.

#### Result 7: Three Cheap Proposed Tests (no training launched without approval)

All three tests run as short 2-rack (128× GB200) continuations from pre-SFT `step-393491` (or `step-400407` for Test 2), evaluated via the 6-minute `#198` teacher-forced forward pass (`BRIEF_asym`, `L46H02 − L46H00` operating gap, `in_loop` entropy, `global P>2k`) plus `#198`'s 4-benchmark core eval panel (`genomeqa`, `arc-agi-2`, `ifbench`, `gpqa-diamond`):

1. **Test 1 (SFT1 fix — highest priority): Assistant-only loss (`SerializedChatLmDatasetFormat`) + matched `adam_lr = muon_lr / 4.333` + 2% warmup vs SFT1 control (`TextLmDatasetFormat` + `adam_lr = muon_lr`, `warmup=0`) from `step-393491` (500 updates, ~3.5h on 2 racks).**
   - *What it decides:* Separates whether SFT1's `19.5%` Layer 46 gate rotation and `+0.045 / +0.058` local/global asymmetry jump were driven by all-position loss + `4.33×` Adam LR.
2. **Test 2 (SFT2 epoch-sharpening test — includes a zero-training prerequisite!): First measure existing saved SFT2 intermediate checkpoints (`step-401000` ~0.7 epochs and `step-402569` = 2.59 epochs, already on `s3://marin-us-east-02a/marin/grug/mochi-sft2-ricardo-lean-repair-books/2026.12.21/...`) to plot the exact epoch curve of `in_loop` entropy and `L46H02 − L46H00`; then test 1-epoch fresh data vs 5-epoch repeated data at matched updates from `step-400407` (500–1,000 updates).**
   - *What it decides:* Confirms whether multi-epoch over-sharpening (`5.17×`) caused SFT2's `2×` entropy collapse and brake re-closing (`L46H00` `0.911 -> 0.828`, `L45H27` `-0.288 -> -0.352`), and sets a safe epoch cap for future SFT mixes.
3. **Test 3 (Gate regularization / freezing during SFT): Re-enable `gate_router_weight_decay = 0.02` (or freeze `attn_gate` / `0.1×` LR on `attn_gate`) vs `WD = 0.0` from `step-393491` (500 updates, ~3.5h on 2 racks).**
   - *What it decides:* Tests whether constraining `attn_gate` directly during SFT prevents gate-asymmetry growth — or whether (as `rl_200`'s `0.44%` weight shift with `-0.224` operating-gap improvement implies) upstream residual-stream changes dominate even when `attn_gate` is frozen.

### 2026-12-29 15:05 UTC - Close-out: User decision deferring SFT training-cause follow-ups to Future work

- **Decision:** Because most of the measured copier-vs-brake `attn_gate` pattern is already present in pre-LCE base `step-390251` (`+0.583` swing contrast vs `+0.680` in SFT2; `0.815` vs `0.844` in-loop gap), SFT training-cause follow-ups are lower priority. Closing out the `mochi-gate-sft` lane with zero training launched and zero `/benfeuer/gatesft-*` Iris jobs running.
- **Evidence synthesis:** Consolidated in the [#198 evidence comment](https://github.com/marin-community/marin-logbooks/issues/198#issuecomment-8189508777), which details limits of the replay measurement and introduces the zero-training `attn_gate` weight-swap forward pass.
- **Future work (deferred Tests A / B / C — corresponding to Tests 1 / 2 / 3 above):**
  - **Test A (SFT1 recipe isolation — split into one run per setting):** First run a CPU exact-period scan on a pretraining/LCE mix sample to baseline SFT1's `7.45%` full-doc repeat rate; if training follow-ups are later approved, split Test 1 into two separate 500-step runs from `step-393491` changing one setting at a time (**loss mask only** vs **Adam LR + warmup only**).
  - **Test B (SFT2 epoch sharpening — zero-cost mid-SFT2 probe first):** Run the forward-only probe on already-saved intermediate SFT2 checkpoints (`step-401000` ~0.7 epochs and `step-402569` = 2.59 epochs) first, and replay SFT1/RL-200 loop traces across checkpoints to remove SFT2 self-generation confounding, before any 1-epoch vs 5-epoch continuation run.
  - **Test C (Gate weights vs upstream inputs — gate-swap test first):** Run the zero-training `attn_gate` weight-swap forward pass described in the [#198 evidence comment](https://github.com/marin-community/marin-logbooks/issues/198#issuecomment-8189508777) (SFT2 with base/SFT1 `attn_gate` tensors and vice versa) before any `gate_router_weight_decay = 0.02` or frozen-gate continuation run.

## Final decision

- **Summary answer:** Pretraining (`step-390251`) already accounts for ~86% of Mochi's copier-vs-brake `attn_gate` swing contrast (`+0.583` of SFT2's `+0.680`) and 97% of the in-loop `L46H02 − L46H00` gap (`0.815` vs `0.844`). SFT1 produced the largest Layer 46 gate-weight rotation (`19.5%`) and local/global swing-contrast jump (`+0.045` / `+0.058`) under a `4.33×` Adam LR jump (`warmup=0`, `WD=0`) and all-position loss over `7.45%` verbatim-repeating user/tool traces, while lowering the absolute in-loop gap (`0.712`). SFT2 fixed Adam LR and assistant masking, but `5.17` epochs on ultra-long (`51.2% >= 32k`) synthetic reasoning traces returned the in-loop gap to `0.844` and halved `in_loop` entropy (`0.0086 -> 0.0045`, confounded by SFT2 self-generation). Big Mochi RL-200 cut strict loops ~3× (`8.2%`) and narrowed the in-loop gap to `0.488` with only `0.44%` L46 gate-weight change by shifting the upstream residual stream.
- **Status (closed):** Per user decision, SFT training-cause work is deprioritized and this lane is closed. Tests A/B/C and the zero-training gate-swap / mid-SFT2 probes are recorded as **Future work** on `#203` and cross-linked with the [#198 evidence comment](https://github.com/marin-community/marin-logbooks/issues/198#issuecomment-8189508777).
