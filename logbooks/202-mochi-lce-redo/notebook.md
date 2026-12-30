# Mochi 262K Long-Context Extension Redo on the #162 r4 Mix

- **Coordinating issue:** [marin-community/marin-logbooks#202](https://github.com/marin-community/marin-logbooks/issues/202)
- **Related mix & Snowball ablation:** [marin-community/marin-logbooks#162](https://github.com/marin-community/marin-logbooks/issues/162)
- **Original Mochi 262K LCE recipe selection:** [marin-community/marin-logbooks#37](https://github.com/marin-community/marin-logbooks/issues/37)
- **Marin base commit:** `a9b155a824d` (`origin/main`)
- **Eval definitions base:** `eae0d03a716` (draft PR `marin#13984`: RULER 202k/256k, AA-LCR, MRCR 128k/256k, `together_glm` GLM-5.3-Flash judge anchor) + `runner.py` isolated `secret_spec` fix from `b6a8e5c9f06` (draft PR `marin#13983`)

## Question and Decision Criteria

Rerun Mochi 535B-A23B's final 262K LCE phase on the decontaminated `#162` r4 mix, starting from the exact pre-LCE merged `step-390251` checkpoint that initialized Mochi's release 262K LCE run (`hero-lce-log65536sq-step390k` -> `step-393491`).

Before launching any training run:
1. Verify the exact starting checkpoint, reference post-LCE checkpoint, existing BF16 schema-3 exports, and `#162` r4 mix manifests in-region on CoreWeave S3.
2. Compute paired baseline scores on all 10 `#162` benchmarks (`mrcr-32k/65k/128k/256k`, `ruler-202k`, `ruler-256k`, `longbench-v2` `no-thinking`, `aa-lcr` with `zai-org/GLM-5.3-Flash`, `gpqa-diamond`, `imo-answerbench` with `zai-org/GLM-5.3-Flash`) for both `step-390251` (merged, pre-LCE) and `step-393491` (release post-LCE), with 95% confidence intervals, `stop_reason=length` rates, and mean completion lengths.
3. Propose the Mochi training plan (rack layout, step/token budget, LR schedule, priority) for confirmation before submitting any training job.

## 2026-12-29 11:33 UTC — In-Region S3 Verification of Checkpoints, Exports, and r4 Mix

### Inputs & Verification Jobs
Verified read-only in-region via Iris CPU jobs on `cw-us-east-02a` and `cw-us-east-08a` (both exit 0):

| Artifact | S3 Path | Region & Durability | Verified Size & Contents |
|---|---|---|---|
| **Pre-LCE starting checkpoint (merged handoff)** | `s3://marin-us-east-02a/marin/grug/hero-ctx65k-merge-hb-avg11/checkpoints/step-390251` | `US-EAST-02A`, permanent (delete-deny protected) | `3,381` files, `3,996.06 GiB` (`4,290,734,858,910 B`); `manifest.json`, `manifest.ocdbt`, `metadata.json` confirm equal-weight (1/11) hyperball average of `hero-ctx65k-step372k` `step-385500..step-390251`, optimizer state from `step-390251` |
| Raw unmerged pre-LCE checkpoint | `s3://marin-us-east-02a/marin/grug/hero-ctx65k-step372k/2026.08.19.2/checkpoints/step-390251` | `US-EAST-02A`, permanent (`is_temporary: false`) | `28,622` files, `8,216.00 GiB` |
| Post-LCE release checkpoint | `s3://marin-us-east-02a/marin/grug/hero-lce-log65536sq-step390k/2026.08.19.2/checkpoints/step-393491` | `US-EAST-02A`, permanent (`is_temporary: false`) | `30,219` files, `3,997.16 GiB` |
| Pre-LCE merged BF16 schema-3 export | `s3://marin-us-east-02a/marin/exports/mochi/merged/139b752890-cpu-20261118-a1` | `US-EAST-02A`, permanent (also HF `open-athena/Marin-Mochi-535B-A23B` branch `merged`) | `390` files, `997.42 GiB`, `export-manifest.json` complete (`export_id: 67d9108e...`); `max_position_embeddings: 65536`, `qk_mult: 1.66`, `log_scaling_*: null` |
| Post-LCE release BF16 schema-3 export (02a) | `s3://marin-us-east-02a/marin/exports/mochi/step-393491/468c3103dd-cpu-20261110-schema3-a1` | `US-EAST-02A`, permanent (also HF `open-athena/Marin-Mochi-535B-A23B` branch `step-393491`; byte-identical `08a` mirror verified at `997.42 GiB`, same `export_id: 1218e3a0...`) | `390` files, `997.42 GiB`, `export-manifest.json` complete; `max_position_embeddings: 262144`, `log_scaling_n_floor: 65536`, `log_scaling_alpha: 0.1`, `log_scaling_power: 2.0` |
| `#162` r4 decontaminated mix | `s3://marin-us-east-02a/marin/lcemix/mix/2026.12.23-r4/` | `US-EAST-02A`, permanent | `data-262k.json` (126,365 B), `data.json` (129,744 B), `length_stats.json` (59,614 B), `mix/` |

### Existing Eval Audit
- `02a/marin/evals`: 27,676 directories scanned; 19 matched the 10-eval prefixes; **0** Mochi/Hero hits.
- `08a/marin/evals`: 13 directories scanned; **0** matching 10-eval hits.
- Conclusion: all 10 benchmarks must be computed for both `pre_lce` (`step-390251` merged) and `post_lce` (`step-393491`).

## 2026-12-29 11:40 UTC — Baseline Eval Launcher (`experiments/mochi_lce_redo/evaluate.py`)

Prepared `experiments/mochi_lce_redo/evaluate.py` directly matching `#162`'s 10-benchmark selections, tokenizer (`marin-community/marin-tokenizer@a5ca45f2feb6c959bd87b81689aa7279b5bdcaa2`), and chat template (`MARIN_CHAT_TEMPLATE`, `apply_chat_template=True`, without SFT's `--default-chat-template-kwargs '{"enable_thinking": true}'`).

Serving on `cw-us-east-08a` GB200s (`INTERACTIVE` priority):
- Topology: 4x `GB200: 4` nodes (16 GPUs in 1 NVLink domain), TP1/BF16, DP16, EP16 (`--enable-expert-parallel`), `gpu_memory_utilization=0.9`, `max_model_len=262144`, `max_num_batched_tokens=2048`, `max_num_seqs=64`, `vllm_use_nccl_symm_mem=True`, `auto_overrides=False`.
- Compilation & CUDA graphs: `FULL_AND_PIECEWISE` with `splitting_ops=["vllm::unified_attention_with_output", "vllm::unified_kv_cache_update", "vllm::grug_moe_short_conv"]` and inductor combo kernels enabled (no eager mode).
- `pre_lce` (`step-390251` merged) passes `hf_overrides='{"max_position_embeddings": 262144, "max_seq_len": 262144}'` with `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` so 128k/256k benchmarks evaluate at the identical 262,144 served window.

## 2026-12-29 12:12 UTC — Baseline Launch Retry for `pre_lce` (`max_seq_len` Override)

- Dry-run plan passed for both checkpoints on `cw-us-east-08a`.
- First `pre_lce` launch failed at vLLM `ModelConfig` validation (`max_model_len (262144) > derived max_model_len (max_seq_len=65536.0)` because `hf_overrides` initially set only `max_position_embeddings` and not `max_seq_len`).
- Fix (`9eef2073de9`): added `"max_seq_len": 262144` to `hf_overrides` and forwarded `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`; relaunched `pre_lce` cleanly.

## 2026-12-29 22:09 UTC — Interim Paired Baseline Results (5/10 Complete: All 4 MRCR Windows + RULER-256k)

Aggregated in-region on `cw-us-east-08a` via `experiments/mochi_lce_redo/summarize_evals.py` (streaming FineStore archives directly; marginal 95% CIs via `evalrecords.eval_stats.measurement_interval`, paired Δ 95% CIs over matched `(dataset, source_row)` items).

| Benchmark | Pre-LCE (`step-390251` merged) (95% CI) | Post-LCE (`step-393491`) (95% CI) | Paired Δ (95% CI) | Scored (pre / post) | `stop_reason=length` (pre / post) | Mean compl. tok (pre / post) |
| --- | --- | --- | --- | --- | --- | --- |
| `mrcr-32k` | 7.0% [5.7, 8.3] | 7.9% [6.5, 9.2] | +0.9 pp ([-0.3, +2.1]) | 602/602 / 602/602 | 75.7% / 81.2% | 3,401 / 3,534 |
| `mrcr-65k` | 6.6% [5.6, 7.7] | 7.0% [6.0, 8.1] | +0.4 pp ([-0.6, +1.4]) | 901/901 / 901/901 | 79.6% / 85.6% | 3,510 / 3,705 |
| `mrcr-128k` | 5.0% [4.4, 5.6] | 5.8% [5.1, 6.5] | +0.8 pp ([+0.1, +1.5]) | 1,496/1,496 / 1,496/1,496 | 84.2% / 88.2% | 3,653 / 3,719 |
| `mrcr-256k` | 4.4% [3.9, 4.9] | 5.9% [5.3, 6.5] | +1.5 pp ([+0.8, +2.1]) | 1,779/1,779 / 1,779/1,779 | 83.7% / 89.4% | 3,626 / 3,781 |
| `ruler-256k` | 38.4% [35.9, 40.9] | 88.1% [86.3, 89.8] | +49.6 pp ([+46.9, +52.4]) | 1,298/1,298 / 1,298/1,298 | 71.1% / 82.9% | 246 / 276 |

### Key Takeaway
- **Raw 256K retrieval (`ruler-256k`) jumped +49.6 pp (`38.4% -> 88.1%`)** from Mochi's original Harrier 262K LCE, confirming positional/attention extension to 262K worked.
- **Multi-turn instruction-following retrieval (`mrcr-32k/65k/128k/256k`) barely moved (+0.4 to +1.5 pp, stuck at 5.8–7.9%)** and **`stop_reason=length` worsened across every window (+4.0 to +6.0 pp: 75.7–84.2% -> 81.2–89.4%, mean completion 3,534–3,781 tok, median 4,096)**. This mirrors the exact Harrier-LCE failure mode `#162` identified and fixed on Snowball via the r4 mix.

### Eval Record Locations (`s3://marin-us-east-08a/marin/evals`)
- `mrcr-32k` pre: `s3://marin-us-east-08a/marin/evals/mochilce-mochi-base-step390251-merged-mrcr-32k-4f65ecf6533f5b1caec3d48f73bdd794/record.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fevals%2Fmochilce-mochi-base-step390251-merged-mrcr-32k-4f65ecf6533f5b1caec3d48f73bdd794%2Frecord.json))
- `mrcr-32k` post: `s3://marin-us-east-08a/marin/evals/mochilce-mochi-base-step393491-mrcr-32k-693e54e25dab5401b8597569566e7678/record.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fevals%2Fmochilce-mochi-base-step393491-mrcr-32k-693e54e25dab5401b8597569566e7678%2Frecord.json))
- `mrcr-65k` pre: `s3://marin-us-east-08a/marin/evals/mochilce-mochi-base-step390251-merged-mrcr-65k-a0f97c60a5bc508d9978058d68fda257/record.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fevals%2Fmochilce-mochi-base-step390251-merged-mrcr-65k-a0f97c60a5bc508d9978058d68fda257%2Frecord.json))
- `mrcr-65k` post: `s3://marin-us-east-08a/marin/evals/mochilce-mochi-base-step393491-mrcr-65k-f649091190115684a8778f04ab2beae0/record.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fevals%2Fmochilce-mochi-base-step393491-mrcr-65k-f649091190115684a8778f04ab2beae0%2Frecord.json))
- `mrcr-128k` pre: `s3://marin-us-east-08a/marin/evals/mochilce-mochi-base-step390251-merged-mrcr-128k-ae5eff83f80e57a5a7e315e385b8a40f/record.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fevals%2Fmochilce-mochi-base-step390251-merged-mrcr-128k-ae5eff83f80e57a5a7e315e385b8a40f%2Frecord.json))
- `mrcr-128k` post: `s3://marin-us-east-08a/marin/evals/mochilce-mochi-base-step393491-mrcr-128k-0f88b7098a2b5b3a9654fea849821f0f/record.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fevals%2Fmochilce-mochi-base-step393491-mrcr-128k-0f88b7098a2b5b3a9654fea849821f0f%2Frecord.json))
- `mrcr-256k` pre: `s3://marin-us-east-08a/marin/evals/mochilce-mochi-base-step390251-merged-mrcr-256k-1b28d569a257504d98256fb6b34e66a4/record.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fevals%2Fmochilce-mochi-base-step390251-merged-mrcr-256k-1b28d569a257504d98256fb6b34e66a4%2Frecord.json))
- `mrcr-256k` post: `s3://marin-us-east-08a/marin/evals/mochilce-mochi-base-step393491-mrcr-256k-c697ee9a086054209f392b3338f71030/record.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fevals%2Fmochilce-mochi-base-step393491-mrcr-256k-c697ee9a086054209f392b3338f71030%2Frecord.json))
- `ruler-256k` pre: `s3://marin-us-east-08a/marin/evals/mochilce-mochi-base-step390251-merged-ruler-256k-edf8db496c9d5125a40566dd3012e528/record.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fevals%2Fmochilce-mochi-base-step390251-merged-ruler-256k-edf8db496c9d5125a40566dd3012e528%2Frecord.json))
- `ruler-256k` post: `s3://marin-us-east-08a/marin/evals/mochilce-mochi-base-step393491-ruler-256k-858deda2100a55fdad5a9657b1051dce/record.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fevals%2Fmochilce-mochi-base-step393491-ruler-256k-858deda2100a55fdad5a9657b1051dce%2Frecord.json))

## 2026-12-30 14:48 UTC — Complete 10-Benchmark Paired Baselines (Fixed-Stop Unrepaired + H3-Orth Repaired, 40/40 SUCCEEDED Records)

### Root Cause of Earlier Broken-Stop Scores (Fixed)
The 2026-12-29 interim MRCR scores (`4.4%–7.9%`, `75.7%–89.4%` `len_stop`) were caused by missing `generation_config.json` (`eos_token_id=[128001, 128008, 128009]`) in base HF exports: vLLM only stopped on `<|end_of_text|>` (`128001`) and leaked past `<|eot_id|>` (`128009`). Fixing `generation_config.json` across S3 (`167/167` exports) and HF Hub (`87/87` non-backup branches; upstream exporter fix in draft PR `marin#14011`) dropped MRCR `len_stop` from `76%–89%` to **`1.0%–1.9%`** and raised MRCR scores to **`19.5%–23.9%` pre-LCE and `25.3%–26.1%` post-LCE**.

### 1. Primary Baseline: Fixed-Stop Unrepaired (`eotfix`), Pre-LCE `step-390251` (merged) vs Post-LCE `step-393491`

| Benchmark | Pre-LCE `390251` (95% CI) | Post-LCE `393491` (95% CI) | Paired Δ (95% CI) | Scored (pre / post) | `len_stop` (pre / post) | Mean compl. tok (pre / post) |
| --- | --- | --- | --- | --- | --- | --- |
| `mrcr-32k` | 23.9% [21.0, 26.9] | 25.3% [22.3, 28.3] | +1.4 pp ([-0.9, +3.7]) | 602/602 / 602/602 | 1.3% / 1.7% | 447 / 466 |
| `mrcr-65k` | 23.5% [21.1, 25.8] | 25.3% [22.8, 27.7] | +1.8 pp ([-0.0, +3.6]) | 901/901 / 901/901 | 1.9% / 1.3% | 460 / 435 |
| `mrcr-128k` | 22.3% [20.5, 24.1] | 26.1% [24.2, 28.1] | +3.9 pp ([+2.2, +5.5]) | 1,496/1,496 / 1,496/1,496 | 1.0% / 1.2% | 408 / 435 |
| `mrcr-256k` | 19.5% [18.0, 21.1] | 25.8% [24.0, 27.5] | +6.2 pp ([+4.7, +7.8]) | 1,779/1,779 / 1,779/1,779 | 1.3% / 1.7% | 412 / 441 |
| `ruler-202k` | 88.3% [87.8, 88.9] | 90.6% [90.1, 91.0] | +2.2 pp ([+1.8, +2.7]) | 14,300/14,300 / 14,300/14,300 | 13.6% / 9.4% | 87 / 69 |
| `ruler-256k` | 37.6% [35.1, 40.1] | 88.0% [86.3, 89.8] | +50.4 pp ([+47.6, +53.2]) | 1,298/1,298 / 1,298/1,298 | 20.4% / 13.3% | 74 / 60 |
| `longbench-v2` | 39.4% [35.2, 43.7] | 46.7% [42.4, 51.1] | +7.4 pp ([+3.3, +11.4]) | 503/503 / 503/503 | 4.2% / 1.0% | 206 / 59 |
| `aa-lcr` | 11.5% [6.5, 19.4] | 11.5% [6.5, 19.4] | +0.0 pp ([-7.7, +7.7]) | 96/96 / 96/96 | 20.8% / 26.0% | 4,280 / 5,911 |
| `gpqa-diamond` | 32.3% [28.7, 36.2] | 34.0% [30.3, 37.9] | +1.7 pp ([-2.7, +6.1]) | 594/594 / 594/594 | 0.2% / 0.0% | 3,520 / 3,123 |
| `imo-answerbench` | 8.1% [6.9, 9.6] | 8.0% [6.8, 9.5] | -0.1 pp ([-1.8, +1.6]) | 1,595/1,596 / 1,596/1,596 | 0.2% / 0.2% | 5,746 / 5,415 |

RULER length buckets (`eotfix` pre -> post): `32k` `91.0% -> 91.5%` (`+0.6 pp`), `65k` `89.2% -> 89.7%` (`+0.5 pp`), `131k` `71.2% -> 90.3%` (`+19.0 pp`), `262k` `37.6% -> 88.0%` (`+50.4 pp`).

### 2. Fixed-Stop + H3-Orth Repaired (`h3-orth-exit`, `2643a22e`)

| Benchmark | Pre-LCE `390251` h3-orth (95% CI) | Post-LCE `393491` h3-orth (95% CI) | LCE Δ under h3-orth (95% CI) | H3-orth Δ on Pre (95% CI) | H3-orth Δ on Post (95% CI) |
| --- | --- | --- | --- | --- | --- |
| `mrcr-32k` | 24.4% [21.4, 27.4] | 27.1% [24.0, 30.2] | +2.7 pp ([+0.4, +4.9]) | +0.5 pp ([-1.1, +2.1]) | +1.8 pp ([+0.2, +3.3]) |
| `mrcr-65k` | 22.5% [20.2, 24.8] | 26.7% [24.2, 29.2] | +4.2 pp ([+2.4, +6.1]) | -1.0 pp ([-2.2, +0.3]) | +1.4 pp ([+0.2, +2.7]) |
| `mrcr-128k` | 21.8% [20.0, 23.6] | 27.3% [25.3, 29.3] | +5.5 pp ([+3.8, +7.1]) | -0.4 pp ([-1.5, +0.6]) | +1.2 pp ([+0.0, +2.3]) |
| `mrcr-256k` | 19.4% [17.9, 21.0] | 26.2% [24.4, 28.0] | +6.8 pp ([+5.2, +8.4]) | -0.1 pp ([-1.1, +0.9]) | +0.5 pp ([-0.7, +1.6]) |
| `ruler-202k` | 87.0% [86.4, 87.5] | 89.8% [89.3, 90.3] | +2.8 pp ([+2.3, +3.3]) | -1.4 pp ([-1.7, -1.1]) | -0.8 pp ([-1.1, -0.4]) |
| `ruler-256k` | 35.4% [33.0, 37.8] | 88.2% [86.5, 89.9] | +52.8 pp ([+50.0, +55.5]) | -2.2 pp ([-4.5, +0.2]) | +0.2 pp ([-1.3, +1.6]) |
| `longbench-v2` | 38.4% [34.2, 42.7] | 47.5% [43.2, 51.9] | +9.1 pp ([+5.2, +13.0]) | -1.0 pp ([-3.0, +1.0]) | +0.8 pp ([-1.1, +2.7]) |
| `aa-lcr` | 14.6% [8.9, 23.0] | 14.6% [8.9, 23.0] | +0.0 pp ([-9.2, +9.2]) | +3.1 pp ([-4.2, +10.5]) | +3.1 pp ([-3.7, +9.9]) |
| `gpqa-diamond` | 31.0% [27.4, 34.8] | 29.5% [25.9, 33.2] | -1.5 pp ([-6.4, +3.4]) | -1.3 pp ([-5.8, +3.1]) | -4.5 pp ([-9.0, -0.1]) |
| `imo-answerbench` | 9.3% [7.9, 10.8] | 7.3% [6.2, 8.7] | -1.9 pp ([-3.6, -0.3]) | +1.2 pp ([-0.4, +2.7]) | -0.7 pp ([-2.3, +0.9]) |

### 3. Post-Fix Runaway Loop Audit (MRCR + RULER, Real Token IDs, Exact `#203` `loop-regress` Detectors)

| Benchmark | Pre `eotfix` `runaway_strict` / `len_stop` | Post `eotfix` `runaway_strict` / `len_stop` | Pre `h3-orth` `runaway_strict` / `len_stop` | Post `h3-orth` `runaway_strict` / `len_stop` |
| --- | --- | --- | --- | --- |
| `mrcr-32k` | 0.5% / 1.3% | 0.2% / 1.7% | 0.0% / 1.2% | 0.3% / 1.8% |
| `mrcr-65k` | 0.2% / 1.9% | 0.0% / 1.3% | 0.1% / 1.4% | 0.0% / 0.6% |
| `mrcr-128k` | 0.1% / 1.0% | 0.1% / 1.2% | 0.1% / 1.2% | 0.1% / 1.0% |
| `mrcr-256k` | 0.2% / 1.3% | 0.3% / 1.7% | 0.1% / 1.3% | 0.2% / 1.2% |
| `ruler-202k` | 7.9% / 13.6% | 4.3% / 9.4% | 6.5% / 13.6% | 4.8% / 11.3% |
| `ruler-256k` | 15.2% / 20.4% | 7.5% / 13.2% | 15.2% / 24.5% | 6.9% / 14.2% |

### 4. Judge Configuration & Provenance
- **AA-LCR** (`zai-org/GLM-5.3-Flash` via Together, CPU `responses_from` regrade with zero solver calls): `benfeuer/lce-evals-benchmarks` (`PR #13984`) @ `736700c8bc2`, `VERSION="2026.12.30"`, `max_completion_tokens=8192`, `incomplete_retry_tokens=16384`, `completion_policy=COMPLETED_TEXT`, `strip_reasoning_blocks=True`. `96/96` scored (`0` infra errors) on all 4 arms.
- **IMO-AnswerBench** (`zai-org/GLM-5.3-Flash` via Together, CPU `responses_from` regrade with zero solver calls): `benfeuer/lce-evals-benchmarks` (`PR #13984`) @ `53c194235b9`, `ANSWERBENCH_VERSION="2026.12.30.1"`, `sampling=JudgeSamplingParams()` (provider default, matching `proof_judge_spec`), `label_scan="lines"` (fail-closed on empty/truncated/missing/contradictory verdicts), `max_completion_tokens=32768`, `incomplete_retry_tokens=65536`, `completion_policy=COMPLETED_TEXT`, `strip_reasoning_blocks=True`, `request_timeout=600`, `transport_attempts=3`, `transport_budget=1200`. Scored `1,596/1,596` (`0` infra errors) on `post_lce`, `pre_lce_h3orth`, and `post_lce_h3orth`, and `1,595/1,596` (`99.94%`, `1` persistent >65k-token `infra_error` = `0.063%`, well below `marin_2026_12_10` policy cap `2.0%`; Imbens-Manski CI automatically accounts for the 1 missing attempt) on `pre_lce`.

### 5. Training Plan Proposal (Status: `training queued behind r15`)
- **Launch status:** Held — **training queued behind `sft2-rl r15`** (64 hosts on `08a`) and pending go/no-go confirmation.
- **Starting checkpoint:** `s3://marin-us-east-02a/marin/grug/hero-ctx65k-merge-hb-avg11/checkpoints/step-390251` (`US-EAST-02A`, permanent).
- **Data mix:** Decontaminated `#162` r4 262K mix (`s3://marin-us-east-02a/marin/lcemix/mix/2026.12.23-r4/data-262k.json`, 200B budget, `US-EAST-02A`, zero cross-region data reads).
- **Architecture & schedule (matched 1-to-1 to release `hero-lce-log65536sq-step390k` except data mix):** `262,144` context, log-scaling floor `65,536` / slope `0.1` / power `2.0` on global attention layers, `qk_mult=1.66`, `CP4 x EP16`.
- **Layout & steps:** `11` GB200 racks on `cw-us-east-02a` (`4,194,304` tok/rack/step -> `46,137,344` tok/step, batch `176` sequences) for **`3,240` steps (`149.5B` tokens**, LR linear decay `5% -> 1%` of peak, permanent checkpoints every `500` steps + final `step-393491` — exact compute/token match to `step-393491`; optional `4,335` steps / `200.0B` tokens full 1-epoch r4 pass if requested).
- **Priority:** `PRODUCTION` (or `INTERACTIVE` / `NORMAL` per cluster availability after `r15`).
