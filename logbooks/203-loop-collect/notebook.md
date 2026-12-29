---
title: "Mochi loop corpus collection from existing traces (#203 loop-collect arm)"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/203"
related_issues:
  - "https://github.com/marin-community/marin-logbooks/issues/198"
  - "https://github.com/marin-community/marin-logbooks/issues/208"
  - "https://github.com/marin-community/marin-logbooks/issues/115"
  - "https://github.com/marin-community/marin-logbooks/issues/105"
  - "https://github.com/marin-community/marin/issues/12586"
  - "https://github.com/marin-community/marin/issues/12798"
research_branch: "codex/203-loop-collect"
marin_base_revision: "00a85fecb75a40f9c1b834d463df8d570845758a"
status: active
---

# Mochi loop corpus collection from existing traces (#203)

## Objective and consumers

- **Goal:** Collect a clean, deduplicated, detector-audited corpus of loop instances from **existing** Mochi evaluation and RL rollout traces (zero new generation).
- **Priority order:**
  1. **SFT2-generated traces first (`v1`):** `#198`/`#203` evals, `mochisft2` and December-policy 23-family evals on SFT2 `step-404731`, `r12` rollouts (`/benfeuer/sft2-rl-mochi-20261228-r12`), and `r13` rollouts as they appear. Strictly separate pure unmodified `sft2_unmodified` (`step-404731`) from `sft2_edited` (`Arm C/D/E/F/G/F1/F2`, `r13`).
  2. **Auxiliary sources (`v2`):** Big Mochi RL-200 rollouts (`marin#12798`), `launch27`/`launch28`, logbooks `#105`/`#115` (including the 23-family loop audit), `marin#12586` panels, `Micro210` evals, SFT1 `step-400407` evals, and public Hugging Face `open-athena/mochi-rl-*` trace datasets. Non-SFT2 loops are tagged `auxiliary` and used only via text replay through SFT2.
- **Canonical S3 root:** `s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/loop-corpus/vN/` with `manifest.json`.
- **Consumers:** `mochi-loop-v2` (F2 probe training on SFT2 activations) and `loop-sae` (F1 SAE feature training on SFT2 activations). Both consumers requested:
  - `replay_token_ids` and `replay_prompt_len` populated for **both** `real_runaway_loop` and `benign_legitimate_repeat` records;
  - `pre_onset_token_ids` and `pre_onset_window` covering **at least 256 tokens** before onset;
  - a family-matched `sft2_unmodified_clean_ctrl.jsonl.gz` split (~200–600 clean non-loop SFT2 traces) for SAE/probe negative controls.

## Detectors and classification

1. **SkyRL suffix detector** (`vendor/skyrl/skyrl-train/skyrl_train/trajectory_runners/loop_detection.py::detect_tail_loop`): evaluated at `minimum_occurrences=8` (strict tail) and `minimum_occurrences=4` (SkyRL `LoopFamilyConfig` default), `max_period_tokens=512`, `tail_tokens=4096`.
2. **`#198` exact-period detector** (`loop_onset.py::detect_strict_loop`): exact verbatim repeating token block anywhere in `response_ids` across primitive periods `1..8,192` tokens (`min_repeats=3.0`, `min_run_tokens=64`).
3. **Jais-3 4-copy character detector**: exact 4 consecutive copies of any primitive character period `P` in `1..1,024` chars (requiring `>= 32` repeating chars for `P <= 10` so trivial punctuation/whitespace runs like `"    "` do not false-positive).
4. **Benign vs. real runaway classification:** calibrated on the 56 finished ARC-AGI-2 grids from `#203` Phase 1C (`42` short `P<=64` + `14` medium `P=67..90`, including up to 16 repeated grid rows) while preserving 100% recall on `length_stop`, `#115` cheap-strict, `P > 2,048`, and sustained non-grid runaways.

## Entries

### 2026-12-29 - Handoff from `mochi-loop-v2`, harvester audit, and pipeline fixes

- Received handoff from `mochi-loop-v2` (`codex/203-mochi-loop-v2 @ 55706a84266`) and synced schema requirements with `loop-sae`.
- Left `mochi-loop-v2`'s existing `/benfeuer/loopv2-collect-*` jobs untouched.
- Audited the prototype scripts and identified five defects fixed in `logbooks/203-loop-collect/scripts/`:
  1. `detectors_3way.py::detect_jais_4copy_char` used a stride-4 8-gram anchor loop, missing ~75% of character periods (every period not divisible by 4). Replaced with a vectorized exact `P=1..64` scan plus stride-1 16-gram rolling-hash `P=65..1024` scan verified against a brute-force oracle in `tests/test_detectors_and_classifier.py`.
  2. `collect_merge_corpus.py` deduplicated on nonexistent keys (`sample_id`, `response_tokens`) and unpacked a 2-tuple as a 3-tuple. Rewritten cleanly in `merge_corpus.py`.
  3. `tok_helpers.py` only inspected `conv["steps"][0]` (missing multi-turn agentic loops in `tb2`, `swebench-*`, `ds-1000`, etc.) and truncated `pre_onset_window` at 1,200 chars (`<256` tokens). Updated to scan every assistant turn, emit `>=256`-token pre-onset windows + token IDs, retain `replay_token_ids` on benign records, and collect a stratified `sft2_unmodified_clean_ctrl` slice.
  4. `collect_inventory.py` mixed unmodified `SFT2 step-404731` with edited arms (`Arm C/D/E/F/G/F1/F2`) under `sft2_primary`, missed `open-athena/mochi-rl-*` HF datasets, and ran `02a` reads from `08a` single-threaded. Split inventory by region (`cw-us-east-08a` vs `cw-us-east-02a` vs `hf_public`) and parallelized harvesting with in-region `ProcessPoolExecutor` workers.
  5. `collect_loops_worker.py` checked `skyrl_suffix_8` before finished grid detection, risking misclassification of finished ARC-AGI-2 grids that terminate on `>=8` identical rows with `stop_reason == "stop"`. Calibrated and unit-tested in `classifier.py`.

### 2026-12-29 - Inventory v2, `loop-corpus/v1` publication, and private HF backup (`tag: v1`)

- **Inventory (`/benfeuer/loopcollect-inventory`, `cw-us-east-08a`, `BATCH`, succeeded in 58.0s, commit `be563776715`):**
  - Cataloged `3,385` existing Mochi trace sources (`99` SFT2 eval dirs on `08a`, `151` SFT2 eval dirs on `02a`, `10` SFT2 RL run-record stores incl. `r12`/`r13`/`r9`, `3,113` auxiliary S3 eval/RL archives across `02a`/`08a`, and `12` public `open-athena/mochi-*` HF trace datasets) at `s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/loop-corpus/inventory_v2.json`.
- **Early SFT2 slice `loop-corpus/v1` (`/benfeuer/loopcollect-v1-sft2-08a`, `/benfeuer/loopcollect-v1-sft2-rl`, `/benfeuer/loopcollect-merge-v1`, all `succeeded` with 0 errors):**
  - **S3 root:** `s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/loop-corpus/v1/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fexperiments%2Fmochi-loop-v2%2Floop-corpus%2Fv1))
  - **Scanned:** `136,820` assistant turns (`441,115,168` tokens, `0` read errors) covering `#198`/`#203` SFT2 evals (`08a`) and all `10` SFT2 RL stores (`r12`, `r9`, `sft2-rl`, `r13` had `0` sealed attempts at scan time).
  - **Unique loop instances:** `6,097` (`4,206` real runaways + `1,891` benign legitimate repeats; `0` dedup drops), `100.0%` (`6,097/6,097`) with `>= 256` pre-onset tokens, `3,728` with exact native token IDs & onset logprobs, plus `96` clean non-loop SFT2 controls (`sft2_unmodified_clean_ctrl.jsonl.gz`).
  - **Splits:**
    - `sft2_unmodified_real.jsonl.gz`: `326` (`<=64`: `45`, `65-2048`: `194`, `>2048`: `75`, `char_only`: `12`)
    - `sft2_unmodified_benign.jsonl.gz`: `55`
    - `sft2_unmodified_clean_ctrl.jsonl.gz`: `96`
    - `sft2_edited_real.jsonl.gz`: `1,623` (`<=64`: `764`, `65-2048`: `568`, `>2048`: `281`, `char_only`: `10`)
    - `sft2_edited_benign.jsonl.gz`: `365`
    - `auxiliary_real.jsonl.gz`: `2,257` (`r12`/`r9`/`sft2-rl` `step >= 1`, 100% native token IDs + onset logprobs)
    - `auxiliary_benign.jsonl.gz`: `1,471` (100% native token IDs + onset logprobs)
  - **Detector hits / Mtok (real / total):** `skyrl_suffix_8` `4.02 / 4.02` (`0` benign FP), `skyrl_suffix_4` `4.10 / 4.10`, `exact_198` `8.65 / 9.23`, `jais_4copy_char` `5.62 / 9.83`.
  - **Detector agreement on real runaways (`n=4,206`):** `skyrl+exact+jais` `1,442` (`34.3%`), `exact` only `1,396` (`33.2%`), `exact+jais` `650` (`15.5%`), `jais` only `388` (`9.2%`), `skyrl+exact` `329` (`7.8%`), `skyrl+jais` `1`.
- **Private Hugging Face backup (`/benfeuer/loopcollect-hf-backup-v1`, `cw-us-east-08a`, `BATCH`, `--secret-ref secret/tasks/users/me/hf-write`, commit `63921cd213e`, succeeded in 3.5s):**
  - **Repo:** `https://huggingface.co/datasets/open-athena/mochi-loop-corpus-v1` (`private=True`, tag `v1`, commit `aa8f55b6c49da2f09ee84d7c7a241ba5ac699e00`).
  - **Verification:** `private=True`, `9/9` corpus files + `README.md` dataset card uploaded, total bytes exact match (`82,373,640 / 82,373,640`), `manifest.json` SHA-256 exact match (`dff454202e27f423b2ee2e761f1ff8a465b51eb73be4ad101a626897f58d6f44`).
- **Operational notes for `v2`:** Three initial `32GB` auxiliary RL shards (`s1/s2/s3`) and two `32GB` auxiliary `02a` eval shards (`s4/s0`) hit OOM (`exit=137`). Switched `harvest_evals.py` and `merge_corpus.py` to streaming gzip writes (`d1d0f7784ad`); all 4 auxiliary RL shards (`s0`, `s1-r2`, `s2-r3`, `s3-r2`), `v2-aux-08a`, `v2-aux-hf`, and `v1-sft2-02a-s0` have now succeeded.

### 2026-12-29 - Complete SFT2 + RL + HF `loop-corpus/v2` publication and private HF backup (`tag: v2`)

- **Merge (`/benfeuer/loopcollect-merge-v2`, `cw-us-east-08a`, `BATCH`, succeeded in 1m33s, 10 shards merged):**
  - Shards merged: `v1_sft2_08a`, `v1_sft2_02a_s0`, `v1_sft2_02a_s1`, `v1_sft2_rl`, `v2_aux_08a`, `v2_aux_hf`, `v2_aux_rl_s{0,1,2,3}` (100% of SFT2 `#198`/`#203`/23-family `02a` BF16+MXFP8+ArmD evals, 100% of all 132 RL run-record stores across `r12`/`r9`/`sft2-rl`/Big Mochi/`#105`/`#115`, all `08a` auxiliary evals, and all 12 public `open-athena/mochi-*` HF trace datasets).
  - **S3 root:** `s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/loop-corpus/v2/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fexperiments%2Fmochi-loop-v2%2Floop-corpus%2Fv2))
  - **Scanned:** `835,665` assistant turns (`2,620,884,939` tokens, `3` errors across 10 shards).
  - **Unique loop instances:** `28,807` (`20,362` real runaways + `8,445` benign repeats; `1,045` exact duplicates dropped), plus **`518` clean non-loop SFT2 controls** stratified across all 23 December-policy benchmarks (`sft2_unmodified_clean_ctrl.jsonl.gz`).
  - **Splits:**
    - `sft2_unmodified_real.jsonl.gz`: **`12,363`** (`<=64`: `2,272`, `65-2048`: `8,230`, `>2048`: `1,801`, `char_only`: `60`; `12,359/12,363` = `99.97%` with `>=256` pre-onset tokens)
    - `sft2_unmodified_benign.jsonl.gz`: **`744`** (`100%` with `>=256` pre-onset tokens)
    - `sft2_unmodified_clean_ctrl.jsonl.gz`: **`518`** across all 23 December-policy families (`ds-1000`, `facts-grounding`, `frontierscience-olympiad/research`, `genomeqa`, `gpqa-diamond`, `ifbench`, `imo-answerbench/proofbench`, `livecodebench`, `longbench-v2`, `mrcr`, `multichallenge`, `pdbthink`, `simpleqa`, `supergpqa-2500`, `swebench-multilingual/science`, `tb2`, `arc-agi-2`)
    - `sft2_edited_real.jsonl.gz`: **`1,820`** (`<=64`: `779`, `65-2048`: `628`, `>2048`: `401`, `char_only`: `12`)
    - `sft2_edited_benign.jsonl.gz`: **`559`**
    - `auxiliary_real.jsonl.gz`: **`6,179`** (`<=64`: `1,671`, `65-2048`: `3,331`, `>2048`: `162`, `char_only`: `1,015`; `5,147` with native onset logprobs)
    - `auxiliary_benign.jsonl.gz`: **`7,142`** (`6,055` with native onset logprobs)
  - **Detector hits / Mtok (real / total):** `skyrl_suffix_8` `2.81 / 2.81` (`0` benign FP), `skyrl_suffix_4` `2.85 / 2.85` (`1` benign), `exact_198` `7.35 / 7.93`, `jais_4copy_char` `3.95 / 7.10`.
  - **Real-runaway 3-detector agreement (`n=20,362`):** `exact` only `9,091` (`44.6%`), `skyrl+exact+jais` `6,437` (`31.6%`), `exact+jais` `2,806` (`13.8%`), `jais` only `1,092` (`5.4%`), `skyrl+exact` `920` (`4.5%`), `skyrl+jais` `13`, `skyrl` only `3`.
- **Private Hugging Face backup (`/benfeuer/loopcollect-hf-backup-v2`, `cw-us-east-08a`, `BATCH`, `--secret-ref secret/tasks/users/me/hf-write`, succeeded in 6.3s):**
  - **Repo:** `https://huggingface.co/datasets/open-athena/mochi-loop-corpus-v1` (`private=True`, tag **`v2`**, commit `d6a57d9374b3e0bd6074f8ed46ae23e68a13c901`; `v1` preserved at tag `v1`).
  - **Verification:** `private=True`, `9/9` corpus files + updated `README.md` dataset card uploaded, total bytes exact match (`369,354,280 / 369,354,280`), `manifest.json` SHA-256 exact match (`939e8cb4d455798f13f5f4868eae22c07db01a42cb8afbe046b55cb45def0e67`).
- **Next (`v3`):** Six `02a` auxiliary eval shards (`v2_aux_02a_s0..s5`: Big Mochi RL-200/150/105, `launch27`/`launch28`, `#105`/`#115` 23-family audit, `Micro210`, `SFT1`) are running cleanly in-region on `cw-us-east-02a` and will fold into `loop-corpus/v3/` (plus a fresh `r13` check) once finished.

### 2026-12-29 - Complete corpus `loop-corpus/v3` (100% inventory) and private HF backup (`tag: v3`)

- **Full auxiliary `02a` harvest + fresh `r13` check:**
  - All 9 streaming `64GB` `spawn`-pool shards on `cw-us-east-02a` (`v2_aux_02a_s0-r2`, `s1a`, `s1b`, `s2-r2`, `s3a`, `s3b`, `s4-r2`, `s5a`, `s5b`) succeeded cleanly with zero OOMs, covering 100% of the `2,956` `02a` auxiliary eval directories (`Big Mochi RL-200/150/105`, `launch27`, `launch28`, `#105`/`#115` 23-family loop audit, `Micro210`, `SFT1 step-400407`). Cancelled the superseded stalled non-streaming `s5` job (`/benfeuer/loopcollect-v2-aux-02a-s5`).
  - Targeted `r13` refresh (`/benfeuer/loopcollect-v3-r13`, `cw-us-east-02a`, `BATCH`, succeeded in 3.8s) confirmed `mochi-sft2-rl-r13-653dbf82e15-in-fa7075ae` still had `0` sealed rollouts at `17:01Z`.
- **Merge (`/benfeuer/loopcollect-merge-v3`, `cw-us-east-08a`, `BATCH`, succeeded in 9m37s, 20 shards merged):**
  - **S3 root:** `s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/loop-corpus/v3/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fexperiments%2Fmochi-loop-v2%2Floop-corpus%2Fv3))
  - **Scanned:** `1,561,713` assistant turns (`21,817,585,265` tokens across `770,107` scored trials + 132 RL stores + 12 HF datasets, `3` errors across 20 shards).
  - **Unique loop instances:** **`211,992`** (`184,511` real runaways + `27,481` benign legitimate repeats; `1,300` exact duplicates dropped), plus **`518` clean non-loop SFT2 controls** stratified across all 23 December-policy families (`2.83 GB` gzipped total).
  - **Splits:**
    - `sft2_unmodified_real.jsonl.gz`: **`12,363`** (`<=64`: `2,272`, `65-2048`: `8,230`, `>2048`: `1,801`, `char_only`: `60`; `12,359/12,363` = `99.97%` with `>=256` pre-onset tokens; `153.43 MB`)
    - `sft2_unmodified_benign.jsonl.gz`: **`744`** (`100.0%` with `>=256` pre-onset tokens; `10.06 MB`)
    - `sft2_unmodified_clean_ctrl.jsonl.gz`: **`518`** across all 23 Dec-policy families (`4.50 MB`)
    - `sft2_edited_real.jsonl.gz`: **`1,820`** (`<=64`: `779`, `65-2048`: `628`, `>2048`: `401`, `char_only`: `12`; `17.40 MB`)
    - `sft2_edited_benign.jsonl.gz`: **`559`** (`7.54 MB`)
    - `auxiliary_real.jsonl.gz`: **`170,328`** (`<=64`: `51,009`, `65-2048`: `92,646`, `>2048`: `23,924`, `char_only`: `2,749`; `99.97%` with `>=256` pre-onset tokens; `5,147` with native onset logprobs; `2,251.81 MB`)
    - `auxiliary_benign.jsonl.gz`: **`26,178`** (`6,055` with native onset logprobs; `381.08 MB`)
  - **Major checkpoints (`tier | checkpoint` → `<=64 / 65-2048 / >2048 / char_only` | `total_real` | `benign`):**
    - `sft2_unmodified | sft2-404731` (BF16): `1,157 / 4,415 / 1,020 / 36` | **`6,628`** | `476`
    - `sft2_unmodified | sft2-404731-mxfp8`: `1,111 / 3,794 / 780 / 14` | **`5,699`** | `267`
    - `sft2_edited | arm{a,b,c,d,D,e,f,f1,f2,g}` (10 arms): `779 / 628 / 401 / 12` | **`1,820`** | `559`
    - `auxiliary | mochi-rl-105-115`: `16,117 / 33,108 / 9,584 / 477` | **`59,286`** | `3,983`
    - `auxiliary | sft1-400407`: `10,815 / 24,251 / 5,841 / 653` | **`41,560`** | `6,898`
    - `auxiliary | launch27`: `6,545 / 13,106 / 2,841 / 120` | **`22,612`** | `1,188`
    - `auxiliary | launch28`: `4,966 / 9,274 / 2,130 / 107` | **`16,477`** | `761`
    - `auxiliary | big-mochi-rl105`: `3,832 / 4,840 / 1,738 / 156` | **`10,566`** | `1,581`
    - `auxiliary | big-mochi-rl200`: `3,662 / 1,812 / 702 / 119` | **`6,295`** | `2,505`
    - `auxiliary | big-mochi-rl150`: `2,848 / 1,767 / 715 / 67` | **`5,397`** | `1,285`
    - `auxiliary | sft2-rl-{r9,r12,other}` (steps 1–5, native logprobs): `376 / 1,455 / 40 / 349` | **`2,220`** | `1,471`
    - `auxiliary | mochi-micro210`: `14 / 37 / 0 / 20` | **`71`** | `42`
  - **Detector hits / Mtok across `21.82B` tokens (real / total):**
    - `skyrl_suffix_8`: `86,902` real / `4` benign → **`3.98 / 3.98`** (`99.995%` precision vs benign)
    - `skyrl_suffix_4`: `87,335` real / `18` benign → **`4.00 / 4.00`**
    - `exact_198`: `181,566` real / `6,241` benign → **`8.32 / 8.61`**
    - `jais_4copy_char`: `99,070` real / `27,253` benign → **`4.54 / 5.79`**
  - **Real-runaway 3-detector agreement (`n=184,511`):** `skyrl+exact+jais` `81,881` (`44.4%`), `exact` only `80,468` (`43.6%`), `exact+jais` `14,268` (`7.7%`), `skyrl+exact` `4,949` (`2.7%`), `jais` only `2,858` (`1.5%`), `skyrl+jais` `63`, `skyrl4_only` `15`, `skyrl` only `9`.
- **Private Hugging Face backup (`/benfeuer/loopcollect-hf-backup-v3`, `cw-us-east-08a`, `BATCH`, `--secret-ref secret/tasks/users/me/hf-write`, succeeded in 1m31s / 51.9s script time):**
  - **Repo:** `https://huggingface.co/datasets/open-athena/mochi-loop-corpus-v1` (`private=True`, tag **`v3`**, commit `5cdff6a9417455b5757467b75764274faa90326b`; `v1` and `v2` preserved at tags `v1`, `v2`).
  - **Verification:** `private=True`, `9/9` corpus files + updated `README.md` dataset card uploaded, total bytes exact match (`2,825,949,934 / 2,825,949,934`), `manifest.json` SHA-256 exact match (`2b9c095566eb2b6820a98ad403313696e668a1be325d51f4c1eb4c77d7a90bfc`).


