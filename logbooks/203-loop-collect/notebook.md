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
