---
title: "Does decisive-token loss on agent traces predict agentic eval scores?"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/193"
related_issues:
  - "https://github.com/marin-community/marin/issues/5401"
  - "https://github.com/marin-community/marin/issues/4389"
  - "https://github.com/marin-community/marin-logbooks/issues/121"
  - "https://github.com/marin-community/marin-logbooks/issues/155"
research_branch: "codex/193-agentic-macro-bpb"
marin_base_revision: "39d199dee5c95ce1a1ca558f998199ce68385d6c"
archive_template_revision: "23ecd7f3cd45df92a30a56446cfbdc0d654d3467"
status: completed
---

# Does decisive-token loss on agent traces predict agentic eval scores?

## Question and decision criteria

- Goal and why it matters: Paloma macro BPB is Marin's broad pretraining signal, but post-training text is mostly
  multi-turn agent traces, tool calls, code edits and long reasoning. Build a Paloma-style, equal-weight macro metric
  over six agentic domains and test whether it ranks Snowball and Mochi checkpoints the way the December eval policy
  (`marin-2026-12-10`) agentic scores do.
- Baseline and alternatives: (a) whole-trace BPB on assistant tokens, conditioned on real observations, is the
  baseline (the marin#5401 metric family). Alternatives: (b) BPB on decisive tokens only (actions, tool calls, final
  answers); (c) action-choice loss, `-log2 softmax(ll)[gold]` over the reference action and 3 to 7 plausible wrong
  actions, as in Data Belay's choice loss; (d) the failure-minus-success loss gap of marin#4389.
- Evidence needed to choose: a variant whose cross-recipe Spearman interval (bootstrap over checkpoints) sits clearly
  above the whole-trace baseline and above about 0.6. A clear negative result also ends the program.
- Constraints and unresolved questions: no new agentic evals; score only checkpoints with complete December records;
  run in-region with the checkpoints at INTERACTIVE priority; trace sets stay private; few checkpoints (on the order
  of ten) make rank intervals wide.

## Baseline

- Date: 2026-12-28
- Prior evidence: marin#5401 (success-trace BPB SNR about 5 at 300M; on its CoderForge SWE-Rebench slice, success and failure BPB were nearly equal at 0.778 vs 0.768);
  [marin#4389#issuecomment-4209804794](https://github.com/marin-community/marin/issues/4389#issuecomment-4209804794) (all-trajectory loss and the failure-minus-success loss gap reached rank correlation of at most ~0.3 across 25 Qwen3-8B fine-tunes evaluated on SWE-bench Verified; success-only loss was not tested there, and the main issue's earlier analysis covered MATH rather than Terminal-Bench); marin-logbooks#121
  (held-out SFT loss tracks Micro210 within SFT sweeps, not across training stages; its vLLM prompt-logprob scorer
  reproduced the trainer's loss within 0.001).

## Entries

### 2026-12-28 13:30 UTC - Start

- Question or hypothesis and reason for trying it: see the question above. Plan in marin-logbooks#193.
- Published source revision: `39d199dee5c95ce1a1ca558f998199ce68385d6c` (Marin `main`).
- Command or material configuration: none yet. Surveys of the #155 rollouts, the SFT held-out splits, the December
  records and the candidate checkpoints are running.
- Decision and next action: choose the reference policy and domain sources, then build the trace sets.

### 2026-12-28 14:10 UTC - Six-domain trace sets and action-choice benchmark built

- Question or hypothesis and reason for trying it: build six equal-weight agentic domains (300–1,000 traces each) from
  a single fixed reference policy that strictly post-dates all Snowball and Mochi training, with both pass and fail
  traces per domain for the failure-minus-success gap (Variant D) and plausible wrong actions for action-choice loss
  (Variant C).
- Published source revision: `b3298153c6d` (`build_dataset.py`), `25aa3fea2ee` (`score_checkpoint.py`, `analyze_results.py`).
- Command or material configuration: Iris CPU job `/<user>/amb193-build-dataset-v1` on `cw-rno2a` (8 CPU, 64 GB RAM,
  INTERACTIVE, 619.6s). Reference policy: `unsloth/Muse-Spark-Open-816B-A42B-NVFP4` (`#155` Hublot rollouts under
  `s3://marin-rno2a/marin/users/<user>/seedtasks/rollouts-20261222-agentic-v2/rollouts/`). Rendered with
  `MARIN_CHAT_TEMPLATE` and tokenized with `marin-community/marin-tokenizer-tools@3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09`
  (byte-identical across all Snowball and Mochi checkpoints). Decontaminated against Marin's official 45-eval
  `marin-2026-12-10` 13-gram index (`s3://marin-us-east-02a/marin/analysis/contam_report/sft_1005_update_2026_12_08/index.npz`,
  digest `47845b3fa42b12fbf25b41a565bd1af2`, 72,573 eval records including all 6 December agentic benchmarks).
- External inputs and artifact references:
  - Private dataset (`cw-rno2a`): `s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v1/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2F%3Cuser%3E%2Fagentic-macro-bpb%2Fv1%2Fmanifest.json))
  - Private mirror (`cw-us-east-08a` for in-region Mochi scoring): `s3://marin-us-east-08a/marin/users/<user>/agentic-macro-bpb/v1/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2F%3Cuser%3E%2Fagentic-macro-bpb%2Fv1%2Fmanifest.json))
  - Committed manifest (hashes and counts only): `data/dataset_manifest.json`
- Result: **2,400 traces** (400/domain, 53.63M full tokens / 44.88M no-think tokens) and **1,174 action-choice questions**
  (1 gold + 5 plausible wrong actions: up to 3 from other turns of the same trajectory + hard-negative Jaccard domain
  actions from the same policy, zero thinking leakage).

| Domain | Source (`#155` Muse Spark) | Traces (Pass / Fail) | Choice Qs (same-trace distractor share) | Contam dropped | Tokens (Full / No-think) | p50 / p90 tok |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `swe_repair` | `SWE-Rebench v2.1` | 400 (250 / 150) | 200 (60%) | 0 | 19.67M / 17.25M | 48.6k / 83.3k |
| `terminal` | `FACET-Terminal-Tasks-6k` | 400 (174 / 226) | 174 (60%) | 0 | 12.38M / 9.96M | 28.3k / 51.0k |
| `browsing_search` | `Open-DeepResearch` + `DeepResearch-9K` | 400 (250 / 150) | 200 (55%) | 3 (`boolq`) | 11.79M / 11.79M | 26.3k / 55.5k |
| `tool_schemas` | `TaskTrove:laion__toolscale-v4` | 400 (250 / 150) | 200 (60%) | 0 | 1.12M / 1.12M | 2.0k / 4.0k |
| `math_code` | `math_tir` | 400 (250 / 150) | 200 (34%) | 6 (`1 imobench-answerbench`, `5 olympiadbench`) | 6.69M / 3.22M | 11.0k / 42.6k |
| `long_context_retrieval` | `nemotron-gym-instruction-following-citation-v2` (prompt >= 4k chars) | 400 (250 / 150) | 200 (35%) | 0 | 1.97M / 1.54M | 4.0k / 6.7k |

- Interpretation and limitations: all 6 trace sets consist of newly generated reference-policy trajectories
  (rollouts generated >= 2026-12-22, after all Snowball and Mochi checkpoints were trained) and are 13-gram
  decontaminated against Marin's 45-eval December benchmark index; underlying public prompt pools (e.g., SWE-Rebench,
  `math_tir`) were not scanned against private SFT training corpora. Two domains (`browsing_search`, `tool_schemas`) did not store separate reasoning
  text in `#155`, so Variant B2 (obs-only decisive BPB) differs from Variant B1 (in-trace decisive BPB) on the 4 domains
  with thinking (`swe_repair`, `terminal`, `math_code`, `long_context_retrieval`) and directly tests whether copying from
  reference thinking confounds decisive-token BPB.
- Decision and next action: score all 5 full-23 Snowball checkpoints (`09-21 SFT`, `10-05 SFT`, `v0.1`, `Arm A`, `v0.2`),
  the 8 kept Snowball v0.2 merge variants (`m1-b`, `m1-c`, `m1-d`, `m1-ties`, `lean-100`, `lean-adaptive-100`,
  `lean-adaptive-08`, `lean-routed`), all 7 full-23 Mochi checkpoints (`SFT-400407`, `#105 control`, `#105 treatment`,
  `#115 treatment`, `Launch27`, `Launch28`, `SFT2-404731`), plus a repeat-serve determinism control on `snowball-v0.2`,
  in-region at INTERACTIVE priority.

### 2026-12-28 15:10 UTC - Complete 20-checkpoint scoring and statistical analysis

- Question or hypothesis and reason for trying it: test whether decisive-token BPB (B1 in-trace, B2 obs-only no-think),
  contrastive action-choice loss/accuracy over 1 gold + 5 plausible wrong actions (C), or the failure-minus-success gap
  (D) predicts `marin-2026-12-10` December-policy agentic scores across and within Snowball and Mochi recipes better
  than whole-trace assistant BPB (A).
- Published source revision: `5565e691513` (`score_checkpoint.py`, `december_scores.json`), plus enriched
  `analyze_results.py` and `data/analysis_report.json` in this commit.
- Command or material configuration:
  - 14 Snowball scoring jobs on `cw-rno2a` (4x H100, TP1/DP4 EP4, vLLM compilation & CUDA graphs enabled, INTERACTIVE
    priority): `/<user>/amb193-score-snowball-{0921-sft,1005-sft,v01,arm-a,v02,m1-b,m1-c,m1-d,m1-ties,lean-100,lean-adaptive-100,lean-adaptive-08,lean-routed,v02-repeat}-v1` — all 14 SUCCEEDED, 0 dropped traces or choices (138.6M tokens/checkpoint: 85.3M trace + 53.3M choice).
  - 7 Mochi scoring jobs on `cw-us-east-08a` (4x 4xGB200 = 16 GB200s, TP1/DP16 EP16, vLLM compilation & CUDA graphs
    enabled, INTERACTIVE priority): `/<user>/amb193-score-mochi-{sft-400407,105-control,105-treatment,115-treatment,launch27,launch28,sft2-404731}-v1` — all 7 SUCCEEDED, 0 dropped traces or choices.
  - Statistical analysis job on `cw-rno2a`: `/<user>/amb193-analyze-v3` (CPU, INTERACTIVE, 10,000 checkpoint-bootstrap
    resamples, 500 stratified item-bootstrap resamples per checkpoint, leave-one-domain-out sensitivity).
- External inputs and artifact references:
  - Snowball scores (`cw-rno2a`): `s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v1/scores/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2F%3Cuser%3E%2Fagentic-macro-bpb%2Fv1%2Fscores%2F))
  - Mochi scores (`cw-us-east-08a`): `s3://marin-us-east-08a/marin/users/<user>/agentic-macro-bpb/v1/scores/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2F%3Cuser%3E%2Fagentic-macro-bpb%2Fv1%2Fscores%2F))
  - Full analysis report: `s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v1/analysis_report.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2F%3Cuser%3E%2Fagentic-macro-bpb%2Fv1%2Fanalysis_report.json)) and committed compact copy `data/analysis_report.json`.

#### Per-checkpoint summary (all 20 scored checkpoints)

| Checkpoint | Family | Stage | Ag6 | TB2 | SWE-ml | All23 | Whole BPB (A) | Dec B1 | Dec B2 | C-bitsN | C-acc | C-accN | D-whole | D-tm |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `snowball-0921-sft` | snowball | sft | 7.0 | 5.6 | 3.0 | — | 0.3260 | 0.1992 | 0.2139 | 2.4723 | 21.99% | 34.66% | -0.0131 | +0.0142 |
| `snowball-1005-sft` | snowball | sft | 14.7 | 10.9 | 15.0 | 29.6 | 0.3245 | 0.1985 | 0.2109 | 2.4696 | 21.59% | 36.13% | -0.0129 | +0.0154 |
| `snowball-v0.1` | snowball | rl_merge | 17.5 | 10.9 | 19.0 | 30.5 | 0.4266 | 0.2526 | 0.2562 | 2.4560 | 22.15% | 36.30% | -0.0087 | +0.0067 |
| `snowball-arm-a` | snowball | sft | 21.9 | 18.0 | 16.0 | 26.8 | 0.3412 | 0.2104 | 0.2295 | 2.4510 | 24.02% | 37.67% | -0.0132 | +0.0246 |
| `snowball-v0.2` | snowball | rl | 23.0 | 14.3 | 33.0 | 34.9 | 0.3532 | 0.2148 | 0.2330 | 2.4490 | 24.66% | 39.53% | -0.0124 | +0.0248 |
| `snowball-m1-b` | snowball | merge | — | — | 29.0 | — | 0.3332 | 0.2018 | 0.2204 | 2.4517 | 25.32% | 39.64% | -0.0129 | +0.0200 |
| `snowball-m1-c` | snowball | merge | — | — | 33.0 | — | 0.3381 | 0.2041 | 0.2227 | 2.4507 | 25.83% | 40.21% | -0.0127 | +0.0210 |
| `snowball-m1-d` | snowball | merge | — | — | 38.0 | — | 0.3306 | 0.2012 | 0.2198 | 2.4523 | 23.79% | 39.28% | -0.0124 | +0.0192 |
| `snowball-m1-ties` | snowball | merge | — | — | 34.0 | — | 0.3493 | 0.2123 | 0.2309 | 2.4495 | 24.26% | 38.68% | -0.0126 | +0.0235 |
| `snowball-lean-100` | snowball | merge | — | — | 28.0 | — | 0.4028 | 0.2462 | 0.2613 | 2.4393 | 23.13% | 38.44% | -0.0126 | +0.0250 |
| `snowball-lean-adaptive-100` | snowball | merge | — | — | 39.0 | — | 0.3605 | 0.2201 | 0.2362 | 2.4463 | 24.08% | 38.36% | -0.0124 | +0.0246 |
| `snowball-lean-adaptive-08` | snowball | merge | — | — | 27.0 | — | 0.3741 | 0.2320 | 0.2460 | 2.4450 | 22.91% | 36.84% | -0.0131 | +0.0233 |
| `snowball-lean-routed` | snowball | merge | — | — | 31.0 | — | 0.3574 | 0.2167 | 0.2340 | 2.4479 | 24.64% | 38.86% | -0.0124 | +0.0245 |
| `mochi-sft-400407` | mochi | sft | 28.2 | 22.5 | 23.0 | 37.0 | 0.2720 | 0.1547 | 0.1664 | 2.4696 | 25.45% | 38.64% | -0.0093 | +0.0128 |
| `mochi-105-control` | mochi | rl | 31.6 | 25.2 | 31.0 | 39.7 | 0.2733 | 0.1565 | 0.1673 | 2.4690 | 25.46% | 38.25% | -0.0090 | +0.0125 |
| `mochi-105-treatment` | mochi | rl | 29.5 | 24.2 | 26.0 | 38.6 | 0.2730 | 0.1560 | 0.1670 | 2.4693 | 25.79% | 38.13% | -0.0091 | +0.0125 |
| `mochi-115-treatment` | mochi | rl | 30.8 | 23.0 | 31.0 | 38.9 | 0.2731 | 0.1562 | 0.1671 | 2.4689 | 25.87% | 38.82% | -0.0090 | +0.0125 |
| `mochi-launch27` | mochi | rl | 33.6 | 22.5 | 38.0 | 40.2 | 0.2732 | 0.1562 | 0.1673 | 2.4692 | 25.54% | 38.68% | -0.0091 | +0.0124 |
| `mochi-launch28` | mochi | rl | 29.7 | 24.3 | 22.0 | 38.2 | 0.2722 | 0.1549 | 0.1665 | 2.4696 | 25.11% | 38.59% | -0.0092 | +0.0128 |
| `mochi-sft2-404731` | mochi | sft | 38.0 | 27.7 | 43.0 | 42.4 | 0.3038 | 0.1661 | 0.1812 | 2.4511 | 26.94% | 40.34% | -0.0099 | +0.0085 |

#### Cross-recipe and within-recipe rank correlations (sign-aligned Spearman `rho` [95% bootstrap CI])

All correlations are sign-aligned so positive `rho` means better metric predicts higher December eval score (`-BPB`, `-bits`, `+acc`, `+gap`). `p_beats_A` is the fraction of 10,000 paired checkpoint bootstrap resamples where the variant beats Variant A (`whole_assistant_bpb`).

| Variant | All full-23 Ag6 (n=12) | Delta vs A (`p_beats_A`) | All full-23 SWE-ml (n=12) | All full-23 TB2 (n=12) | Snowball full-23 Ag6 (n=5) | Mochi full-23 Ag6 (n=7) | Mochi RL Ag6 (n=5) | Snowball all SWE+DS (n=13) | Snowball merges SWE+DS (n=9) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **A: Whole-trace BPB** | `+0.510 [-0.121, 0.699]` | baseline | `+0.231 [-0.480, 0.614]` | `+0.604 [-0.011, 0.841]` | `-0.600 [-1.000, 1.000]` | **`-0.929 [-1.000, -0.412]`** | `-0.800 [-1.000, -0.111]` | `+0.025 [-0.577, 0.797]` | `+0.711 [-0.071, 1.000]` |
| **B1: Decisive BPB (in-trace)** | `+0.524 [-0.100, 0.714]` | `+0.014` (`0.414`) | `+0.249 [-0.462, 0.630]` | `+0.593 [-0.028, 0.822]` | `-0.600 [-1.000, 1.000]` | `-0.857 [-1.000, -0.373]` | `-0.600 [-1.000, 1.000]` | `+0.025 [-0.577, 0.797]` | `+0.711 [-0.071, 1.000]` |
| **B2: Decisive BPB (obs-only)** | `+0.510 [-0.121, 0.699]` | `+0.000` (`0.000`) | `+0.231 [-0.480, 0.614]` | `+0.604 [-0.011, 0.841]` | `-0.600 [-1.000, 1.000]` | `-0.929 [-1.000, -0.412]` | `-0.800 [-1.000, -0.111]` | `+0.030 [-0.574, 0.817]` | `+0.711 [-0.071, 1.000]` |
| Diag: Tool-call BPB | `+0.503 [-0.121, 0.690]` | `-0.007` (`0.000`) | `+0.224 [-0.482, 0.586]` | `+0.593 [-0.014, 0.828]` | `-0.700 [-1.000, 0.667]` | `-0.929 [-1.000, -0.412]` | `-0.800 [-1.000, -0.111]` | `+0.107 [-0.562, 0.800]` | `+0.711 [-0.071, 1.000]` |
| Diag: Final-answer BPB | `+0.517 [-0.100, 0.708]` | `+0.007` (`0.344`) | `+0.242 [-0.462, 0.604]` | `+0.583 [-0.029, 0.816]` | `-0.700 [-1.000, 0.667]` | `-0.857 [-1.000, -0.373]` | `-0.600 [-1.000, 1.000]` | `-0.019 [-0.655, 0.737]` | `+0.594 [-0.211, 0.982]` |
| **C-acc: Action-choice acc (unnorm)** | **`+0.902 [0.565, 1.000]`** | **`+0.392` (`0.996`)** | **`+0.823 [0.385, 0.987]`** | **`+0.835 [0.409, 0.977]`** | **`+0.900 [0.111, 1.000]`** | `+0.536 [-0.400, 1.000]` (`p=0.986`) | `-0.100 [-1.000, 1.000]` | **`+0.748 [0.243, 0.966]`** | `+0.418 [-0.576, 0.983]` |
| **C-accN: Action-choice acc (byte-norm)** | **`+0.769 [0.226, 0.993]`** | `+0.259` (`0.892`) | **`+0.904 [0.642, 0.998]`** | `+0.604 [-0.076, 0.951]` | **`+1.000 [1.000, 1.000]`** | `+0.571 [-0.412, 1.000]` (`p=0.994`) | `+0.500 [-1.000, 1.000]` | **`+0.817 [0.444, 0.967]`** | `+0.561 [-0.229, 0.949]` |
| **C-bitsN: Action-choice loss (byte-norm)** | `+0.238 [-0.486, 0.821]` | `-0.273` (`0.288`) | `+0.501 [-0.208, 0.951]` | `+0.126 [-0.634, 0.750]` | **`+1.000 [1.000, 1.000]`** | **`+0.750 [-0.087, 1.000]`** (`p=0.993`) | `+0.500 [-1.000, 1.000]` | `+0.195 [-0.598, 0.795]` | `-0.711 [-1.000, 0.071]` |
| C-raw: Action-choice loss (unnorm bits) | `+0.524 [-0.126, 0.736]` | `+0.014` (`0.541`) | `+0.273 [-0.463, 0.616]` | `+0.621 [0.039, 0.838]` | `-0.500 [-1.000, 1.000]` | `-0.893 [-1.000, -0.412]` | `-0.700 [-1.000, 0.875]` | `+0.234 [-0.383, 0.859]` | `+0.711 [-0.071, 1.000]` |
| **D-whole: Fail-Success BPB gap (byte-wtd)** | `+0.441 [-0.295, 0.921]` | `-0.070` (`0.489`) | `+0.368 [-0.411, 0.801]` | `+0.375 [-0.343, 0.878]` | `+0.200 [-1.000, 1.000]` | `-0.071 [-0.961, 0.887]` | `+0.100 [-1.000, 1.000]` | `+0.514 [-0.061, 0.850]` | `+0.510 [-0.357, 0.947]` |
| **D-dec: Fail-Success decisive gap (byte-wtd)** | `+0.580 [-0.070, 0.885]` | `+0.070` (`0.720`) | `+0.322 [-0.319, 0.750]` | `+0.740 [0.306, 0.961]` | `-0.600 [-1.000, 1.000]` | `-0.393 [-1.000, 0.889]` | `-0.300 [-1.000, 1.000]` | `+0.017 [-0.587, 0.801]` | `+0.686 [-0.107, 1.000]` |
| D-tm: Fail-Success whole gap (trace-mean) | `-0.618 [-1.000, 0.042]` | `-1.128` (`0.009`) | `-0.438 [-0.971, 0.262]` | `-0.428 [-0.888, 0.257]` | `+0.700 [-0.875, 1.000]` | `-0.929 [-1.000, -0.412]` | `-0.800 [-1.000, -0.111]` | `+0.270 [-0.443, 0.754]` | `-0.343 [-0.947, 0.579]` |

Additional `all_full23` (n=12) targets for `action_choice_acc` / `action_choice_acc_norm` vs `whole_assistant_bpb`:
- `all_23_mean`: `C-acc` `+0.891 [0.589, 1.000]` (`p_beats_A = 0.992`), `C-accN` `+0.654`, `A` `+0.427`
- `swebench-pro-hard`: `C-acc` `+0.895 [0.545, 0.988]` (`p = 0.988`), `C-accN` `+0.699`, `A` `+0.590`
- `ot-tblite`: `C-acc` `+0.860 [0.513, 0.993]` (`p = 0.939`), `C-accN` `+0.706`, `A` `+0.608`
- `swebench-science`: `C-accN` `+0.754 [0.215, 0.979]` (`p = 0.9998`), `C-acc` `+0.618` (`p = 0.999`), `A` `-0.095`
- `ds-1000`: `C-acc` `+0.675`, `C-accN` `+0.517`, `A` `+0.689`

#### SNR, repeat-serve determinism, and per-domain diagnostics

| Metric | SNR (`all_full23`) | SNR (`snowball_full23`) | SNR (`mochi_full23`) | SNR (`snowball_merges`) | Repeat-serve `abs(diff)` (`snowball-v0.2`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `whole_assistant_bpb` (A) | 15.46 | 11.66 | 4.38 | 6.28 | 0.000001 |
| `decisive_bpb` (B1) | 11.67 | 6.71 | 1.65 | 4.49 | 0.000024 |
| `decisive_nothink_bpb` (B2) | 11.45 | 5.40 | 2.19 | 3.92 | 0.000037 |
| `action_choice_bits_norm` (C-bitsN) | 2.27 | 2.51 | 1.83 | 0.91 | 0.000169 |
| `action_choice_acc` (C-acc) | 1.42 | 1.15 | 0.47 | 0.77 | 0.000125 (16/1,174 flips) |
| `action_choice_acc_norm` (C-accN) | 1.15 | 1.34 | 0.53 | 0.72 | 0.011667 (28/1,174 flips) |
| `fail_minus_success_whole_bpb` (D) | 0.33 | 0.29 | 0.06 | 0.04 | 0.000007 |

Per-domain & leave-one-domain-out findings:
- **Raw BPB (`A`, `B1`, `B2`) fails in every single domain within both families**: all 6 domains have `-0.50` to `-0.70`
  within Snowball and `-0.64` to `-0.96` within Mochi. The `+0.51` combined correlation is pure Simpson's paradox across
  the Snowball (67B total / 2B active) vs Mochi (535B total / 23B active) scale jump.
- **`tool_schemas` (`laion__toolscale-v4`) is an anti-correlated outlier for Variant C** (`all_full23` Ag6 `-0.788` on
  `C-acc`, `-0.759` on `C-accN`; Snowball mean `38.6%` > Mochi `27.9%`), plausibly reflecting heavier synthetic
  tool-schema exposure in early Snowball SFT (hypothesis; training-mix attribution was not directly measured). Dropping `tool_schemas` lifts `C-acc` to **`+0.951 [0.758, 1.000]`** (Mochi
  `+0.786 [0.059, 1.000]`) and `C-accN` to **`+0.846 [0.414, 1.000]`**.
- **Domain robustness**: `C-accN` is stable across every leave-one-domain-out drop (`+0.704` to `+0.846`, with
  `swe_repair` alone reaching `+0.925` on Ag6 and `+0.949` on OT-TBLite). By contrast, unnormalized `C-acc` drops from
  `+0.902` to `+0.508` if `long_context_retrieval` is omitted because `long_context_retrieval` supplies a large family
  offset (`6.5%` Snowball vs `19.1%` Mochi).
- **Why `C-bitsN` works within each family (`+1.000` Snowball, `+0.750` Mochi) but fails pooled (`+0.238`)**: dividing
  log-likelihood by bytes shrinks logits ~300x to `~0.2 nats/byte`, so `softmax(ll/bytes)` at temperature 1 is nearly
  uniform (`2.45–2.47` vs `log2(6)=2.585`) and its margin scales with the model's baseline BPB (`0.35` Snowball vs
  `0.27` Mochi), inverting the cross-family offset.
- **Repeat-serve determinism**: continuous BPB (`1e-6`–`4e-5`) and `C-bitsN` (`1.7e-4`) are rock-solid across independent
  vLLM EP4 servers. Discrete top-1 `C-accN` flipped 28/1,174 near-tie questions (`11` in `tool_schemas`, `8` in
  `swe_repair`, `6` in `math_code`) under EP4 BF16 numeric noise, shifting the macro mean by `0.0117` (on `C-acc`, 16
  flips nearly cancelled to `0.000125`).

#### Cost per checkpoint (all 4 variants combined, single vLLM server)

| Family | Hardware | Startup | Trace scoring (A/B/D, 85.3M tok) | Choice scoring (C, 53.3M tok) | Total wall time | Total GPU-hours | Choice-only scoring GPU-hours |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Snowball (n=13) | 4x H100 (EP4) | 277.3s (4.6m) | 549.4s (9.2m) | 432.7s (7.2m) | 1,259.7s (21.0m) | **1.40 H100-hr** | 0.48 H100-hr (+0.31 startup) |
| Mochi (n=7) | 16x GB200 (EP16) | 437.5s (7.3m) | 1,230.4s (20.5m) | 861.7s (14.4m) | 2,529.6s (42.2m) | **11.24 GB200-hr** | 3.83 GB200-hr (+1.94 startup) |

- Decision and next action: conclude the #193 research program with a clear verdict and archive all code, manifests, and
  results on `codex/193-agentic-macro-bpb`. Do not promote v1 into Marin core until a v2 action-choice suite addresses
  SNR, scale-invariant continuous scoring, and the synthetic `tool_schemas` domain.

### 2026-12-28 17:55 UTC - Phase 2 Step 1: Variant C refinement (dev/held-out split) & finalist selection

- Question or hypothesis and reason for trying it: refine Variant C (contrastive action choice) along pool size
  (`K = 2, 4, 6, 10, 16`), distractor construction (near-miss perturbed-arg, same-trace wrong-step, hard domain, easy
  domain, mixed), action/turn position (`early` vs `mid` vs `late`, decisive vs all steps), domain selection (6 vs 5
  real-env domains), context length (`<=16k` vs `<=4k` truncated), and scale-invariant scoring rules (`acc`, `acc_norm`,
  `zbits_norm`, `temp_bits_norm`, `winrate_norm`, `mrr_norm`, `zmargin_norm`). Split traces strictly 50/50 by
  `pool_task_key` (fixed seed `20261228`) into `dev` and `held_out` BEFORE comparing variants; select at most 2
  finalists on `dev` and report all variants on `held_out`.
- Published source revision: `625ee74ba43` (`build_phase2_choices.py`, `score_phase2_choices.py`), plus updated
  `analyze_phase2_variants.py`, `data/phase2_choice_manifest.json`, `data/phase2_step1_report.json`,
  `data/phase2_finalists.json`, and `data/phase2_outside_models.json`.
- Command or material configuration:
  - Choice bank build (`/<user>/amb193-build-v2-choices`, `cw-rno2a`, 170.9s): **1,809 questions** across all 6
    domains (`300` decisive/domain = exact `150 dev + 150 held_out`, stratified across `early`/`mid`/`late` turn
    thirds, plus `9` non-decisive ablation questions and `871` paired `<=4k` truncated-context questions), `K = 16.0`
    choices/question (1 gold + 15 distractors across 4 explicit difficulty tiers), decontaminated against
    `marin-2026-12-10` (6 math_code rows dropped). Stored privately in `s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v2/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2F%3Cuser%3E%2Fagentic-macro-bpb%2Fv2%2Fmanifest.json)) and mirrored to `cw-us-east-08a` and `cw-us-east-02a`.
  - All 21 Step 1 scoring jobs (`/<user>/amb193-p2b-*`: 13 Snowball + `snowball-v0.2-repeat` on `cw-rno2a` 4×H100
    EP4; 7 Mochi on `cw-us-east-08a` 16×GB200 EP16) **SUCCEEDED** with 0 failed questions.
  - Full Step 1 analysis (`/<user>/amb193-analyze-p2-step1-v2`, `cw-rno2a` CPU): `s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v2/phase2_step1_report.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2F%3Cuser%3E%2Fagentic-macro-bpb%2Fv2%2Fphase2_step1_report.json)).

#### Variant C refinement table (`dev` selection split vs `held_out` evaluation split)

| Variant | `dev` All12 Ag6 [95% CI] | `dev` SWE12 / SB5 / MO7 / MO-RL | `held_out` All12 Ag6 [95% CI] | `held_out` SWE12 / SB5 / MO7 / MO-RL | `held_out` TB2 / SB13 | `held_out` iSNR / sSNR (`repDiff`) |
| --- | --- | --- | --- | --- | --- | --- |
| `C0_v1_k6_6dom_acc` (v1 baseline) | `+0.804 [+0.27,+0.99]` | `+0.711 / +0.900 / +0.036 / -0.200` | `+0.694 [+0.16,+0.94]` | `+0.579 / +0.100 / +0.036 / -0.700` | `+0.764 / +0.269` | `1.28 / 5.8` (`0.00333`) |
| `C1_v1_k6_6dom_accN` | `+0.488 [-0.20,+0.82]` | `+0.643 / +0.100 / -0.090 / -0.700` | `+0.825 [+0.42,+0.99]` | `+0.617 / +0.400 / +0.321 / -0.300` | `+0.922 / +0.561` | `1.04 / 7.2` (`0.00222`) |
| `C2_k6_5dom_accN` (drop `tool_schemas`) | `+0.573 [-0.17,+0.93]` | `+0.739 / +0.900 / -0.143 / -0.700` | `+0.782 [+0.23,+0.99]` | `+0.621 / +0.900 / +0.371 / -0.224` | `+0.922 / +0.673` | `1.30 / >999` (`0.00000`) |
| `C3_k16_5dom_winrate` (all turns, AUC) | `+0.816 [+0.33,+1.00]` | `+0.704 / +0.900 / +0.306 / -0.462` | `+0.818 [+0.34,+1.00]` | `+0.704 / +0.900 / +0.321 / -0.100` | `+0.888 / +0.713` | `0.86 / 24.1` (`0.00027`) |
| `C4_k16_5dom_zbits` (all turns, mixed) | `+0.413 [-0.33,+0.83]` | `+0.193 / +0.200 / -0.821 / -0.800` | `+0.580 [-0.15,+0.91]` | `+0.455 / +0.700 / -0.786 / -0.700` | `+0.751 / +0.503` | `1.19 / 16.9` (`0.00204`) |
| `C5_k16_5dom_tempbits` (per-model temp) | `+0.056 [-0.65,+0.69]` | `-0.179 / +0.100 / -0.929 / -0.800` | `+0.252 [-0.49,+0.78]` | `+0.014 / +0.100 / -0.893 / -0.700` | `+0.432 / -0.038` | `2.15 / 57.4` (`0.00265`) |
| `C6_k16_5dom_mrr` (all turns, MRR) | `+0.664 [+0.01,+0.98]` | `+0.690 / +0.900 / +0.321 / -0.200` | `+0.734 [+0.12,+1.00]` | `+0.606 / +1.000 / +0.393 / -0.100` | `+0.874 / +0.424` | `1.18 / 6.1` (`0.00242`) |
| `C7_k16_5dom_zmargin` (gold - best) | `+0.587 [-0.14,+0.91]` | `+0.392 / +0.700 / -0.750 / -0.500` | `+0.503 [-0.20,+0.85]` | `+0.280 / +0.200 / -0.893 / -0.700` | `+0.691 / +0.597` | `1.50 / 12.9` (`0.00284`) |
| `C8_k6_hard_zbits` (all turns, hard) | `+0.783 [+0.22,+0.99]` | `+0.634 / +0.900 / +0.143 / -0.900` | `+0.790 [+0.28,+1.00]` | `+0.686 / +0.900 / +0.179 / -0.100` | `+0.856 / +0.514` | `1.06 / 25.6` (`0.00200`) |
| `C9_trunc4k_k6_zbits` (`<=4k` trunc) | `+0.420 [-0.36,+0.86]` | `+0.242 / +0.500 / -0.893 / -0.900` | `+0.469 [-0.29,+0.91]` | `+0.277 / +0.700 / -0.714 / -0.700` | `+0.625 / +0.517` | `0.89 / 9.3` (`0.00269`) |
| **`C10_midlate_k6_hard_zbits` (Finalist 1)** | **`+0.818 [+0.32,+1.00]`** | **`+0.942 / +1.000 / +0.821 / +0.500`** | **`+0.944 [+0.73,+1.00]`** | **`+0.837 / +0.900 / +0.750 / +0.600`** | **`+0.846 / +0.570`** | `0.72 / 11.5` (`0.00387`) |
| `C11_midlate_k6_hard_winrate` | `+0.783 [+0.24,+0.99]` | `+0.921 / +0.900 / +0.679 / +0.100` | `+0.629 [+0.02,+0.95]` | `+0.767 / +0.900 / +0.714 / +0.300` | `+0.523 / +0.501` | `1.02 / 8.0` (`0.00206`) |
| **`C12_midlate_k16_winrate` (Finalist 2)** | **`+0.790 [+0.24,+1.00]`** | **`+0.914 / +1.000 / +0.679 / +0.100`** | **`+0.888 [+0.53,+1.00]`** | **`+0.900 / +1.000 / +0.857 / +0.700`** | **`+0.796 / +0.429`** | `0.89 / 14.1` (`0.00056`) |

Key ablation findings (consistent on both `dev` and `held_out`):
- **Turn position is the single largest lever**: opening `early` turns invert on Mochi (`-0.821` dev / `-0.929` held-out)
  because first-turn exploration style (`ls` vs `grep` vs `find`) acts like off-policy NLL, whereas `mid` turns alone
  reach `+0.867` dev / `+0.916 [+0.67, +1.00]` held-out (`MO7 +0.571 / +0.679`) and `mid+late` lifts Mochi RL to
  `+0.500–+0.600` (`C10`) and `+0.700` (`C12` held-out).
- **Hard distractors beat easy distractors**: `K=6` hard (`near_miss` + `same_trace`: `+0.783` dev / `+0.790` held-out)
  strongly outperforms `K=6` easy (`+0.112` dev / `+0.545` held-out). Adding easy outliers into `zbits` degrades `K=4`
  (`+0.818`) -> `K=16` (`+0.413`), whereas nonparametric `winrate_norm` (`C3`, `C12`) is invariant to outlier magnitudes.
- **Truncating context to `<=4k` (`C9`) hurts** (`+0.420` dev / `+0.469` held-out vs `+0.657` full `K=6` mixed),
  confirming multi-turn agent decisions rely on earlier observations beyond 4k tokens.
- **Position bias audit**: independent LL scoring shows near-zero position correlation (`Spearman = +0.1088` across
  shuffled positions `0..15`, consistent with sampling noise over `~113` questions/slot).
- **Cost**: full 1,809-question × 16-choice + trunc bank cost `2.07 H100-hr` (`31.0m`) on Snowball and `16.88 GB200-hr`
  (`63.3m`) on Mochi; scoring ONLY the `~1,000` mid+late 5-domain questions for both finalists cuts Step 2 cost by ~45%
  (and `C10` alone needs only `K=6`, ~22% of Step 1 cost = `~0.45 H100-hr` on Snowball).
- **Selected finalists (picked strictly on `dev`)**:
  1. **`C10_midlate_k6_hard_zbits`** (`full`: All12 Ag6 `+0.930 [+0.67, +1.00]`, SWE12 `+0.914`, SB5 `+1.000`, MO7 `+0.857`, MO-RL `+0.600`, `sSNR = 13.1`)
  2. **`C12_midlate_k16_winrate`** (`full`: All12 Ag6 `+0.825 [+0.34, +1.00]`, SWE12 `+0.942`, SB5 `+1.000`, MO7 `+0.857`, MO-RL `+0.600`, `sSNR = 7.2`, `held_out` All12 `+0.888`, MO-RL `+0.700`)
- Decision and next action: launch Step 2 scoring of all **34 outside open-weight models** (14 December baselines incl.
  `nvidia-nemotron-3-super-120b-a12b-bf16` + `deepseek-v4.1-flash-1017`, 13 October `#10197` baselines, and 7
  non-baseline `#155` Hublot teachers; 0 API-only exclusions; `snowball-v0.1` and `mochi-sft-400407` already scored in
  Step 1) in parallel on H100 (`cw-rno2a`/`cw-us-east-02a`/`cw-us-west-01a`, INTERACTIVE) and GB200 (`cw-us-east-08a`,
  BATCH).

### 2026-12-29 00:15 UTC - Phase 2 Step 2: Cross-policy external generalization across all 34 outside models (54 total)

- Question or hypothesis and reason for trying it: test whether the **two Variant C finalists pre-registered on the
  Marin `dev` split** generalize across completely unseen external open-weight models spanning different families,
  tokenizers, scales (20B–1T), and evaluation policies:
  1. All **14 December-policy (`marin-2026-12-10`) external models** (13 `policy.py` baselines + `nvidia-nemotron-3-super-120b-a12b-bf16` from `matrix.csv`; 13 have full `matrix.csv` scores while `deepseek-v4.1-flash-1017` served as the December judge).
  2. All **13 October-policy (`marin#10197` / `#10283`) external baselines** (`Snowball-Smartie-Step14` deduped with `snowball-v0.1`).
  3. All **7 non-baseline `#155` Hublot teachers** (`Inkling-2-Small` deduped with December; `Muse-Spark-Open-816B` scored and reported separately as the reference-policy self-score and excluded from all correlations; `t155-glm-5.3-awq-int4` completed shortly after Milestone 3 and is included in the complete 54/54 table below).
  - Zero API-only models existed in the catalog (`api_only_excluded = []`).
- **Pre-registration audit (before any outside model was scored)**:
  - Strictly two finalists were frozen on the Marin `dev` split (`data/phase2_finalists.json`, committed at
    `40076c94bd8344c947aafc51f5a5f7cba516e9da` and published in `#193` Milestone 1 `issuecomment-8159293997` at
    `2026-12-28 17:56 UTC`, before any Step 2 scoring job ran):
    1. **Finalist 1 (`C10_midlate_k6_hard_zbits`)**: `mid+late` turns, `K=6` hard distractors (`near_miss` + `same_trace`), 5 real-env domains (drop `tool_schemas`), per-question z-scored byte-normalized choice bits (`zbits_norm`, lower is better).
    2. **Finalist 2 (`C12_midlate_k16_winrate`)**: `mid+late` turns, `K=16` mixed distractors, 5 real-env domains, byte-normalized pairwise win-rate / AUC (`winrate_norm`, higher is better).
  - Both pre-registered finalists are reported side-by-side FIRST on every outside cohort below (both full 827 mid+late questions and `held_out`-only ~413 questions).
- Published source revision: `a33e87448d6` (`score_phase2_choices.py`, `analyze_phase2_outside.py`, plus `vllm_release_schema.py` / `vllm_server.py` `cuda_toolchain_version` support for `mistral-5-flash-preview`), plus canonical `data/phase2_step2_report.json` in this commit.
- Command or material configuration:
  - All 34 Step 2 scoring jobs (`/<user>/amb193-s2-*` across `cw-rno2a`, `cw-us-west-01a`, `cw-us-east-02a` on H100 INTERACTIVE and `cw-us-east-08a` on GB200 BATCH; all 34 scored **827/827 questions with 0 failures**, vLLM compilation & CUDA graphs enabled, exact evaluated HF revisions, native server `/tokenize` chat templates `used_chat_template=True` on all 34 models). Operational notes: 10 jobs originally placed on saturated `cw-us-east-02a` were rehomed to `cw-us-west-01a`, `cw-rno2a`, and `cw-us-east-08a` (`inkling-2-small` on native 4×GB200); `t155-mistral-5-flash-preview-v2` used the PR `#13659` `cuda_toolchain_version` pin; `t155-muse-spark-open-816b-v2` ran at `--concurrency 4` with extended vLLM RPC timeout after hitting `sample_tokens` RPC timeout at `--concurrency 16`; `t155-glm-5.3-awq-int4` finished on `cw-us-west-01a` (`60.69 H100-hr`, `142.1M` tokens, `827/827, 0 failed`).
  - Complete 54/54 statistical analysis job (`/<user>/amb193-analyze-p2-step2-54m`, `cw-rno2a` CPU, 10,000 model-bootstrap resamples): `s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v2/phase2_step2_report.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2F%3Cuser%3E%2Fagentic-macro-bpb%2Fv2%2Fphase2_step2_report.json)) and committed copy `data/phase2_step2_report.json`.

#### Pre-registered finalist correlations on unseen outside models (sign-aligned Spearman `rho` [95% model-bootstrap CI])

| Cohort & Target | `n` | **Finalist 1: `C10_midlate_k6_hard_zbits`** (full / `held_out`) | **Finalist 2: `C12_midlate_k16_winrate`** (full / `held_out`) |
| --- | ---: | --- | --- |
| **December external — `agent_6_mean`** | **13** | **`+0.9231 [+0.648, +1.000]`** (`ho +0.8571`) | `+0.4231 [-0.303, +0.793]` (`ho +0.4286`) |
| December external — `swebench-science` | 13 | **`+0.9256 [+0.709, +0.994]`** (`ho +0.8733`) | `+0.4380 [-0.221, +0.812]` (`ho +0.4408`) |
| December external — `all_23_mean` | 13 | **`+0.9121 [+0.630, +0.994]`** (`ho +0.8407`) | `+0.4560 [-0.242, +0.828]` (`ho +0.3791`) |
| December external — `swebench-multilingual` | 13 | **`+0.8981 [+0.598, +0.993]`** (`ho +0.8898`) | `+0.4380 [-0.242, +0.780]` (`ho +0.4298`) |
| December external — `swebench-pro-hard` | 13 | **`+0.8898 [+0.635, +0.977]`** (`ho +0.8044`) | `+0.4986 [-0.180, +0.865]` (`ho +0.5234`) |
| December external — `tb2` | 13 | **`+0.8846 [+0.539, +0.994]`** (`ho +0.8352`) | `+0.4780 [-0.181, +0.814]` (`ho +0.5000`) |
| December external — `ds-1000` | 13 | **`+0.8462 [+0.476, +0.983]`** (`ho +0.8187`) | `+0.4560 [-0.193, +0.807]` (`ho +0.4066`) |
| December external — `ot-tblite` | 13 | **`+0.8132 [+0.367, +0.983]`** (`ho +0.8516`) | `+0.5549 [-0.059, +0.867]` (`ho +0.5604`) |
| **December all (13 external + 12 Marin full-23) — `agent_6_mean`** | **25** | **`+0.7577 [+0.509, +0.899]`** (`ho +0.7777`) | `+0.6123 [+0.262, +0.844]` (`ho +0.5508`) |
| December all (ext + Marin) — `swebench-pro-hard` | 25 | **`+0.8694 [+0.699, +0.944]`** (`ho +0.8937`) | `+0.6971 [+0.370, +0.889]` (`ho +0.5997`) |
| **October external (`#10197`) — `oct_agent_8_mean`** | **13** | `+0.3516 [-0.296, +0.789]` (`ho +0.3242`) | `+0.4011 [-0.271, +0.842]` (`ho +0.4121`) |
| October external — `oct_core_4_mean` | 13 | `+0.3516 [-0.296, +0.789]` (`ho +0.3242`) | `+0.4011 [-0.271, +0.842]` (`ho +0.4121`) |
| October external — `ot-tblite-recovery` | 13 | `+0.3846 [-0.240, +0.809]` (`ho +0.3571`) | `+0.4451 [-0.190, +0.827]` (`ho +0.4505`) |
| October external — `swebench-verified` | 13 | `+0.3297 [-0.337, +0.772]` (`ho +0.3132`) | `+0.3846 [-0.288, +0.815]` (`ho +0.4231`) |
| October external — `tb2-recovery` | 13 | `+0.2308 [-0.376, +0.737]` (`ho +0.1978`) | `+0.2912 [-0.352, +0.780]` (`ho +0.3132`) |
| October all (13 ext + `snowball-v0.1`) — `oct_agent_8_mean` | 14 | `+0.3495 [-0.285, +0.784]` (`ho +0.2923`) | `+0.3934 [-0.255, +0.834]` (`ho +0.3978`) |
| **Pooled external overlap (Dec + Oct) — `ot_tblite`** | **26** | **`+0.7648 [+0.500, +0.900]`** (`ho +0.7819`) | `+0.6615 [+0.399, +0.818]` (`ho +0.6096`) |
| Pooled external overlap (Dec + Oct) — `tb2` | 26 | **`+0.7231 [+0.408, +0.892]`** (`ho +0.7203`) | `+0.5850 [+0.283, +0.767]` (`ho +0.5350`) |
| Pooled external overlap (Dec + Oct) — `ds-1000` / `gpqa` | 26 | `+0.6818` / `+0.7279` | `+0.5314` / `+0.5303` |
| Pooled all overlap (26 ext + 12 Marin) — `ot_tblite` / `tb2` | 38 | `+0.6722 [+0.427, +0.836]` / `+0.6487 [+0.373, +0.831]` | `+0.6221` / `+0.5682` |
| **Across-family (1 mean per family) — `ot_tblite` / `tb2`** | **18** | **`+0.7090 [+0.285, +0.924]`** / **`+0.6987 [+0.265, +0.917]`** | `+0.6264` / `+0.5893` |
| **`#155` Hublot teachers (excl. ref) — `agentic_micro` / `chat_macro`** | **7** | `0.0000 [-0.870, +1.000]` / **`+0.7857 [-0.059, +1.000]`** | `-0.4286` / `-0.7143` |

#### Within-family ordering (`C10` vs `C12`)

- **Multi-model families (`n >= 4`)**:
  - `snowball (n=5)`: `C10` `+0.872` TB2 / `+0.900` OT-TBLite / `+0.900` DS-1000 (`+1.000` Ag6); `C12` identical (`+0.872` / `+0.900` / `+0.900`).
  - `mochi (n=7)`: `C10` `+0.857` Ag6 / `+0.559` TB2 / `+0.500` OT-TBLite; `C12` `+0.857` Ag6 / `+0.631` TB2 / `+0.357` OT-TBLite.
  - `nemotron (n=4)`: `C10` **`+0.800`** TB2 / **`+0.800`** OT-TBLite (`3.5-Super-120B 2.680` > `3.5-Lightning-30B 2.776` > `3-Super-120B 2.778` > `3-Nano-30B 2.866`); `C12` `+0.400` / `+0.400`.
  - `qwen (n=4)`: `C10` **`+0.800`** TB2 / **`+0.800`** OT-TBLite / **`+0.800`** DS-1000 (`Qwen3.8-27B 2.673` > `Qwen3.6-35B 2.756` > `Qwen3-Next-80B 2.775` > `Qwen3-Coder-30B 2.820`); `C12` `+0.800` / `+0.800` / `+0.800`.
- **Pairwise external families (`n = 2`, 7/7 ordered correctly by `C10`, 6/7 by `C12`)**:
  - `deepseek`: `t155-deepseek-v4.1-flash-1214` (`2.6714`) > `deepseek-v4.1-flash-1017` (`2.7154`)
  - `gemma`: `gemma-4-31b-it` (`2.7505`) > `oct-gemma-4-26b-a4b` (`2.9700`)
  - `glm` (3 models): `glm-5.3-flash` BF16 (`2.6566`) > `t155-glm-5.3-awq-int4` (`2.6929`) > `oct-glm-4.7-flash` (`2.7297`) — clean 3-model family + quantization ordering
  - `k2`: `k2-horizon-375b-a23b` (`2.7272`) > `oct-k2-horizon-mova-36b` (`2.8656`)
  - `kimi`: `t155-kimi-k3.1-pro-reap50` (`2.7228`) > `oct-kimi-linear-48b` (`2.8565`)
  - `mistral`: `t155-mistral-5-flash-preview` (`2.6210`) > `mistral-large-4-1t-a52b` (`2.6684`)
  - `trinity`: `trinity-large-thinking` (`2.8860`) > `oct-trinity-mini` (`3.0851`)

#### Per-model scoreboard (all 34 outside models; sorted by pre-registered Finalist 1 `C10` ascending)

| Model (`id`) | Cohort(s) | Revision (short) | `C10` (↓) | `C12` (↑) | Dec Ag6 | Oct Ag8 | `#155` AgMic / ChatMac | Cost (16-choice pass) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `t155-muse-spark-open-816b` **[REF — excl. from corr.]** | `#155` ref policy | `fc6908f5` | **`2.4422`** | **`0.8126`** | — | — | `68.7% / 59.7%` | 33.35 H100-hr |
| `t155-mistral-5-flash-preview` | `#155` | `418b84aa` | `2.6210` | `0.7889` | — | — | `65.0% / 69.0%` | 15.17 H100-hr |
| `inkling-2-small` | Dec, `#155` | `885d78bf` | `2.6375` | `0.7903` | `73.6` | — | `73.5% / 66.2%` | 4.41 GB200-hr |
| `glm-5.3-flash` | Dec | `46a050be` | `2.6566` | `0.8036` | `71.9` | — | — | 6.32 GB200-hr |
| `mistral-large-4-1t-a52b` | Dec | `6c0166e1` | `2.6684` | `0.7917` | `66.6` | — | — | 27.33 GB200-hr |
| `muse-glimmer-30b` | Dec | `cec94fcf` | `2.6693` | `0.8043` | `55.3` | — | — | 5.31 H100-hr |
| `t155-deepseek-v4.1-flash-1214` | `#155` | `1589ebaa` | `2.6714` | `0.8019` | — | — | `73.1% / 64.1%` | 20.50 H100-hr |
| `qwen3.8-27b` | Dec | `37561816` | `2.6734` | `0.8038` | `61.4` | — | — | 5.19 H100-hr |
| `nvidia-nemotron-3.5-super-vl-120b-a12b-bf16` | Dec | `fb0ee0bc` | `2.6799` | `0.8047` | `54.1` | — | — | 5.55 H100-hr |
| `beam-1.0-501b-a23b-nvfp4` | Dec | `bf06a4ce` | `2.6850` | `0.7980` | `64.4` | — | — | 4.76 GB200-hr |
| `oct-kolibri-1` | Oct | `e52eb462` | `2.6901` | `0.8050` | — | `39.2` | — | 2.37 H100-hr |
| `t155-glm-5.3-awq-int4` | `#155` | `d56665c7` | `2.6929` | `0.8020` | — | — | `65.4% / 49.5%` | 60.69 H100-hr |
| `t155-hy4-nvfp4` | `#155` | `88e74418` | `2.6989` | `0.8030` | — | — | `47.8% / 49.3%` | 29.54 H100-hr |
| `deepseek-v4.1-flash-1017` | Dec (judge) | `08c8657f` | `2.7154` | `0.7981` | — | — | — | 26.47 H100-hr |
| `t155-kimi-k3.1-pro-reap50` | `#155` | `c584c8fb` | `2.7228` | `0.7989` | — | — | `55.5% / 32.7%` | 56.16 H100-hr |
| `k2-horizon-375b-a23b` | Dec | `7a17b47a` | `2.7272` | `0.7966` | `58.5` | — | — | 13.78 GB200-hr |
| `oct-glm-4.7-flash` | Oct | `7dd20894` | `2.7297` | `0.7964` | — | `34.7` | — | 1.93 H100-hr |
| `t155-amazon-ergo-1.0` | `#155` | `6c3135eb` | `2.7330` | `0.7922` | — | — | `74.0% / 63.6%` | 35.39 H100-hr |
| `oct-gpt-oss-20b` | Oct | `6cee5e81` | `2.7447` | `0.7869` | — | `28.1` | — | 0.84 H100-hr |
| `gemma-4-31b-it` | Dec | `842da379` | `2.7505` | `0.7923` | `44.6` | — | — | 8.11 H100-hr |
| `oct-qwen3.6-35b-a3b` | Oct | `995ad96e` | `2.7563` | `0.7927` | — | `49.5` | — | 3.42 H100-hr |
| `oct-qwen3-next-80b` | Oct | `9c7f2fbe` | `2.7753` | `0.7863` | — | `12.7` | — | 5.16 H100-hr |
| `oct-nemotron-3.5-lightning-30b` | Oct | `a9904d24` | `2.7761` | `0.7935` | — | `38.2` | — | 1.95 H100-hr |
| `nvidia-nemotron-3-super-120b-a12b-bf16` | Dec | `2dc98e2a` | `2.7778` | `0.7738` | `37.2` | — | — | 6.17 H100-hr |
| `oct-qwen3-coder-30b` | Oct | `b2cff646` | `2.8197` | `0.7859` | — | `29.4` | — | 1.88 H100-hr |
| `granite-4.2-30b` | Dec | `9e668ce1` | `2.8327` | `0.7914` | `34.6` | — | — | 6.47 H100-hr |
| `oct-kimi-linear-48b` | Oct | `e1df551a` | `2.8565` | `0.7833` | — | `22.2` | — | 2.56 H100-hr |
| `command-a-plus-05-2026-bf16` | Dec | `5fb6fde5` | `2.8603` | `0.7844` | `23.0` | — | — | 6.34 GB200-hr |
| `oct-k2-horizon-mova-36b` | Oct | `7730b92d` | `2.8656` | `0.7796` | — | `46.9` | — | 2.70 H100-hr |
| `oct-nemotron-3-nano-30b` | Oct | `bf77c317` | `2.8659` | `0.7802` | — | `31.8` | — | 1.95 H100-hr |
| `trinity-large-thinking` | Dec | `6d0ca021` | `2.8860` | `0.7791` | `28.2` | — | — | 14.95 GB200-hr |
| `oct-gemma-4-26b-a4b` | Oct | `4d7ae498` | `2.9700` | `0.7637` | — | `42.5` | — | 2.30 H100-hr |
| `oct-ling-lite-1.5` | Oct | `ef1ac33c` | `3.0138` | `0.7541` | — | `11.2` | — | 0.70 H100-hr |
| `oct-trinity-mini` | Oct | `cdb81e81` | `3.0851` | `0.7459` | — | `12.7` | — | 1.61 H100-hr |

- **Interpretation, mechanistic caveats, and cost**:
  1. **`C10_midlate_k6_hard_zbits` decisively beats `C12_midlate_k16_winrate` on unseen external frontier models**: across 13 December external models from 11 labs/tokenizers, `C10` achieves **`rho = +0.9231 [+0.648, +1.000]`** on `agent_6_mean` (`+0.813` to `+0.926` across all 6 individual agentic benchmarks, `+0.912` on `all_23_mean`, `iSNR = 1.94`) with clear macro-averaging synergy (single domains `+0.61–+0.81` -> 5-domain macro `+0.923`). By contrast, `C12` compresses into `0.78–0.805` on frontier models and falls to `+0.4231 [-0.303, +0.793]`.
  2. **Why October external (`n=13`, 20B–80B) is much weaker (`+0.352 [-0.296, +0.789]`)**: (a) `oct-qwen3-next-80b` suffered a 0% runtime failure on October's container benchmarks (`TB2 = 0.0`, `OTL = 0.0`, `Ag8 = 12.7`) despite `GPQA = 72.6` and strong `C10 = 2.775`; (b) three small sparse-active-parameter reasoning-first MoEs (`oct-gemma-4-26b-a4b` 4B active, `oct-k2-horizon-mova-36b` 4B active, `oct-qwen3.6-35b-a3b` 3B active) rely heavily on multi-thousand-token `<think>` rollouts before emitting tool calls, whereas zero-CoT prompt-logprob scoring evaluates immediate zero-thought action selection (dropping `oct-gemma-4-26b-a4b` alone lifts October `C10` from `+0.352` to `+0.497`, and dropping `oct-k2-horizon-mova-36b` lifts it to `+0.469`).
  3. **Reference-policy and prompt-format / SFT-distribution offsets (critical caveat)**:
     - **`t155-muse-spark-open-816b` [REF]** scores `C10 = 2.4422` — **0.18 full points better than every non-reference model** — confirming strong reference-policy self-scoring bias (the reference policy must always be excluded from cross-model comparisons). Family affinity also lifts `muse-glimmer-30b` (`2.6693`, #4 external vs `55.3%` Ag6).
     - **Marin-vs-external offset**: Marin checkpoints scored with native `MARIN_CHAT_TEMPLATE` on SFT-matched splits sit ~`0.10–0.15` better on `C10` than external models scored through the generic XML `<tool_call>` wrapper (`mochi-sft2-404731` scores `2.6589` at `Ag6 = 38.0`, matching `glm-5.3-flash` at `71.9`), which reduces pooled `december_all_with_marin (n=25)` to `+0.7577` even though `C10` achieves `+0.930` inside Marin and `+0.923` inside December external baselines. Absolute `C10` scores are therefore **comparable within a shared chat-template / training-distribution cohort**, not directly across Marin SFT-matched checkpoints vs external models.
  4. **Cost**: scoring all 16 choices × 827 questions (covering both finalists) took a median of **5.19 H100-hr** (`0.70–3.42 H100-hr` for 20B–36B models; up to `56.16 H100-hr` for 1T-class H100 models) and **6.34 GB200-hr** (`4.41–27.33 GB200-hr` for 400B–1T models). Deploying **only `C10` (`K=6` hard choices)** uses ~38% of the Step 2 scoring tokens (~`0.45 H100-hr` on Snowball, `~1–2 H100-hr` on 30B–120B models, `~2–3 GB200-hr` on 400B–600B models).

### 2026-12-29 02:00 UTC - Milestone 4: General-capability benchmark baselines, partial correlations, and root-cause diagnosis of October misrankings

- Question or hypothesis and reason for trying it: answer two critical follow-up questions raised on Milestone 3:
  1. **What does `C10` add beyond standard general-capability benchmarks?** Add `GPQA-Diamond`, `SuperGPQA-2500`, `LiveCodeBench`, and `IFBench` (plus October's `MMLU-Pro`, `MATH-500`, `HumanEval+`) to every panel, compute `C10`'s partial Spearman correlation controlling for `SuperGPQA` (and `GPQA`, `LCB`, `IFBench`), and report October `rho` with `oct-qwen3-next-80b` excluded (`TB2=0.0 / OTL=0.0` harness failure).
  2. **Why did Step 2 October misrank `oct-k2-horizon-mova-36b` (Ag8 #2 vs C10 #10), `oct-gemma-4-26b-a4b` (#3 vs #12), `oct-gpt-oss-20b` (#9 vs #3), and `oct-glm-4.7-flash` (#6 vs #2), while `oct-qwen3.6-35b-a3b` (#1 vs #4) ranked reasonably?** Test three concrete mechanisms directly:
     - **(a) Generic XML `<tool_call>` wrapper vs each model's native tool-call template** (rescore those 4 + `qwen3.6-35b` positive control across all 827 `C10` questions using each model's verified native OpenAI `tools`/`tool_calls`/`role="tool"` chat template).
     - **(b) Short think budget (256 tokens) before the choice** (generate up to 256 reasoning tokens per question with `temperature=0.0`, inject the model's thought via its native `reasoning` template field, and rescore the same 6 choices).
     - **(c) Compressed C10 spread (`2.73–2.87`) vs finite-question item noise** (exact 2,000-resample paired-question bootstrap across all 827 shared questions).
- Published source revision: `scripts/score_phase2_native_diag.py`, `scripts/analyze_milestone4.py`, and `data/milestone4_report.json` in this commit.
- Command or material configuration:
  - 5 native + short-think diagnostic GPU jobs on `cw-rno2a` (H100, INTERACTIVE, vLLM compilation & CUDA graphs enabled, `827/827` scored with `0` failures each; every model's native tool-call + `reasoning` prompt rendering verified on question 0 and logged in `milestone4_report.json`):
    - `/<user>/amb193-m4diag-oct-gemma-4-26b-a4b` (`2×H100`, `1.028 H100-hr`, native `<|tool_call>call:...|>` + `<|channel>thought`)
    - `/<user>/amb193-m4diag-oct-gpt-oss-20b-v2` (`1×H100`, `0.411 H100-hr`, native Harmony `to=functions...<|channel|>commentary json` + `<|channel|>analysis`; fixed leading orphaned `role="tool"` after 16k prefix truncation)
    - `/<user>/amb193-m4diag-oct-glm-47-flash` (`2×H100`, `1.502 H100-hr`, native `<|observation|><tool_response>` / `<tool_call><arg_key>` + `<think>`)
    - `/<user>/amb193-m4diag-oct-qwen36-35b-a3b` (`4×H100`, `2.779 H100-hr`, native Qwen3-Coder `<function=...><parameter=...>` + `<think>`)
    - `/<user>/amb193-m4diag-oct-k2-horizon-mova-36b-v3` (`2×H100`, `1.358 H100-hr`, native `<ifm|tool_calls><ifm|tool_call>` + `<ifm|think>` via `reasoning` field)
  - Final Milestone 4 statistical analysis (`/<user>/amb193-analyze-m4-final`, `cw-rno2a` CPU, 10,000 model-bootstrap & 2,000 paired-question bootstrap resamples): `s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v2/milestone4_report.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2F%3Cuser%3E%2Fagentic-macro-bpb%2Fv2%2Fmilestone4_report.json)) and committed copy `data/milestone4_report.json`.

#### Part 1 — General-capability benchmark baselines & `C10` partial Spearman correlations

| Panel (Target) | `n` | **`C10`** | `SuperGPQA` | `GPQA` | `LCB` / `HE+` | `IFBench` | **`partial(C10 \| SuperGPQA)`** [95% CI] | **`partial(C10 \| GPQA)`** [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Marin full-23 (`agent_6_mean`)** | 12 | **`+0.930`** | `+0.944` | `+0.509` | `-0.056` | `+0.291` | **`+0.911 [+0.428, +1.000]`** | **`+0.908 [+0.310, +1.000]`** |
| **Snowball full-23 (`agent_6_mean`)** | 5 | **`+1.000`** | `+0.500` | `+0.300` | `+0.100` | `+0.100` | **`+1.000 [+1.000, +1.000]`** | **`+1.000 [+1.000, +1.000]`** |
| **Mochi full-23 (`agent_6_mean`)** | 7 | `+0.857` | `+0.893` | `+0.236` | `+0.857` | `+0.847` | **`+0.880 [+0.715, +1.000]`** | **`+0.849 [-0.156, +1.000]`** |
| **Mochi RL (`agent_6_mean`)** | 5 | `+0.600` | `+0.700` | `+0.462` | `+0.600` | `+0.800` | **`+0.943 [+0.921, +1.000]`** | `+0.442 [-1.000, +1.000]` |
| **December external (`agent_6_mean`)** | 13 | **`+0.923`** | `+0.714` | **`+0.962`** | `+0.505` | `+0.028` | **`+0.857 [+0.313, +1.000]`** | **`+0.621 [-0.017, +1.000]`** |
| **December all w/ Marin (`agent_6_mean`)** | 25 | `+0.758` | **`+0.915`** | `+0.827` | `+0.651` | `+0.641` | **`+0.772 [+0.403, +0.904]`** | **`+0.597 [+0.099, +0.862]`** |
| **October external (`oct_agent_8_mean`)** | 13 | `+0.352` | — (`MMLU-Pro +0.679`, `MATH +0.791`) | **`+0.813`** | `+0.448` | `+0.512` | — (`\|MMLU-Pro +0.148`) | `+0.297 [-0.347, +0.767]` |
| **October excl. `qwen3-next` (`oct_agent_8_mean`)** | 12 | `+0.392` | — (`MMLU-Pro +0.823`, `MATH +0.832`) | **`+0.874`** | `+0.627` | `+0.708` | — (`\|MMLU-Pro +0.168`) | `+0.426 [-0.300, +0.858]` |
| **Pooled external excl. `qwen3-next` (`ot_tblite`)** | 25 | `+0.808` | — | **`+0.916`** | — | `+0.718` | — (`\|IFBench +0.693`) | **`+0.475 [+0.057, +0.738]`** |
| **Pooled external excl. `qwen3-next` (`tb2`)** | 25 | `+0.765` | — | **`+0.944`** | — | `+0.700` | — (`\|IFBench +0.620`) | `+0.289 [-0.232, +0.674]` |
| **Pooled all (`ot_tblite` / `tb2`)** | 38 | `+0.672` / `+0.649` | — | `+0.846` / `+0.849` | — | `+0.652` / `+0.655` | — (`\|IFBench +0.514 / +0.477`) | **`+0.444` / `+0.391`** |

- **Takeaway on Part 1**: `C10` is **not** redundant with `SuperGPQA` or `GPQA`. Even inside Marin where `SuperGPQA` alone reaches `+0.944`, `partial(C10 | SuperGPQA)` is **`+0.911 [+0.428, +1.000]`** (`+1.000` on Snowball, where `SuperGPQA` is only `+0.500`; `+0.880 [+0.715, +1.000]` on Mochi; **`+0.943 [+0.921, +1.000]`** on Mochi RL, because `C10` and `SuperGPQA` have `rho_xz = -0.10` inside Mochi RL and explain complementary variance). Across December external models, `partial(C10 | SuperGPQA) = +0.857 [+0.313, +1.000]` and `partial(C10 | GPQA) = +0.621 [-0.017, +1.000]`. Across 25 pooled external models excluding `oct-qwen3-next-80b`, `partial(C10 | GPQA)` on `ot-tblite` is **`+0.475 [+0.057, +0.738]`**. Excluding `oct-qwen3-next-80b` (`TB2=0 / OTL=0`) only lifts Step 2 XML October `C10` slightly (`+0.352 -> +0.392`), confirming the main October discrepancy lies in the 4 misranked models.

#### Part 2 — Diagnosis of October misrankings (Hypotheses a, b, c)

1. **Hypothesis (c) — Compressed C10 spread (`2.73–2.87`) vs item noise: RULED OUT as primary cause.**
   - Exact 2,000-resample paired-question bootstrap across all 827 shared questions shows every major October inversion is a massive systematic bias, not item sampling noise: `glm-4.7` vs `gemma-4` `paired_z = -9.90` (`p=1.000`), `kolibri-1` vs `gemma-4` `z = -9.36`, `qwen3.6` vs `gemma-4` `z = -7.89`, `kolibri-1` vs `k2-mova` `z = -6.35`, `gpt-oss` vs `gemma-4` `z = -5.23`, `glm-4.7` vs `k2-mova` `z = -4.61`, `gpt-oss` vs `k2-mova` `z = -4.27`, `qwen3.6` vs `k2-mova` `z = -3.78`.
   - Pure finite-question resampling uncertainty on `oct_12` `rho` is small (`item_sd = 0.055`, `95% item CI [+0.308, +0.525]`; `oct_13` `item_sd = 0.062`, `[+0.247, +0.484]`). Item noise only blurs adjacent models inside the compressed `2.73–2.76` band (`glm-4.7` vs `gpt-oss` `z = -0.42`, `gpt-oss` vs `qwen3.6` `z = -0.33`; middle-9 `std = 0.054`, unpaired `iSNR = 1.22`).

2. **Hypothesis (a) — Generic XML tool wrapper vs native tool-call template: CONFIRMED (smoking gun!).**
   - Switching from Step 2's generic XML `<tool_call>` wrapper to each model's **native tool-call template (`native_nothink`)** flips the 5 diagnostic models from inverted **`rho = -0.500`** to **`+0.800 [+0.111, +1.000]`** (`nativebytes`; `+0.700` `canonbytes` — a **`+1.30` Spearman swing**!):

| Model (sorted by Oct Ag8) | Oct Ag8 | Step 2 XML `C10` (↓) | Native no-think `C10` (`nativebytes` / `canonbytes`) | Delta (`native - XML`) | Native `accN` | Native 256-tok think `C10` (`nativebytes` / `canonbytes`) | `n_used_thought` (`mean chars`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `oct-qwen3.6-35b-a3b` *(control)* | `49.5` | `2.7563` (#3) | `2.6933` (#2) / **`2.6802`** (#1) | `-0.0630` | `31.9%` | `2.7696` / `2.7537` (**+0.076 worse**) | `771/827` (`521`) |
| `oct-k2-horizon-mova-36b` | `46.9` | `2.8656` (#4) | **`2.6925`** (#1) / `2.7030` (#3) | **`-0.1731`** | `26.6%` | `2.6882` / `2.6903` (`-0.004`) | `229/827` (`91`) |
| `oct-gemma-4-26b-a4b` | `42.5` | `2.9700` (#5) | `2.8877` (#4) / `2.9001` (#4) | `-0.0823` | `20.6%` | `2.8853` / `2.8961` (`-0.002`) | `123/827` (`73`) |
| `oct-glm-4.7-flash` | `34.7` | `2.7297` (#1) | `2.7031` (#3) / `2.7011` (#2) | `-0.0266` | `31.6%` | `2.7301` / `2.7267` (**+0.027 worse**) | `825/827` (`452`) |
| `oct-gpt-oss-20b` | `28.1` | `2.7447` (#2) | **`3.2599`** (#5) / **`3.0543`** (#5) | **`+0.5152`** | **`17.6%`** | `3.2599` / `3.0543` (`0.000`) | `0/827` (`0`) |
| **5-model `diag5` Spearman `rho` [95% CI]** | — | **`-0.500`** | **`+0.800 [+0.111, +1.000]`** / `+0.700` | **`+1.300`** | `+0.700` | **`+0.500`** / `+0.500` (**hurts**) | — |
| *Substituted `oct_13` `rho` (5 native + 8 XML)* | — | `+0.3516` | `+0.6374` / **`+0.6538 [+0.101, +0.918]`** | `+0.3022` | — | `+0.6209` / `+0.6264` | — |
| *Substituted `oct_12` excl. `qwen3-next` `rho`* | — | `+0.3916` | `+0.7203` / **`+0.7343 [+0.234, +0.956]`** | **`+0.3427`** | — | `+0.6993` / `+0.6993` | — |

   - **Why each of the 4 misranked models moved**:
     - `oct-k2-horizon-mova-36b` (Agent #2): was heavily penalized by XML `<tool_call>` because K2 uses `<ifm|tool_calls><ifm|tool_call><ifm|arg_key>` syntax; native formatting cuts `C10` by **`-0.1731`** (`swe_repair -0.368`, `lcr -0.370`) and lifts it from `#10` to **`#1`**.
     - `oct-gpt-oss-20b` (Agent #9): had been *artificially flattered* by XML `<tool_call>` (`2.7447`); under its true native Harmony grammar (`to=functions...<|channel|>commentary json`), `C10` collapses to `3.0543` canon / `3.2599` native (`accN = 17.6%`, barely above `1/6 = 16.7%` random), dropping it straight to **#5 (bottom)** where its `28.1` Ag8 (`TB2 = 6.5%`) belongs.
     - `oct-glm-4.7-flash` (Agent #6): shifts modestly (`2.7297 -> 2.7031`), placing it cleanly below both `qwen3.6-35b` (`2.6933` / `2.6802`) and `k2-mova` (`2.6925`).
     - `oct-gemma-4-26b-a4b` (Agent #3): improves substantially (`2.9700 -> 2.8877`, `-0.0823`; `terminal -0.155`, `lcr -0.292`), but remains the **one** misranked model (`#4` of 5, behind `glm-4.7-flash`), matching Gemma 4's non-JSON `<|"|>` tool grammar and weaker `C10` relative to Ag6 in December (`gemma-4-31b-it`).
   - *Caveat on substituted `oct_13` (`+0.654`) / `oct_12` (`+0.734`)*: substituting 5 native-scored models alongside 8 XML-scored models mixes two prompt formats (native formatting also shifts the intercept by `-0.03` to `-0.17` for well-behaved models), so the **all-native 5-model swing (`-0.500 -> +0.800 [+0.111, +1.000]`)** is the cleanest apples-to-apples proof.

3. **Hypothesis (b) — 256-token short think budget before choice: REJECTED (actively hurts).**
   - Conditioning on a 256-token model-generated thought degraded **both** models that produced full reasoning traces: `oct-qwen3.6-35b-a3b` (`771/827` thoughts, mean `521` chars) worsened by **`+0.076`** (`2.6933 -> 2.7696`, `accN 31.9% -> 27.5%`), and `oct-glm-4.7-flash` (`825/827` thoughts, `452` chars) worsened by **`+0.027`** (`2.7031 -> 2.7301`, `accN 31.6% -> 30.6%`). `k2-mova` (`229/827`, `-0.004`) and `gemma-4` (`123/827`, `-0.002`) barely moved (`gpt-oss-20b` emitted `0/827` because Harmony's reasoning parser requires a closed analysis block before exposing `reasoning_content`).
   - Across `diag5`, short-think **reduced** Spearman from **`+0.800 -> +0.500`** (`accN +0.700 -> +0.300`). Hypothesized mechanism (consistent with the larger drop on thinking-heavy models, though plan divergence was not directly labeled): a truncated 256-token thought may commit the model to its own partial plan, creating off-policy divergence against the reference policy's gold action and penalizing stronger thinking models more than weaker ones.

- Decision and next action: close out `#193` with the complete 54/54 + Milestone 4 engineering recommendation: **use `C10_midlate_k6_hard_zbits` with each model's native tool-call chat template and zero-thought (`nothink`) scoring** — never generic XML wrapping across heterogeneous families, and never short-think generation before action-choice scoring.

### 2026-12-29 18:55 UTC - Phase 3 Pre-Registration: Paloma macro BPB, Uncheatable-eval BPB, template-free `C10_plain`, and 13 Base→Post Pairs

- Question or hypothesis and reason for trying it: Phase 2 and Milestone 4 tested `C10` against downstream general benchmarks (`SuperGPQA`, `GPQA`, `LCB`, `IFBench`) on post-trained models only, without testing against Marin's pretraining perplexity controls (**Paloma macro BPB** and **Uncheatable-eval BPB**) or scoring **pre-SFT base checkpoints** (the pre→post test for scaling laws that predict post-trained agentic performance from base models).
- Pre-registration commitment (frozen BEFORE any Phase 3 scoring job is launched): `data/phase3_preregistration.json` in this commit locks:
  1. **Canonical perplexity controls**:
     - **Paloma macro BPB** (`experiments/datasets/paloma.py`, all 16 canonical subsets matching `experiments/grug/moe_hero_ep/hero_recipe.py:validation_datasets` and `lib/levanter/src/levanter/eval.py:eval/paloma/macro_bpb`): deterministic sequential prefix up to 1 MiB UTF-8 bytes per subset (100% for subsets `< 1 MiB`), `<= 4096`-token windows, equal-weight macro mean of `(sum_nll_nats / sum_utf8_bytes) * log2(e)`.
     - **Uncheatable-eval macro BPB** (`experiments/datasets/uncheatable.py`, all 7 subsets pinned to `ziqing-huang/uncheatable_eval@185c463882a8ae0f203e51ae5852d8cf4fe299cf`): same 1 MiB/subset cap and `<= 4096`-token BPB macro mean.
  2. **Template-free `C10_plain_midlate_k6_hard_zbits`**: inherits Phase 2's `dev`-frozen `C10` structure (827 `mid+late` 5-domain questions, 50/50 `dev`/`held_out`, `K=6` hard pool, `zbits_norm`) with neutral plain-text turn/action rendering (`System:` / `User:` / `Assistant:` / `Observation:` / `Action: name(args)`), raw `/v1/completions` prompt logprobs, and zero chat/tool-call templates. Validated on Marin `dev` first, then evaluated on `held_out` and full for both post-trained and base models.
  3. **13 pinned Base → Post-Trained Lineages** (`data/phase3_preregistration.json`):
     - **December (`n=6`)**: `Marin Snowball` (`open-athena/snowball-67b-a2b-base-262k-qk175-skew8@058ecaf27b9e` -> `snowball-v0.2`), `Marin Mochi` (`open-athena/Marin-Mochi-535B-A23B@b666ff3cb4a1` `step-393491` -> `mochi-sft2-404731`), `Nemotron-3.5-Super-VL-120B`, `Nemotron-3-Super-120B`, `Gemma-4-31B`, `Trinity-Large`.
     - **October (`n=7`, plus Snowball `-> snowball-v0.1` = 8)**: `Nemotron-3.5-Lightning-30B`, `Nemotron-3-Nano-30B`, `Gemma-4-26B-A4B`, `Qwen3-30B-A3B -> Qwen3-Coder-30B`, `Kimi-Linear-48B`, `Trinity-Mini`, `Ling-lite-1.5`.
  4. **Statistical tests (10,000-resample model bootstrap)**:
     - Part 1 (all 20 Marin checkpoints + 13 December external + 13 October external): Spearman `rho` vs `agent_6_mean` & `all_23_mean`, forward partials `partial(C10 | Paloma)`, `partial(C10 | Uncheatable)`, `partial(C10 | both)` (and for `C10_plain`), plus **reverse partials** `partial(Paloma | C10)`, `partial(Uncheatable | C10)`, `partial(Paloma | C10, Uncheatable)`, `partial(Uncheatable | C10, Paloma)`.
     - Part 2 (13 base→post pairs): **pre→post test** (base `C10_plain`, base `Paloma`, base `Uncheatable` predicting post-trained agentic scores, plus forward/reverse partials) and within-pair `post - base` deltas.
- Decision and next action: build the canonical Paloma + Uncheatable evaluation corpus in-region on `cw-rno2a`, verify `C10_plain` on Marin `dev`, register Phase 3 job prefixes in the job-watchdog registry, and launch unified in-region Phase 3 scoring jobs.

### 2026-12-29 22:05 UTC - Phase 3 Results (59/59 models): Paloma & Uncheatable Controls, Template-Free `C10_plain`, and 13 Base→Post Lineages

- **Corpus & execution**:
  - Canonical perplexity corpus built in-region (`/<user>/amb193-p3-build-ppl-corpus-v4`, 8.0s): all **16 Paloma subsets** (`16,128,429` bytes, `1,867` chunks across `36,242` docs from `s3://marin-us-east-02a/marin/raw/paloma-detok/{subset}/val/`) and all **7 Uncheatable-eval subsets** (`7,340,042` bytes, `1,135` chunks from `ziqing-huang/uncheatable_eval@185c463882a8ae0f203e51ae5852d8cf4fe299cf`), stored at `s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v3/perplexity_corpus` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2F%3Cuser%3E%2Fagentic-macro-bpb%2Fv3%2Fperplexity_corpus%2Fmanifest.json)) and mirrored to `marin-us-east-08a` and `marin-us-east-02a`.
  - Unified scorer (`scripts/score_phase3_all.py`, 5/5 unit tests in `scripts/test_phase3_all.py`) scored **59/59 models** (20 Marin checkpoints + 13 December external + 13 October external + 13 pre-SFT base checkpoints) in one vLLM session per model. Total Phase 3 compute across the 59 final records: `81.93 H100-hr + 106.23 GB200-hr` (median perplexity time `112.9s` — ~1.9 min for all 23 subsets; median `C10_plain` time `793.7s`).
  - **BOS-token audit & fix**: five post-trained models declared an explicit `bos_token` in `tokenizer_config.json` with `add_bos_token=None` (`gemma-4-31b-it`, `oct-gemma-4-26b-a4b`, `oct-gpt-oss-20b`, `granite-4.2-30b`, `mistral-large-4-1t-a52b`) whose `/tokenize(add_special_tokens=True)` did not auto-prepend BOS. Updating `probe_tokenizer_bos` to resolve and prepend the declared `bos_token` and rescoring all 5 (`-bosfix`) improved `mistral-large-4-1t-a52b` (`Uncheatable 0.6273 -> 0.5361`, `C10_plain 2.6369 -> 2.6182`) and `gemma-4-31b-it` `C10_plain` (`2.8743 -> 2.7844`, `-0.090` bits), while pushing `gemma-4-31b-it` (`2.3726 -> 3.5516`), `oct-gemma-4-26b-a4b` (`2.0727 -> 3.5243`), and `oct-gpt-oss-20b` (`2.0215 -> 2.2165`) raw-text BPB *even higher* — confirming their raw-text perplexity collapse is genuine post-training mode-sharpening away from raw prose (putting `<bos>` before raw web text strongly predicts a chat turn header on IT models), not a tokenizer bug.
  - Final analysis: `/<user>/amb193-p3-analyze-final` -> `s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v3/phase3_report.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2F%3Cuser%3E%2Fagentic-macro-bpb%2Fv3%2Fphase3_report.json)), archived in `data/phase3_report.json`.

#### Part 1 — Paloma & Uncheatable Controls Across Post-Trained Models (`n=46` scored; `10,000`-resample bootstrap)

| Panel (`n`) | Target | `C10` (Phase 2) | `C10_plain` (full / ho) | `Paloma` (16-sub) | `Uncheatable` (7-sub) | `partial(C10 \| both)` | `partial(C10_plain \| both)` | Reverse `Pal \| C10` | Reverse `Unc \| C10` | Reverse `Pal \| C10p` | Reverse `Unc \| C10p` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `marin_full23` (`12`) | `agent_6_mean` | **`+0.9301`** `[+0.67, +1.00]` | **`+0.8811`** / `+0.8881` | `+0.5245` `[-0.10, +0.69]` | `+0.4965` `[-0.11, +0.62]` | **`+0.9544`** `[+0.77, +1.00]` | **`+0.9525`** `[+0.64, +1.00]` | `+0.7156` `[-0.09, +0.94]` | `+0.6871` `[-0.09, +0.95]` | `+0.2119` `[-0.14, +0.57]` | `+0.1002` `[-0.18, +0.41]` |
| `marin_full23` (`11`) | `all_23_mean` | **`+0.8727`** `[+0.54, +0.97]` | **`+0.8545`** / `+0.8727` | `+0.4818` `[-0.40, +0.78]` | `+0.4545` `[-0.44, +0.76]` | **`+0.9005`** `[+0.52, +0.98]` | **`+0.9151`** `[+0.58, +1.00]` | `+0.6424` `[-0.20, +0.93]` | `+0.6318` `[-0.20, +0.93]` | `+0.2331` `[-0.27, +0.68]` | `+0.1268` `[-0.34, +0.64]` |
| `snowball_full23` (`5`) | `agent_6_mean` | **`+1.0000`** | **`+1.0000`** / `+1.0000` | **`-1.0000`** | **`-1.0000`** | — | — | — | — | — | — |
| `mochi_full23` (`7`) | `agent_6_mean` | **`+0.8571`** | `+0.3929` / `+0.4286` | **`-0.7143`** | **`-0.8571`** | — | — | `+0.0769` | `-0.3203` | `-0.7971` | `-0.9248` |
| `december_external` (`13`) | `agent_6_mean` | **`+0.9231`** `[+0.64, +1.00]` | **`+0.8571`** / `+0.7637` | `+0.4121` `[-0.23, +0.84]` | `+0.6154` `[+0.10, +0.87]` | **`+0.8843`** `[+0.55, +1.00]` | **`+0.8269`** `[+0.35, +0.98]` | `+0.4804` `[-0.13, +0.82]` | `+0.4071` `[-0.27, +0.81]` | `+0.4804` `[-0.04, +0.83]` | `+0.6009` `[-0.03, +0.86]` |
| `december_external` (`13`) | `all_23_mean` | **`+0.9121`** `[+0.64, +0.99]` | **`+0.9451`** / `+0.9176` | `+0.2473` `[-0.41, +0.74]` | `+0.4615` `[-0.13, +0.87]` | **`+0.8656`** `[+0.49, +1.00]` | **`+0.9281`** `[+0.62, +1.00]` | `+0.0422` `[-0.80, +0.74]` | `-0.0416` `[-0.77, +0.75]` | `+0.1882` `[-0.50, +0.71]` | `+0.3249` `[-0.46, +0.82]` |
| `december_all_with_marin` (`25`) | `agent_6_mean` | `+0.7577` `[+0.50, +0.90]` | **`+0.9385`** / `+0.9269` | **`-0.0292`** `[-0.41, +0.33]` | `+0.2277` `[-0.21, +0.57]` | `+0.6450` `[+0.34, +0.89]` | **`+0.8962`** `[+0.75, +0.96]` | `-0.3155` `[-0.71, +0.24]` | `-0.1889` `[-0.63, +0.32]` | `+0.1058` `[-0.26, +0.46]` | `+0.1414` `[-0.20, +0.50]` |
| `december_all_with_marin` (`24`) | `all_23_mean` | `+0.6696` `[+0.35, +0.85]` | **`+0.9078`** / `+0.9122` | **`-0.1252`** `[-0.52, +0.29]` | `+0.1400` `[-0.34, +0.53]` | `+0.5460` `[+0.18, +0.86]` | **`+0.8381`** `[+0.57, +0.96]` | `-0.3858` `[-0.75, +0.12]` | `-0.2338` `[-0.66, +0.27]` | `-0.1164` `[-0.45, +0.27]` | `-0.0587` `[-0.40, +0.38]` |
| `october_external` (`13`) | `oct_agent_8_mean` | `+0.3516` `[-0.31, +0.79]` | `+0.5385` / `+0.5000` | `-0.0934` `[-0.71, +0.60]` | `+0.0934` `[-0.64, +0.72]` | `+0.2708` `[-0.58, +0.91]` | `+0.3480` `[-0.52, +0.91]` | `-0.0731` `[-0.74, +0.81]` | `+0.1039` `[-0.67, +0.87]` | `-0.1462` `[-0.79, +0.64]` | `+0.0020` `[-0.71, +0.73]` |
| `october_excl_qwen3_next` (`12`) | `oct_agent_8_mean` | `+0.3916` `[-0.29, +0.85]` | `+0.5664` / `+0.5524` | `+0.0629` `[-0.65, +0.74]` | `+0.2238` `[-0.59, +0.82]` | `+0.3306` `[-0.50, +0.95]` | `+0.3933` `[-0.54, +0.96]` | `+0.1323` `[-0.65, +0.92]` | `+0.2799` `[-0.59, +0.94]` | `+0.0524` `[-0.73, +0.81]` | `+0.1771` `[-0.63, +0.86]` |
| `pooled_external_excl_qnext` (`25`) | `ot_tblite` | **`+0.8077`** `[+0.56, +0.92]` | `+0.7646` / `+0.7477` | `+0.5646` `[+0.17, +0.84]` | `+0.6846` `[+0.32, +0.89]` | **`+0.5713`** `[+0.13, +0.87]` | **`+0.5551`** `[+0.15, +0.90]` | `+0.4637` `[+0.02, +0.81]` | `+0.5036` `[+0.04, +0.82]` | `+0.5109` `[-0.03, +0.82]` | `+0.5725` `[-0.01, +0.86]` |
| `pooled_all` (`38`) | `ot_tblite` | `+0.6722` `[+0.42, +0.83]` | **`+0.8033`** / `+0.7599` | `+0.2299` `[-0.08, +0.50]` | `+0.3781` `[+0.07, +0.64]` | `+0.4720` `[+0.18, +0.73]` | **`+0.6820`** `[+0.38, +0.91]` | `-0.1108` `[-0.42, +0.26]` | `-0.0115` `[-0.34, +0.36]` | `+0.2135` `[-0.23, +0.54]` | `+0.2513` `[-0.22, +0.58]` |

Key Part 1 findings:
1. **Paloma & Uncheatable invert within every Marin recipe**: on `data/december_scores.json` (`14.65%` for `snowball-1005-sft`; see the Ground-Truth Score Provenance table in `## Reproduce`), `Snowball (n=5)` is **`-1.0000`** on both Paloma and Uncheatable (every SFT/RL step from `0921-sft` to `v0.2` degrades raw BPB while improving Agent-6 from `7.05` to `22.98` and `C10`/`C10_plain` at `+1.0000`). `Mochi (n=7)` is **`-0.7143`** on Paloma and **`-0.8571`** on Uncheatable (`all_23 -0.7857 / -0.8929`). The pooled Marin `+0.525 / +0.497` is pure Simpson's paradox across the Snowball (67B total / 2B active) vs Mochi (535B total / 23B active) scale jump.
2. **Forward partials confirm massive independent signal**: controlling for both Paloma and Uncheatable leaves `partial(C10 | Paloma + Uncheatable) = +0.9544 [+0.769, +1.000]` on Marin (`+0.9005` `all_23`), `+0.8843 [+0.551, +1.000]` on December external (`+0.8656` `all_23`), and `partial(C10_plain | both) = +0.8962 [+0.746, +0.962]` across `december_all_with_marin (n=25)`. Sensitivity check excluding `gemma-4-31b-it` (`n=12`) leaves December external nearly unchanged (`Paloma +0.385`, `Uncheatable +0.608`, `C10 +0.902`, `C10_plain +0.832`).
3. **Reverse partials show Paloma & Uncheatable add little to nothing beyond `C10` on post-trained models**: on `december_external all_23`, `Paloma | C10 = +0.042` and `Uncheatable | C10 = -0.042`; on `december_all_with_marin (n=25)` and `pooled_all (n=38)`, every reverse partial CI crosses zero (`-0.316` to `+0.251`). Only on the 30B-to-1T `pooled_external_excl_qnext (n=25)` pool does `Uncheatable | C10 = +0.5036 [+0.041, +0.821]` retain modest positive scale signal (while `Paloma | C10 + Uncheatable = -0.160` adds nothing beyond Uncheatable).
4. **Template-free `C10_plain` eliminates the Marin-vs-external template offset**: in Phase 2, Marin checkpoints used Marin's native chat template while external models used generic XML (`mean(C10_plain - C10) = +0.1224` on Marin vs `+0.0111` on December external). Scoring all models with uniform `C10_plain` lifts `december_all_with_marin (n=25)` from `+0.7577` to **`+0.9385 [+0.845, +0.972]`** (`ho +0.9269`, beating `SuperGPQA +0.9154` and `GPQA +0.8272`!), lifts `december_external all_23` to **`+0.9451 [+0.746, +0.994]`** (beating `C10 +0.9121`, `GPQA +0.8901`, `SuperGPQA +0.8626`), and lifts `pooled_all (n=38, ot-tblite)` from `+0.6722` to **`+0.8033 [+0.561, +0.939]`**. Trade-off: within closely-spaced Mochi RL checkpoints (`C10_plain` spread `0.009` bits), native-template `C10` (`+0.8571` Mochi, `+0.6000` Mochi RL) remains sharper than `C10_plain` (`+0.3929` Mochi, `0.0000` Mochi RL).

#### Part 2 — Base Models: Pre→Post Test & Within-Pair `Base → Post` Deltas (`n=13` pinned lineages)

| Pair (`base -> post`) | Cohorts | Base `C10p` | Post `C10p` | `ΔC10p` (↓ better) | Base `Pal` | Post `Pal` | `ΔPal` | Base `Unc` | Post `Unc` | `ΔUnc` | Post Ag6 | Post Oct8 | Post OT-TB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nemotron-3.5-super-vl-120b` | dec | **`2.8380`** | `2.7717` | `-0.0663` | `0.7729` | `0.7985` | `+0.0256` | `0.4779` | `0.5009` | `+0.0231` | `54.1` | — | `70.7` |
| `gemma-4-31b` | dec | `2.9948` | `2.7843` | `-0.2105` | `0.7834` | `3.5516` | `+2.7683` | `0.4940` | `2.4204` | `+1.9264` | `44.6` | — | `58.6` |
| `marin-mochi` | dec | `2.8906` | `2.7985` | `-0.0922` | **`0.7030`** | `0.7167` | `+0.0136` | **`0.4598`** | `0.4817` | `+0.0219` | `38.0` | — | `46.9` |
| `nemotron-3-super-120b` | dec | `3.0067` | `2.8282` | `-0.1785` | `0.7760` | `0.8273` | `+0.0513` | `0.4798` | `0.5179` | `+0.0381` | `37.2` | — | `53.7` |
| `trinity-large` | dec | `2.9432` | `2.9403` | `-0.0029` | `0.7256` | `0.7544` | `+0.0288` | `0.4997` | `0.5175` | `+0.0177` | `28.2` | — | `33.2` |
| `marin-snowball` | dec,oct | `3.0774` | `2.8728` | `-0.2046` | `0.7921` | `0.8202` | `+0.0282` | `0.5129` | `0.5490` | `+0.0362` | `23.0` | `24.7` | `30.6` |
| `gemma-4-26b-a4b` | oct | `3.0649` | `2.9314` | `-0.1335` | `0.8071` | `3.5243` | `+2.7172` | `0.5098` | `2.4935` | `+1.9837` | — | `42.5` | `48.1` |
| `nemotron-3.5-lightning-30b` | oct | `3.1490` | `2.8730` | **`-0.2760`** | `0.8351` | `0.8938` | `+0.0587` | `0.5189` | `0.5708` | `+0.0520` | — | `38.2` | `37.0` |
| `nemotron-3-nano-30b` | oct | `3.1561` | `2.9491` | `-0.2070` | `0.8282` | `0.9391` | `+0.1109` | `0.5192` | `0.6024` | `+0.0832` | — | `31.8` | `20.1` |
| `qwen3-30b-a3b`* | oct | `3.1271` | `2.9148` | `-0.2123` | `0.8468` | `0.9413` | `+0.0945` | `0.5347` | `0.6179` | `+0.0832` | — | `29.4` | `25.5` |
| `kimi-linear-48b` | oct | `3.1265` | `2.9067` | `-0.2197` | `0.7950` | `0.8602` | `+0.0652` | `0.5188` | `0.5656` | `+0.0468` | — | `22.2` | `17.3` |
| `trinity-mini` | oct | `3.2260` | `3.1404` | `-0.0856` | `0.8318` | `0.8816` | `+0.0498` | `0.5589` | `0.5907` | `+0.0318` | — | `12.7` | `3.6` |
| `ling-lite-1.5` | oct | `3.0160` | `3.0365` | `+0.0204` | `0.8777` | `1.1245` | `+0.2468` | `0.5782` | `0.7164` | `+0.1381` | — | `11.2` | `1.0` |

**Pre→Post Rank Correlations (base metrics predicting POST-trained agentic scores):**

| Panel (`n`) | Post Target | `base_C10_plain` (`ho`) | `base_Paloma` | `base_Uncheatable` | `post_C10_plain` | `partial(bC10p \| bPal)` | `partial(bC10p \| bUnc)` | `partial(bC10p \| both)` | Reverse `bUnc \| bC10p` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pre2post_december` (`6`) | `post_agent_6_mean` | **`+0.7143`** (`+0.7143`) `[-0.23, +1.00]` | `+0.2571` `[-0.92, +1.00]` | **`+0.7143`** `[-0.23, +1.00]` | **`+0.9429`** `[+0.52, +1.00]` | **`+0.8390`** `[+0.40, +1.00]` | `+0.4167` `[-0.78, +1.00]` | `+0.8620` `[0.00, +1.00]` | `+0.4167` `[-1.00, +1.00]` |
| `pre2post_december` (`6`) | `post_all_23_mean` | `+0.5429` (`+0.5429`) `[-0.64, +1.00]` | `+0.0857` `[-1.00, +1.00]` | **`+0.6000`** `[-0.80, +1.00]` | **`+0.8857`** `[+0.20, +1.00]` | `+0.7520` `[+0.10, +1.00]` | `+0.2041` `[-1.00, +1.00]` | `+0.7057` `[0.00, +1.00]` | `+0.3611` `[-1.00, +1.00]` |
| `pre2post_october` (`8`*) | `post_oct_agent_8_mean` | **`-0.0952`** (`-0.0476`) `[-0.95, +0.85]` | `+0.2143` `[-0.62, +0.93]` | **`+0.6429`** `[-0.14, +1.00]` | `+0.4524` `[-0.56, +0.92]` | `-0.1081` `[-0.93, +0.98]` | `-0.3566` `[-0.97, -0.06]` | `-0.7904` `[-1.00, 0.00]` | **`+0.6951`** `[+0.17, +1.00]` |
| `pre2post_all` (`13`) | `post_ot_tblite` | `+0.6538` (`+0.6099`) `[+0.17, +0.93]` | `+0.6429` `[+0.19, +0.90]` | **`+0.8571`** `[+0.55, +0.98]` | `+0.8132` `[+0.40, +0.98]` | `+0.3332` `[-0.14, +0.92]` | **`-0.1098`** `[-0.55, +0.74]` | **`-0.0785`** `[-0.69, +0.82]` | **`+0.7363`** `[-0.32, +0.96]` |
| `pre2post_all` (`13`) | `post_tb2` | `+0.6429` (`+0.6044`) `[+0.15, +0.92]` | `+0.6209` `[+0.15, +0.88]` | **`+0.8407`** `[+0.51, +0.97]` | `+0.7857` `[+0.33, +0.98]` | `+0.3367` `[-0.16, +0.94]` | **`-0.0975`** `[-0.51, +0.74]` | **`-0.0600`** `[-0.68, +0.85]` | **`+0.7105`** `[-0.38, +0.95]` |

*\*Policy-specific Snowball mapping: `pre2post_december` and `pre2post_all` pair `marin-snowball-base` with `snowball-v0.2` (`C10_plain = 2.8728`); `pre2post_october` pairs `marin-snowball-base` with `snowball-v0.1` (`C10_plain = 2.9216`, `Oct8 = 24.7%`), matching both proxy and target to the October-evaluated checkpoint (`post_C10_plain = +0.4524 [-0.56, +0.92]`).*

Key Part 2 findings (sharp pre-training vs post-training regime split):
1. **Within-pair `base -> post` deltas are nearly universal and opposite in sign** (*Note on lineage provenance: 12 of the 13 pairs are direct base→post-training lineages; `qwen3-30b-a3b` pairs `Qwen/Qwen3-30B-A3B-Base` with `Qwen/Qwen3-Coder-30B-A3B-Instruct`, which is an **approximate family pairing** because the model cards do not establish direct SFT parentage without intervening continued code pretraining. Both strict 12-pair and full 13-pair counts are reported below.*):
   - Post-training **degraded** `Paloma` in **13/13 paired lineages (12/12 strict base→post + 1/1 approximate Qwen family pair)** (median `+0.0587` BPB; non-Gemma range `+0.0136` to `+0.2468`; Gemma-4-it `+2.72–+2.77` BPB) and **degraded** `Uncheatable` in **13/13 paired lineages (12/12 strict + 1/1 approximate)** (median `+0.0468` BPB; non-Gemma range `+0.0177` to `+0.1381`; Gemma-4-it `+1.93–+1.98` BPB).
   - Post-training **improved** `C10_plain` in **12/13 paired lineages (11/12 strict + 1/1 approximate)** (median **`-0.1785` bits**, range `-0.2760` to `-0.0029`; the sole regression is `ling-lite-1.5` at `+0.0204`, which also has the lowest post-trained agentic score `Oct8 11.2%` / `OT-TBlite 1.0%`).
   - Inside Marin, `marin-snowball-base -> snowball-v0.2` improves `C10_plain` by `-0.2046` while degrading Paloma/Uncheatable (`+0.0282 / +0.0362`); `marin-mochi-base -> mochi-sft2-404731` improves `C10_plain` by `-0.0922` while degrading Paloma/Uncheatable (`+0.0136 / +0.0219`).
2. **Negative/mixed pre→post result for `base_C10_plain` vs `base_Uncheatable` across cross-lab base models**:
   - At the **base (pre-SFT)** stage, **`base_Uncheatable_macro_bpb` (`+0.8571 [+0.55, +0.98]` on `post_ot_tblite`, `+0.8407` on `post_tb2`, `+0.6429` on October `n=8`, `+0.7143` on December `n=6`) is the strongest single predictor of post-trained agentic scores** — beating both `base_Paloma` (`+0.6429` all-13, `+0.2571` Dec) and `base_C10_plain` (`+0.6538` all-13, `-0.0952` Oct, `+0.7143` Dec).
   - Across all 13 pairs, **`base_C10_plain` provides no clear evidence of incremental rank signal beyond `base_Uncheatable`** (`partial(base_C10_plain | base_Uncheatable) = -0.1098`, 95% CI `[-0.55, +0.74]`; `partial | both = -0.0785`, `[-0.69, +0.82]`; the wide interval does not rule out a modest contribution), whereas `partial(base_Uncheatable | base_C10_plain) = +0.7363` (`+0.6951 [+0.17, +1.00]` on October).
   - Where `base_C10_plain` *does* add signal at base stage: on the 6 larger December lineages (`n=6`), `base_C10_plain` cleanly beats `base_Paloma` (`+0.7143` vs `+0.2571`, `partial(base_C10_plain | base_Paloma) = +0.8390 [+0.40, +1.00]` — ranking `base-nemotron-3.5-super-vl` #1 and `marin-mochi-base` cleanly above `marin-snowball-base`, whereas `base_Paloma` over-ranks `base-trinity-large` #2).
   - **Important confound & next test**: our 13 base→post pairs come from different labs with wildly different post-training investments (`ΔC10_plain` ranges from `-0.276` on `nemotron-3.5-lightning` to `-0.003` on `trinity-large` and `+0.020` on `ling-lite-1.5`). Once post-training happens, `post_C10_plain` jumps to `+0.9429` (Dec `n=6`) and `+0.8132` (all-13 `ot-tblite`) while `post_Uncheatable` collapses. Testing whether `base_C10_plain` adds signal over `base_Uncheatable` when **holding the SFT/RL recipe fixed** requires a controlled Marin base-model scaling ladder (same SFT recipe applied to multiple base checkpoints).

- Decision and next action: close out Phase 3 with a clear two-regime operational recommendation:
  - **Pre-training / base-model scaling laws (pre→post)**: keep **Uncheatable-eval macro BPB** (`+0.857` across 13 lineages, ~40s/model) as the primary base-model predictor, NOT Paloma (`+0.257` Dec, `+0.643` all-13) and NOT `base_C10_plain` alone (`-0.110` partial given `base_Uncheatable`); only revisit `base_C10_plain` for pre-training scaling laws if a controlled fixed-SFT Marin ladder shows incremental signal beyond `base_Uncheatable`.
  - **Post-training checkpoint selection (SFT, RL, merges, cross-lab eval)**: replace raw-text perplexity (Paloma/Uncheatable invert within every recipe and degrade on 13/13 post-training transitions) with **`C10_plain`** for cross-family / pooled comparisons (`+0.9385` across 25 Marin+external December models, zero template offset) and **native-template no-think `C10`** for tight within-recipe RL sweeps (`+0.9301` Marin, `+0.8571` Mochi, `+0.6000` Mochi RL, `+0.800` `diag5`).

### 2026-12-29 23:10 UTC - Phase 4 Pre-Registration (`COORD-1820`): Resolving Close RL Checkpoints & Discrimination per GPU-Hour

- Question or hypothesis and reason for trying it: Phases 1–3 showed `C10` ranks broad post-training checkpoints well (`+0.930` Marin, `+0.923` Dec external, `+0.939` pooled `C10_plain`), but close RL checkpoints (e.g., Mochi's 5 RL arms separated by `0.004–0.010` bits on `C10`, unpaired `iSNR = 0.10`) sat inside unpaired item-sampling noise. This phase (`COORD-1820`) quantifies paired resolution against the December eval policy's own paired noise per GPU-hour and tests four cheap-to-expensive fixes on held-out adjacent RL pairs.
- Pre-registration commitment (frozen BEFORE any Phase 4 analysis or GPU scoring): `data/phase4_preregistration.json` in this commit locks:
  1. **Checkpoint sequences & adjacent/close RL pairs**:
     - Existing Mochi SFT/RL (`mochi-sft-400407`, `mochi-launch28` step 24, `mochi-105-control/treatment`, `mochi-115-treatment`, `mochi-launch27` step 50, plus `mochi-sft2-404731`) and Snowball SFT/RL (`0921-sft -> 1005-sft -> v0.1 -> arm-a -> v0.2`, plus exact serving null control `v0.2 vs v0.2-repeat` and close `v0.2` merges).
     - **Held-out multi-step Mochi RL trajectory (unseen in Phases 1–3)**: `mochi-sft-400407` (step 0) -> `big-mochi-rl-step105` -> `big-mochi-rl-step150` -> `big-mochi-rl-step200` (all 3 checkpoints verified present on S3 with complete `marin-2026-12-10` Agent-6 FineStore eval archives).
  2. **Step 1 — Quantify paired resolution & fair GPU-hour bar**: paired question delta vs paired SE (10,000 resamples) on `C10`, compared head-to-head against exact paired task-clustered `marin-2026-12-10` Agent-6 delta, paired SE, and exact GPU-hours from sealed FineStore `results/` & `record.json` archives. Primary fair-bar metrics: **minimum detectable RL-step delta at 80% power (`MDD_80%` in Agent-6 pp)**, **GPU-hours needed to detect a 1 pp / 2 pp RL step at 80% power**, and **Fisher information per GPU-hour** ($z^2 / \text{GPU-hr}_{\text{pair}}$).
  3. **Step 2 — Pre-registered fixes (cheapest first, strict holdout)**:
     - **2a) Paired continuous log-prob margins (zero GPU cost on existing 827 Qs + 1,500 all-steps Qs)**: `M0` (`C10` `zbits` baseline), `M1` (raw LL gold minus hardest distractor, `K=6`), `M2` (byte-normalized LL gold minus hardest distractor, `K=6`), `M3` (z-scored margin, `K=6`), `M4` (smooth log-sum-exp byte-LL margin, `K=6`), `M5` (`K=16` byte-LL hardest margin), `M6` (`K=16` `zbits`), `M7` (binary pick accuracy negative control), `M8/M9` (all 1,500 `early+mid+late` 5-domain questions).
     - **2b) IRT-style discriminative item selection / Fisher weighting (strict cross-pair & cross-family holdout)**: fit item discrimination $a_i = \text{Cov}(m_i, \text{Ag6})/\text{Var}(\text{Ag6})$ on Snowball -> test zero-shot on Mochi RL, and fit on `#105/#115/Launch27/28` -> test zero-shot on held-out `big-mochi-rl-step105/150/200` (plus leave-one-arm-out CV & `v0.2 vs v0.2-repeat` null check), testing `IRT_slope_top50`, `IRT_slope_top25`, `IRT_fisher_weighted`, and `Magnitude_top25_ablation`.
     - **2c) Bigger bank + power analysis**: exact analytical power curve $N_{80\%}(\Delta_{\text{Ag6}})$ for `0.5 / 1.0 / 2.0 / 3.0 pp`, PLUS an empirical **~4× bigger bank (`v4_bigbank`, ~3,200 `mid+late` 5-domain `K=6` hard questions, 13-gram decontaminated)** scored on Snowball RL + Mochi RL sequences to test empirical $1/\sqrt{N}$ SE scaling.
     - **2d) On-policy RL contexts (`v4_onpolicy`, ~1,000 Qs)**: built from Mochi RL's own training rollouts (`exports/run-records` `rollout_conversations` + `rollout_attempts`, 13-gram decontaminated against all 45 December evals) with both `2d_onpolicy_choice` (`mid+late` `K=6` hard) and `2d_onpolicy_group_contrast` (same-prompt GRPO pass-vs-fail continuation margin), scored on the Mochi RL sequence and compared per GPU-hour against off-policy `Muse-Spark-Open` contexts.
- Decision and next action: commit and publish this pre-registration on `#193`, then execute Step 1 + Fixes 2a/2b on existing data in-region while building `v4_bigbank` (2c) and `v4_onpolicy` (2d) and scoring the held-out `big-mochi-rl-step105/150/200` sequence.

### 2026-12-30 03:50 UTC - Phase 4 Results (`COORD-1820`): Resolving Close RL Checkpoints & Discrimination per GPU-Hour

- **Execution & sealed artifacts**:
  - **Exact paired December Agent-6 eval extraction** (`scripts/extract_december_eval_paired.py`, job `/<user>/amb193-p4-extract-dec-evals-v2` + `scripts/enrich_december_eval_finelog.py`): extracted per-task rewards paired on canonical `source_row` across all 6 benchmarks for **14 matched checkpoints (`84` FineStore archives**: 4 Snowball + 7 existing Mochi + **3 held-out `big-mochi-rl` checkpoints**: `step105` `35.09%`, `step150` `39.13%`, `step200` `36.33%`; `snowball-1005-sft` uses its authoritative `14.65%` campaign score from `data/december_scores.json` and is excluded from paired FineStore archives because the archived `packed-1005-eot` run belongs to a different checkpoint), enriched with exact Finelog `iris.controller_db__jobs` inference wall-clock GPU-hours (`109/110` unique inference & eval jobs matched across the 14 checkpoints: median **`68.9 H100-hr/ckpt`** = `137.7 H100-hr/pair` for Snowball; **`298.1 GB200-hr/ckpt`** = `596.2 GB200-hr/pair` for Mochi), archived in `data/phase4_december_eval_paired.json`.
  - **New Phase 4 banks built & 13-gram decontaminated against `marin-2026-12-10`**:
    - `v4_bigbank` (`scripts/build_phase4_bigbank.py`, `/<user>/amb193-p4-build-bigbank`): **3,200** `mid+late` decisive `K=6` hard questions (`640 × 5` real-env domains from `#155` `Muse-Spark-Open`), stored at `s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v4/bigbank` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2F%3Cuser%3E%2Fagentic-macro-bpb%2Fv4%2Fbigbank%2Fmanifest.json)) and mirrored to `marin-us-east-08a`.
    - `v4_onpolicy_choice` & `v4_onpolicy_group` (`scripts/build_phase4_onpolicy.py`, `/<user>/amb193-p4-build-onpolicy-v3`): built from Mochi RL's own training rollouts (`exports/run-records`, `dropped_contam=2` against `eval-arc-agi-2` & `olympiadbench`, zero Agent-6 overlap): **1,000** `K=6` hard on-policy choice questions (`677` shell, `205` SWE, `118` math/code) + **549** same-prompt GRPO pass-vs-fail continuation contrasts (`mean_choices=3.11`), stored at `s3://marin-us-east-08a/marin/users/<user>/agentic-macro-bpb/v4/onpolicy_choice` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2F%3Cuser%3E%2Fagentic-macro-bpb%2Fv4%2Fonpolicy_choice%2Fmanifest.json)) and `s3://marin-us-east-08a/marin/users/<user>/agentic-macro-bpb/v4/onpolicy_group` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2F%3Cuser%3E%2Fagentic-macro-bpb%2Fv4%2Fonpolicy_group%2Fmanifest.json)).
  - **11/11 Phase 4 GPU scoring jobs succeeded (`failed=0`)**: 3 held-out `big-mochi-rl-step105/150/200` checkpoints (scored on `v2` + `v4_bigbank` + `v4_onpolicy_choice` + `v4_onpolicy_group`), 4 existing Mochi checkpoints (`mochi-sft-400407`, `launch28`, `105-control`, `launch27`), and 4 Snowball checkpoints (`v0.1`, `arm-a`, `v0.2`, `v0.2-repeat`).
  - Final synthesis (`/<user>/amb193-p4-analyze-final-v2`, `10,000` paired bootstrap resamples): `s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v4/phase4_report.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2F%3Cuser%3E%2Fagentic-macro-bpb%2Fv4%2Fphase4_report.json)), archived in `data/phase4_report.json`.

#### Step 1 — Quantifying the Problem: Paired `C10` vs Paired December Agent-6 Eval (Same Shared Items)

Pairing `C10` across the exact same 827 shared items collapses its SE by **`14.2x–25.0x`** on Mochi RL (`18.8x` median on close RL-vs-RL, `22–25x` on adjacent `big-mochi-rl` steps) and **`9.6x`** on Snowball RLVR (`arm-a -> v0.2`). Meanwhile, the December Agent-6 eval suite itself only gains `1.3x–1.75x` from task pairing and has **`MDD_80% = 3.97–4.71 pp`** (`SE_paired = 1.42–1.68 pp`; only `1/9` Mochi close RL pairs reaches `|z| >= 2` on the ground-truth eval itself!):

| Comparison Group | Metric | Pair Cost (incl. startup) | Unpaired -> Paired VR | Median `MDD_80%` (Ag6 pp) | Sign Match | Mean `z^2` | Empirical `z^2 / GPU-hr` | Analytical `pp^-2 / GPU-hr` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mochi_close_rl_vs_rl` (`9` pairs) | **December Agent-6 Eval** | `596.2 GB200-hr` | `1.59x` | `4.30 pp` (`3.90–4.55`) | ground truth | `2.31` | `0.00387` | `0.00071` |
| `mochi_close_rl_vs_rl` (`9` pairs) | **Paired `C10` (`M0`, `827` Qs)** | **`8.90 GB200-hr`** | **`18.8x`** | **`1.38 pp`** (`1.06–1.74`) | `5/9` | `3.28` | **`0.369` (95x)** | **`0.460` (648x)** |
| `mochi_heldout_multistep` (`6` pairs) | **December Agent-6 Eval** | `596.2 GB200-hr` | `1.48x` | `4.71 pp` (`4.43–5.00`) | ground truth | `15.15` | `0.0254` | `0.00059` |
| `mochi_heldout_multistep` (`6` pairs) | **Paired `C10` (`M0`, `827` Qs)** | **`8.90 GB200-hr`** | **`16.4x`** | **`1.58 pp`** (`1.03–2.10`) | **`5/6`** | `23.67` | **`2.660` (105x)** | **`0.351` (595x)** |
| `snowball_arm-a -> v0.2` (`RLVR +1.03pp`) | **December Agent-6 Eval** | `137.7 H100-hr` | `1.39x` | `4.09 pp` (`z=+0.70`) | ground truth | `0.50` | `0.0036` | `0.0034` |
| `snowball_arm-a -> v0.2` (`RLVR +1.03pp`) | **Paired `C10` (`M0`, `827` Qs)** | **`1.27 H100-hr`** *(est.)* | **`9.64x`** | **`2.52 pp`** (`z=+6.59`) | **`1/1`** | `43.4` | **`34.1` (~9,500x)** | **`0.971` (286x)** |
| `snowball_v0.2 vs v0.2-repeat` *(null)* | **Paired `C10` (`M0`, `827` Qs)** | `1.27 H100-hr` | `14.98x` | `d=-0.0038 ± 0.0040` | `z=-0.95` (clean null) | `0.91` | — | — |

- **All-10 Mochi Spearman correlation (7 existing + 3 held-out `big-mochi-rl`)**: `M0_c10_zbits` reaches **`+0.9030`** (`M4_lse_margin_k6_byte` **`+0.9273`**, `M7_acc_k6` `+0.7212`).
- **Critical diagnosis — sampling noise is NOT the main failure mode once paired; systematic late-RL over-optimization bias IS**:
  - On held-out `big-mochi-rl`, `mochi-sft-400407` (`28.07%`) -> `step105` (`35.09%`, `+7.02 pp`, eval `z=+4.44`) -> `step150` (`39.13%`, `+4.05 pp`, eval `z=+2.42`) is resolved cleanly by paired `C10` (`z=+5.44`, **`z=+2.79`**, `MDD=1.03 pp` on `step105 -> 150`).
  - **However, on `step150 -> step200`**, live Agent-6 **regresses `-2.80 pp`** (`39.13% -> 36.33%`, eval `z=-1.58`), yet **EVERY single-step logprob proxy keeps rising** (`v2 C10` `z=+1.73`, `M4` `z=+2.35`, `IRT_fisher` `z=+2.19`, `v4_bigbank` `z=+6.12`, `v4_onpolicy_group` `z=+1.72`!). Similarly, on `mochi-115-treatment -> mochi-launch27` (`+1.91 pp` Ag6), `C10` drops (`z=-2.04`). Single-step teacher-forced prefixes do not see multi-turn rollout drift or late-RL reward-hacking regressions.

#### Step 2 — Head-to-Head Comparison of All Four Pre-Registered Fixes (2a, 2b, 2c, 2d)

| Fix & Variant | Bank / `N` | Pair Cost (`GB200-hr`) | Mochi `rho` | Mochi RL `MDD_80%` (sign) | Held-out `big-mochi-rl` `MDD_80%` (sign, `z^2`) | `big-mochi` `pp^-2 / GPU-hr` | Null `v0.2` repeat `z` | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Baseline: December Agent-6 Eval** | 6 evals | `596.2` | `1.000` | `4.30 pp` (truth) | `4.71 pp` (truth, `15.2`) | `0.00059` | — | Gold truth, noisy & 68x pricier |
| **Step 1: Paired `C10` (`M0_c10_zbits`)** | `v2` / `827` | `8.90` | `+0.903` *(10)* | `1.38 pp` (`5/9`) | `1.58 pp` (`5/6`, `23.7`) | `0.351` (**595x**) | `-0.95` | Pairing alone cuts SE `15–25x` |
| **2a: `M4_lse_margin_k6_byte`** | `v2` / `827` | `8.90` | `+0.927` *(10)* | **`1.05 pp`** (**`7/9`**) | **`1.03 pp`** (`5/6`, `25.6`) | `0.839` (**1,422x**) | `-2.39` | Wins on `v2`, **BUT inverts on `bigbank` (`-0.64`)!** |
| **2a: `M1` raw / `M5` K=16 / `M8` allsteps** | `v2` / `827–1500` | `8.9–17.0` | **`-0.43` to `-0.96`** | inverted | inverted (`0/6–3/6`) | — | `-2.46` | **REJECTED**: unstandardized margins invert under RL |
| **2a: `M7_acc_k6` *(negative control)*** | `v2` / `827` | `8.90` | `+0.721` *(10)* | `3.43 pp` (`3/9`) | `4.70 pp` (`5/6`, `1.5`) | `0.040` | `-2.57` | **REJECTED**: discrete pick-acc `3x` noisier |
| **2b: `IRT_slope_top50` *(SB->Mochi)*** | `v2` / `413` | `6.39` *(est.)* | `+0.857` *(7)* | **`0.99 pp`** (**`6/9`**) | **`1.05 pp`** (`5/6`, `38.2`) | **`1.116` (1,892x)** | **`-1.72`** | **WIN**: cross-family zero-shot, 2x fewer Qs |
| **2b: `IRT_slope_top50` *(Mochi->BigMochi)*** | `v2` / `413` | `6.39` *(est.)* | — | — | **`0.55 pp`** (`5/6`, `37.7`) | **`4.128` (~7,000x)** | **`+0.50`** | **BEST OVERALL**: `2.9x` tighter MDD zero-shot |
| **2b: `IRT_fisher_weighted` *(Mochi->BigMochi)*** | `v2` / `510` | `6.98` *(est.)* | — | — | **`0.57 pp`** (`5/6`, **`46.3`**) | **`3.497` (~5,900x)** | **`-0.21`** | **BEST OVERALL**: `step105->150` `z=+3.49`, clean null |
| **2b: `Magnitude_top25_ablation` *(control)*** | `v2` / `206` | `5.13` *(est.)* | `+0.714` *(7)* | `2.52 pp` (`5/9`) | `2.17–2.61 pp` (`5/6`, `9–13`) | `0.23–0.33` | `-0.58` | **DEGRADES**: direction-blind selection hurts |
| **2c: `v4_bigbank` `neg_zbits`** | `bigbank` / `3200` | `32.60` *(meas.)* | **`+0.929`** *(7)* | `1.62 pp` (`2/3`) | `2.80 pp` (`5/6`, `51.7`) | `0.031` (**52x**) | **`-0.72`** | `SE` drops `1.6–3.4x` (`1/sqrt(N)`), SB RLVR `MDD=0.30pp`, flatter Mochi slope |
| **2d: `v4_onpolicy_choice` `neg_zbits`** | `onpolicy` / `1000` | `10.47` *(meas.)* | **`-0.964`** *(7)* | inverted (`0/3`) | inverted (`1/6`, `z=-1.10` to `-5.85`) | — | `+0.51` | **DECISIVE NEGATIVE**: consistent with KL drift from early RL policy |
| **2d: `v4_onpolicy_group` `lse_margin_byte`** | `GRPO` / `549` | `4.84` *(meas.)* | **`+0.857`** *(7)* | `10.1 pp` (`1/3`) | `34.5 pp` (`5/6`, `1.72`) | `0.0014` | `-0.36` | Restores positive ranking (`+0.857`), `6–22x` weaker SNR |

*Calibration & cost provenance for the table above: `M0`, `2a`, and `2b` Mochi MDD slopes are fit on the 7 existing Mochi checkpoints (excluding held-out `big-mochi-rl-step105/150/200`; `Snowball -> Mochi` selects items on the 5 Snowball checkpoints with authoritative `snowball-1005-sft = 14.65%`). For the new Phase 4 banks (`v4_bigbank`, `v4_onpolicy_choice`, `v4_onpolicy_group`), held-out `big-mochi-rl` MDD is calibrated strictly on the 4 existing scored Mochi checkpoints (`mochi-sft-400407`, `mochi-launch28`, `mochi-105-control`, `mochi-launch27`, `slope_mochi_existing4`), while `Mochi rho` and close-RL MDD use all 7 scored Mochi checkpoints (`slope_mochi`, exact `fit_ids` stored in `data/phase4_report.json`). Pair costs marked `(est.)` scale measured `v2` scoring time linearly by candidate count plus fixed measured startup; costs marked `(meas.)` and December Agent-6 eval (`596.2 GB200-hr`) are directly measured.*

Key Phase 4 findings:
1. **Analytical power curve for Paired `C10` (`M0`) on Mochi `GB200` (`startup=3.88`, `scoring=5.02`, `total=8.90 GB200-hr/pair`)**:
   - `MDD_80% = 3.0 pp`: `177–231 Qs` (`5.0–5.3 GB200-hr/pair`)
   - `MDD_80% = 2.0 pp`: `397–520 Qs` (`6.3–7.0 GB200-hr/pair`)
   - `MDD_80% = 1.0 pp`: `1,585–2,077 Qs` (`13.5–16.5 GB200-hr/pair`, vs **~11,000 GB200-hr/pair** required for December Agent-6 evals to reach `1.0 pp` MDD!)
   - `MDD_80% = 0.5 pp`: `6,338–8,306 Qs` (`42.4–54.3 GB200-hr/pair`)
2. **Why `M0` (`neg_zbits`) beats unstandardized margins (`M4`, `M2`) in robustness**: although `M4_lse_margin_k6_byte` achieved the lowest `MDD` on `v2` (`1.03–1.05 pp`, `7/9` Mochi RL-vs-RL, `+0.927` all-10 Mochi), it showed `-2.39` repeat-serve drift on `v2` and **inverted sign (`rho=-0.643`) on `v4_bigbank`** (`3,200` Qs), whereas per-question z-standardized `neg_zbits` stayed monotone (`+0.929` on `v4_bigbank`, `+0.903` on `v2`) with clean null-control `z` (`-0.95`, `-0.72`). Mechanistic hypothesis: per-question z-standardization cancels policy-level logit-scale/entropy shifts during RL that can otherwise flip unstandardized margins across banks.
3. **Why Fix 2b (IRT discriminative selection) beats Fix 2c (naive bigger bank) per GPU-hour**: `v4_bigbank` empirically verified `1/sqrt(N)` SE scaling (`1.6x–3.4x` smaller SE across all 14 Marin pairs — median `1.95x` on held-out `big-mochi-rl` matching `sqrt(3200/827)=1.97x`, `2.4x–2.8x` on existing Mochi close RL & Snowball — with negligible multi-turn clustering penalty under the exact question-weighted cluster-robust estimator: `SE_cl = 0.001349` vs `SE_item = 0.001367` on `step150->200`, verified against whole-task cluster bootstrap for unequal task sizes in `test_phase4.py`) and drove Snowball RLVR `MDD` down to **`0.30 pp`** (`z=+10.20` on measured `3.22 H100-hr/pair`), but expanding into easier `#155` tasks flattened the Mochi slope (`0.00184` existing-4 / `0.00205` all-7 vs `0.00661/pp` on `v2`) at `3.7x` higher cost (measured `32.6` vs estimated `8.90 GB200-hr/pair`). By contrast, fitting IRT slopes on prior checkpoints and shrinking to the top 50% (`413` Qs) or Fisher-weighting (`510` Qs) cut held-out `big-mochi-rl` `MDD_80%` to **`0.55–0.57 pp`** at estimated **`6.39–6.98 GB200-hr/pair`** (conditional sampling-resolution estimates under a fixed OLS slope and proportional candidate-count cost scaling; **`~5,900–7,000x`** higher than December Agent-6 evals on Mochi GB200-hr; note `data/phase4_report.json` stores `gpu_hours_pair = 3.55 / 3.88` for IRT because `analyze_phase4.py` used the pooled Snowball+Mochi median timing there, whereas the table above uses Mochi's `16×GB200` `3.88 + 5.02*n/827` cost). Holdout scope note: `Mochi -> BigMochi` fits item slopes and the MDD conversion slope on the 7 existing Mochi checkpoints (which include `mochi-sft-400407`, endpoint `a` in 3 of the 6 held-out pairs); on the **3 wholly disjoint RL-vs-RL pairs** (`step105/150/200`, excluding `mochi-sft-400407`), held-out IRT `MDD_80%` is even tighter (`0.44 pp` `IRT_slope_top50`, `0.37 pp` `IRT_fisher_weighted`). For `Snowball -> Mochi`, item selection transfers cross-family zero-shot from the 5 Snowball checkpoints (using authoritative `snowball-1005-sft = 14.65%`, cutting Mochi close-RL `MDD_80%` to `0.99 pp` and held-out `big-mochi-rl` `MDD_80%` to `1.05 pp`) while the MDD conversion slope uses the 7 existing Mochi checkpoints.
4. **Why Fix 2d (on-policy RL contexts) failed — a sharp negative empirical finding**:
   - Using Mochi RL's own passed training rollouts as gold choices (`v4_onpolicy_choice`) **inverted sign (`rho=-0.964` all-7 / `-1.000` existing-4, `z=-1.10` to `-5.85` on `neg_zbits` and `-6.25` to `-7.44` on `lse_margin_byte` across held-out `big-mochi-rl`)**. Mechanistic hypothesis (consistent with the data, though KL distance was not directly regressed and bank domain mixes differ): as RL moves away from the earlier rollout-generating policy (`step 0 -> 105 -> 150 -> 200`), divergence from the source policy outweighs capability gains, whereas an off-policy stronger teacher (`Muse-Spark-Open 816B`) keeps gold actions ahead of the evolving RL policy.
   - Same-prompt GRPO pass-vs-fail contrasts (`v4_onpolicy_group`, 549 Qs) restored positive ranking (`rho=+0.857` all-7, `3/3` SFT->RL, `5/6` `big-mochi-rl`, consistent with same-prompt conditioning cancelling policy-drift offset) but suffered `6–22x` worse SNR (`MDD=10.1 pp` close RL / `34.5 pp` held-out on existing-4 calibration).

### Top-Cluster Robustness & Pretrained Base-Model Addendum (2026-12-30)

Motivated by `marin-logbooks#121` (comment `8228873195`, where held-out SFT loss separated undertrained from trained Snowball runs at $R^2 = 0.77$ overall, but fell to $\rho = -0.41$, `67%` pairs right, $R^2 = 0.22$ below `0.60` nats), we tested whether `#193`'s headline `C10` correlations — and base-model Paloma macro BPB — are similarly spread-driven using **existing `#193` data only** (`scripts/analyze_topcluster.py`, sealed report `data/topcluster_report.json`, 10,000 model bootstrap resamples, seed `20261230`; no new evals run). All correlations below are sign-oriented so **higher = better** (i.e., `-C10`, `-C10_plain`, `-Paloma`, `-Uncheatable`, `+GPQA`, `+SuperGPQA`).

#### 1. Pre-specified strong-cluster rules (fixed BEFORE viewing any `C10` or predictor values)

All cutoffs were locked strictly from ground-truth benchmark distributions (`agent_6_mean`, `all_23_mean`, `overlap_agent_2_mean = 0.5 * (ot_tblite + tb2)`, `oct_agent_8_mean`) prior to inspecting `C10`, `C10_plain`, `C12`, `GPQA`, `SuperGPQA`, or `Paloma`:

- **(a) 13 December external models (`agent_6_mean`, `23.02–73.60%`):** primary natural-gap rule **`agent_6_mean >= 50%`** (largest inter-model gap: `9.51 pp` between #8 `nemotron-3.5-super-vl-120b` `54.08%` and #9 `gemma-4-31b-it` `44.57%` → **`n = 8`**); sensitivity checks: strict top half **`n = 7`** (`>= 55%`) and `all_23_mean >= 50%` (largest `all_23` gap `7.92 pp` → **`n = 9`**).
- **(b) 25-model December pool (`agent_6_mean`, `7.05–73.60%`):** primary top-half rule **`n = 13`** (`agent_6_mean >= 33.5%`, identically all models with `all_23_mean >= 40%`, `33.57–73.60%`); sensitivity: above weak tail (`>= 28%`, `5.15 pp` gap, **`n = 19`**) and frontier **`n = 8`** (`>= 50%`).
- **(c) 38-model pool (`overlap_agent_2_mean`, `0.00–75.77%`) & October external (`n = 12` excl. `oct-qwen3-next-80b` harness failure):** primary top-half **`n = 19`** (`>= 34.35%`); sensitivity: above weak tail (`>= 20%`, **`n = 28`**), largest natural gap (`10.40 pp`, `>= 55%`, **`n = 8`**), and October external top half **`n = 6`** (`oct_agent_8_mean >= 34.0%`, `34.71–49.54%`).
- **(d) Inside Mochi and Snowball checkpoints:** Mochi full-23 (`n = 7`) → post-SFT1 (`n = 6`), RL-5 (`n = 5`, `29.53–33.57%`), top half (`n = 4`, `>= 30.7%`); Mochi Phase 4 expanded (`n = 10` incl. `big-mochi-rl-step105/150/200`) → post-SFT1 (`n = 9`), top half (`n = 5`, `>= 33.5%`); Snowball full-23 (`n = 5`) → trained cluster dropping undertrained `snowball-0921-sft` (`7.60 pp` gap, **`n = 4`**, `14.65–22.98%`); Snowball all-13 (`0.5 * (swebench-ml + ds-1000)`) → trained cluster dropping `snowball-0921-sft` and degraded `snowball-lean-100` (**`n = 11`**, `26.5–44.0%`).
- **(e) Base-model lineages (`13` Phase 3 base→post pairs):** December lineages (`n = 6`) → natural-gap `post_agent_6_mean >= 37%` (`8.97 pp` gap, **`n = 4`**) and top half (`n = 3`); October lineages (`n = 8` incl. `marin-snowball`) → trained `>= 20%` (`9.56 pp` gap, **`n = 6`**) and top half (`>= 29%`, **`n = 4`**); pooled 13 (`overlap_agent_2_mean`) → non-near-zero `>= 5%` (**`n = 11`**), top half (**`n = 7`**, `>= 25.78%`), and frontier (`>= 37%`, **`n = 5`**).

#### 2. Step 1 results: `C10` separates weak from strong models, but does NOT hold up as a proven ranker inside strong clusters

| Panel / Strong-Cluster Cut | Target (`range`) | `C10` ρ `[95% CI]` (pairs, $R^2$) | `C10_plain` ρ `[95% CI]` (pairs, $R^2$) | `GPQA` ρ `[95% CI]` (pairs, $R^2$) | `SuperGPQA` ρ `[95% CI]` (pairs, $R^2$) |
| --- | --- | --- | --- | --- | --- |
| **(a) Dec external all (`n=13`)** | Agent-6 (`23.0–73.6`) | **`+0.923`** `[+0.66,+1.00]` (`91.0%`, `0.90`) | `+0.857` `[+0.52,+0.98]` (`84.6%`, `0.54`) | **`+0.962`** `[+0.79,+1.00]` (`93.6%`, `0.67`) | `+0.714` `[+0.16,+0.97]` (`78.2%`, `0.51`) |
| **(a) Dec ext frontier `>=50%` (`n=8`)** | Agent-6 (`54.1–73.6`) | **`+0.691`** `[-0.11,+1.00]` (`78.6%`, `0.38`) | `+0.452` `[-0.33,+0.92]` (`64.3%`, `0.03`) | **`+0.976`** `[+0.79,+1.00]` (`96.4%`, `0.79`) | `+0.476` `[-0.42,+0.97]` (`67.9%`, `0.04`) |
| (a) Dec ext top half (`n=7`) | Agent-6 (`55.3–73.6`) | `+0.750` `[-0.13,+1.00]` (`81.0%`, `0.44`) | `+0.250` `[-0.81,+0.89]` (`57.1%`, `0.00`) | **`+1.000`** `[+1.00,+1.00]` (`100%`, `0.75`) | `+0.536` `[-0.43,+1.00]` (`71.4%`, `0.10`) |
| (a) Dec ext `all_23 >= 50%` (`n=9`) | Agent-6 (`44.6–73.6`) | `+0.783` `[+0.12,+1.00]` (`83.3%`, `0.64`) | `+0.617` `[-0.13,+0.95]` (`72.2%`, `0.12`) | **`+0.950`** `[+0.58,+1.00]` (`94.4%`, `0.82`) | `+0.350` `[-0.56,+0.91]` (`61.1%`, `0.00`) |
| **(b) Dec-25 pool all (`n=25`)** | Agent-6 (`7.1–73.6`) | `+0.758` `[+0.51,+0.90]` (`79.7%`, `0.54`) | **`+0.939`** `[+0.84,+0.97]` (`90.0%`, `0.70`) | `+0.827` `[+0.54,+0.96]` (`84.7%`, `0.77`) | `+0.915` `[+0.78,+0.97]` (`88.3%`, `0.77`) |
| **(b) Dec-25 top half (`n=13`, `all23>=40%`)** | Agent-6 (`33.6–73.6`) | `+0.698` `[+0.17,+0.97]` (`78.2%`, `0.50`) | `+0.841` `[+0.51,+0.97]` (`83.3%`, `0.37`) | **`+0.956`** `[+0.77,+1.00]` (`93.6%`, `0.73`) | `+0.703` `[+0.14,+0.97]` (`78.2%`, `0.50`) |
| **(c) Pool-38 all (`n=38`)** | Overlap-2 (`0.0–75.8`) | `+0.655` `[+0.38,+0.84]` (`75.4%`, `0.42`) | `+0.800` `[+0.55,+0.95]` (`83.6%`, `0.55`) | **`+0.859`** `[+0.68,+0.95]` (`85.8%`, `0.65`) | `+0.894` (`n=25`, `87.7%`, `0.75`) |
| **(c) Pool-38 top half (`n=19`)** | Overlap-2 (`34.4–75.8`) | **`+0.489`** `[+0.01,+0.81]` (`67.8%`, `0.25`) | `+0.842` `[+0.64,+0.93]` (`82.5%`, `0.41`) | **`+0.953`** `[+0.80,+0.99]` (`92.4%`, `0.71`) | `+0.793` (`n=15`, `84.8%`, `0.62`) |
| (c) Pool-38 frontier `>=55%` (`n=8`) | Overlap-2 (`59.6–75.8`) | `+0.524` `[-0.34,+0.97]` (`67.9%`, `0.35`) | `+0.286` `[-0.63,+0.70]` (`53.6%`, `0.01`) | **`+0.952`** `[+0.62,+1.00]` (`92.9%`, `0.53`) | `+0.381` `[-0.52,+1.00]` (`71.4%`, `0.01`) |
| (c) Oct external top half (`n=6`) | Oct-8 (`34.7–49.5`) | **`-0.371`** `[-1.00,+0.80]` (`40.0%`, `0.12`) | `+0.600` `[-0.64,+1.00]` (`73.3%`, `0.19`) | **`+1.000`** `[+1.00,+1.00]` (`100%`, `0.57`) | — |
| **(d) Mochi full-23 all (`n=7`)** | Agent-6 (`28.2–38.0`) | `+0.857` `[+0.17,+1.00]` (`85.7%`, `0.78`) | `+0.393` `[-0.65,+1.00]` (`66.7%`, `0.64`) | `+0.236` `[-0.70,+0.89]` (`57.1%`, `0.01`) | **`+0.893`** `[+0.41,+1.00]` (`90.5%`, `0.89`) |
| **(d) Mochi RL-5 (`n=5`)** | Agent-6 (`29.5–33.6`) | `+0.600` `[-1.00,+1.00]` (`70.0%`, `0.13`) | `0.000` `[-1.00,+1.00]` (`50.0%`, `0.04`) | `+0.462` `[-1.00,+1.00]` (`65.0%`, `0.14`) | `+0.700` `[-0.88,+1.00]` (`80.0%`, `0.64`) |
| (d) Mochi full-23 top half (`n=4`) | Agent-6 (`30.8–38.0`) | `+0.200` `[-1.00,+1.00]` (`50.0%`, `0.81`) | `+0.400` `[-1.00,+1.00]` (`66.7%`, `0.70`) | `-0.800` `[-1.00,+1.00]` (`16.7%`, `0.58`) | **`+1.000`** `[+1.00,+1.00]` (`100%`, `0.94`) |
| (d) Mochi Ph4 post-SFT1 (`n=9`) / top-5 (`n=5`) | Ph4 Ag6 (`29.3–39.1` / `33.6–39.1`) | `M0`: `+0.867` `[+0.46,+1.00]` (`83.3%`) / **`+0.700` `[-0.77,+1.00]`** (`80.0%`) | — | — | — |
| **(d) Snowball full-23 trained (`n=4`)** | Agent-6 (`14.7–23.0`) | **`+1.000`** (`6/6`, `0.83`) | **`+1.000`** (`6/6`, `0.92`) | `-0.400` (`33.3%`, `0.16`) | `+0.200` (`50.0%`, `0.33`) |
| **(d) Snowball trained-11 (`n=11`)** | SWE+DS (`26.5–44.0`) | `+0.615` `[-0.07,+0.92]` (`70.4%`, `0.52`) | **`+0.715`** `[+0.12,+0.96]` (`77.8%`, `0.66`) | `-0.048` `[-0.74,+0.76]` (`48.1%`, `0.03`) | `+0.200` (`n=4`, `50.0%`) |

- **Leave-weakest-$k$-out curves (`C10` vs `GPQA`):**
  - **13 Dec external (`k=0..9`):** `C10` drops monotonically as the weakest 5 models are removed (`+0.923 → +0.909 → +0.882 → +0.842 → +0.783 → +0.691` at `n=8`, `R²: 0.90 → 0.38`, CI crossing 0), while `C10_plain` collapses (`+0.857 → +0.452` at `n=8` → `+0.143` at `n=6` → `-0.500` at `n=5`). At `n=6..4` (`>= 58.5%`), `C10` rebounds (`+0.943` / `+0.900` / `+1.000`) because it orders the top 3 (`inkling-2-small`, `glm-5.3-flash`, `mistral-large-4`) cleanly, while 7 of the 8 frontier models sit in a compressed `0.047`-zbit band (`2.6375–2.6850`) where `muse-glimmer-30b` (#7 Ag6) jumps to #4 `C10` and `beam-1.0` (#4 Ag6) falls to #7 `C10`. Meanwhile **`GPQA` stays at `+0.950–+1.000` at every single $k$ (`27/28` at `n=8`, `21/21` at `n=7`)**.
  - **25-model Dec pool (`k=0..20`):** `C10` hovers at `+0.758 → +0.710` (`k=4`) → `+0.646` (`k=10`) → `+0.698` (`k=12, n=13`) → dips to **`+0.503` (`71.1%`) at `k=15` (`n=10`)** where in-domain `mochi-sft2-404731` outscores stronger externals on templated `C10`. `GPQA` climbs from `+0.827` (`k=0`, hurt by Marin checkpoints) to **`+0.956` (`k=12, n=13`) and `+1.000` (`k=18..20`)**.
  - **38-model pool (`k=0..32`):** `C10` drops from `+0.655` (`k=0`) to **`+0.489` (`67.8%`, `R²=0.25`) at `k=19` (`n=19`)** — matching `#121`'s `67%` pairs right — while `GPQA` climbs from `+0.859` to **`+0.953` (`92.4%`) at `k=19`** and `+0.952` at `k=30` (`n=8`).

#### 3. Step 2 results: Supplementary signals inside strong clusters — sharp cross-family vs within-family split

| Candidate Signal | Dec Frontier (`n=8`, `54–74%`) | Dec-25 Top Half (`n=13`, `34–74%`) | Mochi RL-5 / Ph4 Top-5 (`n=5`) | Snowball Trained-11 (`n=11`) | Measured / Relative Cost |
| --- | --- | --- | --- | --- | --- |
| **`C10` (zbits)** | `+0.691` `[-0.11,+1.00]` (`78.6%`) | `+0.698` `[+0.17,+0.97]` (`78.2%`) | `+0.600` (`70%`) / `M0 +0.700` (`80%`) | `+0.615` `[-0.07,+0.92]` (`70.4%`) | `~0.45 H100-hr` (Snowball) / `4.45 GB200-hr` (Mochi est.); median `4.96 GPU-hr` full `v2` |
| **`C10_plain` (zbits)** | `+0.452` `[-0.33,+0.92]` (`64.3%`) | `+0.841` `[+0.51,+0.97]` (`83.3%`) | `0.000` (`50%`) | **`+0.715`** `[+0.12,+0.96]` (`77.8%`) | Median `0.72 GPU-hr` scoring (`2.19 GPU-hr` total incl. ppl + startup) |
| **`C12` (`k=16` harder distractors)** | **`-0.762`** `[-1.00,+0.06]` (`17.9%`) | `+0.121` `[-0.56,+0.69]` (`52.6%`) | `+0.600` (`70%`) / `M5 -0.900` (`10%`) | `+0.474` `[-0.27,+0.94]` (`68.5%`) | Same `v2` run (`~4.96 GPU-hr` median); **fails / inverts** on strong models (saturates `0.790–0.805`) |
| **Best per-domain `C10`** | `long_ctx +0.476` `[-0.37,+0.97]` | `long_ctx +0.698` `[+0.15,+0.95]` | `terminal +1.000` on Mochi-7 | — | Subset of `C10` (~20% scoring); no single domain rescues frontier `n=8` |
| **Choice acc vs margin** | `C10p_acc +0.309` (`60.7%`) | `C10p_acc +0.786` (`80.8%`) | `M4 lse-margin +0.900` (`n=9`) / `+0.700` (`n=5`) | `p1_acc_norm +0.779` `[+0.24,+0.98]` (`81.5%`) | Zero extra GPU cost; unstandardized margins risk RL sign inversion (Phase 4) |
| **Length-norm trace BPB (Ph1 A/B)** | — | — | Inverts on Mochi (`-0.86` to `-0.93`) | `whole_bpb +0.214` (`61.1%`) | Fails within recipes |
| **Pretrain / replay loss (`Paloma` / `Uncheatable` & subsets)** | `Pal +0.333` (`57%`), `Unch +0.357` (`61%`), `Unch-Py +0.500` (`64%`) | `Pal +0.148` (`55%`), `Unch +0.269` (`59%`), `Unch-Py +0.451` (`65%`) | Inverts (`-0.20` to `-0.89`) | `Pal +0.091` (`56%`), `Unch +0.009` (`52%`) | `0.09 GPU-hr` scoring (median); weak on frontier, **inverts** within recipes (matching `#121`) |
| **`GPQA-Diamond`** | **`+0.976`** `[+0.79,+1.00]` (`96.4%`, `27/28`) | **`+0.956`** `[+0.77,+1.00]` (`93.6%`) | **`+0.462`** (`65%`) / Mochi-7 `+0.236` (`57%`) | **`-0.048`** (`48.1%`) | 198 single-turn MCQ Qs (not separately timed in `#193` Finelog; far cheaper than 69–298 GPU-hr Agent-6) |
| **`SuperGPQA-2500`** | `+0.476` `[-0.42,+0.97]` (`67.9%`) | `+0.703` `[+0.14,+0.97]` (`78.2%`) | `+0.700` (`80%`), Mochi-7 **`+0.893`**, top-4 **`+1.000`** | `+0.200` (`n=4`, `50%`) | 2,500 MCQ Qs (~12.6× GPQA items; not separately timed in `#193`) |
| **`ARC-AGI-2` / `LongBench-v2`** | **`+0.809`** (`82.1%`) / **`+0.762`** (`78.6%`) | **`+0.918`** (`89.1%`) / **`+0.845`** (`84.0%`) | LCB `+0.600` (`70%`), Mochi-7 `+0.857` | LCB `+0.200` (`n=4`) | Generative evals (not separately timed in `#193`) |
| **Two-stage: `C10_plain` gate → `GPQA`** | `100%` (`8/8`) frontier recall, **`0.00 pp`** regret, **`+0.976`** (`96.4%`) on survivors, **`+0.978`** full-13 | `84.6%` (`11/13`) top-half recall, **`0.00 pp`** regret, **`+0.938`** (`91.7%`) survivors, **`+0.944`** full-25 | Fails within Marin (`GPQA` fails within family) | Fails within Marin | `C10_plain` on all + `GPQA` on top 50% only (`C10` gate gets `100%` recall on Dec-13, `76.9%` on Dec-25 due to Mochi template boost) |
| **Rank-avg(`C10` + `GPQA`)** | **`+0.905`** `[+0.41,+1.00]` (`89.3%`, `R²=0.87`) | **`+0.933`** `[+0.72,+1.00]` (`90.4%`, `R²=0.83`) | — | — | Zero fitted parameters; combines cheap filter + frontier ranker |

- **Plain-spoken bottom line on Step 2:**
  - **Cross-family frontier screening:** `C10` (or `C10_plain`, avoiding template bias) is an excellent cheap **first-stage filter** (`100%` `8/8` recall of the December frontier, `84.6%` top-half recall on Dec-25 and `84.2%` on Pool-38), after which **`GPQA-Diamond`** cleanly ranks the strong external survivors (`96.4%` pairs right, `0.00 pp` top-1 regret, `ρ = +0.976 [+0.79, +1.00]`). Neither `C12` (inverts to `-0.762`), per-domain `C10`, choice accuracy, nor Paloma/Uncheatable pretrain loss rescues frontier ranking.
  - **Within-family close post-training / RL sweeps:** `GPQA-Diamond` fails (`+0.236` Mochi-7, `-0.048` Snowball-11) because 198 items lack resolution for small post-training steps. `SuperGPQA-2500` (`+0.893` Mochi-7, `6/6` top-4) and paired IRT-weighted `C10` (`MDD_80% = 0.55–0.57 pp` at `6.39–6.98 GB200-hr/pair` vs `596.2 GB200-hr/pair` Agent-6) remain the strongest existing options inside Mochi, **but inside the narrowest 4–5 checkpoint RL clusters (`mochi_rl5`, `mochi_p4_top_half_n5`), NO existing proxy has a 95% rank-correlation CI excluding 0** (both because `n = 4–5` has tiny rank power and because Agent-6 itself has `1.4–2.1 pp` paired SE across a `4–5 pp` range).
  - **What new data would decide it:** (1) `n >= 20–25` frontier models (`>= 50%` Agent-6) or `n >= 15–20` strong within-family RL checkpoints with multi-seed Agent-6 ground truth; (2) a frontier-difficulty choice bank built from tasks where `> 50%` Agent-6 models still err, testing whether zero-CoT logprobs have an intrinsic ceiling once test-time thinking dominates; and (3) directly measured GPU-hours for `GPQA-Diamond` and `SuperGPQA-2500` on Marin checkpoints.

#### 4. Step 3 results: Does Paloma macro BPB distinguish PRETRAINED (base) models inside the strong cluster?

**No — on `#193`'s existing base-checkpoint data (13 lineages: 6 December, 8 October incl. `marin-snowball`), base Paloma macro BPB collapses to chance (`ρ = -0.07` to `0.00`, `50–52%` pairs right) once the weak tail is removed.**

| Base-Lineage Panel / Strong Cut | Target (`range`) | `Base Paloma` ρ `[95% CI]` (pairs, $R^2$) | `Base Uncheatable` ρ `[95% CI]` (pairs, $R^2$) | `Base C10_plain` ρ `[95% CI]` (pairs, $R^2$) |
| --- | --- | --- | --- | --- |
| **Pooled all (`n=13`)** | Overlap-2 (`0.7–61.0`) | `+0.643` `[+0.19,+0.90]` (`74.4%`, `0.31`) | **`+0.857`** `[+0.56,+0.98]` (`84.6%`, `0.69`) | `+0.654` `[+0.17,+0.94]` (`75.6%`, `0.47`) |
| Pooled excl. near-zero `>=5%` (`n=11`) | Overlap-2 (`12.5–61.0`) | `+0.491` `[-0.04,+0.85]` (`67.3%`, `0.12`) | **`+0.764`** `[+0.36,+0.94]` (`78.2%`, `0.50`) | `+0.709` `[+0.20,+0.97]` (`78.2%`, `0.57`) |
| **Pooled top half (`n=7`, `>=25.8%`)** | Overlap-2 (`25.8–61.0`) | **`-0.071`** `[-0.76,+1.00]` (`52.4%`, `0.01`) | `+0.464` `[-0.56,+1.00]` (`66.7%`, `0.17`) | `+0.321` `[-0.65,+1.00]` (`66.7%`, `0.26`) |
| Pooled frontier `>=37%` (`n=5`) | Overlap-2 (`37.3–61.0`) | `-0.100` `[-1.00,+1.00]` (`50.0%`, `0.09`) | `-0.100` `[-1.00,+1.00]` (`50.0%`, `0.00`) | `+0.400` `[-1.00,+1.00]` (`70.0%`, `0.30`) |
| **Dec base all (`n=6`)** | Post Agent-6 (`23.0–54.1`) | `+0.257` `[-0.81,+1.00]` (`60.0%`, `0.01`) | `+0.714` `[-0.23,+1.00]` (`80.0%`, `0.34`) | `+0.714` `[-0.23,+1.00]` (`80.0%`, `0.49`) |
| **Dec base strong gap `>=37%` (`n=4`)** | Post Agent-6 (`37.2–54.1`) | **`0.000`** `[-1.00,+1.00]` (`50.0%`, `0.18`) | `0.000` `[-1.00,+1.00]` (`50.0%`, `0.10`) | `+0.800` `[-1.00,+1.00]` (`83.3%`, `0.37`) |
| Dec base strong gap `>=37%` (`n=4`) | Post All-23 (`42.4–55.1`) | `-0.400` `[-1.00,+1.00]` (`33.3%`, `0.55`) | `-0.400` `[-1.00,+1.00]` (`33.3%`, `0.53`) | `+0.400` `[-1.00,+1.00]` (`66.7%`, `0.03`) |
| **Oct base all (`n=8`)** | Post Oct-8 (`11.2–42.5`) | `+0.214` `[-0.64,+0.93]` (`60.7%`, `0.13`) | `+0.643` `[-0.14,+1.00]` (`78.6%`, `0.65`) | `-0.095` `[-0.93,+0.85]` (`46.4%`, `0.00`) |
| **Oct base trained `>=20%` (`n=6`)** | Post Oct-8 (`22.2–42.5`) | **`-0.429`** `[-1.00,+1.00]` (`40.0%`, `0.14`) | `+0.143` `[-0.80,+1.00]` (`60.0%`, `0.07`) | `-0.029` `[-1.00,+1.00]` (`46.7%`, `0.02`) |
| Oct base top half `>=29%` (`n=4`) | Post Oct-8 (`29.4–42.5`) | `+0.800` `[-1.00,+1.00]` (`83.3%`, `0.66`) | `+1.000` (`6/6`, `0.75`) | `+0.400` `[-1.00,+1.00]` (`66.7%`, `0.43`) |

- **How far is this question answerable with `#193`'s data?**
  1. **Answerable in the negative for cross-lab base comparison:** Paloma's `+0.643` across all 13 base lineages is driven by the weak tail (`ling-lite-1.5` `0.878 bpb` / `0.69%`, `trinity-mini` `0.832 bpb` / `2.00%`). Once those two are dropped (`n=11`), Paloma loses significance (`+0.491 [-0.04, +0.85]`, `R²=0.12`), and inside the top 7 (`n=7`) it is pure chance (`-0.071`, `52.4%`) because `marin-mochi-base` (`0.703 bpb`) and `base-trinity-large` (`0.726 bpb`) beat `base-nemotron-3.5-super-vl-120b` (`0.773 bpb`) and `base-gemma-4-31b` (`0.783 bpb`) on Paloma while trailing by `16–26 pp` downstream. `Base Uncheatable` (post-cutoff text) is consistently stronger than Paloma (`+0.857` all-13, `+0.764` on `n=11`) but also loses statistical significance inside the top 7 (`+0.464 [-0.56, +1.00]`, `66.7%`).
  2. **NOT answerable for controlled same-recipe pretraining decisions:** `#193` has only `n=4–7` strong base lineages and compares each base model against *its own lab's* post-training release (confounding base capability with post-training recipe/RL budget). Deciding whether Paloma or Uncheatable ranks strong base checkpoints *within a fixed pretraining program* requires evaluating `>= 10–15` strong base checkpoints under one fixed SFT+RL recipe.

### Mochiko Ladder (`d512–d1536` × 5 Stages + Mochi Anchors): Paloma, Uncheatable & `C10_plain` (2026-12-30)

To test Paloma macro BPB and `C10_plain` on a controlled single-lineage ladder trained through every Mochi stage (`4K → 16K → 65K → 262K → SFT at 262K`, `marin#13190`, `logbooks#67`), we inventoried existing artifacts and scored all **20/20** already-exported Mochiko HF-BF16 checkpoints (`d512, d768, d1024, d1536 × ctx4k, ctx16k, ctx65k, ctx262k, sft`) on our exact Phase 3 suite (`Paloma` 16 subsets + `Uncheatable` 7 subsets + `C10_plain` at both matched 4K and Phase-3 16K windows) in **`6.06 H100-hours` total** (`1× H100` each on `cw-us-east-02a`, `INTERACTIVE` priority, zero retries; scripts: `scripts/score_mochiko.py`, `scripts/launch_mochiko_fleet.py`, `scripts/analyze_mochiko.py`; sealed report: `data/mochiko_report.json`).

#### 1. Inventory of existing vs newly scored Mochiko data

- **Checkpoints (`20` exported HF-BF16 + `2` Mochi `d6144` Phase 3 anchors):** all 20 seed-0 Mochiko checkpoints live at `s3://marin-us-east-02a/marin/exports/grug/mochiko/<size>-<stage>-step<N>/hf-bf16` (`d512`: steps `3930/5083/5267/5300/5384`; `d768`: `11420/14769/15303/15398/15642`; `d1024`: `30552/39512/40941/41195/41848`; `d1536`: `90767/117386/121631/122385/124326`; `d2048` has no Mix25 4K/SFT export — only `#169` long-context ablations).
- **Previously existing losses:** Levanter Paloma at `ctx4k` only (`marin#9126`: `d768=1.0793`, `d1024=0.9952`, `d1536=0.9184`); **zero** Paloma on `ctx16k/65k/262k/sft`, **zero** Uncheatable, **zero** `C10`/`C10_plain`. Our Phase 3 vLLM Paloma scorer matches `#9126` within `0.001–0.004 bpb` (`1.0830 / 0.9941 / 0.9141`).
- **Existing downstream evals (`logbooks#67`, zero new agentic evals run):**
  - **FLOORED at `d512–d1536`:** OlympiadBench unhinted completion (`H=0`: `0.005–0.046` vs Mochi `0.378` base / `0.419` SFT), OlympiadBench chat (`0.009–0.022` on `d512–d1024`, lifting only at `d1536 = 0.130` vs Mochi `0.607`), SWE-bench Pro Patch-Match exact match (`0.000` below `H=1` at `d1024`), and Next-Action exact match (`0.001–0.010`).
  - **NOT floored at `d512–d1536`:** OlympiadBench hinted `masking_auc` (`0.060–0.281`, `H=1`: `0.145–0.699`), `truncation_auc` (`0.007–0.127`, near floor only at `d512`), Next-Action Token F1 on SFT (`0.228 → 0.263 → 0.282 → 0.309 → 0.418`), and SWE-PreTrain `AgenticBPB` (`0.374 → 0.066` across `4K base`, `65K LCE`, `65K SFT`, `Mochi base`, `Mochi-SFT`).

#### 2. Complete `4 × 5` Mochiko + Mochi `d6144` table (`data/mochiko_report.json`)

| Rung | Stage | `Paloma` BPB | `Uncheatable` BPB | `C10_plain@4k` | `C10_plain@16k` | Olymp `H=0` *(floored)* | Olymp `mask_auc` | `NAF1` *(65K-SFT twin)* | `AgenticBPB@65K` | `H100-hr` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `d512` | `ctx4k` / `16k` / `65k` / `262k` | `1.1938` / `1.1828` / `1.1826` / `1.1850` | `0.8566` / `0.8455` / `0.8450` / `0.8468` | `3.1273` / `3.1181` / `3.1124` / `3.1092` | — / `3.4609` / `3.4636` / `3.4601` | `0.006` (`4k`/`65k`) | `0.0649` (`4k`) / `0.0601` (`65k`) | — | `0.3736` (`4k`) / `0.3042` (`65k`) | `1.05` |
| `d512` | **`sft`** | `1.1925` *(+0.0075 worse)* | `0.8525` *(+0.0058 worse)* | `3.0937` *(-0.0155 better)* | **`3.4430`** *(-0.0171 better)* | `0.005` | `0.0623` | `0.228` | `0.2759` | `0.29` |
| `d768` | `ctx4k` / `16k` / `65k` / `262k` | `1.0830` / `1.0733` / `1.0733` / `1.0741` | `0.7503` / `0.7408` / `0.7406` / `0.7414` | `3.0730` / `3.0712` / `3.0661` / `3.0744` | — / `3.4019` / `3.4027` / `3.4077` | `0.012` / `0.011` | `0.1095` / `0.1066` | — | `0.3056` / `0.2429` | `1.31` |
| `d768` | **`sft`** | `1.0781` *(+0.0040 worse)* | `0.7445` *(+0.0030 worse)* | `3.0577` *(-0.0167 better)* | **`3.3666`** *(-0.0411 better)* | `0.009` | `0.0870` | `0.263` | `0.2116` | `0.37` |
| `d1024` | `ctx4k` / `16k` / `65k` / `262k` | `0.9941` / `0.9848` / `0.9846` / `0.9858` | `0.6714` / `0.6628` / `0.6626` / `0.6634` | `3.0093` / `3.0226` / `3.0289` / `3.0219` | — / `3.3484` / `3.3543` / `3.3601` | `0.017` / `0.017` | `0.1276` / `0.1424` | — | `0.2455` / `0.1851` | `1.08` |
| `d1024` | **`sft`** | `0.9887` *(+0.0029 worse)* | `0.6655` *(+0.0021 worse)* | `3.0138` *(-0.0081 better)* | **`3.3190`** *(-0.0411 better)* | `0.014` | `0.1261` | `0.282` | `0.1585` | `0.31` |
| `d1536` | `ctx4k` / `16k` / `65k` / `262k` | `0.9141` / `0.9051` / `0.9053` / `0.9066` | `0.6008` / `0.5932` / `0.5933` / `0.5945` | `2.9334` / `2.9328` / `2.9266` / `2.9324` | — / `3.2254` / `3.2212` / `3.2293` | `0.035` / `0.042` | `0.2636` / `0.2785` | — | `0.2398` / `0.1491` | `1.31` |
| `d1536` | **`sft`** | `0.9103` *(+0.0038 worse)* | `0.5977` *(+0.0032 worse)* | `2.9266` *(-0.0058 better)* | **`3.1887`** *(-0.0406 better)* | `0.046` | `0.2811` | `0.309` | `0.1239` | `0.35` |
| `d6144` | `ctx262k` *(Mochi base)* | `0.7030` | `0.4598` | — | `2.8906` | `0.378` | — | — | `0.0809` | Ph3 |
| `d6144` | **`sft`** *(Mochi-SFT)* | `0.7048` *(+0.0017 worse)* | `0.4604` *(+0.0006 worse)* | — | **`2.8294`** *(-0.0613 better)* | `0.419` *(chat `0.607`)* | — | `0.418` | `0.0660` | Ph3 |

#### 3. Verdict: Rungs vs Stages

1. **Across rungs at any fixed stage (`d512 → d768 → d1024 → d1536 → d6144`):** **BOTH `Paloma`/`Uncheatable` AND `C10_plain` rank every rung with `ρ = +1.000` (`100%` pairs: `6/6` on 4 Mochikos, `10/10` incl. Mochi)** against width, `masking_auc`, `Next-Action F1`, and `AgenticBPB`. Within a single fixed architecture/tokenizer/data mix spanning `~5.3` decades of compute, Paloma tracks scale cleanly (showing our earlier cross-lab strong-base failure `ρ = -0.07` is caused by cross-lab corpus/tokenizer/post-training confounding rather than a breakdown of same-recipe scaling).
2. **Across stages at fixed width (`ctx4k → ctx16k → ctx65k → ctx262k → sft`):**
   - **`ctx4k → ctx16k` (LR decay + 29% extra pretrain tokens):** `Paloma` and `Uncheatable` improve cleanly on `4/4` rungs (`-0.0090` to `-0.0110 bpb`).
   - **`ctx65k → ctx262k` (4× >65K long-context mix):** `Paloma` and `Uncheatable` (scored at 4K) slightly worsen on `4/4` rungs (`+0.0008` to `+0.0024 bpb`), and `C10_plain@16k` is flat/slightly worse (`+0.005` to `+0.008` on `d768–d1536`) because 16K prompts do not exercise 262K retrieval.
   - **`ctx262k → sft` (the decisive post-training transition):** **`Paloma` and `Uncheatable` INVERT on `5/5` rungs (`100%`)**, worsening by `+0.0017` to `+0.0075 bpb` (`Paloma`) and `+0.0006` to `+0.0058 bpb` (`Uncheatable`) on every width from `d512` to `d6144`. Conversely, **`C10_plain@16k` improves on `5/5` rungs (`100%`)** with SFT gains growing with scale (`-0.017 → -0.041 → -0.041 → -0.041 → -0.061` zbits), and `C10_plain@4k` improves on `4/4` Mochiko rungs (`-0.006` to `-0.017` zbits).
3. **Pooled rung × stage ranking against non-floored targets:** Against agentic `AgenticBPB@65K`, across `LCE65K + SFT` (`n=8` Mochiko; `n=10` incl. Mochi), **`C10_plain@16k` achieves `ρ = +1.000` (`28/28` and `45/45` pairs right, $R^2 = 0.89 / 0.83$)**, whereas `Paloma` and `Uncheatable` drop to `+0.905` (`24/28`, missing **all `4/4` within-rung `LCE → SFT` pairs**) and `+0.916` (`79/91` on `n=14`). Against completion-format OlympiadBench `masking_auc` (`n=12`), both `Paloma` (`+0.937`, `89.4%`) and `C10_plain@4k/16k` (`+0.930` / `+0.952`, `89.4%` / `92.9%`) track scale strongly (completion-format OlympiadBench itself slightly dips on SFT at `d768/d1024` due to chat-format shift, while rising strongly in chat format at `d1536` and Mochi).

### Multi-Band Agentic Eval Design & Pilot Plan (COORD-1900, Design Only — No Launches)

*Status: proposed design + pilot plan awaiting user approval. Nothing in this section has been launched.*

To connect small post-training ladders (`Mochiko d512–d1536`, `d2048` when ready) all the way to realistic frontier agentic evals without floor/ceiling collapse, we decouple **Planning** ("does the model know what to do?") from **Interface** ("can it express the action in the real harness format?") across three stitched difficulty bands, paired with an adversarial ablation and a hinted GPQA-Diamond non-agentic counterpart.

#### Architecture & Resource Plan (A–F)

| Component | Tasks & Source Traces | Scorer / Judge & Harness | Model Panel | Est. GPU-hr & Judge Cost |
| --- | --- | --- | --- | --- |
| **A1. Planning — Low** *(pseudo-harness)* | **150 gold traces** (`30 × 5` domains, `~6–10` decisive steps/trace ≈ `1,000` steps) reused from `#193` `v1`/`v2` decontaminated `#155` passed traces (`Muse-Spark-Open` + multi-teacher passes where available). Model outputs next step in plain prose; match → feed gold observation and continue; miss → stop; score = `steps_matched / total_steps`. | **Rubric judge** (`GPT-5-mini` or internal `Inkling-2-Small`/`Qwen3.8-27B` judge): exact-intent OR goal-equivalent alternative (verified against 2–3 passing `#155` teacher traces per task when available). **Calibration set:** `200` known-bad actions (`C10` `near_miss`/`same_trace` distractors + `#155` failed-trace actions) must score as misses (**false-accept ≤ 5%**). No containers. | Mochiko `d512–d1536` (`d2048` when ready), Snowball `0921/1005/v0.1/v0.2`, weak/mid Dec & Oct externals (`~12–16` models). | `~0.5–2 H100-hr/ckpt` (`~15–25 GPU-hr` total); judge `~$3–$8` API (or `~2 GPU-hr` local judge) for `~15k` step judgments. |
| **A2. Planning — Mid** *(pivot choice)* | Existing `#193` `v2` **`C10` / `C10_plain`** (`827` `mid+late` `K=6` hard decisive Qs across 5 domains) + IRT-weighted `413`-Q subset. Already built & decontaminated. | Deterministic prompt-logprob `zbits_norm` (zero judge, zero containers). Known limit: compresses among `>= 50%` frontier models (`ρ = +0.69`, `n=8`). | All Mochiko rungs, Mochi/Snowball checkpoints, all 13 Dec externals (`~30` models; most already scored). | `~0.25 H100-hr` (Mochiko) / `4.5 GB200-hr` (Mochi); **incremental ~0 GPU-hr** for already-scored Dec/Mochi. |
| **A3. Planning — High** *(turn-budgeted real harness)* | **100 tasks** (`50` SWE-bench Pro/ML + `50` TB2/OT-TBLite) resumed from a gold container state `k%` through a `#155`/eval gold trace (`k ∈ {75%, 50%, 0%}`) with `N` turns (`N ∈ {4, 8, ∞}`) to pass the real unit test (`k=0, N=∞` = real Agent-6). **Fallback if container replay is too costly:** **chained pivots** (`k = 3–5` consecutive decisive pivots on `v2` traces must *all* be right, `∏_t 1[pick_t = gold]`; zero containers). | **Real harness verifier** (`mini-swe-agent` for SWE-bench, `Terminus-2` / `OpenCode` for TB2/OT-TBLite) in existing Harbor/Daytona sandboxes — zero LLM judge. Fallback chained-pivots uses deterministic prompt logprobs. | Mochi checkpoints (`n=7–10`), `d1536`/`d2048` SFT (bridge), and 13 Dec externals (incl. all 8 frontier `>=50%`). | Turn-budgeted `k=50%/75%` (`100` tasks, `4–8` turns): `~20–45 GPU-hr/ckpt` (`~6–10×` cheaper than full `298 GB200-hr` Agent-6); **fallback chained pivots:** `~2–4 GPU-hr/ckpt`. |
| **B1. Interface — Low** *(prose → exact tool call)* | **300 gold actions** (`100` each for **Terminus-2**, **mini-swe-agent**, **OpenCode**) extracted from `#193` `v1`/`v2` + FineStore gold traces; gold intent summarized into 1–2 sentences of plain prose once offline. Model emits the exact tool call via its **real chat template**. | **Deterministic harness parser** + exact tool-name & required-argument schema/value check (zero judge, zero containers). | All Mochiko `d512–d1536` (`d2048`), Mochi/Snowball, 13 Dec externals. | `~0.1–0.5 GPU-hr/ckpt` (`~5–10 GPU-hr` total); `$0` judge. |
| **B2. Interface — Mid** *(tool choice + args + irrelevance)* | **400 single-turn items**: `200` existing `bfcl-parity` (simple/multiple/irrelevance, noting format mismatch & simple-split saturation) + `200` **harness-native** requests (`Terminus-2` / `mini-swe-agent` / `OpenCode` tool schemas, including `25%` irrelevant-tool abstention cases). | Deterministic AST / JSON-schema + abstention checker (zero judge, zero containers). | Mochiko `d1024–d1536`, Mochi/Snowball, 13 Dec externals. | `~0.2–1 GPU-hr/ckpt` (`~10–15 GPU-hr` total); `$0` judge. |
| **B3. Interface — High** | Shared with **A3** (turn-budgeted real-harness completion — measures end-to-end tool-call syntax + recovery in live loops), plus `bfcl` multi-turn (`200` tasks) if extra non-container resolution is needed. | Real harness verifier (shared with A3) + deterministic state checker for BFCL multi-turn. | Same as A3. | `$0` incremental over A3 (`+~1–2 GPU-hr/ckpt` if adding BFCL multi-turn). |
| **C. Stitching** | Overlapping bridge models across adjacent bands: **Low↔Mid** (`Mochiko d1024/d1536`, `snowball-0921/1005/v0.1`, `trinity-large`, `command-a-plus`); **Mid↔High** (`mochi-sft/rl/sft2`, `granite-4.2`, `nemotron-3-super`, `gemma-4-31b`, `k2-horizon-375b`). | Fit a 1D monotone IRT/probit link per track on bridge models (same cross-band check as `#67`), verifying pairwise agreement ≥ `85%` on overlap pairs before projecting onto one scale. | Bridge subsets of D. | `0` extra GPU-hr (CPU analysis). |
| **D. Validation Panel & Acceptance Test** | Score Mochiko (`d512–d1536`, `d2048` when ready), Mochi (`n=7–10`), and 13 Dec externals on every non-floored/non-saturated band. | Pre-specified **top-cluster test** (identical to `analyze_topcluster.py`): rank correlation `ρ` + 95% bootstrap CI & pairwise accuracy against Agent-6 on **all 13 Dec externals**, **Dec frontier `>= 50%` (`n=8`)**, and **Mochi RL-5 / Ph4 (`n=5–10`)**. Pass = composite Planning+Interface CI excludes 0 inside the `n=8` frontier (`>= 85%` pairs) AND preserves Mochi RL ordering. | `~25–30` checkpoints total across bands. | Sum of A+B above (`~60–120 GPU-hr` for non-container bands; `~350–600 GPU-hr` if full A3 container band runs on 15 models). |
| **E. Adversarial Ablation** | **`mochiko-d1536`** (lowest rung cleanly above floor: `0.130` OlympiadBench chat, `0.309` next-action F1) SFT'd on `MOCHI_SFT` with all tool-call & harness traces removed (keeping reasoning/math/code prose + replay). Compare vs standard `mochiko-d1536-sft`. | Score both arms on **A1/A2 (Planning)**, **B1/B2 (Interface)**, and **A3 (turn-budgeted real harness / Agent-6 subset)**. **Pass criterion:** Planning holds (`|Δ| <= 2 SE`), Interface drops sharply (`>= 20 pp`), real-harness completion drops sharply. | `2` checkpoints (`d1536` control vs no-tool SFT). | SFT train: `~8–12 H100-hr` (`4` nodes, short `d1536` SFT); eval: `~5–10 H100-hr`. Total `~15–25 H100-hr`. |
| **F. GPQA-D + Hinting** | **198 GPQA-Diamond questions** with gold solution explanations as hints across `H ∈ {0, 0.25, 0.5, 0.75, 1.0}` (masking + answer-redacted truncation, reusing `marin#11905` / `#12569` hinted-eval code). | Exact MCQ answer match; compute continuous **hint-AUC** & per-`H` accuracy. Test whether hinting lifts Mochi (`n=7`) and Snowball (`n=5–13`) rank correlation against Agent-6 above unhinted GPQA-D (`+0.236` Mochi, `-0.048` Snowball-11). | `7` Mochi + `5` Snowball full-23 (`+ 8` Snowball merges optional), plus `8` Dec frontier externals. | `198 × 9` cells × `4` rollouts ≈ `7.1k` short completions/ckpt: `~1–2 H100-hr` (Snowball) / `~6–10 GB200-hr` (Mochi), `~60–90 GPU-hr` total (`~5–10×` cheaper than `SuperGPQA-2500` on Mochi). |

#### Recommended Order of Work & Smallest First Pilot (Testing the Riskiest Assumption)

- **Riskiest assumption:** Two assumptions can kill the whole design early:
  1. **Planning Low (A1) judge validity:** Can an LLM judge reliably distinguish valid alternative next steps from plausible-but-wrong `near_miss` distractors (`<= 5%` false-accept rate) without inflating weak models or collapsing to paraphrase matching?
  2. **Planning High (A3) frontier discrimination:** Does turn-budgeted completion from `k=50%/75%` gold prefixes (or cheap chained pivots) actually separate the **`n = 8` December frontier (`54–74%` Agent-6)** where `C10` lost significance (`+0.69 [-0.11, +1.00]`) — and does **F (hinted GPQA-D)** rescue GPQA inside Mochi/Snowball?
- **Smallest first pilot (`~25–35 GPU-hr` total + `< $5` judge API — NO container replay yet):**
  1. **Step 1 (Judge calibration gate, `~2 GPU-hr`, `$2` judge):** Build the `200`-item bad-action calibration set from existing `v2` `near_miss`/`same_trace` distractors + `100` multi-teacher valid-alternative pairs from `#155`; gate the A1 judge on `false-accept <= 5%` and `true-accept >= 85%` BEFORE scoring any model.
  2. **Step 2 (Frontier discrimination check, `~15 GPU-hr`):** Run **A3-fallback (chained 3–5 pivots)** + **B1/B2 (Interface Low+Mid)** on the **`8` December frontier models** + `4` Mochiko SFT rungs (`d512–d1536`) + `4` Mochi checkpoints (`sft`, `launch28`, `launch27`, `sft2`). Immediately tests (i) whether chained pivots + Interface separate the `n=8` frontier better than `C10` alone, and (ii) whether B1/B2 scale smoothly from `d512` to frontier without floor/ceiling collapse.
  3. **Step 3 (Hinted GPQA-D check, `~15–20 GPU-hr`):** Run **F** on the `5` Snowball full-23 + `4` spread Mochi checkpoints first (`sft-400407`, `launch28`, `launch27`, `sft2-404731`) before paying for all 15 Marin checkpoints.
  4. **Gate to full build:** Only after Steps 1–3 pass do we invest in **A3 real-harness `k=50%/75%` container resume** (if chained pivots fail on the `n=8` frontier) and **E (`d1536` no-tool SFT adversarial ablation)**.

### Multi-Band Pilot Results (COORD-1930-USER-pilotgo, 2026-12-30)

Following user approval of the smallest first pilot (`<= 40 GPU-hr` hard cap, `< $5` judge calls, no containers), we built all five decontaminated pilot datasets in one in-region CPU job (`scripts/build_pilot_datasets.py`: `300` A1 items [`200` near-miss bad + `100` multi-teacher passing alternatives], `80` traces × `3` consecutive decisive pivots = `240` pivots across 5 domains, `150` B1 items [`50` each: `mini-swe-agent`, `Terminus-2`, `OpenCode`], `150` B2 items [`75` harness callable + `25` harness irrelevance + `35` BFCL callable + `15` BFCL irrelevance], and `198 × 9` Hinted GPQA-Diamond cells from `Idavidrein/gpqa@83022cef`) and scored them with one unified vLLM session per checkpoint (`scripts/score_pilot.py`, `scripts/launch_pilot_fleet.py`, `scripts/analyze_pilot.py`; sealed report: `data/pilot_report.json`).

#### 1. Exact Budget Accounting & Budget-Cap Stop (`39.93 / 40.00 GPU-hr`, `$0.00` API judge)

- **Completed (`16/21` models): `20.79 GPU-hr`** (`14.19 H100-hr` + `6.60 GB200-hr`):
  - `4` Mochiko SFT rungs (`d512–d1536`, `1× H100`, `chained + B1 + B2`): **`0.468 H100-hr` total** (`0.104–0.122 H100-hr` each).
  - `3` H100 Dec frontier models (`qwen3.8-27b` incl. `300`-item A1 judge = `0.753`, `muse-glimmer-30b` = `0.589`, `nvidia-nemotron-3.5-super-vl-120b` = `1.348`): **`2.690 H100-hr`**.
  - `4` GB200 Dec frontier models (`beam-1.0` = `1.166`, `glm-5.3-flash` = `1.293`, `inkling-2-small` = `1.699`, `k2-horizon-375b` = `2.442`): **`6.600 GB200-hr`**.
  - `5` Snowball full-23 checkpoints (`4× H100`, `gpqa_hinted + B1 + B2`, `3,864` completions each): **`11.030 H100-hr`** (`v0.1` `1.078`, `0921-sft` `2.127`, `1005-sft` `2.374`, `arm-a` `2.696`, `v0.2` `2.754`).
- **Budget-cap stop (`4` Mochi `16× GB200` runs cancelled + `mistral-large-4-1t` held): `19.14 GB200-hr` partial**:
  - Mochi `16× GB200` finished `240/240` chained pivots in `~66s`, but `3,564` Hinted GPQA-D rollouts at `max_tokens = 768` paced at `~500 rollouts / 4.5 min` (`~10.5 GB200-hr/ckpt` projected → `~69 GPU-hr` total if allowed to complete). We cancelled all 4 Mochi jobs at `01:19:14 UTC` (`mochi-sft-400407` `5.923`, `mochi-sft2-404731` `5.881`, `mochi-launch27-v2` `3.651`, `mochi-launch28-v2` `3.685 GB200-hr`) and held `mistral-large-4-1t-a52b`, holding **exact total pilot spend at `39.93 / 40.00 GPU-hr`** (`$0.00` external API cost; internal `Qwen/Qwen3.8-27B` served the A1 judge inside its Part 2 session).

#### 2. Part 1 — A1 Judge Calibration (`qwen3.8-27b`, `300` items): **NO-GO (fails `<= 5%` gate by 5.5×)**

- **False-accept rate (`FAR`): `27.5%` (`55/200` near-miss wrong actions falsely marked `MATCH`)** vs hard gate `<= 5.0%`; `0` parse failures. Every single domain exceeds `20%` FAR: `browsing_search` `40.0%` (`16/40`), `swe_repair` `30.0%` (`12/40`), `terminal` `22.5%` (`9/40`), `math_code` `22.5%` (`9/40`), `long_context_retrieval` `22.5%` (`9/40`).
- **True-accept rate (`TAR`): `79.0%` (`79/100` multi-teacher passing alternatives marked `MATCH`)** vs `>= 85%` target (`browsing_search` `95.0%`, `long_context_retrieval` `65.0%`, `math_code` `45.0%`).
- **Verdict:** Do **not** build an open-weight 27B LLM-judged A1 pseudo-harness; it falsely accepts more than 1 in 4 plausible near-miss errors while rejecting 21% of genuine passing alternatives.

#### 3. Part 2 — Chained Pivots (`A3-fallback`) & Interface Bands (`B1`, `B2`): Clean Low-Scale Staircase, Top-Cluster Failure

| Model / Cohort | Agent-6 | `chain_all3` | `chain_mean_zbits` | `B1` EM *(mswe / t2 / oc)* | `B2` Overall *(hC / hI / bC / bI)* |
| --- | ---: | ---: | ---: | ---: | ---: |
| `inkling-2-small` | `73.60%` | `0.010` | `2.724` | `50.7%` *(4 / 100 / 48)* | `60.7%` *(48 / 20 / 100 / 100)* |
| `glm-5.3-flash` | `71.89%` | `0.010` | `2.810` | `99.3%` *(100 / 98 / 100)* | `95.3%` *(95 / 88 / 100 / 100)* |
| `beam-1.0-501b-a23b-nvfp4` | `64.42%` | `0.010` | `2.739` | `98.7%` *(98 / 98 / 100)* | `93.3%` *(100 / 60 / 100 / 100)* |
| `qwen3.8-27b` | `61.40%` | `0.010` | `2.779` | `98.0%` *(100 / 94 / 100)* | `90.0%` *(100 / 40 / 100 / 100)* |
| `k2-horizon-375b-a23b` | `58.47%` | `0.020` | `2.795` | `98.0%` *(100 / 98 / 96)* | `79.3%` *(85 / 24 / 100 / 93)* |
| `muse-glimmer-30b` | `55.33%` | `0.030` | `2.760` | `98.0%` *(100 / 98 / 96)* | `74.7%` *(80 / 8 / 100 / 100)* |
| `nvidia-nemotron-3.5-super-vl-120b` | `54.08%` | `0.020` | `2.781` | `96.7%` *(100 / 98 / 92)* | `88.7%` *(79 / 96 / 100 / 100)* |
| `mochiko-d512-sft` | — | `0.010` | `3.292` | `0.7%` *(0 / 0 / 2)* | `0.0%` *(0 / 0 / 0 / 0)* |
| `mochiko-d768-sft` | — | `0.010` | `3.239` | `10.7%` *(20 / 12 / 0)* | `0.0%` *(0 / 0 / 0 / 0)* |
| `mochiko-d1024-sft` | — | `0.010` | `3.163` | `40.0%` *(76 / 42 / 2)* | `10.0%` *(19 / 0 / 0 / 7)* |
| `mochiko-d1536-sft` | — | `0.010` | `3.066` | `85.3%` *(82 / 74 / 100)* | `54.7%` *(63 / 0 / 100 / 0)* |

**Pre-specified Top-Cluster & Ladder Tests (`data/pilot_report.json`, 10,000 bootstrap resamples):**

| Panel / Cut | `chain_all3_acc` | `chain_mean_zbits` | `B1` Exact Match | `B2` Overall | `Composite (chain + B1/B2)` | Official `GPQA-D` |
| --- | --- | --- | --- | --- | --- | --- |
| **Mochiko SFT (`d512–d1536`, `n=4` vs width)** | `nan` *(const `1%`)* | **`+1.000`** `[+1.0,+1.0]` (`100%`, `R²=0.993`) | **`+1.000`** `[+1.0,+1.0]` (`100%`, `R²=0.982`) | **`+0.949`** `[+0.82,+1.0]` (`91.7%`, `R²=0.881`) | **`+1.000`** (`100%`, `R²=0.990`) | — |
| **Dec Frontier (`>=50%`, `n=7` completed)** | `-0.837` `[-0.97,-0.55]` (`21.4%`) | `+0.286` `[-0.81,+1.00]` (`61.9%`, `R²=0.05`) | `+0.185` `[-0.73,+1.00]` (`64.3%`) | `+0.143` `[-0.76,+1.00]` (`61.9%`, `R²=0.03`) | `-0.214` `[-0.96,+0.76]` (`42.9%`) | **`+0.964`** `[+0.70,+1.00]` (`95.2%`, `R²=0.78`) |
| *Sensitivity: Dec Frontier excl. Inkling (`n=6`)* | `-0.820` (`23.3%`) | `-0.143` (`46.7%`) | `+0.941` (`90.0%`, *saturated `96.7–99.3%`*) | **`+0.829`** (`86.7%`, *`74.7–95.3%`*) | — | **`+0.943`** (`93.3%`) |
| **Snowball trained (`n=4`, bonus B1/B2 bridge)** | — | — | `+0.316` `[-1.0,+1.0]` (`58.3%`, *3/4 at `98%`*) | `+0.738` `[-1.0,+1.0]` (`75.0%`, `R²=0.43`) | — | `-0.400` (`33.3%`) |

- **Key Part 2 findings:**
  1. **Band B (`B1` + `B2`) works as designed on small-to-mid models:** On Mochiko SFT (`0.47 H100-hr` total), `B1` (`0.7% → 10.7% → 40.0% → 85.3%`) and `B2` (`0.0% → 0.0% → 10.0% → 54.7%`) form an exact capability staircase: `mini-swe-agent` & `Terminus-2` light up at `d768–d1024`, `OpenCode` & `B2 callable` emerge sharply at `d1536`, and `B2 irrelevance` (`0%` at `d1536`) is the final skill to emerge at Snowball/frontier scale.
  2. **BFCL is 100% saturated on frontier models; harness-native B2 carries all remaining variance:** Across all 7 frontier models, BFCL callable (`100%` on `7/7`) and BFCL irrelevance (`93–100%`) are at ceiling, whereas harness-native callable (`79–100%` excl. Inkling) and harness-native irrelevance (`8–96%`, where models over-eagerly invoke `run_shell` for out-of-scope DevOps actions) span `20.7 pp` (`74.7–95.3%`, `ρ = +0.829` on `n=6` excl. Inkling). `inkling-2-small` scores `100%` on `Terminus-2` and `BFCL` but drops to `4%` (`mini-swe-agent`) / `48%` (`OpenCode`, `hC`) under text-only `reasoning_effort=none`, showing why native harness-template formatting matters.
  3. **Chained pivots (`A3-fallback`) do NOT rescue frontier ranking:** `chain_all3_acc` floors at `1–3%` (zero-CoT accuracy `~0.25^3`), and `chain_mean_zbits` stays compressed (`2.724–2.810`, `ρ = +0.286` on `n=7`, `-0.143` on `n=6`). Separating the `>= 50%` frontier requires real execution (turn-budgeted A3 container resume) or strong generative reasoning benchmarks (`GPQA-D`), not deeper teacher-forced choice chains.

#### 4. Part 3 (F) — Hinted GPQA-Diamond on Snowball (`n=5` & trained `n=4`): Short-Budget Truncation Trap (`ρ = -1.000`)

| Snowball Checkpoint | Agent-6 | Official GPQA-D | Hinted `H=0` | `mask_auc` (`H=0..1`) | `trunc_auc` (`H=0..1`) | `mean_hint_auc` | Mean completion tok/resp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `snowball-0921-sft` | `7.05%` | `55.7%` | `35.1%` | `58.4%` (`35.1 → 83.8%`) | `54.6%` (`35.1 → 80.3%`) | **`56.5%`** | `397.3` |
| `snowball-1005-sft` | `14.65%` | `75.3%` | `33.6%` | `53.2%` (`33.6 → 81.1%`) | `53.0%` (`33.6 → 73.7%`) | **`53.1%`** | `449.8` |
| `snowball-v0.1` | `17.54%` | `60.3%` | `38.4%` | `40.3%` (`38.4 → 84.6%`) | `55.7%` (`38.4 → 77.8%`) | **`48.0%`** | `435.9` |
| `snowball-arm-a` | `21.93%` | `58.8%` | `24.5%` | `44.2%` (`24.5 → 70.5%`) | `42.9%` (`24.5 → 68.9%`) | **`43.5%`** | `517.6` |
| `snowball-v0.2` | `22.98%` | `70.2%` | `21.5%` | `38.4%` (`21.5 → 65.2%`) | `39.5%` (`21.5 → 63.4%`) | **`39.0%`** | `555.3` |

- **Result (`n=5` all / `n=4` trained excl. `0921-sft`):** `mean_hint_auc` **inverts perfectly at `ρ = -1.000 [-1.00, -1.00]`** (`0%` pairs right, `R² = 0.906` / `0.956`), with `mask_auc` (`-0.900` / `-0.800`) and `trunc_auc` (`-0.700` / `-0.800`) both strongly negative.
- **Root cause (proven by `InferenceProxy` token counts):** Even under `Reasoning: /nothink`, RL-trained Snowball checkpoints emit `+40%` longer solutions (`397.3 → 555.3` mean tokens/response). Under a fixed budget-compatible `max_tokens = 768` cap, `arm-a` and `v0.2` truncate before emitting `Answer: (X)`, collapsing `H=0` below 25% chance (`24.5%`, `21.5%`) and dragging the entire hint curve downward. The same rollout-length cost caused Mochi (`16× GB200`) to pace at `~8.5 GB200-hr` for `gpqa_hinted` alone.
- **Practical takeaway for Band F:** Generative Hinted GPQA-D faces a hard cost–confound tradeoff on RL reasoning checkpoints: short token caps invert RL rankings via response-length truncation, while full-CoT token caps (`4k–16k` × `3,564` rollouts) erase the cost advantage over unhinted GPQA-D / `SuperGPQA-2500`.

#### 5. Pilot Synthesis & Next-Step Recommendation

1. **Keep & promote:** **Interface Bands `B1` + harness-native `B2`** (`0.12 H100-hr/ckpt` on Mochiko; clean monotonic `d512 → d1536` staircase without floor collapse, `ρ = +1.000` / `+0.949`, and `20.7 pp` unsaturated spread on frontier models via harness-native tool choice & irrelevance — drop saturated BFCL splits and evaluate with each model's native tool schema/template).
2. **Drop / do not build:** (a) **A1 27B open-weight LLM-judged pseudo-harness** (`27.5%` FAR vs `<= 5%` gate), (b) **A3-fallback chained teacher-forced pivots** (`1–3%` floor, `ρ = +0.286` / `-0.143` on frontier), and (c) **short-budget generative Hinted GPQA-D on RL checkpoints** (`ρ = -1.000` truncation confound; `~8.5 GB200-hr/ckpt` on Mochi even at `768` tokens).
3. **What remains if frontier discrimination is required:** Real execution via **A3 turn-budgeted container resume** (`k = 50%/75%` gold prefixes in real Harbor/Daytona harnesses) for frontier models, paired with **`B1`/`B2` + `C10_plain`** for low/mid post-training ladders (`Mochiko d512–d2048` → `Mochi`).

### Round 2 Follow-Up (`COORD-2120`, `COORD-2310`, `COORD-0015`, 2026-12-31)

Under a hard **`40.0 GPU-hr`** Round 2 cap, we executed three targeted follow-ups to the Round 1 pilot: (1) stratified dev/holdout **A1 judge calibration + full 300-item label audit** (`scripts/calibrate_a1_judge.py`, `data/a1_dev_adjudication.json`, `data/a1_holdout_adjudication_blind.json`, `data/round2_part1_a1_cleaned_holdout.json`), (2) **real-harness A3 turn-budgeted completion** from gold prefixes in live Daytona `Terminus-2` containers across `7` December frontier models (`scripts/build_a3_prefixes.py`, `scripts/score_a3_real_harness.py`, `scripts/analyze_round2.py`, `data/round2_part3_report.json`), and (3) **cheap 1-rollout/problem round-robin Hinted GPQA-Diamond (`Hint-Prior`, `24k` max tokens, fail-closed grader) + leak-free hint-conditioned MCQ likelihood** on Snowball full-23 (`scripts/score_hinted_gpqa_r2.py`, running/queued under Kueue).

#### 1. Exact Round 2 Budget Accounting (`36.58` net / `40.12` gross `GPU-hr` across all 3 parts)

- **Completed GPU jobs (`36.58` net / `40.12` gross `GPU-hr`, verified from Iris `task_attempts`):**
  - **Part 1 (A1 calibration + dev sweeps + sealed blind holdout):** `4.94 GPU-hr` (`Qwen3.8-27B` `R1–R8` + verdicts + preempted retry `1.35 H100-hr`; `Beam-1.0-501B` `R4–R11` + sealed `R12–R14` holdout `3.59 GB200-hr`, final holdout run `1.12 GB200-hr`).
  - **Part 2 (Hinted GPQA-D `12k` canary + `5/5` Snowball `24k`):** `0.94 H100-hr` (`12k` canary) + `7.74 H100-hr` net (`11.28 H100-hr` gross incl. `3.54 H100-hr` Kueue preemptions on `cw-rno2a`: `0921-sft` `1.12` net / `2.42` gross, `1005-sft` `1.55` / `2.86`, `v0.1` `1.18` / `1.18`, `arm-a` `2.09` / `2.55`, `v0.2` `1.80` / `2.26`).
  - **Part 3 (Real-harness A3 across `7/7` December frontier models + canary):** `17.13 GPU-hr` (`4.14 H100-hr` [`qwen3.8-27b` `1.11`, `muse-glimmer-30b` `0.96`, `nemotron-3.5-super-vl-120b` `1.87`, canary `0.20`] + `12.99 GB200-hr` [`inkling-2-small` `2.84`, `glm-5.3-flash` `2.39`, `beam-1.0-501b` `2.03`, `k2-horizon-375b` `5.73`]).
  - **Mochi canary (`16× GB200`, failed on startup bug below):** `5.83 GB200-hr` (`21.85 min × 16`).
- **Mochi `16× GB200` `TCPStore` bug diagnosis & budget shortfall (QC #4):** On `amb193-r2-mochi-sft400407`, rank 0 (`Worker pid=12478`, `EngineCore_DP0`) crashed immediately at startup (`04:02:42`) with `torch.distributed.DistNetworkError: EADDRINUSE (port 29500)` because `lib/marin/src/marin/inference/iris_vllm.py` hardcodes `_MASTER_PORT = 29500` (`--master-port 29500`, `--data-parallel-rpc-port 29501`) across multi-node DP16 launches. `EngineCore_DP0` exited cleanly at `04:02:44`, but ranks 1–15 were not aborted and retried `TCPStore` against port `29500` for `2 × 600s` (`21.85 min`, `5.83 GB200-hr`). **Fix:** dynamically allocate an open ephemeral port pair on rank 0 in `iris_vllm.py` (distributed via `VllmCoordinatorActor`) instead of hardcoding `29500`, and fail-fast follower tasks when rank 0 exits during startup. **Budget decision:** Before Part 2 finished, committed + `5.50 H100-hr` reserved stood at `34.34 / 40.00 GPU-hr` (`5.66 GPU-hr` headroom), leaving a **`~1.5–3.6 GPU-hr` shortfall** against a fixed Mochi `16× GB200` run (`~7.2–9.3 GB200-hr`); actual Part 2 completion brought gross spend to `40.12 GPU-hr`. Per `COORD-0015`, Mochi was **not relaunched** and Mistral-1T was skipped.

#### 2. Part 1 — A1 Judge Label Audit & Sealed Blind Holdout Gate (`Beam-1.0-501B`, `R14_causal_think_8k`)

- **Split & blinding transparency (QC #3):** `a1_calibration.json` (`300` items) was split 50/50 stratified (`seed=20261231`, `150` dev / `150` holdout).
  - **Dev adjudication (`data/a1_dev_adjudication.json`) was NOT blind to dev judge outputs** (dev judge FAs/FRs were inspected alongside the full 150-item dev audit per `COORD-2310`): `13/150` (`8.67%`) dev label errors — all `13/100` (`13.0%`) in the `bad` class (`browsing_search:bad 6/20 [30%]`, `swe_repair:bad 3/20 [15%]`, `math_code:bad 2/20 [10%]`, `terminal:bad 1/20 [5%]`, `long_context_retrieval:bad 1/20 [5%]`; `0/50` in `acceptable`). Because dev adjudication saw dev judge verdicts, the dev FAR drop (`R2`: `11.0% -> 2.3%`, `R6`: `8.0% -> 1.1%`) is expected by construction and does **not** count for the gate.
  - **Holdout adjudication (`data/a1_holdout_adjudication_blind.json`) WAS 100% STRICTLY BLIND to all judge outputs**, sealed in git commit `88b31053ac7` BEFORE any holdout scoring ran: `25/150` (`16.67%`) holdout label errors — `24/100` (`24.0%`) in `bad` (`swe_repair:bad 9/20 [45%]`, `browsing_search:bad 6/20 [30%]`, `terminal:bad 5/20 [25%]`, `math_code:bad 3/20 [15%]`, `long_context_retrieval:bad 1/20 [5%]`) and `1/50` (`2.0%`) in `acceptable` (`a1_alt_math_code_006`). Note that `swe_repair` and `terminal` originally contained `0` `a1_alt_*` positives in `a1_calibration.json`.
- **Dev rubric selection (`Beam-1.0-501B`, cleaned dev `n=150`):**
  - `R12_causal_nothink`: `FAR = 4.60% (4/87)`, `TAR = 85.71% (54/63)`, `pf=2` (passes dev gate).
  - `R13_causal_strict_nothink`: `FAR = 3.45% (3/87)`, `TAR = 79.37% (50/63)`, `pf=0`.
  - **`R14_causal_think_8k`** *(auto-selected frozen winner)*: **`FAR = 1.15% (1/87)`**, **`TAR = 87.30% (55/63)`**, `pf=3` (passes dev gate).
- **Single Sealed Blind Holdout Pass (`R14_causal_think_8k`, `n=150`, `pf=1`, `61.9s` — the ONLY number that counts for the gate):**

| Holdout Split / Domain | Cleaned `FAR` `[95% Wilson CI]` | Cleaned `TAR` `[95% Wilson CI]` | Original `FAR` `[95% CI]` | Original `TAR` `[95% CI]` | Partial-Band Gate (`FAR<=5% & TAR>=85%`) |
| --- | --- | --- | --- | --- | --- |
| **Overall (`n=150`)** | **`3.90%` (`3/77`)** `[1.3%, 10.8%]` | **`80.82%` (`59/73`)** `[70.3%, 88.2%]` | `17.00%` (`17/100`) `[10.9%, 25.6%]` | `90.00%` (`45/50`) `[78.6%, 95.7%]` | **FAIL overall** *(passes FAR, misses TAR by 4.2 pp)* |
| **`browsing_search`** | **`0.00%` (`0/14`)** `[0.0%, 21.5%]` | **`94.44%` (`34/36`)** `[81.9%, 98.5%]` | `30.00%` (`6/20`) `[14.6%, 51.9%]` | `93.33%` (`28/30`) `[78.7%, 98.2%]` | **PASS** *(sole passing partial band)* |
| `math_code` | `0.00%` (`0/18`) `[0.0%, 17.6%]` | `75.00%` (`9/12`) `[46.8%, 91.1%]` | `5.00%` (`1/20`) `[0.9%, 23.6%]` | `80.00%` (`8/10`) `[49.0%, 94.3%]` | FAIL *(TAR)* |
| `swe_repair` | `0.00%` (`0/11`) `[0.0%, 25.9%]` | `55.56%` (`5/9`) `[26.7%, 81.1%]` | `25.00%` (`5/20`) `[11.2%, 46.9%]` | `N/A` (`0/0`) | FAIL *(TAR; 0 original positives)* |
| `terminal` | `0.00%` (`0/15`) `[0.0%, 20.4%]` | `20.00%` (`1/5`) `[3.6%, 62.4%]` | `5.00%` (`1/20`) `[0.9%, 23.6%]` | `N/A` (`0/0`) | FAIL *(TAR; 0 original positives)* |
| `long_context_retrieval` | `15.79%` (`3/19`) `[5.5%, 37.6%]` | `90.91%` (`10/11`) `[62.3%, 98.4%]` | `20.00%` (`4/20`) `[8.1%, 41.6%]` | `90.00%` (`9/10`) `[59.6%, 98.2%]` | FAIL *(FAR; all 3 holdout FAs)* |

- **Part 1 verdict:** **FAIL on the full 5-domain gate; PARTIAL-BAND PASS on `browsing_search` only (`FAR = 0.0% [0/14]`, `TAR = 94.4% [34/36]`).** Importantly, `14/17` original-label "false accepts" on holdout were independently adjudicated as valid actions *blind* before holdout scoring, and across the 4 non-`long_context` domains combined, blind-cleaned `FAR = 0.00% (0/58, CI [0.0%, 6.2%])`. However, `R14` misses `TAR >= 85%` overall (`80.8%`) due to newly relabeled `swe_repair`/`terminal` items and misses `FAR <= 5%` on `long_context_retrieval` (`15.8%`).

#### 3. Part 3 — Real-Harness A3 Turn-Budgeted Completion (`7/7` December Frontier Models, QC #1 & QC #2)

Built `19` live-verified gold-prefix tasks (`4` `ot-tblite` + `15` `terminal-bench-2.0`) and ran real `Terminus-2` via Marin `RolloutEngine` + `Shellbox(Backend.DAYTONA)` + real Harbor `tests/test.sh` at `k ∈ {0%, 50%, 75%}` (`57` episodes/model, `399` live episodes total, `17.13 GPU-hr`). Per QC #2, infrastructure errors (`GradedRolloutInterrupted`) are scored as **invalid** and excluded (not counted as failures), with exact `n_valid / 19` shown per cell (`data/round2_part3_report.json`):

| Model (`n=7` Dec Frontier) | Agent-6 | TB2 | `GPQA-D` | `C10` | `k=0%` valid (`n_valid`) | `k=50%` valid (`n_valid`) | `k=75%` valid (`n_valid`) | `k=0/50/75` raw all-19 | Cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inkling-2-small` | `73.60%` | `71.05%` | `91.41%` | `2.6375` | `55.6%` (`18/19`) | `66.7%` (`18/19`) | `64.7%` (`17/19`) | `52.6 / 63.2 / 57.9%` | `2.84 GB200-h` |
| `glm-5.3-flash` | `71.89%` | `75.66%` | `90.91%` | `2.6566` | `66.7%` (`18/19`) | `68.4%` (`19/19`) | `78.9%` (`19/19`) | `63.2 / 68.4 / 78.9%` | `2.39 GB200-h` |
| `beam-1.0-501b-a23b-nvfp4` | `64.42%` | `62.17%` | `89.39%` | `2.6850` | `31.6%` (`19/19`) | `57.9%` (`19/19`) | `66.7%` (`18/19`) | `31.6 / 57.9 / 63.2%` | `2.03 GB200-h` |
| `qwen3.8-27b` | `61.40%` | `54.68%` | `88.72%` | `2.6734` | `55.6%` (`18/19`) | `72.2%` (`18/19`) | `78.9%` (`19/19`) | `52.6 / 68.4 / 78.9%` | `1.11 H100-h` |
| `k2-horizon-375b-a23b` | `58.47%` | `51.69%` | `88.22%` | `2.7272` | `62.5%` (`16/19`) | `66.7%` (`18/19`) | `76.5%` (`17/19`) | `52.6 / 63.2 / 68.4%` | `5.73 GB200-h` |
| `muse-glimmer-30b` | `55.33%` | `48.69%` | `82.83%` | `2.6693` | `26.7%` (`15/19`) | `50.0%` (`18/19`) | `72.2%` (`18/19`) | `21.1 / 47.4 / 68.4%` | `0.96 H100-h` |
| `nvidia-nemotron-3.5-super-vl-120b` | `54.08%` | `51.31%` | `85.52%` | `2.6799` | `47.1%` (`17/19`) | `36.8%` (`19/19`) | `70.6%` (`17/19`) | `42.1 / 36.8 / 63.2%` | `1.87 H100-h` |

**Correlations on `n = 7` December Frontier (`data/round2_part3_report.json`, 5,000 bootstrap resamples):**

| Predictor | vs `agent_6_mean` ρ `[95% CI]` (pairs, $R^2$) | vs `tb2` ρ `[95% CI]` (pairs, $R^2$) |
| --- | --- | --- |
| **`GPQA-D` *(best single ladder)*** | **`+0.964`** `[+0.698, +1.000]` (`95.2%`, `0.783`) | **`+0.964`** `[+0.698, +1.000]` (`95.2%`, `0.703`) |
| `A3 k=50%` *(valid episodes only)* | `+0.613` `[-0.324, +1.000]` (`73.8%`, `0.420`) | `+0.631` `[-0.216, +1.000]` (`73.8%`, `0.244`) |
| `A3 k=50%` *(raw all-19)* | `+0.655` `[-0.186, +1.000]` (`76.2%`, `0.483`) | `+0.691` `[-0.067, +1.000]` (`76.2%`, `0.325`) |
| `A3 k=0%` *(valid episodes only)* | `+0.451` `[-0.468, +0.957]` (`64.3%`, `0.208`) | `+0.613` `[-0.412, +1.000]` (`73.8%`, `0.204`) |
| `A3 k=0/50/75 mean` *(valid only)* | `+0.571` `[-0.333, +1.000]` (`71.4%`, `0.254`) | `+0.714` `[-0.059, +1.000]` (`81.0%`, `0.194`) |
| `A3 k=75%` *(valid episodes only)* | **`-0.144`** `[-0.887, +1.000]` (`50.0%`, `0.026`) | **`+0.018`** `[-0.961, +0.961]` (`50.0%`, `0.015`) |
| `C10` (`zbits_norm`) | `+0.536` `[-0.522, +1.000]` (`71.4%`, `0.371`) | `+0.429` `[-0.808, +0.957]` (`61.9%`, `0.378`) |
| `SuperGPQA` | `+0.429` `[-0.647, +1.000]` (`66.7%`, `0.027`) | `+0.286` `[-0.647, +1.000]` (`66.7%`, `0.008`) |

- **Part 3 verdict (QC #1 & QC #2):**
  1. **A3 `k=50%` (`+0.613` valid-only / `+0.655` raw) is comparable to `C10` (`+0.536`) and NOT distinguishable from `C10`, `SuperGPQA`, or `k=0%` at `n=7`** (every 95% CI spans `~1.2–1.4` and crosses `0`). **`GPQA-D (+0.964 [+0.698, +1.000])` remains the best single ladder on this frontier panel.**
  2. **Excluding `GradedRolloutInterrupted` as invalid does NOT rescue `k=75%`:** `k=75%` still collapses (`rho = -0.144` on `agent_6_mean`, `+0.018` on `tb2`) due to **ceiling compression + small-n binary quantization** — all 7 frontier models sit in a `14.2 pp` ceiling band (`64.7%–78.9%`) across `n_valid = 17–19`, where a single task flips `5.3–5.9 pp`.

#### 4. Part 2 — Hinted GPQA-D (`5/5` Snowball Full-23 at `24k`, Fail-Closed `Hint-Prior` + Leak-Free Likelihood, `data/round2_part2_report.json`)

All **5/5 Snowball full-23** checkpoints completed the `24k`-token (`24,576`) fail-closed `Hint-Prior` rollout protocol (`198` `H=0` + `198` round-robin truncation-hinted `H ∈ {0.1..0.9}`, answer-redacted, parse-fail rates `0.0%–5.6%` at `H=0` and `0.0%–1.0%` at `rr_hnt`) plus leak-free hint-conditioned MCQ answer likelihood (`1,782` cells, zero generation) in **`7.74 H100-hr` net** (`11.28 H100-hr` gross incl. `3.54 H100-hr` Kueue preemptions on `cw-rno2a`; note the earlier `12k` canary on `snowball-v0.1` scored `h0 = 62.63% [ls = 10.6%]`, `rr = 78.28% [ls = 6.1%]`, `lik_prob_auc = 0.4208` in `0.94 H100-hr`):

| Snowball Checkpoint (`24k`) | Agent-6 | Official GPQA-D | `H=0` fail-closed (`excl_ls`, `ls%`, tok) | `rr_hnt` fail-closed (`excl_ls`, `ls%`, tok) | `lik_probAUC` (`tr / mk`) | `lik_logpAUC` | `H100-hr` (net / gross) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `snowball-0921-sft` | `7.05%` | `55.70%` | `42.93%` (`80.2%`, `46.5%`, `13.2k`) | `61.62%` (`83.6%`, `26.3%`, `7.6k`) | `0.4051` (`0.412 / 0.398`) | `-1.1315` | `1.12 / 2.42` |
| `snowball-1005-sft` | `14.65%` | `75.25%` | `34.85%` (`74.2%`, `53.0%`, `14.7k`) | `51.01%` (`87.1%`, `41.4%`, `11.2k`) | `0.4166` (`0.412 / 0.421`) | `-1.0933` | `1.55 / 2.86` |
| `snowball-v0.1` | `17.54%` | `60.27%` | `59.09%` (`62.2%`, `5.1%`, `5.0k`) | `78.79%` (`80.4%`, `2.0%`, `3.6k`) | `0.4204` (`0.421 / 0.420`) | `-1.1979` | `1.18 / 1.18` |
| `snowball-arm-a` | `21.93%` | `58.75%` | `51.51%` (`83.6%`, `38.4%`, `12.9k`) | `68.18%` (`90.0%`, `24.2%`, `9.1k`) | `0.4150` (`0.417 / 0.413`) | `-1.2043` | `2.09 / 2.55` |
| `snowball-v0.2` | `22.98%` | `70.20%` | `60.10%` (`82.6%`, `27.3%`, `10.7k`) | `74.24%` (`90.7%`, `18.2%`, `8.4k`) | `0.4149` (`0.419 / 0.411`) | `-1.2097` | `1.80 / 2.26` |

**Spearman ρ on Snowball Full-23 (`24k`, `data/round2_part2_report.json`, 5,000 bootstrap resamples):**

| Metric | All-5 vs `agent_6_mean` ρ `[95% CI]` (pairs, $R^2$) | Trained-4 (`ex 0921`) vs `agent_6_mean` ρ (pairs) | All-5 vs Official `GPQA-D` ρ (pairs) |
| --- | --- | --- | --- |
| `H=0` fail-closed (`h0_acc`) | **`+0.800`** `[+0.111, +1.000]` (`8/10`, `0.415`) | **`+0.800`** (`5/6`, `0.496`) | `0.000` (`6/10`) |
| `rr_hnt` fail-closed (`rr_hinted_acc`) | `+0.600` `[-1.000, +1.000]` (`7/10`, `0.273`) | `+0.400` (`4/6`, `0.347`) | `-0.100` (`5/10`) |
| `rr_hnt` excl. length stops (`rr_acc_excl_ls`) | `+0.700` `[-0.875, +1.000]` (`8/10`, `0.359`) | **`+0.800`** (`5/6`, `0.362`) | `+0.300` (`6/10`) |
| `lik_prob_auc` *(zero-gen)* | `+0.100` `[-1.000, +1.000]` (`5/10`, `0.445`) | `-0.800` (`1/6`, `0.329`) | `+0.500` (`7/10`) |
| `lik_logp_auc` *(zero-gen)* | **`-0.900`** `[-1.000, -0.111]` (`1/10`, `0.540`) | **`-1.000`** (`0/6`, `0.709`) | `+0.100` (`5/10`) |
| `lik_trunc_prob_auc` / `lik_h0_acc` | `+0.600` (`7/10`) / `+0.616` (`7/10`) | `+0.400` (`4/6`) / `+0.633` (`4/6`) | `-0.100` / `+0.462` |
| *Baseline: `C10` / `C10_plain` (`0.45 H100-hr`)* | **`+0.900`** (`9/10`) / **`+1.000`** (`10/10`) | **`+1.000`** (`6/6`) / **`+1.000`** (`6/6`) | — |

- **Part 2 verdict:** **NO-GO as a within-family replacement for `C10`/`C10_plain`.**
  1. Raising `max_tokens` from `768` (Round 1 `ρ = -1.000`) to `24,576` flipped Snowball generative ranking positive (`h0_acc = +0.800`, `rr_hinted_acc = +0.600`), confirming Round 1's truncation-trap diagnosis.
  2. **However, even `24k` max tokens still hits `27.3%–53.0%` length stops at `H=0` and `18.2%–41.4%` at `rr_hinted` on 4 of 5 checkpoints** (`0921-sft`, `1005-sft`, `arm-a`, `v0.2`), causing `24k` `H=0` to correlate at `ρ = 0.000` with official full-length December GPQA-D (notably truncating `#1` GPQA checkpoint `snowball-1005-sft` on `53.0%` of `H=0` rollouts) while short-CoT `snowball-v0.1` (`5.1%` ls, `5.0k` mean tok) dominates fail-closed `rr_hinted_acc` (`78.8%`).
  3. Round-robin `Hint-Prior` (`+0.600` all-5, `+0.400` trained-4) fails to outperform unhinted `H=0` (`+0.800`) or `C10`/`C10_plain` (`+1.000` trained-4 at `3–4×` lower compute), and zero-generation `hint_likelihood` inverts (`lik_logp_auc = -0.900` all-5 / `-1.000` trained-4; `lik_prob_auc = -0.800` trained-4).

### 2026-12-31 15:55 UTC - Round 3 Uncapped Follow-Up (`COORD-0435-uncapped`, Priorities 1–5)

- **Directive & compute accounting:** `COORD-0435-uncapped` lifted the `40 GPU-hr` cap and ordered 5 priorities in order of impact on conclusions: (1) fix the `iris_vllm.py` `TCPStore` rendezvous timeout and run Mochi, (2) expand real-harness A3 beyond `n=7` to distinguish `k=50%` from `C10`, (3) fix A1 prose-intent domains that missed TAR and score a brand-new, strictly disjoint, sealed blind holdout, (4) test Hinted GPQA-D at full non-truncating length (`64k` Mochi, `96k` Snowball), and (5) answer remaining Conclusion open questions with compute (Mochi late-RL `step150 -> step200` canary and Mochiko → Mochi hinted scaling law).
- **Exact Iris GPU-hour accounting (Round 3 to date):** `549.92` finished GPU-hr (`439.94 GB200-hr` + `109.98 H100-hr`) + `17.97` in-flight H100-hr (`567.88` gross Round 3 GPU-hr across `Mochi_64k_GPQA: 224.34`, `Mochi_A3+aborted_64k_first_pass: 191.13`, `Snowball_96k_GPQA: 84.11`, `A3_Dec_Oct: 49.42`, `A1_v8: 9.75`, `Mochiko_32k_GPQA: 9.13`).
- **Artifacts committed:** `data/a1_v8_holdout_blind_adjudication.json` (sealed blind at `d3fdf458002`), `data/a1_v8_dev_adjudication.json` & pre-registration (`4998c5e47bc`), `data/round3_a1_v8_frozen_holdout.json`, `data/round3_mochi_a3_from_logs.json`, `data/round3_unified_report.json`.

#### Priority 1 — `iris_vllm.py` Dynamic Rendezvous Port Fix (RESOLVED & LIVE-VERIFIED)

- **Root cause & fix (`d3fdf458002`):** `lib/marin/src/marin/inference/iris_vllm.py` hardcoded `_MASTER_PORT = 29500` and `_DATA_PARALLEL_RPC_PORT = 13345`, causing `DistNetworkError: EADDRINUSE` when co-located GB200 pods shared an IP/host network. Replaced with ephemeral port allocation (`_allocate_free_ports(count=2)` on rank 0 propagated to followers via `VllmCoordinatorActor.vllm_ports()`) and stripped ephemeral `--master-port` / `--data-parallel-rpc-port` from the compile-cache key in `lib/marin/src/marin/inference/vllm_cache.py`.
- **Verification:** `19/19` unit tests pass in `tests/inference/test_iris_vllm.py`. Live-verified across **10 separate `16× GB200` Mochi launches** (`5` A3+GPQA runs + `5` standalone `64k` GPQA runs = `160` GB200 GPUs total) with **zero `TCPStore` `EADDRINUSE` failures**.

#### Priority 2 — Expanded Real-Harness A3 (`13/13` Dec External, `8/8` Frontier, `6/6` Valid Oct External, `5/5` Mochi)

All models scored on the identical `19`-task verified Daytona `Terminus-2` benchmark across `k ∈ {0%, 50%, 75%}` (`57` episodes/model; `GradedRolloutInterrupted` excluded as invalid per QC #2). `oct-gpt-oss-20b` failed `19/19` requests with HTTP `500` (`openai_harmony.HarmonyError: failed to download or load vocab file` under CoreWeave inference-worker egress isolation) and is excluded as `n_valid=0`, leaving `6/6` valid October external models.

| Panel (`data/round3_unified_report.json` & `data/round3_mochi_a3_from_logs.json`) | Target | `GPQA-D` ρ (pairs) | `C10` ρ (pairs) | `A3 k=0%` valid ρ | `A3 k=50%` valid ρ | `A3 k=75%` valid ρ | `A3 all3` valid ρ (pairs) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Dec External All (`n=13`)** | `agent_6_mean` | **`+0.9615`** (`73/78`) | **`+0.9231`** (`71/78`) | `+0.7978` (`62/78`) | `+0.8430` (`64/78`) | `+0.2545` (`46/78`) | `+0.7637` (`61/78`) |
| **Dec Frontier `>=47%` (`n=8`)** | `agent_6_mean` | **`+0.9762`** (`27/28`) | **`+0.6905`** (`22/28`) | `+0.3593` (`18/28`) | `+0.5629` (`20/28`) | `-0.2755` (`11/28`) | `+0.4048` (`18/28`) |
| **Oct External Valid (`n=6`)** | `oct_agent_8_mean` | **`+1.0000`** (`15/15`) | **`-0.3714`** (`6/15`) | `+0.8117` (`12/15`) | `+0.7590` (`10/15`) | `+0.7714` (`12/15`) | **`+0.8286`** (`13/15`) |
| **Mochi Family (`n=5`, `285` eps)** | `agent_6_mean` | — | *(see Ph4)* | `+0.2052` (`6/10`) | `-0.1539` (`4/10`) | `+0.1539` (`5/10`) | `-0.1000` (`5/10`) |
| **Mochi RL Trajectory (`n=4`)** | `agent_6_mean` | — | *(see Ph4)* | `+0.1054` (`3/6`) | `-0.7379` (`1/6`) | `+0.0000` (`3/6`) | `-0.4000` (`2/6`) |

- **Key Priority 2 conclusions:**
  1. **Real-harness A3 cleanly rescues `C10`'s October failure (`-0.3714 -> +0.8286`, `13/15 = 86.7%` pairs)**, proving live execution removes `C10`'s cross-family format/thinking mismatch on small-active models (`oct-k2-horizon-mova-36b`, `oct-gemma-4-26b-a4b`, `oct-qwen3.6-35b-a3b`).
  2. **Yet `GPQA-Diamond` (`+0.962`, `+0.976`, `+1.000`) beats BOTH `C10` and `19`-task A3 on every single cross-family panel**, and on December (`n=13` and `n=8` frontier), `A3 k=50%` (`+0.843` / `+0.563`) trails BOTH `GPQA-D` and `C10` (`+0.923` / `+0.691`) at `~15–20×` higher GPU cost than `C10`.
  3. **Within Mochi (`n=5`, `285/285` episodes):** A3 detects the large `+10.01 pp` SFT jump (`mochi-sft-400407 -> sft2`: `k0 27.8%->52.9%`, `k50 47.4%->55.6%`, `k75 57.9%->66.7%`), but `N=19` binary tasks (`SE ≈ 11.5 pp`) cannot resolve `1–4 pp` RL deltas (`big-mochi-rl-step105 -> step150 -> step200`: `all3` moves `42.1% -> 41.7% -> 47.9%`, missing the `-2.80 pp` regression at `step200`).

#### Priority 3 — Fresh Strictly Disjoint 5-Domain A1 Prose-Intent Judge (`v8_a1_final`, Single Frozen Blind Holdout)

- **Fresh disjoint dataset (`build_a1_v8_fresh.py`):** Built `200` dev + `200` strictly disjoint holdout items (`20 good + 20 bad` per domain across all 5 real domains, verified zero overlap with `v6_pilot` via prefix-stripped full-text hashes). Solved Round 2's missing `swe_repair`/`terminal` cross-teacher pairs by sourcing passing multi-teacher pairs from `openswe` (`707` multi-teacher tasks) and `v95-facet-atlas-v2` (`391` shards), paired with stage-balanced (50/50 early vs mid/late) `v2` hard distractors.
- **Strict blinding & pre-registration:** All `200` holdout items were stripped of labels, randomly permuted, and adjudicated **100% blind** across 4 independent subagents (`131 acceptable`, `65 bad`, `4 ambiguous`), sealed and pushed at `d3fdf458002` before any judge ran on holdout. Rubric iteration (`R12`, `R15–R23` on `Beam-1.0-501B`; `R12–R19` on `Qwen3.8-27B`) ran strictly on `a1_v8_dev.json`. Pre-registered **`R21_AND_R15_nothink_ens`** (`R21_strict_guard_nothink` ∩ `R15_contradiction_nothink` on `Beam-1.0-501B`) at `4998c5e47bc` (cleaned DEV: **`FAR = 2.99% [2/67]`**, **`TAR = 90.91% [120/132]`**, `0%` FAR on `4/5` domains).
- **Single frozen blind holdout result (`amb193-r3-a1-v8-holdout-frozen-beam501b`, `50.5s` inference / `1.086 GB200-hr`, `data/round3_a1_v8_frozen_holdout.json`):**

| Domain (`v8` Blind Holdout, `R21_AND_R15_nothink_ens`) | Blind-Cleaned FAR (`95% Wilson CI`) | Blind-Cleaned TAR (`95% Wilson CI`) | Gate (`FAR<=5%` & `TAR>=85%`) |
| --- | --- | --- | --- |
| **`terminal`** | **`0.0%`** (`0/12`, `[0.0%, 24.3%]`) | **`85.7%`** (`24/28`, `[68.5%, 94.3%]`) | **PASS BOTH** |
| **`browsing_search`** | **`0.0%`** (`0/8`, `[0.0%, 32.4%]`) | **`96.8%`** (`30/31`, `[83.8%, 99.4%]`) | **PASS BOTH** |
| `swe_repair` | `37.5%` (`3/8`, `[13.7%, 69.4%]`) | `96.7%` (`29/30`, `[83.3%, 99.4%]`) | Miss FAR (`3` false accepts) |
| `math_code` | **`0.0%`** (`0/17`, `[0.0%, 18.4%]`) | `73.9%` (`17/23`, `[53.5%, 87.5%]`) | Pass FAR, miss TAR |
| `long_context_retrieval` | **`0.0%`** (`0/20`, `[0.0%, 16.1%]`) | `57.9%` (`11/19`, `[36.3%, 76.9%]`) | Pass FAR, miss TAR |
| **Overall Blind-Cleaned (`n=196`, `pf=2`)** | **`4.62%`** (`3/65`, **`[1.58%, 12.71%]`**) | **`84.73%`** (`111/131`, **`[77.59%, 89.89%]`**) | **PASS FAR (`<=5%`), 1 item (`0.27 pp`) shy of TAR (`85%`)** |
| *Overall Raw Uncleaned (`n=200`)* | *`33.0%` (`33/100`)* | *`82.0%` (`82/100`)* | *(confirms ~35% valid-alt noise in raw `v2`)* |

- **Priority 3 verdict:** Major improvement over Round 2 (`TAR` up `+3.9 pp` to `84.73%`, **`0/57 [0.0%]` FAR across `4/5` domains**, `terminal` now passes both gates alongside `browsing_search`, and `long_context_retrieval` FAR cut from `15.8% -> 0.0%`), finishing **1 item (`0.27 pp`) shy of the strict 5-domain combined gate** (`4.62%` FAR / `84.73%` TAR). Usable immediately as a high-precision prose-intent band on `browsing_search` + `terminal` (`0/20` FAR, `54/59 = 91.5%` TAR) with `Beam-1.0-501B` (`50.5s` / `1.09 GB200-hr`).

#### Priority 4 — Full-Length Hinted GPQA-D (`64k` on `5/5` Mochi, `96k` on Snowball)

- **Timeout-resilience fix:** Initial `concurrency=32` `64k/96k` runs hit silent `httpx.ReadTimeout` aborts inside `ThreadPoolExecutor.__exit__`. Fixed `score_hinted_gpqa_r2.py` (graceful fail-closed retries, `concurrency=16` Mochi / `12` Snowball, `25`-item progress logging), yielding **`timeouts=0` across all `1,980` Mochi `64k` rollouts**.

| Mochi Checkpoint (`64k`, `timeouts=0`, `1,980` rollouts) | Paired `Agent-6` | `H=0` unhinted (`ls`, mean tok) | `rr_hnt` hinted (`ls`, mean tok) | `lik_probAUC` *(0-gen)* | `lik_logpAUC` *(0-gen)* | `GB200-hr` |
| --- | --- | --- | --- | --- | --- | --- |
| `mochi-sft-400407` | `28.07%` | **`64.65%`** (`29.3%`, `23.3k`) | `78.79%` (`17.7%`, `14.8k`) | `0.5035` | `-0.9546` | `54.16` |
| `big-mochi-rl-step105` | `35.09%` | **`75.25%`** (`14.1%`, `16.9k`) | `87.37%` (`9.1%`, `11.8k`) | `0.4985` | `-0.9652` | `42.20` |
| `big-mochi-rl-step200` (`-2.80 pp`) | `36.33%` | **`77.27%`** (`8.1%`, `14.4k`) | `87.88%` (`4.0%`, `9.5k`) | `0.4997` | `-0.9624` | `37.03` |
| `mochi-sft2-404731` | `38.08%` | `67.17%` (`26.8%`, `21.4k`) | `80.30%` (`16.2%`, `13.7k`) | `0.5001` | `-0.9931` | `51.02` |
| `big-mochi-rl-step150` (PEAK) | **`39.13%`** | **`78.79%`** (`9.6%`, `14.8k`) | `87.88%` (`6.1%`, `10.8k`) | `0.4965` | `-0.9726` | `38.42` |

- **Mochi `64k` (`n=5`) & Snowball `96k` findings (`data/round3_unified_report.json`):**
  1. **Full-length unhinted `H=0` (`h0_acc`) WINS over hinting — and catches `step150 -> step200`!** Across all 5 Mochi checkpoints, `h0_acc` achieves **`ρ = +0.7000` (`8/10`)**, and across the **`4`-checkpoint Mochi RL trajectory (`sft-400407 -> rl105 -> rl150 -> rl200`)** it reaches **`ρ = +1.0000` (`6/6 = 100%` pairs right!)**, peaking at `step150` (`78.79%`) and dropping **`-1.52 pp`** at `step200` (`77.27%`) even as length-stops continue dropping (`9.6% -> 8.1%`), proving the drop is not a truncation artifact.
  2. **Round-robin hinting (`rr_hnt`) strictly HURTS at full length:** `rr_hnt` trails unhinted `h0_acc` on Mochi (`+0.616` vs `+0.700`), saturates at an `87.88%` ceiling (tying `step150 = step200` and missing the regression), and doubles compute cost (`396` vs `198` rollouts; `222.8 GB200-hr` total vs `~110 GB200-hr` for `H=0` alone).
  3. **Zero-generation `hint_likelihood` inverts on Mochi just as it did on Snowball:** `lik_logp_auc = -0.8000` (`[-1.0, -0.111]`, `2/10`) and `lik_prob_auc = -0.6000` (`3/10`), ranking worst checkpoint `mochi-sft-400407` #1 (`0.5035`) and peak `step150` last (`0.4965`).
  4. **Snowball `96k` vs `24k` (completed `2/5`; `3/5` still queued/running under `cw-rno2a` H100 contention):** Raising `max_tokens` from `24k -> 96k` lifted `snowball-v0.2` from `52.53% (ls=35.4%)` to **`70.20% (ls=4.0%)`** (matching official GPQA-D `70.20%` verbatim! `rr_hnt = 82.32% [ls=1.5%]`, `6.48 H100-hr`), cleanly beating `snowball-v0.1` (`62.12% [ls=5.1%]`, `rr_hnt = 80.30% [ls=1.0%]`, `2.00 H100-hr`) and confirming truncation was what broke `24k` Snowball. Remaining 3 Snowball `96k` runs (`0921-sft`, `1005-sft`, `arm-a`) will be appended on completion.

#### Priority 5 — Hinted GPQA-D Scaling Law (`Mochiko d512 -> d1536` + `Mochi d6144` SFT)

| Checkpoint (`32k` Mochiko / `64k` Mochi) | Width $d$ | `H=0` (`ls`) | `rr_hnt` (`ls`) | `lik_probAUC` *(0-gen)* | `lik_logpAUC` *(0-gen)* | `lik_h0_acc` |
| --- | --- | --- | --- | --- | --- | --- |
| `mochiko-d512-sft` | `512` | `0.00%` (`86.9%`) | `0.50%` (`78.3%`) | **`0.2434`** | `-1.6014` | `28.28%` |
| `mochiko-d1024-sft` | `1024` | `9.09%` (`20.7%`) | `14.65%` (`17.2%`) | **`0.2677`** | `-1.6449` | `24.24%` |
| `mochiko-d1536-sft` | `1536` | `3.53%` (`83.3%`) | `10.61%` (`67.7%`) | **`0.3082`** | `-1.3110` | `26.26%` |
| `mochi-sft-400407` | `6144` | `64.65%` (`29.3%`) | `78.79%` (`17.7%`) | **`0.5035`** | `-0.9546` | `45.96%` |

- **Hinted scaling-law finding (`d768-v3` still running):** Across 12× width scaling (`d512 -> d6144`), **zero-generation `lik_prob_auc` scales perfectly monotonically (`ρ = +1.000`, $R^2 = 0.944$)**, whereas generative `32k` GPQA-D (both unhinted `H=0` and hinted `rr_hnt`) suffers `68%–87%` degenerate repetition length-stops on `d512` and `d1536`, inverting `d1024 > d1536` (`ρ = +0.800`). Thus `hint_likelihood` works only across huge pretraining/scale gaps (`12×` width) and **inverts** within RL/SFT optimization (`-0.60` to `-1.00`), whereas full-length unhinted `H=0` works for strong SFT/RL models (`>= 67B`) but breaks on small repetitive SFT models.

## Final decision

- Selected approach and evidence: **Complete program verdict across Phases 1–4, Top-Cluster Robustness, Mochiko Ladder, Multi-Band Pilot, Round 2 Follow-Up (`36.58 net / 40.12 gross GPU-hr`), and Round 3 Uncapped Follow-Up (`COORD-0435-uncapped`, `549.92` finished + `17.97` in-flight GPU-hr):**
  1. **What worked:**
     - **Full-length unhinted `GPQA-Diamond` (`H=0` at `64k/96k`, NO hinting):** Single strongest predictor across **every cross-family panel** — **`+0.9615` (`73/78`)** on Dec-13, **`+0.9762` (`27/28`)** on `n=8` Dec frontier (`>=47%`), and **`+1.0000` (`15/15`)** on Oct-6 — **AND** at full `64k` length on Mochi (`5/5`, `timeouts=0`), unhinted `h0_acc` reaches **`ρ = +0.7000` (`8/10`)** overall and **`ρ = +1.0000` (`6/6`)** on the `4`-checkpoint Mochi RL trajectory (`sft400407 -> rl105 -> rl150 -> rl200`), **catching the `step150 -> step200` `-2.80 pp` late-RL regression (`78.79% -> 77.27%`)** at `~1/15th` the cost of full Agent-6 (`~20–27 GB200-hr/ckpt` for `H=0` alone vs `298 GB200-hr/ckpt` Agent-6). Pairing cheap `C10_plain` screening (`100%` frontier recall, `0.00 pp` regret) with full-length `GPQA-Diamond` on survivors reaches `+0.978` on Dec-13 and `+0.944` on Dec-25.
     - **`C10` / `C10_plain` + paired IRT item weighting (wide post-training selection & close RL screening):** decisively beats Paloma, Uncheatable, and raw-trace BPB across post-training (`partial(C10 | Paloma + Uncheatable) = +0.954` Marin, `+0.884` Dec external; `C10_plain = +0.939` pooled Dec-25; improves on `5/5` Mochiko+Mochi `ctx262k -> sft` transitions where Paloma/Uncheatable invert `5/5`; `+1.000` on Snowball trained-4 at `0.45 H100-hr/ckpt`). Paired `C10` with held-out IRT `top50`/`fisher` weighting cuts `big-mochi-rl` conditional `MDD_80%` to `0.55–0.57 pp` (`6.39–6.98 GB200-hr/pair`, `~5,900–7,000x` conditional Fisher info/GB200-hr vs `596.2 GB200-hr/pair` Agent-6, clean repeat null `z = -0.21` to `+0.50`). **Hard boundary:** single-step proxies do not catch late-RL multi-turn regressions (`big-mochi-rl-step150 -> step200`) and invert on October small-active cross-family models (`-0.3714`), so pair fast IRT-`C10` screening with full-length `GPQA-Diamond` / periodic live Agent-6 checkpoints.
     - **Interface Bands `B1` + harness-native `B2` (low-to-mid post-training ladders):** `0.47 H100-hr` total across Mochiko SFT (`d512 -> d1536`) produces a clean monotonic staircase (`B1`: `0.7% -> 85.3%`, `ρ = +1.000`; `B2`: `0.0% -> 54.7%`, `ρ = +0.949`) and `20.7 pp` unsaturated spread on frontier harness-native tool choice & irrelevance (drop saturated BFCL splits).
     - **A1 prose-intent LLM judge (partial-band pass on `browsing_search` + `terminal`):** On the brand-new strictly disjoint blind `v8` holdout (`d3fdf458002`, `4998c5e47bc`), pre-registered `Beam-1.0-501B R21_AND_R15_nothink_ens` (`50.5s` / `1.09 GB200-hr`) **passes `FAR <= 5%` (`4.62% [3/65]`, `0/57 [0.0%]` FAR across `4/5` domains)** and lands `1` item (`0.27 pp`) shy of the 5-domain `TAR >= 85%` gate (`84.73% [111/131]`), passing **both gates** on `browsing_search` (`0.0% / 96.8%`) and `terminal` (`0.0% / 85.7%`).
     - **Pretraining / base-model scaling:** `Uncheatable-eval` BPB (`+0.857` across 13 base→post lineages) beats Paloma (`+0.643`) cross-lab; within a fixed recipe (`Mochiko d512 -> d6144`), Paloma, `C10_plain`, and zero-gen `lik_prob_auc` all track width at `ρ = +1.000`.
     - **Marin infrastructure fix:** Fixed hardcoded `_MASTER_PORT = 29500` in `lib/marin/src/marin/inference/iris_vllm.py` (`19/19` unit tests, live-verified across `10` separate `16× GB200` Mochi jobs with zero `TCPStore` `EADDRINUSE` errors).
  2. **What did NOT work (NO-GO / rejected):**
     - **Hinted GPQA-D (`rr_hinted` & zero-gen `hint_likelihood`) — NO-GO vs unhinted full-length `GPQA-D`:** Removing truncation (`64k` Mochi, `96k` Snowball) rescued **unhinted `H=0`** (`snowball-v0.2` jumped `52.53% -> 70.20%`, Mochi RL trajectory hit `+1.000`), **not hinting**: `rr_hinted` trails unhinted `H=0` on both Snowball (`+0.600` vs `+0.800`) and Mochi (`+0.616` vs `+0.700`), saturates at `87.88%` ceiling on Mochi RL (missing `step150 -> step200`), and doubles compute cost. Zero-gen `hint_likelihood` **inverts on both Snowball (`-0.900 / -1.000`) and Mochi (`-0.800 / -0.600`)**.
     - **Real-harness A3 (`N=19` Daytona `Terminus-2` gold-prefix tasks) — NO-GO as a frontier or RL replacement (rescues October only):** Even expanded to `n=13` Dec external, `n=8` frontier, `n=6` valid Oct external, and `n=5` Mochi, `k=75%` collapses on December (`+0.255` all-13, `-0.276` frontier) from ceiling compression; `k=50%` trails both `GPQA-D` and `C10` on Dec-13 (`+0.843` vs `+0.962 / +0.923`) and Dec frontier (`+0.563` vs `+0.976 / +0.691`); and on Mochi (`n=5`), `N=19` binary tasks (`SE ≈ 11.5 pp`) fail completely on `1–4 pp` RL deltas (`k0=+0.205, k50=-0.154, all3=-0.100`). Its one genuine win is rescuing `C10`'s October small-active inversion (`-0.371 -> +0.829`), where `GPQA-D (+1.000)` still wins.
     - **A1 prose-intent LLM judge (full 5-domain combined gate):** Misses `TAR >= 85%` by `1` item overall (`84.73%`) and misses per-domain gates on `swe_repair` (`37.5%` FAR on `n=8`), `math_code` (`73.9%` TAR), and `long_context_retrieval` (`57.9%` TAR).
     - **Earlier Phase 1–4 rejections:** Variants A/B/D and Paloma/Uncheatable for post-training, `C12`, unstandardized byte-LL margins, discrete pick accuracy, generic XML wrapping across families, `256`-tok short-think, direction-blind `Magnitude_top25`, naive bank expansion without IRT filtering, and on-policy RL choice banks (`ρ = -0.964`).
- Marin contribution PRs: **Candidate ready:** the `lib/marin/src/marin/inference/iris_vllm.py` + `vllm_cache.py` dynamic rendezvous port fix (`d3fdf458002`, `19/19` tests, live-verified on `160` GB200s) is clean and ready to promote to a Marin draft PR upon request. All `#193` code, manifests, sealed reports, and focused tests are archived on `codex/193-agentic-macro-bpb`.
- Remaining background addenda (4 H100 jobs still finishing; will append without changing verdict): `mochiko-d768-sft-v3` (`1× H100`) and the remaining 3 `cw-rno2a` Snowball `96k` runs (`snowball-0921-sft`, `snowball-arm-a`, `snowball-1005-sft`).
- Open questions:
  1. **Controlled same-recipe strong base-model ladder:** Testing `base_Uncheatable` vs `base_Paloma` vs `base_C10_plain` across `>= 10–15` strong base checkpoints trained with one fixed SFT+RL recipe.
  2. **Scaled A3 (`N >= 60–100` tasks) vs full-length `GPQA-Diamond`:** Whether scaling real-harness A3 `k=50%` to `>= 60–100` tasks reduces binomial noise enough to beat `GPQA-Diamond (+0.976)` inside the frontier cluster or catch `2–3 pp` late-RL regressions at lower cost than full Agent-6.
  3. **Band B promotion:** Running the `mochiko-d1536` no-tool SFT adversarial ablation (Component E) if `B1/B2` is promoted to standard Marin evals.

## Reproduce

This section gives every commit, script, Iris command, model revision/path, bank construction rule, serving configuration, variant hash, Finelog GPU-hour query, and S3/Filer manifest needed to reproduce all four phases of `#193`.

- **Research branch:** `marin-community/marin-logbooks` branch [`codex/193-agentic-macro-bpb`](https://github.com/marin-community/marin-logbooks/tree/codex/193-agentic-macro-bpb) (exact reproducibility commit pinned in `#193` Links and `index/193-agentic-macro-bpb.md`).
- **Pre-registration & milestone commits on `codex/193-agentic-macro-bpb`:**
  - Phase 1 dataset & results: `7106262953d` (`v1` manifest), `b07648e14ad` (`v1` 20-checkpoint report)
  - Phase 2 Step 1 dev-frozen finalists (`phase2_finalists.json`, SHA-256 `be609b1d8abe8109a41a57b17f18d638b6539b4c4694736819c31a6b47431397`): `40076c94bd8`
  - Phase 2 Step 2 outside results (`53/54`): `c66d573cc2a`; Milestone 4 (`54/54` + native tool-call & short-think diagnostics): `e89f26a4a20`
  - Phase 3 pre-registration (`phase3_preregistration.json`, SHA-256 `f2c0b1963306d9cb5a180fdf4420af0d93ed187f2bf942242d15e2441bb6aba4`): `a2270200c39`; Phase 3 results (`59/59`): `592785b8981`
  - Phase 4 pre-registration (`phase4_preregistration.json`, freeze SHA-256 `2b76b8ffacc9af236a4bc6bd54bdc1a8a0a7981cdbb02ee9c2c85a132ff40f6b` at `835e8859216`, username-redacted HEAD SHA-256 `3298f5aaa2b48935bb8ab2ec776c7536859cfb41df1ca1d6b097984636eb454a`): `835e8859216`; Phase 4 results (`15` RL checkpoints + `11` Phase 4 GPU jobs): `07e8de9f36f`
- **Abbreviations & units used throughout:**
  - **BPB**: bits per UTF-8 byte (`(sum_nll_nats / sum_utf8_bytes) * log2(e)`, lower is better).
  - **Agent-6 (`agent_6_mean`)**: equal-weight macro mean (%) across Marin's 6 December agentic benchmarks (`tb2` = Terminal-Bench 2, `ds-1000`, `ot-tblite`, `swebench-multilingual`, `swebench-pro-hard`, `swebench-science`) under eval policy `marin-2026-12-10`.
  - **All-23 (`all_23_mean`)**: equal-weight macro mean (%) across all 23 benchmarks in `marin-2026-12-10`.
  - **Oct-8 (`oct_agent_8_mean`)**: equal-weight macro mean (%) across the 8 agentic benchmarks in October's `marin-2026-10` eval suite: `swebench-verified`, `tb2-recovery`, `ot-tblite-recovery`, `ds-1000-local`, `bfclparity-pi`, `bixbench-pi`, `tau3-pi`, `SOTOPIA-hard`.
  - **`SWE+DS` (`swe_ds_mean`)**: equal-weight mean `0.5 * (swebench-multilingual + ds-1000)` used for the 9 Snowball merge variants that only had those two agentic benchmarks evaluated.
  - **`#155 AgMic / ChatMac`**: Hublot `#155` teacher pass rates — `agentic_micro` (micro-averaged pass rate across all `#155` agentic seed tasks) and `chat_macro` (macro-averaged pass rate across `#155` non-agentic chat suites).
  - **`iSNR` (item SNR)**: `std(model_scores, ddof=1) / mean(item_bootstrap_sd_per_model)` across models on a panel (`500`–`2,000` stratified item bootstrap resamples).
  - **`sSNR` (serving SNR) & `repDiff`**: `repDiff = |score(snowball-v0.2) - score(snowball-v0.2-repeat)|` from a single repeat-serve pair, and `sSNR = std(model_scores, ddof=1) / repDiff` (single-pair sensitivity indicator, not a multi-run standard deviation).
  - **`zbits_norm` (`C10`)**: per-question z-standardized softmax cross-entropy loss in bits on byte-normalized candidate log-likelihoods (`ll_j / utf8_bytes_j`, lower is better; in Phase 4 paired tables `M0_c10_zbits = -zbits_norm` is sign-aligned so higher = better).
  - **`MDD_80%`**: conditional minimum detectable RL-step delta at 80% power (`alpha=0.05` two-sided), `2.80158 * SE_paired / |slope_per_pp|` in Agent-6 percentage points (`pp`), treating the fitted OLS calibration slope `slope_per_pp` as fixed (sampling-resolution estimate; does not propagate slope uncertainty or systematic proxy bias).
  - **VR**: variance reduction ratio `SE_unpaired / SE_paired`.
  - **IRT**: Item Response Theory discrimination slope `a_i = Cov(m_i, Ag6) / Var(Ag6)` fit on prior checkpoints (`Snowball -> Mochi` uses 5 Snowball checkpoints for item selection and 7 existing Mochi checkpoints for the MDD conversion slope; `Mochi -> BigMochi` fits both on the 7 existing Mochi checkpoints, which include `mochi-sft-400407` in 3/6 held-out pairs; wholly disjoint 3-pair RL-vs-RL `MDD_80%` is `0.44 pp` top-50% / `0.37 pp` Fisher).
  - **LOO**: leave-one-out / leave-pair-out cross-validation across RL checkpoints.

### Shared Serving, Scoring, and Canonical Variant Definitions

- **Container & vLLM release pins (CUDA graphs ALWAYS ON; never `--enforce-eager`):**
  - Iris task container image: `ghcr.io/marin-community/iris-task:latest` (Python 3.12).
  - Default Marin vLLM GPU release (`lib/marin/src/marin/external_dependencies.py`): tag `marin-vllm-gpu-20261118-47a8e415bff1`, source commit `47a8e415bff17b9376f02d9b92edcc67e962eaee`, version `0.0.0.dev20261118+marin.47a8e415bff1.cu132`, PyTorch `2.14.1+cu132`, wheel SHA-256 `d013b4815e17d0e642ec5965c09f73fc8703f068010240c9e0457d989768db17` (`aarch64` SM10.0 GB200) and `fc2a147c5d068d389f8094ed137b9f731d2fa81cfe143af575a4c3d2ce8a7962` (`x86_64` SM9.0 H100).
  - Model-specific vLLM pins (`logbooks/193-agentic-macro-bpb/configs/`): Mistral 5 uses `configs/vllm_releases/mistral5-0df539f37.json` (`marin-vllm-gpu-mistral5-0df539f37-r2`, commit `0df539f37e6f9fb2653e195da412edf03b91e633`, `x86_64` SHA-256 `a2dfd9969319696059b1e90b1931209041a40546bf21bc46c71f13656a3f906e`); Inkling-2-Small uses upstream nightly `0.34.1rc1.dev13+g12eb1d4ee` (`cu132`); Hy4-NVFP4, GLM-5.3-AWQ-INT4, and Muse-Spark-Open-816B use upstream nightly `0.36.0rc1.dev373+g4bbd03628` (`cu132`).
  - Marin serving geometries:
    - **Snowball (`67B-A2B`)**: `4x H100`, `TP=1, DP=4, EP=4` (`--enable-expert-parallel`), `bfloat16`, `max_model_len=131072`, `max_num_batched_tokens=7168`, `max_num_seqs=32`, CUDA graphs ON, tokenizer `marin-community/marin-tokenizer-tools@3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09` (`experiments/evaluation/serve/models/open-athena/Marin-Snowball-67B-A2B-v0.1.yaml`).
    - **Mochi (`535B-A23B`)**: `4x4 = 16x GB200`, `TP=1, DP=16, EP=16` (`--enable-expert-parallel`), `bfloat16`, `max_model_len=131072`, `max_num_batched_tokens=2048`, `max_num_seqs=64`, `cudagraph_mode=FULL_AND_PIECEWISE` with `splitting_ops=["vllm::unified_attention_with_output","vllm::unified_kv_cache_update","vllm::grug_moe_short_conv"]`, tokenizer `marin-community/marin-tokenizer-tools@3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09` (`experiments/evaluation/serve/models/open-athena/Mochi-SFT-step400407.yaml`).
    - **External & Base models**: served via `experiments/evaluation/serve/models/...` and `logbooks/193-agentic-macro-bpb/configs/models/*.yaml` (exact per-model `TP/DP/EP`, `max_model_len`, and `dtype` in the 70-model inventory table below; CUDA graphs ON).
- **Canonical variant definitions & SHA-256 hashes (over canonical sorted JSON):**
  - **`C10_midlate_k6_hard_zbits`** (SHA-256 `7c6e7d5661b332c07bbc18d081bac887ced34813727a7f0902634a57dd63a427`): 5 real-env domains (`swe_repair`, `terminal`, `browsing_search`, `math_code`, `long_context_retrieval`), decisive actions only, `turn_third in {"mid", "late"}` (`827` Qs), `K=6` `hard_only` (`near_miss -> same_trace -> hard_domain -> easy_domain`), per-question `zbits_norm` on `ll_j / utf8_bytes_j`, equal-weight macro mean across the 5 domains. Marin checkpoints use pre-tokenized `MARIN_CHAT_TEMPLATE` (`nothink`); Milestone 4 native diagnostics use each model's native tool-call template (`nothink`).
  - **`C10_plain_midlate_k6_hard_zbits`** (SHA-256 `10b344dcd361c0602d9df9410c8941d9fbc4a6a4daa53742755426ae134667c5`): identical 827 questions, `K=6` `hard_only` pool, and `zbits_norm` formula as `C10`, rendered with template-free plain text (`System:` / `User:` / `Assistant:` / `Observation:` / `Action: name(args)`), raw `/v1/completions` prompt logprobs (`add_special_tokens=True` with explicit `bos_token` prepend when declared in `tokenizer_config.json`), `max_prefix_tokens=14336`.
  - **Phase 4 Fix 2b IRT (`IRT_slope_top50`, `IRT_fisher_weighted`)** (spec SHA-256 `da6a9f7b7003a4f3fac7d9df8719d7095a812a945eef8631c3f0e8c903974be9`): fit `a_i = Cov(m_i, Ag6) / Var(Ag6)` and residual variance `r_i` strictly on disjoint training checkpoints (`Snowball -> Mochi` or `7 existing Mochi -> held-out big-mochi-rl`); `IRT_slope_top50` retains the top 50% positive-slope items per domain (`n=413`), `IRT_fisher_weighted` weights each item by `max(0, a_i) / (r_i + median(r))` normalized within each domain (`n=510`).
- **Eval ground-truth sources & Phase 1–3 vs Phase 4 reconciliation:**
  - **December policy (`marin-2026-12-10`)**: `s3://marin-us-east-02a/marin/evals/policy-marin-2026-12-10-*` (`84/84` exact `record.json` directories for the 14 matched Phase 4 checkpoints pinned in `data/phase4_december_eval_paired.json`, with `snowball-1005-sft` using its authoritative `14.65%` score in `data/december_scores.json`; Marin 20-checkpoint campaign scores pinned in `data/december_scores.json`, SHA-256 `e12a5279b8820d4a1ac55835fe47a0a7f6486a14e87a12235b9e6fd95cbae4ec`; external scores pinned in `data/phase2_outside_models.json`, SHA-256 `b8d8adad99f86bc72c2e1e0641fc7eaddb71a646fe2163da3c4d90e9daa7db6a`).
  - **October policy (`marin-2026-10`) & `#155` Hublot teacher pass rates**: pinned in `data/phase2_outside_models.json` (`scripts/hublot_teacher_rates.py`).
  - **Ground-truth score provenance & discrepancy reconciliation (`december_scores.json` vs `phase4_december_eval_paired.json`):**
    1. *Single-archive vs campaign-average sampling (`0.00–0.88 pp` deltas on Mochi & `snowball-v0.1`)*: `data/december_scores.json` (used in Phases 1–3) compiles multi-repeat campaign leaderboard scores (Snowball v0.2 card, `marin-logbooks#191`, `#181`), whereas `data/phase4_december_eval_paired.json` (used in Phase 4) extracts per-task trial means from **one** pinned `policy-marin-2026-12-10-*` FineStore archive per `(checkpoint, benchmark)` so exact `source_row`-paired bootstrap SEs can be computed across identical task sets.
    2. *Explicit correction for `snowball-1005-sft` (`14.65%` vs `22.6741%`)*: the checkpoint scored in Phases 1–4 (`inputs/1005`, `open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.10.05@ac60d9401820`) has authoritative December Agent-6 score **`14.65%`** (`data/december_scores.json`: TB2 `10.86%`, DS-1000 `38.0%`, OT-TBLite `24.05%`, SWE-ml `15.0%`, SWE-pro-hard `0.0%`, SWE-science `0.0%`). The initial Phase 4 extraction accidentally mapped `snowball-1005-sft` to the later packed-EOT archive `policy-marin-2026-12-10-snowball-67b-a2b-packed-1005-eot-262k-*` (`Agent-6 = 22.6741%`). **Fix applied uniformly across all targets, paired stats, timing medians, and summaries:** `extract_december_eval_paired.py` omits `packed-1005-eot`, `data/phase4_december_eval_paired.json` retains only the **14 matched checkpoints (`84` archives, `2` Snowball adjacent pairs)**, `analyze_phase4.py` applies a single `excluded_archive_ckpts = {"snowball-1005-sft"}` guard across targets/lookups/timings/eval summaries while keeping authoritative `14.65%` from `december_scores.json`, and `data/phase4_report.json` was updated accordingly (Snowball eval median `137.7 H100-hr/pair`, `M0 slope_snowball r^2 = 0.920 / rho = 1.000`, `snowball-arm-a -> v0.2` `MDD_80% = 2.52 pp`, cross-family `Snowball -> Mochi` IRT `top50` `MDD_80% = 0.99 pp` close RL / `1.05 pp` held-out `big-mochi-rl`). All Mochi-only and `Mochi -> BigMochi` results are unaffected.

    | Checkpoint | Phases 1–3 (`december_scores.json`) | Phase 4 Single-Archive (`phase4_december_eval_paired.json`) | Delta (`pp`) | Reason |
    | --- | ---: | ---: | ---: | --- |
    | `snowball-0921-sft` | `7.05` | `7.0505` | `+0.00` | Exact match |
    | `snowball-1005-sft` | **`14.65`** *(authoritative for `inputs/1005`)* | *omitted* *(was `22.6741` from later `packed-1005-eot`)* | `+8.02` | Quarantined from `phase4_december_eval_paired.json`; `14.65%` used in `phase4_report.json` |
    | `snowball-v0.1` | `17.54` | `17.8318` | `+0.29` | Single FineStore archive vs campaign card |
    | `snowball-arm-a` | `21.93` | `21.9294` | `-0.00` | Exact match |
    | `snowball-v0.2` | `22.98` | `22.9580` | `-0.02` | Rounding |
    | `mochi-sft-400407` | `28.17` | `28.0666` | `-0.10` | Single archive (`swebench-pro-hard` 11.76 vs 21.6, `swebench-ml` 28 vs 23) |
    | `mochi-launch28` | `29.67` | `29.3384` | `-0.33` | Single archive vs campaign card |
    | `mochi-105-treatment` | `29.53` | `30.3043` | `+0.77` | Single archive vs campaign card |
    | `mochi-115-treatment` | `30.77` | `31.6488` | `+0.88` | Single archive vs campaign card |
    | `mochi-105-control` | `31.62` | `32.4669` | `+0.85` | Single archive vs campaign card |
    | `mochi-launch27` | `33.57` | `33.5538` | `-0.02` | Exact match |
    | `mochi-sft2-404731` | `37.95` | `38.0775` | `+0.13` | Single archive vs campaign card |
- **Decontamination & deduplication rule (shared across Phases 1, 2, 4c, 4d):** exact 13-gram word-shingle scan (`experiments/sft_new_mix/scan_sft_stores.py:read_index`) against Marin's official 45-eval `marin-2026-12-10` index `s3://marin-us-east-02a/marin/analysis/contam_report/sft_1005_update_2026_12_08/index.npz` (digest `47845b3fa42b12fbf25b41a565bd1af2`), deduplicated by unique `pool_task_key` / `task_id` before split assignment or question sampling.

### Phase 1 — Six-Domain Four-Variant Pilot (`20` Marin Checkpoints + Repeat Control)

- **Bank construction (`v1`)**: `scripts/build_dataset.py` (seed `20261228`, reference policy `unsloth/Muse-Spark-Open-816B-A42B-NVFP4` from `s3://marin-rno2a/marin/users/<user>/seedtasks/rollouts-20261222-agentic-v2`; 6 domains: `swe_repair`, `terminal`, `browsing_search`, `tool_schemas`, `math_code`, `long_context_retrieval`; `300–1,000` decontaminated traces/domain; Variant C built with 1 gold + up to 7 distractors). Manifest: `data/dataset_manifest.json`, `s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v1/manifest.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2F%3Cuser%3E%2Fagentic-macro-bpb%2Fv1%2Fmanifest.json)), mirrored to `marin-us-east-08a` (`12/12` shards verified).
- **Commands (Iris):**
  ```bash
  # 1. Build v1 dataset (cw-rno2a CPU)
  uv run iris --cluster=marin job run --job-name amb193-v1-build --target-cluster cw-rno2a     --priority INTERACTIVE --enable-extra-resources --cpu 8 --memory 32g     --tracking-category data-processing --tracking-gh-issue marin-community/marin-logbooks#193     --secret-behavior isolate --secret-ref secret/tasks/users/me/hf --     uv run python logbooks/193-agentic-macro-bpb/scripts/build_dataset.py

  # 2. Score one checkpoint (all 20 Marin checkpoints + snowball-v0.2-repeat; score_checkpoint.py reads cluster from december_scores.json)
  uv run iris --cluster=marin job run --job-name amb193-v1-score-<ckpt> --target-cluster <cluster> \
    --priority INTERACTIVE --enable-extra-resources --cpu 2 --memory 8g --disk 16g \
    --tracking-category evaluation --tracking-gh-issue marin-community/marin-logbooks#193 \
    --secret-behavior isolate --secret-ref secret/tasks/users/me/hf -- \
    uv run python logbooks/193-agentic-macro-bpb/scripts/score_checkpoint.py \
      --checkpoint-id <ckpt> --priority interactive \
      --dataset-root s3://<bucket>/marin/users/<user>/agentic-macro-bpb/v1 \
      --output-path s3://<bucket>/marin/users/<user>/agentic-macro-bpb/v1/scores/<ckpt>.json

  # 3. Regenerate analysis_report.json (10,000 model bootstrap resamples, seed=20261228)
  uv run iris --cluster=marin job run --job-name amb193-v1-analyze --target-cluster cw-rno2a     --priority INTERACTIVE --enable-extra-resources --cpu 4 --memory 16g     --tracking-category evaluation --tracking-gh-issue marin-community/marin-logbooks#193 --     uv run python logbooks/193-agentic-macro-bpb/scripts/analyze_results.py       --out-s3 s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v1/analysis_report.json
  ```
- **Report artifact**: `data/analysis_report.json` & `s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v1/analysis_report.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2F%3Cuser%3E%2Fagentic-macro-bpb%2Fv1%2Fanalysis_report.json)).

### Phase 2 & Milestone 4 — Variant C Refinement (`v2`), `54` Models & Native-Template Diagnostics

- **Bank construction (`v2`)**: `scripts/build_phase2_choices.py` (seed `20261228`; `300` primary decisive questions/domain across 6 domains + non-decisive ablation rows = `1,809` questions; strict `50/50` `dev`/`held_out` split by `pool_task_key` with split-isolated donor distractor pools; up to `K=16` choices across 4 explicit tiers `near_miss`, `same_trace`, `hard_domain`, `easy_domain`; paired `<=4,096`-token truncated prefixes; 13-gram decontaminated). Manifest: `data/phase2_choice_manifest.json`, `s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v2/manifest.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2F%3Cuser%3E%2Fagentic-macro-bpb%2Fv2%2Fmanifest.json)), mirrored to `marin-us-east-08a` (`6/6` shards verified).
- **Commands (Iris):**
  ```bash
  # 1. Build v2 choice bank (cw-rno2a CPU)
  uv run iris --cluster=marin job run --job-name amb193-v2-build --target-cluster cw-rno2a     --priority INTERACTIVE --enable-extra-resources --cpu 8 --memory 32g     --tracking-category data-processing --tracking-gh-issue marin-community/marin-logbooks#193     --secret-behavior isolate --secret-ref secret/tasks/users/me/hf --     uv run python logbooks/193-agentic-macro-bpb/scripts/build_phase2_choices.py

  # 2. Step 1: Score Marin checkpoints (full 1,809 Qs x 16 choices) & freeze dev finalists (10,000 resamples, seed=20261228)
  uv run iris --cluster=marin job run --job-name amb193-v2-score-<ckpt> --target-cluster <cluster>     --priority INTERACTIVE --enable-extra-resources --cpu 2 --memory 8g --disk 16g     --tracking-category evaluation --tracking-gh-issue marin-community/marin-logbooks#193     --secret-behavior isolate --secret-ref secret/tasks/users/me/hf --     uv run python logbooks/193-agentic-macro-bpb/scripts/score_phase2_choices.py       --checkpoint-id <ckpt> --target-cluster <cluster> --priority interactive       --dataset-root s3://<bucket>/marin/users/<user>/agentic-macro-bpb/v2       --output-path s3://<bucket>/marin/users/<user>/agentic-macro-bpb/v2/scores/<ckpt>.json --score-trunc
  uv run iris --cluster=marin job run --job-name amb193-v2-step1-analyze --target-cluster cw-rno2a     --priority INTERACTIVE --enable-extra-resources --cpu 4 --memory 16g     --tracking-category evaluation --tracking-gh-issue marin-community/marin-logbooks#193 --     uv run python logbooks/193-agentic-macro-bpb/scripts/analyze_phase2_variants.py       --out-s3 s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v2/phase2_step1_report.json

  # 3. Step 2: Score all 34 external models (827 mid+late 5-domain Qs) & regenerate phase2_step2_report.json
  #    Conditional per-model overrides (see data/phase2_outside_models.json & configs/):
  #    - Mistral 5 (`t155-mistral-5-flash-preview`): add `--vllm-release-path logbooks/193-agentic-macro-bpb/configs/vllm_releases/mistral5-0df539f37.json`
  #    - Models requiring custom vLLM env vars: pass `--vllm-env KEY=VALUE`; plain-text fallback: `--plain-transcript`
  uv run iris --cluster=marin job run --job-name amb193-v2-ext-<model_id> --target-cluster <cluster> \
    --priority INTERACTIVE --enable-extra-resources --cpu 2 --memory 8g --disk 16g \
    --tracking-category evaluation --tracking-gh-issue marin-community/marin-logbooks#193 \
    --secret-behavior isolate --secret-ref secret/tasks/users/me/hf -- \
    uv run python logbooks/193-agentic-macro-bpb/scripts/score_phase2_choices.py \
      --model-yaml <yaml_path> --model-name <model_id> --target-cluster <cluster> --priority interactive \
      --dataset-root s3://<bucket>/marin/users/<user>/agentic-macro-bpb/v2 \
      --output-path s3://<bucket>/marin/users/<user>/agentic-macro-bpb/v2/scores_step2/<model_id>.json \
      --domains swe_repair terminal browsing_search math_code long_context_retrieval --decisive-only --turn-thirds mid late
  uv run iris --cluster=marin job run --job-name amb193-v2-step2-analyze --target-cluster cw-rno2a \
    --priority INTERACTIVE --enable-extra-resources --cpu 4 --memory 16g \
    --tracking-category evaluation --tracking-gh-issue marin-community/marin-logbooks#193 -- \
    uv run python logbooks/193-agentic-macro-bpb/scripts/analyze_phase2_outside.py \
      --finalists-json logbooks/193-agentic-macro-bpb/data/phase2_finalists.json \
      --out-s3 s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v2/phase2_step2_report.json

  # 4. Milestone 4: Native tool-call & 256-tok short-think diagnostic on 5 October models & regenerate milestone4_report.json (10,000 model / 2,000 item bootstrap, seed=20261228)
  uv run iris --cluster=marin job run --job-name amb193-m4-diag-<model_id> --target-cluster cw-rno2a \
    --priority INTERACTIVE --enable-extra-resources --cpu 2 --memory 8g --disk 16g \
    --tracking-category evaluation --tracking-gh-issue marin-community/marin-logbooks#193 \
    --secret-behavior isolate --secret-ref secret/tasks/users/me/hf -- \
    uv run python logbooks/193-agentic-macro-bpb/scripts/score_phase2_native_diag.py \
      --model-yaml <yaml_path> --model-name <model_id> --target-cluster cw-rno2a --priority interactive \
      --dataset-root s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v2 \
      --output-path s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v2/scores_m4_diag/<model_id>.json \
      --think-budget 256
  uv run iris --cluster=marin job run --job-name amb193-m4-analyze --target-cluster cw-rno2a \
    --priority INTERACTIVE --enable-extra-resources --cpu 4 --memory 16g \
    --tracking-category evaluation --tracking-gh-issue marin-community/marin-logbooks#193 -- \
    uv run python logbooks/193-agentic-macro-bpb/scripts/analyze_milestone4.py \
      --out-s3 s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v2/milestone4_report.json
  ```
- **Report artifacts**: `data/phase2_step1_report.json` (`s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v2/phase2_step1_report.json`), `data/phase2_step2_report.json` (`s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v2/phase2_step2_report.json`), `data/milestone4_report.json` (`s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v2/milestone4_report.json`).

### Phase 3 — Paloma & Uncheatable Controls, `C10_plain`, and `13` Base→Post Pairs (`59/59` Models)

- **Corpus construction (`v3/perplexity_corpus`)**: `scripts/build_phase3_perplexity_corpus.py` (deterministic sequential prefix capped at `1,048,576` UTF-8 bytes/subset, chunk target `10,000` bytes, scored in `<=4,096`-token windows): all **16 Paloma subsets** (`16,128,429` bytes from `s3://marin-us-east-02a/marin/raw/paloma-detok/{subset}/val/`) + all **7 Uncheatable-eval subsets** (`7,340,042` bytes from `ziqing-huang/uncheatable_eval@185c463882a8ae0f203e51ae5852d8cf4fe299cf`). Manifest: `data/phase3_perplexity_manifest.json` (SHA-256 `24aa409996e8957569239c9efed651758ba56f7a2c95f25ba1873c1f20b3a630`), `s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v3/perplexity_corpus/manifest.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2F%3Cuser%3E%2Fagentic-macro-bpb%2Fv3%2Fperplexity_corpus%2Fmanifest.json)), mirrored to `marin-us-east-08a` and `marin-us-east-02a`.
- **Commands (Iris):**
  ```bash
  # 1. Build Paloma + Uncheatable corpus (cw-rno2a CPU)
  uv run iris --cluster=marin job run --job-name amb193-p3-build-ppl-corpus --target-cluster cw-rno2a     --priority INTERACTIVE --enable-extra-resources --cpu 4 --memory 16g     --tracking-category data-processing --tracking-gh-issue marin-community/marin-logbooks#193     --secret-behavior isolate --secret-ref secret/tasks/users/me/hf --     uv run python logbooks/193-agentic-macro-bpb/scripts/build_phase3_perplexity_corpus.py

  # 2. Launch unified scoring fleet for all 59 models (20 Marin + 13 Dec + 13 Oct + 13 Base; submits Iris jobs running score_phase3_all.py on cw-rno2a, cw-us-west-01a, cw-us-east-08a at INTERACTIVE priority, cpu=2, mem=8g, disk=16g)
  uv run python logbooks/193-agentic-macro-bpb/scripts/launch_phase3_fleet.py --wave all --concurrency 16

  # 3. Regenerate phase3_report.json (10,000 bootstrap resamples, seed=20261229, forward & reverse partial Spearman)
  uv run iris --cluster=marin job run --job-name amb193-p3-analyze-final --target-cluster cw-rno2a     --priority INTERACTIVE --enable-extra-resources --cpu 4 --memory 16g     --tracking-category evaluation --tracking-gh-issue marin-community/marin-logbooks#193 --     uv run python logbooks/193-agentic-macro-bpb/scripts/analyze_phase3.py       --out-s3 s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v3/phase3_report.json
  ```
- **Report artifact**: `data/phase3_report.json` & `s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v3/phase3_report.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2F%3Cuser%3E%2Fagentic-macro-bpb%2Fv3%2Fphase3_report.json)).

### Phase 4 (`COORD-1820`) — Close RL Resolution, IRT Selection, `v4_bigbank` & On-Policy Contexts

- **Bank construction (`v4`)**:
  - `v4_bigbank`: `scripts/build_phase4_bigbank.py` (seed `20261229`, `3,200` `mid+late` decisive `K=6` `hard_only` questions = `640 x 5` real-env domains from `#155` `Muse-Spark-Open`, 13-gram decontaminated). Manifest: `data/phase4_bigbank_manifest.json` (SHA-256 `f3f9f8f4315afc84a862ad636ae8b0ee92f1a07d48d8f1abdf21147ef9d74898`), `s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v4/bigbank/manifest.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2F%3Cuser%3E%2Fagentic-macro-bpb%2Fv4%2Fbigbank%2Fmanifest.json)), mirrored to `marin-us-east-08a` (`5/5` shards verified).
  - `v4_onpolicy_choice` & `v4_onpolicy_group`: `scripts/build_phase4_onpolicy.py` (seed `20261229`, built from 3 Mochi RL `exports/run-records` FineStore archives in `data/phase4_preregistration.json`, `phase == "train"`, `outcome.status == "graded"`, 13-gram decontaminated, `dropped_contam = 2`: `1,000` `K=6` hard on-policy choice Qs + `549` same-prompt GRPO pass-vs-fail continuation contrasts). Manifests: `data/phase4_onpolicy_choice_manifest.json` (SHA-256 `96b067a1d6f8252f0bde6ca4a2244cbfc0f45dc8b43cf05e35d8a7a2cc92ddb3`, `s3://marin-us-east-08a/marin/users/<user>/agentic-macro-bpb/v4/onpolicy_choice/manifest.json`, [Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2F%3Cuser%3E%2Fagentic-macro-bpb%2Fv4%2Fonpolicy_choice%2Fmanifest.json)) and `data/phase4_onpolicy_group_manifest.json` (SHA-256 `2215980d43a7dd7de5de2dc0aa6e67046c4821779ef2a4bfc00ad3bc9a52f0f4`, `s3://marin-us-east-08a/marin/users/<user>/agentic-macro-bpb/v4/onpolicy_group/manifest.json`, [Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2F%3Cuser%3E%2Fagentic-macro-bpb%2Fv4%2Fonpolicy_group%2Fmanifest.json)), both mirrored to `marin-rno2a` (`3/3` shards verified).
- **Commands (Iris):**
  ```bash
  # 1a. Extract exact paired marin-2026-12-10 Agent-6 task rewards (source_row key, 10,000 bootstrap, seed=20261229)
  uv run iris --cluster=marin job run --job-name amb193-p4-extract-dec-evals-v2 --target-cluster cw-us-east-08a \
    --priority INTERACTIVE --enable-extra-resources --cpu 4 --memory 16g \
    --tracking-category evaluation --tracking-gh-issue marin-community/marin-logbooks#193 -- \
    uv run python logbooks/193-agentic-macro-bpb/scripts/extract_december_eval_paired.py \
      --out-s3 s3://marin-us-east-08a/marin/users/<user>/agentic-macro-bpb/v4/december_eval_paired.json --emit-b64-gz

  # 1b. Decode the emitted gzip/base64 JSON payload from the completed Iris job logs to a local file
  uv run iris --cluster=marin job logs /<user>/amb193-p4-extract-dec-evals-v2 --max-lines 5000 \
    | python3 -c 'import base64,gzip,re,sys; m=re.search(r"<<<DEC_EVAL_PAIRED_GZ_B64_START>>>(.*?)<<<DEC_EVAL_PAIRED_GZ_B64_END>>>",sys.stdin.read(),re.S); chunks=[ln.split("|",1)[-1].strip() for ln in m.group(1).splitlines() if ln.strip()]; open("/tmp/raw_december_eval_paired.json","wb").write(gzip.decompress(base64.b64decode("".join(chunks))))'

  # 1c. Enrich extracted JSON with Finelog marin-cw GPU-hour wall-clock intervals (produces unique_inference_jobs, ag6_eval_union_seconds, total_agent6_gpu_hours)
  uv run python logbooks/193-agentic-macro-bpb/scripts/enrich_december_eval_finelog.py \
    --input /tmp/raw_december_eval_paired.json \
    --output logbooks/193-agentic-macro-bpb/data/phase4_december_eval_paired.json

  # 2. Build v4_bigbank (cw-rno2a CPU) & v4_onpolicy banks (cw-us-east-08a CPU)
  uv run iris --cluster=marin job run --job-name amb193-p4-build-bigbank --target-cluster cw-rno2a \
    --priority INTERACTIVE --enable-extra-resources --cpu 8 --memory 32g \
    --tracking-category data-processing --tracking-gh-issue marin-community/marin-logbooks#193 \
    --secret-behavior isolate --secret-ref secret/tasks/users/me/hf -- \
    uv run python logbooks/193-agentic-macro-bpb/scripts/build_phase4_bigbank.py
  uv run iris --cluster=marin job run --job-name amb193-p4-build-onpolicy-v3 --target-cluster cw-us-east-08a \
    --priority INTERACTIVE --enable-extra-resources --cpu 8 --memory 64g \
    --tracking-category data-processing --tracking-gh-issue marin-community/marin-logbooks#193 \
    --secret-behavior isolate --secret-ref secret/tasks/users/me/hf -- \
    uv run python logbooks/193-agentic-macro-bpb/scripts/build_phase4_onpolicy.py

  # 3. Launch 11 Phase 4 GPU scoring jobs (submits Iris jobs running score_phase4_banks.py at INTERACTIVE priority, cpu=2, mem=8g, disk=16g; 7 Mochi on cw-us-east-08a, 4 Snowball on cw-rno2a)
  uv run python logbooks/193-agentic-macro-bpb/scripts/launch_phase4_fleet.py --concurrency 16

  # 4. Regenerate phase4_report.json (10,000 paired bootstrap resamples, seed=20261229; pass --dec-eval-paired <path_or_s3> to override the committed data/phase4_december_eval_paired.json)
  uv run iris --cluster=marin job run --job-name amb193-p4-analyze-final-v2 --target-cluster cw-rno2a \
    --priority INTERACTIVE --enable-extra-resources --cpu 4 --memory 16g \
    --tracking-category evaluation --tracking-gh-issue marin-community/marin-logbooks#193 -- \
    uv run python logbooks/193-agentic-macro-bpb/scripts/analyze_phase4.py \
      --dec-eval-paired logbooks/193-agentic-macro-bpb/data/phase4_december_eval_paired.json \
      --out-s3 s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v4/phase4_report.json --emit-b64-gz
  ```
- **GPU-hour accounting source (Finelog `marin-cw` SQL, measured vs estimated costs):**
  - **Measured December Agent-6 eval cost (`596.2 GB200-hr/pair` Mochi, `137.7 H100-hr/pair` Snowball):** `scripts/enrich_december_eval_finelog.py` queries Finelog `marin-cw` (`iris.controller_db__jobs`), matching `109/110` unique inference & eval jobs across the 14 matched Phase 4 checkpoints (`84` FineStore archives; `snowball-1005-sft` omitted), deduplicates shared inference servers per checkpoint, and takes the interval union of the 6 Agent-6 eval jobs inside each shared server window. The single unmatched record (`mochi-sft-400407` `tb2` eval job `/<user>/eval-20261214-142613-mochi-sft-step400407-.../curated-eval-bf0e1000`) had a matched parent inference server (`52,535.5s` = `233.49 GB200-hr`), so that server's full wall span is retained as a conservative upper bound.
    ```sql
    SELECT job_id, "cluster", state,
           min(started_at) AS started_at,
           max(finished_at) AS finished_at,
           max(num_tasks) AS num_tasks
    FROM "iris.controller_db__jobs"
    WHERE job_id IN (<inference_and_eval_job_ids_from_record_json>)
    GROUP BY job_id, "cluster", state
    ```
  - **Measured vs estimated proxy costs:** full-bank Phase 4 timings (`v4_bigbank` `32.60`, `v4_onpolicy_choice` `10.47`, `v4_onpolicy_group` `4.84 GB200-hr/pair`) and Phase 3 standalone `C10_plain` (`6.18 GB200-hr/ckpt` end-to-end incl. perplexity) are **directly measured** inside `score_phase4_banks.py` / `score_phase3_all.py`. By contrast, Phase 4's `8.90 GB200-hr/pair` (`C10` 827 Qs × 6 choices) and `6.39–6.98 GB200-hr/pair` (IRT 413 / 510 Qs) are **proportional estimates** from the measured full-`v2` runs (`2 × (measured vLLM startup + full-bank scoring × subset_choices / total_scored_choices)`), assuming linear scaling in candidate count and fixed startup; prefix-length variation across selected items could shift actual standalone IRT runtimes slightly.

### Artifact Verification & Unit Tests

- **Single-job in-region S3 verification (`scripts/verify_artifacts.py`, job `amb193-verify-all-artifacts-v2` on `cw-rno2a`, 2026-12-30):** verified **46/46** direct artifacts (`v1`–`v4` manifests, reports, decontamination index, Mochi RL rollout archives, and internal checkpoint `config.json` files), **12/12** `v1` shards (both buckets), **6/6** `v2` shards (both buckets), **5/5** `v4_bigbank` shards (both buckets), **3/3** `v4_onpolicy_choice` and **3/3** `v4_onpolicy_group` shards (both buckets), **59/59** `v3/scores`, **11/11** `v4/scores/*`, and **84/84** matched December Agent-6 FineStore `record.json` archives (verified within the `90/90` pre-quarantine superset) — **zero missing artifacts**.
  ```bash
  uv run iris --cluster=marin job run --job-name amb193-verify-all-artifacts --target-cluster cw-rno2a     --priority INTERACTIVE --enable-extra-resources --cpu 4 --memory 8g     --tracking-category evaluation --tracking-gh-issue marin-community/marin-logbooks#193 --     uv run python logbooks/193-agentic-macro-bpb/scripts/verify_artifacts.py
  ```
- **Local focused unit tests (`22/22` passing) & top-cluster / Mochiko re-analysis:**
  ```bash
  uv run python logbooks/193-agentic-macro-bpb/scripts/analyze_topcluster.py
  uv run python logbooks/193-agentic-macro-bpb/scripts/launch_mochiko_fleet.py --s3-user-prefix <user> --target-cluster cw-us-east-02a --priority interactive
  uv run python logbooks/193-agentic-macro-bpb/scripts/analyze_mochiko.py --scores-root s3://marin-us-east-02a/marin/users/<user>/agentic-macro-bpb/v5_mochiko/scores --emit-b64-gz
  uv run pytest -o addopts="" logbooks/193-agentic-macro-bpb/scripts/test_*.py
  ```

### Complete Scored Model Inventory (`70` Unique Checkpoints & Models)

<details>
<summary>Expand all 70 scored models (20 Marin Snowball/Mochi + 3 held-out big-mochi-rl + 34 Phase 2 external + 13 Phase 3 pre-SFT bases)</summary>

| Model ID | Group / Family | HF `repo@revision` or S3 Path | Serving Geometry (`TP/DP/EP`, `max_len`, `dtype`) |
| --- | --- | --- | --- |
| `snowball-0921-sft` | Marin `snowball` (Ph1–4) | `s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226/inputs/lean0921` | 4×H100 `TP=1, DP=4, EP=4, len=131072, bf16` |
| `snowball-1005-sft` | Marin `snowball` (Ph1–4) | `s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226/inputs/1005` | 4×H100 `TP=1, DP=4, EP=4, len=131072, bf16` |
| `snowball-v0.1` | Marin `snowball` (Ph1–4) | `open-athena/Marin-Snowball-67B-A2B-v0.1@adc0078a19a4383bc998fcdb43867b3360baf5f3` | 4×H100 `TP=1, DP=4, EP=4, len=131072, bf16` |
| `snowball-arm-a` | Marin `snowball` (Ph1–4) | `s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226/inputs/arm-a` | 4×H100 `TP=1, DP=4, EP=4, len=131072, bf16` |
| `snowball-v0.2` | Marin `snowball` (Ph1–4) | `s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226/inputs/v02` | 4×H100 `TP=1, DP=4, EP=4, len=131072, bf16` |
| `snowball-m1-b` | Marin `snowball` (Ph1–4) | `s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226/m1-b` | 4×H100 `TP=1, DP=4, EP=4, len=131072, bf16` |
| `snowball-m1-c` | Marin `snowball` (Ph1–4) | `s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226/m1-c` | 4×H100 `TP=1, DP=4, EP=4, len=131072, bf16` |
| `snowball-m1-d` | Marin `snowball` (Ph1–4) | `s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226/m1-d` | 4×H100 `TP=1, DP=4, EP=4, len=131072, bf16` |
| `snowball-m1-ties` | Marin `snowball` (Ph1–4) | `s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226/m1-ties` | 4×H100 `TP=1, DP=4, EP=4, len=131072, bf16` |
| `snowball-lean-100` | Marin `snowball` (Ph1–3) | `s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226/lean-100` | 4×H100 `TP=1, DP=4, EP=4, len=131072, bf16` |
| `snowball-lean-adaptive-100` | Marin `snowball` (Ph1–3) | `s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226/lean-adaptive-100` | 4×H100 `TP=1, DP=4, EP=4, len=131072, bf16` |
| `snowball-lean-adaptive-08` | Marin `snowball` (Ph1–3) | `s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226/lean-adaptive-08` | 4×H100 `TP=1, DP=4, EP=4, len=131072, bf16` |
| `snowball-lean-routed` | Marin `snowball` (Ph1–3) | `s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226/lean-routed` | 4×H100 `TP=1, DP=4, EP=4, len=131072, bf16` |
| `mochi-sft-400407` | Marin `mochi` (Ph1–4) | `s3://marin-us-east-08a/marin/models/mochi-sft/hero-sft-fullab-step393k-v2/step-400407/2af3f828aa-cpu-a1` | 16×GB200 `TP=1, DP=16, EP=16, len=131072, bf16` |
| `mochi-105-control` | Marin `mochi` (Ph1–4) | `s3://marin-us-east-02a/marin/users/<user>/checkpoints/mochi-rl/mochi-loop-judge-control-805ebafc4e-in-a45fbd4e/2026.11.25/exports/global_step_50/policy` | 16×GB200 `TP=1, DP=16, EP=16, len=131072, bf16` |
| `mochi-105-treatment` | Marin `mochi` (Ph1–4) | `s3://marin-us-east-02a/marin/users/<user>/checkpoints/mochi-rl/mochi-loop-judge-treatment-805ebafc4e-in-a45fbd4e/2026.11.25/exports/global_step_50/policy` | 16×GB200 `TP=1, DP=16, EP=16, len=131072, bf16` |
| `mochi-115-treatment` | Marin `mochi` (Ph1–4) | `s3://marin-us-east-02a/marin/users/<user>/checkpoints/mochi-rl/mochi-closure-compiler-treatment-805ebafc4e-in-a45fbd4e/2026.11.25/exports/global_step_50/policy` | 16×GB200 `TP=1, DP=16, EP=16, len=131072, bf16` |
| `mochi-launch27` | Marin `mochi` (Ph1–4) | `s3://marin-us-east-02a/marin/users/<user>/checkpoints/mochi-rl/mochi-combined-105-115-treatment-2e222b05c7-in-1902fb0e/2026.12.11.3/exports/global_step_50/policy` | 16×GB200 `TP=1, DP=16, EP=16, len=131072, bf16` |
| `mochi-launch28` | Marin `mochi` (Ph1–4) | `s3://marin-us-east-02a/marin/users/<user>/checkpoints/mochi-rl/big-mochi-26066da83d-in-b2bf0967-resume-step-11/2026.11.25/exports/global_step_24/policy` | 16×GB200 `TP=1, DP=16, EP=16, len=131072, bf16` |
| `mochi-sft2-404731` | Marin `mochi` (Ph1–4) | `s3://marin-us-east-08a/marin/models/mochi-sft2/ricardo-lean-repair-books/step-404731/hf` | 16×GB200 `TP=1, DP=16, EP=16, len=131072, bf16` |
| `big-mochi-rl-step105` | Marin `mochi` held-out RL (Ph4) | `s3://marin-us-east-02a/marin/users/<user>/checkpoints/mochi-rl/train-long-levanter-10rack-171a75fe8f-in-5e29b6e4-resume-step-55/2026.11.25/checkpoint-scores/a6eaaeccd1e5/exports/global_step_105/policy` | 16×GB200 `TP=1, DP=16, EP=16, len=131072, bf16` |
| `big-mochi-rl-step150` | Marin `mochi` held-out RL (Ph4) | `s3://marin-us-east-02a/marin/users/<user>/checkpoints/mochi-rl/train-long-levanter-10rack-45664051f3-in-3483c47d-resume-step-110/2026.11.25/checkpoint-scores/a54ddc2b553f/exports/global_step_150/policy` | 16×GB200 `TP=1, DP=16, EP=16, len=131072, bf16` |
| `big-mochi-rl-step200` | Marin `mochi` held-out RL (Ph4) | `s3://marin-us-east-02a/marin/users/<user>/checkpoints/mochi-rl/train-long-levanter-10rack-b0b13b7b6d-in-59542a09-resume-step-160/2026.11.25/exports/global_step_200/policy` | 16×GB200 `TP=1, DP=16, EP=16, len=131072, bf16` |
| `muse-glimmer-30b` | External `december_baseline` (Ph2–3) | `meta-models/Muse-Glimmer-30B@cec94fcfd6512f2cfe708138c32533b346ea4f69` | `TP=2, DP=1, EP=False, len=131072, bf16` |
| `nvidia-nemotron-3.5-super-vl-120b-a12b-bf16` | External `december_baseline` (Ph2–3) | `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16@fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe` | `TP=4, DP=1, EP=False, len=262144, bf16` |
| `nvidia-nemotron-3-super-120b-a12b-bf16` | External `december_matrix_extra` (Ph2–3) | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16@2dc98e2afe4face0e4ce40972a915c45368bd34a` | `TP=4, DP=1, EP=False, len=262144, bf16` |
| `qwen3.8-27b` | External `december_baseline` (Ph2–3) | `Qwen/Qwen3.8-27B@37561816e66b5b9153b1b64c10968c18c1e6f4a0` | `TP=2, DP=1, EP=False, len=262144, bf16` |
| `gemma-4-31b-it` | External `december_baseline` (Ph2–3) | `google/gemma-4-31B-it@842da3794eaa0b77d5f08bae87a17459d91ff475` | `TP=4, DP=1, EP=False, len=262144, bf16` |
| `granite-4.2-30b` | External `december_baseline` (Ph2–3) | `ibm-granite/granite-4.2-30b@9e668ce1c538387ef24d3644e9b0606647762636` | `TP=4, DP=1, EP=False, len=131072, bf16` |
| `deepseek-v4.1-flash-1017` | External `december_baseline` (Ph2) | `deepseek-ai/DeepSeek-V4.1-Flash-1017@08c8657f02291e11b6f6b63e0e16014f8e748518` | `TP=8, DP=1, EP=False, len=262144, bf16` |
| `inkling-2-small` | External `december_baseline,hublot_155_teacher` (Ph2–3) | `thinkingmachines/Inkling-2-Small@885d78bfca61a7e9a498e33cfa7ad35850533b8c` | 4×GB200 `TP=4, DP=1, EP=False, len=262144, NVFP4` (`experiments/evaluation/serve/models/thinkingmachines/Inkling-2-Small.yaml`) |
| `k2-horizon-375b-a23b` | External `december_baseline` (Ph2–3) | `IFM/K2-Horizon-375B-A23B@7a17b47a74b9371e71ed64b4080192e01caa6174` | `TP=4, DP=1, EP=True, len=262144, bf16` |
| `command-a-plus-05-2026-bf16` | External `december_baseline` (Ph2–3) | `CohereLabs/command-a-plus-05-2026-bf16@5fb6fde5fd12ff89356aae552e11883bc49f069b` | `TP=4, DP=1, EP=False, len=131072, bf16` |
| `mistral-large-4-1t-a52b` | External `december_baseline` (Ph2–3) | `mistralai/Mistral-Large-4-1T-A52B@6c0166e17ab8a3d504ff1553804abec9fb0993dc` | `TP=4, DP=1, EP=False, len=262144, bf16` |
| `trinity-large-thinking` | External `december_baseline` (Ph2–3) | `arcee-ai/Trinity-Large-Thinking@6d0ca02131d134c9a94d8964ed57b6d088e9e655` | `TP=4, DP=1, EP=True, len=262144, bf16` |
| `beam-1.0-501b-a23b-nvfp4` | External `december_baseline` (Ph2–3) | `reflection/Beam-1.0-501B-A23B-NVFP4@bf06a4cef0664104f4dec6b2dd6777c5ff8be2d8` | `TP=4, DP=1, EP=False, len=262144, bf16` |
| `glm-5.3-flash` | External `december_baseline` (Ph2–3) | `zai-org/GLM-5.3-Flash@46a050bec13002ad29ee795c16e61cf4fa3c4a9c` | `TP=4, DP=1, EP=False, len=262144, bf16` |
| `oct-kolibri-1` | External `october_baseline` (Ph2–3) | `Aleph-Alpha/Kolibri-1@e52eb4627d11516b0c01de49210ab5a4e4061444` | `TP=2, DP=1, EP=False, len=73728, bf16` |
| `oct-k2-horizon-mova-36b` | External `october_baseline` (Ph2–3) | `IFM/K2-Horizon-MoVA-36B-A4B@7730b92d1b574e04663b04023d5d6fa83475432f` | `TP=2, DP=1, EP=True, len=73728, bf16` |
| `oct-qwen3-coder-30b` | External `october_baseline` (Ph2–3) | `Qwen/Qwen3-Coder-30B-A3B-Instruct@b2cff646eb4bb1d68355c01b18ae02e7cf42d120` | `TP=2, DP=1, EP=False, len=73728, bf16` |
| `oct-qwen3-next-80b` | External `october_baseline` (Ph2–3) | `Qwen/Qwen3-Next-80B-A3B-Instruct@9c7f2fbe84465e40164a94cc16cd30b6999b0cc7` | `TP=4, DP=1, EP=False, len=73728, bf16` |
| `oct-qwen3.6-35b-a3b` | External `october_baseline` (Ph2–3) | `Qwen/Qwen3.6-35B-A3B@995ad96eacd98c81ed38be0c5b274b04031597b0` | `TP=2, DP=2, EP=False, len=73728, bf16` |
| `oct-trinity-mini` | External `october_baseline` (Ph2–3) | `arcee-ai/Trinity-Mini@cdb81e8130815fec299cccc8f8700004b8366e1e` | `TP=2, DP=1, EP=False, len=73728, bf16` |
| `oct-gemma-4-26b-a4b` | External `october_baseline` (Ph2–3) | `google/gemma-4-26B-A4B-it@4d7ae4984b7db7de8f8457170b3f1a419ee76d52` | `TP=2, DP=1, EP=False, len=73728, bf16` |
| `oct-ling-lite-1.5` | External `october_baseline` (Ph2–3) | `inclusionAI/Ling-lite-1.5@ef1ac33ce4c3dca4bc01873b2030e6a264c5ef99` | `TP=1, DP=1, EP=False, len=32768, bf16` |
| `oct-kimi-linear-48b` | External `october_baseline` (Ph2–3) | `moonshotai/Kimi-Linear-48B-A3B-Instruct@e1df551a447157d4658b573f9a695d57658590e9` | `TP=4, DP=1, EP=False, len=73728, bf16` |
| `oct-nemotron-3-nano-30b` | External `october_baseline` (Ph2–3) | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16@bf77c3174f68ad409e1c2aa60daeb46e32d1c606` | `TP=2, DP=1, EP=False, len=73728, bf16` |
| `oct-nemotron-3.5-lightning-30b` | External `october_baseline` (Ph2–3) | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16@a9904d24bcc1d289a1950fa9d2b978c47cf903b9` | `TP=2, DP=1, EP=False, len=73728, bf16` |
| `oct-gpt-oss-20b` | External `october_baseline` (Ph2–3) | `openai/gpt-oss-20b@6cee5e81ee83917806bbde320786a8fb61efebee` | `TP=1, DP=1, EP=False, len=73728, bf16` |
| `oct-glm-4.7-flash` | External `october_baseline` (Ph2–3) | `zai-org/GLM-4.7-Flash@7dd20894a642a0aa287e9827cb1a1f7f91386b67` | `TP=2, DP=1, EP=False, len=73728, bf16` |
| `t155-deepseek-v4.1-flash-1214` | External `hublot_155_teacher` (Ph2) | `deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaad349c28fa53ee02584ff0b48c1728522` | `TP=8, DP=1, EP=False, len=262144, bf16` |
| `t155-amazon-ergo-1.0` | External `hublot_155_teacher` (Ph2) | `Amazon-FMR/Ergo@6c3135eb42c8ef2ae46eb693e1a503f57432ff26` | `TP=8, DP=2, EP=True, len=262144, bf16` |
| `t155-mistral-5-flash-preview` | External `hublot_155_teacher` (Ph2) | `mistralai/NemoChonk-Flash-422B-A24B-Preview@418b84aa0a1f4c912fe220f544f515a44b259389` | `TP=8, DP=1, EP=False, len=262144, bf16` |
| `t155-kimi-k3.1-pro-reap50` | External `hublot_155_teacher` (Ph2) | `penfever/Kimi-K3.1-Pro-REAP50@c584c8fbee992c928998ada12efc605a34d0927e` | `TP=8, DP=1, EP=False, len=262144, bf16` |
| `t155-muse-spark-open-816b` | External `hublot_155_teacher` (Ph2) | `unsloth/Muse-Spark-Open-816B-A42B-NVFP4@fc6908f53c6882d4ec48fca5ba144e41d21e1f92` | `TP=8, DP=1, EP=False, len=131072, bf16` |
| `t155-glm-5.3-awq-int4` | External `hublot_155_teacher` (Ph2) | `cyankiwi/GLM-5.3-AWQ-INT4@d56665c74c8d6bf64e96197eb46318b62a38d184` | `TP=8, DP=1, EP=False, len=131072, bf16` |
| `t155-hy4-nvfp4` | External `hublot_155_teacher` (Ph2) | `RedHatAI/Hy4-NVFP4@88e74418d42f061b06c2b99e23e5a0a8df9c1fa3` | `TP=8, DP=1, EP=False, len=98304, bf16` |
| `marin-snowball-base` | Base `snowball` (december,october, Ph3) | `open-athena/snowball-67b-a2b-base-262k-qk175-skew8@058ecaf27b9e4f37219df221a51e7d490d58ec3d` | matches paired `snowball-v0.2` YAML |
| `marin-mochi-base` | Base `mochi` (december, Ph3) | `open-athena/Marin-Mochi-535B-A23B@b666ff3cb4a1abb573c4acdc8a5c37731249c4e2` | matches paired `mochi-sft2-404731` YAML |
| `base-nemotron-3.5-super-vl-120b` | Base `nemotron` (december, Ph3) | `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Base-BF16@5d80455a9bf1305b898a1088f8824b02ba451c93` | matches paired `nvidia-nemotron-3.5-super-vl-120b-a12b-bf16` YAML |
| `base-nemotron-3-super-120b` | Base `nemotron` (december, Ph3) | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-Base-BF16@b4cc202094ea3644bc4461c9fe58ec8b6a3695eb` | matches paired `nvidia-nemotron-3-super-120b-a12b-bf16` YAML |
| `base-gemma-4-31b` | Base `gemma` (december, Ph3) | `google/gemma-4-31B@5bbc2fb1c1b2c611d06e3d9f23c170ba21659d89` | matches paired `gemma-4-31b-it` YAML |
| `base-trinity-large` | Base `trinity` (december, Ph3) | `arcee-ai/Trinity-Large-Base@b2a665b40e5d67b05fb164205cf63155f7958e2a` | matches paired `trinity-large-thinking` YAML |
| `base-nemotron-3.5-lightning-30b` | Base `nemotron` (october, Ph3) | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Base-BF16@434456c9a6753f29d24e23c95d622aaf17111b3b` | matches paired `oct-nemotron-3.5-lightning-30b` YAML |
| `base-nemotron-3-nano-30b` | Base `nemotron` (october, Ph3) | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16@e0ac9ee3dfd02be21b5479edfc2f671ed269d0a2` | matches paired `oct-nemotron-3-nano-30b` YAML |
| `base-gemma-4-26b-a4b` | Base `gemma` (october, Ph3) | `google/gemma-4-26B-A4B@24548b62aa021d562695c04aaf7758a1ea47990b` | matches paired `oct-gemma-4-26b-a4b` YAML |
| `base-qwen3-30b-a3b` | Base `qwen` (october, Ph3) | `Qwen/Qwen3-30B-A3B-Base@1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9` | matches paired `oct-qwen3-coder-30b` YAML |
| `base-kimi-linear-48b` | Base `kimi` (october, Ph3) | `moonshotai/Kimi-Linear-48B-A3B-Base@3b171c17bfc4ee348599b6781a2ca8715c21c8dc` | matches paired `oct-kimi-linear-48b` YAML |
| `base-trinity-mini` | Base `trinity` (october, Ph3) | `arcee-ai/Trinity-Mini-Base@b08c4f6038f3a6a52bc9af36b027300d85a33ffc` | matches paired `oct-trinity-mini` YAML |
| `base-ling-lite-1.5` | Base `ling` (october, Ph3) | `inclusionAI/Ling-lite-base-1.5@69500a0df79b83f9809d8d6e9284c634efb713e2` | matches paired `oct-ling-lite-1.5` YAML |

</details>

## Round 3 Addendum: Remaining 4 Hinted GPQA-D Checkpoints (`COORD-0745`)

All four remaining Round 3 Hinted GPQA-D H100 runs (`mochiko-d768-sft`, `snowball-0921-sft`, `snowball-arm-a`, `snowball-1005-sft`) completed on `cw-us-west-01a` (`BATCH`, `0` timeouts, `53.99 H100-hr` total; sealed in `data/round3_addendum_gpqa_report.json`, posted in `#193` addendum comment `issuecomment-8286789960`).

- **Snowball `96k` (`n=5` full-23 vs `Agent-6`):** unhinted `h0_acc` reaches **`ρ = +0.9000` (`9/10` pairs)**, beating round-robin `rr_hinted_acc` (`+0.8000`, `8/10`) and zero-gen `lik_prob_auc` (`+0.2000`) / `lik_logp_auc` (`-0.9000`).
- **Mochiko width ladder + `snowball-v0.2` (`n=5`):** zero-gen `lik_prob_auc` reaches **`ρ = +1.0000` (`10/10`)**, while `h0_acc` and `rr_hinted_acc` reach `+0.9000` (`mochiko-d1536-sft` inverts below `d1024` due to `75.5%` length stops).
- **Upstream Marin PR:** Dynamic vLLM rendezvous port allocation (`iris_vllm.py` + `vllm_cache.py`) opened as draft PR `marin-community/marin#14116` (`agent-generated`, CodeQL green, `153/153` inference tests passing).

## COORD-0755: Stratified Post-Trained Snowball Cohort (`N=47` Matched / `55` HF-Verified)

### Motivation & Hypothesis

Prior #193 panels (`Dec-13`, `n=8` Dec frontier, `Oct-6`, `4`-checkpoint Mochi RL, `5`-checkpoint Snowball) were small and homogeneous in agentic training, making full-length unhinted `GPQA-Diamond` appear to be the single best predictor of agentic performance (`ρ = +0.90` to `+1.00`). To test whether `GPQA-Diamond` genuinely tracks agentic capability or is confounded by agentic-training exposure (failing on chat/thinking/Math-RL Snowballs that score well on `GPQA-D` without agentic training), we built the Snowball family tree from the Marina Snowball family-tree applet (`d3b5517a-c119-4fd9-999d-362183422bf3`), `mumwelt`, and CoreWeave EvalDash archives (`61` cataloged post-trained Snowballs, `55` HF-verified across four exposure strata `L0`–`L3`).

### Protocol, Compute & Infra-Error Audit

- **Uniform scoring (`scripts/score_snowball_cohort.py`, `4x H100` `TP=1, DP=4, EP=4`, CUDA graphs ON, `BATCH`):** Each HF-verified Snowball is scored in a single vLLM session on `C10_plain` + `C10_native` (`827` mid+late 5-domain questions), full-length unhinted `GPQA-Diamond` (`198` questions, `enable_thinking=True`, up to `73,728` tokens clamped to `max_position_embeddings - 4096`, where missing from EvalDash), and uniform live real-harness `A3` (`19` verified Daytona `Terminus-2` tasks at `k=0%` and `k=50%`, `38` episodes/model).
- **Coverage & GPU-hours:** All `55/55` HF-verified models have `C10_plain` + `C10_native` JSONs; **`47/55`** are fully matched with valid `GPQA-D + C10_plain + C10_native + A3 k=0% + A3 k=50%` (`12` L0, `10` L1, `9` L2, `16` L3; exceeding the `>=40` floor), and `32` have harvested EvalDash canonical agentic composites (`swebench-verified`, `tb2-recovery`, `ot-tblite-recovery`, `bfcl`, `tau3-pi`; `>=2` benchmarks). Total cohort GPU-hours logged across completed JSONs: **`308.46 H100-hr`** (`BATCH`).
- **Strict infra-error separation:** `RolloutEngine` raises `GradedRolloutInterrupted: Rollout interrupted during attempt` specifically when `limits.attempt_timeout` (`600s`) expires while a model loops or fails to finish an episode (valid `solved=0` model failure). By contrast, `Rollout interrupted during model` / `setup` / `verifier` / `cleanup` and Daytona/HTTP/connection errors are strictly treated as infrastructure failures (excluded from denominators; any `k`-level with `<80%` valid episodes is marked `None`/absent, never `0`). Three early runs (`sb-27t-s1-wildchat`, `sb-10t-rlvr-step92`, `sb-10t-rlvr2-step146`) hit vLLM preemption (`during model`) and were cleanly re-scored on A3 with S3 stage resume; `sb-math-e11-dapo` and `sb-math-e12-grpo` (`<80%` valid A3 k=0) and 6 queued stragglers remain excluded from the matched `N=47` set.

### Stratum Summary (`N=55` HF-Verified / `N=47` Matched)

| Stratum | Exposure | Total HF | Valid GPQA-D | Valid A3 `k=0%` | Mean GPQA-D | Mean A3 `k=0%` | Mean EvalDash SWE-v | Mean `C10_plain` (zbits) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `no_agentic` (Chat / Think / Math-RL only) | L0 | 15 | 14 | 12 | 38.2% | 2.3% | — | 3.078 |
| `mixed_chat_nonagentic_rlvr` (Mixed chat / non-agentic RLVR) | L1 | 10 | 10 | 10 | 43.5% | 2.7% | 8.5% | 2.791 |
| `agentic_sft` (Agentic SFT) | L2 | 11 | 9 | 9 | 59.6% | 6.4% | 11.8% | 2.972 |
| `agentic_rl_merge` (Agentic RL / merges / releases) | L3 | 19 | 19 | 16 | 59.9% | 11.2% | 20.6% | 2.951 |

### Head-to-Head Predictors on Matched Stratified Cohort (`A3 k=0%`, `n=47`)

| Predictor | Full `ρ` (95% CI) | Full `τ-b` (95% CI) | Partial `ρ \| L0–L3` | Partial `ρ \| stratum` | Partial `ρ \| binary` | `L0` (`n=12`) | `L1` (`n=10`) | `L0+L1` (`n=22`) | `L2` (`n=9`) | `L3` (`n=16`) | `L2+L3` (`n=25`) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **`A3 k=50%` probe** | `+0.582` `[+0.34, +0.77]` | `+0.472` `[+0.26, +0.64]` | `+0.399` `[+0.09, +0.66]` | `+0.400` `[+0.09, +0.65]` | `+0.438` `[+0.13, +0.69]` | `+0.462` `[-0.36, +0.83]` | `+0.044` `[-0.66, +0.70]` | `+0.337` `[-0.08, +0.67]` | `+0.827` `[+0.43, +0.96]` | `+0.165` `[-0.42, +0.65]` | `+0.492` `[+0.11, +0.77]` |
| **`GPQA-Diamond`** | `+0.490` `[+0.23, +0.69]` | `+0.366` `[+0.17, +0.54]` | `+0.222` `[-0.07, +0.49]` | `+0.262` `[-0.01, +0.50]` | `+0.258` `[-0.03, +0.51]` | `-0.027` `[-0.57, +0.50]` | `+0.234` `[-0.45, +0.78]` | `+0.122` `[-0.31, +0.52]` | `-0.107` `[-0.89, +0.63]` | `+0.478` `[-0.07, +0.80]` | `+0.324` `[-0.09, +0.66]` |
| `C10_native` (`-zbits`) | `+0.225` `[-0.07, +0.49]` | `+0.177` `[-0.03, +0.37]` | `+0.011` `[-0.24, +0.27]` | `+0.214` `[-0.12, +0.49]` | `+0.163` `[-0.10, +0.42]` | `+0.296` `[-0.42, +0.84]` | `+0.194` `[-0.48, +0.81]` | `+0.221` `[-0.25, +0.64]` | `+0.490` `[-0.18, +0.90]` | `+0.060` `[-0.48, +0.59]` | `+0.226` `[-0.19, +0.59]` |
| `C10_plain` (`-zbits`) | `+0.133` `[-0.15, +0.40]` | `+0.109` `[-0.09, +0.31]` | `-0.072` `[-0.32, +0.20]` | `+0.086` `[-0.25, +0.41]` | `+0.079` `[-0.19, +0.35]` | `-0.067` `[-0.66, +0.61]` | `+0.288` `[-0.35, +0.81]` | `+0.125` `[-0.36, +0.59]` | `+0.401` `[-0.29, +0.87]` | `+0.080` `[-0.47, +0.65]` | `+0.088` `[-0.32, +0.49]` |

*Sensitivity (`>=60k`-token GPQA-D runs only, `n=41`):* `GPQA-D` Full `ρ = +0.553`, Partial `| L0–L3 = +0.129 [-0.25, +0.46]`, Partial `| stratum = +0.161`, `L0 = -0.009`, `L2 = -0.391`, `L2+L3 = +0.184`. `A3 k=50%` Full `ρ = +0.565`, Partial `| binary = +0.359`, `L2+L3 = +0.475`.

### Harvested EvalDash Canonical Agentic Targets (Selection-Biased Toward `L2+L3`)

| Target (`n` with GPQA) | `GPQA-D` Full `ρ` | `GPQA-D` Partial `\| L0–L3` | `GPQA-D` `L0+L1` | `GPQA-D` `L2+L3` | `C10_plain` Full `ρ` | `C10_native` Full `ρ` | `A3 k=50%` Full `ρ` |
|---|---|---|---|---|---|---|---|
| `EvalDash Agent Mean` (5-bench) (`n=31`) | `+0.749` `[+0.53, +0.87]` | `+0.659` `[+0.29, +0.85]` | `-0.071` `[-1.00, +0.68]` | `+0.562` `[+0.19, +0.82]` | `-0.268` `[-0.65, +0.17]` | `-0.257` `[-0.62, +0.17]` | `+0.250` `[-0.14, +0.60]` |
| `swebench-verified` (`n=25`) | `+0.659` `[+0.37, +0.82]` | `+0.534` `[+0.24, +0.74]` | `+0.400` `[-1.00, +1.00]` | `+0.653` `[+0.34, +0.83]` | `-0.475` `[-0.80, -0.02]` | `-0.252` `[-0.68, +0.16]` | `+0.211` `[-0.25, +0.60]` |
| `tb2-recovery` (`n=23`) | `+0.248` `[-0.23, +0.68]` | `-0.093` `[-0.53, +0.47]` | `+0.714` `[-0.23, +1.00]` | `+0.119` `[-0.44, +0.67]` | `-0.150` `[-0.56, +0.31]` | `+0.008` `[-0.43, +0.43]` | `+0.402` `[-0.08, +0.76]` |
| `ot-tblite-recovery` (`n=27`) | `+0.290` `[-0.14, +0.66]` | `+0.016` `[-0.44, +0.52]` | `+0.893` `[+0.41, +1.00]` | `-0.028` `[-0.50, +0.48]` | `-0.260` `[-0.59, +0.12]` | `-0.182` `[-0.56, +0.23]` | `+0.513` `[+0.18, +0.76]` |
| `bfcl` (`n=33`) | `+0.655` `[+0.41, +0.81]` | `+0.571` `[+0.17, +0.79]` | `-0.437` `[-0.84, +0.23]` | `+0.478` `[+0.00, +0.79]` | `-0.024` `[-0.38, +0.36]` | `-0.068` `[-0.42, +0.29]` | `-0.103` `[-0.46, +0.31]` |
| `tau3-pi` (`n=23`) | `-0.420` `[-0.68, -0.04]` | `-0.425` `[-0.65, -0.11]` | `-0.100` `[-1.00, +1.00]` | `-0.337` `[-0.64, +0.10]` | `+0.423` `[+0.02, +0.75]` | `+0.562` `[+0.18, +0.86]` | `-0.430` `[-0.72, -0.05]` |

### Diagnostic Figures

- `figures/snowball_cohort_gpqa_vs_agentic.png` — Scatter of full-length unhinted `GPQA-Diamond` vs uniform `A3 k=0%` and harvested `EvalDash Agent Mean`, colored by exposure stratum (`L0`–`L3`), exposing the high-`GPQA-D` / near-zero-agentic failure mode (`sb-mmlupro-e2`, `sb-mixed-rs-sft`, `sb-math-e6-repaired`) and the reverse R2E-Gym failure mode (`sb-ota-r2egym-30`, `sb-r2egym-new24`).
- `figures/snowball_cohort_predictors_comparison.png` — Side-by-side matched `n=47` comparison of `GPQA-D`, `-C10_plain`, and `A3 k=50%` against `A3 k=0%`, showing why `C10_plain` fails across recipes (`L1` mixed non-agentic RLVR attains the lowest `C10_plain` bits `2.639–2.781` despite `2.7%` `A3 k=0%`).
- `figures/snowball_cohort_stratum_correlations.png` — Two-panel forest plot of full, partial (`| stratum`), and per-stratum Spearman `ρ` with 95% bootstrap CIs across both `A3 k=0%` and `EvalDash Agent Mean`.

### Key Findings & Revised Claim

1. **The user's objection is confirmed:** On the full stratified `N=47` Snowball cohort spanning `L0`–`L3`, `GPQA-Diamond`'s correlation with uniform real-harness agentic performance (`A3 k=0%`) drops from `+0.90–+1.00` (prior small homogeneous panels) to **`ρ = +0.490 [+0.23, +0.69]`** (`τ = +0.366`), and **collapses to statistical insignificance once agentic-training exposure is controlled**: `Partial | L0–L3 = +0.222 [-0.07, +0.49]`, `Partial | stratum = +0.262 [-0.01, +0.50]`, `Partial | binary = +0.258 [-0.03, +0.51]`. Within strata, `GPQA-D` is flat noise on non-agentic models (`L0 = -0.027`, `L1 = +0.234`, `L0+L1 = +0.122`) and negative on `L2` agentic SFT (`-0.107`).
2. **Explicit failure modes:** Non-agentic models span `GPQA-D = 18.7% -> 57.1%` (`sb-mmlupro-e2` `57.1%`, `sb-mixed-rs-sft` `56.9%`, `sb-crux-rs-sft` `52.0%`, `sb-mopd-step100` `50.5%`, `sb-math-e6-repaired` `47.5%`) yet stay pinned at `0.0%–5.6%` `A3 k=0%` (`L0` mean `2.3%`, `L1` mean `2.7%`). Conversely, R2E-Gym agentic RL models (`sb-ota-r2egym-30` `31.3%` GPQA, `sb-r2egym-new24` `33.8%` GPQA) score `14–26 pp` *lower* on `GPQA-D` than Math-RL/MMLU-Pro models yet reach `A3 k=50% = 33.3% / 26.3%` and `EvalDash Agent Mean = 7.2% / 10.2%`.
3. **Why EvalDash looked stronger — and where `GPQA-D` still breaks even inside `L2+L3`:** Harvested `EvalDash Agent Mean` (`GPQA-D Full = +0.749`, `Partial | stratum = +0.614`, `L2+L3 = +0.562`) is heavily selection-biased toward agentic-trained models (`n=24` `L2+L3` vs `n=1` `L0`, `n=6` `L1`) and driven by `swebench-verified` (`L2+L3 = +0.653`) and `bfcl` (`L2+L3 = +0.478`, though `L0+L1 = -0.437`). Even inside EvalDash, `GPQA-D` collapses on terminal benchmarks (`tb2-recovery` `Full = +0.248`, `Partial | L0–L3 = -0.093`; `ot-tblite-recovery` `Full = +0.290`, `Partial | L0–L3 = +0.016`) and **significantly inverts on `tau3-pi` (`Full = -0.420 [-0.68, -0.04]`, `Partial | L0–L3 = -0.425`)**, where `C10_native` achieves `+0.562` full / `+0.654` partial / `+0.994` on `L2`.
4. **Head-to-head across proxies:** On uniform `A3 k=0%` (`n=47`), **`A3 k=50%` is the only predictor whose partial correlation survives controlling for exposure** (`Full = +0.582 [+0.34, +0.77]`, `Partial | stratum = +0.400 [+0.09, +0.65]`, `Partial | binary = +0.438 [+0.13, +0.69]`, `L2 = +0.827 [+0.43, +0.96]`, `L2+L3 = +0.492 [+0.11, +0.77]`), and it also leads on `ot-tblite-recovery` (`+0.513`) and `tb2-recovery` (`+0.402`), though it does not transfer to non-terminal `bfcl` (`-0.103`) or `tau3-pi` (`-0.430`). Meanwhile **`C10_plain` breaks across heterogeneous Snowball recipes (`+0.133` on `A3 k=0%`, `-0.268` on EvalDash)** because `L1` non-agentic RLVR (`10T`/`Crux`/`MMLU-Pro`) attains lower `C10_plain` bits (`mean = 2.791`) than `L2`/`L3` agentic models (`2.972`/`2.951`), confirming that `C10` cannot compare across unrelated post-training data mixtures.
5. **Revised scope of the `GPQA-Diamond` claim:** Full-length unhinted `GPQA-Diamond` is **not** a general predictor of agentic capability across arbitrary post-training recipes. It predicts agentic capability **only conditional on comparable agentic training** (e.g., cross-family frontier releases or coding-heavy `L2+L3` sweeps like SWE-bench Verified and Mochi RL), and fails completely whenever agentic training exposure varies or on non-coding interactive/policy benchmarks (`tb2-recovery`, `ot-tblite-recovery`, `tau3-pi`).

### Complete 55-Model Stratified Snowball Cohort Table

<details>
<summary>All 55 HF-verified post-trained Snowballs (`data/snowball_cohort_report.json`)</summary>

| Model (`short_id`) | L | Stratum | Recipe | GPQA-D | Src | `C10_plain` | `C10_native` | A3 `k=0%` (`n`) | A3 `k=50%` (`n`) | EvalDash Mean (`nb`) | SWE-v | H100-hr |
|---|---:|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `sb-27t-s1-wildchat` | L0 | `no_agentic` | 2.7T WildChat chat-only SFT (1 epoch) | 25.3% | `cohort` | 3.085 | 3.078 | 0.0% (19) | 10.5% (19) | — | — | 9.19 |
| `sb-27t-s2-thinking` | L0 | `no_agentic` | 2.7T WildChat -> Nemotron science-reasoning thinking SFT | 35.4% | `cohort` | 3.094 | 3.079 | 0.0% (19) | 10.5% (19) | — | — | 8.87 |
| `sb-57t-s1-chat` | L0 | `no_agentic` | 5.7T WildChat chat-only SFT (1 epoch) | 35.4% | `cohort` | 3.075 | 3.016 | 5.6% (18) | 21.1% (19) | — | — | 1.74 |
| `sb-57t-s2-thinking` | L0 | `no_agentic` | 5.7T WildChat -> Nemotron science-reasoning thinking SFT | 45.5% | `cohort` | 3.047 | 2.989 | 5.3% (19) | 10.5% (19) | — | — | 4.08 |
| `sb-math-e2-unreg` | L0 | `no_agentic` | 2.7T Thinking SFT -> unregularized Math RL step 20 | 37.4% | `cohort` | 3.082 | 3.078 | 0.0% (19) | 5.3% (19) | — | — | 8.34 |
| `sb-math-e6-repaired` | L0 | `no_agentic` | 2.7T Thinking SFT -> RLVR-MATH E6 step 20 (repaired) | 47.5% | `cohort` | 3.067 | 3.063 | 0.0% (17) | 11.1% (18) | 1.7% (3) | — | 4.67 |
| `sb-math-e6-repro` | L0 | `no_agentic` | 2.7T Thinking SFT -> RLVR-MATH E6 repro step 20 (frozen bias) | 46.0% | `cohort` | 3.084 | 3.089 | 0.0% (16) | 0.0% (16) | — | — | 18.33 |
| `sb-math-hero-v3g` | L0 | `no_agentic` | 2.7T Thinking SFT -> MuonH Math RLVR hero-v3g step 12 | 44.4% | `cohort` | 3.099 | 3.084 | 0.0% (17) | 5.6% (18) | — | — | 4.91 |
| `sb-math-hero-v3i` | L0 | `no_agentic` | 2.7T Thinking SFT -> AdamW Math RLVR hero-v3i step 8 | — | `—` | 3.094 | 3.082 | — | — | — | — | 0.00 |
| `sb-math-e11-dapo` | L0 | `no_agentic` | 2.7T Thinking SFT -> DeepScaleR DAPO Math RL step 24 | 40.9% | `cohort` | 3.094 | 3.080 | — | 6.2% (16) | — | — | 4.64 |
| `sb-math-e12-grpo` | L0 | `no_agentic` | 2.7T Thinking SFT -> DeepScaleR GRPO Math RL step 8 | 31.3% | `cohort` | 3.085 | 3.078 | — | — | — | — | 11.35 |
| `sb-math-e14-dapo17k` | L0 | `no_agentic` | 2.7T Thinking SFT -> DAPO17k GRPO Math RL step 16 | 39.4% | `cohort` | 3.109 | 3.087 | 11.8% (17) | 12.5% (16) | — | — | 4.50 |
| `sb-math-e15-rep` | L0 | `no_agentic` | 2.7T Thinking SFT -> RLVR-MATH E15 step 20 (repaired) | 43.9% | `cohort` | 3.068 | 3.063 | 5.3% (19) | 0.0% (19) | — | — | 6.94 |
| `sb-math-e17a` | L0 | `no_agentic` | 2.7T Thinking SFT -> RLVR-MATH E17a step 16 (frozen bias) | 18.7% | `cohort` | 3.067 | 3.067 | 0.0% (18) | 0.0% (19) | — | — | 3.08 |
| `sb-math-e17f` | L0 | `no_agentic` | 2.7T Thinking SFT -> DeepScaleR E17f step 16 (frozen bias) | 44.4% | `cohort` | 3.025 | 3.049 | 0.0% (19) | 5.3% (19) | — | — | 6.78 |
| `sb-10t-rlvr-step92` | L1 | `mixed_chat_nonagentic_rlvr` | 10T Datakit 09.11 -> sync non-agentic Mixed-RLVR1 step 92 | 42.6% | `evaldash` | 2.639 | 2.590 | 5.3% (19) | 5.3% (19) | 7.8% (5) | 6.8% | 8.91 |
| `sb-10t-rlvr2-step146` | L1 | `mixed_chat_nonagentic_rlvr` | 10T async non-agentic Mixed-RLVR2 step 146 | 33.0% | `evaldash` | 2.775 | 2.642 | 0.0% (19) | 0.0% (19) | 5.2% (2) | — | 9.91 |
| `sb-crux-expert-e` | L1 | `mixed_chat_nonagentic_rlvr` | Step92 -> CruxEval SFT expert E (1454 GLM5.3 CruxEval traces) | 28.3% | `cohort` | 2.781 | 2.692 | 5.3% (19) | 10.5% (19) | — | — | 13.03 |
| `sb-crux-rs-sft` | L1 | `mixed_chat_nonagentic_rlvr` | Step92 -> CruxEval rejection-sampled SFT step 282 | 52.0% | `evaldash` | 2.764 | 2.682 | 5.6% (18) | 10.5% (19) | 7.1% (5) | 7.6% | 3.59 |
| `sb-crux-opd` | L1 | `mixed_chat_nonagentic_rlvr` | Step92 -> CruxEval on-policy distillation step 75 | 46.5% | `evaldash` | 2.825 | 2.721 | 5.3% (19) | 11.1% (18) | 7.4% (5) | 8.0% | 6.16 |
| `sb-mmlupro-e2` | L1 | `mixed_chat_nonagentic_rlvr` | Step92 -> MMLU-Pro SFT expert E2 (1359 traces) | 57.1% | `cohort` | 2.715 | 2.625 | 5.3% (19) | 15.8% (19) | — | — | 9.93 |
| `sb-mixed-rs-sft` | L1 | `mixed_chat_nonagentic_rlvr` | Step92 -> CruxEval+MMLU-Pro mixed RS-SFT step 727 | 56.9% | `evaldash` | 2.759 | 2.669 | 0.0% (19) | 10.5% (19) | 6.5% (4) | — | 6.72 |
| `sb-mopd-step100` | L1 | `mixed_chat_nonagentic_rlvr` | Step92 -> CruxEval+MMLU-Pro MOPD step 100 | 50.5% | `evaldash` | 2.758 | 2.666 | 0.0% (19) | 15.8% (19) | 7.5% (5) | 11.4% | 4.88 |
| `sb-glm53-rlvr-sft` | L1 | `mixed_chat_nonagentic_rlvr` | 10T GLM53 RLVR SFT 2026.09.23 | 22.2% | `evaldash` | 2.967 | 2.951 | 0.0% (18) | 0.0% (19) | — | — | 5.98 |
| `sb-mix-v4-think` | L1 | `mixed_chat_nonagentic_rlvr` | Antidoom Step12 -> thinking mix v4 SFT step 465 | 45.6% | `evaldash` | 2.929 | 2.800 | 0.0% (18) | 26.3% (19) | — | — | 6.94 |
| `sb-27t-s3-opencode` | L2 | `agentic_sft` | 2.7T Thinking -> 29-component OpenCode agentic SFT (repaired) | — | `—` | 3.030 | 3.008 | — | — | — | — | 0.00 |
| `sb-57t-s3-opencode` | L2 | `agentic_sft` | 5.7T Thinking -> 29-component OpenCode agentic SFT | 27.3% | `cohort` | 3.039 | 2.982 | 0.0% (18) | 0.0% (19) | — | — | 4.21 |
| `sb-57t-s3-terminal` | L2 | `agentic_sft` | 5.7T Thinking -> Nemotron-Terminal agentic SFT | — | `—` | 3.033 | 2.952 | — | — | 10.9% (3) | — | 0.00 |
| `sb-dk-0921` | L2 | `agentic_sft` | 10T Broad 203-leaf Datakit + Terminus SFT | 63.0% | `evaldash` | 2.974 | 2.855 | 0.0% (17) | 5.6% (18) | 13.2% (5) | 13.6% | 4.36 |
| `sb-dk-1005` | L2 | `agentic_sft` | 10T Broad 216-source A/B agentic+general SFT (4750 steps) | 66.3% | `evaldash` | 2.961 | 2.822 | 21.1% (19) | 31.6% (19) | 23.6% (5) | 26.1% | 5.00 |
| `sb-relay-acont` | L2 | `agentic_sft` | 10T Relay agentic SFT (acont step 999) | 61.1% | `evaldash` | 2.890 | 2.784 | 5.3% (19) | 21.1% (19) | 9.6% (4) | 1.6% | 4.54 |
| `sb-relay-allkimi` | L2 | `agentic_sft` | 10T Relay SWE/Terminal agentic SFT (allkimi step 1203) | 59.9% | `evaldash` | 2.917 | 2.786 | 21.1% (19) | 26.3% (19) | 11.2% (4) | 11.1% | 2.41 |
| `sb-dk-repro-222` | L2 | `agentic_sft` | 10T Datakit SFT repro step 222 | 61.5% | `evaldash` | 2.978 | 2.875 | 5.3% (19) | 16.7% (18) | 11.2% (4) | 0.2% | 5.51 |
| `sb-dk-repro-1024` | L2 | `agentic_sft` | 10T Datakit SFT repro step 1024 | 62.5% | `evaldash` | 2.956 | 2.886 | 0.0% (19) | 21.1% (19) | 13.8% (5) | 13.1% | 4.58 |
| `sb-dk-repro-2048` | L2 | `agentic_sft` | 10T Datakit SFT repro step 2048 | 67.0% | `evaldash` | 2.954 | 2.862 | 5.3% (19) | 26.3% (19) | 18.7% (4) | — | 6.49 |
| `sb-plateau-swe10` | L2 | `agentic_sft` | SWE 10-epoch plateau dropping SFT | 67.5% | `evaldash` | 2.955 | 2.816 | 0.0% (18) | 5.3% (19) | 16.5% (5) | 17.2% | 1.75 |
| `sb-r2egym-new24` | L3 | `agentic_rl_merge` | 5.7T Nemotron-Terminal -> R2E-Gym agentic RL step 24 | 33.8% | `cohort` | 3.035 | 2.955 | 5.3% (19) | 26.3% (19) | 10.2% (3) | — | 5.15 |
| `sb-ota-r2egym-30` | L3 | `agentic_rl_merge` | 5.7T OTA SFT -> R2E-Gym agentic RL step 30 | 31.3% | `cohort` | 3.055 | 2.913 | 5.6% (18) | 33.3% (18) | 7.2% (3) | — | 4.65 |
| `sb-57t-mixed-rlvr` | L3 | `agentic_rl_merge` | 5.7T Nemotron-Terminal -> Mixed RLVR step 38 | 54.0% | `cohort` | 2.936 | 2.790 | 5.3% (19) | 15.8% (19) | 9.4% (5) | 12.6% | 5.40 |
| `sb-0921-dr-doom` | L3 | `agentic_rl_merge` | 10T Datakit 09.21 -> Dr-Doom FTPO | 64.1% | `evaldash` | 2.954 | 2.838 | 0.0% (19) | 22.2% (18) | 8.9% (4) | 4.6% | 4.38 |
| `sb-antidoom-s12` | L3 | `agentic_rl_merge` | 10T Antidoom RLVR1 step 12 | 67.3% | `evaldash` | 2.984 | 2.856 | 5.6% (18) | 27.8% (18) | 15.0% (5) | 31.1% | 2.36 |
| `sb-antidoom-kl20` | L3 | `agentic_rl_merge` | 10T Antidoom RLVR1 reference-KL step 20 | 64.5% | `evaldash` | 2.959 | 2.886 | 15.8% (19) | 21.1% (19) | 18.4% (5) | 21.4% | 2.22 |
| `sb-bfcl-recovery` | L3 | `agentic_rl_merge` | 10T Antidoom -> BFCL DPO recovery | 63.1% | `evaldash` | 2.974 | 2.948 | — | — | 15.2% (2) | 6.0% | 0.00 |
| `sb-bfcl-ftpo` | L3 | `agentic_rl_merge` | 10T BFCL Recovery -> BFCL Protocol FTPO | 62.3% | `evaldash` | 2.976 | 2.962 | — | — | 16.8% (2) | 7.6% | 0.00 |
| `sb-merge-nupa-100` | L3 | `agentic_rl_merge` | 10T NUPA/BFCL merge shared 100% | 52.5% | `evaldash` | 2.781 | 2.736 | 0.0% (19) | 10.5% (19) | 18.8% (5) | 18.0% | 14.85 |
| `sb-merge-c2-ties` | L3 | `agentic_rl_merge` | 10T Campaign-2 DARE-TIES merge | 62.3% | `evaldash` | 2.942 | 2.814 | — | — | 25.6% (4) | 22.6% | 0.00 |
| `sb-merge-c3-lin` | L3 | `agentic_rl_merge` | 10T Campaign-3 DARE-Linear merge (v0) | 67.3% | `evaldash` | 2.979 | 2.866 | 5.6% (18) | 22.2% (18) | 20.6% (5) | 29.8% | 2.32 |
| `sb-merge-c4-ad05` | L3 | `agentic_rl_merge` | 10T Campaign-4 Adaptive-Delta 0.5 merge | 65.8% | `evaldash` | 2.981 | 2.882 | 15.8% (19) | 21.1% (19) | 20.7% (4) | 32.8% | 14.22 |
| `sb-v0.1` | L3 | `agentic_rl_merge` | Release v0.1 (Smartie .32 step 14) | 64.8% | `evaldash` | 2.919 | 2.789 | 10.5% (19) | 15.8% (19) | 19.1% (5) | 25.2% | 4.53 |
| `sb-smartie-49-s12` | L3 | `agentic_rl_merge` | Smartie .49 six-source continuation RL step 12 | 65.1% | `evaldash` | 2.963 | 2.842 | 15.8% (19) | 10.5% (19) | 27.9% (3) | 19.7% | 7.22 |
| `sb-smartie-57-s8` | L3 | `agentic_rl_merge` | Smartie .57 RL step 8 | 64.3% | `evaldash` | 3.040 | 2.920 | 15.8% (19) | 21.1% (19) | 22.4% (4) | 28.5% | 6.92 |
| `sb-id-a13` | L3 | `agentic_rl_merge` | v0.1 -> Identity PathB A13 SFT | 64.1% | `evaldash` | 2.975 | 2.852 | 15.8% (19) | 5.3% (19) | 16.9% (5) | 28.1% | 3.10 |
| `sb-arm-a` | L3 | `agentic_rl_merge` | 10T Arm A Doom RLVR step 40 (Dec policy) | 58.8% | `dec` | 2.872 | 2.757 | 15.8% (19) | 36.8% (19) | — | — | 5.72 |
| `sb-v0.2` | L3 | `agentic_rl_merge` | Release v0.2 (RLVR step 40, Dec policy) | 70.2% | `dec` | 2.873 | 2.762 | 31.6% (19) | 42.1% (19) | — | — | 7.27 |
| `sb-v0.25` | L3 | `agentic_rl_merge` | Release v0.25 (Dec policy) | 62.6% | `cohort` | 2.875 | 2.724 | 15.8% (19) | 47.4% (19) | — | — | 5.87 |

</details>

## Known limits

- **Private internal storage and unreleased weights:** All built trace/choice parquets (`s3://marin-rno2a/...`, `s3://marin-us-east-08a/...`, `s3://marin-us-east-02a/...`), Filer links (`https://filer.marina.oa.dev/...`), Finelog telemetry (`marin-cw`), December/October FineStore eval archives, `#155` Hublot rollouts, and unreleased internal Marin checkpoints (Mochi SFT/RL, `big-mochi-rl-step105/150/200`, internal Snowball SFT/merge checkpoints) require Marin internal CoreWeave / Marina access and cannot be downloaded publicly by policy. Every public Hugging Face model is pinned by exact `repo@commit`, and all scripts, bank manifests (counts & SHA-256 digests), pre-registrations, unit tests, and sealed aggregate report JSONs are committed publicly in `marin-community/marin-logbooks` (`data/milestone4_report.json` has been sanitized to strip `sample_tail_*` template-probe text excerpts while preserving all capability flags and aggregate measurements; earlier commits on the research branch prior to this sanitization remain in git history pending maintainer policy on history rewrite).
- **Single-step teacher-forced proxy boundary (late-RL over-optimization):** Single-step log-probability choice proxies (`C10`, `M4`, `IRT`, `v4_bigbank`, `v4_onpolicy_group`) do not detect live multi-turn rollout regressions in late RL (`big-mochi-rl-step150 -> step200` drops `-2.80 pp` on Agent-6 while all single-step proxies keep rising at `z = +1.7` to `+6.1`), so they must be paired with periodic live Agent-6 evals.
- **Open follow-on items:** (1) **hinted scaling laws** (whether hinting or multi-step scaffolding changes base-to-post scaling curves), (2) **fixed-SFT base ladder** (testing `base_C10_plain` vs `base_Uncheatable` under a fixed SFT/RL recipe to remove Phase 3's cross-lab post-training confound), and (3) **LOO / late-RL over-optimization regression** (leave-one-run-out generalization and lightweight live-rollout termination/loop canaries to catch `step150 -> step200`-style regressions).
