---
title: "Reconstruct NVIDIA pivot candidates and measure overlap with SFT 10.05"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/116"
related_issues:
  - "https://github.com/marin-community/marin/issues/10801"
  - "https://github.com/marin-community/marin/issues/9176"
  - "https://github.com/marin-community/marin/issues/12696"
research_branch: "codex/116-pivot-reconstruction"
marin_base_revision: "332cc3f1c8ccee847384de6c3573e91e96ab038b"
archive_template_revision: "a4ac990ec8f0be4cb6174c843c4643c1df1987e8"
status: active
---

# Reconstruct NVIDIA pivot candidates and measure overlap with SFT 10.05

## Question and decision criteria

- Goal and why it matters: [#10801](https://github.com/marin-community/marin/issues/10801) plans to replace
  NVIDIA-selected pivots with pivots selected by our own student. That needs every teacher turn of the source
  trajectories as a candidate, not only the turns NVIDIA's student kept. Separately, a pivot whose trajectory was
  also an SFT target tests recall of SFT data rather than RL learning, so we need to know which pivot tasks the
  10.05 SFT mix already contains.
- Baseline and alternatives: NVIDIA's released pivot rows as published. Closed PR
  [#9933](https://github.com/marin-community/marin/pull/9933) laid SWE and Terminal pivots out as one candidate
  per expert turn in Marin's parquet schema; this work keeps NVIDIA's JSONL layout and adds the conversational and
  Ultra blend pivots.
- Evidence needed to choose: every release row reproduced by the reconstruction; per-pivot-set task overlap with
  every SFT 10.05 source that could share tasks.
- Constraints and unresolved questions: turns after a trajectory's last selected pivot are absent from the releases.
  The SFT 10.05 normalized chat outputs are not on CoreWeave S3, so the overlap scan reads pinned upstream data.

## Baseline

- Date: 2026-12-03.
- Published source revision: Marin `332cc3f1c8` plus the two scripts in
  `experiments/post_training/pivot_reconstruction/` on this branch.
- Configuration, command, and external inputs: pinned releases
  - `nvidia/Nemotron-RL-Agentic-SWE-Pivot-v1@4947a3c8ea803413a65f9eca14a96ef521b2ddf5` (pin from #9176/#9933)
  - `nvidia/Nemotron-RL-Agentic-Terminal-Pivot-v1@eaef26944643644c8a3dbbf361ce6128142f5976`
  - `nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Pivot-v1@9643c8103d7bfbc2d7fc4d15991d6739c612ff58`
    (TaskCompendium's pin, `lib/taskcompendium/src/taskcompendium/importers/nemo_predicted_action.py`)
  - `nvidia/Nemotron-RL-Ultra-Training-Blends@482392c14c6418e26804ea2e5d10359df9877df4`, files `mopd.jsonl`,
    `rlvr1.jsonl`, `rlvr2.jsonl`, subsets `swe_pivot_len40k`,
    `agent:swe_pivot_single_step_tool_use_with_argument_comparison_agent`,
    `ultra_v3_agentic_rl_step73_swe_pivot_v1_len40k`, `ultra_sft_step3200_swe_pivot_len40k`,
    `ultra_sft_step3200_tau_pivot`, `ultra_sft_step3200_toolcall_schema` (from
    `experiments/post_training/task_curation/datasets/nemotron_ultra/components.py`).
- Result and evidence: see entries.
- Limitations: the LAION Task Trove repackagings (`laion/nemotron-gym-agentic-function-calling-pivot-v3`,
  `laion/nemotron-gym-agentic-swe-pivot-v4`) no longer resolve on Hugging Face and are excluded.

## Entries

### 2026-12-03 01:10 UTC - Pivot boundary rule from release samples

- Question or hypothesis and reason for trying it: where do NVIDIA's pivots start inside a teacher turn that can be
  reasoning, assistant text, and one or more tool calls?
- Published source revision: `analysis/boundary.py` on this branch.
- Command or material configuration: range-read the first 10–150 MB of each release and grouped rows by trajectory.
- Result, including failure or restart: every release row's input is a prefix of its trajectory's longest row
  (ignoring item ids) and ends with a `function_call_output` or a user message. The expected action is the turn's
  tool call(s), or its assistant text when it makes no call. NVIDIA's `depth` counter starts a new step at every
  reasoning item, so a text-only message followed by reasoning counts as two steps. The conversational release's
  `meta_info` step and depth are zero-based.
- Interpretation and limitations: candidates are emitted only at turns that follow a user or tool item, matching
  the release convention; turns directly after another assistant turn are counted, not emitted.
- Decision and next action: implement `reconstruct_pivots.py` with an exact self-check of every release row.

### 2026-12-03 01:14 UTC - Reconstruction v1

- Published source revision: an earlier state of `reconstruct_pivots.py` (job bundles held the working tree).
- Command: Iris CPU jobs `/exedev/pivot-recon-{swe-pivot-v1,terminal-pivot-v1,conversational-tool-use-pivot-v1,ultra-blends}-20261203`
  on `cw-us-east-02a`, output `s3://marin-us-east-02a/tmp/ttl=30d/pivot_reconstruction/2026-12-03/`.
- Result: conversational and Terminal reproduced every release row; SWE missed 75 of 50,661 rows, Ultra SWE subsets
  about 20, and `toolcall_schema` 69.
- Evidence: SWE trajectory 1300 holds two rollouts with the same task and first step that diverge at step 2. NVIDIA
  selected one step of the short rollout (18 duplicate rows); grouping by input prefix alone dropped its action.
- Decision and next action: treat a row as covered only when the longer history takes the same action at that
  point; keep diverging rows as separate branches.

### 2026-12-03 01:30 UTC - Reconstruction v2 and v3

- Change: branch-aware grouping (v2, `/exedev/pivot-recon-v2-*`), then candidate ids that hash prefix and action
  (v3, `/exedev/pivot-recon-v3-*`). An empty assistant message counts as an action, as in the release, which NVIDIA
  selected once in `toolcall_schema`.
- Result: v3 reproduced every release row in all nine components, with no position-counter mismatches; 14
  trajectories have branches. `analysis/validate.py` (streaming) passed on all 584k rows: contiguous trajectories,
  prefixes that extend within a trajectory, prefixes never ending on an assistant item, unique ids, no student fields.
- Remaining teacher-trace defects: 57 empty Terminal answers (none NVIDIA-selected); in `toolcall_schema`, 107 calls
  to tools absent from the advertised list (6 NVIDIA-selected) and 44 empty assistant messages (17 NVIDIA-selected).

### 2026-12-03 02:00 UTC - Reconstruction v4 with target filters

- Change: drop candidates with an empty Terminal answer, an empty assistant message, or a tool call to an
  unadvertised tool or with non-object JSON arguments; count drops by reason, including NVIDIA-selected ones.
- Command: `/exedev/pivot-recon-v4-*-20261203`, published to the durable prefix
  `s3://marin-us-east-02a/experiments/pivot-reconstruction/2026-12-03/<source>/<component>/`
  (311 objects, 676,630,753 bytes; `candidates-NNNNN.jsonl.zst`, `stats.json`, `summary.json`).
- Result:

  | Source / subset | Release rows | Unique selected pivots | Candidates |
  |---|---|---|---|
  | Conversational-Tool-Use-Pivot-v1 | 96,968 | 96,968 | 233,244 |
  | SWE-Pivot-v1 | 50,661 | 3,978 | 76,198 |
  | Terminal-Pivot-v1 | 31,111 | 31,111 | 38,501 |
  | Ultra `agent:swe_pivot_…` | 7,191 | 2,336 | 50,877 |
  | Ultra `swe_pivot_len40k` | 4,763 | 2,560 | 42,884 |
  | Ultra `ultra_sft_step3200_swe_pivot_len40k` | 27,796 | 2,518 | 41,751 |
  | Ultra `ultra_sft_step3200_tau_pivot` | 40,070 | 20,035 | 74,622 |
  | Ultra `ultra_sft_step3200_toolcall_schema` | 9,343 | 2,864 | 12,478 |
  | Ultra `ultra_v3_agentic_rl_step73_swe_pivot_v1_len40k` | 1,178 | 926 | 14,454 |

- Cross-checks: SWE-Pivot-v1's 3,978 unique selected pivots match the ~4k unique (prompt, action) pairs found in
  [#9176](https://github.com/marin-community/marin/issues/9176#issuecomment-5941341123). `tau_pivot` and the
  Ultra SWE step-3200 subset match the per-blend row counts in #10801 (20,035 and 2 × 13,898).
- Interpretation and limitations: no student model is named for the Ultra pivot subsets; their names suggest
  Nemotron-3-Ultra SFT step 3200 and agentic-RL step 73. Non-pivot Ultra rows carry `reward_profiles` naming
  `openai/gpt-oss-120b` and `Qwen/Qwen3-235B-A22B-Instruct-2507`.

### 2026-12-03 22:30 UTC - Task overlap with SFT 10.05

- Question: which pivot tasks also appear in the 10.05 SFT mix
  (`experiments/grug/moe_hero_ep/hero_sft_stores_2026_09_29.json`)?
- Published source revision: `experiments/post_training/pivot_reconstruction/sft_overlap.py` on this branch.
- Method: index each pivot task's opening (system prompt plus first user message). An SFT conversation matches a
  task by identical normalized first user message, by at least three shared distinctive lines (40+ characters,
  present in at most 5 pivot tasks), or by a shared SWE `instance_id`. SFT sources are read from their pinned
  upstream Hugging Face revisions, as resolved by the datakit download modules.
- Scope: 156 SFT sources (12 Nemotron agentic/SWE/OpenCode, 13 Open-SWE-Traces partitions, 130 penfever trace
  sets, AgentTrove), 1.9M+ conversations scanned.
- Command: smoke jobs `/exedev/pivot-sft-overlap-smoke{,2}-20261203`; 19 scan jobs `/exedev/pivot-sft-overlap-*-20261203`;
  merge job `/exedev/pivot-sft-overlap-merge-20261203`. Output
  `s3://marin-us-east-02a/experiments/pivot-reconstruction/2026-12-03-sft-overlap/` (`summary.json`,
  `scans/<source>.json`, `scans/<source>.keys.json`).
- Result:

  | Pivot set | Tasks also in SFT 10.05 |
  |---|---|
  | Conversational-Tool-Use-Pivot-v1 | 63,664 / 64,534 (98.7%) |
  | Ultra `ultra_sft_step3200_tau_pivot` | 18,971 / 19,205 (98.8%) |
  | SWE-Pivot-v1 | 2,066 / 3,219 (64.2%) |
  | Ultra `agent:swe_pivot_…` | 1,257 / 2,041 (61.6%) |
  | Ultra `swe_pivot_len40k` | 1,380 / 2,254 (61.2%) |
  | Ultra `ultra_sft_step3200_swe_pivot_len40k` | 1,352 / 2,219 (60.9%) |
  | Ultra `ultra_v3_agentic_rl_step73_swe_pivot_v1_len40k` | 468 / 878 (53.3%) |
  | Ultra `ultra_sft_step3200_toolcall_schema` | 13 / 1,813 (0.7%) |
  | Terminal-Pivot-v1 | 0 / 2,132 |

  Conversational and tau overlap comes from `nemotron_sft_v3/agentic_v2/interactive_agent` (exact first user
  message), plus 585 tau tasks in `agentic_v2/tool_calling`. SWE overlap comes mostly from AgentTrove (2,024
  SWE-Pivot-v1 tasks), then `nemotron_sft_v3/swe_v1/r2e_gym` (396), penfever MiniMax-M2.7 SWE-Gym traces (335,
  issue text only), Open-SWE-Traces SWE-rebench-V2 partitions (56–73 each, mostly the same instances), and
  `swe_v2/openhands_swe` (13). 141 sources have no overlap.
- Interpretation and limitations: the conversational and tau pivots open exactly like an SFT dataset in the mix,
  consistent with the SFT conversations being the trajectories NVIDIA pivoted; this is not yet verified beyond the
  first user message. The scan read upstream data, so it can count rows the datakit filtered out of 10.05. Line
  matching can miss tasks whose statement is rewritten, so the SWE numbers are lower bounds for those sources.
- Decision and next action: record a per-pivot-set decision for #10801 (use, exclude overlapping tasks, or drop),
  and compare later turns of matched conversational/tau trajectories against Agentic-v2 to settle trajectory
  identity.

## Final decision

- Selected approach and evidence:
- Rejected alternatives and why:
- Marin contribution PRs:
- Reproduction instructions: run one Iris CPU job per source,
  `python -m experiments.post_training.pivot_reconstruction.reconstruct_pivots --source <source> --output <prefix>`,
  then `python -m experiments.post_training.pivot_reconstruction.sft_overlap scan --pivots <prefix> --output <overlap>
  --sources ...` per SFT source group and `sft_overlap merge --output <overlap>`.
- Remaining uncertainty:
