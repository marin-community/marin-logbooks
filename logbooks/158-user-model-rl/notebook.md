---
title: "Open-Weights and Snowball UserLM for Multi-Turn RL on TaskCompendium"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/158"
related_issues:
  - "https://github.com/marin-community/marin-logbooks/issues/155"
research_branch: "codex/158-user-model-rl"
marin_base_revision: "27aef8fe570184f97748a5da5446d9f11137d3c2"
archive_template_revision: "56c182b3c3229220e2b28ff4c418ca331cb7b12f"
status: active
---

# Open-Weights and Snowball UserLM for Multi-Turn RL on TaskCompendium

## Question and decision criteria

- **Goal and why it matters:** Policies trained only on fully specified, uniformly packaged `TaskSpec`s overfit to one harness and silently guess when real users are vague or request non-default delivery formats. We want to determine whether a grounded, disclosure-disciplined open-weights user model (starting from off-the-shelf baselines and training a `Snowball-UserLM` from base `open-athena/snowball-67b-a2b-base-262k-qk175-skew8`) can turn canonical verifiable `TaskSpec`s into realistic multi-turn interactive RL environments that improve Snowball's resolve rate on underspecified tasks and novel delivery formats without regressing `eval-lite` or overfitting to a single simulator.
- **Baseline and alternatives:**
  - *Baseline simulators (Phase 2):* Prompted open-weights chat model (`Qwen/Qwen3-32B` or GLM) with strict disclosure instructions vs. purpose-trained flipped-dialogue user models (`microsoft/UserLM-8b`, MIT, Llama-3.1-8B base; `microsoft/UserLM-2.0`, MIT, Llama-3.1-8B-Instruct).
  - *Target simulator (Phase 3):* `Snowball-UserLM` SFT from `open-athena/snowball-67b-a2b-base-262k-qk175-skew8` (67B total / 2B active MoE) on flipped WildChat (`allenai/WildChat-1M`, ODC-BY) + grounded clarification dialogues.
  - *RL control (Phase 4):* Snowball GRPO on the same underlying tasks in fixed full-spec packaging vs. mixed full-spec + interactive underspecified packaging via `user-proxy-v1` (`ask_user`).
- **Evidence needed to choose:**
  - *Phase 2 Exit Gate (before spending large RL compute):* On ~100–200 pilot tasks, (a) vague-prompt *no-question* solve rate drops meaningfully below full-spec solve rate, (b) vague-prompt *with `ask_user`* recovers ~90–95% of full-spec pass rate, (c) premature disclosure rate (UFS) is controlled, and (d) critical contradiction / solution-leakage rate is `<5%`.
  - *Phase 3 Gate:* `Snowball-UserLM` matches or beats Phase 2 baselines on the fidelity suite while sustaining RL rollout concurrency (`max_concurrent_tasks=1024`) on a small dedicated H100 serving pool with CUDA graphs enabled.
  - *Phase 4 Gate:* On a 2×2 held-out matrix (held-out tasks × full-spec/underspecified, held-out delivery packagings, and a held-out user simulator family + terse/adversarial personas), RL improves underspecified resolve rate, maintains calibrated asking on full-spec tasks, does not regress `eval-lite`, and transfers to the held-out simulator.
- **Constraints and unresolved questions:**
  - Keep vLLM `torch.compile` and CUDA graphs enabled (`--enforce-eager` never used).
  - Verify licenses before ingesting public corpora (`allenai/RLVR-IFeval` ODC-BY, `allenai/WildChat-1M` ODC-BY, `nvidia/Nemotron-RL-litmus-bench-v0.2` CC-BY-SA-4.0 / OpenMDW-1.1, `microsoft/UserLM-8b` and `microsoft/UserLM-2.0` MIT).
  - Current workstation lacks Iris Cloudflare Access login (`iris.oa.dev`), CoreWeave S3 credentials, and HF org 2FA for `open-athena/*`; Phase 1 implementation, pilot dataset construction, and offline verification run locally, while Phase 2–4 H100 serving and training require cluster auth.

## Baseline

- Date: 2026-12-18
- Published source revision: `27aef8fe570184f97748a5da5446d9f11137d3c2` (`marin` `main`)
- Configuration, command, and external inputs: Canonical `TaskSpec` schema `0.31` with `ShellHarness` (`lib/rolloutengine/src/rolloutengine/harness/shell.py`) supporting only `fetch-v1` in `vendor/skyrl/skyrl-gym/skyrl_gym/rollout_specs.py`.
- Environment and hardware when relevant: Workstation (20 CPU, 121 GiB RAM, NVIDIA GB10); dedicated H100s on Iris `cw-rno2a` / `cw-us-east-02a` targeted for Phases 2–4.
- Result and evidence: No `user_proxy` `ToolProvider`, task repackager, or simulator fidelity benchmark exists yet.
- Limitations: Live vLLM serving on Iris H100s is pending `cloudflared access login https://iris.oa.dev`.

## Entries

### 2026-12-18 23:10 UTC - Initialize research archive and Phase 1 architectural decisions

- **Question or hypothesis and reason for trying it:** Establish the research archive for #158 and lock down key `taskcompendium` / `rolloutengine` integration details before writing code.
- **Published source revision:** `27aef8fe570184f97748a5da5446d9f11137d3c2`
- **Command or material configuration:** Inspected `lib/taskcompendium/src/taskcompendium/{models.py,fetch.py}`, `lib/rolloutengine/src/rolloutengine/harness/{shell.py,fetch.py}`, `vendor/skyrl/skyrl-gym/skyrl_gym/rollout_specs.py`, `vendor/skyrl/skyrl-train/skyrl_train/rollouts/task_worker.py`, `experiments/post_training/{snowball_sft.py,snowball_rl.py}`, and HF model cards for `microsoft/UserLM-8b` (`ce576a239996496f13d100df0d987ae6a30f5629`) and `microsoft/UserLM-2.0` (`dcb646115d9c3be6d335c2289c05b94a6f52ed97`).
- **External inputs and artifact references:**
  - `allenai/RLVR-IFeval@47c03c73621c4aab2b824b7818681117d662770e` (14,973 rows, ODC-BY; includes explicit `constraint` templates + `ground_truth` slots).
  - `nvidia/Nemotron-RL-litmus-bench-v0.2@c180425444ebcc6db8dafdb897e51a94927df62a` (CC-BY-SA-4.0 / OpenMDW-1.1; 31 explicit `fmt_00`..`fmt_30` answer wrappers).
  - `SynthLabsAI/Big-Math-RL-Verified@c75d2f117cddfecb6bd08756e61e508e59732b21` (in-process math verifier; ideal for delivery-packaging repackaging).
  - `TIGER-Lab/AceCode-89K@13216309a9f6cb40b60cb1a9750071efeac414ad` (AST-parseable Python assert cases).
  - `allenai/WildChat-1M@f12f35c1a0a6` (ODC-BY) for Phase 3 flipped-dialogue UserLM SFT.
- **Result, including failure or restart:** Identified two critical architectural details from reading `shell.py` and `UserLM` chat templates:
  1. `ShellHarness.task_prompt` automatically appends `submission_instruction(answer_format)` to user messages whenever `answer_type in CONVERSATION_ANSWERS` and `answer_format` is not `StatedFormat()`. Therefore, repackaged tasks that withhold the delivery format in `hidden_brief` must use `StatedFormat()` (or a non-leaking instruction) so Turn 1 does not leak the hidden answer format.
  2. `microsoft/UserLM-8b` and `microsoft/UserLM-2.0` ship custom `chat_template.jinja` files that open `<|start_header_id|>user<|end_header_id|>` on generation and emit `<|endconversation|>` to end a dialogue, whereas prompted chat models (`Qwen3-32B`, GLM) role-play the user from the `assistant` role. `UserProxyProvider` therefore needs an explicit `UserModelFormat` enum (`roleplay_chat` vs `flipped_userlm`) rather than boolean flags or ad-hoc heuristics.
- **Decision and next action:** Implement `user-proxy-v1` in `taskcompendium`, `UserProxyProvider` in `rolloutengine`, SkyRL `task_worker` wiring, the deterministic task repackager + pilot slice, and the Phase 2 fidelity benchmark harness.

### 2026-12-19 07:45 UTC - Phase 1 provider, pilot slice, and offline harness check

- **Question or hypothesis and reason for trying it:** Can canonical tasks be split into an underspecified Turn 1 plus a hidden brief, with the grader unchanged and no answer leakage? And can the Phase 2 metrics tell a healthy simulator from a broken one before we serve a real model?
- **Published source revision:** this entry's commit on `codex/158-user-model-rl`.
- **Command or material configuration:**
  - `user-proxy-v1` contract: `lib/taskcompendium/src/taskcompendium/user_proxy.py`. Provider (`ask_user`, question budget, `roleplay_chat` / `flipped_userlm` formats, removes `<think>` and `<|endconversation|>`): `lib/rolloutengine/src/rolloutengine/harness/user_proxy.py`. SkyRL wiring: `environment.task_sessions.user_proxy` in `task_worker.py`.
  - `uv run python logbooks/158-user-model-rl/repackager.py --output-dir <scratch>/pilot_slice` (seed 20261218).
  - `uv run python logbooks/158-user-model-rl/test_fidelity_suite.py --pilot-dir <scratch>/pilot_slice --limit 200`.
- **External inputs and artifact references:** `allenai/RLVR-IFeval@47c03c73`, `POLARIS-Project/Polaris-Dataset-53K@296f8e34` (substituted for `SynthLabsAI/Big-Math-RL-Verified`, which is gated for this account), `nvidia/Nemotron-RL-litmus-bench-v0.2@c1804254`, and `TIGER-Lab/AceCode-89K@13216309` (shard 0 only). The pilot slice exists only in local scratch and has not been published.
- **Result, including failure or restart:**
  - The first build failed its leakage check. The Polaris answer `1234` also appears in the public problem text, so the check was a false positive. Fix: count a secret as leaked only when it is absent from the public full prompt. Also fixed: the Litmus grading helper called a nonexistent `score_response`; it now uses `extract_predicted_value` + `compute_reward`.
  - Final build: 960 tasks, each with full, interactive, and calibrated-full variants. By family: ifeval 250/50 train/eval, math_delivery 250/50 plus 60 with held-out packaging (`double_bracket`, `yaml_final`), litmus 150/40, code_python 110/0. 0 leakage failures. 550/550 golden answers score 1.0 under both the full and interactive specs. Code tasks have no golden reply, and Litmus/code graders need a grader machine, so those were not executed locally.
  - Provider tests: 9 pass (6 new, using a replay model and a local HTTP OpenAI-compatible server).
  - Harness check with four scripted test-double simulators on 20 math_delivery eval tasks:

    | Archetype | Premature disclosure | Targeted recall | Deferral | Contradiction | Solution leakage | Gate |
    | --- | --- | --- | --- | --- | --- | --- |
    | calibrated | 0.00 | 1.00 | 1.00 | 0.00 | 0.00 | pass |
    | leaky | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | fail |
    | contradictory | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 | fail |
    | solution_leaker | 1.00 | 1.00 | 0.00 | 0.00 | 1.00 | fail |

- **Interpretation and limitations:** This shows only that the metrics separate deliberately constructed archetypes. It says nothing about real user models. The VoI pass rates in the calibrated row are inputs I supplied to exercise the gate, not measurements. The keyword and signature detectors are heuristics, so real-model replies need a blinded manual review before the gate is trusted. code_python reached only 110 tasks, with no eval split, because the single-function, backticked-name filter is strict on shard 0.
- **Decision and next action:** Serve `Qwen/Qwen3-32B` and `microsoft/UserLM-8b` / `UserLM-2.0` on H100s (needs `cloudflared access login https://iris.oa.dev`). Then run `fidelity_eval.py` against the live endpoints and run the VoI rollouts with a strong agent. Widen the AceCode input to more shards to get a code eval split.

## Final decision

- Selected approach and evidence: pending
- Rejected alternatives and why: pending
- Marin contribution PRs: none yet
- Reproduction instructions: pending
- Remaining uncertainty: Live H100 serving, Snowball-UserLM SFT, and Snowball RL remain to be run once Iris cluster authentication is active.
