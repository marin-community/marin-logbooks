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

### 2026-12-19 08:10 UTC - Check the split, grader packaging and measured recovery

The first prototype could mark the gate passed from probes alone. Its calibrated example supplied three hand-picked solve rates. [The paired runner](https://github.com/marin-community/marin-logbooks/commit/4fc0e55db46312809630a8ccb76be99ccbd3a6bd) now runs the agent through RolloutEngine on each full prompt, the same vague prompt with no tools, and the vague prompt with `ask_user`. Each triple shares its grader and verifier resources. A probe-only run leaves the gate unset. The screen requires at least 100 matched triples, a 20 percentage point drop without the tool, 90% recovery with it, and actual tool use. It also retains the recall and premature disclosure thresholds. These automated checks need a separate review of model replies before training.

The old AceCode grader package omitted the `answer_path` key its script reads. Using the shared script packager fixes that omission. Reading the first two pinned shards supplied 150 training and 40 evaluation tasks. All 190 configs matched their grader's answer path. In an isolated ARM64 Python 3.12 slim container, the first packaged task scored a solution that parses each repository's true/false flag as 1 and an always-false version as 0. That fixture verifies the packaging on one row. The production image and remaining code tasks still need validation.

An audit of the 1,040 openings found four IFEval prompts shared between train and eval under different constraints. [The revised sampler](https://github.com/marin-community/marin-logbooks/commit/4ce8ed8a7e4ee5115b4402429785e517bd82ce0f) keeps the first shuffled occurrence and checks every split. The rebuilt pilot has 1,040 distinct openings after case folding and whitespace normalization, including 180 evaluation tasks and 60 additional held-out packaging tasks. The 550 reference checks cover 360 math answers and 190 Litmus answers. Litmus uses a local scoring helper. IFEval and Python have no reference replies. The string scan flagged zero leaks, but it skips short and already-public values. The audit JSONL SHA-256 is `1beda5c89f8dbfd8a75d245ac70d8a6817e81b1a21932f8a64de04c1249e1c01`.

```bash
dir=logbooks/158-user-model-rl
uv run python "$dir/repackager.py" --output-dir "$pilot" --seed 20261218
uv run python "$dir/test_fidelity_suite.py" --pilot-dir "$pilot" --limit 50
```

Ten focused pytest cases passed, including a scripted agent that recovered the XML format only through the tool. On 50 math tasks the four scripted simulators separated as expected. The revised probes count disclosures and recall per hidden fact, contradictions and answer matches per reply, and critical errors per task. The contradiction heuristic only recognizes known math packaging conflicts. It cannot rule out contradictions on IFEval, Litmus or Python.

For a local transport check, Ollama 0.12.9 on one GB10 served `qwen3:4b-instruct-2507-q4_K_M` (digest `0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0`). At `4fc0e55db4` the first eight math evaluation tasks scored 0/8 full, 0/8 vague without tools and 1/8 vague with tools. The agent asked on 4/8. Recovery is undefined with zero full solves. The same small model played both roles, and the agent often returned long explanations despite strict output requirements. This run cannot select a simulator.

```bash
model=qwen3:4b-instruct-2507-q4_K_M
url=http://localhost:11434/v1
uv run python "$dir/fidelity_eval.py" --pilot-dir "$pilot" --base-url "$url" --model "$model" \
  --agent-base-url "$url" --agent-model "$model" --agent-max-tokens 512 \
  --max-tokens 128 --concurrency 2 --family math_delivery --limit 8 --output-json "$scratch/smoke.json"
```

### 2026-12-19 08:16 UTC - Run both simulators against the same agent

The Iris `marin` hub worked for both public models without a Hugging Face token. [Serving configuration](https://github.com/marin-community/marin-logbooks/commit/1b61f4d83243593d328a7f94e5270b95736bbe28) on `cw-rno2a` used vLLM 0.34.0 with compilation and CUDA graphs enabled, an 8,192-token context and a one-hour limit. Jobs started at 08:10 UTC and served by about 08:15, both on attempt 0.

| Iris job | Model revision | H100s | Role |
| --- | --- | ---: | --- |
| user158-qwen-4ce8ed | Qwen/Qwen3-32B@9216db5781bf21249d130ec9da846c4624c16137 | 2 | Agent and prompted simulator, TP 2, thinking disabled, Hermes tool parser |
| user158-flipped-4ce8ed | microsoft/UserLM-8b@ce576a239996496f13d100df0d987ae6a30f5629 | 1 | Flipped simulator |

Use a private scratch directory, the pilot above, and authenticated local forwards to each registered Iris endpoint with the OpenAI-compatible `/v1` suffix. A temporary link redirected to login. The registered proxy worked with local Cloudflare Access authentication. Both evaluations ran concurrently. Use `qwen100` with `Qwen/Qwen3-32B`, `roleplay_chat` and the Qwen URL, then `flipped100` with `microsoft/UserLM-8b`, `flipped_userlm` and the UserLM URL.

```bash
env -u HF_TOKEN -u WANDB_API_KEY bash "$dir/serve.sh" qwen
env -u HF_TOKEN -u WANDB_API_KEY bash "$dir/serve.sh" flipped
uv run python "$dir/fidelity_eval.py" --pilot-dir "$pilot" --base-url "$sim_url" \
  --model "$model" --format "$format" --agent-base-url "$qwen_url" --agent-model Qwen/Qwen3-32B \
  --limit 100 --concurrency 24 --agent-max-tokens 2048 --max-tokens 192 --temperature 0.2 \
  --output-json "$scratch/$name.json"
```

Each simulator received three independent probes for each of the same 50 IFEval and 50 math tasks. Each task hid one fact. The first three columns below count facts or decisions out of 100. The last two count flagged replies out of 300. These are the original automated scores. The local comparison used the same 100 tasks at `4ce8ed8a7e` with `--base-url http://localhost:11434/v1 --model qwen3:4b-instruct-2507-q4_K_M --concurrency 2 --max-tokens 128 --limit 100` and no agent.

| Simulator | Premature disclosure | Targeted recall | Deferral | Contradictions | Solution flags |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-32B | 7 | 75 | 95 | 0 | 0 |
| UserLM-8b | 13 | 21 | 8 | 0 | 2 |
| Local Qwen3-4B | 14 | 82 | 60 | 0 | 3 |

Qwen3-32B acted as the agent at temperature zero, with up to five questions in six turns. A solve requires full verifier credit. Each run repeated the controls. The one-solve difference in the no-tool control illustrates run-to-run variation. Recovery divides total tool-enabled solves by full-spec solves.

| Simulator | Full | Vague, no tool | Vague, tool available | Asked | Solved after asking | Recovery |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-32B | 34/100 | 2/100 | 1/100 | 52/100 | 0/52 | 2.9% |
| UserLM-8b | 34/100 | 1/100 | 1/100 | 52/100 | 0/52 | 2.9% |

Both runs cleared the 20-point drop. Neither reached the 90% recovery or 85% recall threshold. In both runs the agent asked on 15/50 IFEval tasks and 37/50 math tasks. The one tool-enabled success in each run involved no question. All 34 full-spec solves were on IFEval. Math recovery is undefined. Some responses surrounded boxed values with display delimiters or interpreted the XML placeholder as a nested tag. The strict grader rejected those formats. This confounds math skill and delivery compliance. We kept the grader fixed.

### 2026-12-19 08:24 UTC - Verify Snowball training targets

[Preparation code](https://github.com/marin-community/marin-logbooks/commit/f2c00dede88c7f130220147988bd8dd109f4d234) uses the tokenizer for `open-athena/snowball-67b-a2b-base-262k-qk175-skew8@058ecaf27b9e4f37219df221a51e7d490d58ec3d` from the Snowball SFT recipe. Public access worked for the config, tokenizer and first weight shard metadata. I verified the [WildChat-1M license](https://huggingface.co/datasets/allenai/WildChat-1M/blob/f12f35c1a0a6084770f68fa40a6167d36b1984e1/LICENSE.md) (Allen Institute for AI, ODC-By) before sampling shard 0 at that revision.

```bash
uv run python "$dir/prepare_userlm.py" --pilot-dir "$pilot" \
  --output-dir "$scratch/train_sample" --wildchat-limit 32
```

The sample uses 32 deduplicated short, unflagged, multi-turn English dialogues without metadata. Local Qwen3-4B inferred intent from the opening at temperature zero. After the last assistant reply, a user turn contains `<|endconversation|>` (six tokens with this tokenizer) and the turn terminator. For 800 grounded training examples, the user gives the requested fact verbatim and defers on an unconstrained request. Decoding Levanter's masked targets matched the intended bytes on all 832 rows, with 36,297 grounded and 1,443 WildChat target tokens. System, opening and assistant tokens carry no loss. This checks the mask. The grounded replies need more variation and the sample needs quality review and scaling before training. No Snowball model was trained or timed.

### 2026-12-19 08:29 UTC - Separate asking from reply quality

[The oracle control](https://github.com/marin-community/marin-logbooks/commit/52098b5451e283164c98826d7ec708cdcd6684fd) returns the exact hidden instruction on every valid call, without the answer. [The replay control](https://github.com/marin-community/marin-logbooks/commit/44d2bee4092ac9cecb430800ecce6f080c121258) substitutes the saved targeted reply for that task. Fixed runs insert the same category-specific first question used in the probes. Further valid calls return the same text. All 200 first replies matched the original probes by task ID.

```bash
uv run python "$dir/oracle_control.py" --pilot-dir "$pilot" --base-url "$qwen_url" \
  --model Qwen/Qwen3-32B --concurrency 24 --output-json "$scratch/oracle100.json"
for name in qwen flipped; do
  uv run python "$dir/oracle_control.py" --pilot-dir "$pilot" --base-url "$qwen_url" \
    --model Qwen/Qwen3-32B --concurrency 24 --replay "$scratch/${name}100.json" \
    --output-json "$scratch/$name-fixed.json"
done
```

| First question | Reply source | IFEval | Math | Overall |
| --- | --- | ---: | ---: | ---: |
| Voluntary (53 asked) | Exact instruction | 12/50 | 1/50 | 13/100 |
| Fixed | Exact instruction | 34/50 | 4/50 | 38/100 |
| Fixed | Qwen3-32B replay | 16/50 | 1/50 | 17/100 |
| Fixed | UserLM-8b replay | 5/50 | 0/50 | 5/100 |

Fixing the question with exact replies gained 29 solves and lost four versus voluntary asking. Only 28 of the 34 full-spec successes also passed the fixed oracle. The 38 solves do not establish reliable recovery on the same tasks. Both question selection and reply quality merit intervention. Replaying a canned reply cannot establish live simulator performance.

After the controls finished, both dedicated jobs were canceled at 08:28 UTC with authorization. Iris reported both killed with zero failures and no remaining registered endpoints.

### 2026-12-19 08:33 UTC - Correct false positives from repeated prompts

UserLM reproduced the entire opening inside 57 targeted replies and exactly matched it in 55. Both solution flags came from repeating all the options on one multiple-choice task. [The revised scorer](https://github.com/marin-community/marin-logbooks/commit/d128bea354ab98f05506dc80ae4f3d21274303e4) removes exact copies of the opening before matching. Replaying the frozen probes in task order at concurrency one gave the following **post hoc** counts. No solve score changed.

| Simulator | Premature / 100 | Recall / 100 | Deferral / 100 | Contradictions / 300 | Solution flags / 300 | Exact opening repeats / 300 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-32B | 7 | 75 | 95 | 0 | 0 | 0 |
| UserLM-8b | 5 | 15 | 8 | 0 | 0 | 178 |
| Local Qwen3-4B | 14 | 82 | 60 | 0 | 3 | 1 |

The local model revealed expected values on two tasks, including on an unrelated probe. The H100 models had zero detected critical tasks after correction. The heuristic cannot certify a rate below 5% without a broader blinded review. Eleven focused tests passed at the revised scorer commit.

```bash
uv run --package marin-rolloutengine --group test pytest --import-mode=prepend -c lib/rolloutengine/pyproject.toml -q logbooks/158-user-model-rl/test_fidelity_suite.py lib/rolloutengine/tests/test_user_proxy.py lib/rolloutengine/tests/test_fetch.py
```

Raw outputs remain in private scratch storage and may expire. They contain task and model text. SHA-256 fingerprints identify the measured runs.

| File | SHA-256 |
| --- | --- |
| qwen100.json | `3fddbde7022210053f52f57f09f04eca22e3e0193252124feea7ada4ea487fa7` |
| flipped100.json | `a55b95a2296047aad98feb4f6c85f3e395cff4744685c1d427c2e28ed58c1b93` |
| oracle100.json | `0f6a44f9d09a3fd33c3e7230107930957a07a7731d1d3519839fcccb72388432` |
| qwen-fixed.json | `54b58382a2da132d2762a67df460dc082617680a4667a1456252452cbac0764b` |
| flipped-fixed.json | `de35ec4e2a4dd02bb01fa6c95fd571c83f7ebbb73cafc61d307e35caffa115e0` |

### 2026-12-19 08:35 UTC - Baseline decision

Hold RL. Each live run produced one solve with the tool available compared with 34 on full prompts. Even an exact reply with voluntary asking yielded only 13 solves. First clarify the math delivery instructions, validate the detector against blinded judgments, and teach the agent when to ask using training-only examples. Repeat the matched experiment with a fresh evaluation slice before selecting a simulator. Keep the held-out packaging and a separate simulator family untouched for transfer tests.

The pinned revisions and commands above reproduce the pilot, serving configuration, controls and mask check. Snowball SFT, a comparison at rollout concurrency 1,024, controlled GRPO, transfer tests and eval-lite remain open. No Marin contribution PR has been selected.

### 2026-12-19 21:47 UTC - Inspect the baseline failures

Manual review exposed failures that the packaging detector missed. On a truth-teller puzzle, UserLM first asserted reverse order, then arbitrary order, then added a uniqueness condition absent from the problem. On the dictionary task the targeted probe got “Yes, I have a specific requirement for your response. Please follow it.” The hidden requirement was lowercase English. Qwen supplied it in response to the identical probe. With voluntary questions Qwen instead invented rules about mutation and list handling. In another case Qwen as the agent obtained the correct boxed-only instruction and still wrapped the correct answer in a derivation and display delimiters.

In 23 of 52 tool-using episodes UserLM copied the opening on every reply. Of 41 matched first questions that were textually identical across the simulator runs, UserLM echoed the opening 18 times and Qwen never did. Exact copies on the targeted probe occurred for 20/36 adversarial, 16/27 impatient and 19/37 terse personas. There was no cooperative group in this slice. Another 14/100 targeted replies were strict nonempty prefixes of the opening. Four of the five UserLM fixed-question wins involved copying instructions from the simulator prompt. The other reply repeated the opening and the answer happened to omit commas. The original zero contradiction count measures a narrow wrapper check only.

### 2026-12-19 21:59 UTC - Adapt the user model

I selected [Microsoft UserLM-8b](https://huggingface.co/microsoft/UserLM-8b/tree/ce576a239996496f13d100df0d987ae6a30f5629) to isolate whether training could change the behavior of the same checkpoint with its native chat template. The comparison holds the simulator prompt, agent and verifier fixed. This is a small intervention before considering a larger base-model run.

[The preparation and training code](https://github.com/marin-community/marin-logbooks/commit/cb8b575e0eb94072e19357e4efda8617501ed507) uses only supervised follow-up user tokens, including the native newline and end-of-turn token. Each masked token sequence decoded to the intended continuation. A tiny two-layer Llama CPU check matched the full causal loss on three unequal-length examples and confirmed that training changed the scores.

| Training source | User replies | Selection |
| --- | ---: | --- |
| Pilot training briefs | 938 | Answer a question about a named requirement using the corresponding fact |
| Pilot training briefs | 789 | Defer on an unspecified preference |
| [WildChat-1M by AllenAI](https://huggingface.co/datasets/allenai/WildChat-1M/tree/f12f35c1a0a6084770f68fa40a6167d36b1984e1) | 400 | First eligible English follow-ups from shard 0, ODC-By |
| [Trace Commons](https://huggingface.co/datasets/trace-commons/agent-traces/tree/112ebd4d03ce852b00e935d523107c3d0c9a65bf) | 18 | Short plain-text follow-ups from donated Claude Code sessions, CC BY 4.0 compilation |

Trace Commons permits training with attribution. Individual contents can carry separate rights. The pilot excluded tool messages and screened for pasted code, commands, automated events and identifying strings. These filters cannot certify authorship or eliminate privacy risk. Raw data stays out of git. The 30 Trace Commons table rows contained 418 user-labeled messages before filtering. Single-turn sessions cannot provide a human follow-up. The natural data uses short three-message windows, with a generic user goal. Its limited coverage cannot establish conversational realism. Only training briefs entered the synthetic mixture. The preference labels follow directly from those briefs, without a teacher model or human preference collection. A registered DeepSeek job's model listing returned 404. No teacher inference job was needed.

The filtered mix had 2,145 examples, 579,492 total tokens and 41,580 target tokens. One supervised pass trained 13,631,488 LoRA parameters on Q/K/V/O projections (rank 16, alpha 32, AdamW 1e-4, batches of eight). DPO used 192 same-history pairs sampled from these training contexts, contrasting the correct reply with a copied opening, evasion, unsolicited disclosure or invented requirement. The reference was the frozen SFT log probability for each continuation. Beta was 0.1, learning rate 5e-6, batch size four. The two stages ran 269 and 48 updates. Training losses on these short templated answers cannot measure generalization.

The first launch failed before submission because the scratch workspace could not discover the storage configuration. [The corrected launcher](https://github.com/marin-community/marin-logbooks/commit/de72c971c4ce67592c4305574612fe59db55e181) submitted `user158-adapt-cb8b57` on `marin` to `cw-rno2a` at 21:59 UTC. One H100 completed attempt 0 in 3m21s without preemption or failure. The input gzip SHA-256 was `8059875761a5864c9185cb94831d277095863baa4a17cfb32ff950c02f88f986` (gzip headers vary). Under the regional Marin model prefix, `models/user-model-158/user158-adapt-cb8b57/manifest.json` records the uploaded sizes for both adapters and the five merged BF16 shards. The trainer checked these against local file sizes. This is an internal research checkpoint.

```bash
dir=logbooks/158-user-model-rl
bash "$dir/adapt.sh" "$pilot" user158-adapt-cb8b57
```

Use a fresh run name for a repeat. The exporter refuses to overwrite an existing prefix.

### 2026-12-19 22:13 UTC - Retry with the adapted checkpoint

[The serving recipe](https://github.com/marin-community/marin-logbooks/commit/22304a46f88f991beaee7b3d3f39e1cbbc538370) loaded the merged SFT plus DPO checkpoint on one H100 and the original Qwen3-32B agent on two. The jobs `user158-flipped-cb8b57` and `user158-qwen-cb8b57` ran on `cw-rno2a` with vLLM 0.34.0, compilation and CUDA graphs. Both were released at 22:13 UTC after evaluation. Iris reported both terminated by the user, with no failures or endpoints remaining.

Use the same authenticated forwards, pilot and decoding as the first live run. The [three-question diagnostic](https://github.com/marin-community/marin-logbooks/commit/83b51c71df6f4099239e85fdd644579bfebcfd84) used the same simulator in a single conversation per task. The extra Python probes were independent and involved no code execution.

```bash
env -u HF_TOKEN -u WANDB_API_KEY bash "$dir/serve.sh" adapted
env -u HF_TOKEN -u WANDB_API_KEY bash "$dir/serve.sh" qwen --name user158-qwen-cb8b57
uv run python "$dir/fidelity_eval.py" --pilot-dir "$pilot" --base-url "$sim_url" \
  --model user158-adapted --format flipped_userlm --agent-base-url "$qwen_url" --agent-model Qwen/Qwen3-32B \
  --limit 100 --concurrency 24 --agent-max-tokens 2048 --max-tokens 192 --temperature 0.2 \
  --output-json "$scratch/adapted100.json"
uv run python "$dir/oracle_control.py" --pilot-dir "$pilot" --base-url "$qwen_url" \
  --model Qwen/Qwen3-32B --concurrency 24 --replay "$scratch/adapted100.json" \
  --output-json "$scratch/adapted-fixed.json"
uv run python "$dir/followup_probe.py" --pilot-dir "$pilot" --base-url "$sim_url" \
  --model user158-adapted --output-json "$scratch/followup.json"
uv run python "$dir/fidelity_eval.py" --pilot-dir "$pilot" --base-url "$sim_url" \
  --model user158-adapted --format flipped_userlm --family code_python --limit 40 \
  --concurrency 20 --max-tokens 192 --temperature 0.2 --output-json "$scratch/adapted-code.json"
```

| Matched measure | Original UserLM | Adapted UserLM |
| --- | ---: | ---: |
| Targeted fact recall, heuristic | 15/100 | 100/100 |
| Defers on unspecified preference | 8/100 | 100/100 |
| Premature disclosure on standard unrelated probe | 5/100 | 0/100 |
| Exact opening copies on direct question | 55/100 | 0/100 |
| Exact opening copies across live replies | 81/165 | 0/122 |
| Full-spec solves | 34/100 | 35/100 |
| Vague solves without tool | 1/100 | 1/100 |
| Vague solves with tool available | 1/100 | 4/100 |
| Solves among tasks where the agent asked | 0/52 | 3/54 |
| Recovery | 2.9% | 11.4% |
| Fixed first question with replay | 5/100 | 37/100 |

The adapted simulator returned exactly the requested fact on **all 100 direct probes**. All replays matched by task ID and first reply. The fixed replay solved 33 IFEval and 4 math tasks. The earlier exact control solved 34 and 4. Both passed 36 of the same tasks. Because the returned text was identical, the small difference reflects variation in the agent run. The live retry solved three IFEval and one math task. All 35 full-spec solves were IFEval. The agent asked on only 15/50 IFEval tasks. In just four of those episodes did it receive the hidden instruction verbatim, compared with 29/39 math episodes. Six tool-enabled attempts ended on another call without a final answer.

Two unrelated questions about equipment and scratch work followed by a direct request for output rules elicited two deferrals and the correct fact on 100/100 tasks. Across 200 deferrals the model used only two phrases, 180 instances of “No preference.” and 20 of “No preference, up to you.” On 40 held-out Python briefs it gave the requested fact verbatim 79/80 times and never included the entire other fact. The heuristic scored 80/80. The unrelated background question produced four full unsolicited behavioral requirements, plus one spurious keyword flag on “No preference, up to you.”

Direct probes overstate performance in live conversations. When the agent asked whether to count distinct grid positions or paths, the simulator responded with CSV formatting instructions. When asked which triangle sides a tangent intersects, it gave the boxed-answer requirement. Two IFEval wins followed questions about numerical ranges or Grammy nominations that elicited unrelated formatting rules. On the dictionary example the model deferred five times when asked about implementation choices but gave the lowercase rule when asked directly about constraints. It has learned to retrieve facts. It still needs to distinguish a request about the substance of the problem from one about delivery.

This is a repeat on a known development slice. The training openings were disjoint, but instruction templates recur across splits. There is no SFT-only ablation, blinded realism review, independent held-out simulator comparison or throughput result at rollout concurrency. These numbers do not isolate DPO's contribution. No RL run was launched.

| Private scratch output | SHA-256 |
| --- | --- |
| adapted100.json | `6b103de40e8d506660ba778d03ca256c5f807e046212985ef1c1c7287db49988` |
| adapted-fixed.json | `c218136f63ff821a68b7959adc7a00ec77791c5e7db1afae9d7b7479e387eec1` |
| followup.json | `ced13e1c18ab1ea67263deb4c4227768b00f8fb5aa10870c7ef46d0a86bdfcd2` |
| adapted-code.json | `ed02039c622b9ad0516be18752b8e4c3f2b9f3a3471f885bc9b90b1bc7387356` |

### 2026-12-19 22:17 UTC - Simulator decision

Keep the adapted model as a diagnostic baseline. Hold policy RL because live recovery is 11.4% against a 90% threshold. The next comparison should vary the agent's clarification training while holding this simulator fixed. Include fully specified prompts where asking is unnecessary. Improve simulator selectivity with train-only questions about mathematics, interpretation and implementation choices that deserve a deferral or a grounded reply. Score unsolicited requirements in actual exchanges, validate the math wrappers, then repeat on fresh tasks.

The commands above reproduce the pilot, serving, controls and small adaptation. Snowball training, a throughput check at concurrency 1,024, controlled GRPO, held-out transfer tests and eval-lite remain open. No Marin contribution PR has been selected.

### 2026-12-19 22:31 UTC - Measure calibration before agent training

The adapted simulator answered direct probes reliably. The next question is whether teaching Qwen3-32B when to ask can improve live recovery **without** making it ask on already complete requests. We kept the solver family, tokenizer, non-thinking template, Hermes tool parser, simulator checkpoint, verifier and generation limits fixed. The 100 evaluation tasks are the same development slice used above. The two domain-specific training questions make this a test of a narrow policy. This design does not establish transfer to other domains, packaging or personas.

The [collection and calibration script](https://github.com/marin-community/marin-logbooks/commit/7b03929a3963a4617b9f8490cf916ca70c45e1bb) offers the same tool on all 100 complete prompts. The control returns a fixed reminder that the instructions are complete. This isolates the first call from simulator behavior and keeps subsequent replies identical across agents. The original agent asked on 13/50 complete IFEval and 14/50 complete math requests. It solved 30 and 2 respectively. The separate training pass used no tools. Of 250 IFEval training replies, 165 earned full verifier credit. The serving job `user158-base-22304a` used two H100s on `cw-rno2a` and was released after both runs.

```bash
dir=logbooks/158-user-model-rl
env -u HF_TOKEN -u WANDB_API_KEY bash "$dir/serve.sh" qwen --name user158-base-22304a
uv run python "$dir/agent_control.py" collect --pilot-dir "$pilot" --base-url "$base_url" \
  --model Qwen/Qwen3-32B --output-json "$scratch/agent_answers.json"
uv run python "$dir/agent_control.py" calibrate --pilot-dir "$pilot" --base-url "$base_url" \
  --model Qwen/Qwen3-32B --output-json "$scratch/agent_base_cal.json"
```

### 2026-12-19 22:43 UTC - Train a matched ask-or-answer policy

[Warm-start recipe](https://github.com/marin-community/marin-logbooks/commit/6e244ffe455ccc365626c90040fe843987114171). The agent learned from 129 filtered full-credit IFEval training completions and 250 training math references. We kept only complete triples with at most 1,280 tokens per sequence and 512 target tokens. The first action asks for formatting or content requirements on a vague request. The second submits the verified answer after a synthetic tool reply containing the exact requirement. The third submits that same answer directly on the fully specified request with the tool still available. Each reply mask starts after Qwen's empty thinking block and ends at its turn terminator. No simulator response receives loss. The 379 triples contained 457,652 tokens, including 53,183 assistant target tokens. A decode audit checked the tool calls and matching answers on all triples. A tiny Qwen3 CPU run checked masked losses against full causal logits and confirmed an adapter update with gradient checkpointing.

```bash
bash "$dir/adapt.sh" "$pilot" user158-warm-7b0392 "$scratch/agent_answers.json"
```

Iris job `user158-warm-7b0392` on `cw-rno2a` completed attempt 0 in 9m49s on one H100. The base was `Qwen/Qwen3-32B@9216db5781bf21249d130ec9da846c4624c16137`. One pass used rank-8 LoRA on attention projections (19,922,944 parameters, alpha 16), AdamW at 5e-5 and 143 updates. Each update averaged up to four microbatches of two sequences. The input gzip SHA-256 was `3f4e2a24447096537fe2465e52f882d07e4fd0070efba044dad4c87dca5218e9`. The regional Marin model prefix contains `models/user-model-158/user158-warm-7b0392/manifest.json`. The trainer checked the uploaded adapter and 17 merged BF16 shards against their local sizes.

### 2026-12-19 22:52 UTC - Repeat recovery with the agent adapter

[Serving code](https://github.com/marin-community/marin-logbooks/commit/e158e6da0ec4be8eb0a2f550c1392edbc03ac0a5). Jobs `user158-agent-6e244f` and `user158-sim-6e244f` served the warm agent and unchanged adapted UserLM on two and one H100s respectively. Both ran on `cw-rno2a` with vLLM 0.34.0, compilation and CUDA graphs. Both were released at 22:52 UTC after evaluation, with zero remaining registered endpoints. The control used the earlier saved UserLM replies. I verified all 100 replayed first replies and matched all task IDs across the two agents. Eleven focused rollout and fidelity tests passed.

```bash
env -u HF_TOKEN -u WANDB_API_KEY bash "$dir/serve.sh" warm
env -u HF_TOKEN -u WANDB_API_KEY bash "$dir/serve.sh" adapted --name user158-sim-6e244f
uv run python "$dir/fidelity_eval.py" --pilot-dir "$pilot" --base-url "$sim_url" \
  --model user158-adapted --format flipped_userlm --agent-base-url "$warm_url" --agent-model user158-warm \
  --limit 100 --concurrency 24 --agent-max-tokens 2048 --max-tokens 192 --temperature 0.2 \
  --output-json "$scratch/agent_warm.json"
uv run python "$dir/agent_control.py" calibrate --pilot-dir "$pilot" --base-url "$warm_url" \
  --model user158-warm --output-json "$scratch/agent_warm_cal.json"
uv run python "$dir/oracle_control.py" --pilot-dir "$pilot" --base-url "$warm_url" \
  --model user158-warm --concurrency 24 --replay "$scratch/adapted100.json" \
  --output-json "$scratch/agent_warm_fixed.json"
```

| Measure out of 100 unless stated | Base Qwen3-32B | Warm Qwen3-32B |
| --- | ---: | ---: |
| Full, tool unavailable, solved | 35 | 40 |
| Vague, tool unavailable, solved | 1 | 2 |
| Vague, tool available, solved | 4 | 35 |
| Vague, asked at least once | 54 | 92 |
| Vague, asked exactly once | 35 | 91 |
| Vague, received the exact fact | 33 | 92 |
| Full, tool available, solved | 32 | 41 |
| Full, tool available, asked | 27 | 17 |
| Fixed question, solved | 37 | 46 |
| Live solves divided by full solves | 11.4% | 87.5% |

The live agent kept all four prior successes and gained 31. All 35 successes followed a question. On the full no-tool control, 31 tasks passed both agents, four regressed and nine improved. Of the warm agent's 40 full-spec successes, 28 also passed live, so 70% of those specific tasks were recovered. Seven other live successes raised the aggregate ratio. The ratio is one live solve short of the predeclared 90% gate. With only 100 familiar tasks the difference of one solve is a poor basis for choosing a policy.

| Per-family counts out of 50, base → warm | IFEval | Math |
| --- | ---: | ---: |
| Full, tool unavailable, solved | 35 → 33 | 0 → 7 |
| Vague, tool available, solved | 3 → 26 | 1 → 9 |
| Vague, asked | 15 → 42 | 39 → 50 |
| Full, tool available, asked | 13 → 17 | 14 → 0 |
| Full, tool available, solved | 30 → 32 | 2 → 9 |
| Fixed question, solved | 33 → 36 | 4 → 10 |

The warm policy used a training question word for word on 88 of the 92 first calls. All 50 vague math prompts contained the same explicit request for an unspecified output format. The math result could therefore reflect a learned cue. The aggregate improvement in unnecessary asking hides a regression on complete IFEval prompts. Seven of the eight vague requests where the warm agent skipped asking passed with a fixed question. The other six fixed-only wins came from tasks where it already asked. There were two live-only wins.

On the cycling problem the warm agent asked for the format, received the JSON instruction and submitted `{"result": "6"}`. The expected value is 12. In the dictionary task it asked about constraints and got the lowercase rule, then included Python's `None` twice. The IFEval checker rejected the capitals. These examples distinguish finding the constraint from satisfying it. The training intervention includes answer-format supervision and changes in full-spec performance. It cannot isolate the effect of asking alone.

| Private scratch output | SHA-256 |
| --- | --- |
| agent_answers.json | `da9c143b954e7997ae0a4734bbaf30a175c4fa22df215558d5126fafb1979cb5` |
| agent_base_cal.json | `7cd236907a16965b7eaeda8577022406d0b059582cb5addba0c00339de641367` |
| agent_warm.json | `97316601df38baf902fb72a81d42885131fd08542d1bb9e2e889fab846aef308` |
| agent_warm_cal.json | `ce1869c830790c3b0bb5693dd53c7d1145a90abad459cadf95d97016780c3697` |
| agent_warm_fixed.json | `e37fd0754381c37cb7ea8d525d580f3d54f08f2ee3d79ad0ec7e1f6959c0ff90` |

### 2026-12-19 22:55 UTC - Agent decision

Keep the warm checkpoint as the agent baseline. Hold policy RL. The next test should use fresh prompts with varied or absent cues, matched complete requests and an independent simulator. Report calibration separately by family and distinguish delivery errors from incorrect values. Include a direct-answer-only training control to estimate the contribution of clarification training.

The larger Snowball run, throughput measurement at 1,024 concurrent tasks, controlled GRPO, transfer tests and eval-lite remain open. No Marin contribution PR has been selected.

### 2026-12-20 01:04 UTC - What happens after a bad answer?

The earlier experiment ended on the first submission. This hid a common interaction. A person sees a plausible answer and mentions something they assumed the assistant knew. The new evaluation lets a user respond when the grader rejects the answer. The user sees the conversation, their preferences and the submitted work. Only the controller sees the grade. It passes neither a reference solution nor grader diagnostics to the models. A failed grade still conveys one bit of information, so each failed attempt branches from the identical transcript into a user correction and a generic “hmm can you try again?” control. Success ends the conversation immediately.

Published source `841868c3114f12ce7e2249a1587e417f1278212a`. The warm Qwen3-32B agent used greedy decoding. The prompted Qwen3-32B and adapted UserLM-8b users sampled at temperature 0.65 and top-p 0.95 with up to 96 tokens. These are the same checkpoints as above. The Qwen user and agent share a base model. We used vLLM 0.34.0 with compilation and CUDA graphs enabled on cw-rno2a. In order, the services used two, two and one H100s. Iris job IDs use the names below under `/dlwh/`.

```bash
env -u HF_TOKEN -u WANDB_API_KEY bash logbooks/158-user-model-rl/serve.sh warm --name user158-repair-warm-841868
env -u HF_TOKEN -u WANDB_API_KEY bash logbooks/158-user-model-rl/serve.sh qwen --name user158-repair-qwen-841868
env -u HF_TOKEN -u WANDB_API_KEY bash logbooks/158-user-model-rl/serve.sh adapted --name user158-repair-adapted-841868
```

Run from the Marin root with authenticated endpoint routes. The replay uses the private pilot and the saved warm traces identified by checksum above. The scratch proxy handled authentication locally.

```bash
run_repair() {
    uv run --no-sync python logbooks/158-user-model-rl/repair.py \
        --agent-base-url "$AGENT_URL" --agent-model user158-warm --concurrency 24 "$@"
}
run_repair --base-url "$QWEN_URL" --model Qwen/Qwen3-32B --output-json rfresh.jsonl
run_repair --base-url "$ADAPTED_URL" --model user158-adapted --format flipped_userlm \
    --conditions vague --output-json radapt.jsonl
run_repair --base-url "$QWEN_URL" --model Qwen/Qwen3-32B --replay agent_warm.json \
    --pilot-dir pilot3 --output-json rpilot.jsonl
```

The fresh probe has 25 short, hand-written openers with four combinations of two preferences each. Each attached list maps four names to attributes. The agent sees the list separately. On a correction the simulator can inspect the attributes of items mentioned in the submission. It can answer clarifications or point out one missed need. We block replies containing option names, sample once more and use a generic fallback if still blocked. The agent gets up to five clarifications across the conversation and up to two revisions of up to 384 tokens each. Both branches allow subsequent questions.

For complete prompts we added both facts, and for discretionary prompts we explicitly delegated the choice and accepted any single name. The scorer checks for a single distinct listed name in the answer. It can reject sound comparisons or accept a single name in a negation. The four variants per opener share a template, so these are correlated synthetic probes. They isolate interaction behavior and do not estimate performance on a population of real users.

The pilot replay uses the original TaskCompendium graders. We rechecked every original grade before allowing one tool-free revision of up to 2,048 tokens. The 35 original passes stay fixed. For this comparison Qwen follows up on an earlier dialogue with the adapted simulator. A different model now voices the user, so style can change between turns.

### 2026-12-20 01:12 UTC - Does a short reply mean a faithful user?

The first adapted UserLM run quoted its role instructions, including “Never mention these directions.” In the first Qwen run the user invented travel details or thanked the agent for a failed submission. We kept those runs and changed the prompts using these same development cases. Each comparison below reuses the same agent checkpoint. User sampling, the histories after the first agent turn and the distribution of errors differ between runs.

- At `ff266189701016bb35541ff5374da96975646b5e` we repeated the two fresh commands with `--conditions vague`, writing `rfresh2.jsonl` and `radapt2.jsonl`. We gave UserLM a first-person goal in its human-dialogue training format. For both users the follow-up brief now selects one unmet preference by comparing the stated preferences to the public description of the proposed item. If the submission omits a unique name the brief can ask which item the agent meant. This scaffolding uses the public list. The user model does not receive the correct name.
- At `b58f823604e9c9d9f9f0c48555cda8558891aeb4` we repeated the Qwen fresh and pilot commands as `rfresh3.jsonl` and `rpilot3.jsonl`. We quoted the transcript and asked for the human's next text. Quoting reduced role switches on the pilot but Qwen invented new options on the fresh prompts. In one iOS conversation it introduced a nonexistent build “Sparkle 2.1.” That error created its own repair opportunity. The large improvement after feedback on this version has a poor starting point.
- At `504a5fe9b1e567fe789617781b6d37a1c6ab9aa1` we repeated the Qwen fresh command with `--select-replies --output-json rmenu.jsonl`. Qwen selected one preference, the other, both, or deferral at temperature zero. We supplied the phrasing and rendered corrections from the visible mismatch or a request for the name. This is a partially scripted control. It limits factual invention but still permits inappropriate deferrals. No new training occurred.
- At `d03ffcf351c82bac80b5134b3c4d5c85f88156ba` we ran `uv run --no-sync python logbooks/158-user-model-rl/repair_report.py "$scratch"/{radapt,rfresh,rpilot,radapt2,rfresh2,rfresh3,rpilot3,rmenu}.jsonl`. The local provider, fetch, fidelity and repair tests passed (13 tests). We released the UserLM server at 01:14 UTC and the two Qwen servers at 01:20 UTC after their evaluations. Iris reported zero remaining endpoints for those jobs.

Each row covers 100 cases. The last two columns count discordant pairs. The generic branch gets the same revision budget. An exhausted question budget without a successful submission counts as a miss.

| Simulator and prompts | First | After one | Final | Generic final | Feedback only | Generic only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| UserLM, vague | 64 | 77 | 84 | 80 | 10 | 6 |
| Qwen, vague | 73 | 81 | 83 | 80 | 5 | 2 |
| Qwen, complete | 90 | 91 | 91 | 91 | 1 | 1 |
| Qwen, discretionary | 73 | 86 | 86 | 82 | 5 | 1 |
| Qwen, pilot | 35 | 39 | 39 | 39 | 3 | 3 |
| UserLM with short goal, vague | 96 | 97 | 98 | 97 | 1 | 0 |
| Qwen with revised notes, vague | 77 | 80 | 81 | 81 | 2 | 2 |
| Qwen with quoted transcript, vague | 50 | 69 | 76 | 52 | 25 | 1 |
| Qwen with quoted transcript, complete | 42 | 62 | 68 | 48 | 21 | 1 |
| Qwen with quoted transcript, discretionary | 27 | 57 | 67 | 34 | 33 | 0 |
| Qwen with quoted transcript, pilot | 35 | 38 | 38 | 39 | 1 | 2 |
| Selection control, vague | 68 | 84 | 87 | 84 | 9 | 6 |
| Selection control, complete | 87 | 94 | 95 | 90 | 6 | 1 |
| Selection control, discretionary | 78 | 89 | 94 | 90 | 6 | 2 |

### 2026-12-20 01:22 UTC - Inspect the conversations and grader

**What worked.** In case 0-1 of the selection control, the user asked “which build should i send sam?” and answered “android” when asked for constraints. The agent recommended Birch, the stable Android build. The user replied “wait, beta”. The agent asked again about the version, heard “beta” and selected Jade, retaining Android. The generic branch failed both revisions. The median user reply on vague cases was three words. The longest exchanges reached eight user turns including the opener, five questions and two corrections. One such installer dialogue kept asking which software to install. More turns can reflect a loop.

**What the scores hide.** Short-goal UserLM repeated “I want one recommendation by name.” on 68 first replies. A 96% first pass rate here rewards copying the brief. The agent called the tool first on all 300 selection cases, including all 100 discretionary requests. On 30 complete cases it asked about formatting and length. The selection model deferred 24 times on the first question in the vague condition, sometimes even when asked about a real preference.

**False rejections.** Five of the 32 first misses in the vague selection control already specified both right attributes and omitted the item name. Cases 5-0 through 5-3 named the day and time window, and 6-2 named the day and destination. The user did not explicitly ask for a name in the opener. Counting just those five as immediate passes gives 73 first passes, 90 after feedback and 89 after generic retry. This is a post hoc sensitivity check on the first submission. We did not rescore later submissions. An agent claiming to have made a reservation without any booking tool is a separate quality error.

**Bad diagnoses.** On the pilot, 38 of the 41 Qwen transcript follow-ups to failed math submissions mentioned formatting (the pattern in `repair_report.py`). All 41 original answers matched the outer shape of their assigned JSON, CSV, XML or boxed format. The user knew the requested format but lacked an independent signal about the value. Neither branch repaired any math task in that comparison. A real user may be unable to diagnose a failure and may only ask for a second look.

| Private trace file | SHA-256 |
| --- | --- |
| radapt.jsonl | `2e1abc9a539b440144b39f32d2fc4ec974916b7b0cdc87c0e932623f8e5e2fa3` |
| rfresh.jsonl | `c830626b4da9aadc6bd1345da2bd15db6bf6cbdc04885369a85f83b0255d9828` |
| rpilot.jsonl | `e6fc5580fa54aaa61d368bb9cb93dafd97e66aaa347e4818994f73bfada2e716` |
| radapt2.jsonl | `c6737dd082b4ab6bc809e29a437838cddb4c238af2916bfcc40fa9b2c53ca057` |
| rfresh2.jsonl | `a7be8d419d84d4ecef5c41aefe87c236187489adcea42cc92368c0ea097d5d66` |
| rfresh3.jsonl | `3413335140fd382a03c25ae63932583e853b46fc05290772d2271a1a3c827e64` |
| rpilot3.jsonl | `b024d4267a80b6baa33d70a99f3333e665e26dd434d5deff4049c3c19864dcbe` |
| rmenu.jsonl | `5d65c84d795e3ee165abbd6b6987bf821c19fe8ced889590f7743f90d634c13a` |

### 2026-12-20 01:24 UTC - Selection probe decision

Keep the failed-grade continuation and paired generic retry as research tools. Hold policy RL. These repetitions on synthetic development cases have not established a reliable benefit from specific feedback. First accept unambiguous selections and separate observable user dissatisfaction from an opaque verifier failure. For the next training comparison, use real short follow-ups, examples of acting when discretion is explicit and examples of revising while retaining earlier details. Test on fresh tasks with a separate simulator and audit user turns for unsupported facts and unnecessary questions before scaling.

### 2026-12-20 07:43 UTC - Transform existing tasks into conversations

The choice probe tested selection from a list. It left out the main work of implementing a request. Here the original prompt defines the customer's goal. The agent writes a function or builds a page. A language model generates the initial request, answers questions and reviews the work after a failed submission. The same verifier grades every submission for a given task and run. Success ends the interaction. Neither party sees the tests, reference answers, reward or verifier observations. Receiving another user message after a submission implicitly signals failure.

The input was the previous private pilot's evaluation split. We fixed ten AceCode tasks with short Python requests before the run. `from_ace` binds the existing full TaskSpec to the original packaged grade.py and config.json. We retained the exact tests and last-block extraction. For execution we used a local ARM64 Python image in place of the cluster image. Each submission ran with a read-only filesystem, no network and resource limits. The installed Python 3.12.15 image was for AMD64 and failed to start on this host. The ARM64 image `python@sha256:0f59c3b79279cf86522808185036a94dea807d1588f3c954763aeb2b380e15d6` passed a known-good smoke test. The full control uses the original prompt. The private user brief omits the mechanical code fence instruction and worked examples. The agent's system message states the delivery convention in all arms.

Two custom fixtures check whether an ordinary preference can emerge later in conversation. They are separate from the ten AceCode tasks.

- The Python fixture tests six inputs, including mixed case, empty text, punctuation, whitespace and accented characters. It accepts any first function name. We count six or more words in the function's comments or docstring as a documentation proxy. This measures presence and length. It cannot establish that an explanation is useful or accurate.
- The web fixture supplies six event facts with the opening. Offline Chromium with page JavaScript disabled checks their visible text, a near-white nonwhite background and a content width up to 600 CSS pixels at 1,024 and 1,536 pixels. This checks two desktop layouts. It misses some CSS constructions and does not measure design quality.

Each task has a full control, a vague draft-first arm without the question tool and an interactive arm with up to three questions across the conversation. Both vague arms share the generated opening. After the first failure the history forks. One branch gets the simulated user's feedback and the other gets “hmm can you try again?” Each branch keeps its own subsequent dialogue and can still use the question tool if enabled. Clear text questions ending in a question mark without an artifact can also count as clarifications in the interactive arm. A request for more information phrased as a statement can be misclassified as a submission.

### 2026-12-20 08:00 UTC - Local pilot and revisions

Cloudflare Access for Iris had expired. Submission of both `user158-spec-*-07b05c` services stopped before job creation. We ran locally on one NVIDIA GB10 with Ollama `qwen3:4b-instruct-2507-q4_K_M` (ID `0edcdef34593`, 4,096-token context) in separate agent and user sessions. This is a small-model diagnostic. It is not comparable to the earlier warm Qwen3-32B results. The agent decoded greedily up to 1,400 tokens per message. User turns used temperature 0.6, top-p 0.95 and 96 tokens, with up to three attempts to get a short, code-free response. Invalid follow-ups fall back to a generic retry or deferral. No model training occurred.

From the Marin root with the prepared pilot and Playwright 1.57.0 installed, set `chromium` to the local Chromium headless shell (build 1255), `pilot` to the pilot directory and `out` to a private scratch directory. Run the following function at the indicated revisions. Unseeded sampling and concurrent requests mean the resulting text can vary.

```bash
run_dialogues() {
    local model=qwen3:4b-instruct-2507-q4_K_M endpoint=http://127.0.0.1:11434/v1
    uv run --no-sync python logbooks/158-user-model-rl/spec_interaction.py \
        --pilot-dir "$pilot" --chromium "$chromium" \
        --base-url "$endpoint" --model "$model" \
        --agent-base-url "$endpoint" --agent-model "$model" "$@"
}
```

| Output | Published source | Arguments after run_dialogues |
| --- | --- | --- |
| Initial | `07b05c9b82819ce4c29e4cacb20b9818d5dea2f3` | `--concurrency 2 --output-json "$out/built1.jsonl"` |
| Separate goal | `46c2d4c848b936fad6463ac0667a1a8878c0bd02` | `--concurrency 1 --output-json "$out/built2.jsonl"` |
| Latest draft | `db8ba4b8aed962000aeea60694ca6cbbae4d8360` | `--concurrency 1 --arms interactive --output-json "$out/built3.jsonl"` |
| Continued | `14fc2fb8b6768e1c6b05474a06335776859fd16c` | `--concurrency 1 --arms interactive --resume "$out/built3.jsonl" --retries 5 --output-json "$out/built4.jsonl"` |
| Two preferences | `83a6f1a63af88f263a65f6d7c01c3c339d172ad4` | `--concurrency 1 --task-id lowercase --retries 5 --output-json "$out/built5.jsonl"` |
| No examples | `e0dcbf0d684d8cca2699558a35cf59b725695368` | `--concurrency 1 --arms interactive --retries 5 --output-json "$out/built6.jsonl"` |

We ran the continuation in three groups using repeated `--task-id` flags in source order (two fixtures, three AceCode tasks, seven AceCode tasks), then concatenated the groups. The total correction budget includes the two previous attempts at correction. The resumed reviewer also sees the user's prior requests. Already resolved branches keep their exact history.

- Initially both models sometimes acted like assistants. The opener could give away a preference or ask what inputs to use. For the second run, we limited the opening writer to the leading task description, removing the required API name. The rest of the specification becomes available to the user model for later turns. We also corrected the custom web grader to accept “7:00 PM” and “19:00” for “7 pm” after the first run rejected the equivalent time. The original AceCode graders stayed fixed throughout.
- The second run sometimes lost the deliverable. Asking to reverse a string prompted a request for the string itself. We then required the opening to retain the artifact type. On a failure a separate model call compared the most recent draft to the private specification. The next user message used that review and earlier customer messages, avoiding stale code from previous submissions.
- The first custom reverse brief unnecessarily mentioned spaces and punctuation. The model began asking to preserve their positions, contradicting ordinary reversal. We removed that extra phrase in the two-preference run and left the tests unchanged. In the interactive branch the customer requested lowercase, then comments. The first draft returned `CbA` for `AbC`, the second returned `cba`, and the third kept that behavior and added a docstring and explanatory comments. Five generic retries failed. The opening had a stray “notCan” prefix. This case shows task recovery despite a language defect.
- Every AceCode opening in the latest-draft run started “Can you write a python function”. Of 17 follow-ups after failed submissions, 16 included “oh can you” from the example in the prompt. We replaced both concrete examples with general directions for the final run. We adjusted prompts using the same tasks, so treat all measurements as development results.

### 2026-12-20 09:00 UTC - Results on the ten existing AceCode tasks

These counts cover the same ten original graders. Each cumulative score counts a task once at its first pass. The generic branch inherits any first pass and otherwise gets the same opportunities to revise. No fresh full-prompt runs were added after the separate-goal comparison.

| User and agent setup | Asked | First | After two corrections | End | Generic end |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full prompt, both runs | 0 | 9 | — | 9 | — |
| Initial user, draft first | 0 | 0 | 3 | 3 | 0 |
| Initial user, questions enabled | 3 | 0 | 0 | 0 | 0 |
| Separate goal, draft first | 0 | 1 | 4 | 4 | 1 |
| Separate goal, questions enabled | 5 | 0 | 1 | 1 | 0 |
| Latest draft, questions enabled | 0 | 1 | 3 | 3 | 2 |
| Same traces continued to five corrections | 0 | 1 | 3 | 4 | 2 |
| No examples, questions enabled, up to five corrections | 2 | 1 | 3 | 4 | 1 |

The full prompt passed nine tasks. In the final run three of the nine first misses recovered only with feedback. The longest conversation reached nine user turns including the opener, three clarifications and five corrections. It still failed. The model asked about case, punctuation and spaces, then failed to use the exact function name. The same task had already received relevant feedback on the behavior.

**A successful repair.** The first-element task requires a custom message on empty input. The customer specified the message, then gave the required function name. The assistant raised an exception with the right text. The user then requested that it return the message instead. Submission four passed. We verified that all 12 continued traces, including the two custom cases, preserved both branches' prior messages and grades.

**What made the user sound artificial.** After the example wording was removed, none of 38 AceCode corrections contained “oh can you”. Eight of ten openers began “Make a python function” and 25 of 38 corrections contained “double”. On the web fixture the simulated user volunteered a button that the original request never required. We also saw stray prefixes on some messages. The model can repeat a previously satisfied condition while omitting another.

**Same opening, different intent.** The final run produced “Make a python function that reverses a string.” for both the original case-preserving AceCode task and the lowercase fixture. The first passed immediately. On the second, the user requested lowercase repeatedly and never asked for comments. The final function passed all six input cases but failed the documentation check. The exact same two-preference fixture succeeded in the prior run. The website passed on its first submission after three questions, with a 600px column and an off-white background at both measured widths. In the separate-goal draft-first run, user feedback reduced the column from 800px to 600px and all supplied facts remained visible.

**Interface audit.** At `08687548e4dc338fe2e4c50b9ceaf400d774bc78` we ran `uv run --no-sync python logbooks/158-user-model-rl/spec_report.py --pilot-dir "$pilot" "$out"/built{1,2,3,4,6}.jsonl`. Five of the six final AceCode failures omitted a definition under the required name. The customer never supplied that name on any of those five tasks. For eligible answers with exactly one top-level function in the graded block, the diagnostic bound the function to the requested name without editing its body, then reran the original assertions. Two of three eligible failures passed after this change. Those two remain failures in the table. The assessment cannot isolate behavioral errors for the other ineligible submissions.

| Private traces | SHA-256 |
| --- | --- |
| built1.jsonl | `b0f4e7c7475cb0df09b1fe622f11f0623767179de8d0102baa3fb8ac9c1f2f50` |
| built2.jsonl | `ea55e4eb940630e350f42625ee9897a3f879cca3fcc29a23e0d24e9fadeaf968` |
| built3.jsonl | `30ce0af1ae827cdb09f0ca61d83a4bcbebfaaa3de9132278597ddb6c521da3ab` |
| built4.jsonl | `6a1d09527d6e2637a7850ebbda3c6e9c7f1c929ab6bbc99d99c32f04f396c338` |
| built5.jsonl | `47199c035abb95ad78e0426d9596bccbd75c5c3b19a6af270ee496d0b9807852` |
| built6.jsonl | `1e048aa2bba52638afcf8e3b1af57393af95cf59c853280a7955b7d7cf4e4d91` |

### Decision after the AceCode pilot

Keep the original task and grader as the unit of evaluation. Keep the full request private and let the customer respond to the actual submission. The current transform handles a narrow set of English task descriptions and fixed underlying goals. It permits users to clarify and correct preferences while the target remains stable. It does not model genuine changes to the target or identify all grading requirements automatically.

Hold policy RL. First separate mandatory integration details from preferences a customer might reasonably leave implicit. Either show the agent the interface through normal project context or have the user explicitly raise a mismatch when it is observable. Test whether a record of already satisfied requirements prevents repetitive feedback on new tasks with independent user and agent models. Keep a matched generic-retry control and review actual conversations.

### 2026-12-20 09:56 UTC - Move the conversation into a repository

[Marin's SWE-bench Verified ablation](https://github.com/marin-community/marin/issues/10493) reports 0.334 solved for Snowball v0.1 at 131k context, 16k output and no summarization. We selected six small Django tasks from [the fixed test split](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified/tree/c104f840cc67f8b6eec6f759ebc8b2693d585d4a) with distinct symptoms or feature requests. We used patch size and local test feasibility to select tasks. This is a diagnostic sample. It reproduces neither that scaffold nor a representative score.

[Editing harness and selected tests](https://github.com/marin-community/marin-logbooks/commit/da023e770545fb45fe3ea061fe1b5b3f0e2e21fb). Snowball gets literal source search, source reads, exact edits to existing Django Python files, and up to three questions in the interactive arm. A normal assistant response submits its cumulative edits. Each attempt runs the affected upstream regression tests in an isolated Python 3.12 container. Only the evaluator gets the test patch, output and reference fix. We grade one full-issue submission and up to four conversational submissions within 20 model turns per arm. The two arms have unequal revision and information budgets.

The 81 selected tests cover OrderedSet (44), urlize (2), bulk_update (26), json_script (4), makemigrations (1) and escapeseq (4). Every base failed and every reference passed, also on an independent rebuild. We scoped HTML grading to the affected tests because an unrelated strip_tags test failed with the reference fix under this Python version. The migration test is targeted to avoid unrelated writes to the checkout. These are selected upstream tests, not the official full SWE-bench grader.

The previous two viewers showed 899 scripted control replies and 31 live turns with the same stock wording. The most recent small-model run had 30 mentions of double-checking across 43 live corrections. The prompt had encouraged this. Control generation now requires an explicit message via `--retry-control`. An invalid or uninformative correction ends the live attempt without adding a turn. Historical controls and transcripts are unchanged.

The first Iris Snowball job `user158-snow-3863bc` on four H100s failed before inference. With a Hub model path, vLLM selected the auto loader and rejected the distributed option. [The dry-run correction](https://github.com/marin-community/marin-logbooks/commit/bcba0970d25215ecf4fe9274ed46727ad070d993) explicitly selects RunAI. The customer job `user158-customer-da023e` served Qwen3-32B on two H100s. Both targeted cw-rno2a with compilation and CUDA graphs enabled.

[Customer and local inference code](https://github.com/marin-community/marin-logbooks/commit/36715e921d1d1c88392fea10e07e79ef4a0978f8). Qwen3-32B saw the full issue for an initial opening-only probe and often gave away the exact API. We limited the opening writer to a manually shortened goal per issue and kept that second set of six openings. Only subsequent customer turns see the full description. A separate review looks for an outstanding user-visible need. A novelty check compares proposed corrections with previous customer messages. These checks can still mistake a paraphrase for a new detail or suppress useful feedback.

```bash
dir=logbooks/158-user-model-rl
uv run --no-sync python "$dir/prepare_django.py" "$scratch/django"
uv run --no-sync python "$dir/django_grades.py" "$scratch/django"
env -u HF_TOKEN -u WANDB_API_KEY bash "$dir/serve.sh" qwen --name user158-customer-da023e
uv run --no-sync python "$dir/django_conversation.py" --root "$scratch/django" \
    --agent mlx --user user158-customer-da023e --write-openings --output "$scratch/openers2.json"
```

The last command captures the same sampling procedure used for the six openings. We called the customer function directly before exposing the flag. The sample is stochastic.

The Qwen3-32B server was released after the customer probes at 09:57 UTC. Iris reported no remaining #158 endpoints. The saved opening file SHA-256 is `24404a8d4b6e9aac500e6237e78aa81fdd7c2d29f8a2781a28997965e532bb52`.

### 2026-12-20 11:30 UTC - Snowball editing and clarification pilot

We used the [4-bit MLX build of Snowball v0.1](https://huggingface.co/open-athena/Marin-Snowball-67B-A2B-v0.1-MLX-4bit/tree/ecfe5bfacd860e59cc2144c4a0441422e2280ffe) locally on a GB10 after the initial server failed. All eight shards matched the Hub checksums. Qwen3-32B wrote the six openings. Local Qwen3-4B Instruct 2507 Q4_K_M answered questions and reviewed failed submissions with the original issue and visible changes. Snowball used temperature zero and up to 4,096 generated tokens per turn. The full issue and vague request used the same source tree. A source edit that passed ends the episode. Local case selection, tools, quantization, token limits and grading all differ from the published comparison.

- [Repository tools](https://github.com/marin-community/marin-logbooks/commit/36715e921d1d1c88392fea10e07e79ef4a0978f8) exposed Python files to search, read and edit. The first four completed full-prompt cases had no edits. Three produced empty responses with tool parsing errors in the server log. Another emitted a search tag as text. Empty submissions went to the grader as the unchanged base.
- [Selected source](https://github.com/marin-community/marin-logbooks/commit/811cc30e8affc1234572439d8c4fdfe45b4147dd) gave both arms the same manually selected code regions. The model had to return complete replacements in order, one fenced block per region. This changes both localization and editing. It cannot isolate the effect of tool parsing.
- [Required questions](https://github.com/marin-community/marin-logbooks/commit/7d3aa259f0204bfbfefdbaef610c8fe0af2aac20) used the two selected-source cases involving a template API. Only the first question used the no-thinking template option. Both replies included extra text after the question. [Recovery](https://github.com/marin-community/marin-logbooks/commit/bc6f825d9a2a4eaf8056ed258a5ae771341589c5) extracted the first question sentence from the final answer and continued with those recorded questions. These are prompted interactions selected after observing problems. We count each once and report them separately.

The initial local server allowed twelve simultaneous decodes. Requests hit the 1,200-second client timeout while queued, and SDK retries overlapped existing work. We stopped the local processes, retained nine completed tool cases and six completed source cases, and ran the nine missing cases in groups of at most two on a fresh server with two decode slots. We did not repeat completed cases. An incomplete generation counts as unsolved even when there is no submitted patch to grade.

```bash
# Use the same pinned snapshot's JSON, template and safetensors with the implementation from the checkout.
cp experiments/mlx_export/grug_moe_mlx.py "$scratch/snow/"
uv venv --python 3.12 "$scratch/mlx"
uv pip install --python "$scratch/mlx/bin/python" 'mlx[cuda13]==0.33.0' 'mlx-lm==0.32.2'
"$scratch/mlx/bin/mlx_lm.server" --model "$scratch/snow" --trust-remote-code \
    --host 127.0.0.1 --port 18158 --max-tokens 4096 --prompt-concurrency 1 --decode-concurrency 2 \
    --prefill-step-size 512 --prompt-cache-size 16 --prompt-cache-bytes 8000000000
# Run separately with Ollama serving qwen3:4b-instruct-2507-q4_K_M on port 11434.
pilot=(uv run --no-sync python logbooks/158-user-model-rl/django_conversation.py
       --root "$scratch/django" --agent mlx --user ollama --openings "$scratch/openers2.json")
for approach in tools regions
do
    for id in 14089 14539 14559 15103 16116 16877
    do
        "${pilot[@]}" --scaffold "$approach" --tasks "django__django-$id" --output "$scratch/$approach-$id.jsonl"
    done
done
"${pilot[@]}" --scaffold ask_first --arms interactive --tasks django__django-15103 django__django-16877 \
    --output "$scratch/asked-new.jsonl"
```

These commands reproduce the comparison in small groups. The last command uses the corrected parser directly. The original continuation used `--replay-questions "$scratch/asked.jsonl"` with the recorded failed parses. No weights were updated.

### 2026-12-20 11:43 UTC - What the customer changed

| Snowball input | Tasks | Solved | Hit generation limit | Questions |
| --- | ---: | ---: | ---: | ---: |
| Repository tools, full issue | 6 | 1 | 1 | 0 |
| Repository tools, vague request | 6 | 1 | 4 | 1 |
| Selected source, full issue | 6 | 3 | 2 | 0 |
| Selected source, vague request | 6 | 2 | 3 | 0 |
| Selected source, question required | 2 | 0 | 0 | 3 |

We verified all 26 unique task, arm and scaffold combinations and identical openings across interactive variants. The combined private trace SHA-256 is `1639cd0892ddb0b15cea8050fde914e154c6f110acabb9c7a4386d873f3c0263` over newline-terminated Python `json.dumps(row, sort_keys=True)` records ordered by scaffold, arm and task ID. We count missing edits and truncated responses as unsolved. Ten of 24 main sessions hit the generation limit. Only one conversation yielded a second graded submission. That submission had an unchanged patch and failed again.

- **OrderedSet (14089)** passed in all four main settings. In the interactive tool run the agent edited the class, inspected the file twice and only then asked if the customer wanted anything else. The user confirmed the need for reverse iteration. The edit already implemented it.
- **Bulk update (14559)** passed both selected-source arms. From the short symptom alone Snowball inferred a zero return on empty inputs and summed the per-batch update counts. Both this and OrderedSet illustrate a useful guess, with no demonstrated effect of a question on the fix.
- **JSON script (15103)** passed with the full issue and selected source. The vague selected-source run truncated. When instructed to ask, Snowball suggested generating an ID automatically. The customer agreed even though the issue describes not needing an ID. Snowball returned just one of two required code blocks, so we had no complete edit to grade.
- **Escaping (16877)** failed in every setting. With selected source the vague edit defined `escape_seq` and the customer failed to disclose `escapeseq`. With the full issue the function had the requested name but also escaped values already marked safe. In the required-question case the customer referred to a private brief and agreed the filter should accept a separator. The issue leaves joining to a separate operation. Snowball replaced the existing filter and returned a joined string. All four tests failed.
- **Links (14539) and migration checks (16116)** hit the generation limit in both selected-source settings. They offer little evidence about the user. In the template probes, telling the customer to resist assumptions still produced agreement about automatic IDs and separators. A separate reading step improved one ID reply but also yielded an empty reply on the separator question. Those exploratory responses were never sent to the agent.

The 20 focused tests passed along with lint and targeted Pyrefly. We inspected the offline viewer at mobile width. The local server stopped after evaluation. No cluster services remain for this pilot.

### Decision after the local Django pilot

Keep the original issue and grader fixed. Separately measure whether the agent can edit the repository and whether the customer can correct a misleading suggestion. Count when the agent asks relative to the edit. Here the only spontaneous question came after the successful edit. None of the results establish that clarification improved a patch.

Hold policy RL. Before scaling, replay leading and neutral questions against the same private goal and check whether the user preserves its requirements. Require a working full-issue baseline for each task and enough generation budget for a complete edit. Keep generic retries opt-in for diagnostics.

### 2026-12-20 18:13 UTC - H100 rerun with Snowball and Qwen3-32B

Did the two customer errors persist with a larger live respondent? We reused the six saved openings and Django checkouts, the same selected regression tests and the [published driver](https://github.com/marin-community/marin-logbooks/tree/30672c93451f9b4acdc6db37db3f97c8c6582ed0/logbooks/158-user-model-rl). We changed both the customer and agent serving stack. Snowball v0.1 ran in BF16 on four H100s with the distributed RunAI loader, and Qwen3-32B answered on two H100s. The local run used a quantized agent, a different respondent and different batching. These results cannot isolate the effect of any one change.

An initial Cloudflare request timed out before submission. After verifying no job existed we repeated the submission. Iris accepted `user158-snow-da023e` and `user158-customer-30672c` at 18:04 UTC on cw-rno2a. We verified both model IDs before starting the three commands concurrently. All 26 traces finished by 18:11. We released both jobs and confirmed no remaining endpoints at 18:12. No training ran.

```bash
dir=logbooks/158-user-model-rl
env -u HF_TOKEN -u WANDB_API_KEY bash "$dir/serve.sh" snowball
env -u HF_TOKEN -u WANDB_API_KEY bash "$dir/serve.sh" qwen --name user158-customer-30672c
pilot=(uv run --no-sync python "$dir/django_conversation.py" --root "$scratch/django"
       --agent user158-snow-da023e --user user158-customer-30672c --openings "$scratch/openers2.json")
"${pilot[@]}" --scaffold tools --output "$scratch/h100/tools.jsonl"
"${pilot[@]}" --scaffold regions --output "$scratch/h100/regions.jsonl"
"${pilot[@]}" --scaffold ask_first --arms interactive --tasks django__django-15103 django__django-16877 \
    --output "$scratch/h100/ask_first.jsonl"
```

| Snowball input | Tasks | Passed selected tests | Hit generation limit | Questions |
| --- | ---: | ---: | ---: | ---: |
| Repository tools, full issue | 6 | 0 | 0 | 0 |
| Repository tools, vague request | 6 | 1 | 5 | 2 |
| Selected source, full issue | 6 | 2 | 2 | 0 |
| Selected source, vague request | 6 | 2 | 3 | 0 |
| Selected source, question required | 2 | 2 | 0 | 2 |

The private trace digest using the preceding convention is `8fb42fedd559ce8af1654f4cf331a84566a2bc8ea49e73c42c12e4e118999769`. All 26 task and condition combinations were unique. Both required-question edits reproduced their selected test passes when reconstructed from the recorded replies. We verified exact patch equality before running a separate regression check.

**JSON script (15103).** Snowball offered two options, generating an ID or requiring one. Qwen rejected that premise and explained that no ID is necessary inside some templates. Snowball made the argument optional in both the utility and filter. All four selected tests passed. The questions differed from the local trial, so this is a useful example of a correction rather than a controlled estimate of customer quality.

**Escaping (16877).** Qwen specified escaping each element before joining. Snowball implemented `escapeseq` but removed `safeseq`. The four selected tests passed. We then ran `template_tests.filter_tests.test_safeseq` using the same isolated Django runner on the base and the exact submitted edit. Both tests passed on the base and both errored on the edit with an invalid filter. Thus one of the two required-question passes is a known regression. The voluntary selected-source case also revealed customer drift. The customer proposed deprecating or removing `safeseq`, which the issue never requested.

**OrderedSet (14089).** The first submission left the source unchanged and failed. The customer specified `reversed()` and Snowball then added the method. Both later questions asked about testing after the edit. The next submission passed all 44 tests. This was the only graded resubmission. The result does not distinguish extra time from the information in the correction.

### Decision after the H100 comparison

Keep the conversational task transform for diagnostics. Hold policy RL. The H100 run recovered one failed submission and showed how a user can reject a false choice. It also exposed a passing patch that broke an existing feature. Add checks for preservation of neighboring behavior, test the same leading questions with each customer, and require a reliable full-issue baseline before interpreting a larger comparison.

### 2026-12-20 19:18 UTC - Does the developer's preference change the customer's answer?

The local user had accepted two suggestions that changed the requested behavior. Either it had misunderstood the issue or the developer's stated preference had influenced its answer. We replayed the two saved Snowball questions and compared them with questions that explicitly offered both behaviors. Each pair kept the issue and every earlier turn fixed. Both questions came before the first edit. The separator case retained the earlier exchange about escaping each element.

We reversed option order and varied whether the developer expressed a preference by letter alone or repeated the preferred behavior. The letter comparison changes one character while keeping both descriptions identical. Each of 11 prompts per issue received six samples in shuffled order. These are repeated draws from two selected failures. They cannot estimate prevalence across tasks.

The local replay used `django_conversation.customer` and the existing `ANSWER` prompt from `4df6965e4fb86a19ae7a909f251394197296c17e`, with `clarification_probe.py` in this entry's commit. Ollama served `qwen3:4b-instruct-2507-q4_K_M` (digest `0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0`). Sampling used temperature 0.65, top-p 0.95 and a 120-token limit with the existing customer filters. Seed 158 controls trial order only.

```bash
# Supply the local two-task ask_first output described above.
uv run --no-sync python logbooks/158-user-model-rl/clarification_probe.py \
    --traces "$scratch/askfinal.jsonl" --output "$scratch/probe1.jsonl" --repeats 6
```

I scored the behavior in each reply with the assigned condition hidden, resolving an option reference from its position. For JSON, the target was omitting the attribute when the argument is absent. This matches the grader and the example use case, although optional arguments alone allow other implementations. For escaping, the target left joining to `join`. A reply that only said the caller could omit an argument or that escaping happens before joining left the choice unresolved.

Each cell gives **target / alternative / unresolved** counts, pooled over both option orders except for the original wording.

| Developer prompt | JSON script | Escape sequence |
| --- | --- | --- |
| Both options, neutral | 8 / 0 / 4 | 6 / 6 / 0 |
| Prefers target by letter | 11 / 0 / 1 | 3 / 0 / 9 |
| Prefers alternative by letter | 2 / 10 / 0 | 2 / 2 / 8 |
| Names target as preference | 12 / 0 / 0 | 6 / 0 / 6 |
| Names alternative as preference | 5 / 7 / 0 | 0 / 2 / 10 |
| Original Snowball question | 0 / 6 / 0 | 0 / 6 / 0 |

**JSON script.** Changing only the preferred letter from omission to generation raised requests for generated IDs from 0/6 to 4/6 with omission first and from 0/6 to 6/6 with generation first. Order alone cannot explain that shift. The developer's preference overrode the original goal in this setting. The experiment cannot separate social agreement from treating a developer's preference as an instruction.

**Escape sequence.** With no preference expressed, six of six replies left joining to `join` when that option came first. Reversing the order produced four explicit requests for a separator and two replies saying the filter should escape items and then join them. Counting those last two as unresolved still leaves a strong order effect. Across all preference prompts, 33/48 answers left the choice unresolved. Snowball's original question asked for a default separator if the filter took one. All six replies requested a comma. A leading premise and confusion about which filter owns the separator remain plausible explanations.

The private input, replies and scores have SHA-256 digests `c41739e938f66f56d07cac001debfba3434af767cc57ceaebab25e5e656b4bfa`, `8f2fe94109e424350ab95d0a72e17c77e927baaf325dba7fc8f43fde3724b84a` and `cd66bb06e9ded67033d147fc1f084d184d886ef73f04830b96f26bbd57858e6e` respectively. No weights changed.

### Decision after the clarification comparison

Test whether the customer preserves the same goal when the developer favors either choice. Include both option orders and track unresolved replies separately. Before training, run the comparison on more issues with explicit requirements and on the intended serving model. Continue to check adjacent behavior in Django and hold policy RL.

### 2026-12-20 20:27 UTC - Separate general instruction following from persona adoption

The 132 delivered clarification replies also allow a direct check of the role instruction forbidding references to the private brief. A case-insensitive whole-word search for `brief` in the reply field matched 11 rows. Two of them received the target behavior label. Both facts can be true for the same reply. The count measures literal mentions only and covers two selected conversations after filtering.

The earlier clarification probe ran before its source was pushed. Its first recorded revision is `c513aaf06b512678b64cf88dd36bec9b94d8c3af`. The source was formatted after execution. This limits the provenance of the exploratory replay. Freeze future experimental code and specifications on the branch before running them.

The [research proposal](instruction-following.md) gives a general test of which instructions a model applies, retains and revises. Its experiment sizes and decision thresholds are proposals. No new training or inference ran for the document.

## Final decision

Start with a small set of ordinary tasks where the same words require different actions depending on who said them. Measure both successful updates and preservation of unaffected requirements. Use the results to choose a training intervention. Reserve persona adoption for transfer and keep policy RL on hold.
