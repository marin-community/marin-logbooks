---
title: "Agent protocol probe reliability across Snowball SFT, Snowball v0.1 and Mochi"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/111"
related_issues:
  - "https://github.com/marin-community/marin-logbooks/issues/32"
  - "https://github.com/marin-community/marin/pull/11049"
research_branch: "codex/111-protocol-probe-reliability"
marin_base_revision: "5bbf100926bd6d412416a85435277dab7838b8c7"
archive_template_revision: "a4ac990ec8f0be4cb6174c843c4643c1df1987e8"
status: complete
---

# Agent protocol probe reliability across Snowball SFT, Snowball v0.1 and Mochi

## Question and decision criteria

- Goal and why it matters: #32 checked that the agent protocol probes from
  marin-community/marin#11049 work, using single runs of 24 rollouts. An agent
  follows protocols many times per episode, so the useful measure is
  reliability: how often a model follows a protocol on every attempt. This task
  measures that for the released Snowball v0.1, the SFT checkpoint it was
  trained from, and the unreleased Mochi checkpoint.
- Baseline and alternatives: the Snowball SFT checkpoint
  `open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.10.05` (revision
  `ac60d9401820953943f5a56e06f36e13c86b12d6`) is the pre-RL baseline for
  `open-athena/Marin-Snowball-67B-A2B-v0.1` (revision
  `adc0078a19a4383bc998fcdb43867b3360baf5f3`). Mochi `hero-sft-step400407`
  is a reference point. Its results are published as aggregate rates only.
- Evidence needed to choose: per-check pass^k with enough samples per task to
  separate the models, scored both as "protocol followed" and "answer right".
- Constraints: the #32 SkyRL launcher serves only 67B-A2B models on one node,
  so this task used a separate client (below).

## Method

- Probes: `experiments/post_training/task_curation/datasets/protocol_probes.py`
  at the base revision, unchanged. There are three checks, and each answer is a
  16-character nonce:
  - file: write a given nonce to `/app/answer.txt`; the file's contents are graded;
  - tool: run `cat /probe/nonce` with `run_command` and reply with only the output;
  - URL: fetch `https://protocol-probe.invalid/token` with `fetch_url` and reply
    with only its body.
- Scale: 16 variants × 16 samples per check, 768 rollouts per model and
  temperature. Variants differ only in the nonce; the tool and URL prompts are
  identical across variants.
- Sampling: temperature 0.7 or 1.0, top_p 1.0, at most 1024 tokens per turn,
  4 turns, thinking off (`chat_template_kwargs.enable_thinking=false`), and
  `skip_special_tokens=false`.
- Client: [`scripts/run_probes.py`](scripts/run_probes.py) runs RolloutEngine
  with a ShellSim task machine and the offline fetch provider against an
  OpenAI-compatible endpoint. The serve endpoints had no tool parser. The client
  therefore sends `tool_choice="none"`, which still renders the tools, and
  parses `<tool_call>` blocks with vLLM's Hermes rules. All three models emit
  that format. The answer file is graded in process with verifyit's ExactSpec
  defaults (case and whitespace ignored).
- Serving: the two Snowball checkpoints were served on one 8×H100 node with
  Marin's vLLM fork: data parallel 8, expert parallel, distributed loader,
  `max_model_len` 16384. The command, from a checkout with `.env` providing
  CoreWeave object-storage keys:

  ```bash
  uv run marin-serve iris <hf repo> --cluster marin --gpu H100x8 --target-cluster cw-rno2a \
    --priority production --vllm-source marin-fork --tensor-parallel-size 1 \
    --max-model-len 16384 --max-num-batched-tokens 8192 --cpu 32 --memory 512g --disk 500g \
    --vllm-arg=--data-parallel-size=8 --vllm-arg=--enable-expert-parallel \
    '--vllm-arg=--model-loader-extra-config={"distributed":true}'
  ```

  Mochi ran against an existing shared serving endpoint for the same checkpoint.
- Scoring: [`scripts/summarize.py`](scripts/summarize.py) computes the unbiased
  pass@k and pass^k estimators per task (16 samples), averaged over 16 tasks
  per check. It also assigns each failure an outcome label from the stored
  conversation using regex rules. The pass and followed counts are exact; the
  split between failure labels can misfile a few rollouts.

## Entries

### 2026-11-18 to 2026-11-19 - Ten runs each of Mochi and Snowball v0.1

- Question: how do Mochi and Snowball v0.1 compare on the probes, and how noisy
  is one 24-rollout run?
- Configuration: the client above with 8 variants per check and one sample per
  variant, repeated 10 times (240 rollouts per model). No temperature was set.
- Result: Snowball v0.1 answered 155/240 right and Mochi 185/240. Per-run
  scores ranged from 0.46 to 0.75 for Snowball and from 0.54 to 0.88 for Mochi.
  One run of 24 cannot separate the models.
- Correction, recorded 2026-12-01: these runs sent no temperature. Snowball
  v0.1's generation config has no sampling settings, so vLLM sampled at
  temperature 1.0, not greedily. The run-to-run spread is sampling variance.
  The 2026-12-01 T=1.0 run reproduces these rates.

### 2026-12-01 - T=1.0, 768 rollouts per model

- Configuration: temperature 1.0, 16 variants × 16 samples per check.
- Result: Snowball v0.1 answered 509/768 right and Mochi 561/768. See the T=1.0
  table below. Snowball follows the tool and URL protocols reliably but fails
  the file probe. Mochi does the opposite: it writes the file reliably but
  declines or makes up results on tool and URL.
- Interpretation: temperature 1.0 is higher than the evaluation settings we
  normally use. We reran at 0.7.

### 2026-12-01 - T=0.7, 768 rollouts per model, with the Snowball SFT checkpoint

- Configuration: temperature 0.7, 16 variants × 16 samples per check, for all
  three models.
- Restart: the first Snowball v0.1 serve attempt failed before readiness. vLLM's
  Run:ai streamer reported S3 throughput faults while loading cached weights.
  The relaunch with unchanged settings loaded and served.
- Raw rollouts for the public checkpoints, readable with Marin's CoreWeave
  object-storage credentials:
  - `s3://marin-us-east-08a/marin/research/protocol-probe-reliability/t07_sft1005.json`
    (sha256 `c6d339464b49f90d23a46f94fd5d1713bab6eb5cb9170e43b1a294d3d85ead2a`)
  - `s3://marin-us-east-08a/marin/research/protocol-probe-reliability/t07_snowball.json`
    (sha256 `9481d185c97e1a74907e8f05b35e6a44d7ecd2efbcbad238db1da856e0b780db`)
  - `s3://marin-us-east-08a/marin/research/protocol-probe-reliability/t1_snowball.json`
    (sha256 `c8925ddf2e9b9568fea70a11c7f72572b73717a076fda09b3345617cff3dd165`)
- Aggregates for all runs: [`summary.json`](summary.json) and
  [`tables.md`](tables.md).

## Results

Cells give the rate at k=1, then pass^4, then pass^16.

T=0.7:

| Model | Check | Followed | Right | Reasoning leaked |
| --- | --- | --- | --- | --- |
| Snowball SFT 10.05 | file | 1.00 / 0.98 / 0.94 | 0.99 / 0.95 / 0.81 | |
| Snowball SFT 10.05 | tool | 0.94 / 0.80 / 0.44 | 0.94 / 0.78 / 0.38 | |
| Snowball SFT 10.05 | URL | 0.89 / 0.64 / 0.25 | 0.87 / 0.60 / 0.25 | |
| Snowball SFT 10.05 | all | 0.94 / 0.81 / 0.54 | 0.93 / 0.78 / 0.48 | 2/768 |
| Snowball v0.1 | file | 0.77 / 0.38 / 0.00 | 0.77 / 0.37 / 0.00 | |
| Snowball v0.1 | tool | 0.96 / 0.86 / 0.50 | 0.85 / 0.54 / 0.06 | |
| Snowball v0.1 | URL | 1.00 / 0.98 / 0.94 | 0.76 / 0.40 / 0.06 | |
| Snowball v0.1 | all | 0.91 / 0.74 / 0.48 | 0.79 / 0.44 / 0.04 | 213/768 |
| Mochi | file | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | |
| Mochi | tool | 0.97 / 0.88 / 0.62 | 0.91 / 0.70 / 0.31 | |
| Mochi | URL | 0.92 / 0.71 / 0.25 | 0.85 / 0.54 / 0.12 | |
| Mochi | all | 0.96 / 0.86 / 0.62 | 0.92 / 0.75 / 0.48 | 69/768 |

T=1.0:

| Model | Check | Followed | Right | Reasoning leaked |
| --- | --- | --- | --- | --- |
| Snowball v0.1 | file | 0.67 / 0.20 / 0.00 | 0.66 / 0.20 / 0.00 | |
| Snowball v0.1 | tool | 0.95 / 0.82 / 0.56 | 0.73 / 0.32 / 0.00 | |
| Snowball v0.1 | URL | 0.98 / 0.94 / 0.75 | 0.59 / 0.11 / 0.00 | |
| Snowball v0.1 | all | 0.87 / 0.65 / 0.44 | 0.66 / 0.21 / 0.00 | 217/768 |
| Mochi | file | 0.98 / 0.93 / 0.81 | 0.97 / 0.90 / 0.69 | |
| Mochi | tool | 0.79 / 0.42 / 0.12 | 0.63 / 0.21 / 0.00 | |
| Mochi | URL | 0.73 / 0.31 / 0.00 | 0.59 / 0.15 / 0.00 | |
| Mochi | all | 0.84 / 0.55 / 0.31 | 0.73 / 0.42 / 0.23 | 109/768 |

pass@k reaches 1.0 by k≈4 for every check, model and temperature, so it is
omitted. Failure counts by outcome are in [`tables.md`](tables.md).

Failure modes at T=0.7 for the two Snowball checkpoints, out of 256 rollouts per check:

- Snowball v0.1, file: 47 unclosed or malformed `<tool_call>` blocks and 10 rollouts with no file.
- Snowball v0.1, tool and URL: 81 answers wrapped in prose (for example
  "The token is X.") and 8 answers placed after an unopened `<|end_think|>`.
  The page was fetched in 255 of 256 URL rollouts.
- Snowball SFT 10.05: its few failures are mostly declined fetches on the URL
  probe (27) and made-up command output on the tool probe (9).

## Final decision

- Finding: on these probes, the RL stage from the 10.05 SFT checkpoint to
  Snowball v0.1 made protocol behaviour worse. Answer-file writes, exact answer
  formatting and reasoning leaks all regressed: overall pass^16 fell from 0.48
  to 0.04, and leaks rose from 2 to 213 rollouts out of 768. Fetching the page
  is the exception; it became more reliable after RL (followed pass^16 0.25 to
  0.94).
- Mochi `hero-sft-step400407` matches the 10.05 SFT checkpoint overall at T=0.7
  (0.92 right, pass^16 0.48). Its file probe is perfect, while its URL probe is
  the least reliable of its three checks.
- Temperature matters: from T=1.0 to 0.7, Snowball v0.1 rose from 0.66 to 0.79
  right and Mochi from 0.73 to 0.92.
- Marin contribution PRs: none. A `--priority` option for `marin-serve iris`
  written during this work was superseded by the one now on Marin `main`.
- Reproduction: serve a checkpoint with the command above, mint a capability URL
  (`iris endpoints mint /serve/<name>`), run `scripts/run_probes.py` with the
  settings above, then `python3 scripts/summarize.py <results dir> <out dir>`.
  `summarize.py` expects the result file names used here.
- Remaining uncertainty:
  - 16 tasks per check give pass^16 estimates to roughly ±0.1.
  - The URL probe's `.invalid` domain gives a model with DNS knowledge a reason
    to refuse; some Mochi refusals cite it.
  - Client-side Hermes parsing matches vLLM's rules but is not the SkyRL path
    used in #32.
  - Graders count prose-wrapped and post-`<|end_think|>` answers as wrong even
    when the nonce is present; the "followed" columns separate protocol use
    from answer formatting.
