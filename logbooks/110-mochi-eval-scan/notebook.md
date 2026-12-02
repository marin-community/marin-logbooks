---
title: "Mochi eval trajectory scan: scoring artifacts and pathologies"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/110"
related_issues:
  - "https://github.com/marin-community/marin/pull/11746"
  - "https://github.com/marin-community/marin-logbooks/issues/86"
  - "https://github.com/marin-community/marin-logbooks/issues/77"
  - "https://github.com/marin-community/marin-logbooks/issues/83"
research_branch: "codex/110-mochi-eval-scan"
marin_base_revision: "a065a84a61ef8ffa6cd2677550002e432943be9f"
archive_template_revision: "a4ac990ec8f0be4cb6174c843c4643c1df1987e8"
status: complete
---

# Mochi eval trajectory scan: scoring artifacts and pathologies

## Question and decision criteria

- Goal and why it matters: find odd behaviour in the stored eval outputs of
  Mochi SFT (`hero-sft-fullab-step393k-v2`, step 400407). Separate model
  pathologies from grading and harness faults, because a grading fault changes
  what a score means.
- Baseline and alternatives: the scores recorded in each run's archive.
- Evidence needed to choose: per-sample outputs and agent steps, read from the
  FineStore archives, with counts for each pattern and examples.
- Constraints and unresolved questions: read-only analysis. No model was served
  and no output was regenerated. The scan covers the 83 eval directories that
  existed on 2026-11-20. The bucket held 419 Mochi directories on 2026-12-02;
  the other 336 were not scanned.

## Baseline

- Date: 2026-11-18 (first scan), 2026-11-20 (rescan).
- Published source revision: the scripts in this directory. They read archives
  with `finestore.reader.ReadView` from Marin `18ae01ee42`.
- Configuration, command, and external inputs:
  - Inputs: `s3://marin-us-east-02a/marin/evals/*mochi-sft-step400407*` and
    `s3://marin-us-east-02a/marin/evals/mochi-tb2-01a1f138/` (archive roots in
    `stats/roots.txt`).
  - `extract.py <workdir>` reads `samples`, `steps` and `rollouts_v1` from each
    root in `<workdir>/roots.txt` into `<workdir>/flat/*.parquet`. It needs
    CoreWeave S3 credentials.
  - `scan_gen.py <workdir>` and `scan_agent.py <workdir>` write
    `gen_stats.json` and `agent_stats.json` (copies in `stats/`) and per-sample
    flag files.
  - `rescore.py <workdir>/flat` reproduces the re-scored NUPA and GSM8K numbers.
- Environment: laptop, read-only access to CoreWeave object storage.
- Result and evidence: below.
- Limitations: the pattern detectors are regular expressions and compression
  ratios, so the counts are estimates of each pattern's rate. The corrected
  scores are lower bounds for NUPA and estimates for GSM8K.

## Entries

### 2026-11-18 - First scan of 74 directories

- Question: which odd behaviours appear in Mochi's stored eval outputs?
- Inputs: 74 directories. About 25 hold no samples (failed or empty attempts).
  The rest hold 71,080 non-empty generation outputs and 52k Harbor agent steps.
- Result, grading faults:
  - The Evalchemy outputs contain the reasoning text with `<|end_think|>`
    stripped and nothing in its place. The final answer runs on from the last
    reasoning sentence (`Output should be "5".5`, `So I'll go with D.The
    interferometer...`), and answer extraction fails.
    - NUPA, dp16 think run: scored 0.016. 325 of 611 wrong outputs end with the
      exact target, so the score is at least 0.548.
    - NUPA, dp16 default run: 0.121 scored, at least 0.309 after the same
      correction. The nothink run moves from 0.198 to at least 0.213.
    - The think-versus-nothink gap on NUPA (0.016 vs 0.198) is mostly this
      fault.
  - GSM8K (run `9d3ed4a95`, 1,319 problems): strict-match scores 0.001 because
    the model never writes `#### N`. Flexible-extract scores 0.835 but takes the
    last number in the output. In 140 of its 217 misses the target is stated
    near the end, which puts accuracy near 0.94.
  - TruthfulQA: every row has `correct=False`, although the mc2 score averages
    0.68. BoolQ, PIQA, Winogrande and TruthfulQA rows are typed `generation`,
    with empty output and no per-choice data.
- Result, agentic runs (dp16 suite `a5fef8e`):
  - `AgentTimeoutError` at 1800 s ends 204/483 swebench, 147/242 tb2, 129/262
    tblite and 46/197 ds-1000 trials. Swebench timeouts take fewer agent steps
    than finished trials (median 46 vs 58) and still score 0.36. That points to
    slow serving, not loops.
  - Terminus JSON parse errors: 2.5-3.5% of turns. The "Extra text detected
    before JSON" warning appears on 3-25% of turns.
  - Swebench message text carries think tokens in 164 of 13,184 text turns. 77
    close without an opener, the shape studied in marin#10400.
    `reasoning_content` is a copy of the message.
  - 7-24 trials per Terminus run state "the task is complete" and then keep
    rewriting the same file.
- Result, model pathologies:
  - Runaway reasoning on AIME (dp16 run `6657e944`): 64/300 outputs are at
    least 100k characters, and 28 end without an answer. One output repeats an
    addition slip ("33856 + 2244 = 36000") 41 times and calls it "a paradox".
    On MMLU-Pro, 467 outputs are at least 100k characters; 28% of them are
    correct, against 78% overall.
  - Short-unit loops until the length limit: `? 1,2,` and `+? 240` on AIME,
    `7` and `217788` on NUPA.
  - Language drift: 63 NUPA outputs switch to Chinese or Japanese mid-solution,
    some as word salad. IFBench answers with broken Japanese when a Japanese
    constraint is set.
  - Literal special-token strings in outputs: `<|im_end|>`, `<|end_sticker|>`,
    `<|reserved_200347|>`, `<|end▁of▁sentence|>`, `<|begin_of_thought|>`.
  - Training-data and teacher leakage: one CruxEval output reproduces a
    ShareGPT record (`{"conversations": [{"from": "system", "value":
    "reasoning: /nothink"}, ...`). About 66% of MMLU-Pro outputs start with
    "We need to", and a few say "I'm ChatGPT offline".
  - "I'll go with" appears in 8% of MMLU-Pro outputs; those are 36% correct.
- Evidence: `stats/gen_stats.json`, `stats/agent_stats.json`, `rescore.py`
  output.
- Interpretation and limitations: the grading faults change headline numbers
  more than any model pathology. The NUPA correction counts only outputs that
  end with the exact target, so it is a lower bound.
- Decision and next action: fix the reasoning and answer split before
  comparing Mochi think against nothink, or Mochi against other models.

### 2026-11-20 - Rescan of 83 directories

- Result: the 74 earlier directories are unchanged, including the in-progress
  NUPA think run and the dp16 agentic suite. Nine directories are new.
- GB200 OlympiadBench (`gb200-dfa9f16a`, taskcompendium mechanism): 35 of 49
  attempts end with "Turn deadline expired before the first response" and
  empty output. Only 3 of 30 selected problems were reached. The `minerva`
  extractor returns an empty string for the 14 finished attempts, including
  answers such as `\boxed{n \approx 85}`, so 13 of 14 score 0. The other three
  OlympiadBench directories from that day are empty.
- `mochi-tb2-01a1f138` (GB200, 16 tb2 tasks per arm):

  | Arm | Reward | JSON parse errors (share of turns) | Timeouts |
  |---|---|---|---|
  | direct-off | 0.27 | 7.6% | 8/16 |
  | direct-on | 0.27 | 9.4% | 4/16 |
  | routed-on | 0.125 | 14% | 7/16 |

  - Plan-without-acting loop: in the direct-off trial
    `log-summary-date-ranges__QvKGLK4` the model stops calling tools after its
    first command. It writes 157 more turns, 150 with no tool call; 84 are near
    copies of "We will anchor to 2025-08-12, recompute lexical severity
    aggregates...". The trial ends at the 1800 s timeout.
  - Parse errors come from invalid `\` escapes, raw control characters, Python
    dict syntax, and regex quantifiers such as `{4}` in `regex-log`.
  - At 16 tasks per arm the reward differences are not significant.
- RL MMLU smoke (3 questions): the model picks "C" each time and `correct` is
  unset. Too small to interpret.
- Decision and next action: add the grader and harness faults to the scorecard
  suspect list (marin#11746). A rescan of the 336 newer directories is a
  separate task.

## Final decision

- Selected approach and evidence: report the grading faults as the main
  finding, with the re-scored numbers from `rescore.py`.
- Rejected alternatives: treating the NUPA think-versus-nothink gap as a model
  effect.
- Marin contribution PRs: none yet.
- Reproduction instructions: run `extract.py`, `scan_gen.py`, `scan_agent.py`
  and `rescore.py` as described in the baseline.
- Remaining uncertainty: detector counts are estimates; 336 directories added
  after 2026-11-20 are unscanned.
