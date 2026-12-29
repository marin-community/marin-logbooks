---
title: "Can new teacher traces replace looping science_v2/vendor rows?"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/212"
related_issues:
  - "https://github.com/marin-community/marin/issues/13821"
  - "https://github.com/marin-community/marin/issues/13158"
  - "https://github.com/marin-community/marin/issues/12846"
research_branch: "codex/212-science-v2-reroll"
marin_base_revision: "581e80593f8b5d3efad8caad4e8e6e0ca971da71"
archive_template_revision: "23ecd7f3cd45df92a30a56446cfbdc0d654d3467"
status: complete
---

# Can new teacher traces replace looping science_v2/vendor rows?

**No, not with this setup.** In 66 of the 74 pairs we read, the new reasoning trace still loops heavily. A reader would train on 7.

This notebook was written on 2026-12-29, after the pilot ended. The pilot ran on 2026-12-23 and 2026-12-24 and was tracked in [marin#13821](https://github.com/marin-community/marin/issues/13821). Its scripts were not published before the run, so no commit marks the exact source used. The scripts here are cleaned copies. [Reproduction](#reproduction) lists what was checked and what was not.

## Question and decision criteria

- **Goal:** `nemotron_sft_v3/science_v2/vendor` is a set of science questions with worked solutions in Marin's SFT data. Many rows have long reasoning that keeps rechecking settled steps, which we call looping. We want science training data without the looping.
- **Baseline and alternatives:** keep the rows as they are, drop them, or replace them. In [marin#13158](https://github.com/marin-community/marin/issues/13158), runs without the leaf scored 9.1 ± 3.4 points lower on science evals (single runs). This pilot tested replacement: ask other models the same questions and use their traces.
- **Evidence needed to choose:** new traces that do not loop, reach correct answers and that a reader would train on. We did not set a numeric pass mark before the run.
- **Constraints:** use teacher servers that were already running, start no GPU job, and send at most four requests at a time to each teacher.

## Baseline

- **Date:** 2026-12-23
- **Source data:** [nvidia/Nemotron-SFT-Science-v2](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Science-v2) (CC BY-SA 4.0), as rendered in Marin's SFT mix. The leaf has 70,218 rows. An earlier audit drew 600 of them at random (Python `random.Random("science-v2-vendor-20261203").sample`).
- **Result:** all 74 originals that were later read were labelled as looping heavily. The median original among the 92 counted looping questions has 36,736 tokens.
- **Limitations:** these rows were chosen because they loop. They do not show how common looping is in the leaf.

## Entries

### 2026-12-23 22:05 UTC - Choose the questions

- **Reason:** a hard test set shows quickly whether new traces fix the problem. Controls show whether a teacher adds looping where there was none.
- **Command:** [`scripts/select_prompts.py`](scripts/select_prompts.py).
- **Method:** a recheck screen ([`scripts/recheck_screen.py`](scripts/recheck_screen.py)) counts phrases such as "wait" and "let me recheck". We took 30 rows that the screen flagged and a blind reader had labelled as heavy loops, then 70 unread rows with at least 25 rechecks. The 20 controls had passed the screen, and the blind reader had found no looping in them.
- **Result:** 120 questions, numbered 0 to 119. SHA-256 of the prompt file: `26e94420f9f22c8f2838386933bd4130fe5588dafb0697a8ae8913fba6ebdd0f`.
- **Limitation:** this is a deliberately hard set, not a random sample of the leaf.

### 2026-12-23 22:12 UTC - Request new traces

- **Command:** [`scripts/reroll.py`](scripts/reroll.py), run as one CPU-only job against vLLM servers that were already running.
- **Teachers:** DeepSeek-V4.1-Flash, Muse-Spark-816B (NVFP4 weights) and a pruned Kimi-K3.1 with half its experts removed. Muse took the place of GLM-5.3, whose server was full. We did not record exact weight revisions.
- **Settings:** the question as the only message, no system message, server default sampling, and at most 65,536 output tokens.
- **Pairing:** each looping question had one main teacher, set in advance by `pair_id % 3`. Readers compared the original with that teacher's trace only.
- **Result:** we have DeepSeek and Muse responses for all 112 questions that we count. Kimi responded to 12 looping questions and no controls, because its servers were stopped during the run. That left 18 of its assigned pairs without a new trace.

### 2026-12-23 to 2026-12-24 - Read the pairs

- **Method:** two GPT-based AI agents read 41 pairs each, following [`scripts/RUBRIC.md`](scripts/RUBRIC.md). They shared 8 pairs, so 74 different pairs were read. Long reasoning was read in sections. A script checked that every passage they quoted matched the trace.
- **Excluded pairs:** 8 looping questions were left out of every count, because a model provider's safeguard stopped a reader on them. The scripts skip those pair numbers. With the 18 missing Kimi pairs, that accounts for all 100 looping questions.
- **Third reader:** a third agent was asked to check 11 pairs and finished 3 before its provider blocked the requests. Those labels settled no disagreement and are not counted.

A pair counts in this table if at least one of its two readers gave that label.

| Teacher | Pairs read | Still loops heavily | A reader would train on it | ...and no "oververbosity" text | New answer wrong or likely wrong | Original answer wrong or likely wrong |
|---|---:|---:|---:|---:|---:|---:|
| DeepSeek-V4.1-Flash | 32 | 27 | 6 | 2 | 2 | 6 |
| Muse-Spark-816B | 30 | 27 | 1 | 1 | 11 | 3 |
| Kimi-K3.1 (pruned) | 12 | 12 | 0 | 0 | 6 | 2 |
| **Total** | **74** | **66** | **7** | **3** | **19** | **11** |

- **Shorter did not mean clean.** 61 of the 74 new traces are shorter than the original, but 53 of those still loop heavily.
- **New mistakes appeared.** In 18 pairs, a reader judged the new answer wrong or likely wrong but not the original.
- **Limitations:** there is no answer key, so correctness is the readers' judgement. Most pairs had one reader. Only 2 of the 7 usable labels (pairs 15 and 65) have a second reader behind them.

### 2026-12-24 - Check whether an automatic filter could rescue the approach

- **Reason:** if a script could find the clean traces, we could generate many and keep only the good ones.
- **Command:** [`scripts/collect.py`](scripts/collect.py), then [`scripts/summarize.py`](scripts/summarize.py). All counts are in [`results/summary.json`](results/summary.json).
- **Coverage:** every new trace that finished, not only the pairs that were read. The 8 excluded pairs are left out. [`scripts/loopdetect.py`](scripts/loopdetect.py) finds near-exact repeats and also reports traces that hit the token cap.

| Questions | Traces | Rows | Median tokens | Recheck screen fires | `loopdetect.py` fires | Hit the token cap | Empty final | Mentions "oververbosity" |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Looping | Original | 92 | 36,736 | 92 | 0 | 0 | 0 | 0 |
| Looping | DeepSeek-V4.1-Flash | 92 | 25,964 | 91 | 1 | 1 | 0 | 85 |
| Looping | Muse-Spark-816B | 92 | 15,692 | 77 | 2 | 2 | 2 | 0 |
| Looping | Kimi-K3.1 (pruned) | 12 | 12,114 | 4 | 6 | 3 | 3 | 0 |
| Control | Original | 20 | 912 | 0 | 0 | 0 | 0 | 0 |
| Control | DeepSeek-V4.1-Flash | 20 | 3,025 | 10 | 0 | 0 | 0 | 14 |
| Control | Muse-Spark-816B | 20 | 2,584 | 1 | 0 | 0 | 0 | 0 |

- **Neither script works as the filter.** The recheck screen passed 13 new traces that a reader marked as looping heavily (8 Kimi, 5 Muse). `loopdetect.py` fired on none of the 92 originals.
- **DeepSeek added rechecking to clean questions.** The screen fires on 10 of its 20 control traces and on none of the originals.
- **DeepSeek's reasoning mentions a setting we never sent.** Its traces refer to a "Desired oververbosity" setting. The cause is unknown. Four of the 7 usable traces contain that text, which leaves 3 of 74.

### 2026-12-26 - Publish and close

- **Result:** the [report](https://gist.github.com/karansag/9a7757e62fcc30b1925a22ac95971949) has seven side-by-side examples, the labels for all 74 pairs and the full text of the example traces. The [results comment](https://github.com/marin-community/marin/issues/13821#issuecomment-8097326869) summarizes it.
- **Decision:** close marin#13821 as a negative result.

## Final decision

- **Selected approach:** keep `science_v2/vendor` unchanged until something better is tested. This pilot does not measure how the leaf affects training. That choice rests on the single runs in marin#13158.
- **Rejected:** generating more traces from these three teachers at default settings. Too few are usable, and we have no automatic filter that finds them.
- **Marin contribution PRs:** none.
- **Remaining uncertainty:** lower reasoning effort, other sampling settings, GLM-5.3 and Hy4 were not tested. The pruned Kimi says little about the full Kimi-K3.1. If someone tries again, start with the same questions at a lower reasoning effort and read them with the same rubric.

### Reproduction

The commands below need the 600-row sample, the earlier blind labels and the Marin tokenizer (SHA-256 `6a61ca2105a54e9984169b409581f31cc50330d1b47104af13c221b05e462e45`). The source dataset is public, but the sample, the labels and the full set of traces are not published here.

```bash
cd logbooks/212-science-v2-reroll/scripts
python select_prompts.py sample.jsonl.gz labels.jsonl work
python reroll.py work/prompts.jsonl work/responses deepseek=URL kimi=URL muse=URL
python collect.py work/originals.jsonl work/responses tokenizer.json work/pairs.jsonl
python summarize.py work/pairs.jsonl reader-a.jsonl reader-b.jsonl > summary.json
```

Checked on 2026-12-29 with the cleaned scripts:

- `select_prompts.py` gives a prompt file identical to the one used in the pilot.
- `collect.py` and `summarize.py`, run on the saved traces and reader labels, reproduce every count in both tables.
- `reroll.py` was tested only against a local stand-in server. The original looked up servers by name, looked for them again on each retry and wrote to object storage. This copy takes URLs and writes local files. New requests would give different traces, because sampling is random.
