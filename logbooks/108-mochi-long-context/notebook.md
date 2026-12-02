---
title: "Mochi long-context diagnosis and evidence-selection SFT"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/108"
related_issues:
  - "https://github.com/marin-community/marin/issues/12156"
research_branch: "codex/108-mochi-long-context"
marin_base_revision: "4a242312c09dbe5806eaef02c98383075e09db08"
archive_template_revision: "a4ac990ec8f0be4cb6174c843c4643c1df1987e8"
status: complete
---

# Mochi long-context diagnosis and evidence-selection SFT

## Question and decision criteria

Is Mochi's low MRCR score attributable to grading, unrelated turns, or choosing the wrong candidate reply? Test whether supervision on short repeated-turn conversations transfers to held-out long conversations. Compare the same source IDs, prompts, and decoding settings before and after SFT. Report mean MRCR similarity and exact wrong-turn copies by candidate count and context length. Check LongBench v2 and GraphWalks before increasing the training budget.

## December 2 · Replay the November scorecard

Every one of the 37,786 recorded grades across 42 MRCR runs reproduced with the pinned OpenAI dataset revision `f4c69fae7cf81f7ca26b9fee34b392a50f6b8a1d` and final-answer scoring. The 32k and 65k presets used caps 64 tokens below their nominal bin thresholds. Each preset excluded its longest nominal bin as a whole. Admission by rendered token count with a 4,096-token reply and 64-token reserve raises eligibility from 602 to 799 at 32k and 901 to 1,138 at 65k on the 1,196 shared archived Mochi/Qwen inputs. The checked-in coverage and final-answer patch records a new protocol version.

## December 2 · Probe Mochi RL .744

Use the sealed shape1 Mochi RL .744 policy at step 50. Manifest SHA-256 is `711cd043337cf3c2cfbeb825073610d9d5594e1dfc8aadfce1ec9497aa81e411`. Hash-sort source IDs and select 20 per cell in the nominal 32,768 and 65,536 bins with 2, 4, and 8 candidate turns. Confirm the matched ordinal against the gold reply.

All three candidate conditions use greedy decoding with the pinned Mochi tokenizer at `3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09`, a 73,728-token serving window, and a 4,096-token reply cap. The longest rendered original prompt was 66,919 tokens.

| Conversation | Mean MRCR score | Exact correct copies | Exact wrong-turn copies |
| --- | ---: | ---: | ---: |
| Original | 43.9 | 33/120 | 37/120 |
| Candidate turns only | 47.5 | 45/120 | 50/120 |
| Explicit target copy | 99.9 | 96/120 | 0/120 |

Candidate-only prompts gained 3.7 points (paired 95% bootstrap interval −5.2 to +12.5). Explicit target copy gained a further 52.4 points (+44.9 to +59.8). Every reply began with the correct nonce, and all 360 scores reproduced from saved final answers. Removing unrelated turns changes both the token distance and the surrounding evidence. The copy control changes the query and makes the target the last reply.

The matched historical full-prompt scores were Mochi SFT step 400407 at 29.6 and Qwen 3.8 27B at 86.3. The historical runs used their original decoding settings. The current RL checkpoint also has a different SFT lineage. The inference driver is under `experiments/evaluation/campaigns/mrcr_evidence_probe`. Raw replies and the frozen cohort are recorded in Marin's internal experiment store.

## December 2 · Train on short repeated-turn conversations

Use the same .744 weights. The native RL checkpoint was pruned and the sealed Hugging Face export remains available. The offline SkyRL trajectory runner supplies fixed labeled completions to the SFT loss. Each example has duplicate copies of the positive target because the offline adapter emits two branches. Every history token is masked. The generated pool has 12,288 unique conversations with 2, 4, or 8 competing replies and balanced target ordinals. The maximum length is 905 tokens. The training pool is generated independently of all benchmarks.

The first run requested 64 optimizer updates and two GB200 racks (32 four-GPU hosts) at batch priority. It uses 128 prompt groups per update, 1e-5 Muon learning rate, and a final checkpoint and export. The vendor launcher accepted the trainer-only preflight after permitting zero inference engines for static supervision. Recipe unit tests and lint passed. The trainer loaded all 12,288 rows, then exited before its first update when Hydra supplied a default GSM8K validation path. The retry recipe explicitly clears the validation list because preservation evals run against the exported checkpoint.

The probe and first SFT run were submitted from Iris workspace snapshots based on the Marin revision in the header, before the public archive was requested. The archived CLI takes the sealed model URI explicitly. The initial run used the same URI as a constant. Set `MOCHI_744_EXPORT` in the local shell to the sealed export verified against the manifest above.

```bash
uv run python -m experiments.post_training.mochi_selection_sft \
  --version 2026.12.02 --model-uri "$MOCHI_744_EXPORT" --racks 2 --updates 64
```

Append `--run` to submit the inspected graph with a fresh artifact version.

## December 2 · Matched transfer test

The retry completed all 64 optimizer updates on two GB200 racks and exported the final policy. Both checkpoints used the same frozen items, rendered prompt lengths, and decode settings. MRCR used the 120-item probe above. The preservation cohorts used 60 LongBench v2 items balanced by length and difficulty and 40 GraphWalks items split evenly between breadth-first search and parent queries. LongBench v2 used middle truncation and a 4,096-token reply cap. GraphWalks used thinking and an 8,192-token cap. The preservation runner is recorded at [evaluation revision `efdfa534f4`](https://github.com/marin-community/marin-logbooks/tree/efdfa534f4331b427741ef5a4837021cbe16e2d5/experiments/evaluation/campaigns/mrcr_evidence_probe).

| Matched evaluation | Items | Baseline | After SFT | Change in points | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full MRCR | 120 | 43.9 | 38.0 | −5.9 | −10.6 to −1.5 |
| Candidate turns only | 120 | 47.5 | 57.2 | +9.7 | +4.6 to +15.2 |
| Explicit target copy | 120 | 99.9 | 100.0 | +0.1 | 0.0 to +0.2 |
| LongBench v2 accuracy | 60 | 46.7 | 58.3 | +11.7 | +1.7 to +21.7 |
| GraphWalks mean F1 | 40 | 40.0 | 43.4 | +3.4 | −0.8 to +9.8 |

Scores are on a 0–100 scale. The intervals bootstrap matched items within the original sampling strata. All 920 grades across both checkpoints reproduced from the saved responses, as did the MRCR wrong-turn flags.

Full MRCR fell from 45.2 to 40.5 in the nominal 32k bin and from 42.5 to 35.5 in the 65k bin. Exact wrong-turn copies rose from 37 to 45 on full conversations and fell from 50 to 42 with only candidate turns present. Neither checkpoint hit the output cap on the full MRCR prompts.

LongBench v2 cap hits fell from 11 to 1. All seven net additional correct answers came from the 11 items that hit the cap in either run. Among the other 49 items, the number correct stayed the same. The GraphWalks mean F1 interval includes zero.

This recipe fails the full-context transfer gate. The candidate-only gain would have selected the checkpoint with worse full-context retrieval. Removing unrelated turns also shortens token distances, so this comparison leaves both factors in play. A length-matched comparison that changes the intervening turns would help distinguish them.

## Recency among exact wrong-turn copies

The latest matching assistant reply was the most common exact wrong copy in both the full and candidate-only prompts. Candidate-only kept the opening instruction, the matching request-and-reply pairs in their original order, and the final ordinal query. Removing the unrelated exchanges shortened the 120 prompts from 16,687–66,919 tokens to 2,102–7,366 tokens.

The table covers the 80 items with four or eight matching replies. A two-candidate item has only one possible exact wrong copy, so it supplies no choice among wrong replies. Each row classifies the model's exact wrong copies by the copied reply's position among the matching candidates. The uniform comparison assigns equal probability to each non-target candidate on those same errors, accounting for whether the first or last candidate was eligible and how many alternatives were available.

| Checkpoint and prompt | Exact wrong copies | First | Middle | Most recent | Expected most recent under uniform choice |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline, full | 30 | 2 | 7 | 21 | 6.3 |
| Baseline, candidate-only | 35 | 0 | 19 | 16 | 7.0 |
| After SFT, full | 36 | 1 | 13 | 22 | 7.9 |
| After SFT, candidate-only | 30 | 0 | 16 | 14 | 5.3 |

The recency preference persists after unrelated filler is removed. These counts describe errors that exactly copied one of the candidate replies. The original and candidate-only comparison changes the intervening text and the token distance together. To test distance separately, move the same intervening material from before the candidate block to after it, keeping total length, the candidates, and the final question fixed.

[Reproduce the counts](analyze_recency.py) with the frozen cohort and saved baseline and post-SFT replies. The script checks the recorded exact wrong-turn flags and emits aggregate counts. The raw histories and replies are available in Marin's internal experiment store.

```bash
python3 logbooks/108-mochi-long-context/analyze_recency.py \
  "$MRCR_COHORT" "$BASELINE_RESPONSES" "$SFT_RESPONSES"
```

## Naturally occurring questions about earlier evidence

Two examples establish that people ask these questions outside software and agent workflows. A member of Parliament asked about the original Starter Homes allocation. The audit available at the time distinguished the original pilot and spending-review allocation from later spending. A reader asked what the hobbits ate earlier in *The Fellowship of the Ring*. The answer drew on multiple earlier scenes and marked meals the text leaves unspecified. [Hearing, Q40](https://committees.parliament.uk/oralevidence/1094/default/#page=13) · [Earlier audit](https://www.nao.org.uk/reports/investigation-into-starter-homes/) · [Reader question and answer](https://literature.stackexchange.com/questions/15001/what-exactly-did-the-hobbits-eat-in-the-first-half-of-the-fellowship-of-the-ring)

For a natural training slice, retain the questions people actually asked and pair them with chronological records available at the time. Mark the nearest sufficient evidence. A prompt with a recap near the query supplies short-range supervision even when the underlying event is old. Prefer histories with plausible later answers about the same entity, and retain questions where the latest evidence is correct. Measure how many examples genuinely need early, middle, or late evidence at the intended context lengths before choosing a mix. The examples above establish existence and leave that prevalence open.

The same audit can test the hypothesis that agent traces reinforce recency. Measure how often the latest tool result or a nearby recap is sufficient for the supervised action. Historical questions about earlier attempts provide a potential counterweight where the same trajectories contain distant evidence.
