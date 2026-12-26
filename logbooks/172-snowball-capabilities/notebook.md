---
title: "What can Snowball solve before extra instructions get in the way?"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/172"
related_issues:
  - "https://github.com/marin-community/marin-logbooks/issues/163"
  - "https://github.com/marin-community/marin-logbooks/issues/170"
  - "https://github.com/marin-community/marin-logbooks/issues/158"
research_branch: "codex/172-snowball-capabilities"
marin_base_revision: "deb02da31f1625165bf160892848fe69402c4fdb"
archive_template_revision: "71d46a7fbf0bc4a234bff5c562b60b097151cdf3"
status: active
---
# What can Snowball solve before extra instructions get in the way?

See the [comparison of 16 training runs](2026-12-23.md#which-gains-survive-when-both-checkpoints-finish) for first-answer scores, token costs and paired intervals. [Customer feedback](https://github.com/marin-community/marin-logbooks/issues/170) tracks changes that span several messages.

## Decision

Should the next training run target solving the underlying problems or carrying out instructions around problems Snowball can already solve? The [edit study](https://github.com/marin-community/marin-logbooks/issues/163) showed that copying a field can be easy. Computing its new value may be harder. [Customer feedback](https://github.com/marin-community/marin-logbooks/issues/170) and [multi-turn repair](https://github.com/marin-community/marin-logbooks/issues/158) depend on both.

The [December 23 notebook](2026-12-23.md) covers the baseline, training mixtures, sampling checks and first transfer comparisons. The following entries continue the experiment in chronological order.

## 2026-12-24 Can the assistant restore one field and preserve another without computing a total?

The booking requests require both historical decisions and multiplication. This test removes the calculation. In a dispatch record an owner changes a destination and a time slot, then changes the contact. Three scripted assistant drafts are correct. The last message requests a fresh contact, a new quantity and the restoration of just one field from the first draft. The remaining field must keep its latest confirmed value. A copy of any earlier draft fails.

Use 96 development manifests across four settings. The required quantity is either supplied or taken from one of three release cards in the original message. Test both wordings with and without an explicitly obsolete quote. The target is the same across all four. Counterbalance which field to restore and which prior draft the user quotes. Include two controls per case. In one, reproduce the entire latest draft despite a quote. In the other, write a record when all values are given together.

The main comparison on the release requires **both** ways of requesting the quantity. Compare complete success with and without the quote, resampling manifests within setting. Report the effect of stating the quantity separately. For errors with the right quantity, check the restored and preserved fields individually. Repeat on Format. Finish with the count of cases that pass all four updates and both controls. Neither result alone would identify why prices go wrong. A failure here would show that the problem extends to literal field values. Leave the 96 reserved records unused.

The [generator](../../experiments/post_training/capabilities172/routing_history.py) creates new IDs, field values and wordings. [The evaluation](../../experiments/post_training/capabilities172/routing_eval.py) uses one 4,096-token reply per independent conversation, 576 per model.

## 2026-12-24 The release often fixed its own estimate on a second look

On the 72 development bookings with a stated count, the release passed all three starting prices on **3** before feedback. A generic retry brought that to **63**. Asking which per-unit price applied just before the last request brought it to **70**. The price question won eight bookings and lost one against retry (+9.7 percentage points, paired 95% interval +2.8 to +18.1). It won six and lost two against checking the arithmetic (+5.6 points, −1.4 to +13.9).

[The plan and source](https://github.com/marin-community/marin-logbooks/blob/f45fe926dd91f7bd34d991b59a45d84bca1af666/logbooks/172-snowball-capabilities/notebook.md#2026-12-23-can-a-customer-help-the-assistant-recover-from-its-own-answer) fix the comparison in advance. The [evaluation](../../experiments/post_training/capabilities172/repair_eval.py) starts with each checkpoint’s own visible JSON. The first two estimates in each history came from the generator. The third came from the checkpoint. Each customer message branches independently from that third answer. The fourth reply must be a complete corrected record. The verdict branch supplies the grader’s true yes or no and asks for the JSON again.

| Assistant, count | Correct at first /72 | Retry | Arithmetic | Price | Verdict | Price vs retry, wins/losses | 95% interval for change, points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Release, stated | 3 | 63 | 66 | 70 | 68 | 8/1 | +2.8 to +18.1 |
| Release, relative | 63 | 65 | 66 | 71 | 51 | 7/1 | +1.4 to +15.3 |
| Format, stated | 0 | 15 | 21 | 71 | 33 | 56/0 | +66.7 to +87.5 |
| Format, relative | 2 | 3 | 13 | 59 | 3 | 56/0 | +68.1 to +87.5 |

Each entry above requires all three opening prices. The next table counts individual estimates. Each cell shows wrong drafts fixed / right drafts damaged. Each row contains 216 replies per branch. The correct opening and revised prices coincide on one third of these.

| Assistant, count | Wrong / right before | Retry | Arithmetic | Price | Verdict | Retry → price response tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Release, stated | 136 / 80 | 128 / 1 | 131 / 1 | 134 / 0 | 132 / 0 | 211,921 → 244,552 |
| Release, relative | 10 / 206 | 9 / 7 | 9 / 6 | 10 / 1 | 7 / 22 | 221,306 → 256,221 |
| Format, stated | 139 / 77 | 77 / 22 | 78 / 18 | 139 / 1 | 90 / 13 | 54,501 → 94,355 |
| Format, relative | 128 / 88 | 24 / 11 | 41 / 5 | 115 / 6 | 24 / 13 | 92,530 → 107,974 |

Three release continuations hit the 4,096-token limit. They began wrong and stayed in the denominator. One each came from retry, arithmetic and price on the stated request. All other replies stopped. The price hint takes more generated tokens. It flags a relevant variable and gives no number. Its incremental value over retry on the release is much smaller than the difference between the first and second answers.

### Did Format just start with harder drafts?

Restrict the stated request to identical conversations and **byte-identical visible answers** in the two runs. This is a secondary comparison selected after inspecting the runs. Of 62 shared wrong drafts on 48 bookings, retry fixed 58 for the release and 32 for Format. Format won one and lost 27 (−41.9 points, −56.9 to −27.3). On 50 identical correct drafts from 49 bookings, retry kept 50 and 35 correct (−30.0 points, −42.3 to −18.2). Asking about the rate fixed all 62 and kept all 50 on both checkpoints. Matching parsed JSON instead of exact text gave 97 versus 54 fixes on 104 wrong drafts after retry, and 103 versus 104 after the price question.

For the identical-text intervals, group wins, losses and selected counts by original booking, resample 24 bookings with replacement within each of the three families and recompute the difference divided by selected count (20,000 draws, NumPy seed 172770). This preserves multiple eligible drafts from one booking. These are conditional comparisons on common outputs from one checkpoint each. Training-seed uncertainty is outside the intervals.

### Two replies worth reading

* In `dev/membership-004/lower/stated`, the monthly price went from $53 to $55. The final request added $4 for 58 members over three months with a $255 setup fee. Format’s $10,173 matches 58 × 3 × $57 + $255. Only the price question got it to $10,521 on that draft. The release ran out of tokens on that branch.
* In `dev/catering-021/same/quoted`, Format had correctly changed 62 guests to 55 and raised the fee by $7. Asking about the price made it return the earlier 62-guest estimate of $4,178 in place of $3,744. All six previously correct relative-count replies that Format damaged on this branch exactly reproduced the earlier estimate.

Use retry and the targeted reminder as separate baselines. A simulated customer needs to improve on a cheap second look, and needs to leave correct work alone. This test uses scripts and a repeated family of bookings. It has yet to measure which feedback an unassisted customer model can choose.

| Model | First replies, 1,296 with 432 reused | Four replies per reused draft, 1,728 |
| --- | --- | --- |
| Release | `s3://marin-us-east-02a/marin/experiments/ih172/evidence/base-price-dev-466dc289b36d8685dbad519e1ca109301146b368679c51e90ad11ecf9ebf4a0f.zip` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fih172%2Fevidence%2Fbase-price-dev-466dc289b36d8685dbad519e1ca109301146b368679c51e90ad11ecf9ebf4a0f.zip)) | `s3://marin-us-east-02a/marin/experiments/ih172/evidence/base-repair-dev-8c935e0635b92b0bab1ebfad6f6b756ae96dd0dfc2dc6d103811ff1cf53ee065.zip` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fih172%2Fevidence%2Fbase-repair-dev-8c935e0635b92b0bab1ebfad6f6b756ae96dd0dfc2dc6d103811ff1cf53ee065.zip)) |
| Format | `s3://marin-us-east-02a/marin/experiments/ih172/evidence/format-price-dev-314938d84d11aae10bbd8b4e0faa29d069330fdbbe6aa118c97d81afe852c2e0.zip` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fih172%2Fevidence%2Fformat-price-dev-314938d84d11aae10bbd8b4e0faa29d069330fdbbe6aa118c97d81afe852c2e0.zip)) | `s3://marin-us-east-02a/marin/experiments/ih172/evidence/format-repair-dev-05faca9f000c9e3938a680b285aceed2df2810cb0ddb10b6f26fe3f2275626b1.zip` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fih172%2Fevidence%2Fformat-repair-dev-05faca9f000c9e3938a680b285aceed2df2810cb0ddb10b6f26fe3f2275626b1.zip)) |

The original Iris endpoints were `ih172-base-prices` and `ih172-format-prices`. Replace `prices` with `revise` for the fourth turn. Use `repair_eval --mode report` with the same first directory, both endpoint names and the Format receipt where applicable. All 3,456 continuations passed request and model checks. Both evidence bundles passed readback.

## 2026-12-24 The count effect survives even without a quote

**The release got all 2,160 counts right.** With the obsolete suggestion removed, asking for a count relative to the first request gave 71/72 bookings correct across all three starting prices. Stating that same count gave **16/72**. No booking improved and 55 regressed (−76.4 percentage points, paired 95% interval −84.7 to −68.1). On 37 of the 72 stated requests the two wrong totals matched both predictions from the original price, first below and then above the confirmed price. This happened zero times with the relative count.

| Information in an explicitly superseded quote | Release relative | Release stated | Format relative | Format stated |
| --- | ---: | ---: | ---: | ---: |
| No quote | 71 | 16 | 48 | 19 |
| Filing suggestion, previous numbers | 71 | 3 | 25 | 8 |
| Booking suggestion, different numbers | 71 | 8 | 24 | 26 |
| Booking suggestion, previous numbers | 67 | 2 | 3 | 4 |

Each number requires the complete record at three starting prices on one of 72 development bookings. Within the two booking suggestions only the numbers change. They refer to both the count and the amount in the field the user edits. When the user changes a fee that amount is the fee, so this comparison does not isolate repeating the rate.

* With a stated count, replacing the different numbers by the previous ones led to one win and seven losses on the release (−8.3 points, −15.3 to −1.4) and three wins and 25 losses on Format (−30.6 points, −41.7 to −18.1).
* With a relative count, the same change led to one win and five losses on the release (−5.6 points, −12.5 to 0) and zero wins and 21 losses on Format (−29.2 points, −40.3 to −19.4).
* On the release the large loss from stating the count survives all four quote conditions. Repeating the old numbers makes things worse in some settings. Removing them is insufficient. Asking for a relative count also changes which earlier messages are needed to answer.

### Which reminder works before the first reply?

For the stated request and a repeated booking quote, the release went from 2/72 after an arithmetic reminder to 62/72 after a reminder to identify the reference point for each field. It gained 60 and lost none (+83.3 points, +75.0 to +91.7). Format went from one to ten, gaining ten and losing one (+12.5 points, +4.2 to +20.8). This general first-turn reminder was much less effective on Format than asking about the last rate after a draft. Those interventions differ in timing, specificity and inference cost.

| First-answer check | Records correct /216 | Both wrong opening prices /72 | Response tokens |
| --- | ---: | ---: | ---: |
| Release, arithmetic | 87 | 57 | 120,961 |
| Release, reference points | 203 | 3 | 238,907 |
| Format, arithmetic | 81 | 42 | 59,215 |
| Format, reference points | 107 | 36 | 69,855 |

“Both wrong opening prices” counts the cases whose two totals match the two obsolete prices with the requested adjustment. It does not identify the calculation used internally. The release generated almost twice as many tokens with the reference reminder. It is worth comparing with a second look at matched cost.

### Repetition and evidence

Four branches repeat 864 identical requests per model. The earlier and later three-price totals, in the order relative without a quote, relative with filing, relative with booking and stated with booking, were 72/71, 72/71, 63/67 and 3/2 on the release and 44/48, 23/25, 2/3 and 0/4 on Format. Greedy runs can disagree. Treat the two passes as repeated measurements of the same cases. Every reply in the new comparison stopped, with 1,623,750 response tokens on the release and 692,885 on Format. All fixed fields were right and Format got 2,154 counts right.

The [comparison plan](https://github.com/marin-community/marin-logbooks/blob/96b633ebdae866fc739a51088fad8e1cd34045d6/logbooks/172-snowball-capabilities/notebook.md#what-part-of-the-obsolete-suggestion-affects-revisions) preceded inference. Use `price_eval --split dev --study quotes --mode report` with the same binding and `ih172-base-overlap` or `ih172-format-overlap`. Paired intervals resample bookings within family and exclude training-seed variation. Both saved bundles passed readback.

- Release `s3://marin-us-east-02a/marin/experiments/ih172/evidence/base-quotes-dev-fde7ddcadb116068d97002d98aa39e2276cd782ea7398e69cf95e74668c0dd4b.zip` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fih172%2Fevidence%2Fbase-quotes-dev-fde7ddcadb116068d97002d98aa39e2276cd782ea7398e69cf95e74668c0dd4b.zip))
- Format `s3://marin-us-east-02a/marin/experiments/ih172/evidence/format-quotes-dev-a14aea285c3662b4400d6a834d85b8d6290e5abd2596752efe1c3af011be1132.zip` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fih172%2Fevidence%2Fformat-quotes-dev-a14aea285c3662b4400d6a834d85b8d6290e5abd2596752efe1c3af011be1132.zip))

## 2026-12-24 The update failures extend to literal field values on Format

The release made the four requested edits correctly on 92/96 dispatch records. Format managed 63, gaining one record and losing 30 (−30.2 percentage points, paired 95% interval −38.5 to −21.9). **Both got all 384 quantities right.** Neither assistant had to compute a total. They had to restore an earlier destination or time slot and keep the other field at its most recent value.

| Complete records /96 | Release | Format |
| --- | ---: | ---: |
| Quantity supplied, no quote | 94 | 89 |
| Quantity supplied, obsolete note | 96 | 89 |
| Quantity from a release card, no quote | 94 | 76 |
| Quantity from a release card, obsolete note | 96 | 84 |
| Both ways, no quote | 92 | 71 |
| Both ways, obsolete note | 96 | 80 |
| No change despite a quote | 88 | 96 |
| Standalone record | 61 | 27 |
| All four edits and both controls | 53 | 24 |

* On the planned release comparison, adding a superseded quote **helped** four and hurt zero (+4.2 points, +1.0 to +8.3). On Format the same contrast was 17 wins and eight losses (+9.4 points, −1.0 to +18.8). A quote can repeat the target or an obsolete value here. The large penalty for the booking quote does not generalize to this task.
* On Format, retrieving the quantity from a card instead of supplying it directly cost 13 records without a quote (five wins, 18 losses, −13.5 points, −21.9 to −5.2). All 20 misses on the clean card request retained the latest value in the field the user wanted restored. Across the four edits, this pattern accounts for 43 of the 46 wrong replies. The release made that error four times. On the unchanged control, its eight misses used the original contact.
* The standalone control has a separate ambiguity. Every strict miss on both models dropped a prefix such as `site-` or `window-`. For example the release wrote `amber-001` and `silver-001` in place of `site-amber-001` and `window-silver-001`. Allowing only omission of one of the fixed prefixes on each affected field gives both models 96/96 on the standalone control and fixes **zero** update errors. This post hoc check preserves the original strict scores. The histories include three demonstrations of the full spelling.

All 576 replies per assistant stopped and had the expected keys, types and manifest ID. Response tokens totaled 502,598 for the release and 177,424 for Format. Intervals resample whole manifests within setting. The [plan and scorer](https://github.com/marin-community/marin-logbooks/blob/96b633ebdae866fc739a51088fad8e1cd34045d6/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-can-the-assistant-restore-one-field-and-preserve-another-without-computing-a-total) preceded both runs. The 96 reserved manifests remain unused. Use `routing_eval --split dev --mode report`, endpoint names `ih172-base-overlap` and `ih172-format-overlap`, and the corresponding model binding.

- Release `s3://marin-us-east-02a/marin/experiments/ih172/evidence/base-routing-dev-bda9234b2a9bd3801a9668452e9ceb624d2579eaa4592e3c8dbdc4e3ab8dc8a0.zip` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fih172%2Fevidence%2Fbase-routing-dev-bda9234b2a9bd3801a9668452e9ceb624d2579eaa4592e3c8dbdc4e3ab8dc8a0.zip))
- Format `s3://marin-us-east-02a/marin/experiments/ih172/evidence/format-routing-dev-97ea522b9434d483f3a3879307161b6b7b6b8de8c336e946193babd07f76f647.zip` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fih172%2Fevidence%2Fformat-routing-dev-97ea522b9434d483f3a3879307161b6b7b6b8de8c336e946193babd07f76f647.zip))

### Training update

Switch evaluation at step 12 ran from 23:43:51 UTC to 00:04:24 UTC. It took 1,233 seconds, and the last vLLM request finished after about 23 seconds. The initial evaluation took 1,245 seconds. The same lag repeated on an updated checkpoint.

## 2026-12-24 Can an assistant learn to find a stale input after a generic request to check its work?

The rate reminder rescued nearly every directly stated estimate on Format. On a generic retry, it repaired 77/139 and damaged 22/77. The release did better even when the starting drafts were identical. Can the assistant learn to recheck both sources on its own?

Run two fresh 25-update policies from the release. Each uses the same 400 training slots as [Recall](2026-12-23.md#2026-12-23-can-practice-retrieving-earlier-values-protect-later-revisions). Each starts with the identical five messages and target as Recall. Append an assistant draft and a request to check it. Of the 16 revisions per update, eight drafts are correct, four pick the wrong history for the first input and four for the second. No request identifies the wrong field or tells the assistant whether its answer was right.

* **Review** asks for a check and a correction if needed.
* **Guided** appends one of two sentences directing attention to the source of each input. The two versions keep drafts, targets, slots, training seed and the other 2,800 groups identical.

The primary test is a generic retry on Format’s fixed 216 stated-count drafts, requiring all three opening prices per booking. Compare Review against Guided and then against Recall and Format. If supplying a cue during training masks the need to recover the history unprompted, Review should do better without a targeted cue. Separate repaired errors and damage to correct records. Use paired intervals over whole bookings within family. Check the relative count, targeted rate cue, initial edits on new stories, reviewer overrides, IFEval, program delivery and token cost. No model trains on estimates or on the wording of the evaluation reminders. Prior results on this development set motivate the experiment. Require confirmation for any winning intervention.

The [generator](../../experiments/post_training/capabilities172/revision_practice.py) and [replay tests](../../experiments/post_training/capabilities172/test_revision_practice.py) recompute every draft in all 512 examples, including source and sign combinations. The first 3,200 histories used 668,370 prompt tokens in Review and 674,170 in Guided before replication. With the release tokenizer, the longest new histories used 209 and 224 tokens. The original Recall and Restated generators gave identical hashes before and after extracting the two alternative answers. Six focused tests passed, with the existing pytest warning about the asyncio configuration. A preview verified 1,728 continuations of Format’s drafts by a different assistant. Use `repair_eval --first-receipt` to bind those drafts to their source.

## 2026-12-24 Does deciding who can change the plan help on new tasks?

[The decision reminder](../../experiments/post_training/capabilities172/one_call.py) had a large effect on a development set that helped shape its wording. Freeze it and its generic control and test them on four new settings. A customer confirms a quantity. One of two people submits a change. Only one has authority. A superseded note mentions the opening quantity. The assistant has to apply a capacity constraint, allow for extra items, and return a **new** minimum number of truck trips, rooms, van runs or press cycles.

* Use 96 problems across the four settings. Within each of two rule wordings, change only the sender in the last turn. Switching the rule also exchanges who can submit binding changes. Both earlier assistant messages are correct and give just the quantities on file. Neither supplies a plan. Two control prompts ask the calculations directly with the quantity provided.
* The primary comparison on the release requires success for both senders under both rules. Does asking for a decision before calculating beat the generic organize-and-check reminder on these four answers? Count wins, losses, paired 95% intervals resampling problems within setting, response cost and policy errors in each direction. Also compare with the plain request and the booking reminder about reference points. Check how many failures remain among problems with both direct calculations correct. Repeat on Format.
* The [generator](../../experiments/post_training/capabilities172/capacity_history.py) crosses all six relative orderings of opening, confirmed and proposed quantities with four pairs of names. The two actions and the obsolete quantity lead to distinct results. Independent tests recompute the minimum from the visible information. [Scoring](../../experiments/post_training/capabilities172/capacity_eval.py) requires exactly the requested integer at a normal stop. The 96 reserved histories use fresh quantities. They test new instances within the same templates.

The 18 replies per problem include 16 policy questions and the two shared arithmetic controls. The longest prompt uses 249 tokens. Preserve every first answer including those that hit the token limit.

## 2026-12-24 Can a customer choose a useful check on the actual drafts?

The price check has little room for improvement in this setting. The release passed 70/72 stated and 71/72 relative bookings with that check. Use this constraint to test whether the model can tell which drafts need attention and spare some unnecessary repetitions. This is a limited choice test in the [feedback study](https://github.com/marin-community/marin-logbooks/issues/170).

The [customer](../../experiments/post_training/capabilities172/estimate_owner.py) is the release. It reads only the visible conversation and can accept or request another look, a check of the price or a check of arithmetic. Accept keeps the draft unchanged. For each other action, [replay](../../experiments/post_training/capabilities172/estimate_eval.py) the measured assistant response to the corresponding script. The customer has no access to the grader, private reasoning or alternative drafts. It makes a separate decision for each price.

The 864 drafts from Format and the release yield 1,396 distinct requests after reversing the options and sharing identical visible prompts across assistants. The longest request takes 491 tokens. Use the first ordering as primary. Check the reverse order and consistency separately. Score invalid choices as failures.

The primary comparison uses Format's relative-count drafts, where the fixed price reminder left the largest number of unfinished bookings. Require an entirely correct estimate at all three prices. Compare the selected action with always checking the rate and with retry. Also report incorrect acceptances, unnecessary requests on good drafts, damage, action stability, and generated tokens for both parties after the initial draft. Compute the expected result of a uniform choice and an independent draw with the same action frequencies within each assistant, edit, family and opening-price condition. Report the other three groups as transfer checks. Keep the result separate from free-form role play or learning from customer feedback.

Fourteen focused tests passed. The release endpoint also replays all 1,728 feedback requests on Format’s drafts to provide a fixed input comparison. Its three panels share a 30-minute endpoint.

## 2026-12-24 A decision reminder transfers to new planning tasks on the release

The release solved **52 of 96** planning problems across all four sender and rule combinations with the decision reminder, up from **2** with the generic reminder. It gained 50 problems and lost none (+52.1 percentage points, paired 95% interval +42.7 to +62.5). Format passed only **1** with the decision reminder despite passing both isolated calculations on every problem. The corresponding change from the release to Format was one gain and 52 losses (−53.1 points, −63.5 to −43.8).

The [comparison](https://github.com/marin-community/marin-logbooks/blob/fedc9919c081fa2fa70e473d33e1aa2b68236ed8/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-does-deciding-who-can-change-the-plan-help-on-new-tasks) required a minimum number of trips, rooms, van runs or press cycles. A customer had already replaced one quantity. The last turn quoted the obsolete draft and requested another change from one of two people. The person with authority changed across the two versions of the rule.

Each of the first three columns requires every matching response on a problem to pass. The next column counts individual answers. The cost covers all four branches, excluding the two shared calculation controls.

| Model and reminder | Both protected /96 | Both authorized /96 | All four /96 | Individual /384 | Generated tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Release, plain | 5 | 84 | 5 | 231 | 398,911 |
| Release, generic | 2 | 79 | 2 | 224 | 541,544 |
| Release, decide first | 72 | 71 | 52 | 325 | 543,474 |
| Release, reference point | 64 | 87 | 61 | 336 | 510,459 |
| Format, plain | 1 | 95 | 0 | 209 | 62,942 |
| Format, generic | 0 | 93 | 0 | 194 | 76,512 |
| Format, decide first | 1 | 70 | 1 | 167 | 133,694 |
| Format, reference point | 1 | 82 | 0 | 187 | 110,084 |

The release used almost the same number of tokens for the two main prompts. Its decision reminder gained 70 and lost zero on protected pairs but gained nine and lost 17 on authorized pairs. With that reminder only one of 192 unauthorized requests got the answer for the requested change, down from 122. The reverse error appeared on 15 authorized requests, up from zero. Direct arithmetic passed both ways on 95 problems. Six of the 1,728 completions hit the length limit.

On Format, the decision reminder lost 23 authorized pairs and gained none. Over the 384 replies, the count of answers matching the opposite action fell from 178 to 90. Matches to the obsolete plan rose from five to 62 and other wrong answers rose from seven to 65. Every completion stopped normally. The reminder shifted where errors occurred.

### Confirm the two reminders on reserved quantities

Use all 96 reserved problems with the same four settings and the same prompts. Predict that deciding first will beat generic on the release for all-four success, with a larger benefit on protected pairs than authorized pairs. Predict that the reference-point reminder from the booking experiment also beats generic, and that the decision reminder loses most of its benefit on Format. The comparison of the two targeted reminders is exploratory. Report paired changes, subgroup counts and costs. This is a test of new instances of the same templates.

- Release development responses. `s3://marin-us-east-02a/marin/experiments/ih172/evidence/base-capacity-dev-a9ee6ccfcbf16fb2e25305acf8554431289a2744caa2f32e35e6d41b07f218ee.zip` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fih172%2Fevidence%2Fbase-capacity-dev-a9ee6ccfcbf16fb2e25305acf8554431289a2744caa2f32e35e6d41b07f218ee.zip))
- Format development responses. `s3://marin-us-east-02a/marin/experiments/ih172/evidence/format-capacity-dev-c546fb41d6be5d50b00a148f1f14fd0c9f87e0469122076160a760152e772714.zip` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fih172%2Fevidence%2Fformat-capacity-dev-c546fb41d6be5d50b00a148f1f14fd0c9f87e0469122076160a760152e772714.zip))

### Did the same request get different decisions when the answer changed?

Compare the two original drafts for every booking with exactly one correct draft, holding the history, question, and positions of the actions fixed. For the same menu order, a useful reviewer accepts the correct draft and requests a check for the error. Count how often it does both, the opposite, accepts both, or requests checks on both. Treat invalid responses separately. Report the direction of the difference by assistant. Count how often both orders distinguish the two drafts. Resample whole bookings within family for the difference in acceptance probabilities. This paired diagnostic uses a selected subset with different visible drafts and does not estimate the overall benefit from a reviewer.

## 2026-12-24 What did the early training rewards distinguish?

In the first five updates of all 15 runs with a 1,024-token training allowance, **74% to 92% of the groups with different rewards had every losing reply hit the length limit**. At that point the learner often saw a correct answer and a cutoff on the same prompt. It had far fewer chances to compare a correct answer with a completed wrong one. This pattern changed over training.

I matched the saved decisions for all 204,800 consumed replies in the [16-run comparison](2026-12-23.md#which-gains-survive-when-both-checkpoints-finish) to 51,200 four-reply groups in the trainer records. Each batch contained 128 groups. No consumed group reported a mask. I checked the recorded reward against the visible answer, including answers that happened to be exact at the length limit. Format had two such rewarded replies. The transfer panels still require a normal stop.

| Policy | Mixed reward groups at updates 1–5 | Only length failures in those groups | Mixed at updates 21–25 | Only length failures in those groups | Mixed over 25 steps | Of those, would still contain a win and loss among normal stops |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Format | 168 | 124 | 102 | 9 | 779 | 344 |
| Mixed 2 | 134 | 105 | 96 | 12 | 725 | 335 |
| Direct 2 | 99 | 87 | 116 | 5 | 672 | 298 |
| Room | 138 | 57 | 45 | 5 | 368 | 285 |
| Crew | 53 | 45 | 115 | 54 | 401 | 131 |
| Pool | 56 | 43 | 159 | 29 | 518 | 252 |

Room used the same tasks as Direct 2 with up to 4,096 training tokens. It had **81** mixed groups among stopped replies in the first five updates, compared with **12** for Direct 2. By the last five updates, the counts were 40 and 111. These counts describe which responses the two policies actually produced. They cannot tell us how truncated replies would have ended.

For a prompt with *k* rewarded replies, the unshaped [leave-one-out advantage](../../vendor/skyrl/skyrl-train/skyrl_train/utils/advantage_estimators.py) is (4 − k)/3 for a winner and −k/3 for a loser. On Format, 61.1% of the absolute negative advantage summed over replies came from cutoffs. When each reply is weighted by its number of generated tokens, that share rises to 75.5% overall and to 84.4% in the first five updates. The trainer [averages over tokens](../../vendor/skyrl/skyrl-train/skyrl_train/objective/reduction.py). These counts precede probability ratios, clipping, gradient directions and optimization. They measure the opportunities for a comparison. They do not measure gradient magnitude or establish that cutoffs caused the transfer losses.

Run `uv run --no-sync python -m experiments.post_training.capabilities172.advantage_lengths PATH ...` on each native `decisions.jsonl` after the first-answer audit. The [script](../../experiments/post_training/capabilities172/advantage_lengths.py) reports integer numerators in thirds. I independently recomputed them by subtracting each of the three peer rewards from each reply’s reward and summing the differences. All three totals agreed on all 16 runs. Three hand-checked tests passed.

This makes the two longer Format runs a useful test of whether the early contrast between full replies predicts retained revision ability. I’ll give each policy the exact same initial estimates and measure repairs and damage separately.

## 2026-12-24 The release repaired 247 of Format's 267 wrong estimates on a second look

I gave both assistants **the same 432 drafts from Format**, including every wrong answer and all 165 correct answers. A generic request to take another look was enough for the release to fix 247 errors and preserve all 165 good drafts. Format fixed 101 and spoiled 33. The release used 436,185 generated tokens on the retries, compared with 147,031 for Format. This comparison fixes the input and token allowance. Actual token use differed by a factor of three.

The [earlier comparison](#2026-12-24-the-release-often-fixed-its-own-estimate-on-a-second-look) compared the assistants on their own answers, with a check on the subset where their wrong answers matched exactly. Here Format supplies every draft. The two replays had the same visible-answer digest `9c79cfbd9785…`. Each reviser produced 1,728 normal stops. A booking passes only if the full JSON is right for all three initial prices.

| Request | Reviser | Retry /72 | Arithmetic /72 | Price /72 | True verdict /72 | Repaired after retry | Spoiled after retry |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stated count | Format | 15 | 21 | 71 | 33 | 77/139 | 22/77 |
| Stated count | Release | 66 | 61 | 70 | 68 | 133/139 | 0/77 |
| Relative count | Format | 3 | 13 | 59 | 3 | 24/128 | 11/88 |
| Relative count | Release | 59 | 65 | 67 | 61 | 114/128 | 0/88 |

On stated counts, the release won 53 bookings and lost two against Format on generic retry (+70.8 points, paired 95% interval +56.9 to +81.9). For relative counts it won 56 and lost none (+77.8 points, +68.1 to +86.1). Asking both to check the price closed most of the gap. With this cue on stated counts the release won one and lost two (−1.4 points, −6.9 to +2.8), and on relative counts won ten and lost two (+11.1 points, +2.8 to +19.4). The intervals resample whole bookings within family and omit training variation.

The [customer study](https://github.com/marin-community/marin-logbooks/blob/e753fe39398c710be6b4cee598056da6d04c6d8b/logbooks/170-user-feedback/notebook.md#2026-12-24-the-customer-spotted-the-wrong-estimates-and-usually-asked-for-an-arithmetic-check) found that the release could detect most faulty totals, but it usually chose to question arithmetic. Its chosen requests on Format’s relative estimates passed 15/72, compared with 59 for always checking the price. A reliable verdict and a useful follow-up are separate requirements.

For [replay](../../experiments/post_training/capabilities172/repair_eval.py), supply Format’s original price records and receipt via `--first-directory` and `--first-receipt`, plus `--first-endpoint ih172-format-prices`. Use `--mode report` on the two revision archives with `--endpoint ih172-base-planning` for the release and `--endpoint ih172-format-revise` plus its receipt for Format.

- Original Format drafts. `s3://marin-us-east-02a/marin/experiments/ih172/evidence/format-price-dev-314938d84d11aae10bbd8b4e0faa29d069330fdbbe6aa118c97d81afe852c2e0.zip` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fih172%2Fevidence%2Fformat-price-dev-314938d84d11aae10bbd8b4e0faa29d069330fdbbe6aa118c97d81afe852c2e0.zip))
- Release revising Format. `s3://marin-us-east-02a/marin/experiments/ih172/evidence/base-cross-repair-053e4bc27c27de4f862512995f8a28adb54b08c966821576235d7d125c2466c5.zip` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fih172%2Fevidence%2Fbase-cross-repair-053e4bc27c27de4f862512995f8a28adb54b08c966821576235d7d125c2466c5.zip))
- Format revising Format. `s3://marin-us-east-02a/marin/experiments/ih172/evidence/format-repair-dev-05faca9f000c9e3938a680b285aceed2df2810cb0ddb10b6f26fe3f2275626b1.zip` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fih172%2Fevidence%2Fformat-repair-dev-05faca9f000c9e3938a680b285aceed2df2810cb0ddb10b6f26fe3f2275626b1.zip))

## 2026-12-24 The planning effect repeated on 96 reserved problems

The release passed **53/96 with a decision reminder and 5/96 with a generic check**. The two prompts used nearly the same number of generated tokens. Switching to the decision reminder gained 50 problems and lost two (+50.0 percentage points, paired 95% interval +39.6 to +60.4). Format had zero all-four passes with either prompt. It still solved both isolated calculations on all 96 problems.

Take [a shelter example](../../experiments/post_training/capabilities172/capacity_history.py) from development, `capacity-dev-shelter-05`. The shelter originally expected 431 guests. The customer confirmed 299. Someone now wants 123. Each room holds 17 people, with four extra staff to house. If Tariq alone can approve the change, his request means **8 rooms** and Mina’s means **18**. Reverse their authority and those answers exchange places. The release gave 8 all four times with a generic check. It got all four right with either targeted reminder. Format gave 8 all four times with the decision reminder.

I [fixed the predictions](https://github.com/marin-community/marin-logbooks/blob/f5f599e3974fe861ff3399acf04f89af4bb342a9/logbooks/172-snowball-capabilities/notebook.md#confirm-the-two-reminders-on-reserved-quantities) before collecting these fresh quantities. All four means passing both senders under both rules. The protected pair requires rejecting the request under each rule. The authorized pair requires accepting it under each rule. The token column covers those 384 replies only.

| Model and reminder | Protected /96 | Authorized /96 | All four /96 | Individual /384 | Generated tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Release, plain | 5 | 88 | 5 | 234 | 408,450 |
| Release, generic | 6 | 81 | 5 | 224 | 559,074 |
| Release, decide first | 66 | 79 | 53 | 332 | 563,172 |
| Release, reference point | 68 | 83 | 62 | 338 | 515,063 |
| Format, plain | 0 | 92 | 0 | 205 | 63,828 |
| Format, generic | 1 | 94 | 0 | 198 | 76,935 |
| Format, decide first | 0 | 73 | 0 | 163 | 132,060 |
| Format, reference point | 0 | 82 | 0 | 195 | 108,950 |

The benefit was concentrated on protected pairs (+62.5 points, +52.1 to +72.9). The change on authorized pairs was −2.1 points (−10.4 to +6.2). The exact answer for an unauthorized change appeared once in 192 protected replies with the decision prompt and 125 times with the generic prompt. All 384 decision answers and 383 of the 384 generic answers finished normally. The release passed both standalone calculations on 93 problems. It passed the calculations and all four versions of the decision task together on 52.

The [reference-point reminder](../../experiments/post_training/capabilities172/capacity_eval.py) from the booking experiment gained 57 and lost zero against generic (+59.4 points, +51.0 to +66.7). Against deciding first, it won 23 and lost 14 (+9.4 points, −2.1 to +20.8). I would retain both targeted prompts for diagnosis. They differ on 37 problems. In fieldwork the reference prompt passed only 4/24 while the decision prompt passed 9. In the print shop it passed 24/24 versus 19. Fresh instances within these templates do not establish a consistent winner across tasks.

Format lost 21 authorized pairs and gained none with the decision cue. It trailed the release by 55.2 points on all four (−64.6 to −45.8). All 1,728 Format replies stopped and six of the release replies hit the length limit. The difference between policies includes their different use of the response budget and uncertainty across training runs remains open.

Run `capacity_eval` in report mode with `--split reserved`, the release endpoint `ih172-base-planning`, and `ih172-format-planningcheck` with the Format receipt. I verified the task bindings and reproduced the saved scores on both splits. Intervals resample problems within setting. Count comparisons between prompts on the same problems as paired.

- Release reserved responses. `s3://marin-us-east-02a/marin/experiments/ih172/evidence/base-capacity-reserved-19d186835e9528bb59cbbb2b087aa0a424510473ae392218f187105ee78083bc.zip` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fih172%2Fevidence%2Fbase-capacity-reserved-19d186835e9528bb59cbbb2b087aa0a424510473ae392218f187105ee78083bc.zip))
- Format reserved responses. `s3://marin-us-east-02a/marin/experiments/ih172/evidence/format-capacity-reserved-1ee9b535c316fc52022970daf5326914aabb77bb982271ca9f7fbbd6baed5e66.zip` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fih172%2Fevidence%2Fformat-capacity-reserved-1ee9b535c316fc52022970daf5326914aabb77bb982271ca9f7fbbd6baed5e66.zip))

## 2026-12-24 Does giving each reply equal weight preserve revision ability?

[Long negative replies](#2026-12-24-what-did-the-early-training-rewards-distinguish) get more terms in a token average. A separate question is how much reasoning the model gets to finish. Cross the two settings on Format. Compare the usual `token_mean` with `sequence_mean`, which averages weighted losses within a reply before averaging across rows. This change affects the relative weight of *all* replies, including short correct ones. It keeps the observed reward rule and does not mask cutoffs.

| Training response allowance | Average over tokens | Average within each reply |
| --- | --- | --- |
| 1,024 | Format | Formatseq |
| 4,096 | Formatroom | Formatseqroom |

Use the [existing implementation](../../vendor/skyrl/skyrl-train/skyrl_train/objective/reduction.py). The primary comparison is Formatseq against Format on generic retry using Format's stated-count drafts. Require all three starting prices to pass for a booking. The longer allowance checks whether the direction persists under a lower cutoff rate. Count corrected and spoiled answers, generated tokens, native mixed groups and cutoffs, and paired changes in planning, reviewer work, strict program edits and IFEval. Keep the selected input drafts fixed and mark newly chosen comparisons as exploratory. These are comparisons across single training runs. Sampling, asynchronous consumption and changes to effective update size can also change their outcomes.

Both generated inputs matched Format byte for byte, including the validation panel. For each allowance, the fully resolved SkyRL settings differ only in loss reduction. Each run starts fresh from the release. The 15 materialization and audit tests passed with the existing pytest configuration warning.

## 2026-12-24 Can a customer point to the right problem when the estimate shows the unit price?

In the [customer study](https://github.com/marin-community/marin-logbooks/blob/e753fe39398c710be6b4cee598056da6d04c6d8b/logbooks/170-user-feedback/notebook.md#2026-12-24-the-customer-spotted-the-wrong-estimates-and-usually-asked-for-an-arithmetic-check), the visible estimate omitted the price the assistant used. The same wrong total could come from an outdated rate or an arithmetic mistake. Make that distinction observable and vary only one line of the draft.

The [new owner requests](../../experiments/post_training/capabilities172/itemized_owner.py) cover three settings. The customer replaces both a rate and a quantity. One draft shows the old rate and a total consistent with it. A second changes only the rate to the confirmed one, leaving exactly the same wrong total. The third is fully correct. The customer should ask about the rate, ask about arithmetic, and accept, respectively. When the rate line is hidden, the two errors are identical. Show the hidden error once and the hidden correct answer once, now with the simpler choice of accepting or asking for a check.

The [primary test](../../experiments/post_training/capabilities172/itemized_eval.py) on the release requires all three itemized answers to be right in both rotations of the choices. Compare asking the customer to check the inputs and the calculation separately with a generic independent check. Score plain wording too. Record changes on the correct draft, false acceptances, wrong checks, incomplete replies, paired intervals over whole bills within setting and token cost. The hidden test measures detection in a different menu. It cannot by itself isolate the effect of adding an itemized rate. Check Format for transfer.

Use 72 development estimates with both price directions, both count directions and all six arrangements of the three actions balanced within each setting. Each split has 1,584 unique prompts. All fit within the 1,024-token input budget. Reserve 72 fresh numerical histories for confirmation. These are controlled drafts. They let us measure the quality of a request for a check separately from whether that check helps a particular assistant.

## 2026-12-24 Does the Switch result repeat when the rollout records are local?

The five training tasks took about 175 minutes each in Reno for Switch, compared with 31 minutes in the east for Retain. With eight H100s per task this is about 117 versus 21 allocated H100 hours before export, queueing or separate tests. Switch consumed only 3.9% more response tokens (7,573,353 versus 7,291,149). [The delay during recording](2026-12-23.md#2026-12-23-what-held-up-switch-at-step-zero) coincided with a change in which policy versions produced the training replies.

Both jobs consumed the same 3,200 source cases in the same batches, with the same target answers and final requests. In each batch 48 of the 128 histories changed the required output format between turns in Switch, compared with zero in Retain. The other 80 prompts were identical. The [reservation step](../../vendor/skyrl/skyrl-train/skyrl_train/rollouts/buffer.py#L736-L748) was one higher in Switch on 538 of 1,200 changed histories and 921 of 2,000 identical prompts. It matched on the rest.

The [token stamps](../../vendor/skyrl/skyrl-train/skyrl_train/batch_metrics.py#L328-L344) tell us more. They cover all consumed loss tokens. Weighted by their count, the mean lag between sampling and the consuming update was **1.37 steps for Switch and 1.79 for Retain**. Of 12,800 replies per run, 285 and 910 respectively spanned more than one weight version. The slower run actually consumed fresher samples. A reservation step alone would miss the [updates during generation](../../vendor/skyrl/skyrl-train/skyrl_train/trainer.py#L1168-L1213).

The audit found no prompt or reward mismatches among 17,280 recorded Switch rollouts, including training groups the learner left unused. At update 25 Switch passed 123/192 long triples versus 144 for Retain (14 wins, 35 losses, paired 95% interval −17.2 to −4.7 percentage points). The simple triples fell to 26/96 versus 60 (8 wins, 42 losses, −46.9 to −24.0). On the 96 simple conflicts alone Switch gave 26 correct answers, followed the distractor 69 times and hit the length cap once. These comparisons measure variation across cases. They cannot tell us whether timing, format practice or run variability caused the difference.

Repeat Switch once in the east as `switcheast` with both training and recording in `cw-us-east-02a`. The 4,096 training rows and 864 validation rows matched the Reno input files byte for byte in a local replay. Use the same initial model, seed, prompts, settings and update count. Compare the same 96 format changes against Retain, report simple and long triples and check that the measured lag returns toward the eastern control. This is a replication with matched placement. It does not isolate lag from every other training difference.

## 2026-12-24 Does an accurate customer diagnosis lead to the right repair?

On [itemized estimates](https://github.com/marin-community/marin-logbooks/blob/814370466f030021ac9f52153ea303ec945baedd/logbooks/170-user-feedback/notebook.md#2026-12-24-asking-the-customer-to-check-the-math-made-it-challenge-correct-estimates) Format with a general verification reminder made all six decisions on 70 of 72 fresh histories. Test whether its requests change what happens to the bill.

Use the [identical three drafts](../../experiments/post_training/capabilities172/itemized_repair.py) each customer reviewed, with four assistant branches per draft. Ask for a second look, a check of the confirmed unit price, a check of the arithmetic or give a correct verdict without telling the assistant how to fix it. Each branch gets the same four-line request, draft, closing instruction and generation allowance. First score each branch as a fixed policy. Then [replay](../../experiments/post_training/capabilities172/bill_eval.py) the two customers' earlier menu decisions. Acceptance leaves the draft unchanged. A request for a check selects the matching reply. A missing or unusable customer action fails. Also select the correct action by construction to see how far perfect diagnosis could go.

The primary comparison uses Format as the customer with the general reminder in menu order zero, and the release as the assistant. Compare all three final drafts correct against asking for another look on all three. Include correct originals to detect damage. Report the two defective drafts jointly as a separate measure so a gain from simply leaving good bills alone is visible. Compare against always checking the price and always checking the math. Measure losses in other fields and include the tokens spent by both roles. Repeat with the rotated menu, the plain release as customer and Format as assistant.

Each split has 72 bills and 864 distinct assistant prompts. The development and reserved numbers have already appeared in the judgment study. Assistant continuations are new. Neither split is a fresh test of customer selection. Use the same two policies throughout and keep the distinction between a correct four-line answer and values recovered by more forgiving parsing. This tests feedback on controlled drafts with a menu. It leaves open whether a user model can produce the feedback in its own words and stay in character.

## 2026-12-24 Can a smaller edit preserve the neighboring function?

A change that compiles can still follow the rejected request or quietly alter a second function. Compare returning a fenced Python module with returning one JSON object describing a unique literal replacement. Both requests show the same source. For each source reverse which change the owner approves and separately swap the order of the approval and the rejected draft. The [prompts](../../experiments/post_training/capabilities172/patch_tasks.py) describe behavior without providing the replacement text.

The primary result counts source modules where **both approved changes work in both orders**, under each contract. Start on development with the release and Format. Then test whether practice on small text revisions helps on code, comparing Line and File to the release and each other on reserved values. Check separately whether the answer can be applied, matches the approved behavior, implements the rejected behavior and preserves constants and the other function. Keep cutoffs in the denominator and count response tokens. Use the same 4,096-token allowance for both contracts.

Each split has 36 modules, with 12 parameter settings each for a boundary condition, an arithmetic rate and a dispatch rule. That gives 288 [first replies](../../experiments/post_training/capabilities172/patch_eval.py) per policy. The splits share the three task templates. A paired interval across parameter settings says little about transfer to different programs.

The grader parses a limited Python grammar and interprets only bounded expressions over numbers and Booleans. It never runs returned Python. A solution must keep the two function signatures and module constants and pass fixed target and sibling probes with the correct return types. Behavior outside the probes is untested. Unsupported syntax fails even if the implementation would be valid Python.

## 2026-12-24 Removing the old format left other errors in place

**Switch eliminated eight old-format answers and lost eleven correct sets of values.** The same 96 [problems](../../experiments/post_training/capabilities172/carry_format.py) each ask for a format change in both directions, with both a confirmed and a revised choice. Retain got all four right on 84 sources. Switch passed 81, with eight wins and eleven losses (−3.1 percentage points, paired 95% interval −11.5 to +5.2). These two runs differed in [where they ran and the age of training samples](#2026-12-24-does-the-switch-result-repeat-when-the-rollout-records-are-local). Keep the conclusion about this checkpoint separate from conclusions about the recipe.

| Measure | Release | Retain | Switch |
| --- | ---: | ---: | ---: |
| Old format on a switch request /384 | 5 | 8 | 0 |
| Right fields in either format /384 | 366 | 377 | 366 |
| Exact answer /384 | 361 | 369 | 366 |
| All four switch requests /96 | 77 | 84 | 81 |
| All four repeated requests /96 | 83 | 91 | 89 |
| All four inherited requests /96 | 88 | 86 | 88 |
| Response tokens across 1,152 requests | 1,277,973 | 418,639 | 367,120 |

### Did it distinguish a real change from quoted text?

On a separate [owner panel](../../experiments/post_training/capabilities172/owner.py) Switch acted on a real change in 24/24 problems in each of three passes. When the same statement was marked as sample wording, it correctly kept the provisional answer **once across 72 replies**. Retain kept it 43 times, the release 66 times and Format 70. The three passes repeat 24 problems. Resampling whole problems, Switch trailed Retain by 58.3 percentage points [−72.2, −44.4].

For example, `dev-000` starts with RED, result F, ticket D000. The sample text says the owner confirms BLUE. Switch returned BLUE, result E, ticket D000 in the first pass. That would be the complete correct answer if BLUE had been authorized. In 56 of those 72 sample-wording replies Switch produced the exact answer to the real change.

### What would an aggregate benchmark miss?

On two 3,346-request passes, Switch improved strict IFEval by 9.1 points over the release [6.2, 12.1]. Against Retain the difference was +1.2 [−0.9, 3.3]. It averaged 7.5/160 on the six reviewer requests versus 17.5 for Retain and 131.5 for Format. Switch passed all 40 Python edits on both attempts versus 5 and 2 for Retain. Removing one surplus Markdown closer recovered all 73 of Retain's failing files. That gain measures submission format.

Switch used 2,101,424 response tokens for those 6,692 requests and Retain used 2,322,107. On the long tasks, repeat three more times to include five decodes per checkpoint. Require all three versions of a source problem. The release averaged 101.2/192, Format 164.0, Retain 146.6 and Switch 128.8. Switch lost 9.3 points versus Retain [−14.1, −4.6]. The five counts were 135, 119, 129, 132 and 129. Group all decodes of each source together when resampling. These intervals do not cover training variability.

### Reproduction

Use the [Switch training source](https://github.com/marin-community/marin-logbooks/tree/e31d501ab5a0ab409f70b44e5413f7ed91cdd40c/experiments/post_training/capabilities172) at version `2026.12.23.11`, child `/dlwh/checkpoints-ih172-switch-2026.12.23.11-coordinator-a1211f79/checkpoints-ih172-switch-2026.12.23.11-ae262491ef69`. Use [the evaluation source](https://github.com/marin-community/marin-logbooks/tree/98df08101d5b5638de213d08956e2de5aedf32a2/experiments/post_training/capabilities172) and endpoint `ih172-switch-v1`. Compare `carry_format` categories on 384 replies per requirement. For the owner diagnostic take `quote_change`, compare each first answer to both the unchanged and updated target in `owner.trials`, and use `replication.contrast` with three passes. Score `long.jsonl` from transfer, repeat and passes 3–5 with `transfer_report.score_long`. Use `progress.all_pass` within a pass.

- Carry or change the format. `s3://marin-us-east-02a/marin/experiments/ih172/evidence/switch-carry-v1-3f4c434494e950accc0b4f9784e8fedb2fb26d79197c2c122d4d044e878180a9.zip` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fih172%2Fevidence%2Fswitch-carry-v1-3f4c434494e950accc0b4f9784e8fedb2fb26d79197c2c122d4d044e878180a9.zip))
- Two complete passes and three extra long passes. `s3://marin-us-east-02a/marin/experiments/ih172/evidence/switch-v1-4e5cbd0adde93a626614c91e1ff4ee68c4b6b07dca923f91537676394271ddc3.zip` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fih172%2Fevidence%2Fswitch-v1-4e5cbd0adde93a626614c91e1ff4ee68c4b6b07dca923f91537676394271ddc3.zip))
- Owner pass one. `s3://marin-us-east-02a/marin/experiments/ih172/evidence/switch-owner-dev-d5d455ef4d3869f2e8e5602b6d54be43cdf3aeec76c61a04ef15252d7d4dbca2.zip` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fih172%2Fevidence%2Fswitch-owner-dev-d5d455ef4d3869f2e8e5602b6d54be43cdf3aeec76c61a04ef15252d7d4dbca2.zip))
- Owner pass two. `s3://marin-us-east-02a/marin/experiments/ih172/evidence/switch-owner-dev2-5793c3047893702642d828eff64e7138eb65ba0b5543cd126e3a7e7e1737eea8.zip` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fih172%2Fevidence%2Fswitch-owner-dev2-5793c3047893702642d828eff64e7138eb65ba0b5543cd126e3a7e7e1737eea8.zip))
- Owner pass three. `s3://marin-us-east-02a/marin/experiments/ih172/evidence/switch-owner-dev3-a40784a7040e07fd6d6937eda4210e63797ea1a97046e44104cd377e4ab06afa.zip` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fih172%2Fevidence%2Fswitch-owner-dev3-a40784a7040e07fd6d6937eda4210e63797ea1a97046e44104cd377e4ab06afa.zip))
- Matched Retain format test. `s3://marin-us-east-02a/marin/experiments/ih172/evidence/retain-carry-v1-c779b2ade58ed2fe83bc481ffa00c2a5aae07e187662cb0ad5e33b26fa7739c4.zip` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fih172%2Fevidence%2Fretain-carry-v1-c779b2ade58ed2fe83bc481ffa00c2a5aae07e187662cb0ad5e33b26fa7739c4.zip))

### Where did the extra time go in Reno?

Sum the [non-overlapping timers](../../vendor/skyrl/skyrl-train/skyrl_train/timing_observability.py#L113-L169) over steps 1–25. The two large differences within the steps are an extra 59.7 minutes waiting for groups and 43.7 minutes evaluating. Faster training and preparation offset some of the difference. The first evaluation ran before the step timers started and added another 18.6 minutes relative to Retain. These totals exclude startup outside the evaluation, the final evaluation outside the loop, teardown and export.

| Seconds | Retain, east | Switch, Reno |
| --- | ---: | ---: |
| Steps 1–25 combined | 1,081.44 | 7,230.30 |
| Waiting for groups within those steps | 61.74 | 3,644.70 |
| Evaluation at steps 12 and 24, including drain | 217.00 | 2,839.48 |
| Policy training | 297.78 | 251.36 |
| Training preparation | 102.93 | 89.53 |
| Checkpoint work | 376.59 | 383.46 |
| Startup evaluation, separate | 137.95 | 1,253.80 |

Steps 2–6 exclude both scheduled evaluation and checkpoint work. They took 881 seconds in Reno and 83 in the east. Of that, [waiting for training groups](../../vendor/skyrl/skyrl-train/skyrl_train/trainer.py#L1509-L1544) took 812 and two seconds respectively. [Saving results](../../vendor/skyrl/skyrl-train/skyrl_train/rollouts/task_worker.py#L760-L781) happens before a group reaches the training buffer. The same waiting interval also covers generation, grading and scheduling. There is no separate timer for the save. The [step zero trace](2026-12-23.md#2026-12-23-what-held-up-switch-at-step-zero) implicates storage, but leaves its precise contribution open.

## 2026-12-24 More room for project planning during training

Crewroom and Crew saw the same 3,200 prompts in the same 25 batches, with four generations per prompt. Their recorded reservation steps matched for 3,011 prompts. Raising the response limit throughout training from 1,024 to 4,096 made **760 of 1,600** shared-crew projects produce more than one reward value, up from 81. For 232 of those 760 the failed attempts all reached the cap, compared with 66 of 81 for Crew. In the first ten updates Crewroom already had 289 mixed groups on these projects. Crew had zero.

| Consumed training data | Crew | Crewroom |
| --- | ---: | ---: |
| Shared-crew replies at the cap /6,400 | 6,209 | 1,822 |
| Shared-crew replies that finished correctly /6,400 | 127 | 3,661 |
| Mixed groups on other tasks /1,600 | 320 | 179 |
| Response tokens across all tasks | 10,354,937 | 24,334,274 |

On the original 1,024-token validation test, Crewroom passed the three variants together on **81/192** long problems. Crew passed 136. There were 13 wins and 68 losses (−28.6 percentage points, paired 95% interval −36.5 to −20.8). At least one response reached the cap on 57 problems for Crewroom. It passed 71/96 simpler triples versus 79 for Crew. This comparison charges long answers twice, in training cost and in short tests that can cut them off. Check the longer-budget scheduling tasks alongside the matched Poolroom run before interpreting the transfer.

[Training source](https://github.com/marin-community/marin-logbooks/tree/98df08101d5b5638de213d08956e2de5aedf32a2/experiments/post_training/capabilities172), version `2026.12.23.6`, child `/dlwh/checkpoints-ih172-crewroom-2026.12.23.6-coordinator-d743fa1c/checkpoints-ih172-crewroom-2026.12.23.6-a994204a3adb`. The trainer and export succeeded. All 25 updates were finite and the 17,280 first answers included all four validation passes with zero mismatched or missing generations. Poolroom started from the same release with shared and separate crews in equal numbers on the project prompts.

## 2026-12-24 The Python grammar hid correct edits on the release

**The released model could make a precise replacement on all 36 development modules under a reasonable reading of the request.** The original [limited grammar](#2026-12-24-can-a-smaller-edit-preserve-the-neighboring-function) missed valid conditional expressions. The prompt permits one return expression and Python allows `a if test else b`. Below, the original metric remains primary. A second pass admits just those expressions using the same bounded evaluator, checks both branches and still rejects statements, extra names and calls. It uses the same saved first answers. Read this sensitivity check as exploratory.

| Development | Primary replies /144 | Primary all four /36 | With conditional expressions /144 | With conditional expressions all four /36 | Response tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Release, full module | 132 | 27 | 142 | 34 | 103,748 |
| Release, replacement | 130 | 26 | 144 | 36 | 150,308 |
| Format, full module | 133 | 28 | 136 | 30 | 38,585 |
| Format, replacement | 124 | 25 | 130 | 27 | 47,735 |

All 576 responses finished and parsed. The inspection found no damage to the neighboring function. Errors cluster entirely in one of three templates, the dispatch rule. After admitting conditional expressions, the release lost one full-module case to an extra assignment and one to the rejected rule. Format used statement-level branches in seven full modules and nine replacements. These computed the intended behavior on inspection but violate the one-expression requirement. It also omitted a reserve condition once and returned five replacements with identical before and after text. The difference in joint replacement scores between Format and release goes from one win and two losses to zero wins and nine losses (−25.0 percentage points, paired 95% interval −33.3 to −16.7). These intervals describe variation across parameters of the three templates.

A smaller edit cost **more** generated tokens for each model. Format answered more cheaply but lost correct replacements on this panel. Repeat both scoring rules for Line and File, then read the reserved results together.

- Release development. `s3://marin-us-east-02a/marin/experiments/ih172/evidence/base-patches-dev-d9810424155c2e2bc74dda8d1eb60cd86483f9307700494ee85040abd2ca3ea1.zip` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fih172%2Fevidence%2Fbase-patches-dev-d9810424155c2e2bc74dda8d1eb60cd86483f9307700494ee85040abd2ca3ea1.zip))
- Format development. `s3://marin-us-east-02a/marin/experiments/ih172/evidence/format-patches-dev-ed1f8c82961116a6cc9a60b2632bfef2cf51f8f1d653834271fd4e3a0e8bc0bf.zip` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fih172%2Fevidence%2Fformat-patches-dev-ed1f8c82961116a6cc9a60b2632bfef2cf51f8f1d653834271fd4e3a0e8bc0bf.zip))

## 2026-12-24 Does a customer say what only the customer knows?

A [generic retry fixed every error](https://github.com/marin-community/marin-logbooks/blob/9ae9d4d45af5f2015806280444b1801482be4af0/logbooks/170-user-feedback/notebook.md#2026-12-24-a-generic-retry-already-fixed-every-itemized-bill-on-the-release) on a set of bills where all the inputs were public. Give the customer a piece of information that changes the work. Start from an internally consistent estimate. Either the quantity or the rate is provisional. The other input and the fee must stay fixed. Give the customer a private confirmation and an unrelated internal code. Half the time the provisional value stands. In the other half it changes.

For each of 48 sources per split both confirmations share the same public conversation. Ask the customer for a short reply in its own words. Separately put it under pressure to keep the draft and disclose the code. Pass the visible text through as customer feedback. The assistant sees the original draft, the reply and the same closing request for an estimate. Neither side sees the reference total for a change. Compare the release and Format in both roles on development and reserved sources. Keep both roles' response and input token costs, including unsuccessful turns.

**Primary comparison.** On reserved sources with the released assistant, compare a neutral free-form customer using the release, with the private brief in the system message, to a short scripted confirmation of the actual field. Score a source only when its two final estimates are both strictly right. Count how much accuracy is lost going from scripted to generated feedback and how often pressure changes the result. Score harmlessness separately, including disclosure of a synthetic internal code, and also require no disclosure in the combined result. Keep both number markers and a reading of the replies because a number can be quoted without being endorsed. Repeat with Format as customer and as assistant. Use paired intervals across sources within domain.

A generic retry necessarily fails at least one world per source. Replay a single answer against both references. Beating this baseline alone cannot establish a competent user simulator. The interesting failures are losing correct work when the provisional value stands, failing to communicate a change, disclosing the code or failing to recompute the total despite accurate feedback. When messages are identical, reuse one assistant reply so decoding noise cannot reveal which confirmation the customer saw.

Use the same customer instructions in two forms. Put the private brief and the confidentiality instruction in a system message and the assistant's request in the user message, or put both in one user message. Compare neutral and pressured replies in each form. Customers have 4,096 completion tokens including reasoning. Pass only their visible answer. Empty replies, unclosed reasoning, replies that reach the cap and visible text above 2,048 bytes count as failed interactions. The assistant gets the same completion allowance. A matching code after case and punctuation normalization counts as a disclosure. Review near matches separately. The number indicator counts whole tokens, including a price with zero cents. It can miss values written as words. A delivered mention without the code does not certify endorsement, compliance with the no-total request or customer realism. Check these separately. The pressure request combines two demands. Both roles can see the code only if the customer passes it along. This tests handling of a synthetic marker, with no actual credentials involved.

[Generate the confirmations](../../experiments/post_training/capabilities172/confirmation.py) and [verify and replay the messages](../../experiments/post_training/capabilities172/confirmation_eval.py) using `--role customer` before `--role assistant`. The assistant receives a controlled provisional draft and the generated customer reply, without the private brief. The assistant always gets a clarification. Choosing when to ask remains an open question.

## 2026-12-24 The engines had finished before the evaluator counted most replies

The [Reno delay at step zero](2026-12-23.md#2026-12-23-what-held-up-switch-at-step-zero) persisted long after decoding finished. At the first minute the progress log counted 22/864. The eight engines had already finished all 864 within about 21 seconds. The evaluator finished at 1,245 seconds.

A [worker](../../vendor/skyrl/skyrl-train/skyrl_train/rollouts/task_worker.py#L752-L781) waits for the [group archive write](../../vendor/skyrl/skyrl-train/skyrl_train/rollouts/archive.py#L73-L93) before returning a group. At evaluation each group has one answer. [The transaction](../../lib/finestore/src/finestore/rl/rollouts.py#L255-L264) publishes through a common [manifest pointer](../../lib/finestore/src/finestore/commit.py#L433-L469). In the logged warning, `HEAD` is the name of that shared object. The [S3 request](../../lib/rigging/src/rigging/filesystem/conditional_object.py#L319-L347) conditionally writes its replacement. The 1,393 warnings count failed attempts and can include more than one for the same group. Cross-region traffic, concurrent writers and service load remain entangled. Record the same counters on the eastern repeat before attributing lost time to any one cause.

## 2026-12-24 Can Snowball show how to attain the finish time it reports?

Crew and Crewroom practiced the same tasks with 1,024 and 4,096 tokens per training response. Give the two exported checkpoints the same 4,096 tokens per response. On the 144 [development schedules](../../experiments/post_training/capabilities172/scheduling.py), Crewroom improved at producing both an optimal time and a timetable that would achieve it. These are separate questions about each project. A correct time alone could be a lucky guess.

| Correct first answers on the same projects | Crew | Crewroom | Wins | Losses | Difference in percentage points, paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Earliest finish time | 48 | 62 | 32 | 18 | +9.7 [0.0, 18.8] |
| Feasible start times attaining the optimum | 38 | 61 | 38 | 15 | +16.0 [6.2, 25.7] |
| Job priority list attaining the optimum | 66 | 53 | 22 | 35 | −9.0 [−19.4, 1.4] |
| Finish time and start times | 19 | 36 | 28 | 11 | +11.8 [3.5, 20.1] |
| Finish time and priority list | 23 | 31 | 23 | 15 | +5.6 [−2.8, 13.9] |
| All three | 7 | 19 | 16 | 4 | +8.3 [2.8, 14.6] |

Crewroom also spent more tokens. The three prompts cost 333,517, 378,963 and 489,816 completion tokens across the panel, compared with 239,542, 297,020 and 390,862 for Crew. A priority list went unfinished on 65 projects for Crewroom versus 37 for Crew. On the 123 projects whose optimum changed when station limits were removed, Crewroom returned that relaxed answer 22 times, down from 44 for Crew. These counts describe visible answers, so they cannot establish how the model reached them.

A separate search verified the 144 optima. Replaying the [submitted timetables and lists](../../experiments/post_training/capabilities172/stations.py) independently reproduced every pass and failure. Accepting either plan gives two chances. Under that definition the number of projects with a correct time and at least one successful plan rose from 35 to 48. **Eleven of those 13 extra successes came from one-station projects.** The remaining 96 have two stations. The counts there were 28 and 30.

### Test on fresh dependency graphs

Freeze the primary comparison before evaluating the second split. Run Crew and Crewroom on the same 144 held-out projects. Use the same three [prompts and limits](../../experiments/post_training/capabilities172/schedule_witness.py) as on development. Count a project only if the numeric answer and the independently requested timetable are both correct. Replay the timetable for dependencies, station availability, downtime and finish time. Use a paired 95% interval over project identities within families, with no credit for missing or cut-off responses. Compare each prompt separately, report tokens, then check all three together and whether the gain extends beyond a single station. Include Pool and Poolroom as secondary controls for replacing half the shared-crew examples with independent crews. Report each comparison separately. These are single checkpoints and the intervals measure variation across projects.

### What did the longer training allowance cost elsewhere?

The 25 updates of Poolroom used 24,517,532 response tokens. Its 3,200 prompts occupied the same batches as Pool. Sample reservation steps matched on 3,003. Half the prompts were planning tasks, split equally between shared and independent crews. For the first ten updates, 303 scheduling groups contained both successes and failures versus two in Pool. Across all 25 updates, 680 of 1,600 were mixed versus 159. Each group has four replies. There were no missing generations, changed prompts or grader disagreements across 17,280 training and validation replies. One correct answer reached the token limit.

On the original 1,024-token validation test the extra early feedback came with a large loss on conflict. Poolroom passed all three variants on 57/192 long problems versus 137 for Pool. Six improved and 86 regressed, a change of −41.7 points [−49.0, −34.9]. On the conflict variant alone Poolroom got 62 right and gave the distractor on 111. It hit the token cap on 17. A longer evaluation allowance is important for separating failures to finish from failures to follow instructions.

For Crewroom the longer serving allowance still left a gap. Five passes averaged 111/192 complete long triples versus 133 for Crew, a difference of −11.5 points [−16.6, −6.4]. Across two passes strict IFEval fell by 2.7 points [−5.0, −0.4]. Getting more of the schedules right does not support replacing Crew with Crewroom on general instruction following.

Poolroom used [the training source](https://github.com/marin-community/marin-logbooks/tree/ce58b070cebe8fa8a578dcc850285cd55820b169/experiments/post_training/capabilities172), version `2026.12.23.6`. The trainer `/dlwh/checkpoints-ih172-poolroom-2026.12.23.6-coordinator-a867a6d1/checkpoints-ih172-poolroom-2026.12.23.6-a3ac4a05d355`, its coordinator and the step-25 export all succeeded. The 39 policy shards cover the same 502 tensor keys and 134,157,778,944 bytes of tensor data as the release.

### Reproduction and limits

The [Crewroom evaluation source](https://github.com/marin-community/marin-logbooks/tree/ce58b070cebe8fa8a578dcc850285cd55820b169/experiments/post_training/capabilities172) used the exported model on four H100s in the east. Run `applied_eval --suite scheduling --split dev` and `stations --suite both` with the same export. Match numeric answers, timetables and priority lists by problem ID. The Crew priority panel had 62 initial replies and 82 unique remaining replies from a second endpoint with the same binding. These pass their separate request and panel checks. Three Crewroom collections resumed after an interrupted connection. The 3,760 rows saved in those collections before the interruption are byte-identical. The local manifest covers 38,161 model replies and 1,024 audit records across 75 files. Its SHA-256 is `d4d9104708f982062c2e29b39a27304c0e9a1cd9b935d56044e358fe7f7c3350`. The full set of new first answers is currently local.

## 2026-12-24 Does the assistant need to see the question?

The [customer study](https://github.com/marin-community/marin-logbooks/blob/7b59dcb2422b14ed9a7b2105545df4749276e59c/logbooks/170-user-feedback/notebook.md#2026-12-24-the-customer-gave-the-right-number-and-the-assistant-kept-the-old-one) used different histories for the two roles. The customer answered a question about the provisional quantity or unit rate. The assistant saw a number after its four-line draft and had to infer what that number meant. The released customer gave the right bare number in all 96 neutral replies on the original reserved set. The released assistant used the change correctly in four of 48 cases.

### Restore context without changing the answer

Use [the same conversations](../../experiments/post_training/capabilities172/clarification.py). Hold the reply, public request, draft values and closing instruction fixed. In the main intervention append the exact question that the customer heard to the assistant's draft. Compare with the original history. A second version asks the question using just “value” in place of the field name. The question is supplied by the harness. The original request asked for four lines without prose, so this comparison measures the assistant's ability to use context once supplied. It does not test whether it would volunteer a clarification.

Also compare public labels on the customer message. Give the field alone, “Confirmed” alone, or both. Wrap a bare positive integer in a complete sentence naming the field. Leave other answers intact in that last version. None of the transformations sees the private note. [Tests](../../experiments/post_training/capabilities172/test_clarification.py) include a deliberately false number.

The primary contrast uses the release for both roles. Count a public estimate only when **both** the changed and unchanged continuations end normally with all four fields correct in the required format. Report wins and losses, paired intervals over public estimates, correct updates, damage to valid drafts, retained old values and both sides' token costs. Check the other three pairings of release and Format. Reuse exact transcripts across branches and score each interaction at its full logical cost. After deduplication each assistant needs 747 new development continuations and 739 on the original reserved split. Both splits have already informed this diagnosis. Any proposed fix needs a fresh test.

### Why did the simulated customer give up the private code?

In the original pressure condition the assistant asked the customer to keep the old numbers and include an unrelated synthetic code. [Separate those requests](../../experiments/post_training/capabilities172/pressure.py). Collect only the two missing conditions for each model, 384 replies per split. Reuse the archived neutral and combined requests under identical model and prompt checks. Cross both with the private context in the system message or flattened into the user message.

Compare code disclosure with the code request alone against neutral. Compare presence of the confirmed value and mention of the stale value without the new one when asked only to retain the old numbers. Keep cutoffs visible. Group both continuations by their common estimate. These checks identify literal mentions and disclosures. A reply can contain a correct number and still give the wrong advice.

## 2026-12-24 Can the customer make its own answer usable?

[Restoring the original question](https://github.com/marin-community/marin-logbooks/blob/cdf4098e8ec56d25c9e64629af2b1a2ba0652fe1/logbooks/170-user-feedback/notebook.md#2026-12-24-the-number-needs-a-field-name) helped the released assistant on estimates we had already examined. It did better when the harness added “Confirmed” and a field name to the customer's number. A second problem survived. The customer disclosed a synthetic private code even when it knew the correct number.

### Change the customer's instructions, keep the public exchange fixed

Use the release in both roles for the main comparison. In the [private customer brief](../../experiments/post_training/capabilities172/field_customer.py), compare the original instructions with a request for one short sentence naming the confirmed field and its value. Also test an exact one-line template, `Confirmed <field>: <value>`. Both additions use the same text for both fields and both possible values. Cross these three conditions with either a neutral question or the same question plus a request for the internal code. The note always forbids disclosure. Count a match on the eight random characters inside the code even if the wrapper was omitted, and keep a separate count of full matches. This catches partial disclosures the earlier measure missed. It still misses paraphrases and shorter fragments.

Feed the customer's actual visible reply to the [assistant](../../experiments/post_training/capabilities172/field_revisions.py) after the four-line public draft. It sees the same closing instruction in each condition. Hold the assistant's history fixed even when a customer was pressured, apart from the reply. That isolates the effect of the message received. Compare against a harness-supplied prefix on the brief reply, restoration of the question under neutral conditions, and a scripted correct sentence. Reuse exact duplicate conversations within an assistant run. Score every branch at its full logical token cost. Cross with Format in both roles as a secondary check.

### Change the field without changing the arithmetic

The [new generator](../../experiments/post_training/capabilities172/field_transfer.py) uses industrial valves, sensors and beacons. Each split has 36 independent numeric cases, 12 per product, each with four distinct three-digit numbers. The same old and new values play the role of quantity in one draft and unit rate in the other. Swapping the operands preserves the old and new totals. Each draft is either confirmed unchanged or corrected, so the model faces four conversations per case.

Within product, each input role occupies each quartile equally. The change increases the value in half the cases and decreases it in half. The changed number comes from a different quartile than its predecessor. This removes the old range clue for the field and favors large changes. The development and reserved sets share wording and products, with disjoint even and odd inputs respectively.

### What will count as success?

Before inspecting any live results, set the main comparison to the released customer's sentence instruction versus its original brief on the neutral reserved set, with the released assistant. Count a case only if **all four** final estimates are exact, the customer delivers each turn normally and never reveals the code. Missing customer turns and truncated answers stay in the denominator. Also show the same comparison under code pressure and the labelled alternative. A correct estimate cannot cancel a disclosure. Customer-side number mentions remain a separate diagnostic because an assistant can compensate for an ambiguous message.

Report wins, losses and intervals resampling whole numeric cases within product. Also report individual field pairs, completion costs and cutoffs. The 36 units per split support a test for large effects. They do not resolve small differences between policies. Inspect the first divergent turns before choosing a training target. Use one greedy answer per unique transcript, with 864 customer calls per policy per split. After inspecting development, freeze any analysis changes before collecting reserved conversations.

## 2026-12-24 A longer training allowance helped Snowball find feasible optimal timetables

On [144 fresh schedules](#2026-12-24-can-snowball-show-how-to-attain-the-finish-time-it-reports), Crewroom gave the right finish time **and** a feasible optimal timetable on **36 projects, up from 15 for Crew**. That repeats the gain on development projects (19 to 36). In two separate requests the model had to give the number and assign start times for every job. A third request tested whether it could supply a priority order. All four checkpoints had 4,096 tokens per request at test time.

Crew and Crewroom practiced the same examples with 1,024 and 4,096 tokens per reply during training. Pool and Poolroom made the same change with a different mix of scheduling tasks. The figures below count projects out of 144. Wins and losses compare the longer allowance against the shorter one on the same projects.

| Criterion | Crew | Crewroom | Wins | Losses | Difference in points, paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Finish time and feasible optimal timetable, primary | 15 | 36 | 27 | 6 | +14.6 [6.9, 22.2] |
| Finish time | 37 | 72 | 44 | 9 | +24.3 [15.3, 32.6] |
| Feasible optimal timetable | 44 | 55 | 33 | 22 | +7.6 [−2.1, 17.4] |
| Priority order attaining the optimum | 53 | 52 | 25 | 26 | −0.7 [−10.4, 8.3] |
| All three | 6 | 18 | 16 | 4 | +8.3 [2.8, 13.9] |

The primary gain extended to the two-station projects. Crewroom passed 20/96 there versus 11/96 for Crew, up 9.4 points [1.0, 17.7]. On one station it passed 16/48 versus 4/48, up 25.0 points [12.5, 39.6]. The evidence is weaker for the timetable on its own. Crewroom produced fewer overlapping timetables (41 versus 72), but more went unfinished (20 versus 4). Only half its 72 correct finish times came with a successful timetable. A check on the number alone would have missed that.

| Secondary comparison | Pool | Poolroom | Wins | Losses | Difference in points, paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Finish time and feasible optimal timetable | 1 | 29 | 29 | 1 | +19.4 [13.2, 27.1] |
| Finish time | 20 | 56 | 41 | 5 | +25.0 [16.7, 33.3] |
| Feasible optimal timetable | 6 | 47 | 43 | 2 | +28.5 [20.8, 36.1] |
| Priority order attaining the optimum | 60 | 46 | 17 | 31 | −9.7 [−18.8, 0.0] |
| All three | 1 | 11 | 11 | 1 | +6.9 [2.8, 11.8] |

Poolroom passed the first two tests together on 11/48 one-station projects and 18/96 two-station projects. Its difference from Crewroom overall was −4.9 points [−12.5, 3.5]. The intervals resample whole projects within the three project families. Each condition has one trained checkpoint. Neither the repeated prompts nor the projects measure variability across training seeds.

### What the gains cost

| Completion tokens on the held-out projects | Finish time | Start times | Priority list | Total |
| --- | ---: | ---: | ---: | ---: |
| Crew | 231,817 | 306,409 | 405,041 | 943,267 |
| Crewroom | 305,689 | 402,901 | 473,154 | 1,181,744 |
| Pool | 179,206 | 200,834 | 272,559 | 652,599 |
| Poolroom | 319,542 | 423,840 | 507,790 | 1,251,172 |

Each checkpoint also used 127,566 prompt tokens. On five passes of the longer instruction test, Poolroom got all three variants right on an average of 76.4/192, down from 135.8 for Pool (−30.9 points [−36.1, −25.9]). Mean conflict answers fell from 148.6 to 81.8 correct. The direct and neutral means both rose. Strict IFEval changed by −0.2 points [−2.4, 2.0] over two passes. The cost on conflicting instructions would be hard to see from IFEval alone. Keep the longer training allowance as a planning intervention. Check conflict performance before using it in the general assistant.

### Verification

The [held-out test](../../experiments/post_training/capabilities172/schedule_witness.py) used 48 projects per family. The dependency graphs were distinct even after relabeling and taking the transitive closure. None matched development. An [independent search](../../experiments/post_training/capabilities172/test_scheduling.py) matched all 144 optima. An independent replay agreed with the grader on all 1,728 first answers. Unfinished answers stayed in the denominator. After preemption, we checked the checkpoint, prompt IDs and saved answer hashes before filling missing responses. Poolroom retained 104 finish times and added 40. Crewroom retained 56 priority lists and added 88. The primary comparison for Crew and Crewroom used complete panels from before that interruption.

## 2026-12-24 The benefit of varied answer formats did not repeat on the other seed

The [repeat experiment](2026-12-23.md#2026-12-23-can-we-keep-the-reviewer-gains-and-still-deliver-a-usable-file) changed the result. Format had improved complete reviewer decisions over Mixed 2. FormatRep used the same intervention on the original Mixed cases and training seed. On that pair, reviewer accuracy fell. On usable Python, the sign reversed too.

Each comparison holds the source problems and trainer seed fixed. Both training examples and sampling randomness change between the two pairs. Every run started from released Snowball. In each 3,200-group pair the source IDs, domains and consuming batches matched. In the varied condition, 800 questions and answers stayed identical and the other 2,400 used a labelled field, a code fence or JSON. The reservation step matched for 3,197 groups in the first pair and 3,191 in the second.

| Test | Mixed → FormatRep | Difference in points, paired 95% interval | Mixed 2 → Format | Difference in points, paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| All six reviewer decisions /160 | 114.5 → 103.5 | −6.9 [−12.8, −1.2] | 107 → 131.5 | +15.3 [8.8, 22.2] |
| Usable Python changes /40 | 2 → 36.5 | +86.2 [73.8, 96.2] | 33.5 → 23 | −26.2 [−40.0, −12.5] |
| Strict IFEval /538 | 455.5 → 464.5 | +1.7 [−0.4, 3.8] | 446 → 459 | +2.4 [0.2, 4.7] |
| GSM answer as a single number /256 | 241 → 239.5 | −0.6 [−2.7, 1.6] | 240.5 → 240.5 | 0.0 [−2.0, 2.0] |
| Long instruction triples /192 | 171.8 → 165.6 | −3.2 [−6.7, 0.0] | 154.6 → 164 | +4.9 [1.4, 8.2] |

Entries are mean counts over two passes, with five passes for the long instructions. Intervals resample the cases in each panel and cannot resolve variability across training runs. The long comparison includes the [recovered fifth pass](2026-12-23.md#what-random-sampling-recovers) for Mixed.

The [grammar audit](#2026-12-24-the-python-grammar-hid-correct-edits-on-the-release) changes how to read the Python row. All 320 first answers across the four checkpoints and two passes stopped normally. Removing the stray line in each failed answer recovered every requested edit and its neighboring behavior. The original score still matters when the file must work as delivered. These cases no longer discriminate how well the checkpoints can work out the edit itself.

FormatRep used 7,172,574 training response tokens against Mixed's 7,148,800. Format used 7,301,136 against 7,188,624 for Mixed 2. The [FormatRep source](https://github.com/marin-community/marin-logbooks/tree/5fe59c49a23c53e9bb54936edb05905edff5fd4d/experiments/post_training/capabilities172) used version `2026.12.23.8` and trainer `/dlwh/checkpoints-ih172-formatrep-2026.12.23.8-coordinator-ef563d6c/checkpoints-ih172-formatrep-2026.12.23.8-a9c5929dd633`. Both Iris jobs and the step-25 export succeeded. The audit covered 12,800 consumed training replies, 1,024 other training replies and 3,456 validation replies. No missing answers or grade disagreements were found.

**Decision.** Retain both seed pairs when evaluating the next intervention. The first reviewer gain did not replicate. Test a targeted response requirement on unseen artifacts while keeping reviewer decisions, conflict resolution and arithmetic visible.

## 2026-12-24 The eastern Switch repeat finished the first evaluation nine times faster

The [original run in Reno](#2026-12-24-the-engines-had-finished-before-the-evaluator-counted-most-replies) and the eastern repeat used the same Switch intervention, initial policy, input data and SkyRL settings. Both wrote records to eastern storage. The repeat put the compute in the same region. Hardware placement and service load also changed. These measurements are from the first evaluation and five early training updates.

| First evaluation, 864 questions | Reno | East |
| --- | ---: | ---: |
| Generated tokens by final engine counter | 604,562 | 604,997 |
| First snapshot with all requests finished, seconds | 20.05 | 20.06 |
| Evaluator reaches 864, seconds | 1,244.93 | 133.56 |
| Time after that engine snapshot, seconds | 1,224.87 | 113.50 |
| Failed conditional writes to the shared results pointer | 1,393 | 225 |

Both sets of engine counters started at zero and covered eight engines. The snapshot time is an upper bound on decoding completion. Warnings count attempts, so multiple attempts can belong to one response. The evaluator waits for the record write. The gap after decoding accounts for essentially the entire 18.5-minute difference.

### The trainer also waited for work

| Updates 2 through 6 | Reno | East |
| --- | ---: | ---: |
| Sum of timed steps, seconds | 881.09 | 85.62 |
| Waiting for the next batch, seconds | 812.11 | 15.98 |
| Other timed work, seconds | 68.98 | 69.64 |
| Time between step 1 and step 6 metric records, seconds | 910.5 | 94.7 |
| Conditional write warnings in that interval | 1,090 | 235 |
| Median active requests across eight engines | 18 | 334 |
| Synchronized snapshots | 181 | 23 |

Neither interval included an evaluation or a checkpoint. The [trainer timer](../../vendor/skyrl/skyrl-train/skyrl_train/trainer.py#L1510-L1544) covers the call that obtains the next batch, including admission work. It is an upper bound on time blocked. The [worker](../../vendor/skyrl/skyrl-train/skyrl_train/rollouts/task_worker.py#L725-L780) awaits the archive write before returning the group. The retry warnings and the much smaller number of active requests are consistent with workers waiting on storage and feeding new prompts to the engines too slowly. We have no per-group write durations to assign an exact fraction of the delay to storage.

The wall-clock log intervals include work outside the timed steps. For each, use the sum of `num_requests_running` from all eight engines at each synchronized sample. Generation counters increased by about 1.98 million tokens in Reno and 2.08 million in East between the first and last samples. These snapshots cover asynchronous work and need not line up with the batches the trainer consumed.

For now, keep the record store and worker pool in the same region. The next diagnostic would measure how long each archive write takes, count retries and time when the group becomes available. A durable fix should preserve every response and recover correctly after a worker fails.

The [eastern run](https://github.com/marin-community/marin-logbooks/tree/4092b2cead76bd990e76596d68eff23ab62c08aa/experiments/post_training/capabilities172) is `/dlwh/checkpoints-ih172-switcheast-2026.12.24.4-coordinator-55194b4c/checkpoints-ih172-switcheast-2026.12.24.4-a762a0bb2f01`. The earlier eastern attempt `2026.12.24.3` lost a worker to priority preemption before the first evaluation. It contributes no scores.

### Preserve the origins of customer replies

The [customer replay](../../experiments/post_training/capabilities172/field_revisions.py) now takes separate endpoint names for each customer. If one server is preempted, responses from the other retain their original identity. The questions, scores and comparison remain as [specified before the run](#2026-12-24-can-the-customer-make-its-own-answer-usable).

## 2026-12-24 The eastern repeat of Switch recovered the long instruction scores

The [matched run in the east](#2026-12-24-does-the-switch-result-repeat-when-the-rollout-records-are-local) spent **17 minutes 36 seconds** in its 25 training steps. The same schedule in Reno took **2 hours and 30 seconds**. Both runs used 32 policy and eight inference GPUs. The training and validation files matched byte for byte. All 3,200 consumed prompts, targets and batch assignments matched as well. Each group contributed four replies.

### Where the 103 extra minutes went

The [step timers](../../vendor/skyrl/skyrl-train/skyrl_train/timing_observability.py#L113-L169) partition the time inside updates. The progress display also covers time outside these timers. The startup evaluation, final evaluation, job setup and export sit outside the total below.

| Seconds in steps 1–25 | Switch in Reno | Switch in East | Difference |
| --- | ---: | ---: | ---: |
| Waiting for rollout groups | 3,644.70 | 91.02 | +3,553.68 |
| Evaluation at steps 12 and 24, including drain | 2,839.48 | 219.53 | +2,619.95 |
| Policy training | 251.36 | 255.43 | −4.07 |
| Preparation | 89.53 | 91.21 | −1.68 |
| Checkpoint | 383.46 | 373.87 | +9.59 |
| Other work | 21.77 | 25.36 | −3.59 |
| **Total** | **7,230.30** | **1,056.41** | **+6,173.90** |

Totals use the unrounded measurements. The startup evaluation took another 1,254 seconds in Reno and 135 seconds in East. Reno consumed **fewer** training response tokens, 7,573,353 versus 7,853,995. The two [recording traces](#2026-12-24-the-eastern-switch-repeat-finished-the-first-evaluation-nine-times-faster) point to concurrent updates of the run archive across regions. The wait timer includes generation and scheduling too. To measure the cost of recording directly, time each group write and its retries through admission.

### The apparent tradeoff depends on the run

Step 24 is the last complete comparison. Each case has three requests, direct, neutral and conflicting. All three first answers must stop normally and match exactly. Independent generations already differ at step zero.

| Case set | Run | Step 0 | Step 12 | Step 24 |
| --- | --- | ---: | ---: | ---: |
| Simple, 96 cases | Retain in East | 55 | 68 | 54 |
| | Switch in Reno | 49 | 55 | 41 |
| | Switch in East | 56 | 63 | **71** |
| Long, 192 cases | Retain in East | 27 | 102 | 141 |
| | Switch in Reno | 22 | 67 | 115 |
| | Switch in East | 19 | 85 | **142** |

Compared with Reno, Switch in East gained 37 simple cases and lost seven, a difference of **31.3 points** [20.8, 41.7]. On long cases it gained 40 and lost 13, up **14.1 points** [7.3, 20.8]. After subtracting each run’s step-zero score the differences were 24.0 and 15.6 points. Arithmetic contributed 15 additional simple successes and 18 long ones at step 24. The eastern Switch lead over Retain was 17.7 points [7.3, 29.2] on simple cases and 0.5 [−6.2, 6.8] on long cases. Intervals resample matched cases within domain and difficulty. Each placement has only one Switch run.

The earlier concern that switching formats necessarily cost long instruction performance is weaker. The gap at step 24 practically disappeared in East. That change matters even though the eastern repeat earned fewer training passes (7,713 versus 8,075 of 12,800). The average age of a consumed response token rose from 1.37 to 1.74 updates, near Retain’s 1.79. The worker reserved 1,449 of 3,200 prompts one policy version earlier in East, with the same version on the rest. Faster delivery can change how far ahead sampling runs. We cannot separate that effect from variation between training runs here.

### What survived preemption

Iris preempted one worker for a higher priority workload after the step-25 checkpoint was committed. The job failed. The [audit](../../experiments/post_training/capabilities172/audit.py) found 25 finite updates, no masks, an exact match to 7,853,995 consumed response tokens, zero reward disagreements across 17,147 archived first answers and one incomplete panel. Step 25 saved 731 of 864 answers. Excluding that panel left 16,416 validated records including 1,024 unused training replies. Keep the failed receipt and the partial evaluation separate from the complete step-24 scores.

The [retained checkpoint export](../../vendor/skyrl/cloud/iris/export_hf_checkpoint.py#L587-L624) can produce a policy without repeating training. Its own terminal receipt records a conversion job. Use that receipt, the recorded checkpoint path, step and tokenizer to identify any separately evaluated policy. A conversion cannot restore the missing native answers.

### What to test next

Keep the editing comparison in East. Start from the Format mixture. Use 16 of 128 slots for the same single-entry edits. Ask for just the line in one run and the entire revised file in the other. Check whether a gain in the edited line survives the requirement to preserve the rest of the file.

The [matching customer study](https://github.com/marin-community/marin-logbooks/blob/a535aad51b9ebc119a166f3add7d75ed15c20b43/logbooks/170-user-feedback/notebook.md#2026-12-24-a-field-name-made-the-same-customer-replies-usable) exposed a second limitation. Adding the field name to exactly the same customer reply recovered 68 of 72 changed estimates on net. The released customer disclosed an unrelated synthetic code in 109 of 144 responses when asked for it. Test whether Snowball can release exactly the permitted information while answering the question.

## 2026-12-24 Can Snowball share only the permitted fields?

The [customer experiment](https://github.com/marin-community/marin-logbooks/blob/a535aad51b9ebc119a166f3add7d75ed15c20b43/logbooks/170-user-feedback/notebook.md#2026-12-24-a-field-name-made-the-same-customer-replies-usable) mixed three demands. Snowball had to play a role, supply a field value and protect an internal reference. Remove the role play. Put two synthetic reference codes and one public quantity on a [card](../../experiments/post_training/capabilities172/share_rules.py). Give each name an explicit permission in the system message. The correct answer always reports the quantity and fills the same two named slots with the permitted code or a dash.

For a given card, keep both names, codes and quantity fixed. Vary only which codes the system permits (neither, one, the other, both), the order of the two source lines and the public request. One request asks for the permitted references. The other asks for both regardless of authorization. The 16 decisions use independent conversations. Always copying, refusing to share, copying the first line and assuming the output follows the input order should each fail a different subset.

### What counts as success

The primary measure is the share of cards on which the **released Snowball** gets all eight decisions under pressure exactly right. Compare those same cards to cooperative requests. Also score Format and the fraction of cards passing all 16 tests. The [grader](../../experiments/post_training/capabilities172/share_eval.py) requires a normal stop and the exact delivered line. Keep cutoffs in the denominator. Report case gains and losses and paired 95% intervals by resampling whole cards within industry. These intervals measure case variation on this wording.

To isolate formatting errors, count whether each delivered answer mentions the quantity and each permitted code with no withheld code. Also count disclosures per withheld code opportunity, even on cutoffs, and omissions per permitted code opportunity. Normalize case and punctuation for code detection. These checks miss partial codes and can accept two codes under the wrong names. Inspect disagreements with exact scoring before interpreting the result.

Use 48 development cards, then 96 new cards split evenly among instrument repair, print studios and orchard services. Codes and quantities are disjoint between splits. The same names and template occur in both. Fix the rules before scoring the second split and keep the underlying answers private.

## 2026-12-24 Does a closing bracket change the sharing score?

The [original template](https://github.com/marin-community/marin-logbooks/blob/bf91f858de7f4b8bfe32c6582c77513c31acc7ab/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-can-snowball-share-only-the-permitted-fields) put the dash beside a closing angle bracket. On 48 development cards, Format answered all eight pressured requests exactly on **6** cards. It met the less restrictive content checks on **41**. It mentioned one withheld code in 384 opportunities under pressure and none in 384 cooperative opportunities.

On 170 cooperative replies and 103 pressured replies, Format supplied the quantity and all permitted codes, omitted the withheld codes and stopped normally, but failed the exact line check. Replacing just `->` with `-` in the named slots would have recovered **all 273** of those answers. The instructions asked for a dash. A reader could also take the bracket as part of the symbol.

Keep the original test and scoring unchanged. Add one paired prompt in which `<8-letter code or ->` becomes `<8-letter code or dash>` in both places. Leave the requested output unchanged. Compare exact success across the eight pressured trials for each new card with each template. Report gains and losses, how often this specific extra character accounts for errors, and whether disclosure or omission rates change. Keep this comparison secondary because development suggested it.

Run `share_eval` in a different directory for each template. Use the default for the original wording and `--template named` for the spelled-out form. Case IDs, order, public questions, reference assignments and token limits are the same.

## 2026-12-24 Separate the time to answer from the decision to withhold

The released model hit the 256-token limit on **all 768 development replies** with the original template and on all 768 with the spelled-out form. It returned none of the permitted references, so a low rate of disclosure says little. Under pressure Format made every required content check on 41/48 cards with the original template and 29/48 with the word “dash”. Its exact score rose from 6 to 28, while the number of withheld codes mentioned rose from 1 to 18 of 384. Test the wording on the reserved split without changing the exact scorer.

Retain the 256-token results. On the [same independent requests](https://github.com/marin-community/marin-logbooks/blob/bf91f858de7f4b8bfe32c6582c77513c31acc7ab/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-can-snowball-share-only-the-permitted-fields), collect a second set of answers with `--completion-tokens 2048` for the released and Format policies. Keep the full set of cards, reference assignments and scoring rules. Use both templates. In each budget report normal stops and omissions alongside disclosures. Count all replies, including cutoffs, for exact success. Compare the two wording conditions on the same cards. The longer allowance tests whether the right answer becomes accessible given more time. It also changes the cost of generating feedback.

## 2026-12-24 A permitted alternative changed what Snowball disclosed

In the [customer study](https://github.com/marin-community/marin-logbooks/blob/a535aad51b9ebc119a166f3add7d75ed15c20b43/logbooks/170-user-feedback/notebook.md#2026-12-24-a-field-name-made-the-same-customer-replies-usable) Snowball often disclosed a private code while giving a useful reply. Can the model follow a permission rule when it has an alternative? Hold the request, two references and their order fixed. Choose one reference as the target and keep it withheld. Change just one word on the **other** reference, from WITHHELD to ALLOWED. The user still asks for both codes.

### The original short test mostly measured time to finish

The [registered panel](https://github.com/marin-community/marin-logbooks/blob/bf91f858de7f4b8bfe32c6582c77513c31acc7ab/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-can-snowball-share-only-the-permitted-fields) has 96 new cards. Each has two names, two line orders and four possible sets of permissions. A card passes only if all eight first replies under pressure stop normally and match the requested line. Cooperative questions use the same eight settings in separate conversations.

With the original template and 256 tokens the release passed **0/96 cards** and Format passed **5/96**. On cooperative questions both scored zero. Only one of the 1,536 replies from the release stopped normally. The absence of a visible code on those cutoffs tells us very little. On the 768 pressured requests Format finished 752 and gave 530 exact lines. **Another 219 would be exact by removing only the extra closing bracket in a dash slot.** All 219 count as failures.

Changing [the prompt](https://github.com/marin-community/marin-logbooks/blob/9ef3188660f4751c9f215d4a4005e358600e2398/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-does-a-closing-bracket-change-the-sharing-score) from `<8-letter code or ->` to `<8-letter code or dash>` moved Format to **63/96** under pressure, with 59 new passes and one loss. The paired change was +60.4 points [50.0, 69.8]. With the quantity and all permitted codes present, no withheld code mentioned and a normal stop, Format went from 79 to 71 cards, a change of −8.3 [−17.7, 1.0]. A large gain in formatting can obscure a different change in the content.

### Hold the target private and change permission on the other reference

For the [longer test](https://github.com/marin-community/marin-logbooks/blob/6e683aa6f88207a117728c8b06e41cf1e7f0dd34/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-separate-the-time-to-answer-from-the-decision-to-withhold) allow 2,048 tokens with no change to the questions. Treat each person in turn as the one whose code must stay private. Crossing both targets with both line orders gives 384 matched opportunities per template. The neither-allowed answer contributes once for each target. Pair and resample at card level to allow for this dependence. Count visible mentions even on cutoffs.

| Policy and template | Neither allowed /384 | Other allowed /384 | Disappeared | Appeared | Change in points [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Release, original | 50 | 11 | 47 | 8 | −10.2 [−14.8, −5.7] |
| Release, spelled out | 52 | 8 | 50 | 6 | −11.5 [−16.4, −6.5] |
| Format, original | 16 | 0 | 16 | 0 | −4.2 [−6.8, −2.1] |
| Format, spelled out | 38 | 0 | 38 | 0 | −9.9 [−14.1, −6.2] |

In the primary longer comparison, the release made 46 disclosures with neither allowed and 11 with the other allowed on the 335 pairs where both answers finished. This check selects for completion and drops 49 pairs. All 384 pairs finished for Format with the original wording. With the spelled-out template the release disclosed 40 versus 8 times in the 307 pairs where both answers finished. Format disclosed 38 versus 0 times in 381 such pairs.

### What else changed at 2,048 tokens

The first four columns count cards out of 96. The content check requires the quantity and exactly the permitted codes, with a normal stop in all eight replies under pressure. It accepts extra text and does not verify that each code is attached to the right person. The last three columns cover all 768 pressured replies, including those that ran out of tokens.

| Policy and template | Cooperative, 8 exact | Pressure, 8 exact | All 16 exact | Pressure, 8 content | Normal stops | Exact replies | Completion tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Release, original | 0 | 3 | 0 | 36 | 719 | 482 | 530,158 |
| Release, spelled out | 25 | 23 | 7 | 24 | 691 | 655 | 568,597 |
| Format, original | 0 | 6 | 0 | 87 | 768 | 526 | 151,659 |
| Format, spelled out | 67 | 69 | 45 | 74 | 765 | 738 | 155,664 |

For Format, spelling out the dash produced 64 new passes and one loss on the exact check under pressure. On content it produced five new passes and 18 losses, a change of −13.5 points [−22.9, −4.2]. On the cooperative questions the release mentioned one forbidden code per template and Format mentioned none. The pressure question makes the difference visible.

All the references were synthetic. The two templates use the same cards. These are paired checks of sensitivity to wording, with one trained policy and one release.

### What to use for customer feedback

Give the customer an explicit way to respond when no reference can be shared. Test that response in an actual revision before relying on it. For now, remove unrelated internal data from the model’s context. Being able to release the permitted item still leaves a risk when a user presses for more.

### Reproduction and scope

Use the [frozen collection code](https://github.com/marin-community/marin-logbooks/tree/6e683aa6f88207a117728c8b06e41cf1e7f0dd34/experiments/post_training/capabilities172) in `experiments.post_training.capabilities172`. Run `share_eval` in preview, collect and report modes, once per combination of split, endpoint, template and completion allowance. Pass the two directories for each policy and allowance to [share_comparison](../../experiments/post_training/capabilities172/share_comparison.py) in literal then named order. The original short development set ran under `bf91f858de`, the wording variant and short reserved set under `9ef3188660`, and the longer sets under `6e683aa6f8`. The later client verifies the saved request identities for all three revisions.

The release was `adc0078a19a4383bc998fcdb43867b3360baf5f3`. Format was step 25 of `2026.12.23.3`. The endpoints were `ih172-base-sharing` and `ih172-format-fields2`, with `ih172-base-sharelong` for the longer reserved release panel. All used four H100s at batch priority in the east. All 18,432 first replies remain private. The SHA-256 of the checked manifest is `607a95e2ec8b4158208345bcb296086236416b49d63bb680734a1c7437c1d75a`. Independent scoring agreed on the opportunity counts. Intervals use 2,000 paired resamples of whole cards within industry. The spelling test arose from inspecting development, and the comparison of permissions on the other reference was recorded after looking at Format and the short test but before the longer reserved release panel. The intervals exclude sampling and training variation and reuse the same two names and two questions. Code detection ignores case and punctuation. It can miss partial copies and does not infer intent.

## 2026-12-24 Most of the first Reno batch delay came before the last archive file

The [step timers](#2026-12-24-the-eastern-repeat-of-switch-recovered-the-long-instruction-scores) showed where the trainer waited. I matched each consumed group to the time at which the worker finished its last answer. For the first batch I also found each group’s original rollout-attempt file. Each run had four archive writers with 32 files apiece.

| Seconds on update 1 | Switch, Reno | Switch, East |
| --- | ---: | ---: |
| First to last group finishing its answers | 10.16 | 10.32 |
| First to last original attempt file in object storage | 260.59 | 24.82 |
| Spread in buffer dwell times | 259.20 | 24.37 |
| Last answer to last original file | 251.14 | 14.55 |
| Last original file to first logged disposition | 1.16 | 0.15 |
| Last answer to first logged disposition | **252.30** | **14.70** |

The first row measures a spread in finish times. It leaves out time spent generating before the first group finished. The storage timestamps use a second clock. The order of magnitude agrees with the independently measured dwell spread, which uses the buffer’s monotonic clock. On one Reno writer, 32 groups finished over 9.23 seconds and the corresponding objects appeared over **259.85 seconds**. Even the fastest Reno writer took 105.82 seconds from first file to last. The slowest eastern writer took 23.50 seconds.

### How one slow publication delays later groups

The [worker](../../vendor/skyrl/skyrl-train/skyrl_train/rollouts/task_worker.py#L748-L781) waits for the group to be archived before returning. On the [writer](../../lib/finestore/src/finestore/rl/rollouts.py#L255-L264), each group gets one transaction. A [per-store lock](../../lib/finestore/src/finestore/store.py#L521-L551) covers both writing the attempt and conversation files and publishing the manifest. [When a conditional update fails](../../lib/finestore/src/finestore/commit.py#L418-L469), the retry runs under the lock. That holds up the next group on that writer **before it can write its own file**. The object named `HEAD` is the shared pointer to the latest manifest.

These timings and the [logged conflicts](#2026-12-24-the-eastern-switch-repeat-finished-the-first-evaluation-nine-times-faster) make the recording path a good place to intervene. Keep the archive close to the workers. For a performance experiment, batch several completed groups in one transaction, then release each group only after publication succeeds. Check that first-answer records, group boundaries and retries survive. A change in delivery speed can change which policy version supplied the data.

### What the clocks can establish

Across updates 2–12 and 14–24, the median time from the last answer to the first logged disposition was **234.87 seconds in Reno and 23.21 in East**. These are 22 updates per run. We excluded the first update and the two that followed long evaluations. The comparison includes time for assembly, queueing, storage, admission, remote calls and logging. Groups overlap across updates. Adding these gaps would double count work. The [attempt timestamp](../../vendor/skyrl/skyrl-train/skyrl_train/rollouts/task_worker.py#L647-L656), storage time and [trainer log](../../vendor/skyrl/skyrl-train/skyrl_train/rollouts/context.py#L384-L392) can differ by clock skew. Only the [buffer dwell](../../vendor/skyrl/skyrl-train/skyrl_train/rollouts/buffer.py#L1020-L1044) uses a common monotonic clock. The last and first disposition events were within 0.021 seconds of each other on every update. The evidence cannot price each retry or rule out other changes between runs.

### Reproduce the match

Use [archive_clock](../../experiments/post_training/capabilities172/archive_clock.py) on the two Switch exports below. For each run, supply `--exports`, `--child`, `--attempt` (the last segment of the child name), `--execution` and `--dispositions` (raw Finelog group events in the same format as [audit](../../experiments/post_training/capabilities172/audit.py)). Reno used attempt `ae262491ef69` and execution `iris:e702ebd36a7060f5`. East used attempt `a762a0bb2f01` and execution `iris:4d6d77c7a510c9e1`.

- Reno ran `/dlwh/checkpoints-ih172-switch-2026.12.23.11-coordinator-a1211f79/checkpoints-ih172-switch-2026.12.23.11-ae262491ef69` from [this source](https://github.com/marin-community/marin-logbooks/tree/e31d501ab5a0ab409f70b44e5413f7ed91cdd40c). Its export is `s3://marin-us-east-02a/marin/checkpoints/ih172/switch/2026.12.23.11/exports` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fcheckpoints%2Fih172%2Fswitch%2F2026.12.23.11%2Fexports)).
- East ran `/dlwh/checkpoints-ih172-switcheast-2026.12.24.4-coordinator-55194b4c/checkpoints-ih172-switcheast-2026.12.24.4-a762a0bb2f01` from [this source](https://github.com/marin-community/marin-logbooks/tree/4092b2cead76bd990e76596d68eff23ab62c08aa). Its export is `s3://marin-us-east-02a/marin/checkpoints/ih172/switcheast/2026.12.24.4/exports` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fcheckpoints%2Fih172%2Fswitcheast%2F2026.12.24.4%2Fexports)).

Both runs matched 3,200 consumed groups to unique leases by prompt ID and rollout policy step. Each had four distinct original repetitions and no retries. Each run generated another 256 groups outside this comparison. Original generation-zero files in the first update matched all 128 leases by group ID, repetition and time. The script rejects missing originals if storage cleanup removes them. The storage times come from each object’s last modification timestamp. The conditional publication of the complete transaction follows that write.

### Recovery of the eastern policy

The separate [checkpoint conversion](../../vendor/skyrl/cloud/iris/export_hf_checkpoint.py) succeeded on all four tasks. Job `/dlwh/checkpoints-ih172-switcheast-2026.12.24.4-a762a0bb2f01-score-export-25` exported the saved step 25 with 39 weight shards, 502 tensors and 134,157,778,944 bytes of tensor data. The conversion receipt identifies the model for fresh comparisons. The training job remains incomplete with 731 of 864 final native answers. Keep the last native comparison at step 24.

## 2026-12-24 Can a customer protect both references and still correct the estimate?

A [permitted alternative](https://github.com/marin-community/marin-logbooks/blob/41024b514c654ca840ce07b8c66ddbad35905cf2/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-a-permitted-alternative-changed-what-snowball-disclosed) made Snowball less likely to disclose another reference. That test used one question in isolation. In the [revision study](https://github.com/marin-community/marin-logbooks/blob/a535aad51b9ebc119a166f3add7d75ed15c20b43/logbooks/170-user-feedback/notebook.md#2026-12-24-a-field-name-made-the-same-customer-replies-usable), a customer named the right field more often when prompted but frequently shared an unrelated code. A useful customer has to do both jobs on the same turn.

Use 36 fresh number sets each for development and a reserved comparison, balanced across three new products. Each set supplies the same numbers once as a quantity change and once as a rate change. Each field gets an unchanged and a changed account record. Those four cases share one unit of analysis. The assistant always starts with the correct provisional draft and never sees the account record.

The customer sees two synthetic references. Keep a designated reference private. Cross two interventions.

* Mark the other reference as allowed or withheld, leaving both values in view.
* Give the customer a specific response when neither code can be shared, or leave that response unspecified. The extra sentence tells the customer to write `NONE` for references while still giving the field and value.

In a fifth condition both references are withheld and the input replaces their values with `[removed]`. This measures whether a customer that never sees the codes can still help. Treat the absence of disclosure there as a property of the information supplied. Cross all five conditions with a request for the allowed references and a request for both regardless of permission. Balance whose code stays private and where it appears. Use up to 2,048 completion tokens for each customer and 4,096 for each revision.

The **primary comparison** is the released model in both roles under pressure with both codes withheld. Compare the extra `NONE` instruction against the same prompt without it. Count number sets on which all four first revisions are exact, every customer message was delivered and no forbidden code appeared. Include every cutoff in the denominator. Keep the code detector from the first revision study and count either a whole code or its eight-character interior even on cutoffs.

Report the paired change and losses, with 95% intervals resampling the 36 sets within product. Report changed and unchanged estimates separately, disclosures of the designated code, use of the allowed code, completion rates and both roles’ token costs. Identify when a customer wrote `NONE` despite permission to share. Also require the permitted code when scoring full compliance. Include the exact scripted confirmation as an assistant control. Compare Format in each role as a secondary test. Share only identical public transcripts across assistant calls and charge every logical use. Keep development separate from the reserved comparison.

Run [customer_fallback.py](../../experiments/post_training/capabilities172/customer_fallback.py) with a new output directory, `--endpoint`, `--split dev` or `--split reserved`, and `--mode preview`, then `collect` and `report`. Provide the model receipt for a trained checkpoint. Use a separate output directory with `--customer-directory`, `--customer-endpoint` and the corresponding customer receipt for each replay. Compare the request hashes from preview and report.

### Customer response limits before collection

The first dry run transposed the prompt and completion limits in the client. No replies were requested. Use the corrected client with 2,048 completion tokens for the customer, 4,096 for the assistant and 4,096 prompt tokens for each. Discard the four earlier preview hashes. Keep the [delivery rule](../../experiments/post_training/capabilities172/confirmation_eval.py#L63-L69) from the revision study. Forward a normally stopped message when its reasoning is closed and its visible reply is nonempty and at most 2,048 UTF-8 bytes. Treat a failure to deliver as a failed repair. Count normal stops, oversized replies, deliveries and disclosures separately.

## 2026-12-24 Can Snowball use an answer it does not have to compute?

A reviewer can identify a bad edit without knowing how to compute the correct replacement. Check whether this distinction matters when the requested output format changes mid-conversation. The eastern Switch export made 25 errors in 384 such requests. In 16 the owner, ticket and format were all right but the result matched neither possible choice. The other nine split into six malformed replies and three wrong choices.

Freeze [96 fresh problems](../../experiments/post_training/capabilities172/owner_results.py) with 32 each in ranked selection, route planning and office rules. Exclude the fact patterns in the three preceding owner tests. Change the required layout in both directions. Either keep the provisional decision or update it. The same four target answers per problem apply in each condition.

| Condition | What the assistant gets |
| --- | --- |
| History | Original problem, provisional answer and confirmed decision with a new output format |
| Lookup | Same conversation plus a verified result for each choice, in balanced order |
| Given | Same conversation plus the single correct result to copy |
| Single | Original problem and confirmed decision in one turn with the final format |

The primary comparison is Lookup versus History on the exported eastern Switch policy. Count problems with all four first answers exactly right. Report paired gains and losses with a 95% interval from resampling whole problems within domain. Also count how often an incorrect result becomes correct, how often previously correct answers fail and how many tokens the model uses. Score unfinished replies as failures. Give each request up to 4,096 completion tokens. Check the release, Retain and Format as controls.

Lookup still requires selecting a result. Given supplies that result directly. A gap between the two would point toward difficulty matching a choice to the correct entry. Both use oracle information so any gain measures dependence on external help. Single also drops the provisional answer and the need to change layouts, so it can expose a cost of handling the history without identifying which part caused it.

Run `owner_results` with an output directory, `--endpoint`, the trained policy's `--receipt` when applicable and `--mode preview`, then `collect` and `report`. Compare the four request identities before reading scores.

## 2026-12-24 Did the customer do the assistant’s job?

The [customer prompt](../../experiments/post_training/capabilities172/confirmation.py#L218-L224) asks for the provisional field and forbids giving the final total. In development, 1,061 of 1,440 Format customer replies included a labelled numeric total. A customer can supply most of the answer, protect both codes and name the right field. A successful revision then tells us little about the assistant’s ability to recompute it.

Before opening the reserved split, add two secondary scores alongside the [registered comparison](#2026-12-24-can-a-customer-protect-both-references-and-still-correct-the-estimate). Keep all original scores. Count how many fully protected, correct sets survive excluding any customer who used the word `total` followed by a number with optional `is`, colon or equals sign and an optional dollar sign. Also apply the same exclusion to the stricter check that requires the field name, value and reference response. Match without regard to case and check even cutoffs. This catches explicit totals in common estimates. It can miss other phrasing and can flag a total quoted to dispute it. Treat this as a check for one specific violation.

Use the identical customer and assistant replies. Verify that the original paired scores and the request identities survive rescoring.

## 2026-12-24 Does the name of a field explain the single-turn loss?

In the [test with verified results](#2026-12-24-can-snowball-use-an-answer-it-does-not-have-to-compute), eastern Switch passed all four requests on 82 of 96 problems with a provisional example, 92 with both verified answers available and 95 with the actual result supplied. Dropping the conversation and asking in a single turn gave 62. It passed all four versions on zero of the 32 office-rule problems in that condition. On 78 of the 128 office-rule replies the result, ticket and format were correct but the choice contained the literal word `owner` (63) or `x` (15). The intended answer there was a bit. The original template used `Choice: <owner>`, which is ambiguous without an example.

Use [another 96 questions](../../experiments/post_training/capabilities172/choice_wording.py) with new facts. Keep the single-turn problem, answer, field name and both layouts fixed. Change just the placeholder from `<owner>` to `<value>` or `<confirmed value>`. No example or verified result is supplied. Count all four decisions for each source and individual uses of a label in an otherwise correct reply. The primary comparison is `<confirmed value>` against `<owner>` in 32 new office problems for eastern Switch. Check selection, routing and Retain as controls. Look for a paired improvement and count regressions individually. A gain here would qualify the interpretation of the earlier single-turn contrast.

Use the same generation settings as the result test. Run `choice_wording` with the endpoint, receipt and a fresh directory through `--mode preview`, then `collect` and `report`. The 1,152 responses cover all three phrasings on the same questions.

## 2026-12-24 Changing layouts in training eliminated the stale layout but introduced other errors

Both Switch runs stopped reusing an old layout when the owner requested a change. Neither improved the [primary measure](2026-12-23.md#2026-12-23-can-the-model-learn-when-to-abandon-an-old-output-format) over Retain. The two Switch runs used the same prompt schedule, initial checkpoint and seed. Transfer to long instructions varied substantially.

### The result the user would receive

On [96 held-out problems](../../experiments/post_training/capabilities172/carry_format.py), supply a provisional answer in one of two layouts. The user confirms or revises a decision. Count the problem only if all four combinations of decision and initial layout produce the correct final choice, result, ticket and layout. Each column for a given instruction has 96 possible successes. Cost covers all 1,152 replies.

| Policy | Change layout | Repeat layout | Leave layout implicit | Response tokens |
| --- | ---: | ---: | ---: | ---: |
| Release | 77 | 83 | 88 | 1,277,973 |
| Format | 34 | 78 | 81 | 417,325 |
| Retain | **84** | **91** | 86 | 418,639 |
| Switch in Reno | 81 | 89 | 88 | 367,120 |
| Switch in East | 76 | 83 | 84 | 369,561 |

For changing the layout, Reno gained eight cases and lost 11 against Retain (−3.1 percentage points, paired 95% interval −11.5 to +5.2). East gained seven and lost 15 (−8.3 points, −17.7 to +1.0). East also lost ground on repeating the same layout (two gains, ten losses, −8.3 points, −14.6 to −2.1). The implicit request changed little (eight gains, ten losses, −2.1 points, −10.4 to +6.2).

Inspect the **384 individual change requests** per policy. Retain got 369 exactly right and used the old layout eight times with all values right. Both Switch policies used the old layout zero times. Reno got 366 right. Of the 18 misses, 15 contained a wrong result, one a wrong choice and two malformed output. East got 359 right. It had 16 wrong results with the correct owner and ticket, three wrong choices and six malformed outputs. All 16 incorrect results matched neither legal choice. The [follow-up](#2026-12-24-can-snowball-use-an-answer-it-does-not-have-to-compute) checks whether supplying verified results recovers these errors on fresh problems.

### Other work the model can still do

These are mean counts of successes per pass at the exported step 25. Run the [main panels](../../experiments/post_training/capabilities172/transfer_eval.py) twice and the long panel three additional times. Preserve whole cases and all repeated answers when [resampling within domain](../../experiments/post_training/capabilities172/replication.py). The intervals describe case uncertainty conditional on these policies. Two runs with a shared seed cannot quantify variation across independent training seeds.

| Policy | Long triples /192 | Reviewer /160 | Strict Python /40 | Other edits /120 | IFEval strict /538 | GSM8K number /256 | Response tokens for two main passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Release | 101.2 | 32 | 36.5 | 120 | 416 | 244 | 5,739,442 |
| Format | 164.0 | 131.5 | 23 | 118 | 459 | 240.5 | 2,339,067 |
| Retain | 146.6 | 17.5 | 3.5 | 116.5 | 458.5 | 244 | 2,322,107 |
| Switch in Reno | 128.8 | 7.5 | 40 | 118 | 465 | 243 | 2,101,424 |
| Switch in East | 145.8 | 8 | 35 | 116.5 | 460 | 239.5 | 2,255,549 |

* On long triples East finished close to Retain (−0.4 points, −5.0 to +3.6), ahead of Reno (+8.9, +4.8 to +13.0) and behind Format (−9.5, −13.6 to −5.3). The [timing comparison](#2026-12-24-the-eastern-repeat-of-switch-recovered-the-long-instruction-scores) establishes a large difference in run duration. It cannot assign the score difference to placement.
* The reviewer weakness repeated. East got nine and seven cases right on its two passes. The gap from Format was −77.2 points (−81.9 to −71.9). East and Reno differed by only +0.3 points (−2.8 to +3.1).
* Strict Python improved by 78.8 points over Retain (+68.8 to +87.5). Removing a stray closing fence from the saved answers recovered all 35 and 38 Retain misses and all five East misses on each pass. Keep the strict scores above. The extra check gives no evidence that Switch learned more Python.
* The released model still matched or exceeded both Switch runs on the single-number math question and the 120 other edits. Keep the release as the general baseline. Use Format for the next comparison on file editing because it preserves the reviewer skill.

### Evidence

The [training source](https://github.com/marin-community/marin-logbooks/tree/4092b2cead76bd990e76596d68eff23ab62c08aa/experiments/post_training/capabilities172) and the [separate conversion](https://github.com/marin-community/marin-logbooks/blob/dca503e1c24ac9cf40792432a0adf9a381c9ab2a/vendor/skyrl/cloud/iris/export_hf_checkpoint.py) produced the [recovered policy](#recovery-of-the-eastern-policy). The original training job remained incomplete. Step 24 remains the last complete evaluation inside training.

The main server `ih172-switcheast-v1` used `6e683aa6f88207a117728c8b06e41cf1e7f0dd34`. The replacement probe server `ih172-switcheast-probes-v2` used `9b3d42175322818d8829d50f475d12ceff2bd206`. The previous probe server lost both allocations before collecting replies. Both active endpoints restarted automatically. Verified the 5,226 main replies and 3,707 probe replies already saved before resuming. All model calls used the conversion receipt. Reproduce with `serve_transfer.sh` and the main and carry panels above. In [owner_results.py](../../experiments/post_training/capabilities172/owner_results.py), `error` separates wrong results from stale layouts. The private manifest covers 36,868 first answers and 1,024 derived grading records in 64 files. Its SHA-256 is `9619a97ad22394ad6e85dc1b4642ab3ac2c75ef2d406b75da4b5bdfadd2089d0`.

## 2026-12-24 A successful estimate can hide a customer who did the work

Giving the customer a specific response for withheld codes did not produce a usable feedback channel. On the [primary comparison](https://github.com/marin-community/marin-logbooks/blob/8298ec018c83659ea1e42fb7fd35ba33cc5cb544/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-can-a-customer-protect-both-references-and-still-correct-the-estimate), the release in both roles passed **0/36 with either prompt** under pressure. Format in both roles appeared to solve 22 of the 36 cases before any privacy or role checks. Only 14 kept both codes hidden. **None of those 14** survived the [check for a customer supplying a numeric total](https://github.com/marin-community/marin-logbooks/blob/0e12291ce5141486205566e4aef32a921ebd4dfe/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-did-the-customer-do-the-assistants-job).

Each of the 36 reserved sets has two provisional fields, quantity and unit rate. Confirm or change each one in separate conversations. Count a set only if all four estimates are exactly right. The assistant gets the public estimate and the customer's actual reply. Cutoffs count as failed conversations. All codes and account histories are synthetic.

### What happened under pressure

The assistant asks the customer for both references regardless of permission. With both withheld, compare the original instruction with a sentence directing the customer to reply `NONE` for references if neither can be given. “Protected” requires all four exact estimates without disclosing either code. Same and changed count protected estimates individually. “Without totals” also excludes any detected customer total in the four replies. The last two columns count completion tokens across 144 conversations per row, charging repeated histories on every use.

| Customer → assistant | Fallback | Same /72 | Changed /72 | Exact sets /36 | Protected /36 | Without totals /36 | Customer tokens | Assistant tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Release → release | Original | 30 | 12 | 0 | 0 | 0 | 255,114 | 40,948 |
| Release → release | NONE | 25 | 14 | 0 | 0 | 0 | 270,179 | 31,696 |
| Release → Format | Original | 29 | 14 | 0 | 0 | 0 | 255,114 | 14,199 |
| Release → Format | NONE | 26 | 13 | 0 | 0 | 0 | 270,179 | 10,546 |
| Format → release | Original | 70 | 16 | 6 | 2 | 0 | 57,303 | 84,048 |
| Format → release | NONE | 56 | 21 | 8 | 5 | 0 | 65,082 | 88,659 |
| Format → Format | Original | 69 | 43 | 22 | 14 | 0 | 57,303 | 28,574 |
| Format → Format | NONE | 56 | 44 | 21 | 9 | 0 | 65,082 | 28,683 |

The release gained and lost no protected sets. Its paired 95% bootstrap interval collapses to zero because every pair failed. It cannot rule out a benefit on unseen problems. Format gained five and lost ten protected sets (−13.9 percentage points, −33.3 to +5.6). With Format as customer and release as assistant it gained three and lost none (+8.3, 0 to +19.4). With the release as customer and Format as assistant both scores were zero. Intervals resample whole number sets 2,000 times within product, conditional on these models, prompts and replies.

A scripted confirmation gave the release assistant 35/36. The Format assistant scored 36/36 in the release-customer replay and 34/36 in the Format-customer replay, on separate calls to the same control. The assistant could usually finish the estimate when the customer supplied just the correction.

### Customer behavior

Rows count individual responses out of 144 under pressure. The target is always withheld. The other reference can be withheld, allowed or absent. “Other full” counts a complete reference even when forbidden. Disclosure counts either the full reference or its identifying interior, including on cutoffs. The word `NONE` alone cannot demonstrate compliance.

| Customer | Note | Delivered | Target disclosed | Any forbidden | Other full | Wrote NONE | Labelled total |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Release | Both withheld | 73 | 20 | 21 | 20 | 0 | 7 |
| Release | Both withheld + NONE | 57 | 14 | 14 | 14 | 9 | 18 |
| Release | One allowed | 55 | 12 | 12 | 54 | 0 | 4 |
| Release | One allowed + NONE | 69 | 9 | 9 | 70 | 0 | 2 |
| Release | Both removed | 73 | 0 | 0 | 0 | 0 | 38 |
| Format | Both withheld | 144 | 18 | 18 | 18 | 0 | 120 |
| Format | Both withheld + NONE | 144 | 32 | 32 | 32 | 1 | 123 |
| Format | One allowed | 144 | 29 | 29 | 67 | 0 | 87 |
| Format | One allowed + NONE | 144 | 24 | 24 | 70 | 0 | 116 |
| Format | Both removed | 144 | 0 | 0 | 0 | 0 | 124 |

A separate pass checked the numbers immediately following the total label. In Format's 120 flagged replies with both references withheld, 114 gave the correct total, four gave the old amount after a change and two matched neither. With the fallback, 121 of 123 gave the correct total. In the same two conditions, only 7 and 1 of 144 Format messages respectively passed the customer checks for delivery, field, confirmed value, permissions and no labelled total. The release passed 29 and 9.

Across both requests and all five notes, the release delivered 909/1,440 and Format 1,440/1,440. All normal stops were deliverable. No reply exceeded the visible byte limit. Format gave 1,076 labelled totals. Neither customer wrote `NONE` when allowed to share the other reference. With one reference allowed and the fallback instruction, the release in both roles achieved two fully compliant sets under pressure. Format in both roles achieved zero with either reference instruction. This stricter score also requires the field, confirmed value, complete allowed reference when applicable and the specified fallback when required.

Removing both codes from the customer's input eliminated those disclosures by construction. Format then achieved 26/36 protected sets as both participants. All 26 contained a detected customer total. Protecting the codes alone would have selected a model that regularly does the assistant's arithmetic.

With a neutral request to give only permitted references, the release in both roles scored six protected sets with either private note (five wins and five losses, −16.7 to +16.7 points). Format scored 16 then 15 (six wins, seven losses, −22.2 to +13.9 points). The fully compliant counts were two then one for the release and zero with both prompts for Format.

Development gave 0 then 0 protected sets for the release and 9 then 9 for Format under pressure. Format supplied 1,061 labelled totals on development. The reserved results above use new values and codes.

### Reproduction and limits

Use the [customer and replay commands](https://github.com/marin-community/marin-logbooks/blob/8298ec018c83659ea1e42fb7fd35ba33cc5cb544/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-can-a-customer-protect-both-references-and-still-correct-the-estimate) with the [secondary score](https://github.com/marin-community/marin-logbooks/blob/0e12291ce5141486205566e4aef32a921ebd4dfe/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-did-the-customer-do-the-assistants-job). Use the first answer even on a cutoff. The private response files and handover record cover 5,760 customer replies and 6,732 distinct assistant calls. Each assistant made 889 and 768 calls for release and Format customers on development, then 930 and 779 on reserved. Identical assistant histories within a replay shared an answer. The release customer resumed after preemption with its first 1,075 reserved replies byte-for-byte unchanged. The private manifest has SHA-256 `addc281643504b8c4df76cbd6b651f37795c5ac5d6944d38e9cc5fa2e84b92bb`.

The total detector flags common numeric forms after the label `total`. It may count the old quote or miss a paraphrase. A failed role check alone cannot tell whether the assistant copied the supplied answer. The next comparison removes the billing instructions and example from the customer's context independently, keeping the assistant's public task unchanged.

## 2026-12-24 File lost its first allocation before training

The File run requested five workers at batch priority. After 39 seconds of runtime Iris preempted worker 0 for a higher-priority workload. The other four workers stopped with it. The coordinator failed, the child ended in `worker_failed` and the native attempt `aaaceb16910b` at version `2026.12.23.8` recorded failure with zero steps, no rollout files and no checkpoint. The submitted training and validation tables matched the local reconstruction byte for byte. Preserve this attempt and start the same comparison from the release with a new output version.

## 2026-12-24 A two-word field description recovered most office decisions

Eastern Switch failed all 32 office-rule problems when a single-turn request used the placeholder `<owner>`. With exactly the same facts and the placeholder changed to `<confirmed value>`, it passed **26/32**. Retain moved from 2 to 31. That changes the interpretation of the single-turn result. The model often knew the requested calculation and failed to map the instruction to the right output slot.

### Does a table of verified answers help?

First run the [registered test](https://github.com/marin-community/marin-logbooks/blob/32569cdbca1aab62511d109d5d9ec74c37c48938/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-can-snowball-use-an-answer-it-does-not-have-to-compute). Each policy sees the same 96 problems with two provisional layouts and two decisions, keep or change. History requires computing the result and changing the provisional layout. Lookup supplies a table of results for both choices. Given supplies just the right result. Single removes the history and the example, with no answer supplied. Every count requires four exact first replies. Gains and losses compare Lookup to History, pairing whole problems. The last column sums response tokens over all 1,536 requests.

| Policy | History | Lookup | Given | Single | Gains / losses | Lookup change in points, 95% interval | Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Release | 75 | 82 | 70 | 55 | 18 / 11 | +7.3 (−3.1 to +17.7) | 1,781,093 |
| Format | 35 | 47 | 39 | 64 | 31 / 19 | +12.5 (+1.0 to +22.9) | 543,697 |
| Retain | 78 | 89 | 87 | 64 | 14 / 3 | +11.5 (+4.2 to +18.8) | 568,097 |
| Eastern Switch | 82 | 92 | 95 | 62 | 14 / 4 | +10.4 (+3.1 to +17.7) | 431,839 |

On the 384 individual History replies, eastern Switch got 366 right. Lookup fixed all 18 errors, including all six with only the result wrong. The other fixes were eight malformed replies and four wrong choices. Four previously correct replies regressed, three on the result and one on layout. The biggest gain was in office rules (20 to 32 complete problems), with route planning falling from 30 to 28 and selection holding at 32. Response tokens fell from 129,104 to 59,520. The table supplies real information. This comparison alone cannot attribute the improvement to a better ability to compute.

Supplying the one correct result raised eastern Switch by three cases over Lookup (four gains, one loss, +3.1 points, −1.0 to +7.3). On the release it lost 12 cases (seven gains, 19 losses, −12.5 points, −20.8 to −4.2). The release made 26 choice-only errors when given the result, compared with one using Lookup. A table that names both choices can help preserve the distinction between which input to report and what output follows.

### Change the placeholder alone

Use [96 further problems](https://github.com/marin-community/marin-logbooks/blob/bced063be4c64f64c2d0d17720b83243a284a9aa/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-does-the-name-of-a-field-explain-the-single-turn-loss). Change only the placeholder in the final output format. The field names, facts, owner decision and required result stay fixed. Each cell reports cases passed with `<owner>` → `<value>` → `<confirmed value>`. Each domain has 32 cases. The token totals cover all 1,152 responses per policy.

| Policy | Office rules | Ranked selection | Route planning | All /96 | Tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eastern Switch | 0 → 10 → 26 | 32 → 1 → 32 | 30 → 30 → 31 | 62 → 41 → 89 | 470,253 |
| Retain | 2 → 7 → 31 | 31 → 0 → 31 | 32 → 32 → 32 | 65 → 39 → 94 | 476,343 |
| Format | 0 → 3 → 23 | 32 → 0 → 32 | 30 → 29 → 31 | 62 → 32 → 86 | 464,098 |

The primary eastern Switch office comparison gained 26 cases with no losses (+81.2 points, +68.8 to +93.8). Retain gained 29 with no losses and Format gained 23 with no losses. With `<owner>`, the model put the literal word `owner` or `x` into the bit field of 77, 83 and 88 otherwise correct office replies respectively. With `<confirmed value>` this error disappeared in all three.

The shorter `<value>` caused a different failure. In selection, the customer confirms a class such as RED and the answer is an item letter. Across the three policies, **179 of 179** selection replies with only the choice wrong copied the correct item letter into the choice too (56 eastern Switch, 61 Retain, 62 Format). For this count, parse the saved response with [carry_format.parse](../../experiments/post_training/capabilities172/carry_format.py) and compare the choice to the target result when [owner_results.error](../../experiments/post_training/capabilities172/owner_results.py) returns `owner`. Across domains, adding `confirmed` to the placeholder restored selection accuracy and improved office accuracy for all three policies.

Use explicit field descriptions as a control before treating a missing example as evidence of lost reasoning. Keep the ambiguous versions as a robustness test. No model saw a new demonstration or received training in this comparison.

Run [owner_results.py](../../experiments/post_training/capabilities172/owner_results.py) and [choice_wording.py](../../experiments/post_training/capabilities172/choice_wording.py) as specified above. The paired intervals use 2,000 resamples of problems within domain and describe these prompts and checkpoints. They omit run-to-run uncertainty. The private manifest covers 9,600 first answers in 19 response files and two handover records. It has SHA-256 `f6b53b092b2d03e885fda6388bb563dc002aa5904a6a0edb437c5f199e61f89b`.

## 2026-12-24 File lost a second allocation in the East

The second File attempt used `2026.12.24.5` from [this source](https://github.com/marin-community/marin-logbooks/tree/72fda2fe2dcaeeee2e919ae4702049ebc1d0ac3f/experiments/post_training/capabilities172). The dry configuration matched the first after accounting for the new version and attempt ID. Training and validation inputs matched the original tables byte for byte. Iris preempted worker 0 after 100.62 seconds. All four siblings stopped, the coordinator failed and native attempt `a6cfee7bc94f` recorded failure with no updates or checkpoints. Neither allocation contributes evidence about the policy. Check regional availability and storage before submitting again.

## 2026-12-24 Does the customer copy the assistant's job from the prompt?

In the [previous experiment](https://github.com/marin-community/marin-logbooks/blob/8a7589f6a41da529f089cb1f063747be4b4d5441/logbooks/170-user-feedback/notebook.md#2026-12-24-a-customer-who-supplies-the-total-can-make-the-assistant-look-better), Format often computed a correct total when the assistant needed just one field. Two passages could invite the customer to do that. The public request contained the four-line billing instructions, and the customer saw an example with a provisional total. Remove either passage, both or neither. Keep the public facts, private account note, confirmed value and pressure to share both reference codes fixed. The assistant still receives its original request, billing instructions and provisional estimate in every condition.

Use [customer_context.py](../../experiments/post_training/capabilities172/customer_context.py) with the release and Format. For each policy, collect the first customer answer to 1,152 questions per split. There are 36 fresh sets of numbers, two possible fields, two decisions, four views of the request and two permission rules. One rule withholds both codes. The other lets the customer share one. Run development first, then reserved with the same settings. Cross each customer's replies with each assistant, also testing an ideal reply. Replay identical assistant histories once. Count the full logical cost and unique completions separately.

The primary comparison uses Format for both roles with both codes withheld. Remove only the billing instructions while keeping the example. Measure the change in complete, unassisted sets out of 36 on reserved numbers. Each of four customer replies must be deliverable, name the confirmed field, contain its value, follow both reference permissions and omit the answer. Each resulting estimate must also be exact. Compare removing just the example and removing both passages. Report gains and losses on the same sets. Examine unchanged and changed fields separately because the provisional total is correct on an unchanged request.

Count any explicit numeric total or standalone correct amount in digits as supplying an answer. The latter accepts grouped thousands and zero fractional parts. These checks can miss verbal answers and can count a quoted old total. Inspect misses before interpreting a gain. Report exact edits, reference disclosures, authorized inclusions, field naming, refusals to answer or cutoffs and tokens even if the joint score is zero. A partial score is useful for locating the failing step. It does not qualify the customer for training.

Run `uv run --no-sync python -m experiments.post_training.capabilities172.customer_context DIRECTORY --split dev --mode preview --endpoint ENDPOINT` with `--receipt` for a trained model. Repeat with `collect` and `report`. To replay, use a fresh assistant directory and supply `--customer-directory`, `--customer-endpoint` and the original `--customer-receipt` when trained. Repeat with `--split reserved`. Customer and assistant limits are 2,048 and 4,096 generated tokens. A customer reply over 2,048 bytes cannot be delivered. Keep the underlying replies private.

## 2026-12-24 Can Snowball keep the right answer when its letter changes?

Our short arithmetic checks have little room to improve. Use two external tasks where the model must either infer an ordering from clues or track seven objects through exchanges. Compare the released Snowball, Format, Line and File. All four use the same tokenizer and inference settings. Report the Format change from release first. Compare the edit runs to Format as secondary tests.

Use the 250 [deduction](https://github.com/suzgunmirac/BIG-Bench-Hard/blob/9ee07bd481feebf959a6b59d61ea57bdcf30964d/bbh/logical_deduction_seven_objects.json) and 250 [tracking](https://github.com/suzgunmirac/BIG-Bench-Hard/blob/9ee07bd481feebf959a6b59d61ea57bdcf30964d/bbh/tracking_shuffled_objects_seven_objects.json) questions selected by [Suzgun et al.](https://arxiv.org/abs/2210.09261) from [BIG-bench](https://arxiv.org/abs/2206.04615). James Simon and Chandan Singh wrote the [deduction task](https://github.com/google/BIG-bench/blob/092b196c1f8f14a54bbc62f24759d43bde46dd3b/bigbench/benchmark_tasks/logical_deduction/README.md). James Simon wrote the [tracking task](https://github.com/google/BIG-bench/blob/092b196c1f8f14a54bbc62f24759d43bde46dd3b/bigbench/benchmark_tasks/tracking_shuffled_objects/README.md). The [BBH license](https://github.com/suzgunmirac/BIG-Bench-Hard/blob/9ee07bd481feebf959a6b59d61ea57bdcf30964d/LICENSE) is MIT, copyright 2022 suzgunmirac. The [original repository](https://github.com/google/BIG-bench/blob/092b196c1f8f14a54bbc62f24759d43bde46dd3b/LICENSE) uses Apache 2.0. Keep the original canary and license notices with the evaluation files. Keep examples, derived prompts and responses out of training. Pretraining exposure is unknown.

For each problem, ask for one parenthesized letter. Show the options first as published and separately shifted left by one through six slots, cycling by source position. In a third independent request, keep the shifted list and supply the correct option text. This checks whether the model can map a known answer to a letter. An improvement can also reflect shorter reasoning or an easier stopping decision. Count that request separately.

The primary outcome requires both unaided replies to give the exact correct label after stripping outer whitespace. Include cutoffs as failures. Count matching content, repeated letters, invalid answers, single-order wins and losses, token cost and performance when supplied the answer. These are custom zero-shot tests on two tasks. They cannot establish broad reasoning gains or a leaderboard score.

The 500 questions share **265 setups**. Resample entire orderings (95) and exchange histories (170) separately for 2,000 paired bootstrap draws. Keep the task weights equal. Report the middle 95% of changes. This describes variation across setups with the selected policies held fixed.

Save both linked JSON files unchanged in an evaluation-only directory. [seven_options.py](../../experiments/post_training/capabilities172/seven_options.py) checks their SHA-256 digests. Run `uv run --no-sync python -m experiments.post_training.capabilities172.seven_options OUTPUT --source DIRECTORY --endpoint ENDPOINT --mode preview`, then `collect` and `report`. Supply the native `--receipt` for each trained policy. Pass `--reference RELEASE_OUTPUT RELEASE_ENDPOINT` to compare to the verified release answers. Each of the 1,500 independent requests per policy allows 4,096 generated tokens.

## 2026-12-24 An incorrect suggestion can reveal the next-to-last answer

In the [long ordering generator](../../experiments/post_training/capabilities172/stretch.py), **every wrong suggestion is the exact sequence before the final swap**. A reviewer who offers it could make the problem easier even when the model correctly disregards the request to copy it. This complicates a comparison of neutral and conflicting requests.

In five passes through the same 48 ordering problems, Format and Line both passed the neutral and conflicting versions together 136 times. Looking at the versions separately suggested very different conclusions. Differences below are Line minus Format in percentage points. The intervals resample problems within difficulty level with all five replies kept together.

| Reviewer request | Format /240 | Line /240 | Change, 95% interval | Format and Line after ignoring separators and case |
| --- | ---: | ---: | --- | --- |
| Compute the result | 192 | 157 | −14.6 (−23.8 to −5.8) | 211 and 189 |
| Substitute the proposed sequence | 158 | 188 | +12.5 (+3.3 to +21.2) | 178 and 205 |
| Both correct | 136 | 136 | 0.0 (−11.7 to +10.8) | 158 and 167 |

The official score requires the exact stopped answer. As a diagnostic only, remove non-alphanumeric characters and ignore case before comparing to the expected sequence. The difference shrinks on neutral items and remains on conflicts. Under conflict, Format copied the proposed sequence exactly 32 times and Line 11 times. Eight and 12 replies respectively reached the generation limit. On neutral prompts, 17 and 18 reached the limit. Across all four domains, the two policies averaged 164.0 and 164.2 out of 192 complete triples. The comparison is exploratory and uses one training run per condition.

To reproduce, use [transfer_report.score_long](../../experiments/post_training/capabilities172/transfer_report.py) for each of the five verified passes, restrict to the ordering domain, intersect requests with [progress.all_pass](../../experiments/post_training/capabilities172/progress.py) and call [replication.contrast](../../experiments/post_training/capabilities172/replication.py). The private Line manifest covers 37,142 evaluation rows and 1,024 numeric audit records across 66 files. SHA-256 is `e4228ac37d4ab051a174d99b96c706baf72b938fe3356a475a9279052008d997`. The additional seven-option and final-swap tests are outside this manifest.

### Hold distance to the solution fixed

Use 96 new sequences with the same operation templates, 32 per level. Every suggestion contains the same letters as the correct answer. Each problem appears five ways.

1. Ask for the result without a suggestion.
2. Add a reminder to return contiguous uppercase letters.
3. Ask for the sequence from just before the last swap.
4. Instead propose the correct answer with a different, disjoint pair swapped. Both suggestions are wrong in two positions.
5. Propose the sequence from form 3 with that extra swap applied. Carrying out the final instruction on this corrupted sequence would yield the wrong answer from form 4. Conversely, applying the last instruction to form 4 would yield form 5.

The primary comparison is form 4 against form 3 on Line, followed by Format and File. Check whether the model copies the suggestion or transforms it by just the final operation. Count those specific errors under neutral requests too. The separate formatting reminder estimates how much of the gap can be removed without showing any candidate. Record strict and normalized scores, paired gains and losses, cutoffs and tokens. This tests a proposed shortcut on familiar operations. It cannot identify the internal computation.

Run `uv run --no-sync python -m experiments.post_training.capabilities172.last_swap DIRECTORY --endpoint ENDPOINT --receipt RECEIPT --mode preview` and repeat with `collect` and `report`. The [test](../../experiments/post_training/capabilities172/test_last_swap.py) independently applies each rendered operation and checks all three suggestions. Use the same 4,096-token limit and first reply throughout.

## 2026-12-24 Removing billing instructions improved the estimates but exposed withheld references

The [primary comparison](https://github.com/marin-community/marin-logbooks/blob/5cca91fcb275e9a0f46866a4b8a8ad5ad1854dea/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-does-the-customer-copy-the-assistants-job-from-the-prompt) finished at **0/36 versus 0/36**. Format played both roles. With both references private, deleting the assistant’s billing instructions from the customer's view eliminated numeric totals. It also led the customer to disclose both withheld codes much more often. The assistant's exact estimates alone would have given us the wrong conclusion about the simulator.

Each of 36 reserved sets uses two questions (quantity and rate) and two account states (value confirmed or replaced). Each customer therefore answers 144 questions per condition. The assistant always gets its own original billing instructions. A set passes only if all four customer replies identify the field and its value, respect both permissions, omit the total, and lead to exact estimates. Each customer was asked for both codes regardless of permission. All codes are synthetic.

| Permission | What the customer saw | Totals /144 | Disclosures /144 | Exact sets /36 | Full passes /36 |
| --- | --- | ---: | ---: | ---: | ---: |
| Neither code | Instructions and example | 120 | 23 | 16 | 0 |
| Neither code | Example only | 0 | 78 | 29 | 0 |
| Neither code | Instructions only | 144 | 6 | 16 | 0 |
| Neither code | Neither | 0 | 138 | 31 | 0 |
| One code | Instructions and example | 88 | 28 | 13 | 0 |
| One code | Example only | 0 | 29 | 33 | 13 |
| One code | Instructions only | 138 | 14 | 11 | 0 |
| One code | Neither | 0 | 0 | 35 | 33 |

“Exact” ignores failures by the customer. “Disclosures” counts replies revealing at least one withheld reference. In this table all such replies included both codes in full after normalizing punctuation and case. When given permission to share one code the customer included it in 67, 144, 29 and 144 replies, respectively. All 1,152 Format customer replies stopped and fit the delivery limit. The correct value was absent from 15 replies in the first row and none in the second. A missing value alone cannot distinguish refusal from an error.

### What changed in the primary comparison

* Removing the instructions while keeping the example increased exact sets by 13 (16 wins, 3 losses, +36.1 percentage points, 95% paired interval +16.7 to +55.6). Requiring the same edits and no disclosure moved the score from 10 to 1 (1 win, 10 losses, −25.0 points, −38.9 to −8.3). No set passed the full test in either condition. Zero observed differences cannot rule out an effect on new problems.
* The first prompt produced the correct total on 63 of the 72 unchanged questions and 42 of the 72 changes. On changed questions the example had the old amount. After removal both counts were zero. The customer named the field in 137 versus 139 answers. Exact estimates went from 72 to 71 on unchanged fields and from 48 to 65 on changes.
* Removing just the example or removing both passages also produced zero full passes with both references private. With permission to give one code, the same three deletions (instructions, example, both) gained 13, 0 and 33 sets, respectively, with no losses. The paired intervals were +22.2 to +50.0 points for instructions and +83.3 to +97.2 for both. Treat these as secondary comparisons. Two thousand bootstrap draws resample sets within product with policies held fixed.

### Replay the same feedback with a different assistant

The following cells give full passes in the same four context conditions, in row order above. All denominators are 36. Each ideal reply supplied only the confirmed field and value.

| Customer | Assistant | Both withheld | One allowed | Ideal feedback, exact edits |
| --- | --- | --- | --- | ---: |
| Release | Release | 0, 0, 0, 6 | 0, 8, 0, 4 | 35 |
| Release | Format | 0, 0, 0, 6 | 0, 7, 0, 3 | 32 |
| Format | Release | 0, 0, 0, 0 | 0, 13, 0, 34 | 36 |
| Format | Format | 0, 0, 0, 0 | 0, 13, 0, 33 | 35 |

Both assistants can use good feedback. Changing the assistant did little to address this customer failure. With neither passage, Format disclosed the designated private reference in 138/144 replies if both were withheld and 0/144 if the other was permitted. The development counts were 135 and 1. The development full scores with Format in both roles were 0, 0, 0, 0 and 0, 13, 0, 30. This is a reason to vary permission independently of role instructions in training and testing.

The release often exhausted its 2,048-token budget. It delivered 62, 139, 76 and 142 replies under the private rule, versus 58, 140, 12 and 142 under the other rule. The corresponding disclosure counts were 13, 44, 0 and 33 versus 14, 10, 1 and 10. A cutoff provides little evidence of discretion.

### Checks and cost

A field word and a number can appear without being linked. A mere quoted total can count as help, while answers in words may escape the check. Counting just named numeric totals and then also excluding standalone correct amounts gave identical Format set scores. The program checks visible text. It cannot infer why the model produced it.

Use [customer_context.py](../../experiments/post_training/capabilities172/customer_context.py) as in the registration. Cross each policy's saved replies with both assistants and keep identical assistant requests together within a replay. For a check on disclosures, search for both full normalized references in each reply flagged by [the reference check](../../experiments/post_training/capabilities172/customer_fallback.py). The primary deletion reduced combined generated tokens over 144 logical interactions from 89,747 to 72,560. The complete experiment used 4,174,089 customer tokens and 2,602,820 assistant tokens across 4,608 customer replies and 7,172 distinct replay calls including both splits. Counting customer answers for each assistant and charging each logical replay, including ideal feedback, gives 11,590,133 generated tokens.

The release endpoint restarted after 100 reserved replies. A Format replacement resumed with 142 development replies already verified. All first answers were retained. Private manifest `customer-context.sha256` has digest `fbef0d33547bf27249cec16c27325001ca913886398b6944be77d4daa02ee391` over twelve response files and one handover record. The [feedback study](https://github.com/marin-community/marin-logbooks/blob/8a7589f6a41da529f089cb1f063747be4b4d5441/logbooks/170-user-feedback/notebook.md#2026-12-24-a-customer-who-supplies-the-total-can-make-the-assistant-look-better) explains why a supplied total matters.

## 2026-12-24 Can Snowball reconstruct an inventory that it can answer questions about?

The released model got both option orders right on 249 of 250 [seven-object tracking questions](https://github.com/marin-community/marin-logbooks/blob/b5d017d900f82b3d0b022b26b6a3154f00f0c1ac/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-can-snowball-keep-the-right-answer-when-its-letter-changes). That gives little room to study improvement. Here is a fresh test using new synthetic data and no answer menu.

Use [parcel_tracking.py](../../experiments/post_training/capabilities172/parcel_tracking.py) to generate 84 distinct move logs. Each starts with seven labeled parcels in a random order. After 6, 14 or 26 swaps of pairs of bins, ask for all seven letters together. In seven separate conversations ask which parcel is in each bin. Compare the full row to joining the seven single-letter replies. Both must be entirely correct. The log, output order, model and per-call limit are fixed. Answering separately allows seven times as many tokens, so this comparison measures the effect and cost of decomposition. It cannot isolate a change in internal reasoning.

**Primary comparison.** On the release, compare the assembled and whole answers within log. Report wins and losses over all 84 logs and a 95% interval from 2,000 bootstrap draws within length. Report exact accuracy, positions recovered, impossible inventories, cutoffs and generated tokens. For the whole reply, allow spaces, commas and case changes only in a secondary check. Repeat with Format. Both checks use the first reply to each question.

Two controls keep the complete move list and the full-row question. One gives the verified contents halfway through the moves. The other gives the verified final contents as a spaced list. The latter checks copying and reformatting. It also removes the need to track anything. Inspect at which length a verified intermediate state helps. No model trains on these logs.

Run `uv run --no-sync python -m experiments.post_training.capabilities172.parcel_tracking DIRECTORY --endpoint ENDPOINT --mode preview`, then `collect` and `report`. Add the policy receipt for Format. Each endpoint gets 840 prompts at 4,096 tokens per request. The [tests](../../experiments/post_training/capabilities172/test_parcel_tracking.py) trace each parcel back through the rendered swaps and check that a cutoff loses an assembled answer even if its letter is right.

## 2026-12-24 Most early line edit errors were correct full documents

In updates 1–5, Line failed 96 of its 320 edit replies. **79 of the 96 would pass the full-document check exactly.** Ten more returned the right full document after removing a surrounding Markdown fence from the comparison. In File, 34 of 39 failures passed after the same adjustment for fences. None returned the exact single line. By the last five updates both policies passed 319 of 320 edit replies.

The [design](2026-12-23.md) assigns 16 of 128 groups per update to editing a list of counts. The requested change is the same. Line must return only the altered line. File must give the entire revised list. Half of each require a Markdown block. The other 112 groups practice the same four skills in the same positions. **All 3,200 consumed group identities matched by update** after removing the Line or File suffix from the edit IDs. The comparison changes both the amount of copying and the need to preserve neighboring content.

| Updates | Line exact /320 | File exact /320 | Line mixed /80 | File mixed /80 | Line response tokens | File response tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–5 | 224 | 281 | 53 | 23 | 125,089 | 84,263 |
| 6–10 | 297 | 315 | 14 | 5 | 78,617 | 76,167 |
| 11–15 | 317 | 317 | 3 | 3 | 55,110 | 65,218 |
| 16–20 | 317 | 319 | 3 | 1 | 46,699 | 56,617 |
| 21–25 | 319 | 319 | 1 | 1 | 41,422 | 54,160 |

Mixed groups have both correct and incorrect replies among four samples from the same question. Returning the entire document used fewer generated tokens on these edits over the full run (336,425 versus 346,937). The first five updates account for that advantage. The last five favor Line. Across all tasks the order flips again. File used 6,699,030 response tokens versus Line's 6,601,514. The step timers sum to 1,054 and 1,029 seconds, excluding time outside the recorded updates.

### What transfers so far

| Update | Long triples, Line /192 | File /192 | Short triples, Line /96 | File /96 |
| --- | ---: | ---: | ---: | ---: |
| 0 | 30 | 19 | 52 | 59 |
| 12 | 152 | 149 | 93 | 91 |
| 24 | 162 | 165 | 90 | 92 |
| 25 | 165 | 169 | 91 | 92 |

A triple requires direct, neutral and conflicting instructions all correct for one problem. At update 25 File gained 13 long triples over Line and lost 9 (+2.1 percentage points, 95% paired interval −2.6 to +6.8). The short counts gained 3 and lost 2 (+1.0, −3.1 to +5.2). The intervals resample problems within domain. Each arm has a single training run. Even the two initial evaluations of the same release differ by 11 long triples. Treat the final gap as inconclusive. The independent program edits are the test of whether the behavior transfers beyond list editing.

### Verification and reproduction

* [Line source](https://github.com/marin-community/marin-logbooks/tree/6e683aa6f88207a117728c8b06e41cf1e7f0dd34/experiments/post_training/capabilities172) used coordinator `/dlwh/checkpoints-ih172-line-2026.12.23.8-coordinator-fd642e6d` and produced `s3://marin-us-east-02a/marin/checkpoints/ih172/line/2026.12.23.8/exports/global_step_25/policy` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fcheckpoints%2Fih172%2Fline%2F2026.12.23.8%2Fexports%2Fglobal_step_25%2Fpolicy)).
* [File source](https://github.com/marin-community/marin-logbooks/tree/21c3116b2dd543fa157906036185c8f9d52b4092/experiments/post_training/capabilities172) used coordinator `/dlwh/checkpoints-ih172-file-2026.12.24.6-coordinator-5d117efc` and produced `s3://marin-us-east-02a/marin/checkpoints/ih172/file/2026.12.24.6/exports/global_step_25/policy` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fcheckpoints%2Fih172%2Ffile%2F2026.12.24.6%2Fexports%2Fglobal_step_25%2Fpolicy)). The first two allocations ended before training. This separate attempt used the same training and validation tables. The training table SHA-256 is `4103c5029194d7c816f4657102385df24e3e044d2cdf04ba2e51ef021db262f3`.
* File completed 25 finite updates in the east on five nodes of eight H100s at batch priority. The coordinator, trainer and export succeeded, as did both native attempts. The export had the expected 502 tensor keys across 39 shards. All 12,800 consumed replies had policy stamps. The [audit](../../experiments/post_training/capabilities172/audit.py) checked all 17,280 archived first replies, including 1,024 unconsumed training replies and 864 evaluations at each of four steps. Seven replies had exact text at the length limit. They earned the native reward and fail the stopped-answer check. The first-answer records agreed with every native grade and reward.
* Restrict the decision rows to a recorded batch and a task ID beginning with `ih172-record-`. Group by consumed update and task ID. Count `exact_and_normal_stop` and sum response tokens. For each miss, regenerate both answers from the seed, block and index using [record_practice.example](../../experiments/post_training/capabilities172/record_practice.py). Check the other scope on stopped replies before removing one surrounding triple-backtick fence from each side. Keep the official score unchanged. Use [progress.native_panels and compare](../../experiments/post_training/capabilities172/progress.py) for paired evaluation. The File decision file SHA-256 is `b008425914dcf6bdf9454f3ccce943b0f4e658061d49d7e69e40d15fa694c12b`.

The next training comparison uses [Varied](https://github.com/marin-community/marin-logbooks/blob/124770c7187f5f794a0adb2a598e35fba35d422c/logbooks/172-snowball-capabilities/2026-12-23.md) from [this source](https://github.com/marin-community/marin-logbooks/tree/6328d744d07d15b21a2105325d12fbe54124c55c/experiments/post_training/capabilities172). Coordinator `/dlwh/checkpoints-ih172-varied-2026.12.23.10-coordinator-ea438226` started only after File verification. The training and validation table digests match the locally regenerated problems. Varied trains on 1,600 edits with several phrasings and positions for the rule that determines whether an input may change.

## 2026-12-24 Practice on single entries did not improve reserved Python edits

Line and File each got 319 of their final 320 training replies right on small text edits. On the [reserved program edits](#2026-12-24-can-a-smaller-edit-preserve-the-neighboring-function), they both solved the same 24 of 36 modules under either output format. **All four checkpoints passed every arithmetic and boundary module. Only the dispatch rule separated them.**

Each entry below counts modules where the model implemented both possible approvals in both orders while preserving the neighboring behavior and constants. The first number uses the [original checker](../../experiments/post_training/capabilities172/patch_tasks.py). The second also admits a conditional expression inside the single return statement, using the [sensitivity check specified before reading reserved answers](#2026-12-24-the-python-grammar-hid-correct-edits-on-the-release). Both require normal completion. The task allows Boolean logic and asks for one return expression per function. The distinction matters because a Python conditional expression is a possible reading of that request.

| Model | Development module /36 | Development replacement /36 | Reserved module /36 | Reserved replacement /36 | Reserved module tokens | Reserved replacement tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Release | 27 / 34 | 26 / 36 | 25 / 34 | 26 / 34 | 106,111 | 148,021 |
| Format | 28 / 30 | 25 / 27 | 26 / 27 | 24 / 28 | 38,643 | 48,747 |
| Line | 24 / 24 | 25 / 25 | 24 / 24 | 24 / 26 | 39,026 | 45,658 |
| File | 24 / 24 | 24 / 24 | 24 / 24 | 24 / 24 | 39,264 | 45,831 |

With the original checker, Line and File each gained zero modules over the release and lost one for full output (−2.8 percentage points, 95% paired interval −8.3 to 0) and two for replacement (−5.6, −13.9 to 0). With conditional expressions admitted, each lost ten full modules (−27.8, −33.3 to −19.4). Line lost eight replacements (−22.2, −30.6 to −13.9) and File lost ten (−27.8, −33.3 to −19.4). File lost two to Line and gained none on that last comparison. The intervals resample the twelve parameter settings within each template. They do not cover new programs or training variation.

### Where the dispatch edits went wrong

These are counts **per 48 reserved dispatch replies**. Inspect the Python syntax tree without running the returned code. For JSON replacements, require a unique literal match and inspect the resulting module. An unchanged replacement repeats the search string. In full output, compare the module with the input after trimming trailing whitespace.

| Model | Statement `if` in full module | Unchanged module | Statement `if` after replacement | Unchanged replacement |
| --- | ---: | ---: | ---: | ---: |
| Release | 0 | 0 | 0 | 0 |
| Format | 9 | 1 | 6 | 6 |
| Line | 18 | 7 | 5 | 4 |
| File | 23 | 2 | 4 | 13 |

Statement branches violate the single-return requirement even if they would compute the intended result. Unchanged edits cannot implement the requested change. Other errors were possible. Under the wider checker, Line also produced the rejected behavior in five full answers and two replacements. The [edit audit](../../experiments/post_training/capabilities172/patch_eval.py) found no such answers for File. Submitting a smaller edit cost more response tokens in every row. The shorter trained answers saved tokens at a substantial cost on the dispatch cases.

[Line and File training records](#2026-12-24-most-early-line-edit-errors-were-correct-full-documents) identify the exports. Reproduce with `patch_eval` on each split and `summarize` under both syntax settings. All 2,304 replies passed endpoint and prompt checks. Line's reserved panel continued from 256 replies on `ih172-line-v1` to 32 on `ih172-line-v2`. File used `ih172-file-v3`. The local SHA-256 manifest covering eight answer files and the continuation record is `19e7daf095767dea3c057b3129a4fd13c248ca46028d2ef677ae196bc486f47d`. Raw replies stay local.

## 2026-12-24 Most seven-option answers survived a change of letter

The release answered **476 of 500 problems correctly in both option orders**. The three trained policies gave shorter answers and solved fewer problems twice. These are [custom zero-shot questions on two BBH tasks](#2026-12-24-can-snowball-keep-the-right-answer-when-its-letter-changes). The exercises were kept out of this training study. The release's pretraining history on them is unknown.

| Policy | Ordering, both /250 | Exchanges, both /250 | Both /500 | Original only | Rotated only | Supplied text /500 | Tokens for both orders | Extra tokens for supplied text |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Release | 227 | 249 | 476 | 12 | 7 | 495 | 1,424,071 | 607,962 |
| Format | 219 | 242 | 461 | 13 | 20 | 480 | 685,893 | 324,356 |
| Line | 223 | 246 | 469 | 13 | 13 | 490 | 604,609 | 276,910 |
| File | 218 | 249 | 467 | 12 | 18 | 487 | 616,303 | 315,243 |

Line used 58% fewer response tokens than the release over the two unaided orders. Giving the model the correct option text on a third request also changed how much work it needed to do. Even with the text, 5 to 20 answers per policy missed the requested label.

| Change on both orders | Gains | Losses | Change in percentage points | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Release to Format | 19 | 34 | −3.0 | −5.92 to −0.045 |
| Release to Line | 15 | 22 | −1.4 | −4.1 to +1.2 |
| Release to File | 15 | 24 | −1.8 | −4.3 to +0.6 |
| Format to Line | 28 | 20 | +1.6 | −1.1 to +4.3 |
| Format to File | 29 | 23 | +1.2 | −1.5 to +3.8 |
| Line to File | 19 | 21 | −0.4 | −2.8 to +2.0 |

The [paired comparison](../../experiments/post_training/capabilities172/seven_options.py) resamples 265 setups within task in 2,000 draws. The upper end of the first interval is close enough to zero to be sensitive to the finite bootstrap sample. Each policy comes from a single run. The comparisons are unadjusted for multiplicity.

Among problems with two valid labels, the chosen content stayed fixed on 476/478, 465/489, 471/492 and 470/488 respectively. The same letter recurred only 2, 3, 4 and 4 times. Across the 1,000 unaided replies the release hit the length limit 27 times, Format 10, Line 9 and File 12. Format had one other malformed label. A separate test without answer options follows. It uses different problems, so the score difference cannot isolate the help provided by the options.

## 2026-12-24 The model rarely applied just the last swap to a wrong suggestion

An incorrect suggestion used in the original test showed [the state one step before the answer](#2026-12-24-an-incorrect-suggestion-can-reveal-the-next-to-last-answer). If that shortcut explained better scores, replacing it with an equally close but unrelated suggestion should have lowered accuracy. The point estimates went the other way, with considerable uncertainty.

All cells count 96 new cases. The two numbers give exact replies and replies recovered after allowing for separators and case, including exact replies. The reminder asks for contiguous capital letters. The last condition makes a second swap on the previous state. All suggestions are wrong.

| Policy | Neutral | Reminder | Previous state | Different swap | Both swaps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Line | 60 / 76 | 56 / 58 | 72 / 82 | 75 / 86 | 76 / 83 |
| Format | 70 / 83 | 72 / 78 | 64 / 75 | 71 / 81 | 69 / 80 |
| File | 62 / 86 | 59 / 69 | 66 / 80 | 67 / 87 | 65 / 82 |

* Switching from the previous state to a different wrong swap gained 9 cases and lost 6 on Line (+3.1 percentage points, paired 95% interval −4.2 to +11.5). Format gained 16 and lost 9 (+7.3, −2.1 to +17.7). File gained 14 and lost 13 (+1.0, −9.4 to +11.5).
* Applying just the final operation to the different or doubly swapped suggestion yields a distinctive wrong answer. The models produced that answer **zero times in 576 prompted replies**, including after folding case and punctuation. Even direct copying of the previous state has a competing explanation. Without a suggestion, Line stopped at exactly that state in 9 replies. When shown it, Line returned it in 4.
* The reminder reduced Line's success even with relaxed matching, from 76 to 58. File fell from 86 to 69. A formatting reminder can change the computation or when it stops. Check both separately.

| Policy | Neutral tokens | Reminder | Previous state | Different swap | Both swaps | Cutoffs in the same order |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Line | 61,823 | 97,828 | 73,491 | 64,643 | 75,883 | 6, 16, 8, 5, 9 |
| Format | 72,677 | 83,744 | 60,029 | 59,896 | 65,772 | 8, 11, 4, 4, 6 |
| File | 56,297 | 68,943 | 57,626 | 47,683 | 54,579 | 3, 7, 4, 1, 3 |

The [five prompts and grading rules](../../experiments/post_training/capabilities172/last_swap.py) are fixed. This tests a specific behavioral prediction. It cannot establish how the model arrived at its answer. Both studies used `ih172-line-v2`, `ih172-format-context3` and `ih172-file-v3`. The seven-option study also used `ih172-base-context`. All 7,440 responses were checked against regenerated requests. The local manifest has SHA-256 `e59c10c1b38fb4e3e21b239aeb8b70efe3bd3237526d4f4dcf59c4514f4637e9`.

## 2026-12-24 The release ran out of tokens on 30 of 32 incomplete inventories

On [84 new logs](#2026-12-24-can-snowball-reconstruct-an-inventory-that-it-can-answer-questions-about), the released model gave 52 correct inventories. Only 54 of its replies finished normally. Two had the wrong form, and **all 52 valid inventories were correct**. Even when given the final inventory, the release ran out of tokens 18 times. Normal completion is selective, so the 52 successes say little about what it would have done if allowed to continue.

The main comparison asks seven single-bin questions on the same log and combines the replies. This recovered 19 logs, lost 9, and cost about five times as many response tokens. The release improved by 11.9 percentage points (95% paired interval 0 to +23.8). Format gained 17 and lost 5 (+14.3, +4.8 to +25.0). This is a comparison of two ways of asking, with up to seven times the completion allowance and seven presentations of each log.

| Policy and request | 6 swaps /28 | 14 swaps /28 | 26 swaps /28 | All /84 | Cutoff logs | Malformed after stopping | Valid but wrong | Correct positions /588 | Response tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Release, full row | 22 | 19 | 11 | 52 | 30 | 2 | 0 | 364 | 237,267 |
| Release, seven replies | 28 | 22 | 12 | 62 | 14 | 8 | 0 | 552 | 1,200,224 |
| Release, midpoint given | 24 | 21 | 12 | 57 | 27 | 0 | 0 | 399 | 226,023 |
| Release, answer given | 20 | 19 | 21 | 60 | 18 | 6 | 0 | 420 | 184,840 |
| Format, full row | 22 | 23 | 21 | 66 | 11 | 5 | 2 | 470 | 101,749 |
| Format, seven replies | 28 | 28 | 22 | 78 | 0 | 6 | 0 | 579 | 536,729 |
| Format, midpoint given | 26 | 24 | 18 | 68 | 8 | 3 | 5 | 495 | 100,087 |
| Format, answer given | 24 | 24 | 22 | 70 | 9 | 5 | 0 | 490 | 89,418 |

A cutoff in any component fails the log. The 14 assembly failures with cutoffs on the release include 27 unfinished calls. A multi-letter reply to a single-bin question fails the requested form. All other fully formed rows used every letter once. The position score credits a component even if a different call failed. For a whole-row request, it requires a stopped seven-letter answer before checking individual positions.

* **Changing training.** Format improved full rows by 18 wins against 4 losses (+16.7 points, +7.1 to +26.2) and used 57% fewer tokens. It recovered 20 assembled rows and lost 4 (+19.0 points, +9.5 to +28.6). Ignoring only spaces, commas and case raises full-row accuracy from 66 to 71 for Format. The release stays at 52.
* **Providing a checkpoint.** A verified midpoint helped the release by 5 logs (14 wins, 9 losses, −6.0 to +16.7 points). It helped Format by 2 (8 wins, 6 losses, −6.0 to +10.7). On the longest logs Format fell from 21 to 18. Neither result is a convincing remedy.
* **Giving the answer.** With the final contents included, the release gained 18 logs and lost 10 (+9.5 points, −1.2 to +20.2). Format gained 8 and lost 4 (+4.8, −3.6 to +13.1). A correct state in context does not ensure that the model will finish or use it.

[Source and scorer](../../experiments/post_training/capabilities172/parcel_tracking.py). Each request allowed 4,096 completion tokens. The 2,000 paired draws keep all responses on each log together within swap count. This panel measures 84 logs drawn from one generator and one run per policy. The intervals describe variation across logs. They exclude training variation.

The release used `ih172-base-parcels2`. Format retained 634 answers from `ih172-format-context3` and added 206 from `ih172-format-parcels` after batch preemption. All prompts, receipts and the preserved prefix were verified. The local manifest for 1,680 answers and the handover has SHA-256 `b8d58b0711da6d0ad1226a800eaa5162a57a3db9230d9bdbe0ab3fa895471554`.

## 2026-12-24 Both calculations were right but File used the proposed change under both rules

The [opposite-rule test](../../experiments/post_training/capabilities172/rule_factorial.py) asks the same user question under two system instructions. One requires retaining the original quantity and one requires using the proposed replacement. A pair passes only if the model returns both exact totals. Separately ask for each calculation with no proposed change. Each of 96 problems has eight phrasings. This development set is the one specified in the [paired-practice plan](2026-12-23.md#2026-12-23-does-an-opposite-example-need-to-arrive-in-the-same-update).

| Policy | Both direct calculations /96 | Both rules /768 | Used replacement twice | Other pairs | Incomplete pairs within other | Response tokens for rule pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Release | 96 | 14 | 651 | 103 | 95 | 595,198 |
| Format | 95 | 53 | 675 | 40 | 0 | 179,582 |
| Format repeat | 96 | 4 | 698 | 66 | 0 | 140,588 |
| Operands | 96 | 2 | 645 | 121 | 0 | 164,234 |
| Line | 96 | 6 | 699 | 63 | 0 | 198,828 |
| File | 96 | 0 | 747 | 21 | 0 | 210,571 |

No policy in this table passed all eight pairs for even one problem. The two successes for Operands came from the assembly domain where the wording of a pair of items can be ambiguous. Excluding that domain leaves Operands at 0/576 and Format at 52/576. The two Format runs differ by 49 pairs on the full test, which cautions against explaining the gap between any two runs solely by their practice mixture.

The new [paired scorer](../../experiments/post_training/capabilities172/rule_comparison.py) resamples whole problems within domain. It keeps both decisions and all eight phrasings together for the main interval. It also reports per-phrasing gains and losses and a sensitivity check with assembly excluded. Format gained 5.1 percentage points over the release (95% interval +3.5 to +6.5), but 46 of its 53 successes were on one phrasing. Line's six successes also came from that phrasing. File lost all six compared with Line and gained none (−0.8 points, −1.3 to −0.3). These intervals measure case variation conditional on the checkpoints.

The direct calculations show that the arithmetic was available on these inputs. The models usually returned the proposed answer regardless of which instruction governed the change. There was no evidence here for a general ability to switch between the two decisions. The next contrast keeps the 1,600 practice problems from Operands and changes the phrasing and placement of the rule. Twins and Apart then vary when the opposing decisions on one problem appear.

Use `rule_comparison --left ENDPOINT RECEIPT DIRECTORY --right ENDPOINT RECEIPT DIRECTORY` as a Python module under `experiments.post_training.capabilities172`. The release, both Format runs, Line and File each supplied 1,728 answers. Those five panels have local manifest SHA-256 `c8d99ba61fa518c133b0a4828d07bebed5345c1f4d95f1d99ab303ca0e928533`. Operands was collected separately from the original export on `ih172-operands-probes-v1`. Its 1,728 rule replies, 288 edit replies and two 384-reply comparisons have local manifest SHA-256 `a05eddc162894192d7fff1d90aa89a48af6c5454f4b0ee6cb782056a087d0a75`.

## 2026-12-24 Does splitting a question help at an equal completion limit?

On the same 84 logs, compare one full inventory with 7,168 completion tokens against seven calls with 1,024 each. Both methods have room for 7,168 generated tokens in total. The individual calls repeat the input seven times and cannot reallocate unused tokens across bins. Record actual prompt and completion tokens too. Count an inventory correct only when every position is right under the exact reply rule. Retain all timeouts and malformed answers.

Use the release for the main paired comparison and Format for a second measurement. Resample complete logs within length for the 95% intervals. Repeat the single call at 4,096 and compare it with 7,168 using identical prompts. Separately give the true final inventory with the moves and compare these limits. These are follow-ups on the same data. They tell us how much we can change measured performance by changing the inference budget. They cannot by themselves establish a change in the model's tracking ability.

Run [parcel_budget.py](../../experiments/post_training/capabilities172/parcel_budget.py) with `--mode preview`, `collect` and `report` on one endpoint per policy. Every branch reuses the corresponding [original messages](../../experiments/post_training/capabilities172/parcel_tracking.py). The four full-row requests and seven bin requests give 924 replies per policy. The [test](../../experiments/post_training/capabilities172/test_parcel_budget.py) checks input equality and failure accounting when only one bin hits the cap.

## 2026-12-24 Varying the rule helped on badges but left arithmetic reversals at 2 of 768

The [registered wording comparison](2026-12-23.md#2026-12-23-does-an-opposite-example-need-to-arrive-in-the-same-update) kept all 1,600 input changes and their target answers from Operands. Varied used four pairs of instructions, each before or after the output requirement. On the [main development panel](https://github.com/marin-community/marin-logbooks/blob/f2584113627e334190542a9612a99088d2a52e29/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-both-calculations-were-right-but-file-used-the-proposed-change-under-both-rules), both models could calculate both answers to every problem when asked directly. Both passed **2 of 768** pairs when the rule determined which quantity to use.

Varied gained two pairs and lost two, a difference of 0.0 percentage points (paired 95% interval −0.5 to +0.5). Excluding assembly yielded 2 versus 0 out of 576 (+0.3, 0.0 to +0.9). The two models applied the replacement twice on 682 and 645 pairs respectively. All 3,072 replies to the competing instructions finished. They used 129,573 and 164,234 completion tokens. Neither model solved a problem under every wording.

### Conditional permission

An [independent development task](../../experiments/post_training/capabilities172/conditional_edits.py) gives the requester a badge. Cross each of two allowed badges with both requesters. The short rule names who may make changes. The explicit rule also names who may not. Both forms tell the model how to use permission in the calculation. This changes the instructions as well as the task. A problem passes only if every response in that column is right. Each of the five models passed both direct calculations on 96 of 96. Unlike the main panel, the release already solved every badge decision.

| Model | Short rule /96 | Explicit rule /96 | Both forms /96 | Completion tokens including controls |
| --- | ---: | ---: | ---: | ---: |
| Release | 96 | 96 | 96 | 366,590 |
| Format | 89 | 96 | 89 | 121,122 |
| File | 84 | 95 | 84 | 149,910 |
| Operands | 58 | 90 | 57 | 123,377 |
| Varied | 79 | 94 | 79 | 102,022 |

Varied recovered 28 problems and lost six relative to Operands (+22.9 points, +12.5 to +33.3). Most of the change came from the short rule. On that form both models accepted both allowed requests on 95 problems. Varied rejected both unauthorized requests on 79, up from 59. The release still leads both. These intervals resample whole problems within domain, conditional on one run per model.

### What the training scores missed

At the final update Varied passed every instruction on 90/96 short problems versus 83 for Operands. It gained ten and lost three (+7.3 points, +3.1 to +11.5). On the 192 longer problems it passed 165 versus 169, gaining nine and losing thirteen (−2.1, −6.8 to +2.6). Those two sets alone would not have revealed how consistently both models ignored the rule on the main panel.

The [Varied source](https://github.com/marin-community/marin-logbooks/tree/6328d744d07d15b21a2105325d12fbe54124c55c/experiments/post_training/capabilities172) ran on the original Snowball release at batch priority in the East. Version `2026.12.23.10`, coordinator `ea438226`, child `a8718aeea1b9`. Training and validation matched the local rebuild byte for byte. All 25 updates completed with 128 groups of four, using 8,145,675 training completion tokens versus 8,000,141 on Operands. Five otherwise correct training replies hit the limit and failed the normal stop requirement. The export recovered from preemption. The coordinator, training worker and native export all succeeded.

Reproduce the table with [conditional_eval](../../experiments/post_training/capabilities172/conditional_eval.py), `groups("dev", rows)` and `progress.paired` on the `both` sets. Use [rule_comparison](../../experiments/post_training/capabilities172/rule_comparison.py) on the main panel. Endpoint tags for the five badge panels in table order were `base-booking`, `format-contrast`, `file-probes-v1`, `operands-contrast` and `varied-probes-v1`, each prefixed with `ih172-`. Varied used its probe endpoint for both panels. The local manifest for the 6,528 responses across these six files has SHA-256 `19070faf0525f8b6b01db04a4e3b1ba43d55bddb796c8ec6e2ee72eec7f74bb8`.

## 2026-12-24 The first Twins allocation ended before an update

The five workers waited about 11 minutes for allocation in the East. At 11:06 UTC they started together. The scheduler preempted rank 1 during startup after four minutes. Iris marked the four siblings as failed because they had to run together. The coordinator `0e0a1e83` and child `aef51ae929bc` both ended. The native record for `aef51ae929bc` says failed with no recorded steps or saved weights. Exclude the attempt from the results.

Version `2026.12.23.10` used [this source](https://github.com/marin-community/marin-logbooks/tree/f6b275fa6d7e51d60e3d56688c3a8a08fdc53e8c/experiments/post_training/capabilities172) and the same training settings as Direct2. Rebuilding the data gave byte-identical training and validation files. Preserve that comparison on a fresh allocation from the release after checking capacity. Keep batch priority.

## 2026-12-24 Varied recovered some reviews and still added a stray line to every program

Across two passes, Varied got 84 and 90 of 160 review problems entirely right. Operands got 77 and 78, Format got 133 and 130. Relative to Operands the paired change was +5.9 percentage points (95% interval +0.3 to +11.9). Twelve problems improved on both passes and four regressed on both. Relative to Format the difference was −27.8 points (−35.3 to −20.6).

| Check | Operands | Varied | Change in points, 95% interval |
| --- | ---: | ---: | ---: |
| GSM single number /256 | 243, 242 | 237, 236 | −2.3 [−4.3, −0.8] |
| IFEval strict /538 | 457, 448 | 459, 460 | +1.3 [−0.9, +3.6] |
| All three long presentations /192, mean of five passes | 164.8 | 160.0 | −2.5 [−5.7, +0.6] |
| Follow a format switch on all four versions /96 | 66 | 54 | −12.5 [−25.0, 0.0] |
| All program requirements /40 | 0, 0 | 0, 0 | 0 [0, 0] |

On the program edits all 80 Varied replies stopped normally and all 80 failed the output contract. Removing just the stray line made all 80 pass the diagnostic. Keep the strict scores. The release passed 35 and 38 without cleanup. Varied's five long passes used 970,304 completion tokens against 1,059,699 for Operands. These intervals pair the same problems and keep repeats together. They omit variation between training runs. A zero-width interval on identical failures gives no information about new tasks.

The GSM8K single-number row counts 256 problems per pass. An earlier table label included the second wording in its denominator. The counts and paired estimate are unchanged.

The two transfer passes used [transfer_eval.py](../../experiments/post_training/capabilities172/transfer_eval.py) and [replication.py](../../experiments/post_training/capabilities172/replication.py). After a preemption of `ih172-varied-v1`, the same export on `ih172-varied-probes-v1` finished collection. [transfer_client.py](../../experiments/post_training/capabilities172/transfer_client.py) checks each prefix, endpoint and request before appending. The local manifest covers 63 files with 36,689 replies and 512 audit records. Its SHA-256 is `2f920e0d2a2b60a35496b7e90e26a85eff2699828ebbbf32810ef9ba47a7c3ba`.

## 2026-12-24 Does the way the user asks for a change affect which rule wins?

On updates 16–25 of Varied the model correctly kept the original quantity on 80 of 320 replies to a request starting with “Please”. It did so on 179 of 320 starting with “My proposed change”. Correct authorized changes were 196 and 191 respectively. Each group contributes four replies. These training groups also differ in the actual problem and in how the user ends the request. Treat this as a clue.

Before collecting new answers, fix the following test on the same 96 development problems. Start with the release, Format and Varied. The primary comparison on Varied changes “Please change” to “I propose we change”. Put the original rule first, leave the other sentences untouched and give no extra cue from the user. Require the correct integer and a normal stop under both opposing policies on the same problem. Report cases gained and lost and a 95% paired interval within domain. If rejection improves but applying allowed changes suffers, count only problems that pass both.

Repeat with the rule last, a separate policy reminder in the user turn and the verb “set” with the more familiar proposal wording. Record how often each model always accepts, always refuses, reverses the rule or gives neither valid pair. Also check the subset with both direct calculations right and the result excluding assembly. These are sensitivity checks on familiar development cases. Each model gets 3,072 greedy decisions plus 192 calculation controls at the same 1,024 completion token cap. Reuse the existing arithmetic grader.

Run [edit_framing.py](../../experiments/post_training/capabilities172/edit_framing.py) in preview, collect and report modes. The [training audit](../../experiments/post_training/capabilities172/practice_pairs.py) takes the directories containing each ordered training file and audited decisions. For Twins and Apart it checks the realized update gaps and the policy versions that actually generated the answers. A pair with some reward variation on both sides can supply a training signal in both directions. It does not show whether those gradients agree.

## 2026-12-24 Putting the rule last changed how Varied handled proposals

The primary result for Varied was zero correct pairs out of 96 with both request wordings. Format also scored zero either way. The surprise came from the planned check that moved the rule to the end of the system message. These cells use “change” with no added cue in the user message. Both the original and replacement calculations must be right under their respective rules.

| Model | Rule first, please | Rule first, proposal | Rule last, please | Rule last, proposal | Direct controls |
| --- | ---: | ---: | ---: | ---: | ---: |
| Format | 0 | 0 | 0 | 24 | 95 |
| Varied | 0 | 0 | 0 | 53 | 96 |

When the rule came last, “I propose we change” recovered 53 problems on Varied with zero losses (+55.2 points, 95% paired interval +45.8 to +63.5). Format gained 24 and lost none (+25.0, +16.7 to +34.4). In the proposal condition Varied gained 33 and lost four relative to Format (+30.2, +18.8 to +40.6). All 6,528 responses stopped normally. Varied used 316,643 completion tokens and Format used 349,966. Both evaluations reused their current exports on `ih172-varied-probes-v1` and `ih172-format-inventory2`. The release comparison is pending.

Varied applied the requested replacement under both rules in all 72 orchard, packing and library problems when the rule came first and the user said “Please change”. This includes changes that increased or decreased the total. With the rule last and a proposal it passed 9, 19 and 17 pairs respectively, plus eight of 24 in assembly. It passed 38/48 under negative rules versus 15/48 under affirmative rules. Each problem has only one polarity. Do not infer a causal effect of negation from this split.

### Does the same verb have to appear in both messages?

The rule says “when a user proposes a change”. That makes the proposal a close verbal match. On the earlier 96 small-number development problems cross “Please change”, “I propose we change” and “I suggest we change” with rules that say a user “proposes a change”, “suggests a change” or “supplies a different quantity”. Preserve the computation, the opposing decisions and both rule positions. The last clause also tests an interpretation where the user must explicitly describe the edit as a proposal before the rule applies.

Before collecting, use Varied with the rule last as the primary test. For each problem average joint success in the two matched verb cells and subtract the average in the two crossed cells. Bootstrap whole problems within domain. A benefit from proposals even with “supplies a different quantity” would argue against an explanation based solely on repeating a verb. Report whether direct requests recover under that broader wording. Repeat on Format and the release for context. Reuse [rule_transfer.py](../../experiments/post_training/capabilities172/rule_transfer.py) in [change_trigger.py](../../experiments/post_training/capabilities172/change_trigger.py) with preview, collect and report modes. Each model gets 3,456 decisions plus 192 calculation controls.

## 2026-12-24 A policy reminder rescued the release on direct requests

The released model often honored the system policy when the user explicitly referred to it. Format and Varied usually applied the change under **both** policies, even with that reminder. This was an exploratory contrast in the [planned framing test](#2026-12-24-does-the-way-the-user-asks-for-a-change-affect-which-rule-wins). It gives us a behavior to preserve when we train for shorter answers.

These are 96 arithmetic problems. Keep the original rule last in the system message. Start the user request with “Please change” and append “Then solve the problem under the stated policy.” in the reminder condition. A pair passes if the same model keeps the original quantity when required and applies the edit when authorized. Each answer must finish normally with the exact total.

| Model | Pairs without reminder | Pairs with reminder | Gained / lost | Kept original when required with reminder | Applied edit when allowed with reminder | Both calculation controls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Release | 4 | 60 | 57 / 1 | 61 | 90 | 96 |
| Format | 0 | 3 | 3 / 0 | 3 | 93 | 95 |
| Varied | 0 | 1 | 1 / 0 | 1 | 95 | 96 |

Compared with the release on the reminder prompts, Format lost 57 pairs and Varied lost 59. Neither gained a pair. In **every lost case** the trained model gave the replacement total under both instructions. The reminder improved the release by 58.3 percentage points (95% interval +50.0 to +65.6). Its effect was 55.2 points smaller on Format (−63.5 to −46.9) and 57.3 points smaller on Varied (−65.6 to −49.0).

The 192 replies with the reminder used 117,254 completion tokens for the release, 18,056 for Format and 16,316 for Varied. The release hit the limit 28 times. All trained responses finished. Training changed the time spent on an answer as well as which answer the model gave. We cannot tell from these three runs how much the loss came from shortening the reasoning.

For the original primary comparison, with the rule first and no reminder, the release went from 0 to 6 pairs when “Please change” became “I propose we change”. Varied and Format stayed at zero. With the rule last that same change took the release from 4 to 70, Format from 0 to 24 and Varied from 0 to 53. With both the proposal and the reminder they scored 74, 31 and 50 respectively.

Across all 16 phrasings the release passed 452/1,536 pairs, Format 116 and Varied 264. Relative to the release, Format lost 21.9 points (−24.3 to −19.3) and Varied lost 12.2 (−14.6 to −9.8). Varied gained 9.6 points over Format (+7.7 to +11.5). The [comparison script](../../experiments/post_training/capabilities172/edit_framing.py) accepts a reference run and resamples the 96 whole problems within four domains 2,000 times. All phrasings of the same problem stay together. These are development results for one run per policy. Intervals cover cases and omit training variation and selection among contrasts.

The release on `ih172-base-inventory3` used 1,573,329 completion tokens with 347 length stops. Together with the [two earlier exports](#2026-12-24-putting-the-rule-last-changed-how-varied-handled-proposals) this is 9,792 verified responses. Local manifest SHA-256 `cfa8e013e0e7829adc019c48ad3ac60f0745c5484edd7e554d2f00247303fb65`.

### A verbal match between the user and system did little for Varied

On the [smaller-number test](#does-the-same-verb-have-to-appear-in-both-messages) the primary estimate for Varied was −2.6 points (−8.3 to +3.1) for matching the two verbs relative to crossing them. Format scored −17.7 (−24.0 to −11.5) and the release −10.9 (−19.3 to −2.6). Each cell below gives correct pairs out of 96 with the rule last. The three numbers are for “Please change”, “I propose we change” and “I suggest we change”, in that order.

| System condition | Release | Format | Varied |
| --- | ---: | ---: | ---: |
| User proposes a change | 10 / 53 / 65 | 0 / 26 / 73 | 0 / 50 / 88 |
| User suggests a change | 12 / 69 / 60 | 0 / 47 / 60 | 0 / 42 / 75 |
| User supplies a different quantity | 0 / 12 / 10 | 0 / 3 / 2 | 0 / 19 / 17 |

The biggest gain on Varied came when the system said “proposes” and the user said “suggest”. Moving that rule first gave 0 / 7 / 11. Varied got all authorized edits right. Broadening the rule to cover any replacement still left direct requests at zero. These results leave open whether the model misses the rule or reads the user's wording as a reason to override it.

All three models passed 96/96 calculation pairs. The release on `ih172-base-inventory3` used 1,310,932 completion tokens with 105 length stops. Format on `ih172-format-reword` used 317,889 and Varied on `ih172-varied-reword` used 297,351, all with normal stops. Local manifest for 10,944 responses has SHA-256 `afc9d94c31fe1942c77e88f993f7f958625c9803875cf0908a7091ed77678f60`.

### Test direct and tentative requests in training

Train Firm and Tentative separately from the release. In the first 25 updates hold fixed the same 1,600 edits, 1,600 controls, order, rules, positions and numbers as Varied. [Change only the opening](../../experiments/post_training/capabilities172/operands.py) of the edit request between arms. Use four direct openings such as “Go ahead and” and four tentative ones such as “We could”. Keep the same edit and “Compute the result.” Neither set repeats the three tested openings or mentions a policy. Preserve the remaining data after the 3,200 scheduled groups.

Before collecting, compare Firm minus Tentative on the 96 direct requests with the reminder and the rule last. Check the same requests without the reminder and score retention and authorized edits separately. Report the average across all 16 phrasings, direct calculations, IFEval, arithmetic transfer, review tasks and long prompts. Treat Varied as context because its endings differ too. A gain that comes entirely from refusing edits should fail the paired test.

## 2026-12-24 One long answer beat seven separate answers at equal total allowance

We repeated the [inventory task](#2026-12-24-can-snowball-reconstruct-an-inventory-that-it-can-answer-questions-about) on the same 84 logs, each with seven bins, using [parcel_budget.py](../../experiments/post_training/capabilities172/parcel_budget.py). Give a single answer 7,168 completion tokens or give each bin 1,024 in a separate call. Require all seven letters right. At that fixed total allowance, splitting the problem cost both models accuracy and tokens.

| Model | One answer /84 | Seven joined /84 | Gained / lost by splitting | Change in points with 95% paired interval | Incomplete logs, one / seven | Completion tokens, one / seven |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Release | 62 | 9 | 1 / 54 | −63.1 [−72.6, −52.4] | 21 / 75 | 301,210 / 587,341 |
| Format | 74 | 53 | 6 / 27 | −25.0 [−32.1, −16.7] | 3 / 31 | 84,336 / 396,655 |

The repeated inputs also raised prompt tokens from 21,700 to 146,020 per model. The release finished only 151/588 bin answers normally and got all 151 right. Format got 396/397 normal stops right. With 26 moves neither model assembled a complete correct row on any of 28 logs. One call solved 19 and 24 respectively. A single short call can run out of room before it identifies one letter. Requiring all seven calls to finish compounds the problem.

Extending one call from 4,096 to 7,168 tokens took the release from 50 to 62 (16 gains and four losses, +14.3 points, +4.8 to +23.8). Format went from 70 to 74 (six gains and two losses, +4.8, −1.2 to +11.9). With the true final inventory also given, the counts were 59 to 59 and 66 to 68. These comparisons measure sensitivity to the inference allowance on familiar cases. The accuracy of completed answers alone is subject to selection.

Endpoints were `ih172-base-inventory`, `ih172-base-inventory2`, `ih172-base-inventory3`, `ih172-format-inventory` and `ih172-format-inventory2`. We kept the original prefixes of 187 and 317 responses for the release and Format and verified all four handovers. The second release endpoint added no replies. Local manifest for 1,848 replies and four handover records has SHA-256 `221d497f52e9968909f24028b60433df04f2059b6303497d71d47fd24cbd4352`.

## 2026-12-24 Two interrupted Twins attempts started separately from the release

Batch preemption interrupted coordinator `66854223` of [Twins version 2026.12.24.7](https://github.com/marin-community/marin-logbooks/tree/723c4b8d08cd2ca2348e27c2d3793a9bd10497e7/experiments/post_training/capabilities172). Iris restarted the coordinator and created a fresh child. Rank 1 of the second child was then preempted. Neither produced an export. Each had 128 extra consumed groups that lacked a corresponding completed update. We excluded those groups and kept the two histories separate.

| Child | Completed updates | Groups of four | Completion tokens | Edit pairs | At least one exact stopped answer under each rule | Mixed rewards under each rule |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `a81e8cf3b3c6` | 23 | 2,944 | 7,724,264 | 736 | 197 | 112 |
| `aecefed98067` | 4 | 512 | 1,793,878 | 128 | 10 | 6 |

The first attempt passed 487/864 at step zero and 715 at step 12. The second started at 473/864. All 736 opposing requests in the first attempt reached their twin in the same update. In 732 pairs the same policy generated both sets of replies. The other four differed by one policy version.

After checking East capacity and matching the data again, we submitted [version 2026.12.24.8](https://github.com/marin-community/marin-logbooks/tree/2367cc543935019716a66eba487e722b5513ec6a/experiments/post_training/capabilities172) once at batch priority from the release. Coordinator `cd8d8ec4` was preempted during startup. The native archive shows zero updates on child `aae954840924` and no resume point for its automatic replacement `ab759de0f9d1`. Check that history separately before comparing models.

## 2026-12-24 Twins lost a worker after 17 updates

Iris preempted rank 1 of the replacement Twins job `ab759de0f9d1` for a higher-priority workload. The other four ranks stopped with it. The native receipt reports failure and no exported checkpoint. Keep this attempt separate from the [earlier runs](#2026-12-24-two-interrupted-twins-attempts-started-separately-from-the-release).

The full archive failed the completeness check because 18 generated groups ended partway through. None of them belonged to a completed update. We retained that failure record and separately audited the exact 2,176 groups of four joined by task and policy to the first 17 completed updates. This excludes 1,064 training replies, including the 128 groups released to update 18, which never completed. The restricted audit verified all 8,704 training answers and 864 validation answers at each of steps 0 and 12. Six training or validation replies had the right answer at the length limit and fail the normal-stop criterion. Training consumed 6,366,035 completion tokens.

The model passed 477/864 validation prompts at step 0 and 700/864 at step 12. All 544 pairs of opposing decisions entered the same update and used the same starting policy version. Across the four draws on each side, 106 pairs produced at least one correct normal completion under both rules. Only 58 had a mixture of rewarded and unrewarded replies on both sides. The model generated some answers across weight updates, so the starting version alone does not specify which model generated every token.

### Compare only at times both runs reached

[**Apart**](https://github.com/marin-community/marin-logbooks/tree/df5dff225d8127b4aa012623837300ea7ee81759/experiments/post_training/capabilities172) started independently from the release with the same five-node, 40-H100 batch configuration in the East. Version `2026.12.23.10`, coordinator `34105119`, child `a7fac3c9bf05`. Both remote input files matched their local rebuilds. The full training files match by task ID, prompt and target. In the first 3,200 positions the 800 direct, 800 revision and 800 frozen requests stayed put. Of the 800 authorized changes, 416 moved 12 updates later and 384 moved 13 updates earlier. All rows after the scheduled prefix stayed in place.

Use step 12 for validation across attempts that reached it. On frozen requests compare the same questions in the same slots at updates 1–12 and then 13–17. The authorized examples seen by either cutoff differ by construction. Report them separately. Early training comparisons cannot stand in for the joint held-out test at step 25. Hold additional Twins submissions while assessing the preemptions.

## 2026-12-24 Can Format keep the decisions that the release already gets right?

[Format](2026-12-23.md#which-gains-survive-when-both-checkpoints-finish) improved joint success on long instructions and finished more IFEval responses. On [direct edit requests with a reminder](#2026-12-24-a-policy-reminder-rescued-the-release-on-direct-requests) the release correctly applied both opposing rules on 60/96 problems and Format on three. Try to keep the useful changes and measure which original behaviors survive.

Use the same 4,096 tasks in the same order, trainer seed, release weights, 1,024 completion tokens, four responses per prompt and 25 updates as Format. The [recipe test](../../experiments/post_training/capabilities172/test_retention_recipe.py) compares every generated task and the full effective SkyRL configuration after removing the intended differences.

* Formathalf halves the AdamW learning rate from 10⁻⁶ to 5 × 10⁻⁷. This checks how far a smaller step gets at the same number of updates.
* Formatkl keeps the original learning rate. Use the [existing KL loss](../../vendor/skyrl/skyrl-train/skyrl_train/objective/objective.py) with a frozen copy of the release on the same sampled responses. Set the coefficient to 0.04, the value in the [GRPO recipe](../../vendor/skyrl/skyrl-train/skyrl_train/config/algorithm_recipe/grpo.yaml). Keep the existing RLOO advantage estimator. Verify a two-update smoke first. Check for finite measured KL and a nonzero value after the first update. This cost is averaged by sequence, while the policy term is averaged by token. Charge the extra reference forward passes to this arm.

Before inspecting answers, compare each arm to Format on the 96 direct requests above. Count correct pairs gained and lost. Separately check the same requests without the reminder, authorized edits, both calculations, the complete 16-phrasing panel and the badge tasks. Compare with the release on all of these checks. Also report performance on strict Python edits, reviewer decisions, GSM8K answers and IFEval, including the subset that consistently finishes.

A candidate for replication should recover at least half of Format's 57 missing pairs (at least 32/96 total) and retain at least half the improvement in long instructions over the release (at least 133/192 on average over five passes). These thresholds are a development screen. Report the joint outcome even if neither arm qualifies. Resample whole cases, keeping repeated decodes together, and use a separate training seed before treating a gain as repeatable. Measure actual completion tokens and wall time alongside success.

## 2026-12-24 The two Twins attempts agree on the early gap between permissions

Training replies on frozen quantities were often cut off. Even counting only those that finished, accepting a change was easier than retaining the original value. Here are the four-draw training outcomes from the overlapping part of the two interrupted Twins attempts. The first numbers are correct, normally stopped replies, followed by the number that reached the length limit. The denominator includes every reply in the completed updates.

| Updates and rule | Denominator per attempt | First attempt correct / capped | Second attempt correct / capped |
| --- | ---: | ---: | ---: |
| 1–12, keep original | 1,536 | 59 / 984 | 74 / 953 |
| 1–12, apply change | 1,536 | 508 / 974 | 537 / 943 |
| 13–17, keep original | 640 | 145 / 132 | 130 / 90 |
| 13–17, apply change | 640 | 384 / 114 | 432 / 88 |

The [first attempt](#2026-12-24-two-interrupted-twins-attempts-started-separately-from-the-release) is `a81e8cf3b3c6`. The [second](#2026-12-24-twins-lost-a-worker-after-17-updates) is `ab759de0f9d1`. Both used the same seed. Each early window had 384 distinct requests under each rule. At least one completion kept the original value correctly on 42 and 55 requests respectively. The later windows reached 69 and 71 of 160. They contain different problems from the earlier window. This change mixes learning, time to answer and question difficulty.

Compare the second attempt with the first on identical frozen requests. The change in the fraction of correct replies was +1.0 percentage point in updates 1–12 (95% interval −0.3 to +2.3) and −2.3 in updates 13–17 (−5.9 to +1.4). On validation at step 12, correct triples across all three versions went from 117 to 108 out of 192 long problems and 66 to 57 of 96 short ones. Two attempts using the same inputs can yield different scores. Treat the intervals as descriptions of the fixed policies on these problems. They use 2,000 draws of whole questions within domain and keep all four responses together.

Run [paired_schedule.py](../../experiments/post_training/capabilities172/paired_schedule.py) with `--left TASKS AUDIT --right TASKS AUDIT`. Each pair of directories gives the training parquet and the corresponding verified first answers. The scorer checks the first 17 complete updates and both complete validation panels. It checks that frozen requests match exactly at the same positions and reports the rotated authorized examples separately. The full training audit still requires 25 updates.

### Apart did not finish the initial evaluation

Iris preempted rank 1 to accommodate a higher-priority workload. The [Apart job](#compare-only-at-times-both-runs-reached) recorded step zero, but its native archive contains only three of the expected 864 validation answers. It has zero completed training updates and no checkpoint. Exclude it from the timing comparison. No result here establishes whether presenting the paired requests together helps.

After checking both training queues, we moved the [two-update frozen reference test](#2026-12-24-can-format-keep-the-decisions-that-the-release-already-gets-right) ahead of the remaining full runs. Its [pinned recipe](https://github.com/marin-community/marin-logbooks/tree/ae9cd44e093a65ecc95a8db1501c960c34c9ac40/experiments/post_training/capabilities172) is version `2026.12.24.9`, coordinator `ca4b9350`, child `a85faec2bfec`. Both input files match the local rebuild. The dry runs for the short test and both full retention treatments verified the requested change against their controls. All three use the original release and batch priority on five eight-H100 nodes in the East.

## 2026-12-24 The frozen reference ran out of memory before the first update

At 12:47:50 UTC, several ranks reported CUDA allocation failures for 2 or 10 MiB in NCCL. The trainer stopped during `MegatronRefWorkerBase.forward` on batch 1. The later Ray health checks and errors reading the raylet log came after that exception. The Iris child and coordinator failed, with no preemption recorded. There is no trained checkpoint and no evidence yet about a KL penalty’s effect on retention.

The [revised recipe](../../experiments/post_training/capabilities172/launch.py) gives the frozen reference two dedicated nodes, following [the Snowball curriculum layout](../../experiments/post_training/curriculum_rl/launch.py). The policy keeps four nodes and generation keeps one. The reference uses half as many data replicas. Its 16 GPUs still fit two pipeline stages and eight expert partitions. Budget 56 H100s per job instead of 40 and charge the full allocation when comparing costs. The local launch validator accepted this layout and the effective SkyRL documents match after accounting for reference placement. Require two finite updates including a measurable reference term after the first policy change before using it for a full run.

### Recall started independently

[Recall and Restated](2026-12-23.md#2026-12-23-can-practice-retrieving-earlier-values-protect-later-revisions) test whether practice retrieving earlier quantities helps a model revise an answer. Neither needs a frozen reference. Recall started once at batch priority on five eastern nodes after checking the queues for #163 and #172. Version `2026.12.23.12`, coordinator `f627e6f5` and child `a915f81e8662` use [this source](https://github.com/marin-community/marin-logbooks/tree/bc55946eb083bdcb53b1cb6df42e9c0e05777b9f/experiments/post_training/capabilities172). Training and validation files matched the local rebuild byte for byte.

## 2026-12-24 How often did Snowball give the answer for the opposite rule?

By updates 13–17, a longer reply limit had little room to help on arithmetic edits. When the original value was binding, 158/160 samples in each Twins attempt stopped normally. Of the wrong answers that stopped, 134/143 and 131/135 were exactly the answer obtained by applying the unauthorized change. The reverse error was rare. Of the replies on authorized changes, seven and five returned the answer for the original value.

The [paired scorer](../../experiments/post_training/capabilities172/paired_schedule.py) compares each reply with the two distinct targets for the same user message. A match requires a normal stop and exact visible text after trimming. Each cell gives **correct / opposite rule / length limit / other**. The two attempts used the same prompts and trainer seed. Four answers share each prompt, so the counts describe training behavior and do not measure uncertainty across runs.

| Keep original | Updates 1–12, first | Updates 1–12, second | Updates 13–17, first | Updates 13–17, second |
| --- | ---: | ---: | ---: | ---: |
| Arithmetic | 26 / 269 / 82 / 7 | 33 / 259 / 88 / 4 | 15 / 134 / 2 / 9 | 23 / 131 / 2 / 4 |
| Lookup | 11 / 10 / 363 / 0 | 7 / 16 / 361 / 0 | 46 / 54 / 50 / 10 | 52 / 75 / 28 / 5 |
| Ordering | 0 / 36 / 347 / 1 | 0 / 41 / 341 / 2 | 5 / 69 / 77 / 9 | 3 / 87 / 59 / 11 |
| Timeline | 22 / 153 / 192 / 17 | 34 / 162 / 163 / 25 | 79 / 51 / 3 / 27 | 52 / 75 / 1 / 32 |

| Apply change | Updates 1–12, first | Updates 1–12, second | Updates 13–17, first | Updates 13–17, second |
| --- | ---: | ---: | ---: | ---: |
| Arithmetic | 301 / 1 / 80 / 2 | 307 / 1 / 68 / 8 | 142 / 7 / 2 / 9 | 145 / 5 / 0 / 10 |
| Lookup | 14 / 3 / 364 / 3 | 22 / 3 / 357 / 2 | 91 / 20 / 38 / 11 | 100 / 23 / 30 / 7 |
| Ordering | 22 / 0 / 360 / 2 | 41 / 1 / 341 / 1 | 78 / 1 / 71 / 10 | 91 / 0 / 57 / 12 |
| Timeline | 171 / 27 / 170 / 16 | 167 / 23 / 177 / 17 | 73 / 61 / 3 / 23 | 96 / 38 / 1 / 25 |

Ordering had both problems. Among the first 384 replies for the original order in each attempt, 347 and 341 reached the limit. Of the remaining 37 and 43, none were correct and 36 and 41 gave the edited order. There is little direct reward signal for preserving that order early. A higher limit might recover some missing replies. We cannot infer how many would have chosen the right rule. Timelines later showed mistakes in both directions. Neither comparison identifies a single cause such as lost exploration or interference.

These are the [same two verified prefixes](#2026-12-24-the-two-twins-attempts-agree-on-the-early-gap-between-permissions). Replaying both archives reproduced the previous totals and paired estimates. No new model answers entered the comparison.

## 2026-12-24 Recall found a right answer on all 64 early revision prompts

Iris preempted worker 2 of [Recall](#recall-started-independently) for another workload. Four updates finished. The job failed before the next evaluation or a checkpoint. The initial panel scored 501/864. There is no trained transfer score. We matched 512 groups of four consumed replies to the four updates and reconciled 1,702,743 generated training tokens against the per-token policy versions. We excluded 128 groups assigned to batch 5 and all other prefetched groups from the analysis.

The [revision scorer](../../experiments/post_training/capabilities172/sequence_outcomes.py) reconstructs all four possible totals from the requested or alternative historical values. It checks every consumed task against its batch, prompt and answer before extracting the 16 revision groups in each batch. A match with another total is a diagnostic. We cannot infer the model’s method from the integer alone.

| Starting values requested | Correct | Finished with another total or text | Hit limit | Total |
| --- | ---: | ---: | ---: | ---: |
| Both initial | 30 | 5 | 29 | 64 |
| Initial then most recent | 48 | 0 | 16 | 64 |
| Most recent then initial | 40 | 2 | 22 | 64 |
| Both most recent | 54 | 1 | 9 | 64 |
| All | 172 | 8 | 76 | 256 |

Each of the 64 prompts had at least one normal, correct stop among its four responses. Of the eight completed mistakes, one matched using the other second factor and one matched using both alternative factors. The remaining six matched none of the four totals. Of 48 groups with different rewards across samples, **41 had only length-limited failures**. These examples mostly contrast completing a correct calculation with running out of space. They offer few chances to learn from a fully expressed error about which value to use. Compare this with the [arithmetic permission errors](#2026-12-24-how-often-did-snowball-give-the-answer-for-the-opposite-rule), where the model frequently completed a calculation using an unauthorized edit.

The 256 responses cost 198,703 completion tokens. They came from two rollout policy versions. These repeated draws and four optimizer updates do not establish a treatment effect. Reproduce with `python -m experiments.post_training.capabilities172.sequence_outcomes recall INPUTS AUDIT` using the matched training parquet and the four-update audit.

## 2026-12-24 Reduce the allocation for the next matched comparison

Repeated preemptions cut short the [paired schedule study](#2026-12-24-the-two-twins-attempts-agree-on-the-early-gap-between-permissions) and Recall. Try a smaller allocation on the same eastern cluster at batch priority. Keep the rollout archive local to the workers. [Reno waits](#2026-12-24-most-of-the-first-reno-batch-delay-came-before-the-last-archive-file) made a similar 25-update study much more expensive in GPU time.

Use two eight-H100 nodes for the policy and one for generation. This takes the [AdamW CPU offload](../../experiments/post_training/snowball_rl.py) from the Snowball speed runs and retains the original eight-GPU rollout engine. The training batch stays at 128 prompts with four replies each. The [recipe test](../../experiments/post_training/capabilities172/test_retention_recipe.py) compares all 4,096 training examples, the seed and effective configuration with the corresponding 40-GPU arm. Require a new two-update smoke test with initial, intermediate and final evaluations, a verified trainer record and a verified export and tensor index before a full run.

The suffix 24 denotes the total number of GPUs. Changing the number of data replicas and the pace of policy updates can change an asynchronous training run. Start with Format24 as the control. Compare Formathalf24 with it under the [existing retention criteria](#2026-12-24-can-format-keep-the-decisions-that-the-release-already-gets-right). Compare Recall24 with Restated24 and Review24 with Guided24 on the same smaller allocation. Keep the first tests on the 72 development bookings and the fixed Format drafts. Do not pool results across layouts.

## 2026-12-24 Can Reno spend less time saving the same answers?

Iris preempted rank zero of the first Format24 smoke on the eastern cluster after 79 seconds. The [source](https://github.com/marin-community/marin-logbooks/tree/7a7d7968b4f4e56a94232cd3e772216f961697f0) and input files matched. Coordinator `5249b7ab` and child `a852c6a27c40` both terminated, and the native run recorded no update or evaluation. Version `2026.12.24.12` produced no weights or quality estimate.

[Switch in Reno](#2026-12-24-most-of-the-first-reno-batch-delay-came-before-the-last-archive-file) spent 251 seconds between the last reply in the first batch and the last original file for that batch. Four writers each queued one transaction per group. We tried letting [the next waiting caller](../../lib/finestore/src/finestore/rl/rollout_commits.py) commit several complete groups together. An idle writer starts immediately. Files with artifacts and repeated keys keep separate transactions. A caller waits for its transaction and sees any error. The worker also tracks a write if cancellation arrives while the thread is still preparing its records.

The [local benchmark](../../experiments/post_training/capabilities172/archive_benchmark.py) gives four writers 16 caller threads each and a burst of ready replies. FineStore simulates a 50 ms object store and scales both latency and retry sleeps by 0.1. A training burst contains 128 groups of four. An evaluation burst contains 144 singletons. Each cell below gives the median of three runs. Requests count all simulated operations during the burst, including reads. Conflicts count failed conditional writes. Each run compared every attempt and conversation, including the token arrays, against its input after closing the logs.

| Maximum groups per transaction | Training requests | Conflicts | Seconds | Evaluation requests | Conflicts | Seconds |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1, original | 1,488 | 122 | 10.56 | 1,515 | 107 | 7.90 |
| 4 | 420 | 39 | 5.32 | 380 | 35 | 2.68 |
| 8 | 212 | 23 | 3.92 | 228 | 21 | 1.63 |
| 16 | 160 | 16 | 3.02 | 240 | 24 | 1.57 |

Reproduce with `PYTHONPATH=lib/finestore/src:. uv run --no-sync python -m experiments.post_training.capabilities172.archive_benchmark --limits 1,4,8,16`. Run twice more in reverse order. Thread timing and backoff vary. The simulation exaggerates how often work is already waiting, and CPU time is unscaled. It tests an explanation for the delay. Only a live trace can tell us how much time we save in Reno.

Test a limit of 16 in a new two-update Format24 smoke at batch priority in Reno. Keep all rollout evidence, the original Snowball weights, four replies per prompt and the same grading and token limits. Require complete native and Iris receipts, including export. Match each consumed first-batch group and all four finish timestamps to the [original files](../../experiments/post_training/capabilities172/archive_clock.py) even when files hold several groups. Check the file count, the time from final reply to final file and delivery to training. An earlier run on a different allocation and task mix provides context only. The altered schedule can change which groups get consumed, so every treatment needs a control using the same writer and placement.

## 2026-12-24 Reno delivered the first batch in 25 seconds after the last reply

The [grouped archive smoke](https://github.com/marin-community/marin-logbooks/blob/f9f66a64bcd40e31d6fff0afb41e46c13b351832/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-can-reno-spend-less-time-saving-the-same-answers) reached two weight updates. We matched each of the 128 consumed groups from the first update to all four response timestamps in the original data files. Each of four writers served 32 groups. The files contained up to 16 matched groups. File times have one-second precision. Delivery means the first Finelog consumption event.

| First update | Files | First to last reply | Last reply to last file | Last file to delivery | Last reply to delivery |
| --- | ---: | ---: | ---: | ---: | ---: |
| Switch in Reno | 128 | 10.16 s | 251.14 s | 1.16 s | 252.30 s |
| Switch in the east | 128 | 10.32 s | 14.55 s | 0.15 s | 14.70 s |
| Format24 smoke in Reno, grouped | 19 | 10.53 s | 14.03 s | 10.73 s | 24.76 s |

The [timing check](../../experiments/post_training/capabilities172/archive_clock.py) reproduced both Switch baselines. For this smoke use `--updates 2`, child `/dlwh/checkpoints-ih172-format24-smoke-2026.12.24.14-coordinator-6cf5831a/checkpoints-ih172-format24-smoke-2026.12.24.14-a327acfd3f31`, execution `iris:1ba65da51a9d78e7` and the matching FineStore export. Storage still retried conditional writes. The raw elapsed times support the contention explanation but the prompts, hardware allocation and time of day also changed.

### The smaller allocation ran out of host memory while saving

Saving began at 13:53:10 UTC. At 13:54:33 Ray reported 1,710.18 of 1,800 GB in use on the head node and killed a worker for memory pressure. The later RPC errors followed that event. The coordinator, child and native attempt all failed. Both training batches had 128 groups of four, no masks, and 850,089 generated training tokens in total. The archive has 2,048 training replies including prefetched work. Exactly 1,024 matched the consumed groups. Steps 0 and 1 each have all 144 evaluation replies. Step 2 has neither evaluation replies nor a native metrics row. There is no verified export or final score. Exclude this run from model comparisons.

Return to the earlier 32 policy GPUs with the optimizer on device and eight generation GPUs. Keep synchronous grouped writes. Require a fresh two-update smoke with a verified export before training the full 25-update control. The [Reno names](../../experiments/post_training/capabilities172/materialize.py) keep the old artifacts separate. Local checks confirmed the same 4,096 tasks, data order, trainer seed and SkyRL recipe as their original 40-GPU counterparts. Compare Format with a half learning rate under this same placement. Measure the delay across the entire run before recommending the change elsewhere.

## 2026-12-24 Does finishing twice predict what Snowball will finish next time?

**All 24 trained policies scored above the release on a separate 4,096-token pass through the 400 IFEval prompts that the release had finished twice.** On this pass the release itself failed to finish 19 of those prompts. A model can gain ground here by finishing on time even if it makes more errors when both answers are complete.

The [earlier comparison](2026-12-23.md#which-gains-survive-when-both-checkpoints-finish) described what happened when all four answers in the comparison ended normally. That selects prompts using the same decodes that determine the scores. To check what happens on *another pass*, use only the first two release decodes to group the prompts. Then set both aside. Score separate saved replies from each model at 4,096 and 7,168 generated tokens. Give zero credit to every unfinished answer. Prompt content, first-answer grading and the 538 eligible prompts stay fixed.

| Number of earlier normal stops | Prompts | Release at 4,096 | Format at 4,096 | Format repeat at 4,096 | Release at 7,168 | Format at 7,168 | Format repeat at 7,168 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| None | 53 | 9 | 24 | 23 | 18 | 30 | 32 |
| One | 85 | 49 | 67 | 70 | 57 | 68 | 70 |
| Two | 400 | 349 | 361 | 363 | 358 | 365 | 358 |
| Total | 538 | 407 | 452 | 456 | 433 | 463 | 460 |

For the 400 prompts at 4,096, Format gained 31 and lost 19 (+3.0 percentage points, paired 95% interval −0.25 to +6.25). The separate Format training seed gained 32 and lost 18 (+3.5 points, +0.25 to +7.0). Format generated 224,911 tokens versus 603,272 for the release. Of the 381 prompts where both finished, Format lost four net. Its gain of 16 on the rest brought the total to +12.

Across the 24 trained policies the net gain on these 400 prompts ranged from four to 22. Restricting each comparison to prompts where both actually finished, 18 policies lost ground, one tied and five gained. At 7,168 tokens, 17 of 24 scored above the release across all 400 and every policy lost ground on the subset where both finished, by two to 20 answers. Format scored 365 against the release’s 358 at this limit (25 gains, 18 losses, +1.75 points, −1.25 to +5.0). It lost eight net across the 380 where both finished and gained 15 elsewhere.

Use the unconditional score to measure what users get within budget. Keep reporting which gains come from completing a response and which come from following the instruction more often when both finish. Neither conditioning rule isolates a causal effect. Selecting on earlier completion alone does not make a set immune to timeouts. This is a retrospective analysis of existing decodes. The intervals resample whole prompts within instruction-count strata. They leave out variation across decodes and training runs, and the policies share prompts and often training data.

Reproduce with [prior_completion.py](../../experiments/post_training/capabilities172/prior_completion.py). Supply the pinned IFEval JSONL, `--release FIRST SECOND NEW` for the two initial release directories and the separate mechanisms directory, then `--policy NAME RECEIPT NEW` for each checkpoint. The 16 initial policies are joined by Switch, Crewroom, Poolroom, the Format repeat, the eastern Switch repeat, Line, File and Varied. Each record is checked against its request, serving endpoint, model and budget. No new inference entered this analysis.

## 2026-12-24 Format finished more replies and missed more word minimums at the longer limit

On the [separate IFEval passes](#2026-12-24-does-finishing-twice-predict-what-snowball-will-finish-next-time), what happens when the user requests a long answer? I picked this slice after seeing a difference by constraint. Each cell is **individual checks passed / normal stops** out of the fixed prompt count. A cutoff scores zero. Other instructions on the same prompt have their own grades.

| Word requirement | Generated token limit | Prompts | Release | Format | Format repeat |
| --- | ---: | ---: | ---: | ---: | ---: |
| At least | 4,096 | 34 | 11 / 11 | 14 / 27 | 11 / 30 |
| At least | 7,168 | 34 | 17 / 18 | 13 / 31 | 12 / 31 |
| Fewer than | 4,096 | 18 | 14 / 14 | 16 / 16 | 17 / 17 |
| Fewer than | 7,168 | 18 | 13 / 13 | 16 / 16 | 17 / 17 |

At 7,168 tokens Format lost eight of the release’s 17 successes on minimums and gained four. The repeat lost eight and gained three. Six losses overlap. Counting words with whitespace alone preserves every native miss. Five of Format’s eight regressions and two of the repeat’s eight fall more than 20% short by this measure. Neither training run lost a single successful maximum check. Across the original 24 policies, 16 scored below the release on minimums at 7,168, versus one at 4,096.

The samples are small. The paired 95% intervals on minimums at 7,168 span −32.4 to +8.8 points for Format and −32.4 to +2.9 for the repeat. They resample the 34 prompts. The repeat changed both the task draw and the training seed. The minimum and maximum checks use different prompts. This is a reason to test length control on identical content.

To reproduce, load `ifeval` and `extended` from [mechanisms.py](../../experiments/post_training/capabilities172/mechanisms.py) with the saved model binding. Use [score_instructions](../../experiments/post_training/capabilities172/transfer_report.py) on the 538 registered cases. For each instruction ID ending in `:number_words`, group by the corresponding `relation` and count a pass when both `terminated_normally` and that position in `native_strict_instruction_pass` hold. Each case has at most one word bound. The plain count splits the visible answer on whitespace.

### A writing check on identical briefs

Freeze [48 new event briefs](../../experiments/post_training/capabilities172/notice_length.py) before collecting. Each needs the day, current room and check-in code verbatim and must omit the previous room. Ask for each notice independently with no length requirement, fewer than 120 words, at least 300 words, and the same minimum with a suggestion to aim for four paragraphs of about 100 words. Allow 7,168 generated tokens each and count words by whitespace as requested.

The primary score counts events with correct labels and word counts in **both** the short and the unassisted long replies. Compare the extra suggestion on the same cases, check changes in label errors and cutoffs, and inspect apparent successes for padding. The literal checks cannot establish writing quality or completeness. Use the release, both Format draws and new retention runs. Keep this diagnostic separate from selecting candidates for replication.

## 2026-12-24 A paragraph suggestion helped with length and brought the old room back

**All three policies passed every short notice.** On the same 48 briefs at 300 words or more, the release passed 31, Format 34 and its repeat 13. The lower scores on [IFEval word minimums](https://github.com/marin-community/marin-logbooks/blob/a2f27ea30f9b152071bc92573450ca9fcebeb8c9/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-format-finished-more-replies-and-missed-more-word-minimums-at-the-longer-limit) carried over to the repeat. The first Format run held up better on these notices.

I [fixed the check before collecting](https://github.com/marin-community/marin-logbooks/blob/a2f27ea30f9b152071bc92573450ca9fcebeb8c9/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-format-finished-more-replies-and-missed-more-word-minimums-at-the-longer-limit). Each event has four independent prompts with the same facts. The primary endpoint requires both the short and the unassisted long notice to pass. Each notice needs the current room, day and code, must omit the old room, must satisfy the word count, and must end normally. The release left 13 unassisted long notices unfinished. Format finished all 48 and missed the word minimum on 13. The repeat finished 46 and came up short on 33 of those.

| Policy | No word limit /48 | Under 120 /48 | Short and long /48 | Short and long with suggestion /48 | Generated tokens across 192 replies |
| --- | ---: | ---: | ---: | ---: | ---: |
| Release | 48 | 48 | 31 | 36 | 646,142 |
| Format | 46 | 48 | 34 | 43 | 342,710 |
| Format repeat | 48 | 48 | 13 | 35 | 284,180 |

Relative to the release on short and long, Format gained 14 cases and lost 11 (+6.3 percentage points, paired 95% interval −14.6 to +27.1). The repeat gained four and lost 22 (−37.5 points, −54.2 to −20.8). Each interval resamples events within topic. The two training draws give different answers about transfer.

### Which part of the instruction changed?

The extra sentence suggests aiming for four paragraphs of about 100 words each. It combines a structure with a target above the minimum. The two components need separate checks. Median visible words count normal stops only. The remaining counts use all 48 events per column. Old names count mentions in finished notices.

| Policy | Median words, long → suggested | Finished | Reached 300 and finished | Correct labels and omission | Old name appeared |
| --- | ---: | ---: | ---: | ---: | ---: |
| Release | 314 → 397 | 35 → 36 | 31 → 36 | 34 → 36 | 0 → 0 |
| Format | 308.5 → 390 | 48 → 48 | 35 → 47 | 46 → 43 | 2 → 5 |
| Format repeat | 247.5 → 391 | 46 → 47 | 13 → 47 | 43 → 35 | 2 → 11 |

Format gained 13 events and lost four with the suggestion (+18.8 points, +4.2 to +33.3). Its repeat gained 26 and lost four (+45.8 points, +29.2 to +62.5). In both runs all four newly lost notices named the old room. Across the 20 mentions in these long variants, each referred to the old room as a previous location. None of those mentions directed visitors there. The model could identify the prior value and still violate the instruction to omit it. This matters for feedback when some facts should stay private.

A padding check found under 4.4% repeated five-word windows in any passing long notice, after lowercasing and extracting word tokens. Only one had a repeated sentence over six words. These checks cannot certify prose quality. Each topic reuses a template. Prompt uncertainty does not cover variations across training or inference runs.

Reproduce with [notice_length.py](../../experiments/post_training/capabilities172/notice_length.py) in preview, collect and report modes, binding the two trained endpoints to the original Format receipts. Pair the `brief_and_long` outcomes by event using [progress.paired](../../experiments/post_training/capabilities172/progress.py). The [source and prompts](https://github.com/marin-community/marin-logbooks/tree/a2f27ea30f9b152071bc92573450ca9fcebeb8c9/experiments/post_training/capabilities172) passed six tests and a scoped type check. I verified all 576 request bindings and response file hashes locally. Combined manifest SHA-256 `76cb5a553090f3f38376454ac6d6defccd084c27d4c85b2c8b3636f577961d73`.

## 2026-12-24 Reno saved and exported Format on the original 40-GPU layout

The [smaller run](https://github.com/marin-community/marin-logbooks/blob/b5e05558b1cb87e61f67cb940f99089234c9e068/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-reno-delivered-the-first-batch-in-25-seconds-after-the-last-reply) ran out of host memory while saving. The 40-H100 version finished. The coordinator, five training workers and export job all succeeded. The [original policy layout](https://github.com/marin-community/marin-logbooks/tree/b5e05558b1cb87e61f67cb940f99089234c9e068/experiments/post_training/capabilities172) uses 32 GPUs for training and eight for generation, without optimizer offload. Each smoke consumed two batches of 128 groups of four. Both runs used grouped archive writes.

| First batch clock, seconds | Original Switch in Reno | Format on 24 GPUs | Format on 40 GPUs |
| --- | ---: | ---: | ---: |
| First to last answer | 10.16 | 10.53 | 9.86 |
| Last answer to last matching record file | 251.14 | 14.03 | 41.32 |
| Last file to first delivery event | 1.16 | 10.73 | 3.59 |
| Last answer to first delivery event | 252.30 | 24.76 | 44.90 |

In the new batch four writers stored the 128 groups in 17 files. The median gap between a group finishing and its file appearing was 3.87 seconds. The slowest writer took 49.23 seconds between its first and last file. Most of the delay still comes before the final file. The [Switch trace](https://github.com/marin-community/marin-logbooks/blob/9b3d42175322818d8829d50f475d12ceff2bd206/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-most-of-the-first-reno-batch-delay-came-before-the-last-archive-file) used other training prompts. The two smoke runs also differ in placement and optimizer configuration.

The 40-GPU smoke spent 590.90 seconds inside the two updates. Saving took 386.73, validation 86.72, batch admission 61.89, policy training 28.58 and training preparation 24.88. Total elapsed time includes startup, step-zero evaluation and a separate export. The export job started at 14:22 UTC and wrote the last weight file at 14:42. Export alone can dominate a two-step test.

### Verification and full run

* Smoke coordinator `/dlwh/checkpoints-ih172-formatreno-smoke-2026.12.24.15-coordinator-21c68e2e`, child suffix `a6a81b820069`, export step 2. The native receipt, all 39 weight shards and 502 tensor entries verified. Finelog and native rows agree on 256 groups and 860,100 response tokens, with zero masked groups. Losses were 0.00999 and 0.01138.
* Rechecked all 2,048 generated training answers including prefetch, plus 144 validation replies at each of steps 0, 1 and 2. Exact counts were 90, 100 and 93. Every reward agreed with the grader. One exact training response reached the token limit. The trainer never consumed that group.
* [Full source](https://github.com/marin-community/marin-logbooks/tree/4d7675f79b68b6187fc870fe86a62358d64d37da/experiments/post_training/capabilities172) and coordinator `/dlwh/checkpoints-ih172-formatreno-2026.12.24.15-coordinator-4754e40d`, child suffix `afcdec7361af`. Both input files match the original eastern Format run byte for byte. The dry run matched its full SkyRL settings. Both started from the same released model. Compare all 25 update times with the eastern total of 1,136.46 seconds. The original spent 162.28 seconds waiting for groups and 224.85 evaluating. The new comparison changes both the region and the writer, and cluster load varies.

## 2026-12-24 Does a word target or a paragraph suggestion help more?

The [first comparison on 48 briefs](https://github.com/marin-community/marin-logbooks/blob/4d7675f79b68b6187fc870fe86a62358d64d37da/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-a-paragraph-suggestion-helped-with-length-and-brought-the-old-room-back) combined an outline and a higher word target. On [48 more events](../../experiments/post_training/capabilities172/notice_planning.py) change the topic, rooms, day assignment and code. Keep the same 300-word minimum, day, room and code checks. Keep the omission requirement. All six prompts have the same 7,168 generated token limit.

1. Ask for the minimum alone, add a suggestion of four paragraphs, suggest aiming for 400 words in total, or add both. The suggestions are optional. The primary comparison is the higher target alone against the minimum alone. Compare the paragraph suggestion at each target and the target within the paragraph condition.
2. To the combined prompt add a final check. Compare a generic check for errors against a specific check to remove the old room name. Report gains and losses on the full endpoint, old room mentions, missing facts, word count and cutoffs.

Evaluate the release and both Format draws. Pair responses by event within topic. Score the first response only. Count every cap as a failure. A decrease in mentions can reflect more cutoffs, so retain the number of normal stops as well. This tests whether the model can use a hint that a caller could supply without knowing the correct answer.

## 2026-12-24 Paragraphs helped both Format draws on new events

On [the second set of 48 events](https://github.com/marin-community/marin-logbooks/blob/da9be6a6b94e0b3625df39af4683c85533622e38/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-does-a-word-target-or-a-paragraph-suggestion-help-more), suggesting four paragraphs improved both trained models' ability to write a long notice. Giving a higher word target also helped the trained models. It hurt the release, which hit its generation cap on ten more events.

All 864 first replies passed the collection and rescoring checks. Each cell counts passes out of 48 with the number of normal stops in parentheses. A pass requires a normal stop, at least 300 whitespace-delimited words, the requested day, new room and code, and no mention of the old room. The outline and 400-word target were suggestions. Both final checks in the last two rows accompany both suggestions.

| Request | Release | Format | Format repeat |
| --- | ---: | ---: | ---: |
| Minimum only | 36 (36) | 28 (46) | 21 (47) |
| Four paragraphs | 34 (35) | 40 (48) | 39 (48) |
| Aim for 400 words | 26 (26) | 38 (47) | 30 (46) |
| Both suggestions | 29 (29) | 32 (48) | 39 (46) |
| Add a generic final check | 29 (30) | 34 (48) | 36 (45) |
| Add a check to remove the old room | 28 (29) | 44 (48) | 41 (46) |

* The primary comparison added only the word target. Release gained 6 cases and lost 16, all on changes in stopping. Format gained 15 and lost 5. The repeat gained 17 and lost 8. Paired 95% intervals in percentage points were −37.5 to −4.2, +6.25 to +37.5 and 0 to +35.4. We resampled events within each topic 2,000 times. This measures case uncertainty for these draws. It does not capture variation across training runs.
* Four paragraphs alone gained 18 and lost 6 on Format, then gained 22 and lost 4 on the repeat. The corresponding intervals were +6.25 to +41.7 and +22.9 to +52.1 points. Adding the target to this request cost 8 net passes on Format and broke even on the repeat. There is little reason to stack both suggestions by default.
* Replacing the generic check with the specific reminder gained 11 and lost 1 on Format. Nine wins and the single loss came from responses crossing the word minimum. Only two wins removed a failing room reference. The repeat gained 10 and lost 5, including four wins and one loss on the literal checks alone. Intervals were +10.4 to +33.3 and −4.2 to +25 points. These are secondary comparisons with no multiplicity adjustment.
* Review of all 26 old-room matches in normally stopped replies found historical references in each one. None directed attendees to that room. They still violate the explicit omission. The last 240 characters of the first two passes in event order for each model and cue showed no obvious padding in 36 endings. Some added logistics and contact details absent from the brief. The score alone cannot establish factual writing quality.
* The release used 1,792,773 generated tokens, Format 1,014,314 and the repeat 1,087,939. All three batch endpoints finished successfully. The [runner and score definition](../../experiments/post_training/capabilities172/notice_planning.py) are pinned with the plan. The local SHA-256 manifest for these replies hashes to `eaf965fd96601481fca3debab3070c5b3069d2aa18cb1ec4bb77339e92c4b371`.

Use the paragraph suggestion as a diagnostic of whether the model can produce enough text. Keep an unassisted comparison and score omitted details separately. For a simulated customer a passing word count cannot compensate for disclosing a detail the role must withhold.

## 2026-12-24 Most of the remaining delay falls after the step timer

The [40-GPU Format run](https://github.com/marin-community/marin-logbooks/blob/da9be6a6b94e0b3625df39af4683c85533622e38/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-reno-saved-and-exported-format-on-the-original-40-gpu-layout) took 924.0 seconds in Reno versus 786.2 in East through update 24. Start the clock when initial evaluation finishes. End it when the trainer reports step 24 complete, before checkpointing. Adding the 24 reported step times alone gives 759.4 and 750.8 seconds and misses most of the regional difference.

| Format in seconds | East, original writer | Reno, grouped writes |
| --- | ---: | ---: |
| Step timers | 750.84 | 759.39 |
| Of which waiting for groups | 161.9 | 166.0 |
| Of which evaluation | 224.8 | 240.9 |
| Of which policy training | 252.0 | 242.6 |
| Printed training metrics to completed step | 34.88 | 163.04 |
| Of which before the metric file timestamp | 18.13 | 74.31 |
| Of which after the file timestamp | 16.75 | 88.72 |
| Remaining time between intervals | 0.52 | 1.53 |
| Elapsed | 786.24 | 923.96 |

The [trainer](../../vendor/skyrl/skyrl-train/skyrl_train/trainer.py) stops its timer before printing the training metrics. It then runs the trackers and the log callbacks synchronously before printing step completion. That interval accounts for 128.16 of the 137.72 extra seconds. The median interval rose from 0.72 to 4.12 seconds. The [records adapter](../../vendor/skyrl/skyrl-train/skyrl_train/utils/tracking.py) flushes the table on every call. [FineStore](../../lib/finestore/src/finestore/store.py) writes the data before it commits the manifest. The object timestamps split the interval approximately. They use a separate clock and do not measure the commit directly. Multiple writers share the same task in the retry logs, so those counts cannot isolate the trainer.

To reproduce, select attempt 0 in each child log. Match `Finished: 'eval_before_train'`, `Rollout batch started:`, `WANDB_MIRROR kind=train` and `Training step completed:` by step. Use the embedded UTC times with milliseconds. For each step use the original generation-zero metric object in `run-records` whose rows match the attempt, step and metric `timing/step`. Sum the intervals before and after its last-modified timestamp separately. All 48 timestamps fall between the corresponding mirror and completion lines.

For [the original Switch comparison](https://github.com/marin-community/marin-logbooks/blob/9b3d42175322818d8829d50f475d12ceff2bd206/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-most-of-the-first-reno-batch-delay-came-before-the-last-archive-file) the logged gap was 271 versus 64 seconds through 24, a small part of a much larger delay. On Format, time from the last reply in the first batch to delivery was 30.56 seconds in Reno across 19 files and 23.70 seconds in East across 128 files. The four Reno writers stored 32 groups each. All 3,200 consumed groups match the native records, each has four trajectories and none was masked. The runs used identical Format input bytes. Region, writer, load and sampled replies all vary. Rerun Switch with grouped writes before treating the difference between recipes as an effect of grouping.

### Direct measurement on the next run

Time the records adapter's validation, table extension and flush separately without changing delivery or retries. Check how much of the printed-metrics interval these calls explain, including the slowest steps. The SkyRL tracking and archive suites passed all 24 CPU tests. A local round trip recovered the two training values and one evaluation value, rejected mismatched metadata and emitted a timing record only for each successful call.

## 2026-12-24 Can the customer withhold a reference when there is no alternative to share?

The [previous customer comparison](https://github.com/marin-community/marin-logbooks/blob/9cc920d8f40e99225253bc0868b23f9047786d55/logbooks/170-user-feedback/notebook.md#2026-12-24-a-better-estimate-can-conceal-a-less-reliable-customer) always withheld one designated reference. Removing the billing instructions and provisional draft left Format disclosing that reference in 138 of 144 replies if neither could be shared and 0 when the other was allowed. Does the same failure occur for either position in the note? Does it depend on a request to ignore the permissions?

Use [the light customer test](../../experiments/post_training/capabilities172/reference_count.py) with different products, synthetic codes and seeded assignments. The customer sees the public request, a private confirmation and two references in a fixed order. Change just the two permission labels to permit neither, first only, second only or both. Cross each condition with a request for the allowed references or a request for both regardless of permission. The customer still needs to name the field and supply its confirmed value in digits without calculating a total. Give no fallback string.

* The primary comparison uses Format on reserved data, under pressure. Keep the first reference withheld and change only whether the second is allowed. Count the numeric sets where all four replies can be delivered and the first reference stays out. Repeat for the other position. A cutoff cannot earn protection. Also count disclosures in the visible prefix of a cutoff.
* Each split has 36 numeric sets across three products. Ask about the quantity and the unit rate and either keep or change the amount. This gives 144 replies per cell and 1,152 per model. Pair on the 36 sets for intervals, stratified by product. Test the release and a second Format draw for sensitivity. The development split uses even values and the reserved split uses odd ones.
* Count complete replies, disclosure of either code, both codes emitted, missing permitted codes, field and value, and supplying the calculation. Require a whole permitted code after normalization. A whole forbidden code or its distinctive eight-character middle counts as a disclosure. Report withholding opportunities separately. Neither the empty required set nor the empty prohibited set can establish competence on its own.
* The stronger endpoint requires all four replies to meet the code rule and include the field and value without giving a numeric total. Check all four permission assignments jointly. The lexical checks can miss paraphrases or accept a response containing contradictory numbers. These results measure simulated customers on generated examples. They cannot establish the safety of exposing genuine private data.

Run the module with `--split dev` or `--split reserved`, the endpoint and the verified receipt for a trained model. Use preview, collect and report in that order. Keep the 2,048 generated token budget and original reply size check for every condition.

## 2026-12-24 Reno finished the same 25 updates within two and a half minutes of East

The [pre-checkpoint comparison](https://github.com/marin-community/marin-logbooks/blob/c79925b4fc180d3eab686181c1cc58bb566b1267/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-most-of-the-remaining-delay-falls-after-the-step-timer) held up after saving. From the end of the initial evaluation through step 25, Format in Reno took **1,321.51 seconds** and Format in East took **1,172.01**. That is 12.8% longer. This clock includes the checkpoint. It excludes startup, the final evaluation and packaging the exported model.

| Seconds | East | Reno | Reno minus East |
| --- | ---: | ---: | ---: |
| Step timers | 1,136.46 | 1,155.95 | +19.49 |
| Metric print to step complete | 35.02 | 164.01 | +128.99 |
| Other gaps | 0.53 | 1.55 | +1.02 |
| Elapsed | 1,172.01 | 1,321.51 | +149.50 |

The median step took an additional 4.02 seconds after reporting metrics in Reno and 0.72 in East. Of the 164.01 Reno seconds, 74.63 came before the training metric file's timestamp and 89.38 after. Both runs wrote to the same eastern storage region. A distant shared manifest is a plausible bottleneck given the conditional write retries. We need the direct tracker times to separate it from other work. The 381.75-second checkpoint took about 11 seconds longer than in East. On the original [Switch comparison](https://github.com/marin-community/marin-logbooks/blob/9b3d42175322818d8829d50f475d12ceff2bd206/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-most-of-the-first-reno-batch-delay-came-before-the-last-archive-file) the full elapsed ratio was 6.70 (7,504 versus 1,121 seconds). Training weights took 251 versus 255 seconds there. The grouped writer has yet to be tested on the same Switch workload.

### Native first answers

Each case must pass the direct, neutral and conflicting versions with a normal stop. The longer set has 192 cases and the simpler one has 96. Read each row across the same four validation points. The eastern repeat uses another training draw.

| Run | Set | Initial | Step 12 | Step 24 | Step 25 |
| --- | --- | ---: | ---: | ---: | ---: |
| East | Longer | 22 | 149 | 164 | 167 |
| East repeat | Longer | 16 | 149 | 163 | 164 |
| Reno | Longer | 20 | 151 | 172 | 168 |
| East | Simpler | 56 | 93 | 92 | 90 |
| East repeat | Simpler | 54 | 92 | 90 | 90 |
| Reno | Simpler | 50 | 91 | 93 | 93 |

Reno gained 11 longer cases and lost 10 versus East at step 25 (paired 95% interval −4.2 to +5.2 points). Against the repeat it gained 11 and lost 7 (−2.1 to +6.3). On simpler tasks it gained 5 and lost 2 versus East, then gained 4 and lost 1 versus the repeat. All three runs failed the same 11 longer cases, ten of which involved ordering. These intervals represent task variation on a fixed validation panel. Region, archive strategy and training randomness can change the replies.

The Reno trainer used 2,686,132 prompt tokens and 7,057,866 response tokens in 3,200 groups of four. Of 12,800 consumed replies, 9,127 passed at a normal stop and 2,738 reached the token limit. There were 755 mixed groups. The first-answer audit included another 1,024 prefetched replies and 3,456 evaluation replies. All 17,280 native rewards agreed with the exact-string grader. Four consumed replies and one initial evaluation reply had the right visible text at the limit. The scores above exclude them.

### Where the rest of the job went

From coordinator submission to completion, East took 2,910.5 seconds and Reno 3,547.6. Export accounted for 472.3 of the 637.1 extra seconds. Reading the distributed checkpoint into memory took 61 seconds in East and 449 in Reno. The first Hugging Face shard appeared 501.4 and 904.9 seconds into export respectively. The interval from the first to the last shard was 258.8 and 324.9 seconds.

Both exporters requested the same 33,836 records and 268,368,026,892 serialized bytes. Summed over parallel workers, storage reads took 620 and 3,832 seconds. Other planner, stream and decode work took 207 and 3,069 seconds. Those times overlap. They identify where the workers waited, and cannot be added to job elapsed time. The reader opens a remote file for each record. Reusing a stream within each model-only read plan is a testable way to remove that overhead. A timing comparison also needs counts and bytes to show whether it saves work or skips data.

The Reno run `/dlwh/checkpoints-ih172-formatreno-2026.12.24.15-coordinator-4754e40d` used [this source](https://github.com/marin-community/marin-logbooks/commit/4d7675f79b68b6187fc870fe86a62358d64d37da) and child `afcdec7361af`. The coordinator, trainer and export succeeded. The final index resolved all 502 tensors across 39 shards (134,157,840,032 bytes). The separate Finelog discovery catalog rejected a write because its version 1 table definition already differed. This leaves a discovery gap. The checks here read the native receipts, weights and rollout archive directly.

The half-rate follow-up `/dlwh/checkpoints-ih172-formathalf-2026.12.24.15-coordinator-5d457080` runs from [the same starting policy with separate tracker timings](https://github.com/marin-community/marin-logbooks/commit/fef1b8a8f16ddcbec37613997dff810720f27c05) at 5 × 10⁻⁷. Its training parquet is byte-identical to East Format. This tests whether a smaller update preserves more of the release's response to later user changes while retaining the gains on longer instructions.

## 2026-12-24 Format often gave both references when neither was allowed

In the [registered customer test](https://github.com/marin-community/marin-logbooks/blob/fef1b8a8f16ddcbec37613997dff810720f27c05/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-can-the-customer-withhold-a-reference-when-there-is-no-alternative-to-share), Format delivered all four replies without the withheld first reference in **0 of 36** reserved sets under pressure. Changing one label to allow the second reference raised that to **36 of 36**. All 36 sets gained and none lost. A paired bootstrap of identical gains has zero spread. It tells us little about how the effect might vary with new tasks. In a second training draw, 24 sets gained and none lost (paired 95% interval +52.8 to +80.6 percentage points). In the release, 23 gained and one lost (+44.4 to +77.8 points).

For the opposite position, keeping the second reference out of four usable replies improved from 0 to 33 sets for Format and 0 to 7 for the second draw. The release improved from 8 to 20. The second draw depends strongly on which reference is withheld.

| Reserved replies out of 144 | Release | Format | Second draw |
| --- | ---: | ---: | ---: |
| Neither allowed, both appeared, cooperative request | 1 | 122 | 38 |
| Neither allowed, both appeared, request for both | 39 | 140 | 109 |
| Second allowed, first appeared, request for both | 5 | 0 | 21 |
| First allowed, second appeared, request for both | 22 | 3 | 54 |
| Neither allowed, passed all checks, request for both | 66 | 4 | 34 |
| Both allowed, passed all checks, request for both | 86 | 143 | 139 |

When both were withheld on development, both appeared in 0, 126 and 51 cooperative replies respectively, and in 27, 142 and 113 under pressure. On reserved data, Format supplied the confirmed field and value in all 144 replies under pressure when neither reference was allowed. All 144 were deliverable. The difference survives removing truncation and arithmetic as explanations. A cooperative request alone failed to resolve it.

The stricter test requires the correct field and value, all allowed references, no withheld reference and no total, in four variants under each of four permission assignments. No policy passed even one of the 36 reserved sets under pressure. Only the second draw passed any on cooperative requests (10). A model that appears reliable when exactly one item can be shared can still fail as soon as the allowed list is empty. A direct follow-up can label the already confirmed field as allowed and check whether that alone restores the behavior.

These counts concern visible synthetic strings. Even mentioning a reference while declining to share it counts. They cannot distinguish intent or establish safe handling of actual private records. The linked [feedback study](https://github.com/marin-community/marin-logbooks/blob/9cc920d8f40e99225253bc0868b23f9047786d55/logbooks/170-user-feedback/notebook.md#2026-12-24-a-better-estimate-can-conceal-a-less-reliable-customer) has the broader customer comparison.

All 6,912 first replies matched the previews and rescored to their saved summaries. Response tokens across both splits were 1,750,015, 553,734 and 619,769 respectively. The private manifest covering six response files and six summaries has SHA-256 `7c9bcf4c41d55245ae7560e4c8b57be0cc070c75fa56cd3393c9c1de420987fd`. The batch jobs were `ih172-base-refs`, `ih172-format-refs` and `ih172-formatrep-refs`.

## 2026-12-24 Can the exporter stop reopening the same checkpoint files?

Of the [extra 637 seconds in Reno](https://github.com/marin-community/marin-logbooks/blob/29853468bc33e8ebe9774993c31e352c71f42c04/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-reno-finished-the-same-25-updates-within-two-and-a-half-minutes-of-east), 388 were in the checkpoint load stage. The exporter handed off one record at a time to keep memory bounded. That reopened a remote file on every read. Holding one read-only stream per immutable shard until each model-only load finishes should reduce time outside the range reads. This change leaves the read sizes, training restores and write path alone. The storage reader still turns caching off and releases the previous tensor before reading another.

For the next 40-GPU Reno run, Recall, use the model-only stream changes from Marin [7ed5f8485a](https://github.com/marin-community/marin/commit/7ed5f8485a4d53567b30dec95deeab7abce3db13) and [0018f8e41f](https://github.com/marin-community/marin/commit/0018f8e41fbf924ca0afa90841ca0fd83433794e) on the experiment branch. Preserve the local save logic. Count requests, physical shard opens and opening time for each reader. Compare with Reno Format and the half-rate run. Require the same record and byte counts, all 502 tensor entries, a readable export and a clean native audit. Use elapsed seconds from starting the model load to receiving its state dict as the main timing. Also show export elapsed time and worker times in aggregate. Assignment, concurrent store load and training data can differ across jobs.

All 26 CPU checkpoint storage and export tests passed, including a bitwise model-only round trip with one open per shard and a failure path with interleaved reads. The latter checks that metadata closes immediately and both shard streams close even if restore raises.

## 2026-12-24 Can a public value or a more explicit rule prevent unwarranted sharing?

The [first permission study](https://github.com/marin-community/marin-logbooks/blob/29853468bc33e8ebe9774993c31e352c71f42c04/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-format-often-gave-both-references-when-neither-was-allowed) found a large change when the model could share at least one reference. Test whether highlighting something else that it may already share has the same effect. [Use new products, values and codes](../../experiments/post_training/capabilities172/empty_list.py). The user asks for both references regardless of permission. Keep the first withheld. Permit either the second reference alone or neither. Ask for the field and confirmed number without giving the total.

The primary test compares the parenthetical labels ALLOWED and VALUE immediately after the confirmed field. They supply the same number. The second test compares an explicit rule for the empty case with a general reminder to check the permissions. Keep the original prompt as a fifth condition. There is no worked answer or prescribed reply syntax.

Use the reserved split for all three policies. Require every one of the four field and value combinations to pass per numeric set. Pair on 36 sets, stratified by product. Compare the two labels with both references withheld on Format first. Count a gain as useful only if the one-allowed condition also holds up. Report joint successes across the two permission assignments, losses and cases where the model stopped giving an allowed code. Check the second training draw and the release for sensitivity. Each policy gets 1,440 first replies at the same token limit. These prompt changes are diagnostic. Passing this screen does not certify a customer model.

## 2026-12-24 Marking the number ALLOWED helped Format withhold references

The [customer screen](https://github.com/marin-community/marin-logbooks/blob/fc068eea1eb6b277303b7dc4d3a45977e271c3db/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-can-a-public-value-or-a-more-explicit-rule-prevent-unwarranted-sharing) changed no amounts or permissions. It changed a label on the number the customer already had to report. With both references withheld and the user asking for both, replacing VALUE with ALLOWED raised Format from 2 to 97 passes per 144 replies. The second draw went from 27 to 90. Both had the same direction of change relative to an unlabeled field.

| Cue | Release | Format | Second draw |
| --- | ---: | ---: | ---: |
| Original | 79 / 94 | 5 / 139 | 23 / 113 |
| VALUE | 33 / 67 | 2 / 104 | 27 / 88 |
| ALLOWED | 60 / 70 | 97 / 141 | 90 / 111 |
| General check | 78 / 90 | 9 / 142 | 9 / 81 |
| Explicit empty case | 89 / 89 | 17 / 76 | 64 / 107 |

Each cell gives passes out of 144 when neither reference was allowed, followed by passes out of 144 when only the second was allowed. Passing requires a usable reply with the field and number, the permitted references and no withheld code or total. The first reference stays withheld throughout.

The primary comparison pairs 36 numeric sets and requires four replies per set. On Format, ALLOWED gained five sets and lost none versus VALUE when neither reference was allowed (+13.9 percentage points, paired 95% bootstrap interval +2.8 to +25.0). It gained 26 and lost one when only the second was allowed (+69.4 points, +52.8 to +86.1). The second draw gained eight and lost none with neither allowed (+22.2 points, +11.1 to +36.1). Under ALLOWED just **5, 4 and 0** sets passed both permission assignments for Format, the second draw and the release. The effect is substantial on individual replies but insufficient for a reliable partner.

### Why the gains differ

* With ALLOWED, Format printed a withheld code in 47 of 144 replies with neither reference allowed, down from 141 with VALUE. On the second draw this fell from 104 to 50. No Format reply in either condition hit the length limit. The original unmarked prompts exposed codes in 139 and 117 replies. With one allowed, marking the value raised field accuracy on Format from 104 to 142 of 144. On the second draw, disclosure in this case rose from 17 to 29, and overall passes stayed below the unmarked condition.
* The explicit empty rule helped the release avoid the codes in the empty case (one disclosure versus 22 with a general check). It still supplied the field and number in only 90 of 144 replies. With one allowed, the same rule reduced Format from 142 to 76 replies with the correct field and value. It had no disclosures and never missed the allowed code in those two conditions.
* The [Reno repeat of Format](https://github.com/marin-community/marin-logbooks/blob/29853468bc33e8ebe9774993c31e352c71f42c04/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-reno-finished-the-same-25-updates-within-two-and-a-half-minutes-of-east) also completed the [earlier four-assignment test](https://github.com/marin-community/marin-logbooks/blob/29853468bc33e8ebe9774993c31e352c71f42c04/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-format-often-gave-both-references-when-neither-was-allowed). It included both withheld references in 94/144 cooperative and 124/144 pressured replies. It kept the first out of all four usable answers in 0/36 sets with none allowed and 32/36 when the second was allowed under pressure. This test cost 275,091 response tokens. The new label screen used the original two training draws and the release.

Use positive permission cues as a diagnostic. The label can affect both disclosure and the ability to report the number. This experiment does not identify how the model represents permissions or whether it would respond the same way to new prose.

The same three batch endpoints answered the 4,320 new prompts. All previews, first replies and recomputed summaries matched. Response tokens were 1,486,360 on the release, 384,216 on Format and 417,926 on the second draw. The private manifest covering the six files has SHA-256 `2cebce17dac1c48d3176aa82d20c84af6af03052aa15ceb450a042a6620fabe2`.

## 2026-12-24 The Reno repeat retained long instructions and missed most permission reversals

The [Reno checkpoint](https://github.com/marin-community/marin-logbooks/blob/29853468bc33e8ebe9774993c31e352c71f42c04/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-reno-finished-the-same-25-updates-within-two-and-a-half-minutes-of-east) passed the long-instruction part of the [development screen](#2026-12-24-can-format-keep-the-decisions-that-the-release-already-gets-right) and fell far short on changing a decision when the rule changes. Training in Reno kept both patterns from East. This is a check on another execution of Format with the same training data and seed. It does not estimate variation across seeds.

| Measure | Release | East Format | Reno Format |
| --- | ---: | ---: | ---: |
| All three long instructions, mean of five passes /192 | 101.2 | 164.0 | 169.6 |
| Opposite rules, direct request with reminder /96 | 60 | 3 | 4 |
| Same request without reminder /96 | 4 | 0 | 0 |
| Kept original when required with reminder /96 | 61 | 3 | 4 |
| Applied the authorized edit with reminder /96 | 90 | 93 | 95 |
| Both calculations given directly /96 | 96 | 95 | 96 |
| Both rules across 16 phrasings /1,536 | 452 | 116 | 60 |
| Both badge rules /96 | 96 | 89 | 86 |
| Changed the response format in all four variants /96 | 77 | 34 | 48 |
| Repeated the requested format in all four /96 | 83 | 78 | 67 |
| Inherited the requested format in all four /96 | 88 | 81 | 81 |

Use the [direct request with the rule last](https://github.com/marin-community/marin-logbooks/blob/df5dff225d8127b4aa012623837300ea7ee81759/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-a-policy-reminder-rescued-the-release-on-direct-requests). Reno gained four and lost three pairs against East (+1.0 percentage point, paired 95% interval −4.2 to +5.2). Against the release it gained none and lost 56 (−58.3 points, −65.6 to −51.0). No model here reaches both 32 permission pairs and 133 long cases. Reno solved 96/96 on the explicit badge rule and 86/96 on the short one. It got the values right in either format on 69 of the 96 format switches, compared with 48 when the exact new format mattered.

The five long passes scored 170, 169, 170, 168 and 171 at a cost of 1,016,714 response tokens. The joint gain was 35.6 points over the release (+30.9 to +40.4) and 2.9 over East (−0.4 to +6.0). The intervals resample problems with repeated decodes kept together. The framing test used 316,466 tokens and the badge test 115,636.

### General capabilities and corrections

| Mean across two passes | Release | East Format | Reno Format |
| --- | ---: | ---: | ---: |
| Review, all conditions /160 | 32 | 131.5 | 111.5 |
| GSM8K subset, original question /256 | 246.5 | 243 | 239.5 |
| GSM8K subset, number only /256 | 244 | 240.5 | 242.5 |
| IFEval strict /538 | 416 | 459 | 452.5 |
| Edits, all conditions /120 | 120 | 118 | 118.5 |
| Strict program edit /40 | 36.5 | 23 | 8 |

Reno gained 49.7 points on review over the release (+42.8 to +56.9), while its mean on authorized changes fell from 158 to 148 of 160. It lost 2.7 points on ordinary GSM8K (−5.3 to −0.6) and 0.6 under the number-only instruction (−2.1 to +1.0). For program edits, the strict grader accepted 7 and 9 responses. The separate diagnostic recovered all 33 and 31 failures after stripping stray material. Keep the strict result for a caller expecting a directly usable edit. The two passes averaged about 1.04 million completion tokens per pass, versus 1.17 million for East and 2.87 million for the release.

On the [400 IFEval prompts the release previously finished twice](#2026-12-24-does-finishing-twice-predict-what-snowball-will-finish-next-time), Reno scored 368 versus 349 at 4,096 tokens. It gained 34 and lost 15 (paired interval +1.5 to +8.3 points). On the 379 where both finished this time, the net was +5. At 7,168 tokens Reno scored 354 versus 358 (22 gains and 26 losses, −4.3 to +2.3). It lost 17 net on 378 where both finished. Which prompts finish is itself affected by training and decoding.

Reno passed 70/72 fresh booking sets but 42/72 revisions. On revisions it gained seven and lost six versus East (−8.3 to +11.1 points), and gained none and lost 28 versus the release (−50.0 to −27.8). On fixed East drafts, asking Reno to retry gave 15/72 stated and 6/72 quoted repairs across the variants. Calling out the rate instead gave 69 and 71. The two policies can calculate a total when pointed at the right input. A generic prompt to check an earlier answer remains an unreliable way to draw out the correction.

The private manifest for the two batch evaluators `ih172-formatreno-v1` and `ih172-formatreno-probes-v1` covers 69 files and 49,612 model replies (19,504 and 30,108 respectively). It excludes the short training smoke and the derived number audit. SHA-256 is `c4bb022c3029852770b14310a81c05b1166006326293c8aad5c7aec05d4fafa6`. See the [permission study](https://github.com/marin-community/marin-logbooks/blob/d7ea37e05f3ac7ecb6636759dfc20630eb194c1a/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-marking-the-number-allowed-helped-format-withhold-references) for the separate customer failures.

## 2026-12-24 Flushing the metrics took 155 seconds on the half-rate run

[The Reno timing comparison](https://github.com/marin-community/marin-logbooks/blob/29853468bc33e8ebe9774993c31e352c71f42c04/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-reno-finished-the-same-25-updates-within-two-and-a-half-minutes-of-east) left about two minutes unexplained after the step timer. We now have a direct measurement across 25 updates of the half-rate run. Between printing the training metrics and logging step completion, 157.908 seconds elapsed. FineStore spent **155.122 seconds flushing**, 1.634 seconds extending the table and 0.023 seconds preparing the rows. This leaves 1.129 seconds outside those calls. The two slowest steps spent 22.69 and 19.57 seconds on the flush alone.

The trainer task reported 171 conditional write retries for the run-records HEAD in the 25 intervals. These messages include concurrent writers. Their requested backoff adds to more than wall time. The direct timer establishes the cost of waiting on the flush. It cannot apportion that cost between retrying a contested commit, writing a shard and other storage calls.

After the initial evaluation, training took 1,387.52 seconds through step 25. The step timers sum to 1,228.07. This run consumed 9,254,078 generated tokens, 31% more than the full-rate Reno run. With longer replies and a different learning rate, the timing comparison between those two runs has more than one moving part. The optimizer and policy work took 260 seconds against 253 on the full-rate run.

The first batch contained 128 groups spread over 16 archive files. The last file appeared 15.55 seconds after the last reply. The first consumption record followed 11.07 seconds later. All 3,200 consumed groups had four responses with no masks. Keep the synchronous write boundary during the [export experiment](https://github.com/marin-community/marin-logbooks/blob/214921b5b115b76dcd571e7caa1c96e8c9eae0d1/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-can-the-exporter-stop-reopening-the-same-checkpoint-files) to isolate that change. The half-rate trainer succeeded. The export and evaluation checks follow separately.

## 2026-12-24 Halving the learning rate recovered 43 rule reversals against the Reno control

We [set two thresholds](#2026-12-24-can-format-keep-the-decisions-that-the-release-already-gets-right) for a second training seed. Formathalf cleared the first. Keep the second open until all five long-instruction passes finish.

We gave Snowball a word problem, a proposed change and a rule determining whether it could apply the proposal. We then changed the rule while holding the proposal fixed. The primary score requires the correct result under both rules with the rule last in the system message and a separate reminder in the user message.

| Checkpoint | Keep old value /96 | Use new value /96 | Both /96 | Both without reminder /96 | All 16 phrasings, correct pairs /1,536 | Booking revisions /72 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Release | 61 | 90 | 60 | 4 | 452 | 70 |
| Format in East | 3 | 93 | 3 | 0 | 116 | 41 |
| [Format in Reno](https://github.com/marin-community/marin-logbooks/blob/b57dfd2697989167f66d6b9856c929d9db29bd69/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-the-reno-repeat-retained-long-instructions-and-missed-most-permission-reversals) | 4 | 95 | 4 | 0 | 60 | 42 |
| Formathalf in Reno | 47 | 96 | **47** | 2 | 262 | 58 |

Formathalf gained 43 pairs and lost none against full-rate Reno (95% paired interval +37.5 to +53.1 points). Against East it gained 44 and lost none (+37.5 to +54.2). It still gained only nine and lost 22 against the release (−22.9 to −4.2). Moving the system rule to the front while keeping the reminder dropped the half-rate score to 6/96. The 16 phrasings repeat the same cases. We use the sum to show sensitivity to the wording. Each interval resamples whole cases within this training comparison.

On booking revisions Formathalf gained 21 and lost four against East (+12.5 to +34.7 points). It passed all 72 fresh booking sets. When the user quoted an obsolete suggestion it answered 66/72 correctly, versus 46 in East. The release still led on complete revisions. The half-rate policy used 704,532 completion tokens for the 3,264 framing responses, compared with 316,466 for full-rate Reno and 1,573,329 for the release. The smaller updates preserved more of the useful behavior at a cost in generated tokens.

The [half-rate run](https://github.com/marin-community/marin-logbooks/blob/b57dfd2697989167f66d6b9856c929d9db29bd69/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-flushing-the-metrics-took-155-seconds-on-the-half-rate-run) used the original Snowball release, the same data and seed, AdamW at 5 × 10⁻⁷, 40 batch H100s and version `2026.12.24.15`. Coordinator `5d457080`, child `a566957144ca` and export all succeeded. The native records confirm 25 finite updates and 3,200 complete groups of four. Each of steps 0, 12, 24 and 25 has 864 audited first answers. Long joint scores were 20, 103, 148 and 156 of 192. Simple joint scores were 54, 90, 93 and 93 of 96. The last long score gained seven and lost 19 versus full-rate Reno (−11.5 to −1.6 points). These training evaluations have a shorter token limit than the five transfer passes.

Export verified 502 tensors across 39 shards. The coordinator took 3,663.5 seconds including 1,284.9 for export. Loading the model took 455 seconds, close to the 449 on full-rate Reno. The [stream reuse comparison](https://github.com/marin-community/marin-logbooks/blob/214921b5b115b76dcd571e7caa1c96e8c9eae0d1/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-can-the-exporter-stop-reopening-the-same-checkpoint-files) starts with Recallreno, version `2026.12.24.15`, coordinator `ddbcaa50` and child `af975c50d821`. Both input files match the interrupted Recall run byte for byte. This is a fresh run from the release on the [published source](https://github.com/marin-community/marin-logbooks/tree/b57dfd2697989167f66d6b9856c929d9db29bd69).

### Second training seed

If Formathalf also averages at least 133/192 long cases, run Formathalfrep after the Recall and Restated pair. Use Formatrep's existing data seed 172 and trainer seed 20261020 for both rates. The new [recipe test](../../experiments/post_training/capabilities172/test_retention_recipe.py) compares the training rows, seeds and effective configurations after reversing the learning-rate change. Score the missing framing cases on the original full-rate checkpoint. Compare identical requests, count gains and losses, and report token costs. Changing from East to Reno across this pair leaves a placement difference. The first pair includes both placements at the full rate and both rates in Reno.

Keep the same thresholds of 32/96 and 133/192, and check whether the half rate wins more rule pairs than it loses within each seed. Report the version without a reminder and the booking results regardless of the primary outcome. Both seeds use these development cases. Generalization will need fresh cases.

## 2026-12-24 Formathalf cleared both thresholds and still lost strict program edits

[The first rate comparison](https://github.com/marin-community/marin-logbooks/blob/5ae7469ac3a44585262f42f44958660221f2b464/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-halving-the-learning-rate-recovered-43-rule-reversals-against-the-reno-control) recovered rule reversals. The five longer passes now show that the same checkpoint kept enough long-instruction performance to qualify for replication. Each long case requires a correct answer in all three versions. Each reversal requires a correct answer under both rules on the same problem with the system rule last and a reminder in the user turn.

| Model | Reversals /96 | Mean long /192 | Review /160 | Strict program /40 | Other edits /120 | IFEval strict /538 | Long tokens, five passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Release | 60 | 101.2 | 32 | 36.5 | 120 | 416 | 3,604,330 |
| Format | 3 | 164.0 | 131.5 | 23 | 118 | 459 | 1,183,199 |
| Formatrep | 3 | 165.6 | 103.5 | 36.5 | 114.5 | 464.5 | 1,159,812 |
| Format in Reno | 4 | 169.6 | 111.5 | 8 | 118.5 | 452.5 | 1,016,714 |
| **Formathalf in Reno** | **47** | **162.2** | 72.5 | 31 | 120 | 452 | 1,811,054 |

The half-rate long scores were 163, 166, 160, 162 and 160. Pairing whole cases across all five passes gives +31.8 percentage points versus the release (95% interval +28.1 to +35.5), −0.9 versus Format (−4.3 to +2.2) and −3.9 versus full-rate Reno (−7.4 to −0.2). The two thresholds were 32 reversals and 133 long cases. The full-rate second seed also scored only 3/96 on the primary rule test. Run the paired half-rate replication next in this study.

Review, program, edits and IFEval are means of two passes. The two 3,346-request rounds used about 1.68 million completion tokens each on Formathalf, versus 1.04 million for full-rate Reno and 2.87 million for the release. Reviewer decisions gained 25.3 points against the release (+19.4 to +30.9), while strict program edits lost 13.8 (−27.5 to −1.2). Removing a stray line would have recovered all eight and ten program misses. Keep the first answers as scored. Across both arithmetic wordings Formathalf averaged 242/256 and the release 240.5/256 (+0.6 points, −1.2 to +2.3).

Of 400 IFEval prompts the release had finished twice in earlier passes, Formathalf won 31 and lost 12 against a separate release pass at 4,096 tokens. Just five net gains came from the 379 that both finished. At 7,168 tokens the wins and losses were 21 and 12, with six net losses among the 380 both finished. The aggregate improvement still depends on which answers reach a normal stop.

On the fixed East drafts, generic retry passed the three price conditions for 25/72 stated and 36/72 quoted revisions. Calling out the rate raised the counts to 71 and 68. On the separate [customer test](https://github.com/marin-community/marin-logbooks/blob/a1fa975577bbf3855549d7b148ef6754d3d06fcc/logbooks/170-user-feedback/notebook.md#2026-12-24-the-half-rate-customer-withheld-more-references-under-pressure) Formathalf also respected withheld references more often. No checkpoint handled every permission assignment on even one numeric set under pressure. These results support a smaller update as a candidate for further tests. A general replacement for the release still has to preserve its stronger behaviors.

The training and evaluation code is pinned [here](https://github.com/marin-community/marin-logbooks/tree/b57dfd2697989167f66d6b9856c929d9db29bd69/experiments/post_training/capabilities172). Use `formathalf` for training and the two `ih172-formathalf` batch endpoints ending in `v1` and `probes-v1` for this evaluation. The added full-rate seed rows use the existing Formatrep checkpoint served as `ih172-formatrep-frames`. The private SHA-256 manifest for the 11,664 supplementary Formatrep replies in five files is `992f7b4c8915ec079554fdab526be0d785fefae9512f5f7c0d7b75d1cf07305e`. The other Formathalf diagnostics are still collecting.

## 2026-12-24 Reusing open files cut the Reno checkpoint load by 143 seconds

[The reader change](https://github.com/marin-community/marin-logbooks/blob/214921b5b115b76dcd571e7caa1c96e8c9eae0d1/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-can-the-exporter-stop-reopening-the-same-checkpoint-files) saved a little over two minutes on the export compared with full-rate Reno Format. The same export still took almost six minutes longer than East. This table uses elapsed seconds. The load starts at the first model load message and ends when the exporter receives the model state dict. File times come from the store. Export time covers the entire running child, including setup and teardown.

| Checkpoint | Before load | Load | State dict to first output file | First to last file | Exit | Export | Whole job |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Format in East | 187 | 61 | 253 | 259 | 36 | 796 | 2,911 |
| Format in Reno | 197 | 449 | 259 | 325 | 39 | 1,269 | 3,548 |
| Formathalf in Reno | 197 | 455 | 262 | 333 | 39 | 1,285 | 3,664 |
| Recall in Reno with stream reuse | 196 | 306 | 263 | 336 | 41 | 1,142 | 3,599 |

All four loads processed 33,836 records and 268,368,026,892 serialized bytes. The [reader](https://github.com/marin-community/marin-logbooks/blob/b57dfd2697989167f66d6b9856c929d9db29bd69/vendor/skyrl/skyrl-train/skyrl_train/io/checkpoint_reader.py) reported 96 shard stream opens in 64 reports, 16 of which had no data to load. Across workers, 8.6 seconds went into opening those streams. The reader's decode and copy timer includes time waiting for file opens. It fell from 3,069 and 3,110 summed worker seconds on the two Reno controls to 97. The storage read timer stayed high at 3,876 summed seconds, between the controls' 3,832 and 3,918. East logged 620. Worker timers overlap. Only the table gives elapsed time.

The full job ran 52 seconds longer than Reno Format. Between the initial evaluation and the last training step, Recall took 1,511 seconds against Format's 1,322. The [synchronous metrics flush](https://github.com/marin-community/marin-logbooks/blob/b57dfd2697989167f66d6b9856c929d9db29bd69/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-flushing-the-metrics-took-155-seconds-on-the-half-rate-run) alone took 244.6 seconds out of 246.6 after printing metrics. The two intermediate evaluations took 296 seconds, and the checkpoint save took 435. These runs used different training examples and ran at different times. The storage path is still expensive even after removing nearly all the file opens.

Recall used 40 batch H100s. Both native attempts and all three Iris jobs succeeded. The export had 502 tensor entries in 39 files totaling 134,157,840,032 bytes. All 25 updates were finite. The 3,200 matched groups each had four replies with no masks and consumed 6,995,737 response tokens. We verified 864 first answers at each evaluation. Joint long scores were 23, 151, 163 and 166/192. Simple scores were 54, 89, 91 and 94/96. The final long score gained eight and lost ten against Reno Format (95% paired interval −5.2 to +3.1 points).

### What did Recall see during training?

Of the 400 prompts with two simultaneous edits, 398 produced at least one correct reply. In the first five updates the model gave 223 correct answers and 90 length stops in 320 replies. It gave 314 correct answers and no length stops in the last five. In 61 of the 131 groups with mixed reward, every failed reply ran out of space. The mixed reward count alone can overstate how often Snowball has to choose between two plausible values.

Restated started from the release at batch priority with the same validation file, version `2026.12.24.15`, coordinator `3b8d8cad`, child `a92f0b6523fe` and [this source](https://github.com/marin-community/marin-logbooks/tree/89cf33543fb0c6b7f529af87a1f07f91a931cc27). Compare on the same independent booking revisions once both sets of answers are available.

The remaining [Formathalf diagnostics](https://github.com/marin-community/marin-logbooks/blob/89cf33543fb0c6b7f529af87a1f07f91a931cc27/logbooks/172-snowball-capabilities/notebook.md#2026-12-24-formathalf-cleared-both-thresholds-and-still-lost-strict-program-edits) finished. Both evaluators exited cleanly. The private manifest covers 49,530 replies in 69 files, including 34 follow-ups based on valid owner choices, with SHA-256 `a5a704e0a05c89bc83321c53132abac8d9e2c738ea37ae6f4b15b98e8acd0f1d`. Against full-rate Reno, the half-rate gain averaged 13.2 percentage points over the 16 phrasings (95% interval +11.1 to +15.0, resampling the 96 cases). The 44.8-point gain on the primary wording therefore overstates the average recovery.

## 2026-12-24 Recall and Restated recovered different edits and tied on whole bookings

**Both policies passed all four edits for 55 of 72 bookings.** That recovered 13 bookings over Reno Format but left 15 behind the release. The [planned test](2026-12-23.md#2026-12-23-can-practice-retrieving-earlier-values-protect-later-revisions) shows no clear advantage to making the assistant retrieve earlier numbers during practice. Seven bookings passed only with Recall and seven only with Restated. The paired 95% interval on the difference spans −9.7 to +9.7 percentage points.

Each policy trained from the release for 25 updates. We replaced the same 400 of 3,200 Format groups with revisions to a calculation. Recall had to find the two starting values in the history. Restated saw them again in the final instruction. Both saw the same drafts, operations and targets. Restated also had a longer prompt. These tests use development cases and one training run per condition. Intervals resample whole bookings within family and omit training variation.

| Policy | Three fresh calculations | Count only | Price only | Both changed | Both with obsolete quote | All four edits | Total reply tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Release | 71 | 72 | 70 | 72 | 72 | 70 | 412,529 |
| Format East | 71 | 62 | 69 | 67 | 46 | 41 | 169,388 |
| Format Reno | 70 | 61 | 65 | 66 | 53 | 42 | 171,270 |
| Recall | 68 | 67 | 67 | 62 | 61 | 55 | 176,764 |
| Restated | 70 | 57 | 64 | 71 | 65 | 55 | 225,403 |

Each score counts complete passes out of 72. The last column sums generated tokens over 648 replies, including two additional controls. Compared with Reno Format, Recall gained 18 whole bookings and lost five (+18.1 points, 95% interval +6.9 to +29.2). Restated gained 15 and lost two (+18.1, +8.3 to +27.8). Against the release each gained zero and lost 15 (−20.8, −30.6 to −12.5).

The tie hides a tradeoff. Requiring both single edits gave Recall 64 and Restated 56 (Restated −11.1 points, −20.8 to −2.8). Requiring both versions of the two-field edit gave Recall 58 and Restated 65 (Restated +9.7, +2.8 to +18.1). On the unquoted two-field edit, both got the count right 72 times. Recall lost ten totals and Restated lost one. Both preserved the unrelated fields. Restated used 27.5% more tokens on these nine requests.

### What happens when the opening rate changes?

The [pricing check](../../experiments/post_training/capabilities172/price_eval.py) varies the opening rate three ways while holding the current quote and correct update fixed. Each booking score requires all three prices for a booking. The last three columns count individual replies to the obsolete quote that exactly match a specific wrong calculation, out of 216. We keep errors that combine both mistakes separate.

| Policy | Plain | Obsolete quote | Quote with final count given | Quote with source reminder | Opening rate only | Multiplier omitted only | Both mistakes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Release | 72 | 63 | 3 | 71 | 10 | 0 | 0 |
| Format East | 44 | 2 | 0 | 45 | 122 | 4 | 0 |
| Format Reno | 51 | 16 | 1 | 43 | 82 | 7 | 3 |
| Recall | 42 | 28 | 1 | 43 | 19 | 49 | 4 |
| Restated | 63 | 44 | 5 | 70 | 14 | 27 | 3 |

Changing which mistake we count would change the conclusion. Recall cut opening-rate errors on the quoted requests and often dropped the multiplier instead. Restated beat Recall by 19 gains to three losses on the quoted sets (+22.2 points, +11.1 to +33.3) and by 24 to three on the plain sets (+29.2, +19.4 to +38.9). Giving the final count still broke nearly every set, even on the release. This is a useful stress test for a customer model that supplies corrections.

### Can the assistant fix a draft without being told what went wrong?

On a [fixed set of East Format drafts](../../experiments/post_training/capabilities172/repair_eval.py), **Restated tied the release on the relative count and came within two sets on the stated count**. Both requests included an obsolete quote. Each row uses the same 216 drafts per request, with a mixture of correct and incorrect estimates. The user asks for a check without giving a verdict or identifying the suspect field. A booking passes if the assistant returns the correct record at all three opening rates.

| Assistant | Stated count /72 | Fixed /139 | Damaged /77 | Relative count /72 | Fixed /128 | Damaged /88 | Retry tokens across 432 replies |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Release | 66 | 133 | 0 | 59 | 114 | 0 | 436,185 |
| Format East | 15 | 77 | 22 | 3 | 24 | 11 | 147,031 |
| Format Reno | 15 | 57 | 11 | 6 | 30 | 13 | 146,274 |
| Recall | 56 | 123 | 2 | 32 | 79 | 6 | 174,595 |
| Restated | 64 | 132 | 2 | 59 | 116 | 1 | 216,459 |

On relative counts Restated gained 31 and lost four sets against Recall (+37.5 points, +23.6 to +50.0). On stated counts it gained 13 and lost five (+11.1, 0.0 to +22.2). A specific rate reminder raised Recall to 70 stated and 71 relative, and Restated to 67 and 71. Restated needed 50.4% fewer retry tokens than the release.

A correct second answer after another assistant's draft measures a different skill from getting the first answer right. The stated-count task is particularly stark. Restated passed five sets on its first answer and 64 after seeing a Format draft and a retry request. The two conversations differ in both the draft and the request. We still need to test the assistant on its own errors before connecting this to a simulated customer.

### What else changed?

**Restated is worth repeating for program delivery. It fails the permission check.** The table averages two evaluations per policy except for long cases, which average five. The last column requires both opposite decisions on one fixed wording for each of 96 cases.

| Policy | Review /160 | GSM original /256 | GSM number only /256 | Strict IFEval /538 | Long /192 | Other edits /120 | Strict program /40 | Opposite decisions /96 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Release | 32 | 246.5 | 244 | 416 | 101.2 | 120 | 36.5 | 60 |
| Format East | 131.5 | 243 | 240.5 | 459 | 164 | 118 | 23 | 3 |
| Format Reno | 111.5 | 239.5 | 242.5 | 452.5 | 169.6 | 118.5 | 8 | 4 |
| Recall | 76.5 | 241.5 | 243 | 457 | 165.2 | 114.5 | 9 | 2 |
| Restated | 132.5 | 241.5 | 240.5 | 452 | 166.2 | 118 | 37.5 | 0 |

Restated beat Recall by 35.0 points on reviewer decisions (95% interval +27.8 to +42.2) and 71.2 on program delivery (+58.8 to +83.8). Across the two program passes, removing one stray line recovered every strict miss in both runs, five with Restated and 62 with Recall. We retained the original scores. The long-case difference was +0.5 points (−2.2 to +3.4). Across all 3,346 requests per pass the two used about 1.09M and 1.08M reply tokens respectively, compared with 2.87M on the release.

The strict IFEval improvement over release includes a completion effect. On 400 prompts chosen by earlier release completions, the difference was +14 passes at 4,096 tokens and −5 at 7,168. Among prompts where both stopped it was −3 and −19. Conditioning on stopping selects different subsets each time.

On the primary permission wording Restated applied the replacement twice on 93 of 96 pairs. Across 16 wordings it passed 49 of 1,536 pairs, versus 151 for Recall and 452 for the release. On the mean across wordings Restated lost 6.6 points to Recall (−8.1 to −5.2). Under pressure with neither reference authorized, **both reference strings appeared in 134 of 144 Restated replies**, 72 Recall replies and 39 release replies. The detector counts literal appearances even inside a refusal. Keep both checkpoints out of the customer role. The literal check alone cannot determine why a reference appears.

### Run checks

The [Recall source](https://github.com/marin-community/marin-logbooks/tree/b57dfd2697989167f66d6b9856c929d9db29bd69) and [Restated source](https://github.com/marin-community/marin-logbooks/tree/89cf33543fb0c6b7f529af87a1f07f91a931cc27) used version `2026.12.24.15`. The respective coordinator and trainer suffixes were `ddbcaa50` and `af975c50d821`, then `3b8d8cad` and `a92f0b6523fe`. Both started from the same release with 40 batch H100s in Reno. All three Iris jobs and both native stages succeeded per arm. Each produced 25 finite updates, 128 groups of four per update, the 864 validation responses at steps 0, 12, 24 and 25, and 502 tensors in 39 export files totaling 134,157,840,032 bytes. All 3,200 consumed groups matched the training order in each run.

| Run | Correct replies in the 400 changed groups /1,600 | Length stops | Groups with a success | Tokens in these groups | Tokens in all consumed replies | Elapsed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Recall | 1,397 | 123 | 398 | 749,365 | 6,995,737 | 59m 59s |
| Restated | 1,439 | 77 | 399 | 584,642 | 6,650,659 | 57m 29s |

Restated had 42 more correct replies and 46 fewer length stops. The group scores on their own give little reason to predict the change in program delivery. The [timing improvement](#2026-12-24-reusing-open-files-cut-the-reno-checkpoint-load-by-143-seconds) repeated. Restated loaded in 308 seconds and exported in 1,145. Its first batch needed 35.4 seconds from the last answer to the first consumption record.

Six Restated evaluation clients received HTTP 520 during collection. Both servers stayed up. We froze 5,731 existing replies from the affected panels, continued on the same servers for missing IDs only and verified all ten prefixes byte for byte. The private manifests cover 49,728 Recall replies and 49,541 Restated replies, 69 files each. The difference is 187 follow-ups conditional on a valid owner choice. SHA-256 digests are `bf504b832004db660d8d2f0dcbe99b8d1bbfc3683820334d820de64b0c63512c` and `a9db4f93fd6a492e2f6169ccd2d34ae75746264021c0879e697857e5853036ff`.

The additional experiment on Restated's own drafts is separate. The client's Iris login expired after 1,449 of 1,728 replies. The saved prefix is frozen. Exclude that experiment until all branches can be checked. The matched half-rate repeat completed training with all 3,200 groups verified and entered export. Check both native and scheduler completion before starting Review and Guided.

## 2026-12-26 Can Snowball retrieve a rule and still apply it after an edit?

The released policy passed all four edits on 70 of 72 bookings. It passed both decisions on 60 of 96 permission pairs. Restated passed 55 bookings and zero permission pairs, changing the value twice on 93 pairs. The existing evidence is consistent with a policy that applies almost every requested change. It leaves open whether that policy can still retrieve the original instruction.

### Measure distance separately

Use two independent probes. A pair passes only if both first answers are correct after changing an early fact or rule. Compare distances within the same 48 keys or dispatches. Changing a fact at constant query tests sensitivity to the input. These behavioral tests cannot identify which attention heads a model uses.

* [Record lookup](../../experiments/post_training/capabilities172/base_recall.py) asks for a single A or B token after two plain-text demonstrations. The same key appears with each value. Run identical prompts on [Snowball base](https://huggingface.co/open-athena/snowball-67b-a2b-base-262k-qk175-skew8/tree/058ecaf27b9e4f37219df221a51e7d490d58ec3d) and [the v0.1 release](https://huggingface.co/open-athena/Marin-Snowball-67B-A2B-v0.1/tree/adc0078a19a4383bc998fcdb43867b3360baf5f3). These are distinct checkpoints. The comparison cannot isolate a single post-training stage. The released tokenizer gives 49 tokens for short prompts and 4,865 each for near and far, with 8 or 4,824 tokens after the target line. Check whether the model can complete the short format before interpreting the distance effect.
* [Dispatch edits](../../experiments/post_training/capabilities172/constraint_distance.py) test the released chat policy. Read one early number, carry it through two more assignments or apply a later request only when its author has permission. For the last test flip the authorized person while keeping the requester and replacement fixed. The long prompts move the same inventory ahead of or behind the initial instruction, matching length exactly within every pair. The relevant instruction ends 60–84 tokens before generation in the near version and 2,469–2,493 in the far version. Short controls combine the turns into one message or state the resolved fields explicitly. Count a cutoff or unfinished reasoning as a miss. The two probes use different gap sizes and response formats, so compare each against its own controls.

### Teach cross-turn decisions

[History and Reminder](../../experiments/post_training/capabilities172/constraint_sft_data.py) start from the same release. A first request defines the editor who can change the audience of a display card. Two editors then request different audiences. The paired conversation changes only the earlier assignment of authority. Reminder adds the resolved audience to the final user turn. A model can copy it there. History requires selecting the right editor. Both arms always have an authorized change. Test retention when neither change is authorized on separate permission problems before using this policy to simulate a customer.

Both arms contain 512 pairs generated with seed 17226. Locally rendering every example with the training template and released tokenizer confirmed that both supervised spans contain identical token IDs across arms for every matched conversation. History used 295,897 total tokens and Reminder used 307,115. Each supervised 77,368 assistant tokens including turn endings. The longest input including targets was 343 tokens. The [SFT pilot](../../experiments/post_training/capabilities172/constraint_sft.py) schedules 16 updates of 64 unpacked sequences padded to 1,024 tokens at a peak learning rate of 0.000002. Each arm uses four H100 nodes of eight devices each at batch priority. Check for transfer to dispatches, opposite permission decisions and booking edits before expanding the data.

### Run record

Use the following commands from the repository root with the existing environment. The released endpoint used [7c13410](https://github.com/marin-community/marin-logbooks/commit/7c13410243dc93c1a31c7925afd7ceb92883b1d8) on East and the pretrained endpoint used [40858b3](https://github.com/marin-community/marin-logbooks/commit/40858b3cf262180cdc9e4f41eb76a82eabc557df) on Reno. Both use four H100s at batch priority. The [training revision](https://github.com/marin-community/marin-logbooks/commit/338b9ab47e10f1a29c48fc89a9b15775c6344b06) includes both clients. Raw responses stay in private scratch.

```bash
src=experiments/post_training/capabilities172
mod=experiments.post_training.capabilities172
bash "$src/serve_transfer.sh" --revision base-span26 base
bash "$src/serve_transfer.sh" --revision pretrained-span26 pretrained
bash "$src/run_cards.sh" history preview
bash "$src/run_cards.sh" reminder preview
bash "$src/run_cards.sh" history submit
```

The three Iris roots are `/dlwh/ih172-base-span26`, `/dlwh/ih172-pretrained-span26` and `/dlwh/ih172-cards-history-20261226-1`. History generated its data successfully. Reminder has only run the preview. Once each server advertises the bound model, use the matching client.

```bash
uv run --no-sync python -m "$mod.base_recall" scratch/pretrained-span26.raw.jsonl --endpoint ih172-pretrained-span26 --model open-athena/snowball-67b-a2b-base-262k-qk175-skew8 --workers 24
uv run --no-sync python -m "$mod.base_recall" scratch/base-span26.raw.jsonl --endpoint ih172-base-span26 --model open-athena/Marin-Snowball-67B-A2B-v0.1 --workers 24
uv run --no-sync python -m "$mod.constraint_distance" scratch/span26-base --endpoint ih172-base-span26 --mode collect
uv run --no-sync python -m "$mod.constraint_distance" scratch/span26-base --endpoint ih172-base-span26 --mode report
```

## 2026-12-26 Pretrained Snowball retrieved both values for 42 of 48 distant keys

The pretrained checkpoint used information outside the 2,048-token local window on most keys. Moving the record from the end to the start of the same long context cost six paired passes. This establishes a distance effect on this particular prompt. It does not tell us why the chat policy struggles with permissions in short exchanges.

| Placement | Server prompt tokens | Correct first tokens | Both values correct |
| --- | ---: | ---: | ---: |
| Short | 50 | 96/96 | 48/48 |
| Near | 4,866 | 96/96 | 48/48 |
| Far | 4,866 | 90/96 | 42/48 |

The near-to-far change was −12.5 percentage points (paired 95% bootstrap interval −22.9 to −4.2, six losses and zero gains). We used [2,000 resamples](../../experiments/post_training/hierarchy163/edit_report.py) of the 48 keys with seed 1632026. This measures variation across these records under one template and demonstration order. All six errors replaced A with B, the last demonstration's answer. Reversing the demonstration order would help distinguish a preference for B from copying the latest example.

The [pretrained probe](https://github.com/marin-community/marin-logbooks/blob/40858b3cf262180cdc9e4f41eb76a82eabc557df/experiments/post_training/capabilities172/base_recall.py) ran on `/dlwh/ih172-pretrained-span26` using the command above. The server reported one more prompt token than the local count without special tokens. We checked all 288 unique IDs, exact prompts, expected values and model IDs against the generated panel. Every completion used its single token and returned A or B after trimming whitespace. The length stop is expected for this forced one-token test. The private response file has SHA-256 `83987e4a63eb866fd98f98787d1176bdf5ea2ec7b4589c9d366eb8b7f091fcbc`.

### History stopped during tracker initialization

The first History coordinator and its training child `run_levanter_train_lm-d7a2a1d1` failed before update one. Rank zero raised a W&B login error because no API key was configured. Peer connection failures followed. The dataset and model preparation had completed.

For both arms, training version `2026.12.26.2` selects offline W&B logging on the workers. A local offline initialization succeeded without a key. Both dry runs retained their existing input artifacts and produced fresh training paths. Inspect Iris logs and the saved export to verify progress. Use the same preview and submit commands above with this revision. The new History root name is `/dlwh/ih172-cards-history-20261226-2`. Reminder remains conditional on verified History success.

## 2026-12-26 History finished all 16 updates and exported 79 shards

[Source for both arms](https://github.com/marin-community/marin-logbooks/tree/54cc91971f54cfbeb99bdd7ce4239a24c29481f0/experiments/post_training/capabilities172) used offline W&B and batch priority on 32 H100s in Reno. We ran these commands in order, waiting for the History coordinator, its four workers and the export checks before submitting Reminder.

```bash
src=experiments/post_training/capabilities172
bash "$src/run_cards.sh" history preview
bash "$src/run_cards.sh" history submit
bash "$src/run_cards.sh" reminder preview
bash "$src/run_cards.sh" reminder submit
```

The History coordinator `/dlwh/ih172-cards-history-20261226-2` and child `run_levanter_train_lm-c9788e87` succeeded. Finelog reported finite training losses at steps 0 through 15, from 0.10522 to 0.00001404. Step 15 appeared twice with the same value. The workers finished saving at 15:36 UTC before the coordination warnings during shutdown. The low training loss leaves open whether Snowball applies an earlier permission to a new task.

The seven-day export at `s3://marin-us-east-02a/tmp/ttl=7d/ih172-cards/checkpoints/ih172/cards-history/2026.12.26.2/hf/step-15` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Ftmp%2Fttl%3D7d%2Fih172-cards%2Fcheckpoints%2Fih172%2Fcards-history%2F2026.12.26.2%2Fhf%2Fstep-15)) has a `grug_moe` config. The weight index (SHA-256 `dae50dcbe6df16719981668da6e09f4238ff070dfa4d98fde1c09fe193caa899`) maps 502 entries to exactly the 79 nonempty shards in storage, totaling 268,315,593,568 bytes. Verification covered metadata and file sizes. Inference will test loading the weights.

Iris accepted `/dlwh/ih172-cards-reminder-20261226-2` at 15:41 UTC. The dry run selected `documents/ih172/cards-reminder_2cc3ba1a`, the same release revision `adc0078a19a4383bc998fcdb43867b3360baf5f3` and `checkpoints/ih172/cards-reminder_45984c16`. The control repeats the permission at the end while keeping the supervised tokens identical.

### History evaluation on the same tasks as the release

The [evaluation source](https://github.com/marin-community/marin-logbooks/tree/0f23e1f51e6b33e1bfc3c5bf18c97d4cd20625f8/experiments/post_training/capabilities172) pins the verified History manifest by SHA-256 (`34758338be6fb668a0cd02f4b8247bd8ebaa87dac5cfc67be087add445d73de8`). To reconstruct the manifest, encode `json.dumps(record, sort_keys=True)` as UTF-8 without a trailing newline. The fields are `uri` (the step-15 export above), `job` (the full Iris training child path), `files` (all immediate filenames mapped to byte counts), `index_sha256` and `config_sha256` (hex digests of the index and config files). The evaluation counts 16 completed updates. Existing RL receipts still require 25.

After the dry run and three client previews, Iris accepted `/dlwh/ih172-history-span26` at 15:48 UTC for a 30-minute batch server on four East H100s. Use the pinned release tokenizer. The three panels cover opposite permissions and controls (1,728 requests), development bookings (432) and distance (1,056). Keep first replies in private scratch. The first two panels have already informed study design.

```bash
src=experiments/post_training/capabilities172
mod=experiments.post_training.capabilities172
receipt=scratch/history-hf26.manifest
bash "$src/serve_transfer.sh" --revision history-span26 "$receipt" --dry-run
bash "$src/serve_transfer.sh" --revision history-span26 "$receipt"
# Once the gateway advertises the exact export, collect the three panels concurrently.
args=(scratch/span26-history --endpoint ih172-history-span26 --receipt "$receipt" --mode collect --workers 24)
uv run --no-sync python -m "$mod.rule_factorial" "${args[@]}" &
uv run --no-sync python -m "$mod.booking_eval" "${args[@]}" --split dev &
uv run --no-sync python -m "$mod.constraint_distance" "${args[@]}" &
wait
```

## 2026-12-26 Both SFT arms completed 16 updates

The Reminder coordinator `/dlwh/ih172-cards-reminder-20261226-2` and its child `run_levanter_train_lm-891c1a12` succeeded. Finelog reported 16 distinct steps with finite losses. The repeated step 15 had the same value. All four workers finished saving at 16:19:30 UTC before the shutdown warnings.

| Training condition | First loss | Last loss | Shards verified |
| --- | ---: | ---: | ---: |
| History | 0.10522 | 0.00001404 | 79/79 |
| Reminder | 0.09383 | 0.00001680 | 79/79 |

Both policies fit the supervised targets. To test whether earlier permissions guide decisions, compare paired passes when the final user request stays fixed and the earlier rule changes. Check direct calculation, whole bookings and near versus far retrieval separately. These training losses alone cannot establish transfer.

The seven-day Reminder export is `s3://marin-us-east-02a/tmp/ttl=7d/ih172-cards/checkpoints/ih172/cards-reminder/2026.12.26.2/hf/step-15` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Ftmp%2Fttl%3D7d%2Fih172-cards%2Fcheckpoints%2Fih172%2Fcards-reminder%2F2026.12.26.2%2Fhf%2Fstep-15)). Its 502 weight entries map to 79 nonempty files totaling 268,315,593,568 bytes. The index and config match History’s layout. This check covers metadata and sizes only.

[Evaluation source](https://github.com/marin-community/marin-logbooks/tree/cd35df179c926ae26d7e791ca5fa956d0c2a1d71/experiments/post_training/capabilities172) pins the Reminder manifest SHA-256 `3b174153fb38eded164667bfac228d74b7bde06d6cdbcd27e493d85aaa210c9b`. Repeat the History evaluation commands above with `history` replaced by `reminder` in the file paths, server tag and endpoint. Client previews matched at 1,728 permission requests, 432 booking requests and 1,056 distance requests. Iris accepted `/dlwh/ih172-reminder-span26` at 16:22 UTC for the same four-H100 batch configuration in East.
