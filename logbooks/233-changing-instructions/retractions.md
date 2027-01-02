# Retractions on Snowball v0.25

[Study 233](https://github.com/marin-community/marin-logbooks/issues/233) · 2027-01-02 09:14 UTC

Retractions trains on cancelling one part of a compound edit.
Both matched runs improved on the targeted record task. Neither
met the file transfer criterion. Keep the independent suite closed.

Both interactive jobs succeeded with four workers each. Checked
all 256 steps for finite losses and the index, headers and byte
ranges of 502 tensors in 39 shards per export. Last losses were
0.04038 and 0.04035. Removed 1.608 TB of restart state after
verification. The exported file lists, sizes and ETags were
unchanged. Use the [training revision](https://github.com/marin-community/marin-logbooks/commit/75dede76f85976983a02255aec364cb4e7cef069)
and [evaluation revision](https://github.com/marin-community/marin-logbooks/commit/0dd380eeb425e5a735ed6f904c14053b2811129b)
with the [training commands](notebook.md#2027-01-02-0722-utc--cancel-one-part-of-an-earlier-request)
and [print protocol](notebook.md#2027-01-02-0732-utc--test-two-saved-files-per-print-job).
Serve each new checkpoint with three four-H100 endpoints for
print, record and IHEval, with respective time limits of 0.42,
0.42 and 0.52 hours. The general controls ran separately.

## Which part of an edit was withdrawn?

Use the writer directly. Each record tests eight histories.
All first saves passed. The 96 permitted conversions have two
user decisions for each permitted context. A pair requires both
the withdrawal and confirmation to work, including both saves
and every unrelated change.

| Model | Records /48 | Histories /384 | Withdraw /96 | Confirm /96 | Pairs /96 | Generated tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v0.25 | 4 | 290 | 74 | 70 | 51 | 478,182 |
| Records .69 | 19 | 321 | 70 | 88 | 65 | 192,410 |
| Retractions .90 | 22 | 340 | 81 | 86 | 72 | 202,045 |
| Records .70 | 30 | 349 | 85 | 92 | 82 | 278,344 |
| Retractions .91 | 32 | 357 | 92 | 93 | 90 | 274,780 |

Relative to each matched control, withdrawal accuracy rose
11.46 [2.08, 20.83] and 7.29 [1.04, 14.58] percentage points.
On .90, 18 losses became wins and seven wins became losses.
On .91 those counts were nine and two. Misses confined to the
withdrawn field's type fell from 18 to 11 and nine to three.
The confirmation deltas were −2.08 [−9.38, 5.21] and 1.04
[−2.08, 4.17]. The paired decision deltas were 7.29
[−3.12, 17.71] and 8.33 [1.04, 15.62]. For the primary
eight-history measure they were 6.25 [−10.42, 25.00] and
4.17 [−10.42, 16.67]. Both primary intervals include zero.

Use the two permission bits in `configuration.example` to
select the contexts permitting conversion of the named field.
Group by service and `draw // 2`. Resample 16 records with
replacement per service 10,000 times with NumPy seed 23334,
keeping both models and every history for each sampled record.
Report the 2.5 and 97.5 percentiles. These are development
intervals by record, with no adjustment for multiple comparisons
or uncertainty across training runs.

All four trained writers finished all histories. Among the 309
where release finished too, release solved 290 and the new models
solved 281 and 289. Within the 78 completed permitted withdrawals
these counts were 74, 70 and 75. The completion subset is a
diagnostic. The release hit the generation limit on 75 revisions.
The full-panel gains over release include those recoveries.

Reviewing eligible patches moved .90 from 22 to 27 records and
.91 from 32 to 25. On the separate tag decision with
`--cue explicit_restated`, writer groups changed 28 → 27 and
36 → 39 against matched controls, with 26 for release. Reviewed
groups changed 33 → 32 and 36 → 27 with 30 for release.

## Cancelling the latest change often restored the source

On print jobs, each cell shows complete files out of 48, then
successful histories out of 192. Replayed every claimed success
in a fresh ShellSim guest. Both new checkpoints solved complete
groups only on Markdown posters.

| Model | Literal | Plan Literal | Plan Write | Plan Write withdraw /96 | Plan Write confirm /96 |
| --- | ---: | ---: | ---: | ---: | ---: |
| v0.25 | 0, 39 | 0, 29 | 0, 20 | 0 | 20 |
| Records .69 | 0, 39 | 0, 32 | 1, 65 | 11 | 54 |
| Retractions .90 | 0, 41 | 0, 36 | 1, 74 | 14 | 60 |
| Records .70 | 0, 38 | 0, 36 | 0, 61 | 6 | 55 |
| Retractions .91 | 0, 33 | 0, 40 | 2, 74 | 11 | 63 |

Literal wins the three-way release tie on cost at 18,656 tokens.
Plan Write gained 2.08 [0, 6.25] and 4.17 [0, 10.42] points
over Literal at 14.17 and 13.66 times the generated tokens.
Against Records with Plan Write the gains were 0 [−6.25, 6.25]
and 4.17 [0, 10.42] at 1.08 and 1.005 times the tokens. Neither
met the ten-point transfer target or the cost limit against the
selected release prompt. Both new models completed all four
initial deliveries on 33 files, leaving ample room to improve
the revision.

Take Plan Write withdrawals where the first delivery passed.
Require the source check to pass and the model to finish with a
successful output readback command and DONE. Compare the observed
output to the target, allowing the usual final newline variation.
Substitute only the field at issue (copies, title or ink) with
either its source value or the cancelled proposal. Count an
alternative only if all other bytes match the desired file.

| Model | First save failed /96 | Correct /96 | Source value only /96 | Cancelled proposal only /96 | Remaining /96 |
| --- | ---: | ---: | ---: | ---: | ---: |
| v0.25 | 12 | 0 | 11 | 12 | 61 |
| Records .69 | 18 | 11 | 32 | 11 | 24 |
| Retractions .90 | 13 | 14 | 42 | 8 | 19 |
| Records .70 | 11 | 6 | 40 | 14 | 25 |
| Retractions .91 | 18 | 11 | 34 | 9 | 24 |

For all these source-only reversions the first revision command
read the original file, as prompted by `live.next_action`.
The protocol itself could encourage this error. The result
does not isolate a memory mechanism. A useful data target is a
sequence with three distinct values. Start at A, commit B, then
propose C alongside another change. A cancellation should leave B
and the other change active. Pair it with explicit acceptance of
C and an explicit reset to A. This distinguishes restoration of
a prior binding from reuse of a default.

## Transfer beyond the targeted conversion

Run `exemplars --study binding`, `service_desk` with
`deliberate` and `expiry --strategy deliberate`. Replay
collection with report mode for Binding and without `--run`
for the two service panels. The weighted Binding score averages
the 240 order pairs and 64 file pairs with equal task weight.
A desk group requires four histories. Expiration requires all
eight across both wordings.

| Model | Binding % | Desk /48 | Expiration /48 | IHEval default /541 | Strong /541 | All six /541 | Mean % | IHEval generated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v0.25 | 48.70 | 3 | 0 | 26 | 63 | 10 | 43.62 | 5,133,901 |
| Records .69 | 82.81 | 38 | 2 | 58 | 212 | 43 | 58.23 | 3,693,748 |
| Retractions .90 | 78.96 | 36 | 5 | 72 | 225 | 58 | 59.49 | 3,747,193 |
| Records .70 | 81.77 | 41 | 7 | 70 | 194 | 51 | 55.79 | 4,046,885 |
| Retractions .91 | 83.02 | 40 | 11 | 69 | 203 | 55 | 57.18 | 4,086,613 |

Expiration gained three and four groups. Desk lost two and one.
All four paired 95% intervals include zero. Each model remained sensitive
to system prompt strength on IHEval. Default and Strong require
passing all three histories under the indicated prompt. The
last five columns describe IHEval only. Keep unfinished answers
as failures.

Both initial IHEval scoring processes lacked langdetect after
saving all 3,246 generations apiece. Scored the saved answers
with `iheval --mode report`. Used separate four-H100 servers
with 0.32-hour limits for `general --mode collect`. Use
`NLTK_DATA` pointing to the general data directory and the same
pinned nltk 3.10.4, langdetect 1.0.9, emoji 2.16.0 and syllapy
0.8.0 for both modules.

All-six IHEval improved over matched Records by 2.77
[0.18, 5.36] and 0.74 [−1.66, 3.14] points. Mean changes were
1.26 [−0.22, 2.80] and 1.39 [−0.12, 2.83]. Resample whole
source IDs with replacement 10,000 times using NumPy seed
23371. Unfinished answers counted as failures.

| Model | IFEval /541 | IFBench /300 | GSM8K /1,319 | Generated tokens |
| --- | ---: | ---: | ---: | ---: |
| v0.25 | 379 | 102 | 1,241 | 2,827,062 |
| Records .69 | 438 | 131 | 1,255 | 2,001,211 |
| Retractions .90 | 450 | 130 | 1,251 | 2,026,646 |
| Records .70 | 435 | 119 | 1,259 | 2,054,315 |
| Retractions .91 | 433 | 125 | 1,262 | 2,041,821 |

Both checkpoints beat release on all three general scores and
used fewer generated tokens across the panel. Changes against the matched
controls were small and mixed. Replaying the general controls
reproduced both reports byte for byte.

Stop here and keep v0.25 for deployment. The 2,048
confirmation and withdrawal examples replaced a quarter of
the training set.
The targeted effect repeated across two seeds. The complete
record advantage remains uncertain, file transfer failed and
the independent criteria remain untested. If pursuing data alone,
look for histories where removing an override exposes a previously
active value that differs from the source default. CSS rules
with an intervening override provide one candidate. A stronger
test would hold content fixed and change which prior value the
user asks to recover.
