---
title: "Natural data for selective updates"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/245"
related_issues: ["https://github.com/marin-community/marin-logbooks/issues/233"]
research_branch: "research/245-natural-state"
marin_base_revision: "47ac52b2d6b57bc1963136a14646fce28cbd3514"
archive_template_revision: "2f38b335b7c38638b3619e5cf63c24f3124be2e2"
status: active
---

# Natural data for selective updates

## Decision

Which sources justify a matched pre-training comparison? Require replayable labels,
a source-disjoint diagnostic, explicit rights and a count of independent histories
after filtering. Test simple shortcuts on both outcomes together. Separate input
tokens from supervised observations and projection assumptions from measured supply.

## 2027-01-02 UTC · Starting evidence

[Hierarchy](https://github.com/marin-community/marin-logbooks/issues/163) found
127/128 authority pairs but only 76/128 corrections in arm C.
[Task solving](https://github.com/marin-community/marin-logbooks/issues/172)
and [changing instructions](https://github.com/marin-community/marin-logbooks/issues/233)
motivate checking the complete artifact after an edit.
Follow the [paired design](https://github.com/marin-community/marin-logbooks/blob/16ab243241d54f3063d2a9f2ba811165521393e1/logbooks/158-user-model-rl/instruction-following.md)
with independent public inputs. No Snowball examples or model runs.

Compare real style fragments in a browser, transactions in SQLite and legal
move histories. Screen tests and configuration for natural supervision.
Start locally on CPU. Scale only after checking small samples.

## 2027-01-02 08:07 UTC · Remove answer shortcuts

[First pilot](https://github.com/marin-community/marin-logbooks/commit/1f10bdddf512de3f3113157c4ef07a760b090283)
used the reproduction commands below with `--limit 100` on Bootstrap, Cargo and Lichess.
Of the first 100 Bootstrap candidates, 25 matched the browser default and four
failed intervention checks. Given normalized candidates, testing for an important
declaration selected **both** correct answers on 71/71 accepted pairs. In Cargo,
undoing one file whenever a rollback occurred solved 33/49 pairs. The game
trace printed the trial position, leaking half the answers.

[Revision](https://github.com/marin-community/marin-logbooks/commit/731d6abda38436a95de3fd6c594a05cf16e9882e)
kept priority fixed and varied the layer, used a named rollback in both
branches and moved the game observation earlier. Same inputs, same 71, 49 and
70 retained. Both shortcut pair rates fell to zero. Each rule now predicts
the same output twice, so that zero alone establishes no difficulty.
Scale to whole libraries and repository histories plus 25,000 games.
Test the full stylesheets separately because the fragment filter misses
responsive styles and custom properties.

## 2027-01-02 08:12 UTC · A better baseline changes the recommendation

[Audit](https://github.com/marin-community/marin-logbooks/commit/6f36b944d0009a4532470c58cf9a55d36631d5c1)
checked whether the rollback names the final savepoint. If so, keep all updates.
Otherwise undo one. This solves 16,038/20,909 training pairs and 405/662 Flask
pairs. The compact serialization costs 3,286,326 tokens against 7,556,093 in
SQL but leaves this shortcut intact. Try grouping disjoint sequences of Git
revisions and require a nonempty rollback in each branch. Keep the last
independent update outside the rollback. Treat this experiment as an alternative
use of the same repositories. Do not add the two supply estimates.

In CSS a rule favoring the earlier layer with normalized candidate values solves
514/958 training pairs and 36/550 Bulma pairs. This reflects a shift in the
fraction of important declarations. Stratify by priority in future comparisons.

## 2027-01-02 08:17 UTC · Pilot results

**Test longer rollback histories and a small CSS slice. Use games as the
scale and tracking control.** We materialized 34,738 distinct training
origins, 9,378,228 tokens in the trace view and 284 development pairs.
The data establish reproducibility and several failure modes. The intervention
structure remains narrow. There is no evidence yet of model improvement.

[Source survey](survey.md) · [Rebuild and data dictionary](reproduce.md) ·
[Generator and export revision](https://github.com/marin-community/marin-logbooks/tree/5b4dfa3b3732c8107e58ffe853fa214e8907f5f9/logbooks/245-natural-state) ·
[Diagnostic scorer](https://github.com/marin-community/marin-logbooks/commit/1741a8183cbf5dcec00d0e14b96c7ee10da29e1d)

### Supply

Figures count cl100k_base tokens for a single view per origin, before packing.
Use Snowball's own tokenizer for a future compute comparison. The same IDs
appear in each column. A is a filtered source projection, B adds a verified
observation, C supplies an intervention trace and D recasts C as a request.

| Source | Origins | A | B | C | D |
|---|---:|---:|---:|---:|---:|
| Bootstrap | 958 | 38,848 | 47,322 | 165,512 | 153,776 |
| Git histories | 15,050 | 1,090,748 | 2,257,843 | 4,459,282 | 2,579,966 |
| Lichess | 18,730 | 2,744,752 | 3,585,307 | 4,753,434 | 4,165,931 |
| Total | 34,738 | 3,874,348 | 5,890,472 | 9,378,228 | 6,899,673 |

These are unique inputs. They share templates, source projects and opening
sequences. A and B omit the manufactured decisions. Only C and D match on
exact intervening events. Use D sparingly because writing is repetitive.
The two SQL projections parse back into the same arithmetic. CSS D retains
literal rules. Game D describes the same two moves. Neither has had an
independent human fluency or semantic agreement study.

### What the browser verified

[Browser code](https://github.com/marin-community/marin-logbooks/commit/486bb68a771c3f6af29321de385dd8c50ca58705)
uses [CSSOM resolved values](https://www.w3.org/TR/cssom-1/#resolved-values).
A resolved string can reflect layout. It cannot establish the winning source
declaration. We make no winner claims. We replayed each case twice in each
engine and required agreement, including the disabled-base control.

| Library | Files scanned | Distinct tag/class sets | No literal | Default match | Engine mismatch | Failed intervention | Accepted |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bootstrap | 153 | 1,575 | 402 | 173 | 21 | 21 | 958 |
| Bulma, held out | 377 | 1,181 | 520 | 94 | 4 | 13 | 550 |

Bootstrap supplied 94 accepted document paths, 374 distinct declaration
sequences and 673 distinct answer pairs. Bulma supplied 118 paths, 98
sequences and 354 answer pairs. Only 86 Bootstrap targets had multiple
retained natural declarations. Most authority conflicts come from added
layers. A second Bootstrap run reproduced the decompressed records byte
for byte. A rejected dropdown button had 9px padding in both engines, yet
the unstyled controls differed at 6px and 4px. Our agreement gate therefore
discards some usable interventions.

In a Bootstrap `py-5 text-center` example, the original important padding
resolved to 48px. A preview hid it under 12px. During preview a new sheet
set 31px and changed an inherited gap from 6px to 14px. The child used three
times that gap. Removing the preview produced **48px and 42px** with the
later important layer and **31px and 42px** with the earlier one, as expected
from the [reversed important layer order](https://www.w3.org/TR/css-cascade-5/#layer-order).
The old child value was 18px. Copying the initial pair fails both.

We also ran the complete upstream CSS on each isolated tag, with transitions
and animation disabled. For Bootstrap, 1,123 sets changed under class removal,
120 across viewports and 118 had a removal effect at only one width. Bulma
yielded 745, 93 and 78. We excluded 174 and seven engine mismatches. A
`d-grid d-md-block gap-2` div changed from block to grid when `d-md-block`
was removed at 1,024px. At 375px it stayed grid. The 196 conditional cases
reduce to 63 and 34 distinct lists of effects respectively. They overlap the
source pool. They require the stylesheet, so we excluded them from text supply.
Original ancestors and sibling context remain missing in both experiments.

### Git and SQLite

The first pass retained 3,660 Cargo, 10,361 Django and 6,888 TypeScript
commits with at least two mixed addition/deletion rows after exact filtering.
Ignoring row order reduced 20,909 to 20,816. The last-checkpoint shortcut
above made this a poor candidate for scaling.

[Longer histories](https://github.com/marin-community/marin-logbooks/commit/2ce518138d9557f15bf32794e0c270034f111c9b)
passed a 15-pair smoke per project. Traverse first-parent history oldest
first. Take up to three nonzero line changes per commit, in seeded order
within the commit. Group consecutive eligible changes, choose two distinct
rollback points and apply an independent final change. Drop coupled final
paths, equal totals and histories with fewer than three paths. The ledgers
measure line deltas from zero. The transaction and checkpoint decisions are
synthetic. They say nothing about a developer's intention.

| Project | Commits | Eligible | Candidate groups | Accepted | Same path revisited |
|---|---:|---:|---:|---:|---:|
| Cargo | 7,737 | 6,175 | 2,210 | 2,067 | 183 |
| Django | 34,267 | 26,730 | 8,765 | 7,938 | 1,148 |
| TypeScript | 14,904 | 12,647 | 5,236 | 5,045 | 293 |
| Flask, held out | 2,283 | 1,531 | 244 | 162 | 140 |

All selected training groups have distinct path sequences within project
and use 41,989 non-overlapping commits. Both branches roll back 1–5 events
and retain the last independent edit. Only 1,703/30,100 branches have a
path on both sides of the cut. Rollback often removes an entire new binding.
Numbers alone also repeat. Django gives 3,838 distinct unordered pairs of
totals from 7,938 histories. Require the complete per-file result.

A Cargo history starts with −2 on the command file, +9 on Makefile, then
+56 and +1 elsewhere. Restore just before +56 and apply +3 on .gitmodules
to get **10**. Restore before +9 instead to get **1**. SQLite, independent
prefix sums and parsed requests agreed on all accepted cases. Undoing one
row succeeds on 8,217/30,100 branches (27.3%) and zero pairs. Applying every
row solves none. The latter is a consequence of selection. Mix in ordinary
B traces to avoid teaching unconditional rollback.

### Legal moves and natural tests

Of the first 25,000 standard January 2013 Lichess games, 1,915 were short
or outside the notation filter, 3,607 lacked the sampled history length and
521 failed the move choice filter. We retained 18,730 training and 227 longer
diagnostic histories. The 13,955 training opening groups hash the first eight
plies. Every accepted branch replayed from scratch in python-chess and the
trial move could be popped cleanly. For example, after 16.Qe3 in one game,
rejecting the alternative c5 keeps Qxe3+ and removes the white queen.
Accepting c5 leaves the queen on e3. Only the piece-placement field is scored.
The main-line versus analysis choice is generated. A rule that parses the
decision word and executes the chosen move can solve it. Games test long
binding retrieval much better than authority.

[Static screening](screen.py) found 8,255 test functions in 678 Marin files,
2,624 top-level context managers, 529 with an assertion inside, 74 with an
assertion inside and another afterward, and 56 with some name overlap.
These are candidates only. No repository tests ran as source programs.
In 318 CC0 Git ignore files there were 269 negations, 194 literal candidates
and 10 failed selective flips. Keep one per file. Git replayed 28 distinct
cases. CakePHP keeps `tmp/cache/models/empty` while ignoring its backup.
Deleting the exception hides both files.

### How hard are the labels?

All retained pairs differ by construction. For CSS the initial-copy, first
state, ignore and nearest preview baselines got 0/1,916 exact outcomes.
The most recent edit with the gap computed got 956, applying everything
with normalized candidates got 958 and 75% of fields. In the first SQL
pass copying initial balances or treating debits as assignments got zero.
Applying every debit got 18,202/41,818. For games replaying either the first
or last proposal got exactly half. Copying the earlier board got zero full
boards but 19,776/299,680 ranks. Several baselines coincide. These figures
separate state selection from value computation using interpreter-assisted
candidate values. A constant choice necessarily misses every pair.

The development suite reserves whole projects, a separate Git rule family,
different SQL wording, long play (61–96 prior plies versus 16–56) and
10–12 savepoints versus 4–6. The earlier SQL slice uses 7–9 versus 3–5.
Choose both prompt and prose views for transfer. Input hashes, primary
prompts and source groups passed cross-split checks. Do not treat this as
a clean model benchmark. Public corpora may already include the inputs.

| Slice | Shortcut | Exact outcomes | Both correct |
|---|---|---:|---:|
| CSS | Earlier layer always wins, oracle values | 18/128 | 9/64 |
| Earlier SQL | Detect last mark, otherwise undo one | 54/128 | 15/64 |
| Long SQL | Undo one | 17/128 | 0/64 |
| Games | Copy earlier board | 0/128 | 0/64 |
| Git ignore | Read literal exception and assume backup ignored | 48/56 | 24/28 |

Keep Git ignore as an easy transfer control. Correct answers on the other
slices can still come from a small domain parser. A stronger test would hold
scope depth fixed while varying relevant distance and add quoted, canceled
and authorized alternatives to the same multi-step history. This pilot does
not establish transfer to quoted natural-language instructions.

