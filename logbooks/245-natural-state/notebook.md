---
title: "Natural data for selective updates"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/245"
related_issues: ["https://github.com/marin-community/marin-logbooks/issues/233"]
research_branch: "research/245-natural-state"
marin_base_revision: "47ac52b2d6b57bc1963136a14646fce28cbd3514"
archive_template_revision: "2f38b335b7c38638b3619e5cf63c24f3124be2e2"
status: complete
---

# Natural data for selective updates

The follow-up found lower answer loss for Snowball and similar paired matching to Qwen. The non-game candidate pool reached 24.05M tokens.
[Including all Stack license labels](#yield-across-license-labels) raised
the 64-shard source-markup yield from 138 to 16,697 selected texts
(2.69M tokens). Of these, 15,044 use a generated priority conflict.
Keep this run separate from the non-game total pending overlap checks.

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


### Cost and content

The following local timings include candidate rejection, serialization
and tokenization in each generator. Exclude source download, Git traversal,
the separate full-sheet check, export and object storage. Count the two
branches for label density and one exported view per origin for throughput.
At an illustrative $0.05 per core-hour, charge two cores throughout the
browser run and one otherwise. These estimates are CPU floors.

| Pilot | Wall seconds | Export C tokens/s | Final answer share | Value share | $/M C tokens | $/M value tokens |
|---|---:|---:|---:|---:|---:|---:|
| Bootstrap | 27.2 | 6,081 | 3.7% | 2.0% | 0.0046 | 0.23 |
| Longer Git | 21.2 | 210,801 | 14.1% | 1.7% | 0.000066 | 0.0038 |
| Games | 76.6 | 62,067 | 16.2% | 16.2% | 0.00022 | 0.0014 |

The value numerator counts only CSS strings, signed SQL numbers including
the total, or the FEN placement. It excludes copied SQL paths. FEN also
contains unchanged ranks. This density proxy does not measure
information gain. The full-sheet runs took another 74.6 and 61.7 seconds.
Storage, licensing review, near-duplicate filtering and repository traversal
can dominate the small CPU estimates.

The pilot archive contains 52 checksummed files plus the manifest, 41,653,194
bytes compressed. SHA-256 is
`6919a099239ef8181fad7566c029367b56b0e74dea417be1b92bf70bd7c6fde8`.
The stored object digest matched locally. Access follows Marin bucket permissions.
Public reproduction uses the pinned inputs instead of the object.

## 2027-01-02 08:26 UTC · Check the next order of magnitude

The initial trace supply was too small to support a claim about a useful
dose. [Scale run](https://github.com/marin-community/marin-logbooks/commit/37261e10dd066b6a6d72518150417197e8157a88)
expanded C on additional months and projects. [Release filtering](https://github.com/marin-community/marin-logbooks/commit/4692e92c943cb6eefb7a62827657d3790f02378c)
keeps one outcome per origin, rejects repeated prompts and preserves the
same held-out opening buckets. The extra traces are a supply test. Only
the pilot has all four matched exports.


| Added source | Examined | Exported | C tokens |
|---|---:|---:|---:|
| NumPy | 20,747 commits | 4,540 | 1,309,897 |
| Rails | 48,035 | 10,292 | 3,152,238 |
| pandas | 35,356 | 10,437 | 3,096,957 |
| Go | 65,760 | 17,272 | 5,009,556 |
| Spark | 46,990 | 14,066 | 5,157,684 |
| Lichess, Feb–May 2013 | 498,961 games | 380,962 | 96,743,755 |

**Combined supply is 123,848,315 tokens on 472,307 distinct trace inputs.**
There are 101,497,189 game tokens (82.0%), 22,185,614 transaction tokens
(17.9%) and 165,512 CSS tokens (0.13%). Treat this as a pool. Sampling
proportionally would mostly test board reconstruction. There are 399,692 games,
71,657 Git histories and 958 fragments. Full-sheet probes are separate.

Expansion games cover 174,406 opening groups. The largest ten contain
9,747 games. Exclude 4,415 held-out games, eight repeated prefixes within
shards and ten additional overlaps. No illegal sampled lines reached export.
The five projects contribute 56,607 groups from 216,888 commits. One pair
of pandas inputs shared a path sequence. In 3,433 selected traces (6.1%),
a prior path actually spans the rollback. Some withdrawn changes cancel.
Applying everything now solves one outcome in each of NumPy and Rails.
The expansion tar has 25 checksummed members plus the manifest, 142,837,760
bytes. SHA-256 is `757d98d928c9e9a79ec8b7c2f6a0750f737ae976030bcbf9dfe8c56779543e76`.
The remote digest matched. No model was scored.

### Scale decision

The five Git traversals plus paired generation took about 539 summed process
seconds and yielded **81.7 exported tokens per examined commit**. Game
generation took 1,452 worker seconds and yielded 194 per examined game.
At $0.05 per core-hour, those are $0.00042 and $0.00021 per million trace
tokens. Counting only 295,890 numerical Git tokens and 15,732,008 FEN tokens
gives $0.025 and $0.0013 per million value tokens respectively. These
exclude clone, final filtering, publication, storage and human work. Git
fetch and indexing took minutes even for single projects. Do not use the
CPU floor to budget the whole operation.

For the next supply audit target **50% transaction traces, 48% games, 2%
styles** by useful document tokens. At one billion, the observed rates need
6.1M first-parent commits, 2.48M games and about 116,000 unique style
fragments before further quality cuts. Triple those quantities for 3B.
Underwrite twice the inputs if half fail near-duplicate and rights checks.
If responsive coverage stalls, reduce the style share and keep its
diagnostic intact. Never fill the quota by repeating the same sheets.

For Git, discover active projects via [GH Archive](https://www.gharchive.org/),
then sample by language, size and license. Deduplicate forks by commit ancestry
and path sequences before generating. Mirror each licensed repository once.
For CSS mine component docs with co-versioned stylesheets and group by
framework, shared rules and copied examples. The target is equivalent to
121 Bootstrap-sized pools, or about 310 if we keep one example per unique
declaration sequence. Validate this on 100 additional projects before
assuming the yield. Fan out independent archives on CPU, keep browser
workers isolated, and reduce global hashes in-region. Local jobs sufficed
here. Use Iris and Zephyr only after sizing that next batch.

The [Lichess database](https://database.lichess.org/) has ample games for
tens of billions of trace tokens. The limiting evidence is diversity of
operations. For 10B at this mix, roughly 61M examined commits and
1.16M fragments would have to survive the same supply assumptions.
We have no demonstrated source of that many distinct authority conflicts.
At the pilot densities, a billion trace tokens in this mix contains only
about 87M value tokens, mostly FEN. A billion **value** tokens would take
about 11.5B trace tokens. Even value counts overstate information when a
piece or a path stays unchanged.

### Future matched-compute decision

Start with a separate dose experiment at 10M and 100M intervention tokens
inside a fixed ordinary continuation budget. Only C reached 100M here.
Regenerate the other views at comparable scale before that comparison.
Hold the initial checkpoint, total tokens, optimizer, packing, context-length
histogram, and seeds fixed. Use common source IDs and order. Fill shorter
views with ordinary data from a frozen stream. Also compare equal source-token
budgets with independently sampled inputs to check sensitivity to filler.
Separate games from a transaction-heavy arm and run CSS as a small fixed
addition. Cap examples per project, opening and rule sequence.

1. Compare ordinary continuation against A, B, C and C with 10% of its
   intervention budget replaced by D. Include a shuffled checkpoint control
   with the same token distribution, keeping wrong labels out of production.
2. First measure teacher-forced loss on changed values, restored bindings and
   surviving edits separately. Match tokenization and mask copied paths,
   delimiters and prompt scaffolding in the analysis. Compare the margin
   between the correct and swapped answer for each branch.
3. Check exact artifact success on **both** branches, stratified by depth,
   distance and authority. Compare SQL with prose on the same examples.
   Cluster uncertainty by source, use at least three paired seeds and
   report source-specific outcomes. Two libraries cannot establish
   framework-level generalization.
4. Advance toward 1B only if C beats B by at least five percentage points
   on joint success with a positive paired lower 95% bound on new sources,
   improves both acceptance and preservation, and loses at most two points
   on ordinary controls. Confirm on independent multi-turn work through
   the owners of [#233](https://github.com/marin-community/marin-logbooks/issues/233).
   Keep their confirmation set closed throughout development.

A gain only in full-document loss, game notation, seen templates or one side
of a pair would fail this test. Similar performance from the shuffled control
would weaken the state-tracking interpretation. These are proposed decision
rules. Their effects remain unmeasured. Keep the scripts in the logbook until transfer
and rights checks justify maintaining a production pipeline. No Marin
contribution PR or training run was made.

## 2027-01-02 08:51–09:08 UTC · Mine the repositories

The follow-up asked whether the stitched code supply could replace synthetic
updates. It also authorized a separate loss and behavioral comparison. We
kept the previous 284 diagnostic pairs frozen, trained nothing and used none
of the private confirmation data from [#233](https://github.com/marin-community/marin-logbooks/issues/233).

### Snapshots and histories answer different questions

The [Marin Stack v3 reader](https://github.com/marin-community/marin/blob/47ac52b2d6b57bc1963136a14646fce28cbd3514/lib/marin/src/marin/datakit/download/stack_v3.py)
stitches sorted repository files into one document. Raw rows preserve
per-file licenses, paths and content IDs at one commit. Temporal claims need
other evidence. [The earlier census](https://github.com/marin-community/marin-logbooks/blob/977894154e322c9453d5dd23e560818ae0e79db4/logbooks/161-crossrepo-longctx/notebook.md)
measured 3.07% of files as permissive.

[Extraction revision](https://github.com/marin-community/marin-logbooks/commit/99164843c8ad72af9de11c9ab6d2f5982f25921d)
ran `inherit.py` in region on four Iris CPUs (task `state245-py8a`, 107 s,
eight equally spaced raw shards, Stack v3 train `bb2fa95033c00931906761bed7bc37b525155db6`).
Of 169,120 rows, 141,016 candidate Python paths yielded 3,908 permissive
files and 3,777 passing the SPDX allowlist. The extractor skipped large files,
minified lines, 65 parse failures, decorators and complex inheritance.
Twenty-five apparent override edges yielded **22 distinct pairs from 11
productive repositories**. Three cross files and 16 override two methods.
We used inert labels on fresh Python classes. CPython validates lookup on
that projection. A static name match can miss a rebinding, so the original
program behavior remains unverified. No repository code ran. No rows from
this sample entered either release. A linear extrapolation to 8,196 shards
is only about 23k pairs before global deduplication, with high uncertainty.
Stop this particular scan. These numbers say little about other languages.

[Git extraction](https://github.com/marin-community/marin-logbooks/commit/faf8fd9c7fe07a0a9231309dc061aee4054340dd)
read first-parent object changes on ten pinned bare GitHub repositories.
Require a path to return exactly to its prior blob or absence while a sibling
from the same edit keeps its changed blob untouched. Keep one pair per
closing commit and restrict the original change to 100 retained paths.
Among 320,691 commits we found 5,130 candidates. An initial
[tree check](https://github.com/marin-community/marin-logbooks/commit/7cd99553d1579e089a78af1503ed4b19561bdfd1)
caught Go replacing a file with a directory at `.github/ISSUE_TEMPLATE`.
[Rechecking all 41,040 lookups](https://github.com/marin-community/marin-logbooks/commit/274552545f4d5e8582705b5ad7ec7726408f534a)
removed one Go and one Rails candidate. The 1,286 Flask and .NET runtime
pairs stayed reserved. All eight lookups for every selected history passed.
The record supports content equality. It cannot establish author intent,
renames or a deliberate revert. The gap is stated as a count, so it tests
no long-context retrieval. Of 3,842 usable training candidates, only 1,439
have four present file versions. Prefer those to frequent add/delete cases.
The second path is restored in 71% of selected traces, so balance path order
before training. A rule following the named path can solve this projection.

### Catalog results

[Successive Django catalogs](https://github.com/marin-community/marin-logbooks/commit/e56702f2f71ec42dc41203bcce93f87ae41fe497)
gave 15,690 changed strings in 15,062 binary catalog edits, with 191 non-UTF-8
edits skipped. Pair changes in the same revision, remove repeated transitions
and require four distinct values. This produced 7,054 pairs on 1,331 source
keys across 331 commits in 44.9 seconds. The old and new translations are
observed. Loading them as competing layers and retracting one entry is a
generated intervention. Python gettext on rebuilt catalogs agrees with the
explicit key-wise fallback in every exported branch.
[Holdouts](https://github.com/marin-community/marin-logbooks/commit/44d109ef7f3eb88f724e4aecec0bc1629abff4a3)
removed 943 examples for locale families and another 2,409 for shared keys.
Only this filtered subset counts toward supply.

[CLDR extraction](https://github.com/marin-community/marin-logbooks/commit/066d787af5e46b22fe12cb6bbfbc7d6b5fcc87f2)
compared [Unicode CLDR](https://github.com/unicode-org/cldr) releases
45, 46 and 47. Keep explicit direct child/parent values at identical XML
paths, observe overrides, and use the explicit `↑↑↑` marker for inheritance.
See [UTS 35](https://www.unicode.org/reports/tr35/#Locale_Inheritance).
Exclude the same five language families. Rebuild a two-map gettext projection
and verify both fields independently. Skip aliases and draft or alternate
values. These traces cover direct keys and omit broader LDML behavior.

Among the selected pairs, **16** show the actual move to inheritance while
a sibling override survives. In Canadian French, the Marathi label moved
from `marathe` to inherited `marathi`. The teaspoon pattern stayed
`{0} c. à t.` despite the French parent's `{0} c. à c.`. Seven other
pairs show an observed parent change shadowed by a retained override.
For those seven and 2,686 stable conflicts the withdrawal is simulated.
Thirty-five locales contributed, four supplying 69% of the data. For
large-scale use, cap concentration and seek more actual transitions.

### How much survives

One text per selected pair, cl100k_base. The target includes JSON structure.
These candidate records reuse repositories, commits and catalog keys.
The pair count is neither independent histories nor a token-equivalent
measure of instruction learning.

| Candidate | Selected | Trace tokens | Answer tokens |
|---|---:|---:|---:|
| Git | 3,842 | 412,338 | 47,196 |
| Django messages | 3,702 | 746,693 | 132,462 |
| CLDR | 2,709 | 543,265 | 56,250 |
| Total | 10,253 | 1,702,296 | 235,908 |

The original non-game inventory was 22,351,126 tokens. The combined nominal
inventory reaches **24,053,422** (+7.6%) before cross-pipeline source
deduplication. The new 3,614,720-byte archive SHA-256 is
`88761ec08ddf0353bc2d30483e4cf114a5381bb8622c701cbb847f3f28d03349`.
The remote MD5 matched. Use [the reconstruction commands](reproduce.md#rebuild-the-non-game-extension).
Keep raw sidecars out of tokenization. Training on both branches, inflating
context or duplicating templates would overstate the available supply.

## 2027-01-02 09:11 UTC · Can two active-2B models use the updates?

**Lower answer loss did not establish better state tracking.** On the
frozen suite Snowball used 0.340 bits per answer byte and Qwen used 0.504.
Both were near 58% at matching the two answers to the two prompts.
Unassisted paired generation hit the floor.

### Protocol and results

Compare [Snowball v0.25](https://huggingface.co/open-athena/Marin-Snowball-67B-A2B-v0.25/tree/e7237d90a6f4c572c3f7d2defaa618f1ff8e94f2)
with [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc).
Both have roughly two billion active parameters. One is a 67B mixture
of experts and one is dense. Tokenizers, total parameters, architectures,
training exposures, alignment and prompt templates differ. These are
post-trained checkpoints. Pretraining contamination is unknown.

[Initial scoring revision](https://github.com/marin-community/marin-logbooks/commit/a8c311a12fbe7ece37c662371dc54fabd0609f0f)
ran on Iris `state245-snow` (two H100s) and `state245-qwen` (one H100)
with the Marin vLLM fork, compilation and graphs enabled, native chat
templates, thinking disabled, Transformers 5.12.1 client. The
[commands](reproduce.md#recompute-evaluation) use 30-minute endpoints.
Each model saw 952 different prompts in 476 pairs. The frozen set contains
284 pairs. Before scoring, we added 64 runtime pairs, ranked by hashed
closing commit after requiring four distinct nonempty versions. The later
regional diagnostic covers 128 pairs, chosen without repeated message
keys from 1,059 eligible pairs. These follow-ups are exploratory.

For each prompt, teacher-force its answer and the other branch's answer
as compact JSON without exposing alternatives. BPB divides summed answer
negative log likelihood by ln(2) and total serialized UTF-8 bytes, omitting
the stop token. Changed BPB counts losses on tokens intersecting differing
JSON leaves divided by the bytes of those leaves. Unequal array lengths
count the entire array. Quotes, neighboring punctuation and byte splits
make this approximate. A scalar FEN difference counts the whole string.

For matching, compare the sum of the two correct sequence log probabilities
with the swapped sum, including each turn terminator. Each answer appears
once in both assignments. This cancels a fixed preference for an answer.
Chance under random assignment is 50%. A stricter test requires the model
to prefer the correct full artifact independently on each branch. Ties
fail. Direct exact match parses the entire greedy output as JSON and
compares canonical values. Allow the longer candidate length plus 96 tokens
under that model's tokenizer. No retries or extraction from markdown.

Each cell gives **Snowball / Qwen**. Match, both preferred and both generated
count pairs. No rows in the two follow-up sections came from #233.

| Family | Pairs | BPB | Changed BPB | Match | Both preferred | Both generated |
|---|---:|---:|---:|---:|---:|---:|
| Games | 64 | 2.062 / 2.624 | 2.062 / 2.624 | 37 / 37 | 2 / 1 | 0 / 0 |
| CSS | 64 | 0.754 / 1.070 | 0.917 / 1.032 | 24 / 38 | 0 / 4 | 0 / 0 |
| Single commit SQL | 64 | 0.112 / 0.245 | 0.694 / 1.293 | 40 / 33 | 4 / 0 | 0 / 0 |
| Longer SQL | 64 | 0.207 / 0.340 | 0.205 / 0.341 | 40 / 38 | 7 / 2 | 0 / 0 |
| Git ignore | 28 | 0.394 / 0.185 | 0.394 / 0.185 | 22 / 19 | 6 / 4 | 0 / 0 |
| **Frozen** | **284** | **0.340 / 0.504** | **0.559 / 0.768** | **163 / 165** | **19 / 11** | **0 / 0** |
| Runtime restoration | 64 | 0.802 / 0.329 | 0.912 / 0.374 | 50 / 49 | 18 / 5 | 0 / 0 |
| Locale priority | 64 | 0.089 / 0.164 | 0.098 / 0.224 | 46 / 39 | 12 / 2 | 5 / 0 |
| Locale withdrawal | 64 | 0.122 / 0.181 | 0.128 / 0.189 | 28 / 27 | 2 / 4 | 0 / 0 |

The frozen matching difference is −0.7 percentage points with a 95%
paired bootstrap interval of −8.8 to +7.4 points (10,000 draws, seed 245,
[analysis](https://github.com/marin-community/marin-logbooks/commit/7cd99553d1579e089a78af1503ed4b19561bdfd1)).
The independent double preference difference is +2.8 points (−0.7 to
+6.3). These intervals describe this panel only. Pairs cluster within
documents, repositories and templates. No corrections for family searches.
CSS even reverses the apparent ranking between BPB and matching.

### Controls and failure inspection

* Frozen direct exact scores were 13/568 and 20/568 individual answers.
  Valid JSON counts were 447 and 372. Truncations were 56 and 76. Both
  models sometimes copied an intermediate chess position into an object
  instead of returning the final FEN string. For runtime, Snowball gave
  zero parseable arrays, sometimes just `nothink`, while Qwen gave 128.
  [Supplying the opening JSON character](https://github.com/marin-community/marin-logbooks/commit/bf13f9e9b5250564e6e141841b5a478c3def5acf)
  yielded just 1/284 versus 0/284 frozen pairs, the sole success in ignore.
  It changed runtime hits from zero to 13 for Snowball and 14 to zero for Qwen, out of 128
  per model. Treat direct generation as highly format-sensitive.
* One Serbian string decomposed an accent. The initial regional Qwen
  round-trip check stopped before scoring. Discard the first Snowball
  pass and repeat both under NFC normalization. Regional JSON parsed in
  245/256 and 254/256 cases. In a Mexican Spanish case both models
  returned both regional strings after withdrawing only the password-reset
  entry. Its translation should have changed to the Spanish fallback.
  Priority and scope sets use different keys, so their difference remains
  a hypothesis for a matched follow-up.
* [Order control](https://github.com/marin-community/marin-logbooks/commit/3ad52ac22a7b01715014e68932bb4ce03925b0f4)
  presented both outputs to each model twice, swapping A and B. Among
  1,136 frozen presentations, Snowball gave the first letter greater
  likelihood 1,077 times and Qwen seven times. There were 17 and 21 ties.
  After averaging correct-letter margins over orders, only 274 and 273
  of 568 prompts cleared zero. Requiring both branches right under both
  orders yielded zero pairs across all 476. Avoid single-order letter
  choices as a primary measure. No additional training examples came
  from these results.

The 1,787,807-byte evaluation archive includes diagnostic inputs, per-row
losses, greedy replies and order controls. SHA-256 is
`2a8be4c063eb8e647065bce319f5210f9312357c516f6e41c042279ba6a4f2a1`.
The remote MD5 matched. Never train on this archive.

### Decision after evaluation

Keep the paired assignment score alongside changed-field loss and require
an improvement on both before claiming transfer. Add a representation with
machine-scored fields and balanced ordering before using greedy exact match
as a gate. Prioritize real priority changes and conditional retractions.
Sample both orderings and vary the withdrawn key while holding the content
fixed. Preserve the earlier proposed raw, observed, perturbed, prose and
shuffled comparisons. Stratify by source and keep games separate.

At current nominal non-game supply, 1B requires about 42 times more
and 3B about 125 times more. The eight-shard Python result and the small
number of observed CLDR drops make brute-force duplication unattractive.
For the next CPU pilot, preselect repositories by explicit override sites,
localized resource trees and recurring release activity, then sample
their histories. Measure unique interventions and effective keys per project
on previously unseen projects before revising supply estimates. Defer a
billion-token production commitment. This evaluation establishes no
training effect.

## 2027-01-02 17:35–17:48 UTC · Mine HTML and CSS together

**Question.** Can the repository-preserving code corpus support CSS traces
on real markup? Start with the same eight raw shards as the Python pilot.
The [data catalog](https://github.com/marin-community/marin/blob/47ac52b2d6b57bc1963136a14646fce28cbd3514/experiments/datakit/hero_data_paths.json)
includes Stack v3. Use its raw repository rows for paths, commit IDs and
per-file license metadata. Avoid joining unrelated pages and sheets across
snapshots. See [commands and split rules](reproduce.md#mine-css-and-html-from-the-stitched-code-source).

[HTML census](https://github.com/marin-community/marin-logbooks/commit/30b0f8ba3210fd713475d74650f2d2450274c76f)
on 169,120 snapshots found 32,025 with CSS, 4,064 with HTML and 2,260
with both. After removing ambiguous paths, ignoring large files and parsing
35,855 pages, 11,634 had a stylesheet link and 2,818 resolved a simple
relative path within the snapshot. We ignored external links, root-relative
URLs, pages with an explicit base for local link resolution, media-qualified
links and dynamic imports. Only 541 pages and 504 of 134,314 CSS paths
passed size, vendor and license checks. Keep explicit permissive classifications
with nonempty allowlisted SPDX labels on every file used. Only 17 pages
with an eligible node retained a linked sheet. An embedded sheet contributed
to 38. Six used both. After deduplication, 45 projections survived.

[Components](https://github.com/marin-community/marin-logbooks/commit/db75ea10be2a8bd70e9c486d9b855162be68a7d8)
added 21 Vue and 35 Svelte inputs on these shards. A separate control used
437 CSS files, each with up to 80 generated div probes based on selectors.
For components we read literal attributes and style blocks without building
the app. A scoped-style compiler could change the outcome. Full document
behavior is unknown. The CPU jobs `state245-web8a` and `state245-components8`
completed on attempts 2 and 1 respectively. The successful scans took 174 and
77 seconds excluding startup. We counted only the final attempts.

[Browser procedure](https://github.com/marin-community/marin-logbooks/commit/ab0813c0502dacd4ff414e0d30f611608895046f).
Rebuild only tag, class and ID attributes. Compare an isolated node under
all captured styles against a projection of simple matching selectors and
selected literal longhands. Require a non-default initial value, a visible
change on deletion, agreement on that deletion with the larger stylesheet,
a second property preserved and exact restoration. Swap the selected property
for the other branch. Re-run twice per engine and require matching records
from Chromium 143 and Firefox 144 in the existing offline container.
The observations are resolved style strings from `getComputedStyle`.
Deleting a declaration and testing the effect avoids guessing a winner by
specificity. Shorthand expansion and incomplete stylesheets still limit fidelity.

[Shortcut audit](https://github.com/marin-community/marin-logbooks/commit/66a0950cb1e819643e144fe8394eeaed5edbcc4e).
Of 494 markup training candidates, a rule resetting just the removed field
to its unstyled browser value solved 461 pairs. Only 22 had a different
competing declaration and revealed a non-default value. In one case,
removing left padding exposed 15px instead of 20px while top padding
stayed 20px. Removing top padding instead exposed zero and kept left
padding. None of the 22 had an earlier rule beating a later competitor.
The analogous CSS-only counts were 1,435 shortcut successes and 13
non-default conflicts out of 1,551 pairs. Hold out eight markup pairs and
87 CSS-only pairs.

[Counterfactual](https://github.com/marin-community/marin-logbooks/commit/2cb561ed090c9e528143fb9cbee7e76fb7ec8455).
Mark one live declaration important. Apply a two-property inline preview.
Append a competing rule with the original selector, then remove only the
first inline property. A single priority marker determines whether the old
or new value surfaces. The sibling stays changed in both branches. Use
alternate values present in the same captured sheet collection. Check both
branches in both engines. The priority edits are generated. A browser
startup segfault before any input led to a clean retry. The pilot yielded
109 markup pairs on seven candidate repositories. One accounted for 83.
The CSS-only arm yielded 737 candidate pairs from 75 repositories. Neither
count adds independent documents to the underlying withdrawal pass.


## 2027-01-02 17:48 UTC · Independent CSS scale check

The pilot concentrated markup pairs in very few repositories. Test another
64 shards, disjoint from the eight pilot shards. [Scan](https://github.com/marin-community/marin-logbooks/commit/5464ddcb6a31e0204018a8f8be11db38b1e2c3db)
`state245-web64` used eight batch workers with four CPUs each in the
source region. All completed in 78–104 seconds each, about 0.78 allocated
CPU hours in total. Of 1,350,137 snapshots, 256,215 had CSS. Among 587,285
CSS paths only 4,629 passed the filters. Among 8,487 eligible markup files,
2,631 contained stylesheet links, 479 resolved at least one and 449 had
an eligible linked sheet and usable tag. Count each file once per criterion.
The file types and sampling weights matter. One unusually large repository
can dominate a shard.

Within-shard deduplication left 5,002 projections. Exact global deduplication
of node lists and sheet bodies left 5,001 from 1,681 repositories. Of the
1,183 markup inputs from 253 repositories, 120 involved linked stylesheets,
359 embedded styles, 641 Vue, 51 Svelte and 12 Astro. Only 51 of the 120
linked inputs accounted for every stylesheet link. This check cannot
verify CSS imports, absolute paths or any page runtime. The remaining 3,818
inputs use generated selector probes. Together, both sources contributed
61,399 nodes. Up to 400 static tag/ID/class combinations per source and
80 probes per sheet in the control were tested.

[Replay](https://github.com/marin-community/marin-logbooks/commit/327e768cedbda502d6ba07be918e793ceed0e74a)
used four local workers on 36 blocks. The only automatic retry covers a
browser process crash during startup, before it sees the data.
[Filtering](https://github.com/marin-community/marin-logbooks/commit/9032b322b13b877817cb18aa58e55164a4192d88)
keeps one record per projected context, preferring reserved examples.
Reserve by repository ID hash before replay. Exclude candidate inputs
sharing source content IDs with retained reserve inputs or pilot files.
Keep only records accounting for every stylesheet link. Prefer a removal
revealing a non-default competing value. Otherwise require an independently
replayed priority flip. Suppress identical property, initial and answer tuples
and cap each repository at 32 selected rows. This is conservative about
duplicates yet cannot guarantee independent designs or remove all forks.

One observed linked element started gold at 55px. A generated inline preview
made it white at 18px. A later rule requested midnight blue. Withdrawing
only the inline color left 18px in both branches. Without the later priority
marker, gold returned. Adding the marker changed the result to midnight blue.
The natural values anchor this example. The authority conflict was constructed.

### What survived

All 36 blocks completed. One automatic retry occurred on browser startup.
Deduplication across markup and selector probes leaves 12,174 pairs,
including 1,583 reserved pairs (241 markup and 1,342 selector). The
markup-only interim total of 1,241 includes three contexts superseded by
reserved controls in the final combined sort. Treat these as candidate
origins, with multiple views per origin.

| Candidate stage | Source markup | Generated element |
|---|---:|---:|
| Dual-engine removal pairs | 997 | 9,594 |
| Reset-to-default solves both | 935 | 8,928 |
| Competing declaration and non-default fallback | 31 | 70 |
| Of those, earlier rule beats later competitor | 1 | 3 |
| Matched priority pairs on the same origins | 320 | 4,512 |
| Final removal / priority selections | 12 / 126 | 65 / 3,290 |
| Selected text tokens | 21,876 | 554,560 |
| Selected immediate answer tokens | 1,773 | 43,358 |

The filtered result is **3,493 distinct texts, 576,436 tokens** across
982 inputs and 585 repositories. Of these, 138 examples have source markup
(46 Vue, 36 Svelte, 28 with embedded styles, 22 linked, six Astro).
The remaining 3,355 use stylesheet selectors to generate probes.
Across 3,416 priority interventions, 1,775 choose the normal-priority
branch and 1,641 the important branch. Applying the later rule regardless of
priority or ignoring it always fails one side of every such pair. The
marker itself can become a shortcut. A single template and repeated
importance rule limit effective diversity. The 77 selected plain removals
use naturally competing declarations but generated edits.
Only 7.8% of selected tokens describe the immediate JSON answers.
All selected texts were unique, joined to their source pairs, and had
no repository ID in the reserved set. Upstream model exposure is unknown.

The restricted outputs have matching remote MD5s. SHA-256 digests follow.

- `web-text.jsonl.gz` (395,748 bytes) — `f3351766dab5d24b810063cbe3d6cb960b52ae2e62bda8de7bb713130390b073`
- `web-pairs.jsonl.gz` (3,916,364 bytes) — `24b8eede166bde760525d352bf07884dad7980b78455495d02c998fd4a2ccc29`

**Decision.** Mine Stack as a source of real values and rules for controlled
interventions. Do not scale the simple removal recipe blindly. Defaults
solved 93% of the candidate removal pairs. A linear projection from
64 to 8,196 shards yields about 74M tokens including generated probes,
or 2.8M for source markup alone. These are sensitivity estimates.
Concentration, global caps, near copies, license review and leakage checks
can reduce usable supply. Keep this pilot out of the older inventory until
overlap with framework fragments has been measured. The CSS pass ran no
model scoring or training.

Next prioritize explicit CSS imports in JSX and TSX, as well as stylesheet
revisions in permissively licensed design systems. The 64 shards contained
523,679 TSX paths, but this count says nothing about import resolution or
rights. On a small fresh sample, compare statically linked literal class
names with their generated-element controls. Count non-default competing
values per repository, and reserve new components and conflict mechanisms.
Avoid running package builds or weakening rights checks to raise yield.

## 2027-01-02 18:36 UTC · How much raw HTML is there?

The term “raw” obscured two successive filters. Marin's raw directory
contains repository Parquet from Stack v3 **Train**, the already filtered
release. The small pilot counts refer to browser-verified interventions
sampled from that release. Here is the actual volume upstream, from the
pinned [full](https://huggingface.co/datasets/HuggingFaceCode/stack-v3-train/blob/bb2fa95033c00931906761bed7bc37b525155db6/stats/full/stats_by_language.json)
and [train](https://huggingface.co/datasets/HuggingFaceCode/stack-v3-train/blob/bb2fa95033c00931906761bed7bc37b525155db6/stats/train/stats_by_language.json)
tables. These are language labels, decimal storage units and publisher
token estimates. Repeated raw entries and repository overlap matter.

| Input | Files labeled HTML | HTML size | HTML tokens | Files labeled CSS | CSS size | CSS tokens |
|---|---:|---:|---:|---:|---:|---:|
| Stack v3 Full | 1,241,225,514 | 26.15 TB | 10.10T | 634,066,854 | 13.85 TB | 4.98T |
| Stack v3 Train | 39,424,767 | 977.57 GB | 318.40B | 87,891,225 | 700.13 GB | 235.19B |

[The release process](https://huggingface.co/datasets/HuggingFaceCode/stack-v3-train/blob/bb2fa95033c00931906761bed7bc37b525155db6/README.md#cleaning-and-filtering)
picks representatives by file cluster and limits HTML volume. Its HTML
text threshold is 100 visible characters and a 20% visible share.
A template can therefore disappear, and a shared stylesheet can survive
only in a different repository. The tables do not separate causal effects
of these filters. We checked Train in the region used by the scan.
Full is a separate upstream resource. It has not been mirrored or scanned
for this project.

[Audit code](https://github.com/marin-community/marin-logbooks/commit/9d17a0efdb8cac2856ff3c52c10c593bfc98f0bd)
ran on the same 64 shard midpoints, counting all HTML and CSS paths before
the license gate. Use the `web64` command in [reproduce.md](reproduce.md)
with job name `state245-volume64`, add `--include "$b/html_volume.py"`,
and replace the Python invocation with `python "$b/html_volume.py" "$raw" 64`.
The job emits per-shard counts only. Sum one `volume` record per shard
index after verifying any repeated attempts agree.

### Same-sample reconciliation

We counted 331,297 raw entries labeled HTML on the 64 shards. Changing
the denominator to unambiguous paths ending in `.html`, `.htm` or `.xhtml`
gives 283,707 across 32,202 snapshots, or 4.837 GB of UTF-8 content.
This comparison changes both deduplication and language identification.
The pilot was 64/8,196 shards (0.78%). Its 138 selected markup examples
were never a measure of raw corpus size.

| Sequential gate | HTML-family paths | CSS paths |
|---|---:|---:|
| Unambiguous paths | 283,707 | 587,285 |
| Drop vendor files | 283,707 | 581,112 |
| Require permissive label | 5,144 | 4,807 |
| Require nonempty allowed SPDX set | 4,950 | 4,644 |
| Nonempty and up to 400,000 characters | 4,924 | 4,629 |
| Retained UTF-8 bytes | 92,425,506 | 37,129,332 |

The pilot applied a stricter rights screen than the full Train distribution.
Of those HTML paths, **278,563 (98.2%)** were labeled `no_license`.
That is a detection result. It does not establish the legal status of a
particular file. We kept them in aggregate counts only.

Of 282,272 size-eligible HTML pages, 101,618 declared stylesheet links,
19,794 resolved a recognized relative stylesheet path and 17,512 contained
eligible-style syntax inline in a style block. The last two sets overlap.
Before screening for rights, 31,273 pages combined a retained node with a
resolved link or a style block. Applying source eligibility reduced this
to 991. For the resolved-link subset alone, requiring eligible HTML left
479 paths and requiring eligible CSS too left 478. Thus the 19,794-to-478
loss occurs almost entirely on the HTML side. Separately, missing paths,
root-relative links and other resolver exclusions affect the 101,618-to-19,794
step. These counts predate browser verification.

The final 138 source-markup texts consist of **50 HTML-family** examples
(22 linked and 28 embedded) and **88 component** examples. Generated
selector probes were counted separately. For scale, sample original
repository trees with confirmed applicable licenses before file-level
deduplication. Measure how many dependencies that recovers, then deduplicate
the connected page and style inputs as a group. Source bytes look abundant.
Reliable links, provenance and informative counterfactuals limit this recipe.

## 2027-01-02 18:57 UTC · All license labels on the same 64 shards

For the internal supply estimate, use the Stack license fields as source
metadata and accept all labels. Keep the records in restricted storage.
Publish aggregate counts and reproducible code. This supersedes the file
eligibility assumption for this experiment. No change to upstream Train
filtering, raw shard selection, static element parsing, size limits or
browser acceptance tests. Exclude all generated selector probes. Compare
against the 138 source-markup texts in the earlier mixed run. Removing
the probes also removes them from the collision and reserve checks, so the
ratio measures the two recipes together.

[Extraction](https://github.com/marin-community/marin-logbooks/commit/1951fd5bdea650537be6bd0889a3b0ff9a39e1de)
used `scan_styles html64 64 8 --mode markup` from
[reproduce.md](reproduce.md#mine-css-and-html-from-the-stitched-code-source)
with the same Stack v3 Train input and eight four-CPU tasks. Sum each
worker's final cumulative counters (last indices 56 through 63).
Of 1,350,137 repository snapshots, 49,050 had at least one page or
component path. There were 75,639 page/style joins, including 18,049
with linked sheets and 58,583 with embedded sheets. The groups overlap.
61,054 accounted for all detected stylesheet links. There were 31,185
HTML-family joins, 39,743 Vue, 3,364 Svelte and 1,347 Astro. The separate
HTML census counted pages before the combined stylesheet size limit.

[Replay and packing](https://github.com/marin-community/marin-logbooks/commit/6ae3b41a547547719ea357820dafae95adb727fe)
used the `html64out` commands in the same guide. Within-worker
deduplication left 64,509 inputs. Global deduplication by node list and
stylesheet contents left **64,148** across **21,618 repositories**
(54.2 times the earlier 1,183 markup inputs). Of those inputs, 62,937
carried the page label `no_license`. Reserve accounted for 6,124 inputs.
Replay covered 825,115 element candidates in 165 blocks on six local
workers. We used the same pinned Playwright container and repeated
measurements in Chromium 143.0.7499.4 and Firefox 144.0.2. Measurements
describe a static, isolated element with captured styles. Browser
agreement cannot establish what a live application renders.

### Yield across license labels

All 165 blocks finished without a launch retry. Local browser replay took
about 26 minutes. Both engines agreed on 154,054 removal pairs, compared
with 183,258 from Chromium and 183,050 from Firefox separately. After
deduplication by projected context we kept 13,480 pairs in reserve and
115,640 in the candidate split.

| Stage | Earlier markup | All labels |
|---|---:|---:|
| Candidate removal pairs | 997 | 115,640 |
| Reset to browser defaults solves both branches | 935 | 104,971 |
| A competing declaration with a non-default fallback | 31 | 4,747 |
| Of these, earlier winner with later competitor | 1 | 522 |
| Priority flip pairs on the same inputs | 320 | 47,337 |
| Selected removal / priority | 12 / 126 | 1,653 / 15,044 |
| Repositories represented in selected texts | 33 | 4,002 |
| Selected texts | 138 | 16,697 |
| Selected tokens (`cl100k_base`) | 21,876 | 2,691,454 |
| Immediate JSON answer tokens | 1,773 | 213,756 |

Among otherwise eligible pairs, 21,693 had incomplete links, 8,448
repeated a state signature and 1,827 exceeded the per-repository cap.
The [supply audit](https://github.com/marin-community/marin-logbooks/commit/c3c464c69360b7594487fd17cd654ca7b8403495)
ran as `web_supply.py` in the guide. It checked 16,697 distinct texts
against their underlying paired prompts and answers, 6,496 distinct page
content IDs, and zero selected repositories in the reserve set. The
16,568 texts whose pages had the label `no_license` explain nearly all
the increase. There are 125 shared context IDs with the earlier 138.
Use the new markup run as a replacement. Do not concatenate them.

| Source | Distinct inputs | Selected removal | Selected priority | Text tokens |
|---|---:|---:|---:|---:|
| HTML with linked styles | 13,639 | 976 | 6,553 | 1,235,962 |
| HTML with embedded styles only | 8,042 | 179 | 703 | 139,717 |
| Vue | 37,824 | 401 | 7,061 | 1,189,963 |
| Svelte | 3,315 | 81 | 589 | 103,092 |
| Astro | 1,328 | 16 | 138 | 22,720 |

HTML includes HTM and XHTML. It supplied **8,411 texts**, up from 50.
Several interventions can come from the same file. Resetting the edited
property to its unstyled value solves both branches of **90.8%** of
candidate removal pairs. Among the 1,653 retained removal pairs, either
branch can qualify the pair. Only **943** of the actual serialized
branches expose a competing non-default value, 684 fall back to the
unstyled value and the remaining 26 lack an explicit different-value
competitor on that branch. For a harder mix, select the qualifying branch
before serialization and retain both for paired diagnostics.

For priority flips, 7,746 texts restore the initial property and 7,298
admit the later update. In both branches a separate preview property
survives. The conditional choice is exactly recoverable from the appended
`!important` marker in this template. Ignoring or accepting all updates
cannot solve both branches, but this marker is a major shortcut. These
are counterfactual changes on real elements. There is no evidence that
developers made these edits or that a model learns general authority
tracking from them.

### Scale and decision

Reapplying the cap and state deduplication independently in 64 one-shard
pools yielded 2,966,095 tokens in total. Eight pools of eight shards gave
2,870,451, two pools of 32 gave 2,760,525, and one pool of 64 gave
2,691,454. The last merge cost 2.5%. Context and split filters were
global in all cases. This measures additional collisions after those
filters and understates the cost of independently mining each shard.

At the measured yield, 8,196 shards would give **345M text tokens**
including **176M from HTML** and **27M immediate answer tokens** across
all markup. This linear sensitivity estimate ignores further saturation,
forks and overlap with earlier CSS work. An answer is only 7.9% of a
selected document by this measure. At 26 minutes per 64 shards, browser
replay alone would take about 56 hours on the same six-worker host.
The current recipe falls short of 1B text tokens even under linear scaling.

Prioritize richer interventions on the same captured pages. Vary which
rule has priority, include cases in which the marker is irrelevant, and
replay additions and removals of actual classes with a preserved secondary
change. Measure distinct outcomes after cross-template deduplication on a
new sample before a full scan. Keep the naturally competing subset and
generated priority flips separate. No model run was part of this follow-up.

The derived records stay private. SHA-256 digests of this run follow.
The packer embeds gzip timestamps, so a rebuild should compare decompressed
rows and counts.

- `web-text.jsonl.gz` (1,928,960 bytes) — `3d7203696312c94ec93b4bccc717f336ebc2bb99f67b6e8749e95520bb47d4d8`
- `web-pairs.jsonl.gz` (53,697,482 bytes) — `de3cebae08352e280409e24065870cfd9b505c8422d3a45f05c90e10cd47f45b`
