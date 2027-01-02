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
