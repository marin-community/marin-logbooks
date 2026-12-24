# When is it worth writing a new exercise?

**Start by checking whether we already have the right exercise.** In a small controlled learner, using the exact location of mistakes to choose practice beat choosing blindly. A bank containing every exercise did even better with simple replay. When we removed half that bank, adding exercises for the least-practiced skills rivaled using detailed mistakes. The next Marin test needs all three comparisons.

These are CPU experiments. The two training studies use a synthetic tabular policy. The other checks use a Marin pool recipe, the public ArtRL reporting interface and aggregate outcomes from two real Mochi checkpoints. None measures an effect of this intervention on a language model.

[Original protocol](https://github.com/marin-community/marin-logbooks/blob/d28368e067ac6439608b1be48fd19f361de062ba/logbooks/177-adaptive-tasks/protocol.md) · [Follow-up and commands](https://github.com/marin-community/marin-logbooks/blob/641a8e321754fc4adb12c0568435c5a5e591689b/logbooks/177-adaptive-tasks/protocol.md#follow-up-after-the-first-four-checks) · [Notebook](notebook.md)

## 1. Can the policy benefit from knowing where it went wrong?

Consider a four-part instruction. The policy earns a point only if it gets all four parts right. Its scheduler can give it one part to practice next. The blind scheduler picks a random part. The counts scheduler knows which parts often occur in failed programs. The trace scheduler knows exactly how often each part was wrong in the latest eight attempts. A replay scheduler can instead draw from all 24 single instructions using their own success histories.

We trained eight policies per seed, each with 7,680 action choices. Entries are the mean probability of solving an unseen four-part program correctly in one attempt. The primary panel draws instructions uniformly. The secondary panel favors the same skills as training. Neither panel shares a four-instruction set with training, even in another order. All individual skills are shared. Each panel has 1,024 programs per seed.

| Practice rule | Half budget, uniform | Full budget, uniform | Full budget, training weights | Mixed groups during training |
| --- | ---: | ---: | ---: | ---: |
| Long programs only, uniform bank | 22.39% | 70.48% | 79.05% | 72.25% |
| Long programs ranked near half success | 16.91% | 46.77% | 64.06% | 72.38% |
| Blind extraction | 38.53% | 80.33% | 85.91% | 59.68% |
| Shuffled error locations | 39.83% | 80.72% | 86.18% | 59.96% |
| Parent outcome counts | 48.94% | 87.36% | 89.81% | 63.62% |
| Exact error locations | 59.88% | **88.12%** | 90.35% | 63.05% |
| Even rotation through all short exercises | 54.80% | 88.37% | 90.58% | 63.63% |
| Adaptive replay of all short exercises | **65.25%** | **90.25%** | **91.11%** | 64.58% |

For comparisons among the last six rows, parent opportunities, group counts, completions and action budgets match. The first two rows have fewer completions and updates because each program is long. They provide context for the budget tradeoff. Mixed groups contain both successes and failures. The two long-only rules have almost identical mixed fractions and very different test results.

| Exact error locations minus… | Half budget, points | Full budget, points | Seeds ahead at full budget |
| --- | ---: | ---: | ---: |
| Blind extraction | +21.34 | +7.79 [6.82, 8.80] | 32/32 |
| Shuffled error locations | +20.04 | +7.40 [6.42, 8.47] | 32/32 |
| Parent outcome counts | +10.94 | +0.76 [0.34, 1.27] | 20/32 |
| Even rotation | +5.08 | −0.25 [−0.71, 0.17] | 18/32 |
| Adaptive replay | −5.38 | −2.13 [−2.68, −1.65] | 0/32 |

**Timing matters.** Error locations helped early relative to whole-program counts. Most of that advantage disappeared by the end. Meanwhile the full bank could reach weak instructions that the current parent omitted. Replay also produced 96.97% success on individual rare symbols versus 94.71% with error targeting. The two schedulers have different action spaces and information. This motivates testing coverage directly.

## 2. What happens when practice is missing?

On 32 fresh paired seeds, start with short exercises for only 12 of the 24 skills. Allow four additions. All methods then use the same adaptive replay rule on the available exercises. The four middle rows differ only in which exercise enters at each of four scheduled opportunities. The two endpoints show the value of changing coverage.

Initially the most common skills are the easiest. In a second condition, randomly permute initial proficiency across skills. Training exposure remains uneven in both conditions.

| Which exercises enter? | Rare skills start weaker | Initial skill shuffled |
| --- | ---: | ---: |
| Keep the initial 12 | 78.58% | 82.28% |
| Add four at random | 83.11% | 84.67% |
| Add four using parent failure rates | 88.43% | 87.03% |
| Add four using per-instruction errors | **89.62%** | **87.85%** |
| Add the four least seen in parent programs | **89.43%** | **87.94%** |
| Start with all 24 | 90.38% | 89.02% |

Choosing by error location beat adding four randomly by **6.51 points [5.13, 7.99]** and **3.18 [2.06, 4.44]**. Against the least-seen rule the differences were **+0.19 [−0.22, 0.62]** and **−0.09 [−0.82, 0.58]**. Neither interval resolves an advantage. Equal performance in general would be a stronger claim than these data support.

The toy favors a coverage rule. Skills have perfect labels, a short exercise teaches exactly the same action used in a full program, and the primary test weights rare skills more heavily than training does. Even after permuting initial mastery, common skills get more practice. With training weights the trace and least-seen methods score 90.66% versus 90.56%, and 89.60% versus 89.37%, respectively. Real authors may hallucinate a prerequisite, leak a solution or produce an invalid task. Here we charge nothing for creating an exercise or finding the failed part.

All intervals are pointwise 95% paired seed bootstrap intervals, with 10,000 resamples. They describe variation in the simulation. The second experiment was chosen after seeing the first. A seed is the unit of replication. Multiple test programs in the same world share the same policy.

## 3. Can the arithmetic pilot distinguish transfer from repetition?

No, for this one bin. Rebuilding the [medium arithmetic training and validation definitions](https://github.com/marin-community/marin/blob/317abff4e805f5105bffc302760d982fb511d198/experiments/post_training/curriculum_rl/pool.py#L207-L249) with [reasoning-gym 0.1.25](https://github.com/open-thought/reasoning-gym/blob/v0.1.25/reasoning_gym/arithmetic/chain_sum.py#L53-L55) gives **128 of 128 exact question and answer matches**. The generator seeds each row with the starting seed plus the index. Training uses 102 through 1,301. Validation uses 201 through 328. Validation row `i` is training row `i + 99`.

The [template and filter](https://github.com/marin-community/marin/blob/317abff4e805f5105bffc302760d982fb511d198/experiments/post_training/curriculum_rl/pool.py#L556-L577) retained 1,200 unique training pairs. Lengths were 114–122 tokens against a 1,000-token limit. Starting validation at 1,000,003 gave 0/128 exact matches. The latter is a negative control. Separate seed ranges still permit coincidental or near duplicates.

Reserve nonoverlapping generator ranges, assert content disjointness after rendering, and split related edits together by ancestor. Version the corrected panel and rebaseline before interpreting that validation curve. This reconstruction does not show which rows any job actually sampled. It says nothing about contamination of Big Mochi, GPQA or the historical Smartie comparison.

## 4. Does a zero mean “make it easier”?

The [pinned ArtRL reporting code](https://github.com/facebookresearch/ArtRL/blob/3c65dcabdcdcffff224c5289b4354e20254a817d/art_rl/sdk.py#L339-L470) excludes infrastructure failures and counts a success above 0.5. It emits a direction when the remaining outcomes are unanimous after thresholding. A local admission check requires all eight terminal submissions, binary rewards and passing controls.

| Constructed group | SDK default | Proposed admission |
| --- | --- | --- |
| Eight valid failures | Easier | Easier candidate |
| Eight valid successes | Harder | Harder candidate |
| Four of each | None | None |
| Eight infrastructure failures | None | Retry |
| Seven infrastructure failures, one zero | Easier | Retry |
| Eight zeros at length limit | Easier | Inspect termination |
| Different rewards from 0.1 to 0.4 | Easier | Keep the full rewards |
| Different rewards from 0.6 to 0.9 | Harder | Keep the full rewards |
| Eight zeros, known-correct control fails | Easier | Quarantine |

The code tested whether the wrapper would withhold each direction. The actions in the final column are recommendations. The SDK cannot know about an external control failure. This exercise neither tests the full ArtRL author nor estimates its error rate. Even if an item has a genuine 25% pass probability, four independent attempts all fail 31.6% of the time, eight 10.0% and sixteen 1.0%. Require recurrence across independent items and an exposure floor before spending money.

## 5. How many real failures would be routed differently?

Replaying the [original paired Big Mochi evaluation](https://github.com/marin-community/marin/issues/13731#issuecomment-7924957351) from the [aggregate table](https://github.com/marin-community/marin-logbooks/blob/c9baa542c2ebd5be254e5ef616f30ad2fc83c125/logbooks/13731-big-mochi-evals/evidence/gpqa-questions.csv) reproduces 425/594 correct SFT attempts and 496/594 at RL step 200. This is the first three-attempt GPQA evaluation, before the serving change. No evaluation content entered training or task generation.

| SFT failed all three attempts | Questions | RL later got zero right | One | Two | Three |
| --- | ---: | ---: | ---: | ---: | ---: |
| At least one SFT cap | 29 | 8 | 8 | 6 | 7 |
| No SFT cap | 5 | 4 | 1 | 0 | 0 |

A naive 0/3 rule flags 34 of 198 questions. A cap screen diverts **29/34 (85%)** for completion analysis, leaving five for further diagnosis. The two cap counters disagree in magnitude on one question but agree on whether any cap occurred. Seven of the 29 capped questions later went 3/3. These were different checkpoints and only three samples each, with selection on low initial scores. Regression to the mean, training, serving and response completion can all affect this comparison. The replay estimates the size of the routing change on this table alone.

## Next Marin decision

Before buying author calls, take a blinded sample of recurrent, clean errors from training. Have reviewers tag the operation and try to retrieve a verified sibling. Report how often the reviewer and retriever agree, what fraction has a good existing exercise, and what fraction needs a new one. For genuinely missing skills, add a **least-practiced first** arm to the [proposed comparison](design.md). Use the same author, verifier, number of available slots and total cost for this arm and the error-guided arm. Keep an independently authored, unaided panel and retention guard. If simple coverage or replay wins, spend the next budget there.
