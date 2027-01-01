# Do different hint or capability measurements improve forecasts?

We tested three changes to the masking law against the same unhinted Mochi-SFT evaluation. Every fit excludes the held-out model's accuracy. The target was already known, so these comparisons are retrospective. Errors below are absolute percentage points. The four forecasts use prefixes of two to five smaller models and share a target. A lower average over prefixes does not establish generalization to independent targets.

The original law had the lowest mean error of the three main changes. Normalizing visible surprisal by full-solution surprisal with markers improved the final forecast by 3.41 points of absolute error but raised mean error across the four cutoffs by 4.80 points. The small token-count control difference of 0.13 points was inconsistent across mask panels. I would keep the original law as the benchmark.

![Forecast comparison](comparison.png)

## The completed mask panel

After the original 12-hour cutoff, all ten resumable main jobs finished. We checked 235,800 unique prompt pairs across five widths, nine partial hints, 655 problems and eight replicates. Each pair has two grades. Together with 208,140 new completions for the redaction experiment there were 679,740 scored completions and no missing grades. The unchanged redaction cells reuse identical responses. The original zero and full hints remain fixed in the main arm.

The original 1 × 16 forecast was 54.54%. The [8 × 2 forecast](main-point.csv) was 54.70%. Both have sixteen completions per partial hint, against 42.20% observed. [Redaction](redact-point.csv) gave 72.98%. When spending eight completions per partial hint, going from 4 × 2 to 8 × 1 reduced the conditional SD from 0.52 to 0.36 points and changed mean absolute error from 12.44 to 12.46. Subset variability conditions on the sampled masks and rollouts. Each complete panel gives a single estimate.

![Mask convergence](convergence.png)

The [five-model fit](endpoint.csv) implies a shift of 68.12 visible percentage points between d2048 and unhinted Mochi. Interpolation of the d2048 curve matches the unhinted target at 55.80%. Of the 12.49 points of forecast error, 12.45 come from this conversion and 0.04 from approximation of the d2048 curve. This decomposition uses no hinted Mochi outcomes. At 50% accuracy the [empirical hint savings per decade](rates.csv) fall from 29.83 points to 13.08. The 95% paired problem bootstrap interval for that difference is 14.42 to 19.26 points. No intermediate checkpoint locates the bend.

![Unhinted endpoint](endpoint.png)

## 1. Surprisal of visible solution words

We teacher-forced the visible sequence after the target problem and a solution header. We removed the few-shot blocks and normalized whitespace. The first pass deletes mask tokens. A second pass preserves them as context and excludes tokens overlapping the markers from the loss. These are operational approximations to information content. Neither marginalizes over possible missing words or measures information about the correct answer.

Each smaller model scored the full reference, all nine original partial masks and one fresh mask per problem and level. The fresh replicate is the sorted problem index modulo eight. That gives 12,445 scores per model and pass. For the full panel we estimate mean surprisal from that one fresh mask and fit the eight-mask accuracies. We also fit two exact matches between masks used for scores and for accuracies, the original panel and the one-replicate subset. The five-model raw surprisal forecasts were 68.54% and 71.64% on those matches. No target surprisal is needed at H=0.

Mean negative log likelihood at each partial hint replaces visible fraction. A common division by the smallest model's full-solution NLL fixes units. D2048 used 590 nats at 70% visibility and 367 at full visibility. Across all five widths the highest mean surprisal came before full visibility. Missing context can raise predictive loss more than reducing word count lowers it.

Dividing by each model's own full-solution NLL gives 52.27% with five models, but increases mean error across four prefixes to 24.55 from 17.02. Keeping the markers gives 63.05% raw and 51.28% normalized, with mean errors of 21.66 and 21.82 points. On d2048, 97.7% of the sampled problems still cost more nats with 70% visible than with the full solution even with markers. Between scoring passes, the full-solution mean NLL changed by less than 0.004% in every model. The token-count control gives 54.13%. An additional check assigns each word its information under the complete prefix. Uniform selection gives expected visible mass equal to full NLL times the fraction of words kept, accounting for rounding on each problem. This monotone coordinate gives 91.28%. It fits the training cells more closely while exaggerating the compute effect.

## 2. Forecasting validation loss

On Mochiko we used in-domain solution bits per UTF-8 byte as a validation measure. These are new teacher-forced measurements, distinct from training-run validation logs. In five splits we used 131 problems for loss and the disjoint 524 for accuracy, then averaged forecasts across splits. Accuracy fits within each split use the same problems at every observed width. We fit a nonnegative loss floor plus a declining power of compute, fixing the floor at zero when only two models are available. We feed negative BPB, affinely rescaled to match the training endpoints, into the same sigmoid law. We never evaluated Mochi-SFT loss.

The five-rung forecast was 22.17% against a matched 54.69% baseline and 42.20% actual. Across four prefixes the error rose from 16.99 to 31.62 points. When predicting d2048 from four smaller models, even plugging in measured d2048 loss gave 6.15% against 13.61% actual. The fit using forecasted loss gave 5.69%. The link from loss to accuracy is itself a source of error.

On the ten Delphi GSM8K checkpoints with published BPB, mean largest-target error over all eight eligible prefixes fell from 27.85 to 11.47 points. The last prefix went from 0.04 to 10.46 points of error. This check uses the same ten measurements for both methods, omitting the two missing BPB rows. It differs from the full 12-checkpoint comparison.

## 3. A mixture over problems

We fitted two latent classes using binomial response profiles on smaller models only. Expectation maximization starts from a median split by mean accuracy. Class-specific cell rates use a half-count per outcome. We refit the original joint law to each class's membership-weighted means and average the two held-out predictions using training membership probabilities. The individual NLL scores concern new model sizes on the same problems. They do not measure generalization to new problems.

The five-rung forecast was 61.13%. Across the four Mochiko prefixes, absolute error rose from 17.02 to 24.91 points. Across ten benchmark and family pairs and 36 largest-target forecasts, error went from 13.17 to 13.12 points and unhinted log loss went from 0.591 to 0.598 nats per rollout. We average within a pair, then equally over pairs. The six other comparisons within Mochiko do not enter that primary number. The Delphi trial counts are per seed, with seed-averaged responses. The fit uses all eligible prefixes starting at two, except Delphi starts at seven. The two-component model allows class curves to cross. It tests one concrete mixture and cannot rule out other forms of heterogeneity.

## Reproduction

Use the [existing environment and score tree](results.md#reproduction) and set DIR to this directory. The archive revisions are 320f6870b for the first scoring pass, f24f912de for marker scoring, 1e3bc4f6a for the mixture, 399fbb2a0 for the additive and validation tests, and 49844a764 for the marker comparison. Each scoring job used one H100 at batch priority without a region restriction. The original eight-mask scoring revisions are recorded in the [notebook](../../notebook.md). The completed main run used p3 for d768 and p2 for the other widths.

Under the existing mask8-20270101 storage prefix, use the five visible-nll-v1 JSONs in `$SCORES/masks/` and the five markers-nll-v1 JSONs in `$SCORES/masks/markers/`. Each contains per-problem scores. See [visible hashes](nll-hashes.csv) and [marker hashes](markers-nll-hashes.csv). DELPHI is [the published BPB file](https://github.com/tatsu-lab/hinted-scaling-laws/blob/c0490e53ba8eae58bf5375f6b56956f0d57dad30/data/results/bpb_delphi.csv). The earlier IRT cache at `$SCORES/irt/FAMILY.npz` supplies ordered log scales x, problem accuracies y and trial counts n. We verify its original means against the ten-family aggregate before replacing the smaller Mochiko means with the full masking panel. The local analysis bundle includes the cache-building code. Raw prompts and individual responses stay in their original stores. Reordering the cells for the shared axis fitter changes the baseline by at most 0.0006 percentage points from the archive ordering. We reproduced the four-rung values exactly when retaining the original order.

```bash
# In the existing prepared Marin checkout, only to obtain missing measurements
cp "$DIR"/{driver,surprisal}.py scratch_olymp/
for mode in visible markers; do
  for width in 512 768 1024 1536 2048; do bash "$DIR/score_loss.sh" "$width" "$mode"; done
done
# From the archive directory after collecting the scores
python analyze.py "$SCORES" archive
for arm in main redact; do
  python panel.py "$SCORES" "$arm"
  python analyze.py "$SCORES" "$arm"
done
python contours.py "$SCORES"
python leverage.py
python mixture.py "$SCORES" "$CELLS"
python axes.py "$SCORES" "$DELPHI"
python axes.py "$SCORES" "$DELPHI" markers-
for script in figures geometry endpoint comparison; do python "$script.py"; done
```

To redraw the figures from the published summaries, run only the last line.
