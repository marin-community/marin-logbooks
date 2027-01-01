# What changes when Mochiko sees more masks?

## Four complete replicates

The five-model masking forecast stayed high. On 655 OlympiadBench problems, Mochi-SFT at step 400407 scored **42.20%** unhinted. With eight completions per partial hint, [one archived mask](first4-single.csv) gave a mean forecast of 54.55% across 128 eight-of-sixteen decode subsets. [Four new masks with two decodes each](first4-main-point.csv) gave 54.99%. This comparison uses the first four complete replicates, numbered 0 through 3. It is a fallback for preemption, separate from the [planned sixteen-completion test](protocol.md).

| Smaller models | Archived 1 × 16 | New 4 × 2 | Redacted 4 × 2 |
|---|---:|---:|---:|
| Through d768 | 14.08% | 16.05% | 7.40% |
| Through d1024 | 15.05% | 13.29% | 18.16% |
| Through d1536 | 43.31% | 44.14% | 72.49% |
| Through d2048 | 54.54% | 54.99% | 73.11% |

Mean absolute error across the other six intermediate-model forecasts was 5.14, 4.98 and 6.23 percentage points respectively. The errors share problems and training prefixes. Each new panel is one draw. We knew the held-out scores beforehand and excluded them from the fits.

![Forecast curves](first4-curves.png)

[Conditional resampling](first4-main-summary.csv) gives a sense of how sensitive the forecast is to which words are visible. At four decodes, moving from two masks to four reduced the five-model forecast SD from 0.75 to 0.50 points. Mean absolute error went from 12.88 to 12.82 points. At two decodes the analogous change was 12.89 to 12.92. A full panel has no subset variation left. This says nothing about its variance across independent reruns.

![Forecast convergence](first4-convergence.png)

Redaction replaced literal occurrences of the gold string in the target solution before masking. It can remove intermediate numbers and leave equivalent expressions visible. It changed 378 of 655 full hints. [Redaction](first4-redact-point.csv) reduced training RMSE from 2.19 to 1.39 points while increasing the five-model error to 30.91 points. All 45 redaction files passed key, count and grade validation, covering 208,140 fresh completions. Unchanged prompts reused their original scores.

## Why the forecast misses

[The arithmetic](first4-endpoint.csv) uses only d2048's measured curve, the fit and the **unhinted** target accuracy. The joint law trades one decade of compute for 0.290 of the solution. The 227-fold gap therefore maps unhinted Mochi to d2048 at 68.35% visible. That scores 55.55% by interpolation. D2048 already matches the target at 55.37% visible. The implied change of hint contributes +13.35 accuracy points and the approximation of d2048's curve contributes −0.56. This is a retrospective decomposition. The correct conversion cannot be calculated this way before measuring the target.

![Endpoint conversion](first4-endpoint.png)

At 50% accuracy, d1536, d2048 and Mochi need 83.95%, 62.44% and 32.49% of the solution visible. That saves 30.68 hint points per decade and then 12.71. The difference is 17.97 points, with a paired 95% problem bootstrap interval of 15.13 to 21.06. The slowdown holds at 55%, 60% and 65%, and with the original masks. The interior of the final compute gap is unobserved. We cannot distinguish gradual flattening from a discontinuity between model families. The target uses the earlier one-mask evaluation. The [2,000 resamples](first4-rates.csv) hold masks fixed and include only unique crossings for inverse estimates.

![Observed contours](first4-geometry.png)

The [weak-hint dip](first4-dip.png) is a separate issue. The prompt changes from no hints to hints in the examples and target. The 40% crossings are interpolations, with no observed prompt between zero and 10%. [Removing the 10% and 20% cells](first4-leverage.csv) from the five smaller models gives 53.45%, still 11.25 points high. Starting with four models, adding d2048's zero-hint score alone gives 47.76%. Adding its ten hinted scores alone gives 54.03%. The refits interact.

## Retrospective alternatives

We tested two simple extensions on the same masking-only forecasts. The primary comparison averages absolute error over prefixes for each of ten benchmark and family pairs, then weights pairs equally. It covers 36 largest-target forecasts, including Delphi prefixes 7 to 11. The other 90 comparisons include shorter Delphi prefixes and intermediate targets. Models, targets and tasks overlap.

* [Power-law capability](first4-bend.csv) uses an affine transform of scale raised to a negative exponent, with zero exponent denoting log scale. We chose the exponent from 0, 0.025, 0.05, 0.10, 0.20 and 0.40 by mean primary error on all other families, excluding both benchmarks of a shared family. The selection gave 0.10 for Mochiko, predicting 27.92%. Overall MAE rose from 13.22 to 13.73 points. The seemingly useful 0.05 gives 38.75% with five models, but only 25.47% with four.
* [Compute by hint interaction](first4-interaction.csv) adds one nonnegative coefficient on hint times log scale relative to the smallest model. It fitted essentially zero interaction on the four- and five-model panels. Intermediate-target MAE fell from 7.46 to 5.65 points and primary MAE rose to 16.46.

Keep the original as the benchmark. A fresh model near the geometric midpoint of the compute gap, about 1.88e23 FLOPs on the same training recipe, would test the slope change prospectively. A partial training checkpoint from a larger model could conflate training duration with model size.

## Reproduction

Use the [launch protocol](protocol.md) and Marin b84100c4d5098b902de235dd213f27eaff0c25f8. The scoring workers ran the original temperature 0.4 and top-k 1000 settings with local vLLM on one H100 each. Python 3.12.12, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.2 and Matplotlib 3.10.8 produced the tables and plots.

The access-controlled root is `s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/olympiadbench-v2/`. Under `$SCORES`, put the following inputs.

* Copy `inputs/requests_paper_protocol.json.gz` to `requests.json.gz`, the eight Mochiko SFT CSVs from `mochiko-sft/` to `sft/mochiko262/`, and `mochi-sft-400407/mochi_sft_completion.p1.csv` to `mochi/`.
* Copy the CSVs from `mask8-20270101/{main,redact}/` into `masks/{main,redact}/`. Where a main base file exists, omit p1. Combine base and unique attempt files. See [main input hashes](first4-main-checksums.csv) and [combined hashes](first4-redact-checksums.csv). The scripts verify key sets and reject duplicates.
* The transfer checks use the previous masking aggregate `$CELLS` with SHA-256 17d594c03cf2b89e24cc0a35beef6c5bfb9e69a2218e27372db2418f933cab93. It includes data from [the paper repository](https://github.com/tatsu-lab/hinted-scaling-laws/tree/c0490e53ba8eae58bf5375f6b56956f0d57dad30), the Mochiko ladder and Snowflake/Snowball. The scale is log10 FLOPs for Delphi and the two Marin ladders and log10 billions of parameters for chat models. The transfer sweep uses the replacement Mochiko scores.

Run in this directory. The figure scripts also work directly from the saved tables.

```bash
python analyze.py "$SCORES" archive
for arm in main redact; do
  python panel.py "$SCORES" "$arm" 4
  python analyze.py "$SCORES" "first4-$arm"
done
python equal.py "$SCORES" 4
python contours.py "$SCORES" first4-
python leverage.py first4-
python bend.py "$CELLS" first4-
python interaction.py "$CELLS" first4-
for script in figures geometry endpoint; do python "$script.py" first4-; done
```
