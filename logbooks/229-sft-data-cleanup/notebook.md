---
title: "Deterministic SFT data cleanups for Snowball and Mochi"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/229"
related_issues: ["https://github.com/marin-community/marin/issues/12738", "https://github.com/marin-community/marin/issues/12677", "https://github.com/marin-community/marin/issues/12846", "https://github.com/marin-community/marin/issues/13158"]
research_branch: "codex/229-sft-data-cleanup"
marin_base_revision: "a9e370a0e9b5387d62db5ef94c296e5eff354b26"
archive_template_revision: "4f8574c98722d200a1926171062d1d652da28cbd"
status: complete
---

# Deterministic SFT data cleanups for Snowball and Mochi

**This notebook was written on 2026-12-30, after the work.** It is based on the public Marin issues and PRs. Entry dates are the dates of those records. The base revision above is the archive starting point, not the code that ran.

## Question and decision criteria

- **Goal:** find out whether removing known defects from the SFT data improves the trained model, or at least does no harm.
- **Baseline:** the same mix without the cleanups.
- **Evidence needed:** paired evals of a cleaned run against its control.

## Where the code is

Each closed Marin PR has its own branch. This branch holds only the notebook.

| Marin PR | Archive branch | Commit | Content |
|---|---|---|---|
| [#12781](https://github.com/marin-community/marin/pull/12781) | [`codex/229-sft-data-cleanup-pr12781`](https://github.com/marin-community/marin-logbooks/tree/codex/229-sft-data-cleanup-pr12781) | [`82faefba66`](https://github.com/marin-community/marin-logbooks/commit/82faefba66a7c7d2e9293d6d07a5ce5870260b00) | filter for incomplete agent traces |
| [#12866](https://github.com/marin-community/marin/pull/12866) | [`codex/229-sft-data-cleanup-pr12866`](https://github.com/marin-community/marin-logbooks/tree/codex/229-sft-data-cleanup-pr12866) | [`80226f4e62`](https://github.com/marin-community/marin-logbooks/commit/80226f4e62ec8825a3c87a6b01679529c9184c45) | detector for placeholder tool arguments |
| [#13092](https://github.com/marin-community/marin/pull/13092) | [`codex/229-sft-data-cleanup-pr13092`](https://github.com/marin-community/marin-logbooks/tree/codex/229-sft-data-cleanup-pr13092) | [`f2c6abe440`](https://github.com/marin-community/marin-logbooks/commit/f2c6abe440dfba999f4dfd8700717185b3a18a8a) | filter for looping reasoning |
| [#13057](https://github.com/marin-community/marin/pull/13057) | [`codex/229-sft-data-cleanup-pr13057`](https://github.com/marin-community/marin-logbooks/tree/codex/229-sft-data-cleanup-pr13057) | [`9af6b33b9f`](https://github.com/marin-community/marin-logbooks/commit/9af6b33b9fed29b4f801a764baea5f2f8b98936f) | Bundle 1 store build |

- The first three are the exact PR heads plus one commit that removes Marin's GitHub workflows.
- The #13057 branch is one commit on the PR's merge base. Bucket names in its files are replaced by `<marin-bucket>`. **Fill in the placeholders before running it:** the script compares store identities that depend on the original tokenizer path, so its dry run does not work as archived.

## Entries

### 2026-12-04 - `clean-r2` bundle on Snowball

- **Reason:** an audit found eight kinds of defect that fixed rules can remove. They were tested together because each one is small.
- **Code here:** the incomplete-trace filter (#12781) covered 0.332% of allocated positions. The placeholder rule (#12866) matched 4,439 rows, about 0.009% of the mix. The code in #12866 was written after the test and later checked to flag the same rows as the tested rule. The other six cleanups are not in these branches.
- **Setup:** two Snowball runs of 150 updates, cleaned and control, one training seed. Each export was scored twice.

| Measure, `clean-r2` − control | Difference in points | 95% interval |
|---|---:|---:|
| Mini suite, 23 evals, pooled | +1.8 | −0.5 to +4.0 |
| Mini suite, 23 evals, equal weight | +0.2 | −1.6 to +2.0 |
| Mini suite without genomeqa, pooled | −1.7 | −4.0 to +0.5 |
| Micro210, 14 sources, equal weight | −0.33 | not given |

- **One clear effect:** on genomeqa, the control hit the 65k reply limit on 76 and 68 of 100 items. The cleaned model hit it on 3 and 1.
- **Interpretation:** safe to use as a data-quality fix. No overall gain was measured.
- **Limitation:** the eight cleanups were tested as one unit, so no result belongs to a single filter.
- **Evidence:** [Micro210 readout](https://github.com/marin-community/marin/issues/12677#issuecomment-7398191711), [mini-suite readout](https://github.com/marin-community/marin/issues/12677#issuecomment-7400634657).

### 2026-12-09 - Looping-reasoning filter

- **Reason:** in `science_v2/vendor`, about 65% of rows were flagged as looping. They hold 94.4% of that source's tokens.
- **Code here:** #13092. It keeps about 5.6% of the tokens of `science_v2/vendor` and 88 to 90% of three math sources.
- **Precision by blind review:** 86% on `math_v3`, 85 to 86% on `math_v4`, 60% on `math_v2/high`, and 30 of 40 on `science_v2/vendor`.
- **Limitation:** no training run used this filter.
- **Evidence:** [marin#12846](https://github.com/marin-community/marin/issues/12846), [marin#13092](https://github.com/marin-community/marin/pull/13092).

### 2026-12-11 - Bundle 1 on Mochi 535B

- **Reason:** apply the cleanups that had landed in Marin to the 10/05 mix, and rebuild only the stores that change.
- **Code here:** #13057. It rebuilt 19 stores and dropped 17, which left 199 of 216. The build used an earlier commit of the PR branch, not the archived head. The archived head plans the same 19 store paths.
- **Result:** the Mochi run on Bundle 1 (1,500 updates) scored 4.0 ± 2.1 points below the full-epoch baseline on 17 chat evals.
- **Interpretation:** this is not a clean test of the data. The run was a tenth of an epoch, and it also changed the replay share and an optimizer rate.
- **Evidence:** [Bundle 1 readout](https://github.com/marin-community/marin/issues/13158#issuecomment-7612266646). The training preset is on the branch of [#214](https://github.com/marin-community/marin-logbooks/issues/214).

### 2026-12-13 - Dropping `science_v2/vendor` on Mochi 535B

- **Reason:** separate the changes inside Bundle 2.
- **Result:** dropping the source lowered the mean of 7 science evals by 9.1 ± 3.4 points and GPQA Diamond by 23.3 ± 9.2.
- **Interpretation:** this is a warning for the looping filter, which removes most of the same source. It is not a direct test of the filter, which keeps the short rows.
- **Decision:** keep `science_v2/vendor` in the proposed next recipe.
- **Evidence:** [Bridge ablation](https://github.com/marin-community/marin/issues/13158#issuecomment-7679808458). [#212](https://github.com/marin-community/marin-logbooks/issues/212) tried to replace the looping rows with new traces, also without success.

## Final decision

- **Outcome:** the four PRs are archived and will not be merged as they stand.
- **Marin contribution PRs:** none from this archive.
- **To reuse a filter:** port it from its branch to current Marin `main` as a new, small PR.
- **Remaining uncertainty:** the effect of each single filter, and of the looping filter on a training run.

"±" is one standard error. Most evals have about 30 items, so single-eval differences are mostly noise.
