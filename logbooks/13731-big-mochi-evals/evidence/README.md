# Big Mochi evaluation evidence · December 21, 2026

This working snapshot accompanies the 23-benchmark results. It lets readers recalculate the averages, inspect the benchmark-level inputs and check specific diagnostics. Regrading private responses or reconstructing training batches requires separate access.

## Reproduce the figures and scores

Run from the extracted directory with Python 3.12, with assertions enabled. These six Python scripts use the standard library. The file checksums cover the original inputs, scripts, plots and generated outputs.

```sh
shasum -a 256 -c SHA256SUMS
uv run --no-project --python 3.12 python summarize.py
uv run --no-project --python 3.12 python check_findings.py
uv run --no-project --python 3.12 python generate.py
uv run --no-project --python 3.12 python verify.py
uv run --no-project --python 3.12 python sensitivity.py
uv run --no-project --python 3.12 python check_multichallenge.py
```

Open [eval_table.html](eval_table.html) locally. The renderer also builds [an embeddable version](eval_table_embed.html) from the same scores. The optional [export script](export_charts.py) uses Playwright 1.57.0 with Chromium installed. Run it from this directory to write five PNGs and a PDF beside the HTML. The original PNGs are in [figures](figures/). Fonts and browser versions affect pixels.

## Check the code behind the scores

[Commits](commits.csv) lists the 16 GitHub branches and full commit IDs. Each branch name ends in the first 12 characters of the commit. Use the full IDs to compare code if the branch has moved. From a Marin clone with these commits, run the following in the extracted evidence directory, replacing the path with your clone.

```sh
git -C /path/to/marin ls-remote --heads origin 'refs/heads/chris/big-mochi-eval/*'
uv run --no-project --python 3.12 python compare_commits.py /path/to/marin
git -C /path/to/marin diff f6e7bcf5432c c8017f0c3ed3
```

[Changed files](changed-files.csv) gives the path list and line counts from the common evaluation commit to each version. Renames count as removal and addition. The [revision summary](attempts.csv) reports how many scores we used and whether any observed attempt recorded uncommitted changes. Two early Command A+ attempts had uncommitted changes. Neither contributed a score. We have withheld local timing instrumentation and private launch files from the separate server sharing experiment.

[RL settings](rl-settings.csv) lists the public SFT configuration used for each comparison and which fields differed in the local RL configurations. [GLM inputs](glm-inputs.csv) reports whether input identifiers matched between the selected and first runs. [GLM package changes](glm-pin.patch) were evaluated separately.

[MultiChallenge counts](multichallenge-selected.csv) cover the four Mochi checkpoints in the model comparison. The [stop counts](multichallenge-stops.csv) describe a separate experiment with thinking on and off. The [offline check](check_multichallenge.py) verifies the totals. [Sensitivity checks](sensitivity.py) reproduce alternative averages and [audit coverage](coverage-joins.csv). A blank coverage field means the benchmark was outside the comparison. Zero means the selected run was absent.

## Which files support each comparison?

- [Selected scores](provenance.csv) record the model, evaluation, revision, attempt, coverage, score and routing fallback. [Original scores](reference.csv) preserve the 414-score comparison at `f6e7bcf5432c` to six decimal places, including the anomalous GLM results. Source scores are fractions. [Matrix](matrix.csv) and [means](summary.csv) use points from 0 to 100. We compute changes before rounding. Rankings count each checkpoint separately. [Context](context.json) gives checkpoint revisions for the comparison models.
- [Policy](https://github.com/marin-community/marin/blob/f6e7bcf5432c/experiments/evaluation/policy/versions/marin_2026_12_10/README.md) and [benchmark code](https://github.com/marin-community/marin/tree/f6e7bcf5432c/experiments/evaluation/benchmarks) describe the common implementation. The [routing](routing.patch), [Nemotron](nemotron.patch) and [thinking](thinking.patch) diffs are independent changes against `f6e7bcf5432c`. Only the first two enter the figure set. A patch alone does not reproduce serving traffic or runtime dependency resolution.
- [Eval Mini](eval_mini.csv) uses separate, fixed subsets and budgets. [Early behavior](mini_behavior.csv) retains benchmark weights and the best of two for ARC. Per benchmark, each item’s score change is multiplied by its normalized weight and 100/23. Gains and losses are positive magnitudes. Subtract losses from gains. Other chat changes and six agent deltas complete the total.
- [Mechanism](mechanism.csv), [eligibility sensitivity](exposure-sensitivity.csv), [repetition](repetition.csv), [IFBench](ifbench-control-pairs.csv) and [MRCR](panel.csv) refer to earlier runs. The MRCR uniform column averages the scores of copying each possible matching answer with the required prefix. [Judge summary](judge-summary.csv) includes an all-runs total. [FACTS](facts.csv) reports parsed labels and sentence coverage independently. [MultiChallenge](thinking.csv) compares the default request with the thinking-off request, which some templates only approximate.
- [Scan coverage](coverage.csv) separates mapped items from the full denominator. A blank count indicates missing coverage. [Public counterparts](material.csv), [agent tests](agent-components.csv) and [possible implementations](code-checks.csv) give counts by outcome. We use a 30% match threshold for test and solution files. [Sources](source-groups.csv) link benchmarks to [coverage ranges](cells.csv) for the five relevant groups. We rounded bounds outward to whole percentages. The unknown group has no estimate. [RL training families](families.csv) and [exclusion counts](lineage.csv) summarize the private training records.
- [Original agent coverage](run-coverage.csv) retains policy scoring and the case sensitivity. [Routed trace summary](trace-summary.csv) uses graded trials only, omitting submission failures the policy scores zero. The round column distinguishes the first evaluation from the rerun. [Isolation study](phase2_3_full_analysis.json) includes arm counts, missingness and task-clustered bootstrap estimates. Its [analysis](analyze_phase2.py) needs Marin and private episode archives.
- [Progress Index](progress_index.csv) is the frozen external input. The CSV links to the model entries. Our Beam checkpoint used NVFP4. The index lists a different repository, so we could not confirm equal precision. The unlisted models do not contribute to correlations.

## How to follow one result

Look up the model and benchmark in [the comparison](provenance.csv) or [the first round](reference.csv). Use `run_label` to find the corresponding entries in the [sampling settings](sampling.csv), [agent deadline counts](episode.csv), [timing summaries](trace-summary.csv) and [review coverage](coverage-joins.csv). Coverage varies across those files. In the thinking experiment, `on_label` and `off_label` identify the two conditions. In [Mini](eval_mini.csv), join `run_label` to `sft_run_label` or `rl_run_label` in the behavior analysis.

The [overlap summary](completed.csv) records which workloads overlapped in the first round. It omits absolute timestamps. [Terminal-Bench](priority-tb.csv) and [OT-TBLite](priority-ot.csv) counts support sensitivity calculations. We’ve omitted the task identifiers and the private interactions that prompted review. Readers can verify the arithmetic but can’t independently adjudicate those cases from this package.

## Scope of public verification

Random labels link a run, checkpoint or benchmark configuration across files in this package. We retained dates in UTC where comparisons depend on them. The original identifiers, times of day, checkpoint locations, model responses and training records remain private.

For tables grouped by outcome, `n` counts the observations in each row. The included scripts check the arithmetic from these counts and reproduce the model scores. Checking the labels against source records, repeating the overlap search, verifying the order of two runs on the same day and regrading individual responses require separate access. The file checksums apply to this export only.
