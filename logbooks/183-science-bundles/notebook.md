---
title: "Can research artifacts yield verifiable science tasks for Marin?"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/183"
related_issues:
  - "https://github.com/marin-community/marin/issues/12117"
  - "https://github.com/marin-community/marin/issues/13028"
research_branch: "codex/183-science-bundles"
marin_base_revision: "74b6df4b2d19f769daad1701bd9ee40654820a2d"
archive_template_revision: "71d46a7fbf0bc4a234bff5c562b60b097151cdf3"
status: active
---

# Can research artifacts yield verifiable science tasks for Marin?

## Question and decision criteria

Would training on checked analyses of papers, data, code and notebooks help a model solve a problem from a new project? First decide whether we can afford a trustworthy evaluation. Reject a check if a plausible shortcut passes or a defensible alternative is marked wrong. Keep source rights, independence of the grader, cost per usable project and transfer to new projects separate.

## Baseline

Compare matching one published result with re-running the method on changed inputs. A task needs an explicit method, units, tolerance, evidence and a way to handle missing information. Reproducing an analysis of the original sample cannot establish generality. No Marin model score exists for this proposed comparison yet.

## Entries

### 2026-12-26 14:39 UTC - Pick the unit of work

Reviewed the 13 starting references in the [task](https://github.com/marin-community/marin-logbooks/issues/183) survey, including both editions of FrontierCS. Searched the primary literature for paper-to-code, scientific workflow synthesis, paper and code conflicts, experimental replication, notebook replay, research decisions and independent validation. Followed references to contemporary controls and training studies. The survey is selective. Numbers in it are author reports.

[ScienceAgentBench, Table 3](https://arxiv.org/pdf/2410.05080) separates valid execution from success. [ReplicationBench, Appendix Table 8](https://arxiv.org/pdf/2510.24591v2) shows why leaving the answer visible confounds a replay. [POSEIDON, §3](https://arxiv.org/pdf/2610.32448) derives different tasks from one workflow. [Paper2ALE, Appendix F](https://arxiv.org/pdf/2612.31191) motivates inspecting the procedure behind a result. Start with a single claim and a family of related tasks. Retain the whole family in one partition. Use whole-paper replication as a later evaluation.

This branch preserves original analysis and source references. It does not distribute the papers, upstream repositories or benchmark samples.

### 2026-12-26 14:46 UTC - Distinguish training from evidence of reproduction

[Survey and seven task types](https://github.com/marin-community/marin-logbooks/issues/183#issuecomment-8095617914). Searched Marin issues and discussions, the blog and logbooks, then checked the live public threads and the [Marin source](https://github.com/marin-community/marin/tree/74b6df4b2d19f769daad1701bd9ee40654820a2d). The mirror had 315,028 chunks with summaries through December 20. Echo was unavailable. Private source archives and raw rollouts were outside this review.

* [Snowball](https://github.com/marin-community/marin-logbooks/issues/134#issuecomment-7779331024) measured PaperBench Code-Dev. [Mochi SFT2](https://github.com/marin-community/marin-logbooks/issues/181) used the related synthetic sources. [The generating code](https://github.com/rdolmedo/synth-data/blob/d1498ae96e77276766eb06f653e2a4a7b3d4d9ef/task_synthesis/paperbench/README.md) records no outcome check. Keep code quality separate from executed research.
* [The science bank](https://github.com/marin-community/marin/issues/12117#issuecomment-7713991249) has recoverable work. [The controls preflight](https://github.com/marin-community/marin/issues/13075#issuecomment-7740884630) found a transport problem. Reconcile controls before new generation.
* [The GPQA analysis](https://github.com/marin-community/marin/issues/13731#issuecomment-7924957351) motivates measuring completion and scientific accuracy separately. Use each study’s own baseline and rerun matched comparisons before attributing gains to one source.
* [The ScienceAgentBench decision](https://github.com/marin-community/marin/issues/11592#issuecomment-7144887987) motivates a small numerical diagnostic before visual evaluation.

The preflight will use openly documented examples independent of those tasks. It can check observability and grading. It cannot establish model transfer or measure a private source’s usable yield.

### 2026-12-26 14:49 UTC - Freeze the pilot before looking at results

[Marin inventory](https://github.com/marin-community/marin-logbooks/issues/183#issuecomment-8095741134). We have public metadata and openly accessible research examples. Do not touch private task banks or promote rows. Three purposefully different tests are feasible on one CPU. All changed inputs will be our own stress tests, separate from reported observations.

1. [Generative Curation, Figure 1](https://github.com/marin-community/generative-curation/tree/fb59f07a469bbaa86e3dd2e2fd7f9db27cfe2556/sections/sec1_intro). Recover seven macro-loss minima from the points cache for dimensions 512, 1536 and 2432 under the stated rounding. Test a copied vector and ignoring the eligibility condition against reordering, adding an excluded better point, and removing the best point per method. A reference should accept an equivalent implementation. This is cache replay only. Check local scalar probes through [Marin's converter](https://github.com/marin-community/marin/blob/74b6df4b2d19f769daad1701bd9ee40654820a2d/experiments/post_training/task_curation/datasets/taskforge.py#L72-L108) and explicit positive, wrong and malformed submissions. No benchmark questions.
2. [Gorman et al., Table 2](https://doi.org/10.1371/journal.pone.0090081.t002). Use the authors’ signed size dimorphism convention for 3 species × 4 traits. Start with recorded sex, measured traits and completed clutches. Compare sample counts with 137, 54, 116 and indices with the table at two decimals. Compare the simplified table and the raw one without the clutch restriction. Test whether sensitivity to a real omission is visible after rounding. Withhold any unresolved publication match from positive training labels. No individuals or raw records published.
3. [GW150914, Fig. 1](https://arxiv.org/pdf/1602.03837#page=2). Estimate the H1 minus L1 arrival time with an independent opposite-polarity cross-correlation over ±40 samples at 4096 Hz, 35–350 Hz, window −150 to +50 ms around the catalog time. Compare sign and approximate scale to 6.9 ms. Use ±1 ms only as a pilot diagnostic, not a scientific uncertainty interval. Try swapping detectors, injecting known time shifts and using off-event windows. Reject lag alone as evidence of a detection. These are sensitivity tests, not a repeat of parameter inference.
4. For each case track which shortcuts an answer-only check rewards, which survive changed inputs and what remains unidentified. Re-run deterministically. No model calls or training. Count three demonstration families at most, zero admissions. Record the actual timing and failures.

Proceed to a separate, blinded evaluation only if the task specification is unambiguous, a valid alternative passes and the selected controls separate. Do not treat an effective hand-built stress test as an estimate of out-of-sample grader error.

### 2026-12-26 14:58 UTC - Two ambiguities worth following up

Ran [the frozen pilot](https://github.com/marin-community/marin-logbooks/blob/90218acbfb3758fc361dc86b9130e5c8d091a992/logbooks/183-science-bundles/replay.py) at `90218acbfb3758fc361dc86b9130e5c8d091a992` twice, with a separate fetch before the second pass. Reproduction details below. Both runs gave the same numerical results.

* In the ML case, both copying seven results and ignoring the dimension filter passed on the original data. Dropping the winner exposed copying. An ineligible new winner exposed an omitted filter. Reordering alone exposed neither. Of 35 [local scalar probes](https://github.com/marin-community/marin-logbooks/blob/90218acbfb3758fc361dc86b9130e5c8d091a992/logbooks/183-science-bundles/native.py), the seven planted wrong answer keys passed all built-in checks we invoked. Correctly filtered answers received zero on those seven. In the absence of independent solution files the converter uses the grader's own reference. This is an internal consistency test. Check a fix using two separate calls to the existing control API, one based on re-parsing the visible question and one using a plausible incorrect answer where the two diverge. Also exercise QUICK with these files only.
* With the penguin clutch filter, the counts 132, 54 and 112 agree with the sums of the paper's training and test partitions for classification. Only the middle count agrees with the separate size index method. Nine of 12 rounded indices agree. Removing the clutch condition changes all 12 exact results, five printed values and no conclusion about which species has the smallest absolute mass index.
* The gravitational-wave timing check returned +30 samples. Exchanging detectors reversed the sign. All four injected displacements moved the estimated delay by the injected amount. Two of 13 off-event windows also fall near the published lag. A lag-only reward would be weak.

**Follow-up chosen after seeing the data.** [R's data manual](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/penguins.html) led to [Kaye, Turner, Gorman, Horst and Presmanes Hill (2025)](https://doi.org/10.5281/zenodo.14902740). Their [notebook](https://github.com/EllaKaye/penguins-datasets-r/blob/42932103400ae0bdf0a3fd7422345c815d247f62/analysis/Gorman_2014_reproduction.Rmd#L63-L145) gives the author-supplied classification split and [explicitly sets aside](https://github.com/EllaKaye/penguins-datasets-r/blob/42932103400ae0bdf0a3fd7422345c815d247f62/analysis/Gorman_2014_reproduction.Rmd#L365-L369) the size dimorphism column. Read only the split numbers as data. Check the row counts after each exclusion. Independently fit the top logistic model per species in [Table 1](https://doi.org/10.1371/journal.pone.0090081.t001) with that split. Compare with 100 reproducible reshuffles of the same sizes, tracking numerical failures. A useful task should distinguish the two tables. Treat this as directed debugging, not blind replication.

QUICK configuration (local fixtures only, reuse the canonical source declaration solely to select the converter). `D` denotes an isolated temporary directory.

```bash
python -m experiments.post_training.task_curation.driver --mode quick --run --source taskforge-kimi-rich-20261207 --input-file tasks.parquet "$D/fixtures1.parquet" --output-root "$D"/quick1 --cache-dir "$D"/cache1
```
