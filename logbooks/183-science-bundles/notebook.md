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

### 2026-12-26 15:01 UTC - Results and decision

[Recommendations before the pilot](https://github.com/marin-community/marin-logbooks/issues/183#issuecomment-8095816938) · [Follow-up source](https://github.com/marin-community/marin-logbooks/tree/f1998b2789c4e97a26207cec7d5b0833997f5522/logbooks/183-science-bundles) · [Earlier source](https://github.com/marin-community/marin-logbooks/tree/90218acbfb3758fc361dc86b9130e5c8d091a992/logbooks/183-science-bundles)

**Why the notebook matters.** [Gorman, Williams and Fraser (2014)](https://doi.org/10.1371/journal.pone.0090081) report two different analyses. The supplementary notebook supplies missing information for one. The counts for the other have a plausible reconciliation, but its values remain partly unresolved. In Adélie, chinstrap and gentoo order, [split.py](split.py) finds the following.

| Filter on the raw release | Adélie | Chinstrap | Gentoo |
|---|---:|---:|---:|
| All observations | 152 | 68 | 124 |
| Completed clutch | 138 | 54 | 116 |
| Also four measured traits | 137 | 54 | 116 |
| Also recorded sex | 132 | 54 | 112 |

The third line matches the index sample sizes. The last line matches the union of the author's classification partitions exactly, including membership. Matching counts cannot establish how the authors treated missing records in an index defined by sex.

* [Table 1](https://doi.org/10.1371/journal.pone.0090081.t001). Use Model 1 per species. Fit logistic regression on the authors' train IDs and classify at 0.5. This independently recovers 39/44, 17/18 and 34/38 correct. It holds model choice fixed. Across 100 sets of random splits of identical sizes (seed 183), only one jointly reproduced all three counts. There were 87 sets with three stable fits. In 13 sets at least one Newton solve hit the condition or iteration limit. Individual matches among stable fits were 16/100, 41/91 and 16/96. This is a split sensitivity analysis with known targets. A match can happen with different IDs, so verify the partition too.
* [Table 2](https://doi.org/10.1371/journal.pone.0090081.t002). [ecology.py](ecology.py) uses exact fractions and separately checks a floating-point formula. After all four filters, Adélie bill length and body mass yield −0.08 and −0.19 versus −0.09 and −0.20 printed. Chinstrap bill depth yields −0.09 versus −0.10. No causal attribution. The simplified file lacks the clutch indicator and has the same multiset of sex and four trait measurements per species as the raw file with the clutch filter omitted. Both give 6/12 matches, versus 9/12 with the filter. Seven rounded entries survive that omission despite changes to all exact values. Retain the discrepancy and require the solver to identify the missing evidence. Do not label all twelve as reproducible.

**Which checks actually detect mistakes?** [Ryan et al.](https://arxiv.org/abs/2612.02061) provide a [selection rule](https://github.com/marin-community/generative-curation/blob/fb59f07a469bbaa86e3dd2e2fd7f9db27cfe2556/sections/sec1_intro/figures.py#L61-L73), points and a [printed registry](https://github.com/marin-community/generative-curation/blob/fb59f07a469bbaa86e3dd2e2fd7f9db27cfe2556/sections/sec1_intro/registry.yaml#L47-L61). [minima.py](minima.py) replays just the minima over 174 points in seven series. Compare a SQLite reduction to sorted eligible values. Reference and alternative share the original observations and rounding convention. No pre-training was repeated.

| Correct minima out of seven | Original | Reverse | Add better excluded run | Drop eligible winner |
|---|---:|---:|---:|---:|
| Filter then sort | 7 | 7 | 7 | 7 |
| Copy original keys | 7 | 7 | 7 | 0 |
| Ignore dimension | 7 | 7 | 0 | 7 |
| Take first | 0 | 1 | 0 | 0 |

[Marin QUICK](https://github.com/marin-community/marin/blob/74b6df4b2d19f769daad1701bd9ee40654820a2d/experiments/post_training/task_curation/README.md#L43-L96) normalized 35/35 local fixtures twice. The manifest records the local SHA-256 override and marks review and verification false. It provides no evidence about the named release. [native.py](native.py) separately checks the same 28 clean and seven deliberately mislabeled scalar fixtures after Parquet serialization and canonical conversion. The built-in reference, empty, perturbed, answer contract and golden checks passed for every fixture. On six submissions per row, every offset and malformed response received zero. The seven deliberately incorrect keys rewarded the unfiltered method and rejected the valid one. The seven bad cases are duplicates of the decoy questions with only the task identity and key changed.

[audit.py](audit.py) uses the visible question and a separate decimal calculation to reconstruct the expected reply. It passed 28/28 clean rows and failed all seven planted keys. A second call used the unfiltered answer only on cases where the value differed. All seven clean decoy cases passed this negative check and all seven planted keys returned a defect. The check knows the template, uses the same stated eligibility rule and was designed after seeing the fault. It cannot catch incorrect premises shared by both methods or establish the frequency of such mistakes in Marin. Blind the next checker to fault types.

**What does a timing match mean?** [strain.py](strain.py) whitens the two records, filters them and maximizes normalized correlation under an opposite-polarity assumption. For [GW150914](https://arxiv.org/pdf/1602.03837#page=2) H1 trails L1 by 30 samples (7.324 ms, correlation 0.675) in this analysis. Swapping channels gives −30. Rolling the filtered H1 series by −8, −4, +4 and +8 samples gives 22, 26, 34 and 38. Recomputing the lag matches all four exact displacements. Always returning the published 6.9 ms rounded to samples matches none, though a ±1 ms check against the shifted targets accepts it once. Of 13 windows centered at integer seconds 17–29, two fall within ±1 ms of 6.9. The largest peak correlation across all 13 windows is 0.258. These nearby windows share a trace and preprocessing. There is no estimate of detection significance or general false positive rate.

## Reproduction instructions

From the research branch at `f1998b2789c4e97a26207cec7d5b0833997f5522` (includes unchanged initial scripts), use a Marin Python 3.12 environment with [Taskcompendium pipeline dependencies](https://github.com/marin-community/marin/blob/74b6df4b2d19f769daad1701bd9ee40654820a2d/lib/taskcompendium/pyproject.toml) and SciPy. Local x86-64 Linux CPU, CPython 3.12.3, NumPy 2.3.5, SciPy 1.17.0, PyArrow 23.0.1 and PyYAML 6.0.3. The runs used an existing environment. Set `V` to its location. Only the two input-fetch commands need public network access once the environment is installed. Keep all outputs outside version control. Do not use diagnostic fixtures as a data release.

```bash
set -eu
D=$(mktemp -d)
T=logbooks/183-science-bundles
V=${V:-"$PWD/.venv"}
export PYTHONPATH="$PWD:$(printf '%s:' "$PWD"/lib/*/src)"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 UV_CACHE_DIR="$D/uv-cache"
pilot_python() {
    uv run --no-project --python "$V/bin/python" python "$@"
}
pilot_python "$T/inputs.py" "$D/fetched"
curl -fsSL --max-time 20 'https://raw.githubusercontent.com/EllaKaye/penguins-datasets-r/42932103400ae0bdf0a3fd7422345c815d247f62/analysis/Gorman_2014_reproduction.Rmd' -o "$D/kaye.Rmd"
pilot_python "$T/replay.py" "$D/fetched" > "$D/replay1.json"
pilot_python "$T/native.py" "$D/fetched" "$D/fixtures1.parquet" > "$D/native1.json"
pilot_python "$T/split.py" "$D/fetched" "$D/kaye.Rmd" > "$D/split1.json"
pilot_python "$T/audit.py" "$D/fixtures1.parquet" > "$D/audit1.json"
pilot_python -m experiments.post_training.task_curation.driver --mode quick --run \
    --source taskforge-kimi-rich-20261207 --input-file tasks.parquet "$D/fixtures1.parquet" \
    --output-root "$D/quick1" --cache-dir "$D/cache1"
cat "$D/"*1.json "$D/quick1/"*/manifest.json
```

Two runs per script, with fresh output paths. [inputs.py](inputs.py) and [split.py](split.py) enforce exact SHA-256 digests. The initial six inputs were staged separately for the first run and fetched again for the repeat. The split notebook was reused. Measured with GNU time, excluding downloads. These are startup-inclusive local wall times. They do not estimate human review or rollout cost.

| Step | Seconds, first and second | SHA-256 of JSON, identical on repeat |
|---|---|---|
| replay | 2.26, 2.03 | `2a98799def7513566e1a1206d437ecb7a4ca8dfce175d4411269fa2084a20192` |
| native | 5.52, 5.66 | `f9ef6ecdaf132d706e69779ebea61a23cbb5def9e3b0cba41e972ec64e1c7cd6` |
| split | 0.63, 0.55 | `eccbb5ad77f446a728c8b36cc52a5e7a3297dbeb51de1c87de953d9853f3e579` |
| audit | 6.11, 5.33 | `55d0a2d0388f2cb86f21f810ccfe841529cee783c83b56e170438a8e5bc20c87` |
| QUICK | 11.64, 11.38 | Compare the manifest fields above. Timestamps and paths vary. |

Local Parquet input digest on both passes was `a4d3dd0c86961084a8a6c4544b265fa18a8e1a094073621a730a79c173784691`. The public branch contains no downloaded bundle, training rows or result dump.

## Sources, permissions and changes

* Ryan, Held, Kotha, Choi, Yang and Liang, [Generative Curation](https://arxiv.org/abs/2612.02061). Reaggregated public point estimates and made synthetic counterexamples. The [code notice](https://github.com/marin-community/generative-curation/blob/fb59f07a469bbaa86e3dd2e2fd7f9db27cfe2556/README.md#license) does not establish permission to train on every input or cached output.
* Gorman, Williams and Fraser, [PLOS ONE 2014, CC Attribution](https://doi.org/10.1371/journal.pone.0090081). Palmer Station Antarctica LTER and K. B. Gorman, [Adélie](https://doi.org/10.6073/pasta/98b16d7d563f265cb52372c8ca99e60f), [gentoo](https://doi.org/10.6073/pasta/7fca67fb28d56ee2ffa3d9370ebda689) and [chinstrap](https://doi.org/10.6073/pasta/c14dfcfada8ea13a17536e73eb6fbe9e) data via Horst, Hill and Gorman, [palmerpenguins, CC0 data](https://github.com/allisonhorst/palmerpenguins/blob/8957207b78d6ccd1b4654a9dd9c9041b657478ab/README.md#additional-data-use-information). See [LTER policy](https://lternet.edu/data-access-policy/). Recomputed summaries with explicit exclusions, independently fit three models and changed splits. Used factual split IDs in the [2025 notebook](https://github.com/EllaKaye/penguins-datasets-r/blob/42932103400ae0bdf0a3fd7422345c815d247f62/analysis/Gorman_2014_reproduction.Rmd) locally. We did not execute upstream analysis scripts.
* GWOSC [GWTC-1, GW150914 v3](https://gwosc.org/eventapi/html/GWTC-1-confident/GW150914/v3/), [data DOI](https://doi.org/10.7935/82H3-HH23), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). R. Abbott et al., [SoftwareX 13 (2021) 100658](https://doi.org/10.1016/j.softx.2021.100658). We used the Gravitational Wave Open Science Center, a service of the LIGO Scientific Collaboration, Virgo Collaboration and KAGRA. See the [full collaboration and funding acknowledgment](https://gwosc.org/acknowledgement/). Credit includes NSF, STFC, MPS, Niedersachsen and ARC for the LIGO/GEO work, EGO, CNRS, INFN, Nikhef and partner institutions for Virgo, and MEXT, JSPS, NRF, MSIT, AS and NSTC for KAGRA. The [GWOSC tutorial](https://gwosc.org/s/events/GW150914/GW150914_tutorial.html) informed preprocessing. Recomputed timing and introduced synthetic shifts using the specified catalog release.

## Final decision

Proceed with a rights and control audit of existing work, then independent recomputation on a small new cohort. Keep the three public examples for development. Reject blanket labels for an entire paper, static answer matching alone, and generation at scale before measuring verification yield. No Marin change proposed for merge yet. The existing control API sufficed for this template. The open questions are how many independent studies survive, whether a second checker can generalize across protocols, what they cost, and whether training helps on unseen studies. No model was evaluated or trained and no task admitted.
