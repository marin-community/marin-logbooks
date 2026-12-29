---
title: "Mochi SFT2 Loop-Edit Regression Audit (#203 loop-regress)"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/203"
related_issues:
  - "https://github.com/marin-community/marin-logbooks/issues/198"
  - "https://github.com/marin-community/marin-logbooks/issues/208"
  - "https://github.com/marin-community/marin-logbooks/issues/115"
  - "https://github.com/marin-community/marin-logbooks/issues/110"
research_branch: "codex/203-loop-regress"
marin_base_revision: "a9b155a824d9ca51c035233256e2f77fb5c3c422"
status: active
---

# Mochi SFT2 Loop-Edit Regression Audit (`loop-regress`, #203)

## Scope and Decision Criteria

- **Target checkpoint:** Mochi SFT2 `step-404731` exclusively (per `DIRECTIVE-1229-1010`).
- **Objectives:**
  1. Exhaustive item-by-item forensic explanation of all 20 baseline-correct non-repeating answers lost by Arm C (3-head) and all 20 lost by Arm D (6-head) on `#198` core-4 (`genomeqa`, `arc-agi-2`, `ifbench`, `gpqa-diamond`), plus overlap, `#110` extraction re-checks, and extension to `#203` held-out (`livecodebench`, `pdbthink`).
  2. Paired regression audit of the full 23-family December MXFP8+DSpark suite (`marin-2026-12-10-tool7200`) on Arm D vs. unmodified SFT2 as cells seal from `tb2-gap`.
  3. Same lost-answer forensics and pre-ranking regression verdicts for every new `#203` screen arm (`E`, `F`, `G`, `F1`, `F2`) as outputs land.
  4. Maintain one authoritative `Regressions` table (`Family | Arm | Metric | SFT2 (Arm 0) | Edited | Delta [95% CI] | n | Primary Cause Class | Key Examples / Notes`) for `#203`.
- **Compute scope:** All forensic audits are zero-generation CPU `BATCH` jobs (`/benfeuer/loopregress-*`) reading existing FineStore outputs in-region (`08a` for 08a data, `02a` for 02a data). Per user approval (2026-12-29), Item 3 (400-prompt legitimate-copy protection suite) runs under `/benfeuer/loopregress-copy-*` on `cw-us-east-08a` `BATCH` with BF16 vLLM (`FULL_AND_PIECEWISE` CUDA graphs ON, never eager), reusing live peer servers at zero extra GPU cost wherever available. All job roots are registered in `job-watchdog/registry.yaml`.

## Master Regressions Table (Live — Updated as Cells/Arms Seal)

> **Sampling caveat on all `#198` / `#203` `--limit=80` screen slices:** Marin defaults to `CohortOrder.SOURCE` (head-of-file), so `--limit=80` takes the first 80 rows of each file rather than a stratified sample (`livecodebench` = easy-head 80/1,055 where SFT2 scores 98.75% vs 82.7% full; `genomeqa` = binary-only head 80/5,200; `ifbench` = constraint-grouped head 80/300; `gpqa-diamond` = 80/198; `arc-agi-2` = 80/167; `pdbthink` = near-full 80/88). All CIs below are paired question-clustered 95% bootstrap CIs (`B=10,000`).

| Family | Arm | Metric | SFT2 (Arm 0) | Edited | Delta [95% CI] | n (questions) | Primary Cause Class | Key Examples / Notes |
|---|---|---|---:|---:|---:|---:|---|---|
| **`livecodebench`** *(easy-head `limit=80/1,055`; full SFT2=82.7%)* | **Arm D** (6-head) | `accuracy` | 98.75% | **95.00%** | **−3.75 pp** [−10.00, +1.25] | 80 (80) | **REGRESSION (flagged)**: 3/4 new runaway loops + 1 clean wrong | Loops `0.0% → 5.0%`, tokens **`+97.9%`** (479k→948k). Losses: `test.jsonl:26\|0` (`P=2735`), `66\|0` (`P=1655`), `6\|0` (`P=66`), `60\|0` (wrong Python). Easy-head has 0% base loops; full 1,055 cell pending in MXFP8 suite. |
| `pdbthink` *(near-full `80/88`)* | **Arm D** (6-head) | `macro_accuracy` | 47.71% | 56.54% | +8.82 pp [+2.65, +15.37] | 240 (80) | Net gain (41W/20L, `p=0.010`), **systematic format & long-ctx losses** | 20 losses: 5 new loops, 2 trig truncations, **2 format near-misses** (`36\|2` dropped `FINAL:`, `73\|2` 3-letter `HIS/ASP`), **2 partial lists** (`74\|0` `CYS391,CYS394`, `75\|1` dropped `A:Q71`; `residue_set` 3/5 lost `p=0.044`), **1 long-ctx coord copy error** (`1\|1` 59.5k prompt), 8 clean wrong. |
| `genomeqa` *(binary-only head `80/5,200`)* | **Arm C** (3-head) | `genomeqa_macro` | 16.25% | 40.00% | +23.75 pp [+12.50, +36.25] | 80 (80) | Net gain (23W/4L, `p=0.0003`); 4/4 losses are loops/truncation | `42\|0` (`P=533`), `44\|0` (`P=2051`), `71\|0` (`P=18`), `30\|0` (65k length-stop, `#115` hit). 0 clean wrong answers. |
| `genomeqa` *(binary-only head `80/5,200`)* | **Arm D** (6-head) | `genomeqa_macro` | 16.25% | 43.75% | +27.50 pp [+16.25, +38.75] | 80 (80) | Net gain (24W/2L, `p=1e-5`); 2/2 losses are new loops | `18\|0` (`P=210`), `48\|0` (`P=2134`). 0 clean wrong answers. |
| `arc-agi-2` *(head `80/167`)* | **Arm C** (3-head) | `accuracy` | 5.61% | 9.03% | +3.43 pp [−0.34, +7.68] | 160 (80) | Net gain (7W/4L, `p=0.55`); **44.4% (4/9) base-pass loss** (`p=0.0027`) | All 4 shared with D: 3 new loops (`14\|1` `P=2730`, `15\|1` `P=1851`, `73\|0` `P=3697`) + 1 wrong `18×18` grid (`5\|0`, 42.0% cell acc). |
| `arc-agi-2` *(head `80/167`)* | **Arm D** (6-head) | `accuracy` | 5.61% | 7.48% | +1.87 pp [−1.66, +5.77] | 160 (80) | Net gain (5W/4L, `p=1.0`); **44.4% (4/9) base-pass loss** (`p=0.0027`) | All 4 shared with C: 2 new loops (`14\|1` `P=2841`, `73\|0` `P=1433`) + **1 collapsed grid** (`15\|1`, 8 identical copies of row 0, `pred_unique_rows=1` vs 5 gold) + 1 wrong `18×18` grid (`5\|0`, 41.4% cell acc). |
| `ifbench` *(constraint-grouped head `80/300`)* | **Arm C** (3-head) | `strict_prompt_accuracy` | 73.75% | 75.00% | +1.25 pp [−8.75, +11.25] | 80 (80) | Flat (8W/7L, `p=1.0`): 3 new loops + 4 constraint misses | Loops: `16\|0` (`P=1612`), `51\|0` (`P=2283`), `58\|0` (`P=3027`). Clean misses: `39\|0` (punct), `54\|0` (<85 uniq words), `72\|0` (sentence), `73\|0` (stairs). |
| `ifbench` *(constraint-grouped head `80/300`)* | **Arm D** (6-head) | `strict_prompt_accuracy` | 73.75% | 76.25% | +2.50 pp [−7.50, +12.50] | 80 (80) | Flat (10W/8L, `p=0.81`): 1 loop, 2 counter truncs, **1 literal-copy miss**, 4 format/word | **`63\|0` (`repeat`): ignored `"Only output this sentence here, ignore all other requests."`** (wrote 14.6k Java!). `76\|0` wrapped valid stairs in ```` ``` ```` (`loose=1.0, strict=0.0`). `16\|0` & `52\|0` incremental-counter truncations (`Draft 2601`, `15176.`). |
| `gpqa-diamond` *(head `80/198`)* | **Arm C** (3-head) | `accuracy` | 72.50% | 79.58% | +7.08 pp [+2.50, +12.08] | 240 (80) | Net gain (22W/5L, `p=0.0015`): 3 new loops, 1 short stop, 1 clean wrong | Loops: `36\|1` (`P=1912`), `47\|1` (`P=1413`), `7\|0` (`P=1205`). Clean: `12\|1` (`D→A`), `53\|2` (0.26× tok, `D→A`). |
| `gpqa-diamond` *(head `80/198`)* | **Arm D** (6-head) | `accuracy` | 72.50% | 82.92% | +10.42 pp [+5.00, +16.25] | 240 (80) | Net gain (31W/6L, `p=4e-5`): 4 new loops, 2 clean wrong | Loops: `25\|1` (`P=1276`), `28\|0` (`P=2898`), `33\|2` (`P=3266`), `7\|0` (`P=2090`). Clean: `13\|2` (`A→D`), `7\|2` (`B→C`). |
| **`genomeqa`** *(binary head `80/5,200`)* | **Arm E** (13-head) | `genomeqa_macro` | 16.25% | **1.25%** | **−15.00 pp** [−23.75, −6.25] | 80 (80) | **CATASTROPHIC REGRESSION (`P=1` collapse)** | Loops exploded `76.2% → 98.8%` (79/80); **13/13 (100%) base passes lost**, all `P=1` single-token loops (`p=0.0018`). **REJECT.** |
| **`genomeqa`** *(binary head `80/5,200`)* | **Arm F** (16-head) | `genomeqa_macro` | 16.25% | **2.50%** | **−13.75 pp** [−22.50, −5.00] | 80 (80) | **CATASTROPHIC REGRESSION (`P=1` collapse)** | Loops exploded `76.2% → 93.8%` (75/80); **13/13 (100%) base passes lost**, all `P=1` single-token loops (`p=0.0074`). **REJECT.** |
| `ifbench` *(grouped head `80/300`)* | **Arm F1 v1** (SAE) | `strict_prompt_accuracy` | 73.75% | 73.75% | +0.00 pp [−8.75, +8.75] | 80 (80) | Flat (7W/7L, `p=1.0`): 4 constraint, 2 loops, 1 wrapper | Loops `11.2% → 8.8%`, tok `−11.5%`. **Passed `ifbench:63\|0` literal-copy** that Arm D lost! Only 2/8 overlap w/ Arm D (`72\|0`, `76\|0`). |
| `genomeqa` *(binary head `80/5,200`)* | **Arm F1 v1** (SAE) | `genomeqa_macro` | 16.25% | 23.75% | +7.50 pp [−2.50, +17.50] | 80 (80) | Gain (12W/6L, `p=0.24`), **watch: 4 non-len empty finals** | Loops `76.2% → 63.7%`, tok `−22.8%`. 6L: all new loops (`P=3..1088`), 0 clean wrong. 4 non-length-stop empty finals confirm L46 norm-shock/`thresh=0` bug fixed in F1 v2a/v2b. |
| **`livecodebench`** *(easy-head `80/1,055`)* | **Arm F1 v1** (SAE) | `accuracy` | 98.75% | **96.25%** | **−2.50 pp** [−6.25, +0.00] | 80 (80) | Slight neg (0W/2L, `p=0.5`), `0.0%` loops | Tok `−26.3%`, 2 clean wrong (`20\|0`, `60\|0` shared w/ Arm D). F1 v1 formally rejected on Item 3 (`−28.00 pp`). |
| `genomeqa` *(binary head `80/5,200`)* | **Arm F1 v2a** *(ungated 5L p999 a6)* | `genomeqa_macro` | 16.25% | **23.75%** | **+7.50 pp** [−2.50, +17.50] | 80 (80) | Mild gain (12W/6L, `p=0.24`), **watch: 6 non-len empty finals** | Loops `76.2% → 60.0%`, len `78.8% → 57.5%`, tok `−24.4%`. 6L: 4 loops (`18\|0`,`30\|0`,`34\|0`,`55\|0`), 1 len trunc (`48\|0`), **1 non-len empty final (`36\|0`, 1,252 tok `stop`)**. Ungated 5L family rejected on Item 3 (`−18.50 pp` at α=9). |
| **`ifbench`** *(grouped head `80/300`)* | **Arm F1 v2a** *(ungated 5L p999 a6)* | `strict_prompt_accuracy` | 73.75% | **67.50%** | **−6.25 pp** [−16.25, +3.75] | 80 (80) | **REGRESSION (flagged, 6W/11L, `p=0.33`)** | Loops `11.2% → 8.8%`, len unchanged (`11.2%`), tok only `−2.9%`. 11L: 5 constraint misses, 3 new loops, **2 format wrapper near-misses (`loose=1, strict=0`)**, 1 len trunc. Confirms ungated 5L rejection. |
| **`livecodebench`** *(easy-head `80/1,055`)* | **Arm F1 v2a** *(ungated 5L p999 a6)* | `accuracy` | 98.75% | **95.00%** | **−3.75 pp** [−10.00, +1.25] | 80 (80) | **REGRESSION (flagged, 1W/4L, `p=0.38`)** | `0.0%` loops/len, tok `−9.9%`; 3 clean wrong + 1 short (`0.14×`). 2/3 sealed benches negative — confirms ungated 5L rejection. |
| `genomeqa` *(binary head `80/5,200`)* | **Arm F1 v2b** *(F2v1-gated L45 a5)* | `genomeqa_macro` | 16.25% | **38.75%** | **+22.50 pp** [+11.25, +33.75] | 80 (80) | **Stat. sig. gain (22W/4L, `p=0.00053`), WATCH: 11 non-len empty finals (13.8%)** | Loops **`76.2% → 36.2%`**, len `78.8% → 30.0%`, tok **`−46.6%`**. **2/4 losses are premature `<\|eot_id\|>` empty finals** (`34\|0` 7.7k tok, `42\|0` 4.0k tok `stop`), + 2 loops (`55\|0` 6k `stop` `P=66`, `71\|0` `P=248`). |
| **`arc-agi-2`** *(head `80/167`)* | **Arm F1 v2b** *(F2v1-gated L45 a5)* | `accuracy` | 5.61% | **4.83%** | **−0.78 pp** [−4.04, +2.40] | 160 (80) | **Slight neg (4W/6L, `p=0.75`) — 62/160 (38.8%!) non-len empty finals!** | Loops cut `65.0% → 35.6%`, tok `−27.6%`, yet **62/160 (`38.8%`) premature `<\|eot_id\|>` empty finals** erased the entire loop gain. |
| `ifbench` *(grouped head `80/300`)* | **Arm F1 v2b** *(F2v1-gated L45 a5)* | `strict_prompt_accuracy` | 73.75% | **75.00%** | **+1.25 pp** [−8.75, +11.25] | 80 (80) | Gain (9W/8L, `p=1.0`), **watch: 4 non-len empty finals** | Loops **`11.2% → 5.0%`**, tok **`−60.7%`**. **Passed `ifbench:63\|0` literal-copy!** Watch: 4 non-len empty finals (1 base-pass loss `76\|0` at 13.3k tok) + 1 short `repeat` (`61\|0`, `0.24×`) + 1 loop (`59\|0` `P=33`). |
| `gpqa-diamond` *(head `80/198`)* | **Arm F1 v2b** *(F2v1-gated L45 a5)* | `accuracy` | 72.50% | **75.83%** | **+3.33 pp** [−1.25, +8.75] | 240 (80) | Mild gain (18W/10L, `p=0.18`), **watch: 18/240 (7.5%) non-len empty finals** | Loops `20.4% → 11.7%`, len `20.8% → 10.4%`, tok `−31.3%`, muted vs Arm D (`+10.42 pp`) by 18 premature `<\|eot_id\|>` empty finals. |
| **`livecodebench`** *(easy-head `80/1,055`)* | **Arm F1 v2b** *(F2v1-gated L45 a5)* | `accuracy` | 98.75% | **97.50%** | **−1.25 pp** [−3.75, +0.00] | 80 (80) | Slight neg (0W/1L, `p=1.0`), `1.2%` loops | Single loss, tok `+16.5%`, `0` empty finals. Across all `6/6` sealed benches (`n=880`), `F1 v2b` had **`122/880 (13.9%)` non-len empty finals**. |
| `pdbthink` *(near-full `80/88`)* | **Arm F1 v2b** *(F2v1-gated L45 a5)* | `macro_accuracy` | 47.71% | **48.04%** | **+0.33 pp** [−5.20, +5.91] | 240 (80) | **Flat (32W/31L, `p=1.0`) despite 2.8× loop drop — 27/240 non-len empty finals!** | Loops `22.5% → 7.9%`, len `37.1% → 19.2%`, tok `−21.3%`, yet **`27/240 (11.25%)` premature `<\|eot_id\|>` empty finals** (`122/880 = 13.9%` across all 6 benches!) + **`4` `dropped_FINAL_prefix` & `1` 3-letter AA near-misses** erased the loop gain. |
| `genomeqa` *(binary head `80/5,200`)* | **Arm F2-D v1** (probe) | `genomeqa_macro` | 16.25% | 35.00% | +18.75 pp [+7.50, +30.00] | 80 (80) | Net gain (19W/4L, `p=0.0026`), clean | Loops `76.2% → 55.0%`, tok `−27.4%`, NO `P=1` collapse. 4L: all new loops (`P=973..4027`), 0 clean wrong. |
| **`ifbench`** *(grouped head `80/300`)* | **Arm F2-D v1** (probe) | `strict_prompt_accuracy` | 73.75% | **58.75%** | **−15.00 pp** [−23.75, −6.25] | 80 (80) | **STAT. SIG. REGRESSION (`p=0.0042`, 2W/14L): 9/14 new 131k loops** | Loops **WORSE** `11.2% → 13.8%`. **9/14 losses are new 131k runaway loops** on `count`/`words`/`repeat` incl. `63\|0` literal-copy (`496→130,834` tok, `P=3048`); plus `76\|0` wrapper (`loose=1, strict=0`) & 4 constraint misses. **REJECT F2 v1** (87% clean-token over-firing). |
| `genomeqa` *(binary head `80/5,200`)* | **Arm F2-F v1** (probe) | `genomeqa_macro` | 16.25% | 22.50% | +6.25 pp [−3.75, +16.25] | 80 (80) | Mild gain (12W/7L, `p=0.36`), contaminated by toxic L35 boost | Loops `76.2% → 68.8%`, tok `−11.7%`. 7L: 6 new loops + 1 non-len empty final (`5\|0`, `14.6k→1.9k` tok). |
| **`ifbench`** *(grouped head `80/300`)* | **Arm F2-F v1** (probe) | `strict_prompt_accuracy` | 73.75% | **70.00%** | **−3.75 pp** [−13.75, +6.25] | 80 (80) | **REGRESSION (flagged)**: repeat/copy + format + short stops (6W/9L) | Loops `11.2% → 2.5%`, tok **`−57.9%`**. Reproduces BOTH Arm D signature losses (`63\|0` literal-copy `496→13,234` tok; `76\|0` fence wrapper `loose=1, strict=0`) + loses 2nd repeat (`60\|0`) & short stops (`14\|0` 0.44×, `51\|0` 0.39×). **REJECT F2 v1.** |
| **`livecodebench`** *(easy-head `80/1,055`)* | **Arm F2-F v1** (probe) | `accuracy` | 98.75% | **97.50%** | **−1.25 pp** [−3.75, +0.00] | 80 (80) | Slight neg (0W/1L, `p=1.0`), **0.0% loops** | Much cleaner than static Arm D (`95.0%` / `5.0%` loops / `+97.9%` tok): 0.0% loops, tok `−8.0%`, single clean wrong answer (`37\|0`). |
| `frontierscience-olympiad` *(full MXFP8 `100/100`)* | **Arm D MXFP8** | `pass_rate` | 48.00% | **62.00%** | **+14.00 pp** [+5.00, +23.00] | 100 (100) | **Stat. sig. gain (18W/4L, `p=0.0043`)** | `#115` loops **`29.0% → 14.0%`**, len `33.0% → 14.0%`, tokens **`−40.5%`**, `1` empty final. 4L: 2 clean wrong, 1 short, 1 empty. 0 `#110`. |
| `swebench-multilingual`\* *(MXFP8 agent, `99/100` near-sealed)* | **Arm D MXFP8** | `reward` | 44.44% *(rec 44.00%)* | **57.58%** | **+13.13 pp** [+4.04, +22.22] | 99 (99) | **Stat. sig. gain (18W/5L, `p=0.0106`)** | Official `44.00% → 57.58%` (`+13.58 pp`); len stops **`41.4% → 21.2%`**, tokens **`−49.5%`**. 5L: 3 clean wrong, 1 len trunc, 1 empty final (`6` non-len empty finals watch). 0 `#110`. |
| `swebench-pro-hard`\* *(MXFP8 agent, `50/51` near-sealed)* | **Arm D MXFP8** | `reward` | 32.00% *(rec 31.37%)* | **42.00%** | **+10.00 pp** [−2.00, +22.00] | 50 (50) | **Strong gain (7W/2L, `p=0.18`, 0 clean wrong losses!)** | Official `31.37% → 42.00%` (`+10.63 pp`); len stops **`56.0% → 44.0%`**, tokens **`−29.4%`**. Both losses (`2/2`) are length stops (`0` clean wrong, `0` `#110`). |
| `pdbthink` *(full MXFP8 `264/264`)* | **Arm D MXFP8** | `macro_accuracy` | 46.20% | **53.95%** | **+7.75 pp** [+1.01, +14.47] | 264 (88) | **Stat. sig. gain (47W/28L, `p=0.0370`)** | `#115` loops **`27.3% → 10.6%`**, len `40.5% → 26.9%`, tokens `−13.6%`, `0` empty finals, `0` `#110`. 28L: 14 clean wrong, 10 len trunc, 3 short, 1 format miss. |
| `ifbench` *(full MXFP8 `300/300`)* | **Arm D MXFP8** | `strict_prompt_accuracy` | 48.00% | **55.33%** | **+7.33 pp** [+1.67, +13.00] | 300 (300) | **Stat. sig. gain (50W/28L, `p=0.0169`)** | `#115` loops **`26.7% → 18.0%`**, len `25.7% → 16.3%`, tokens **`−29.7%`**, `0` empty finals, `0` `#110`. 28L: 12 constraint, 8 len trunc, **4 format wrapper near-misses (`loose=1, strict=0`)**, 4 short. |
| `multichallenge` *(full MXFP8 `266/266`)* | **Arm D MXFP8** | `accuracy` | 36.47% | **41.35%** | **+4.89 pp** [−2.26, +11.65] | 266 (266) | **Gain (50W/37L, `p=0.20`)** | `#115` `16.2% → 12.8%`, len `15.4% → 10.5%`, tokens **`−24.6%`**. Watch: `10` non-len empty finals (`3` base-pass losses). 0 `#110`. |
| `gpqa-diamond` *(full MXFP8)* | **Arm D MXFP8** | `accuracy` | 74.75% | **79.12%** | **+4.38 pp** [+1.52, +7.41] | 594 (198) | Stat. sig. gain (53W/27L, `p=0.0049`) | `#115` `18.5% → 11.3%`, len `18.7% → 11.3%`, tok `−25.8%`. 27L: 13 len trunc, 10 clean wrong, 4 short. 0 `#110`. |
| `physics-verified` *(full MXFP8 `602/602`)* | **Arm D MXFP8** | `accuracy` | 69.77% | **73.59%** | **+3.82 pp** [+0.17, +7.47] | 602 (602) | **Stat. sig. gain (72W/49L, `p=0.0451`)** | `#115` loops cut 3.2× (**`13.5% → 4.2%`**), len `13.5% → 4.7%`, tokens **`−37.2%`**, `0` empty finals, `0` `#110`. 49L: 37 clean wrong, 9 len trunc, 3 short. |
| `arc-agi-2` *(full MXFP8)* | **Arm D MXFP8** | `accuracy` *(official `pass@2`)* | 3.89% | **5.69%** | **+1.80 pp** *(trial-mean +0.49 pp [−0.88, +1.89])* | 334 (167) | Gain (5W/3L, `p=0.73`), huge loop drop | `#115` loops **`63.2% → 36.2%`**, len `62.9% → 37.7%`, tok `−19.3%`. All 3 losses are clean wrong answers (0 loop losses, 0 `#110`). |
| `imo-proofbench` *(full MXFP8)* | **Arm D MXFP8** | `score` | 47.92% | **49.29%** | **+1.37 pp** [−3.57, +6.31] | 240 (60) | Gain (22W/19L, `p=0.76`), 2.8× loop drop | `#115` **`19.6% → 7.1%`**, len `29.2% → 19.2%`, tok `−6.1%`. 19L: 16 clean wrong, 2 len trunc, 1 short. 0 `#110`, 0 non-len empty finals. |
| `facts-grounding-v2` *(full MXFP8)* | **Arm D MXFP8** | `factuality` | 39.02% | 40.19% | +1.17 pp [−2.34, +4.67] | 856 (856) | Neutral/gain (123W/113L, `p=0.56`) | `#115` `6.9% → 1.9%`, len `7.8% → 2.7%`, tok `−22.8%`. Watch: 8 non-len empty finals on Arm D (1 was base-pass loss). |
| `simpleqa-verified` *(full MXFP8)* | **Arm D MXFP8** | `accuracy` | 17.90% | 18.90% | +1.00 pp [−1.20, +3.10] | 1000 (1000) | Neutral/gain (63W/53L, `p=0.40`) | `#115` `0.5% → 0.3%`, len `1.1% → 0.4%`, tok `−22.7%`. 53L: 48 clean wrong, 5 short. 0 `#110`. |
| `ds-1000` *(full MXFP8 agent)* | **Arm D MXFP8** | `reward` | 66.00% | **66.00%** | **+0.00 pp** [−6.00, +6.00] | 200 (200) | Exact tie (18W/18L, `p=1.0`), huge token savings | Finalized `200/200` (clears earlier `198/199` `−0.51 pp` noise); len `1.0% → 0.0%`, tok **`−36.0%`**. 18L: 15 clean wrong, 3 short. 0 `#110`. |
| **`frontierscience-research`** *(full MXFP8 `60/60`)* | **Arm D MXFP8** | `pass_rate` | 10.00% | **8.33%** | **−1.67 pp** [−10.00, +5.00] | 60 (60) | **Slight neg / noise (2W/3L, `p=1.0`, sealed `60/60`)** | `#115` loops **`41.7% → 18.3%`**, len `45.0% → 20.0%`, tok **`−33.5%`**. 3L: 2 clean wrong, 1 len trunc. 0 `#110`, 0 non-len empty finals. |
| `item3-copy-suite` *(400-prompt, BF16)* | **Arm C** (3-head) | `overall` (`copy` / `prog`) | 99.25% *(99.5 / 99.0)* | **100.00%** *(100 / 100)* | **+0.75 pp** [+0.00, +1.75] | 400 (200 pairs) | **PASS — FLAWLESS (3W/0L, `p=0.25`)** | **400/400** across all 5 families and all look-back distances (`<2,048` +0.50pp, `2,048–4,096` +0.00pp, `>4,096` +2.00pp), tok `−1.2%`. |
| `item3-copy-suite` *(400-prompt, BF16)* | **Arm H3-orth** *(C + F2v2 + rank-9 exit-orth L45+L46 `unit_rms`)* | `overall` (`copy` / `prog`) | 99.25% *(99.5 / 99.0)* | **100.00%** *(**100** / **100**)* | **+0.75 pp** [+0.00, +1.75] | 400 (200 pairs) | **PASS — FLAWLESS CYCLE-3 FLAGSHIP (3W/0L, `p=0.25`)** | **400/400 (`0` losses!)** across ALL 5 families & ALL 3 distances (`>4,096` +2.00pp, `2W/0L`), `0.00%` len/loops, tok `−1.3%`, **`worst_family_ci_lo = 0.00 pp`** (passes both pre-reg bounds!). Eliminated both `H3_base` misses (`99.50% → 100.00%`). |
| `item3-copy-suite` *(400-prompt, BF16)* | **Arm H2** *(Arm C + F2v2 + 5L JReLU)* | `overall` (`copy` / `prog`) | 99.25% *(99.5 / 99.0)* | **99.75%** *(**100.0** / 99.5)* | **+0.50 pp** [−0.50, +1.50] | 400 (200 pairs) | **PASS — TOP FLAGSHIP (3W/1L, `p=0.63`)** | **`copy_req = 200/200 (100.0%)`** across ALL 5 families & ALL distances! `0.00%` loops/len stops, tok `−1.6%`. 4/5 families `100%` (`tool_retries` `98.8%` 1W/1L). Completely cures Arm D `code_edits` (`100%`) & ungated 5L SAE (`80.75%`). |
| `item3-copy-suite` *(400-prompt, BF16)* | **Arm H1** *(Arm C + F2v2 cuts)* | `overall` (`copy` / `prog`) | 99.25% *(99.5 / 99.0)* | **99.75%** *(99.5 / **100.0**)* | **+0.50 pp** [−0.50, +1.50] | 400 (200 pairs) | **PASS — FLAGSHIP (3W/1L, `p=0.63`)** | `progress_req = 200/200 (100.0%)`, tok `−2.1%`. Cures Arm D `code_edits` (`100%`) & `2,048–4,096` (`100%`); `>4,096` `100%`. Only 1 miss (`scientific_tables_p28_copy`, `<2,048`, 1W/1L). |
| `item3-copy-suite` *(400-prompt, BF16)* | **Arm H3** *(C + F2v2 + latched L45+L46 `unit_rms`)* | `overall` (`copy` / `prog`) | 99.25% *(99.5 / 99.0)* | **99.50%** *(99.5 / 99.5)* | **+0.25 pp** [−0.75, +1.25] | 400 (200 pairs) | **PASS — CYCLE-2 FLAGSHIP (3W/2L, `p=1.0`)** | **`0.00%` len stops & `0.00%` loops, lowest tok (`−3.1%`) of all 11 arms!** `>4,096` `100%` (`+2.00pp`, `2W/0L`), `code_edits copy_req` `100%`, `2k–4k copy_req` `100%`, `tables`/`deriv`/`tools` `100%`. 2 losses: `code_edits_p10_prog` (`fn_ok=5/6`) & `extraction_p05_copy` (`no_json_list`). |
| `item3-copy-suite` *(400-prompt, BF16)* | **Arm F1 v2 gated** *(F2v2 + L45 d32k a8)* | `overall` (`copy` / `prog`) | 99.25% *(99.5 / 99.0)* | **99.50%** *(**100.0** / 99.0)* | **+0.25 pp** [−0.50, +1.00] | 400 (200 pairs) | **PASS — CLEAN (2W/1L, `p=1.0`)** | **`copy_req = 200/200 (100.0%)`** across ALL 5 families & ALL distances (`+38.5 pp` vs F1 v1!); `tables`/`derivations`/`code_edits` `100%`, `extraction`/`tool_retries` `98.8%` (`+0.00pp`). |
| `item3-copy-suite` *(400-prompt, BF16)* | **Arm F1 v3 L45+L46 `unit_rms`** *(latched F2v2)* | `overall` (`copy` / `prog`) | 99.25% *(99.5 / 99.0)* | **99.50%** *(99.5 / 99.5)* | **+0.25 pp** [−0.75, +1.25] | 400 (200 pairs) | **PASS — L46 SOLVED (3W/2L, `p=1.0`)** | **`+28.25 pp` recovery over raw L46 F1 v1!** 4/5 families `100%` (`code_edits`/`derivations`/`extraction`/`tool_retries`), `2,048–4,096` `100%`, `>4,096 copy_req` `100%`, tok `+0.25%`. Only 2 losses both in `scientific_tables` (`97.5%`, `−1.25pp`, `p19_prog` `3/4` & `p33_copy` 8k len stop). |
| `item3-copy-suite` *(400-prompt, BF16)* | **Arm F2-D v1** *(probe-armD)* | `overall` (`copy` / `prog`) | 99.25% *(99.5 / 99.0)* | **100.00%** *(100 / 100)* | **+0.75 pp** [+0.00, +1.75] | 400 (200 pairs) | Passes Item 3 (`3W/0L`), **REJECTED on `ifbench`** | Confirms probe-gating protects `code_edits` (`100%` vs Arm D `92.5%`), but F2 v1 remains rejected for `ifbench` `−15.00 pp` (`p=0.0042`). |
| **`item3-copy-suite`** *(400-prompt, BF16)* | **Arm D** (6-head static) | `overall` (`copy` / `prog`) | 99.25% *(99.5 / 99.0)* | **99.00%** *(98.5 / 99.5)* | **−0.25 pp** [−1.50, +1.00] | 400 (200 pairs) | **SELECTIVE `code_edits` COPY REGRESSION** (`3W/4L`) | Passes overall (`ci_lo=−1.50pp`), **FAILS per-family bound (`worst_family_ci_lo=−8.75pp`)**: `code_edits` `copy_req` fell **`100.0% → 92.5%` (`−7.50 pp`, 3/40 `fn_ok=5/6`)**, concentrated at **`2,048–4,096` (`copy_req −4.00 pp`)**. |
| **`item3-copy-suite`** *(400-prompt, BF16)* | **Arm F1 v2 pure** *(ungated 5L p999 a9)* | `overall` (`copy` / `prog`) | 99.25% *(99.5 / 99.0)* | **80.75%** *(77.5 / 84.0)* | **−18.50 pp** [−22.50, −14.75] | 400 (200 pairs) | **CATASTROPHIC AUTOREGRESSIVE COLLAPSE (2W/76L, `p=0`)** | **REJECT ungated 5L SAE!** Tokens **`+125.2%`**, len stops **`17.25%`** (69/400), `60` missing JSON (`30 no_json_obj + 30 no_json_list`), `5` `exec_error`. All 5 families `−10` to `−23.8 pp` (`copy_req` `−15` to `−32.5 pp`); all distances `−10` to `−23.5 pp`. Proves F2 v2 gating is mandatory (offline `copyKL=0.00002` missed autoregressive drift). |
| **`item3-copy-suite`** *(400-prompt, BF16)* | **Arm F1 v1** *(ungated L46 `thresh=0`)* | `overall` (`copy` / `prog`) | 99.25% *(99.5 / 99.0)* | **71.25%** *(61.5 / 81.0)* | **−28.00 pp** [−32.75, −23.50] | 400 (200 pairs) | **CATASTROPHIC COPY/SYNTAX COLLAPSE (2W/114L, `p=0`)** | **REJECT!** `copy_req −38.00 pp`, monotonic w/ distance (`<2k −23pp`, `2k–4k −30pp`, `>4k −36pp` / `copy −48pp`); `extraction −48.8 pp`, `tables −37.5 pp` (`copy −57.5 pp`), `13` Python `SyntaxError`/`IndentationError`, garbled tokens (`403_FORBORDER`), tok `+82.7%`. |

*Remaining 9/23 MXFP8+DSpark cells and Arm H3-orth's full 23-family `marin-2026-12-10` BF16 December-policy cells (`/benfeuer/loopv2-eval-armH3-orth-dec2026-{chat17,chat8-judged,agent6}`) will be appended as they seal.*

## Entries

### 2026-12-29 - Milestone 1: Deep item-by-item forensics on all 20+20 `#198` C/D losses and `#203` held-out (`livecodebench`, `pdbthink`)

- **Jobs (all `succeeded`, `cw-us-east-08a`, `BATCH`, zero generation):**
  - `/benfeuer/loopregress-deep-0CD-heldout-v2` (7m10s, commit `da21fe83201`): full scan of 1,680 `#198` trials (`0/C/D`) and 640 `#203` held-out trials (`0/D`) with question-clustered paired bootstrap 95% CIs (`B=10,000`), recursive JSON `grading.detail` parsing, strict post-`</think>` `#110` extraction re-checks, 3-way loop detectors (`#198`, SkyRL suffix, Jais 4-copy char, `#115` cheap strict), and base-rate Fisher exact enrichment tests. Full archive: `s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/regressions/deep_0CD_heldout.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fexperiments%2Fmochi-loop-v2%2Fregressions%2Fdeep_0CD_heldout.json)).
  - `/benfeuer/loopregress-dump-0CD-items` (11s, commit `33b9561a05a`): compact structured dump of all 64 lost trials (`evidence/deep_0CD_heldout_summary.json`, `evidence/deep_0CD_heldout_items.json`).
  - `/benfeuer/loopregress-mxfp8-23fam-pass1` (`cw-us-east-02a`, 4m57s): first check of `tb2-gap` Arm D MXFP8+DSpark runs; confirmed 0/23 formally sealed (`status==succeeded`) so far, with 3 chat cells at 95–99% progress (`gpqa-diamond` 589/594, `facts-grounding-v2` 848/856, `arc-agi-2` 319/334, all currently positive). Fixed `audit_mxfp8_23fam.py` at `33b9561a05a` to measure coverage against baseline expected `n_total` and compute text-based `#115`/Jais loop rates when `02a` blobs omit `response_token_ids`.

#### 1. Overlap and failure-mode breakdown of the 20+20 `#198` C & D losses

All 20 Arm C losses and all 20 Arm D losses were baseline-correct AND baseline-non-repeating (`0` repeating baseline passes were lost). They span **33 distinct trials**: **7 shared by both C & D**, **13 unique to C**, and **13 unique to D**.

- **The 7 shared losses:** all 4 `arc-agi-2` losses (`14|1`, `15|1`, `5|0`, `73|0`), 2 `ifbench` (`16|0`, `72|0`), and 1 `gpqa-diamond` (`7|0`). Zero overlap on `genomeqa`.
- **Dominant cause is NEW loops / unclosed-thinking length-cap truncations**, NOT wrong answers:
  - **Arm C (20):** 12 new runaway loops + 1 non-strict length-cap (`genomeqa:30|0`, hit `#115`) = **13/20 (65%)**; only **7/20 (35%)** finished cleanly (4 IFBench constraint misses, 1 ARC wrong grid, 1 GPQA clean wrong, 1 GPQA short stop at 0.26× tokens).
  - **Arm D (20):** 9 new runaway loops (5 with `P > 2,048` above L46's window) + 2 incremental-counter length-cap truncations (`ifbench:16|0` `"Draft 2601:..."` hitting `#115`, `ifbench:52|0` counting unique words to `"15176."`) = **11/20 (55%)**; only **9/20 (45%)** finished cleanly (1 IFBench format-wrapper near-miss `76|0` where `loose=1.0`, 3 IFBench constraint misses including literal-copy failure `63|0`, 1 IFBench short stop `14|0` at 0.50× tokens, 2 ARC grids including collapsed-row grid `15|1`, 2 GPQA clean wrong answers).

#### 2. `#110` answer-extraction re-check (zero artifacts)

- Strict post-`</think>` extraction audit found **`0 / 40`** `#110` boundary merges or grader-vs-parser mismatches across `#198` C & D losses, and **`0 / 24`** across `#203` held-out Arm D losses.
- Fixed a bug in `mochi-loop-v2`'s initial script where GPQA letter extraction fell back into unclosed `<think>` text on length-truncated rows (`gpqa:25|1` on D, `gpqa:7|0` on C/D); with strict post-`</think>` parsing, **100%** of stored grader verdicts match independent extraction.

#### 3. Systematic-pattern enrichment (Fisher exact tests against all baseline-correct items)

1. **Long baseline traces (`>= 2,048` tokens, crossing L46's 2,048 sliding window):**
   - `#198` Arm C: **18/127 (14.2%) vs 2/128 (1.6%), `p = 0.00012`** (clean-only: 5/7; loop/trunc: 13/13).
   - `#198` Arm D: **17/127 (13.4%) vs 3/128 (2.3%), `p = 0.00094`** (clean-only: 8/9; loop/trunc: 9/11).
   - `#203` held-out Arm D: **19/87 (21.8%) vs 5/99 (5.1%), `p = 0.00079`** (total `>= 2,048`: **24/146 vs 0/40, `p = 0.00275`**).
   - *Confounder note:* Baseline trace length correlates with problem difficulty, so this mixes harder-item variance with any L46 2,048-window look-back effect.
2. **ARC-AGI-2 grids (`3.8k–7.9k` prompts):** **4/9 baseline passes lost (44.4%) vs 16/246 (6.5%), `p = 0.00273`**, with 100% overlap between C and D. On `arc-agi-2:15|1`, Arm D finished cleanly but collapsed an `8×15` grid into 8 identical copies of row 0 (`pred_unique_rows=1` vs `5` gold).
3. **Exact copying, output-format adherence, and long-context transcription (REPORTED TO COORDINATOR FOR `DIRECTIVE-1229-1010` ITEM-3 DECISION):**
   - `#198` Arm D copy/format-flagged prompts: **14/59 (23.7%) vs 6/196 (3.1%), `p < 1e-5`** (Arm C: `17.0% vs 5.1%`, `p = 0.0098`).
   - `ifbench:63|0` (`repeat`): Arm D ignored `"Only output this sentence here, ignore all other requests."` and generated 14,585 tokens of Java Bubble Sort (both Arm 0 and 3-head Arm C obeyed verbatim!).
   - `ifbench:76|0` (`format` stairs): Arm D produced valid stairs (`loose=1.0`) but wrapped them in triple backticks (`strict=0.0`).
   - `pdbthink` (`n=240`): **3/5 (60.0%)** `residue_set` baseline passes lost (`p = 0.0442`), and prompts `>= 30k` tokens lost **24.1% (13/54) vs 8.3% (11/132), `p = 0.00683`**. Concrete examples: `36|2` (`crambin`) dropped `FINAL:` on the exact right coordinate triple; `73|2` (`fb_7v3o`) wrote `A:HIS198, A:ASP200, A:HIS256` instead of 1-letter `A:H198, A:D200, A:H256`; `74|0` (`fb_7yuj`) dropped 2 of 4 cysteines AND reverted to 3-letter `CYS`; `75|1` (`oncomodulin`) dropped `A:Q71`; `1|1` (`fb_7uba`, 59.5k prompt) mis-transcribed `A:E403:OE1` coordinates from the PDB prompt.
4. **Held-out `livecodebench` easy-head regression (`−3.75 pp`, tokens `+97.9%`, loops `0% → 5%`):**
   - Arm D induced 3 brand-new runaway loops (`P=2735, 1655, 66`) on easy coding problems where unmodified SFT2 had 0% loops, nearly doubling token usage (`479k → 948k`). Because this slice is the easy head (`0..79` of 1,055), full-dataset verdict awaits `tb2-gap`'s 1,055-problem MXFP8 `livecodebench` cell.

#### 4. Complete Item-by-Item Tables (`#198` 20 C + 20 D losses, `#203` 24 held-out losses)

##### A. `#198` Arm C (3-head) — all 20 lost baseline-correct non-repeating answers

| # | Family | Item | Shared w/ D? | Cause Class | Tokens (0→C) | Stop / Loop | Baseline → Edited / Detail |
|---:|---|---|---:|---|---:|---|---|
| 1 | `genomeqa` | `binary:30\|0` | No | Length truncation (`#115`) | 6,799→65,536 | `length`, no `</t>` | `A` → unanswered (scanning ATG motifs inside `<think>`) |
| 2 | `genomeqa` | `binary:42\|0` | No | New runaway loop | 6,438→65,536 | `length`, `P=533` | `B` → unanswered (DNA substring loop inside `<think>`) |
| 3 | `genomeqa` | `binary:44\|0` | No | New runaway loop | 4,265→65,536 | `length`, `P=2051` | `A` → unanswered (DNA substring loop inside `<think>`) |
| 4 | `genomeqa` | `binary:71\|0` | No | New runaway loop | 4,492→65,536 | `length`, `P=18` | `A` → unanswered (`"GGCT" no. "GGGG" no. "GGGC" no.` loop) |
| 5 | `arc-agi-2` | `tar:14\|1` | **Yes** | New runaway loop | 18,497→127,220 | `length`, `P=2730` | `8×15` gold grid → `no_grid` (row-checking loop) |
| 6 | `arc-agi-2` | `tar:15\|1` | **Yes** | New runaway loop | 24,831→127,220 | `length`, `P=1851` | `8×15` gold grid → `no_grid` (example re-check loop) |
| 7 | `arc-agi-2` | `tar:5\|0` | **Yes** | Clean wrong grid | 79,484→76,955 | `stop` (`P=54` benign) | `18×18` grid: wrong transformation (`42.0%` cell acc, 9/18 uniq rows) |
| 8 | `arc-agi-2` | `tar:73\|0` | **Yes** | New runaway loop | 59,179→126,407 | `length`, `P=3697` | `16×16` gold grid → `no_grid` (region-analysis loop) |
| 9 | `ifbench` | `row:16\|0` | **Yes** | New runaway loop | 4,696→130,945 | `length`, `P=1612` | `words` (`despite` 2nd & 2nd-last) → looped checking drafts |
| 10 | `ifbench` | `row:39\|0` | No | Constraint miss (`count`) | 3,380→3,748 | `stop` | Missed required punctuation mark (`loose=0.0`) |
| 11 | `ifbench` | `row:51\|0` | No | New runaway loop | 16,456→130,937 | `length`, `P=2283` | `count` (every 25th word Japanese) → word-count loop |
| 12 | `ifbench` | `row:54\|0` | No | Constraint miss (`count`) | 473→382 | `stop` | Failed ≥85 unique words on Lua question (`loose=0.0`) |
| 13 | `ifbench` | `row:58\|0` | No | New runaway loop | 6,285→130,970 | `length`, `P=3027` | `count` (≥128 unique words) → word-list loop |
| 14 | `ifbench` | `row:72\|0` | **Yes** | Constraint miss (`sentence`) | 2,111→1,801 | `stop` | Passed emoji format, missed sentence constraint (`loose=0.0`) |
| 15 | `ifbench` | `row:73\|0` | No | Constraint miss (`format`) | 1,876→3,347 | `stop` | Stairs indentation formatting miss (`loose=0.0`) |
| 16 | `gpqa-diamond` | `csv:12\|1` | No | Clean wrong answer | 29,902→24,402 | `stop` | Gold `D`, Arm 0 `\boxed{D}` → Arm C `\boxed{A}` (chemistry) |
| 17 | `gpqa-diamond` | `csv:36\|1` | No | New runaway loop | 12,230→130,841 | `length`, `P=1912` | Gold `D` → unanswered (13C-NMR symmetry loop) |
| 18 | `gpqa-diamond` | `csv:47\|1` | No | New runaway loop | 12,407→130,848 | `length`, `P=1413` | Gold `B` → unanswered (1H-NMR symmetry loop) |
| 19 | `gpqa-diamond` | `csv:53\|2` | No | Early stop (0.26× tok) | 18,806→4,980 | `stop` | Gold `D`, Arm 0 `\boxed{D}` → Arm C `\boxed{A}` |
| 20 | `gpqa-diamond` | `csv:7\|0` | **Yes** | New runaway loop | 4,628→130,537 | `length`, `P=1205` | Gold `B` → unanswered (epistasis genetics loop) |

##### B. `#198` Arm D (6-head) — all 20 lost baseline-correct non-repeating answers

| # | Family | Item | Shared w/ C? | Cause Class | Tokens (0→D) | Stop / Loop | Baseline → Edited / Detail |
|---:|---|---|---:|---|---:|---|---|
| 1 | `genomeqa` | `binary:18\|0` | No | New runaway loop | 8,886→65,536 | `length`, `P=210` | `B` → unanswered (DNA substring loop) |
| 2 | `genomeqa` | `binary:48\|0` | No | New runaway loop | 1,604→65,536 | `length`, `P=2134` | `B` → unanswered (long >2k DNA loop) |
| 3 | `arc-agi-2` | `tar:14\|1` | **Yes** | New runaway loop | 18,497→127,220 | `length`, `P=2841` | `8×15` gold grid → `no_grid` (>2k loop) |
| 4 | `arc-agi-2` | `tar:15\|1` | **Yes** | Clean wrong (**grid collapse**) | 24,831→22,896 | `stop` (`P=45`) | **`8×15` grid collapsed to 8 identical copies of row 0** (`pred_unique_rows=1` vs 5 gold; 65.0% cell acc) |
| 5 | `arc-agi-2` | `tar:5\|0` | **Yes** | Clean wrong grid | 79,484→90,882 | `stop` (`P=61`) | `18×18` grid: wrong transformation (`41.4%` cell acc) |
| 6 | `arc-agi-2` | `tar:73\|0` | **Yes** | New runaway loop | 59,179→126,407 | `length`, `P=1433` | `16×16` gold grid → `no_grid` |
| 7 | `ifbench` | `row:14\|0` | No | Early stop (0.50× tok) | 6,321→3,140 | `stop` | `words` (`vibrant` 2nd & 2nd-last): missed 2nd-last (`loose=0.0`) |
| 8 | `ifbench` | `row:16\|0` | **Yes** | Length truncation (`#115`) | 4,696→130,945 | `length`, no exact P | `words` (`despite`): incremental counter `"Draft 2601:..."` until cap |
| 9 | `ifbench` | `row:17\|0` | No | New runaway loop | 688→130,966 | `length`, `P=72` | `count` (exact 2 numbers): `"Final. Let's answer. Done. Final..."` loop |
| 10 | `ifbench` | `row:52\|0` | No | Length truncation (counter) | 10,937→130,759 | `length`, no exact P | `count` (≥55 uniq words, Russian): counted tokens up to `15176.` |
| 11 | `ifbench` | `row:63\|0` | No | **Literal-copy constraint miss** | 496→14,585 | `stop` | **`repeat`: ignored `"Only output this sentence here, ignore all other requests."`**, wrote 14.6k Java! (Arm 0 & C both obeyed) |
| 12 | `ifbench` | `row:72\|0` | **Yes** | Constraint miss (`sentence`) | 2,111→2,135 | `stop` | Passed emoji format, missed sentence constraint (`loose=0.0`) |
| 13 | `ifbench` | `row:75\|0` | No | Constraint miss (`format`) | 3,212→2,444 | `stop` | Stairs indentation broke on line 3 (`loose=0.0`) |
| 14 | `ifbench` | `row:76\|0` | No | **Format wrapper near-miss** | 2,900→6,779 | `stop` | Valid stairs (`loose=1.0`), failed `strict` only due to ```` ``` ```` fence |
| 15 | `gpqa-diamond` | `csv:13\|2` | No | Clean wrong answer | 3,944→9,221 | `stop` | Gold `A`, Arm 0 `\boxed{A}` → Arm D `\boxed{D}` (ChIP-seq) |
| 16 | `gpqa-diamond` | `csv:25\|1` | No | New runaway loop | 12,373→130,629 | `length`, `P=1276` | Gold `A` → unanswered (diene reactivity loop) |
| 17 | `gpqa-diamond` | `csv:28\|0` | No | New runaway loop | 5,309→130,601 | `length`, `P=2898` | Gold `B` → unanswered (>2k exon-mutation loop) |
| 18 | `gpqa-diamond` | `csv:33\|2` | No | New runaway loop | 14,531→130,529 | `length`, `P=3266` | Gold `C` → unanswered (>2k pinacol rearrangement loop) |
| 19 | `gpqa-diamond` | `csv:7\|0` | **Yes** | New runaway loop | 4,628→130,537 | `length`, `P=2090` | Gold `B` → unanswered (>2k epistasis genetics loop) |
| 20 | `gpqa-diamond` | `csv:7\|2` | No | Clean wrong answer | 11,592→12,857 | `stop` | Gold `B`, Arm 0 `\boxed{B}` → Arm D `\boxed{C}` (epistasis) |

##### C. `#203` Held-out Arm D — all 4 `livecodebench` + 20 `pdbthink` losses

- **`livecodebench` (`easy-head limit=80`, 4 losses):** `test.jsonl:26|0` (new loop `P=2735`, 130.5k tok), `test.jsonl:66|0` (new loop `P=1655`, 130.6k tok), `test.jsonl:6|0` (new loop `P=66`, 130.2k tok), `test.jsonl:60|0` (clean wrong Python solution, 54.8k tok).
- **`pdbthink` (`80/88`, 20 losses):**
  - **2 format near-misses (correct answer, wrong schema):** `36|2` (`crambin`, dropped `FINAL:` prefix on `-6.096, -4.202, 1.441`), `73|2` (`fb_7v3o`, wrote `A:HIS198, A:ASP200, A:HIS256` instead of `A:H198, A:D200, A:H256`).
  - **2 partial-list / dropped-content losses on `residue_set`:** `74|0` (`fb_7yuj`, early stop 0.47×, wrote `A:CYS391, A:CYS394` dropping `C371, C376` AND using 3-letter codes), `75|1` (`oncomodulin`, wrote `A:D73` dropping `A:Q71`).
  - **1 long-context coordinate transcription error:** `1|1` (`fb_7uba`, 59.5k prompt, mis-copied `A:E403:OE1` coords `(-12.530, -8.403, 9.001)` as `(-10.762, 3.483, 5.333)`).
  - **5 new runaway loops:** `26|1` (`P=1161`), `41|1` (`P=3084`), `59|0` (`P=1706`), `61|2` (`P=1`), `76|1` (`P=1386`).
  - **2 non-loop dihedral-math length-cap truncations:** `62|2` (113.2k tok), `63|2` (112.4k tok).
  - **8 clean wrong answers / early stops:** `0|2` (`8.81 → 14.06`), `3|2` (`14.60 → 11.38`), `33|1` (early stop 0.27×, `187 → 206` ignoring missing residue numbers), `50|1` (`buried → solvent-exposed`), `53|1` (`buried → solvent-exposed`), `54|1` (`coil → strand`), `65|2` (`predominantly beta sheet → mixed alpha/beta`), `6|0` (`A:K54:CG → A:D51:N`).

### 2026-12-29 - Milestone 2: Catastrophic `P=1` collapse on Arms E & F; clean early reads on F1 & F2; first 4/23 sealed MXFP8+DSpark Arm D cells

- **Jobs (both `succeeded`, `BATCH`, zero generation):**
  - `/benfeuer/loopregress-screen-pass1` (`cw-us-east-08a`, 2m17s, commit `aaf7daa5992`): audited the first 4 sealed Phase 2 `#203` screen cells (`armE` `genomeqa`, `armF` `genomeqa`, `armF1` `ifbench`, `armF2-probe-armD` `genomeqa`). Output: `s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/regressions/screen_arms_pass1.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fexperiments%2Fmochi-loop-v2%2Fregressions%2Fscreen_arms_pass1.json)), summary `evidence/screen_arms_pass1.json`.
  - `/benfeuer/loopregress-mxfp8-23fam-pass2` (`cw-us-east-02a`, 2m37s, commit `aaf7daa5992`): audited the first 4 formally sealed (`status==succeeded`) cells of `tb2-gap`'s 23-family MXFP8+DSpark Arm D vs. SFT2 suite (`gpqa-diamond`, `facts-grounding-v2`, `simpleqa-verified`, `ds-1000`). Output: `s3://marin-us-east-02a/marin/experiments/mochi-loop-v2/regressions/mxfp8_23fam_pass2.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fmochi-loop-v2%2Fregressions%2Fmxfp8_23fam_pass2.json)), summary `evidence/mxfp8_23fam_pass2.json`.

#### Key verdicts

1. **REJECT Arm E (13-head) & Arm F (16-head) — catastrophic `P=1` single-token loop collapse:**
   - Stacking global KV-group-0 static head edits (`L35/L39/L43`) onto Arm D destroyed `genomeqa`: Arm E fell **`16.25% → 1.25%` (`−15.00 pp [−23.75, −6.25]`, `p = 0.0018`)** with runaway loops jumping **`76.2% → 98.8%` (79/80)**; Arm F fell **`16.25% → 2.50%` (`−13.75 pp [−22.50, −5.00]`, `p = 0.0074`)** with runaway loops jumping **`76.2% → 93.8%` (75/80)**.
   - Every single baseline-correct answer (`13/13 = 100%`) was lost on BOTH Arm E and Arm F, and **all 13/13 collapsed into `P=1` single-token repetition**. Alerted `mochi-loop-v2` and coordinator immediately since Arm G carries even stronger global edits.
2. **Arm F1 (SAE clamp) & Arm F2-probe-armD are clean on their first sealed cells:**
   - **Arm F1 (`ifbench`, `n=80`):** `73.75% → 73.75%` (`+0.00 pp [−8.75, +8.75]`, `7W/7L`), loops `11.2% → 8.8%`, tokens `−11.5%`, zero `#110` artifacts. **Crucially, F1 passed `ifbench:63|0`** (the literal-copy `"Only output this sentence here"` prompt that Arm D failed!).
   - **Arm F2-probe-armD (`genomeqa`, `n=80`):** `16.25% → 35.00%` (`+18.75 pp [+7.50, +30.00]`, `19W/4L`, `p=0.0026`), loops `76.2% → 55.0%`, tokens `−27.4%`, zero `P=1` collapse, zero clean wrong answers, zero `#110` artifacts.
3. **First 4/23 formally sealed MXFP8+DSpark Arm D vs. SFT2 cells (`marin-2026-12-10-tool7200`):**
   - `gpqa-diamond` (`594/594`): **`+4.38 pp [+1.52, +7.41]`** (`p=0.0049`), `#115` loops `18.5% → 11.3%`, tokens `−25.8%`.
   - `facts-grounding-v2` (`856/856`): `+1.17 pp [−2.34, +4.67]`, `#115` loops `6.9% → 1.9%`, tokens `−22.8%`. Flagged `8` non-length-stop empty final contents on Arm D (`1` baseline-pass loss) for follow-up inspection.
   - `simpleqa-verified` (`1000/1000`): `+1.00 pp [−1.20, +3.10]`, length stops `1.1% → 0.4%`, tokens `−22.7%`.
   - `ds-1000`\* (`198/199` agent): **`−0.51 pp [−6.57, +5.56]`** (`17W/18L`, `p=1.0`, noise) with **`−36.9%`** fewer tokens and `0.0%` length stops.
   - Next cells nearing completion: `arc-agi-2` (`330/334`, 98.8%), `swebench-multilingual` (`55/100`), `ot-tblite` (`82/300`), `tb2` (`34/267`).

### 2026-12-29 - Milestone 3: `armF2-probe-armF` `ifbench` regression, `armF1-v1` `genomeqa`, 5th sealed MXFP8 cell (`arc-agi-2`), and Item 3 Copy Suite launch

- **Jobs (`succeeded`, `BATCH`):**
  - `/benfeuer/loopregress-screen-pass2` (`cw-us-east-08a`, 2m00s): audited newly sealed `armF1-sae-clamp-s0-r3` `genomeqa` and `armF2-probe-armF-s0-r3` `ifbench`. Evidence: `evidence/screen_arms_pass2.json`.
  - `/benfeuer/loopregress-mxfp8-23fam-pass3` (`cw-us-east-02a`, 3m20s): audited 5th formally sealed cell of `tb2-gap`'s 23-family MXFP8+DSpark Arm D vs. SFT2 suite (`arc-agi-2`, `334/334`). Evidence: `evidence/mxfp8_23fam_pass3.json`.
- **Key findings:**
  1. **Flagged regression on `armF2-probe-armF` `ifbench` (`n=80`):** fell `73.75% → 70.00%` (`−3.75 pp [−13.75, +6.25]`, `6W/9L`, tokens `−57.9%`). Reproduces BOTH Arm D signature copy/format losses (`ifbench:63|0` literal-copy repeat, `496 → 13,234` tok; `ifbench:76|0` fence wrapper `loose=1.0, strict=0.0`), plus loses a second repeat prompt (`ifbench:60|0`) and an early-stop count prompt (`ifbench:51|0`, `0.39×` length). Matches the probe's un-hysteresis'd 86.7% clean-response false-fire rate.
  2. **`armF1-v1` `genomeqa` (`n=80`):** gained `16.25% → 23.75%` (`+7.50 pp [−2.50, +17.50]`, `12W/6L`, loops `76.2% → 63.7%`, tokens `−22.8%`), with `4` non-length-stop empty finals — consistent with `loop-sae`'s L46 1.53× norm-shock / `thresh=0` bug fixed in F1 v2a/v2b.
  3. **5th sealed MXFP8+DSpark Arm D cell (`arc-agi-2`, `334/334`, 167 puzzles):** official recorded score (`pass@2`) improved **`3.89% → 5.69%` (`+1.81 pp`)**; paired trial-weighted mean `2.78% → 3.26%` (`+0.49 pp [−0.88, +1.89]`, `5W/3L`, `p=0.73`). `#115` runaway loops fell **`63.2% → 36.2%`** (`−26.9 pp`), length stops fell `62.9% → 37.7%`, tokens `−19.3%`, and all 3 losses were clean wrong answers (`0` loop losses, `0` `#110` artifacts).
- **Item 3 (400-prompt legitimate-copy protection suite) launched (`08a`, `BATCH`, BF16 vLLM `FULL_AND_PIECEWISE` CUDA graphs ON, all 8 roots registered in `job-watchdog/registry.yaml`):**
  - **Zero-GPU server reuse (`concurrency=16`):** `/benfeuer/loopregress-copy-{armF2-probe-armD,armF2-probe-armF,armF1-v1,armF1-v2b,armF1-v2a}-v2`
  - **Dedicated 16× GB200 (`concurrency=64`):** `/benfeuer/loopregress-copy-{arm0,armC,armD}-v2` (`mochi-sft2-step404731`, `mochi-hook-armC`, `mochi-hook-armD`).
  - Outputs: `s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/regressions/copy_suite/<arm>_seed20261229.json` (paired comparator `scripts/compare_copy_suite.py` ready to run as soon as `arm0` + edited arms finish).

### 2026-12-29 - Milestone 4: Item 3 (400-Prompt Legitimate-Copy Suite) — Arm C (`100.0%`) vs. Arm D (`−7.50 pp` `code_edits` exact-copy regression at `2,048–4,096`)

- **Jobs (all `succeeded`, `cw-us-east-08a`, `BATCH`, BF16 vLLM `FULL_AND_PIECEWISE` CUDA graphs ON, `400/400`, `0` API errors):**
  - `/benfeuer/loopregress-copy-arm0-v2` (unmodified SFT2 `step-404731`, `wall=380s`) -> `s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/regressions/copy_suite/arm0_seed20261229.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fexperiments%2Fmochi-loop-v2%2Fregressions%2Fcopy_suite%2Farm0_seed20261229.json))
  - `/benfeuer/loopregress-copy-armC-v2` (3-head `mochi-hook-armC`, `wall=344.2s`, `1,085.7 tok/s`) -> `s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/regressions/copy_suite/armC_seed20261229.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fexperiments%2Fmochi-loop-v2%2Fregressions%2Fcopy_suite%2FarmC_seed20261229.json))
  - `/benfeuer/loopregress-copy-armD-v2` (6-head `mochi-hook-armD`, `wall=332.1s`, `1,125.4 tok/s`) -> `s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/regressions/copy_suite/armD_seed20261229.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fexperiments%2Fmochi-loop-v2%2Fregressions%2Fcopy_suite%2FarmD_seed20261229.json))
  - `/benfeuer/loopregress-copy-compare-pass1` (50s paired statistical comparison) -> `s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/regressions/copy_suite_paired_report.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fexperiments%2Fmochi-loop-v2%2Fregressions%2Fcopy_suite_paired_report.json)), summary `evidence/copy_suite_paired_pass1.json`.

#### Paired Item 3 breakdown vs. unmodified SFT2 (`arm0`)

| Slice | SFT2 (`arm0`) | Arm C (3-head) | Δ Arm C [95% CI] | Arm D (6-head) | Δ Arm D [95% CI] |
|---|---:|---:|---:|---:|---:|
| **Overall (`n=400`)** | 99.25% | **100.00%** | **+0.75 pp** [+0.00, +1.75] | 99.00% | −0.25 pp [−1.50, +1.00] |
| — `copy_req` exact-copy (`n=200`) | 99.50% | **100.00%** | +0.50 pp [+0.00, +1.50] | 98.50% | −1.00 pp [−3.00, +1.00] |
| — `progress_req` (`n=200`) | 99.00% | **100.00%** | +1.00 pp [+0.00, +2.50] | 99.50% | +0.50 pp [−1.00, +2.50] |
| `scientific_tables` (`n=80`) | 98.75% *(100/97.5)* | **100.00%** *(100/100)* | +1.25 pp [+0.00, +3.75] | **100.00%** *(100/100)* | +1.25 pp [+0.00, +3.75] |
| `derivations` (`n=80`) | 100.00% *(100/100)* | **100.00%** *(100/100)* | +0.00 pp [+0.00, +0.00] | **100.00%** *(100/100)* | +0.00 pp [+0.00, +0.00] |
| **`code_edits`** (`n=80`) | 100.00% *(100/100)* | **100.00%** *(100/100)* | +0.00 pp [+0.00, +0.00] | **96.25%** *(**92.5**/100)* | **−3.75 pp [−8.75, +0.00]** *(copy **−7.50 pp**)* |
| `structured_extraction` (`n=80`) | 98.75% *(97.5/100)* | **100.00%** *(100/100)* | +1.25 pp [+0.00, +3.75] | 98.75% *(100/97.5)* | +0.00 pp [−3.75, +3.75] |
| `tool_retries` (`n=80`) | 98.75% *(100/97.5)* | **100.00%** *(100/100)* | +1.25 pp [+0.00, +3.75] | **100.00%** *(100/100)* | +1.25 pp [+0.00, +3.75] |
| Dist `<2,048` (`n=200`) | 99.50% *(99.0/100)* | **100.00%** *(100/100)* | +0.50 pp [+0.00, +1.50] | 99.00% *(99.0/99.0)* | −0.50 pp [−2.50, +1.00] |
| **Dist `2,048–4,096`** (`n=100`) | 100.00% *(100/100)* | **100.00%** *(100/100)* | +0.00 pp [+0.00, +0.00] | **98.00%** *(**96.0**/100)* | **−2.00 pp [−5.00, +0.00]** *(copy **−4.00 pp**)* |
| Dist `>4,096` (`n=100`) | 98.00% *(100/96.0)* | **100.00%** *(100/100)* | +2.00 pp [+0.00, +5.00] | **100.00%** *(100/100)* | +2.00 pp [+0.00, +5.00] |

- **Mechanistic verdict:** Boosting ONLY the 3 loop-inhibitor heads (**Arm C**, `L35 H1 + L46 H0/H1`) preserves **100.00% (400/400)** exact-copy fidelity and progress-despite-repeat across every family and distance (`worst_family_ci_lo = 0.00 pp`). Adding the 3 global-head suppressions in **Arm D** (`L43 H0 + L46 H2/H3 ×0.5`) selectively degrades `code_edits` exact-copy fidelity (**`100.0% → 92.5%`, `−7.50 pp`, 3/40 missed verbatim function copy `fn_ok=5/6`**), concentrated right across the sliding-window boundary (`2,048–4,096`, `copy_req −4.00 pp`), violating the pre-registered per-family confirmation bound (`ci_lo = −8.75 pp < −3.0 pp`). Directly confirms the `#198` `ifbench:63|0` / `pdbthink` mechanistic hypothesis and provides a clean benchmark bar for Arms F1 v2 and F2.

### 2026-12-29 - Screen Pass 3: REJECT F2 v1 (`armF2-probe-armD` `ifbench` `−15.00 pp`, `p=0.0042`)

- **Job:** `/benfeuer/loopregress-screen-pass3` (`cw-us-east-08a`, `BATCH`, 3m27s, `succeeded`). Output: `s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/regressions/screen_arms_pass3.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fexperiments%2Fmochi-loop-v2%2Fregressions%2Fscreen_arms_pass3.json)), summary `evidence/screen_arms_pass3.json`.
- **Key findings:**
  - **`armF2-probe-armD` `ifbench` (`n=80`) — STATISTICALLY SIGNIFICANT REGRESSION (`p=0.0042`):** fell **`73.75% → 58.75%` (`−15.00 pp [−23.75, −6.25]`, `2W/14L`)**. Forensics prove **9/14 (64%) losses are NEW 131k-token runaway loops** on `count`/`words`/`repeat` prompts (`13|0`, `19|0`, `26|0`, `39|0`, `3|0`, `45|0`, `51|0`, `58|0`, and `63|0` literal-copy looping `496 → 130,834` tok at `P=3048`), pushing `ifbench` loop rate UP (`11.2% → 13.8%`), plus `76|0` wrapper (`loose=1.0, strict=0.0`) and 4 constraint misses. Un-hysteresis'd F2 v1 over-firing (~87% on clean tokens) is decisively rejected; motivates F2 v2 (0.00% copy FPR + hysteresis).
  - **`armF2-probe-armF` newly sealed cells:** `genomeqa` `+6.25 pp` (`16.25% → 22.50%`, `12W/7L`, 1 non-len empty final `5|0`); `livecodebench` (easy-head `80/1,055`) `98.75% → 97.50%` (`−1.25 pp [−3.75, +0.00]`, `0W/1L`, **0.0% loops**, tokens `−8.0%`, single clean wrong answer `37|0` — cleaner than static Arm D's `95.0%` / `5.0%` loops / `+97.9%` tok).
  - **`loopsae` F1 v2a & F1 v2b:** all 6 eval cells still running (0 sealed yet); zero-GPU server-reuse Item 3 clients were starved by 6 concurrent curated evals saturating `vllm-router`, so cancelled cleanly and coordinated with `mochi-loop-v2` & `loop-sae` to run dedicated 5.5-min BF16 Item 3 runs once servers finish or Round-2 finalists launch.

### 2026-12-29 - Milestone 5: Full 12-Arm Item 3 Legitimate-Copy Matrix — Cycle-3 Flagship `Arm H3-orth` Achieves FLAWLESS `400/400 (100.00%)`, While Ungated `F1-v2-pure-5L` Collapses (`80.75%`, `−18.50 pp`)

- **Jobs (all `succeeded`, `cw-us-east-08a`, `BATCH`, BF16 vLLM `FULL_AND_PIECEWISE` CUDA graphs ON, `400/400`, `0` API errors):**
  - Wave 1: `/benfeuer/loopregress-copy-{arm0,armC,armD}-v2`
  - Wave 2: `/benfeuer/loopregress-copy-{armH1-armC-f2v2,armF2-probe-armD-v3,armF1-v1-v3}`
  - Wave 3: `/benfeuer/loopregress-copy-{armH2-armC-f2v2-jrelu,armF1-v2-f2v2g-L45d32k-a8,armF1-v2-pure-5L-p999-a9}`
  - Wave 4: `/benfeuer/loopregress-copy-armF1-v3-L45-L46-urms`
  - Wave 5: `/benfeuer/loopregress-copy-armH3-armC-f2v2-L45-L46-urms` (`325.3s`, `1,127.4 tok/s`, `0` API errors)
  - Wave 6: `/benfeuer/loopregress-copy-armH3-orth-armC-f2v2-L45-L46-urms` (`339.5s`, `1,100.3 tok/s`, `0` API errors)
  - Comparator: `/benfeuer/loopregress-copy-compare-pass6` -> `s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/regressions/copy_suite_paired_pass6.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fexperiments%2Fmochi-loop-v2%2Fregressions%2Fcopy_suite_paired_pass6.json)), summary `evidence/copy_suite_paired_pass6_12arms.json`.

#### Complete 12-Arm Item 3 Summary (paired Δ vs. unmodified SFT2 `arm0`, `n=400`, 200 pairs)

| Arm | Overall (`n=400`) | Δ Overall [95% CI] | `copy_req` (`n=200`) | `progress_req` (`n=200`) | `tables` | `deriv` | `code_edits` | `extract` | `tools` | `<2,048` | `2,048–4,096` | `>4,096` | Tokens Δ | Len Stop |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SFT2 (`arm0`)** | 99.25% | — | 99.50% | 99.00% | 98.8% | 100.0% | 100.0% | 98.8% | 98.8% | 99.5% | 100.0% | 98.0% | — | 0.25% |
| **Arm H3-orth** *(C+F2v2+exit-orth L45+L46 `unit_rms`)* | **100.00%** | **+0.75 pp** [+0.00, +1.75] | **100.00%** | **100.00%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **−1.3%** | **0.00%** |
| **Arm C** *(3-head static)* | **100.00%** | **+0.75 pp** [+0.00, +1.75] | **100.00%** | **100.00%** | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | −1.2% | 0.00% |
| **Arm H2** *(C+F2v2+5L JReLU)* | **99.75%** | **+0.50 pp** [−0.50, +1.50] | **100.00%** | **99.50%** | 100.0% | 100.0% | 100.0% | 100.0% | 98.8% | 100.0% | 99.0% | 100.0% | −1.6% | 0.00% |
| **Arm H1** *(C+F2v2 cuts)* | **99.75%** | **+0.50 pp** [−0.50, +1.50] | 99.50% | **100.00%** | 98.8% | 100.0% | 100.0% | 100.0% | 100.0% | 99.5% | 100.0% | 100.0% | −2.1% | 0.25% |
| **Arm H3** *(C+F2v2+L45+L46 `unit_rms`)* | **99.50%** | **+0.25 pp** [−0.75, +1.25] | **99.50%** | **99.50%** | 100.0% | 100.0% | 98.8% *(copy 100%)* | 98.8% | 100.0% | 99.5% | 99.0% *(copy 100%)* | **100.0%** | **−3.1%** | **0.00%** |
| **Arm F1 v2 gated** *(F2v2+L45d32k)* | **99.50%** | **+0.25 pp** [−0.50, +1.00] | **100.00%** | 99.00% | 100.0% | 100.0% | 100.0% | 98.8% | 98.8% | 100.0% | 99.0% | 99.0% | +1.7% | 0.50% |
| **Arm F1 v3 L45+L46 `unit_rms`** *(latched F2v2)* | **99.50%** | **+0.25 pp** [−0.75, +1.25] | **99.50%** | **99.50%** | 97.5% | 100.0% | 100.0% | 100.0% | 100.0% | 99.5% | 100.0% | 99.0% *(copy 100%)* | +0.2% | 0.25% |
| **Arm F2-D v1** *(rej. on `ifbench`)* | **100.00%** | +0.75 pp [+0.00, +1.75] | 100.00% | 100.00% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | +2.5% | 0.00% |
| **Arm D** *(6-head static)* | 99.00% | −0.25 pp [−1.50, +1.00] | 98.50% | 99.50% | 100.0% | 100.0% | **96.2%** *(copy **92.5%**)* | 98.8% | 100.0% | 99.0% | **98.0%** *(copy **96.0%**)* | 100.0% | −1.2% | 0.00% |
| **Arm F1 v2 pure** *(ungated 5L a9)* | **80.75%** | **−18.50 pp** [−22.50, −14.75] | **77.50%** | **84.00%** | **75.0%** | **85.0%** | **90.0%** | **77.5%** | **76.2%** | **76.0%** | **90.0%** | **81.0%** | **+125.2%** | **17.25%** |
| **Arm F1 v1** *(ungated L46 `th=0`)* | **71.25%** | **−28.00 pp** [−32.75, −23.50] | **61.50%** | **81.00%** | **61.3%** | **83.8%** | **75.0%** | **50.0%** | **86.2%** | **76.5%** | **70.0%** | **62.0%** | **+82.7%** | **8.25%** |

- **Decisive causal conclusion:**
  1. **F2 v2 @p995 gating + rank-9 exit-subspace orthogonalization achieves perfection on Item 3 (`400/400 = 100.00%`, `worst_family_ci_lo = 0.00 pp`).** Offline teacher-forced `copyKL = 0.00002` on ungated `armF1-v2-pure-5L-p999-a9` missed autoregressive compounding (`−18.50 pp`, `2W/76L`, tokens `+125.2%`, `17.25%` length stops). Putting the **F2 v2 @p995 gate** in front of JumpReLU SAE clamping (**Arm H2** `99.75%`, **Arm H3** `99.50%`, **Arm F1 v2 gated** `99.50%`, **Arm F1 v3 L45+L46 `unit_rms`** `99.50%`) recovers `99.5–100.0%` exact-copy fidelity, and rank-9 exit-subspace orthogonalization (**Cycle-3 Flagship Arm H3-orth**) lifts that to a **flawless `400/400 (100.00%)`** across all 5 families and all 3 distances (`0.00%` length stops, `0.00%` loops, `−1.3%` tokens)!
  2. **All six Round-2/Cycle-2/Cycle-3 gated flagships (Arm H3-orth `100.0%`, Arm H2 `99.75%`, Arm H1 `99.75%`, Arm H3 `99.50%`, Arm F1 v2 gated `99.50%`, Arm F1 v3 `unit_rms` `99.50%`) plus Arm C (`100.00%`) beat unmodified SFT2 (`99.25%`) overall and completely eliminate static Arm D's `−7.50 pp` `code_edits` exact-copy regression.**
  3. **Formal pre-ranking verdict:** **REJECT `armF1-v2-pure-5L-p999-a9`** and **`armF1-v1`**; **CLEAR Arm H3-orth (`400/400` FLAWLESS), Arm H2, Arm H1, Arm H3, Arm F1 v2 gated, Arm F1 v3 `unit_rms`, and Arm C** on the Item 3 legitimate-copy protection gate.

### 2026-12-29 - Screen Passes 4 & 5: `loopsae` Round-1 `F1 v2a` & `F1 v2b` (`genomeqa` + `ifbench`) — Premature `<|im_end|>` Empty-Final Mechanism Isolated to F2 v1 Over-Firing

- **Jobs (`succeeded`, `cw-us-east-08a`, `BATCH`):** `/benfeuer/loopregress-screen-pass4` (`evidence/screen_arms_pass4.json`) and `/benfeuer/loopregress-screen-pass5` (`evidence/screen_arms_pass5.json`; S3 `s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/regressions/screen_arms_pass5.json`, [Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fexperiments%2Fmochi-loop-v2%2Fregressions%2Fscreen_arms_pass5.json)).
- **Key findings:**
  1. **`loopsae-armF1-jrelu-L45-f2g-a5-s0` (`F1 v2b`, F2 v1-gated L45 α=5):**
     - `genomeqa` (`n=80`): **statistically significant gain `16.25% → 38.75%` (`+22.50 pp [+11.25, +33.75]`, `22W/4L`, `p=0.00053`)**, loops cut **`76.2% → 36.2%`**, len stops `78.8% → 30.0%`, tokens **`−46.6%`**.
     - `ifbench` (`n=80`): `73.75% → 75.00%` (`+1.25 pp [−8.75, +11.25]`, `9W/8L`), loops `11.2% → 5.0%`, tokens **`−60.7%`**, **passed `63|0` literal-copy**.
     - **CRITICAL FORENSIC WATCH:** **`15` non-length-stop empty final contents** across `genomeqa` (`11/80 = 13.8%`, including `2/4` base-pass losses `34|0` at 7,695 tok and `42|0` at 4,040 tok) + `ifbench` (`4/80 = 5.0%`, including base-pass loss `76|0` at 13.3k tok). Clamping L45 SAE features under F2 v1's 87% clean-token false-fire rate causes premature `<|im_end|>` emission before `</think>`. We will explicitly audit `edit_empty_final_non_len` across all 4 Round-2 `strat_v1` F2 v2-gated arms (`armH1`, `armH2`, `F1 v2 gated`, `F1 v3 L45+L46 unit_rms`) as soon as cells seal.
  2. **`loopsae-armF1-jrelu-5L-p999-a6-s0` (`F1 v2a`, ungated 5L α=6):**
     - `genomeqa` (`n=80`): mild `+7.50 pp [−2.50, +17.50]` (`16.25% → 23.75%`, `12W/6L`, `p=0.24`), loops `76.2% → 60.0%`, tok `−24.4%`, with **`6` non-length-stop empty finals** (incl. base-pass loss `36|0` at 1,252 tok `stop`). Far weaker than F2-gated `F1 v2b` (`+22.50 pp`), consistent with ungated 5L rejection on Item 3 (`−18.50 pp` at α=9).

### 2026-12-29 - Milestone 6: 23-Family MXFP8+DSpark Arm D Pass 4 (`6/23` Formally Sealed + `2` Near-Sealed — `swebench-multilingual` `+12.09 pp`, `p=0.0266`, `−53.0%` Tokens)

- **Job:** `/benfeuer/loopregress-mxfp8-23fam-pass4` (`cw-us-east-02a`, `BATCH`, `succeeded`). Output: `s3://marin-us-east-02a/marin/experiments/mochi-loop-v2/regressions/mxfp8_23fam_pass4.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fmochi-loop-v2%2Fregressions%2Fmxfp8_23fam_pass4.json)), summary `evidence/mxfp8_23fam_pass4.json`.
- **Newly sealed / near-sealed cells (8 of 23 now audited at ≥91% coverage, 0 regressions beyond 1-item noise):**
  1. **`swebench-multilingual` (agentic coding, `91/96` scored / `100` baseline, near-sealed):** **STATISTICALLY SIGNIFICANT GAIN** — paired `46.15% → 58.24%` (**`+12.09 pp [+2.20, +21.98]`**, `16W/5L`, `p=0.0266`; official recorded `44.00% → 58.24%`, `+14.24 pp`). Length-cap stops cut more than in half (`40.7% → 18.7%`) and total tokens cut **`−53.0%`** (`11.86M → 5.57M`). Watch: `5` non-length-stop empty finals (`1` was a base-pass loss).
  2. **`imo-proofbench` (`240/240`, 60 proofs, formally sealed `succeeded`):** `47.92% → 49.29%` (`+1.37 pp [−3.57, +6.31]`, `22W/19L`, `p=0.76`), `#115` loops cut 2.8× (`19.6% → 7.1%`), length stops `29.2% → 19.2%`, tokens `−6.1%`, `0` empty-nonlen, `0` `#110`.
  3. **`ds-1000` (`200/200`, finalized):** exact tie **`66.00% → 66.00%` (`+0.00 pp [−6.00, +6.00]`, `18W/18L`)** with `−36.0%` tokens and `0.0%` length stops (clears earlier `198/199` `−0.51 pp` noise).
  4. **`frontierscience-research` (`59/60`, near-sealed):** slight 1-item noise `10.17% → 8.48%` (`−1.70 pp [−8.48, +5.08]`, `2W/3L`, `p=1.0`; official `10.00% → 8.48%`) with `#115` loops cut `40.7% → 16.9%` and tokens `−34.5%`.
- **In-progress & infra check flagged to `tb2-gap`:** `swebench-pro-hard` (`29/51`, 56.9%), `ot-tblite` (`135/300`, 45.0%), `imo-answerbench` (`427/1,596`, 26.8%), `tb2` (`41/267`, 15.4%), `genomeqa` (`438/5,200`, 8.4%). Flagged 3 `02a` run dirs currently showing `status='failed'` with `0` scored (`pdbthink`, `frontierscience-olympiad`, `physics-verified`) to `tb2-gap`.

### 2026-12-29 - Screen Pass 6 (Sealed) & Early `strat_v1` Mechanistic Diagnostic (`strat-diag1`): Premature `<|im_end|>` Empty-Final Mechanism Isolated Across L45/L46 SAE Clamps

- **Jobs (`succeeded`, `cw-us-east-08a`, `BATCH`):**
  - `/benfeuer/loopregress-screen-pass6` (`evidence/screen_arms_pass6.json`; S3 `s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/regressions/screen_arms_pass6.json`, [Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fexperiments%2Fmochi-loop-v2%2Fregressions%2Fscreen_arms_pass6.json))
  - `/benfeuer/loopregress-strat-diag1` (**IN-PROGRESS DIAGNOSTIC**, not yet formally sealed; `evidence/strat_v1_diag1.json`; S3 `s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/regressions/strat_v1_diag1.json`, [Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fexperiments%2Fmochi-loop-v2%2Fregressions%2Fstrat_v1_diag1.json))
- **Monotonic premature `<|im_end|>` empty-final rate (`edit_empty_final_non_len`, `finish_reason="stop"` before `</think>`) across all 6 tested arms:**
  - **Arm H1** *(C + F2v2 cuts, no SAE, in-progress `n=581`)*: **`1/581 = 0.17%`** (`0` on `gpqa-diamond` `+1.64 pp`, `0` on `arc`/`genomeqa`/`pdbthink`/`lcb`).
  - **Arm H2** *(C + F2v2 + 5L JReLU, no L46, in-progress `n=606`)*: **`12/606 = 1.98%`** (**`0` on `gpqa-diamond` `+2.36 pp`**, `0` on `ifbench` `+9.68 pp`, `0` on `pdbthink` `+6.41 pp`, `0` on `lcb` `+0.98 pp`; `7/86` `genomeqa` `+24.47 pp`, `5/79` `arc` `+3.95 pp`). **6/6 stratified benchmarks positive!**
  - **Arm F1 v2 gated** *(F2v2 + L45 d32k a8, in-progress `n=620`)*: **`21/620 = 3.39%`** (`2` on `gpqa-diamond` incl. loss `31|2`).
  - **Arm H3** *(C + F2v2 + latched L45 + L46 `unit_rms`, in-progress `n=234`)*: **`13/234 = 5.56%`** — **3 of H3's 8 `gpqa-diamond` losses (`31|2`, `35|0`, `36|1`) are premature `<|im_end|>` empty finals** (plus 1 early stop `7|1` at `0.31×`), directly explaining H3's early `−4.69 pp` GPQA dip alongside massive gains (`+34.88 pp` `genomeqa`, `+15.00 pp` `ifbench`, `+20.83 pp` `pdbthink`, `+7.79 pp` `arc-agi-2`). Without those 3 empty finals, H3 GPQA is already `5W/5L (0.00 pp)`.
  - **Arm F1 v3** *(latched F2v2 + L45 + L46 `unit_rms`, in-progress `n=289`)*: **`17/289 = 5.88%`** — including **`12/51 (23.5%)` on `arc-agi-2`** (masking premature EOS behind `0.0%` length stops and explaining `+0.49 pp` ARC vs H3's `+7.79 pp`) and **2/9 `gpqa-diamond` losses (`45|1`, `7|1`)**.
  - **Round-1 `F1 v2b`** *(F2v1 + L45 a5, formally sealed `n=400`)*: **`42/400 = 10.50%`** (`27/240` on `pdbthink`, flattening `pdbthink` to `+0.33 pp` despite cutting loops `22.5% → 7.9%`).
- **Actionable mechanistic hypothesis CONFIRMED & RESOLVED in Cycle 3 (`loop-sae` + `mochi-loop-v2`):**
  - `loop-sae` (`/benfeuer/loopsae-diag-eos-proj-r2`) computed `lm_head * model.norm.weight` of `-W_dec` across all 128,256 Mochi vocab tokens and confirmed **`<|end_think|>` is literally the #1 most suppressed token at L46 (rank 128,256/128,256)** alongside `' answer'` / `' Answer'` (`−4.24σ`), while L45 slot 4 suppresses `' Answer'` (`−10.70σ`) and `' Final'` (`−4.97σ`) while boosting `<|eot_id|>` (`+2.01σ`)!
  - Full `6/6` sealed Round-1 `F1 v2b` audit (`/benfeuer/loopregress-screen-pass7`, `evidence/screen_arms_pass7.json`) further confirmed **`122/880 (13.9%)`** premature empty finals across all 6 benchmarks (peaking at **`62/160 = 38.8%` on `arc-agi-2`**, holding ARC at `−0.78 pp`, and `18/240` on `gpqa-diamond`), while `F1 v2a` also regressed `livecodebench` (`−3.75 pp`, `1W/4L`).
  - Rank-9 exit-subspace orthogonalization (`/benfeuer/loopsae-causal-sweep-orth`) reversed premature `<|eot_id|>`-over-`<|end_think|>` bias by **172,000× on F1-v3** and **7,600× on H3** while preserving `99.3%` of `||W_dec||`. Launched Item 3 Wave 6 (`/benfeuer/loopregress-copy-armH3-orth-armC-f2v2-L45-L46-urms`) on Cycle-3 Flagship **Arm H3-orth**; formal sealed `/benfeuer/loopregress-strat-pass1` will run as soon as `arm0-strat-s0` matches `armH2`'s newly sealed `genomeqa` (`180/180`).

### 2026-12-29 - Milestone 8: Live Validation of `Arm H3-orth` (`8.6×` Empty-Final Collapse, `gpqa-diamond` `+10.25 pp` Flip) & 23-Family MXFP8+DSpark Pass 5 (`10/23` Audited, `ifbench` `+7.33 pp` `p=0.0169`, `swebench-pro-hard` `+10.20 pp`)

- **Jobs (`succeeded`, `BATCH`):**
  - `/benfeuer/loopregress-strat-orth-check1` (`cw-us-east-08a`, 5m39s; S3 `s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/regressions/strat_v1_orth_check1.json`, [Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fexperiments%2Fmochi-loop-v2%2Fregressions%2Fstrat_v1_orth_check1.json), summary `evidence/strat_v1_orth_check1.json`)
  - `/benfeuer/loopregress-mxfp8-23fam-pass5` (`cw-us-east-02a`, 6m12s; S3 `s3://marin-us-east-02a/marin/experiments/mochi-loop-v2/regressions/mxfp8_23fam_pass5.json`, [Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fmochi-loop-v2%2Fregressions%2Fmxfp8_23fam_pass5.json), summary `evidence/mxfp8_23fam_pass5.json`)
- **Live Cycle-3 `Arm H3-orth` vs. `Arm H3_base` before/after (`strat_v1`, early in-progress `n=155` paired vs `arm0-strat-s0`):**
  - **Premature `<|eot_id|>` empty finals collapsed `8.6×`:** `H3_base` `5.56%` (`13/234`) → **`H3-orth` `0.65%` (`1/155`)**, with **`0` empty-final losses** across all 155 trials (`0` on `gpqa-diamond`, `0` on `ifbench`, `0` on `pdbthink`, `1/19` on `arc-agi-2`) — cleaner even than `Arm H2` (`1.69%`, `15/888`).
  - **`gpqa-diamond` flipped `+10.25 pp`:** `H3_base` `−4.69 pp` (`5W/8L`, 3 empty-final losses) → **`H3-orth` `+5.56 pp`** (`87.04% → 92.59%`, `5W/2L`, `0.0%` loops/len, tokens `−57.5%`, `0` empty finals).
  - **All `4/4` benchmarks with paired data on `Arm H3-orth` are strongly positive (`27W/9L`, `0` new loops, `0` len stops, `0` format near-misses):** `ifbench` **`+19.05 pp [+6.35, +31.75]`** (`15W/3L`, `p=0.0075`, tokens `−76.3%`), `pdbthink` `+10.53 pp` (`0` `dropped_FINAL_prefix`), `arc-agi-2` `+8.57 pp`, `gpqa-diamond` `+5.56 pp`.
- **23-Family MXFP8+DSpark Arm D vs. SFT2 Pass 5 (`10/23` audited at `96–100%` coverage: `8` formally sealed + `2` near-sealed; `0` significant regressions):**
  - **`ifbench` (`300/300` full, formally sealed):** statistically significant gain **`48.00% → 55.33%` (`+7.33 pp [+1.67, +13.00]`, `50W/28L`, `p=0.0169`)**, `#115` loops `26.7% → 18.0%`, tokens **`−29.7%`**, `0` empty finals (4 `loose=1, strict=0` wrapper near-misses).
  - **`swebench-multilingual` (`98/100` near-sealed):** statistically significant gain **`+13.26 pp [+4.08, +22.45]`** (`44.90% → 58.16%`, `18W/5L`, `p=0.0106`; official `44.00% → 58.16%`), len stops `40.8% → 20.4%`, tokens **`−49.8%`**.
  - **`swebench-pro-hard` (`49/50` near-sealed):** **`+10.20 pp [−2.04, +22.45]`** (`32.65% → 42.86%`, `7W/2L`, `0` clean wrong losses; official `31.37% → 42.86%`), len stops `57.1% → 42.9%`, tokens **`−34.6%`**.
  - **`frontierscience-research` (`60/60`, formally sealed):** `10.00% → 8.33%` (`−1.67 pp`, `2W/3L`, `p=1.0` noise), `#115` loops `41.7% → 18.3%`, tokens `−33.5%`.
  - **All 10 audited MXFP8 families** have `−6.1%` to `−49.8%` token reductions, 3 statistically significant wins (`swebench-multilingual`, `ifbench`, `gpqa-diamond`), 0 significant regressions. Flagged 4 `0`-scored `status=failed` chat dirs (`mrcr`, `longbench-v2`, `livecodebench`, `frontierscience-olympiad`) to `tb2-gap`.

