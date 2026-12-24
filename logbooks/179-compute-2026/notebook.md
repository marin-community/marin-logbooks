---
title: "Where did Marin’s compute go in 2026?"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/179"
related_issues: ["https://github.com/marin-community/marin/issues/10720"]
research_branch: "codex/179-compute-2026"
marin_base_revision: "317abff4e805f5105bffc302760d982fb511d198"
archive_template_revision: "71d46a7fbf0bc4a234bff5c562b60b097151cdf3"
status: active
---

# Where did Marin’s compute go in 2026?

**2026 through December 23 UTC.** Public records support a partial estimate by research program. [Results](#results) · [Campaign ledger](campaigns.md) · [Supply and activity](#supply-and-activity) · [Reproduction](#reproduction)

## Question and decision criteria

Which research areas consumed the most resources? Use hours by device model, keep estimates separate from worker measurements, include retries and describe the denominator of each percentage. Report fleet-wide shares only if supply and attribution can be reconciled.

## Baseline

The [infrastructure audit](https://github.com/marin-community/marin/issues/10720) proposes a 30-day inventory. The [Iris controller mirror](https://github.com/marin-community/marin/pull/11037) began recording in November. The [older TPU prototype](https://github.com/marin-community/marin/pull/7387) covers one week. The first six comments on the task issue preserve the December 24 baseline review in order.

## Entries

### 2026-12-24 14:56 UTC — Access and scope

Direct reads of the federated Finelog hub require Cloudflare Access. This environment lacks a login. A two-record Google Cloud TPU Audit Logs request and a listing of the prior Finelog archive were denied. Neither source returned usage records. Use public engineering evidence and local run metadata, with no credentials, personal identifiers or raw telemetry in the archive. The 2026 cutoff precedes year end.

### 2026-12-24 15:01 UTC — Recover the public run history

The local search index describes 69,074 W&B runs starting March 18. Most descriptions lack device counts and runtime. The public W&B API returns the underlying timing fields and covers January as well. Do not add the two populations together.

[Collector at first use](https://github.com/marin-community/marin-logbooks/blob/2054889173a30870a1fad1607d1235a8d019cf5f/logbooks/179-compute-2026/collect.py). Read the public projects under [marin-community](https://wandb.ai/marin-community) without authentication. List projects, then page by creation time in blocks of 500. Include runs created from Jan 1 00:00 through Dec 23 23:59:59 UTC. The separate project query covers SSO, MuonHT, Ramez, Lr_datasize, Switch-Optimizer, BatchSize and optimizer-scaling. Two of those returned zero starts. The [consolidated command](https://github.com/marin-community/marin-logbooks/blob/ccd23f6b5c277336186fd528bd2396f05cd01912/logbooks/179-compute-2026/collect.py) uses the same fields and filters for all 15 project names. The public API returned no project for `marin-rl`, `marin_moe_sft` or `curv-muon`. No zero usage is implied.

### 2026-12-24 15:05 UTC — Independent measurements

[Source](https://github.com/marin-community/marin-logbooks/blob/0e8dd16e2fb45dff1e1fabbee25c8d227b01c936/logbooks/179-compute-2026) and [campaign evidence](campaigns.md). Cross-check unique attempt IDs on three independent records. The worker-clock reconstructions match published totals. The AgentX submission window overstates worker time by about 4.5% in one investigation. This is evidence for using worker clocks when available. It does not supply a universal adjustment for W&B hours.

I excluded July's [prototype total](https://github.com/marin-community/marin/issues/7353#issuecomment-5013799352). The [prototype](https://github.com/marin-community/marin/blob/c3a1c9cf7e1395371d173f5c4810f7851d7cdd14/scripts/ops/compute_report.py#L250-L305) treats the numeric suffix as chips. The [pool builder](https://github.com/marin-community/marin/blob/c3a1c9cf7e1395371d173f5c4810f7851d7cdd14/lib/iris/src/iris/cluster/config.py#L1341-L1358) constructs names with the variant size and the [topology table](https://github.com/marin-community/marin/blob/c3a1c9cf7e1395371d173f5c4810f7851d7cdd14/lib/iris/src/iris/cluster/tpu_topology.py#L24-L66) gives v4-32 and v5p-32 16 chips apiece. The preemptible detail adds to 132,295 against 132,659 reported. Neither the reported total nor a blanket division by two can establish physical chip-hours. Recompute at the host level before reuse.

### 2026-12-24 15:08 UTC — Estimation rules

[Analysis and figures](https://github.com/marin-community/marin-logbooks/blob/fb4e4133971dc8624c90f397fc31a401e3cce099/logbooks/179-compute-2026). A run key is the project plus the stable W&B run ID. Validate each cursor and compare cardinality to the filtered project count. Price only positive counts of named accelerators with positive runtime and an ordered start and stop. The stop is the last metric timestamp, falling back to the heartbeat if absent. For a run with runtime R, wall span S, N reported devices and C seconds of that span before the cutoff, estimate device-hours as

```text
N × min(R, S) × (C / S) / 3600
```

Prorate across calendar boundaries by interval overlap. Treat assignments as constant within the run and gaps as uniformly distributed for monthly charts. This is a proxy. A restart may lose history, two run IDs may share hardware, and a job may be holding hardware before W&B initialization or after the last metric. A device can also be idle during the run. There is no correction for invisible jobs or different hardware throughput.

Use [the eleven Mochi IDs](https://github.com/marin-community/marin/blob/dab2e6d920808f898f565be6dbf39ad01dbdad12/experiments/grug/moe_hero_ep/plot_hero_summary.py#L58-L72) and the two large [Snowball main training runs](https://github.com/marin-community/marin/issues/6704). Count separately launched [context extensions](https://github.com/marin-community/marin/issues/11056) and cooldowns in their own row. In-run context changes stay with the main run. Classify other runs once using the first matching [ordered rule](account.py). Examples include [early scaling work](https://github.com/marin-community/marin/issues/1337), [OpenThoughts](https://github.com/marin-community/marin/issues/2262), [data selection](https://github.com/marin-community/marin/blob/317abff4e805f5105bffc302760d982fb511d198/experiments/data_belay/README.md), [mix comparisons](https://github.com/marin-community/marin/issues/9126), [Belay](https://github.com/marin-community/marin/issues/9451) and [Mochi versus Belay](https://github.com/marin-community/marin/issues/13705). Categories describe inferred experiment intent. Data selection counts model runs testing candidate datasets, excluding unsurveyed upstream filtering and tokenization work. Unresolved runs retain their cost. A crash flag cannot identify wasted compute. [Two rollout jobs](https://github.com/marin-community/marin/issues/11594#issuecomment-7016348424) saved usable checkpoints before reporting failure.

### Supply and activity

[Figure 4 in the scheduling article](https://marin.community/blog/2026/06/25/cluster-scheduling-with-iris/) supports a rough measure of provisioned TPU slices. Read the upper envelope of both stacked panels at daily intervals, use the dated grid and average the two integrations. January to May give about 115k, 128k, 181k, 186k and 277k slice-hours respectively. Panel sums are 885,398 and 887,318, a check on reading the chart rather than on the underlying provisioning history. Slice sizes vary, and the [early Ray names omit size](https://github.com/marin-community/marin/blob/d525de3c8ad60322fc32beb739a1ed82734ba96a/lib/iris/scripts/blog_metrics/README.md#L115-L148). Exclude partial June.

For the 13 weekly reports starting [Sept 7](https://mws.oa.dev/summaries/summary-2026-09-07_2026-09-13.html) through [Nov 30](https://mws.oa.dev/summaries/summary-2026-11-30_2026-12-06.html), take each published inventory times the report's own hours (160–168). Use chip-hours multiplied by reported telemetry coverage to weight each reported utilization and tensor-active percentage. The reports list 1,760,020 GB200-hours and 1,619,200 H100-hours of potential supply across their windows. Roughly 59% and 62% of those hours have activity data. The corresponding covered-time means are 68% and 49% GPU utilization and 21% and 8% tensor activity. A fleet snapshot times a window can misstate changing inventory. These windows do not cover a full year. Missing activity stays missing.

![GB200 weekly GPU utilization and tensor activity](activity.png)

For December 14–20 the [GB200 deployment target](https://github.com/marin-community/marin/blob/caddf20bed644173c59ed57149f6562bc52a177a/lib/iris/config/cw-us-east-08a.yaml#L1-L11) separates 12 reserved racks from a further buffer rack. Uninterrupted reservation would yield 12 × 72 × 168 = 145,152 GB200-hours. The extra rack represents 12,096 potential hours. [Reno](https://github.com/marin-community/marin/blob/caddf20bed644173c59ed57149f6562bc52a177a/lib/iris/config/cw-rno2a.yaml#L1-L10) and [East](https://github.com/marin-community/marin/blob/caddf20bed644173c59ed57149f6562bc52a177a/lib/iris/config/cw-us-east-02a.yaml#L1-L7) similarly imply (512 + 256) × 168 = 129,024 H100-hours. Keep the [later free burst pool](https://github.com/marin-community/marin/pull/13743) outside this calculation. Configuration cannot establish ready capacity, billing or idleness.

### 2026-12-24 15:12 UTC — Split out the spring MoE run

[Final accounting source](https://github.com/marin-community/marin-logbooks/blob/693426aed4fe662c32219eb71f2389b3b389ea0e/logbooks/179-compute-2026). Reviewing the smaller public projects surfaced the [129B, 16B active April–May run](https://github.com/marin-community/marin/issues/4697). Thirteen EP4 and EP8 job records under `dial_moe` accounted for about 756,161 TPU v4 device-hours. Keep that program distinct from the [scaling analysis that led to it](https://github.com/marin-community/marin/issues/4447), the April 10 launch tests, and the cap-8 evaluation. This also explains why selecting only the two largest projects by run count would bias the results.

### 2026-12-24 15:16 UTC — Reconcile all returned pages

[Executed source](https://github.com/marin-community/marin-logbooks/blob/ccd23f6b5c277336186fd528bd2396f05cd01912/logbooks/179-compute-2026). The annual query yielded 130,451 distinct project/run keys across 13 nonempty projects. The counts advertised 130,487. The entire discrepancy occurred in `marin` (105,528 returned of 105,564 advertised). Compare monthly counts to unique IDs, then daily counts in February, March, April, May and July. [Repeating all ten discrepant days](check_dates.py) in reverse order returned the identical sets. The count differences were Feb 24 (+1), Mar 5 (+24), Mar 10 and 11 (+1 each), Apr 18 and 27 (+1 each), Apr 30 (+2), May 4 (+3), May 13 (+1) and Jul 29 (+1). No device-hours are imputed for the difference. The cause is unresolved.

The eligible run ledger's SHA-256 digest, printed by the script, was `9190fa0b0c642580fc5e39f5dc4c73d1995d749128c22ba662bb7425890b4d1a`. Recomputing the totals from its per-run CSV reproduced each hardware total and each research-area cell. Grouping by project, month, terminal state or clock source reproduced every hardware total within CSV rounding. Run IDs cannot rule out two logs for one physical allocation.

## Results

Only 61,558 returned runs (47.2%) support an estimate. Exclude 67,375 lacking a usable accelerator model or count, including CPU-only rows, then 1,507 lacking positive runtime and 11 with invalid clocks. Among all exclusions, 24,332 display names or fallback IDs contain `lmeval`. The count of excluded runs gives no bound on missing device-hours.

### Hours by program

The following tables are an interpretation of the W&B sample. Entries round independently. A dash means no eligible observations. The v5, v5 lite and v6 lite labels come from W&B. Keep the [separate campaign records](campaigns.md) outside the totals.

| Research area | TPU v4 | TPU v5 | TPU v5 lite | TPU v6 lite | GB200 | H100 |
|---|---:|---:|---:|---:|---:|---:|
| Mochi main pre-training | — | — | — | — | 1,281,058 | — |
| Spring 129B MoE | 756,161 | — | — | — | — | — |
| Snowball main pre-training | 1,034,129 | — | — | — | — | — |
| Separate cooldown and context runs | 291,392 | — | — | — | 44,117 | — |
| Architecture and optimizer experiments | 262,785 | 123,420 | 108,867 | 2,814 | 111,304 | 83,822 |
| Systems and launch tests | 50,542 | 1,209 | — | 337 | 37,403 | 12,216 |
| Data selection experiments | 163,712 | 550,486 | 572 | 47,129 | — | 4,768 |
| Data mix experiments | 386,072 | 408,529 | 4,176 | 38,081 | 17,041 | 35,839 |
| Scaling laws and ladders | 1,038,603 | 47,710 | 62,428 | — | 35,461 | 11,435 |
| Mid-training | 518 | 50,294 | — | 3,293 | — | — |
| Post-training runs visible here | 142,700 | 189,680 | 12,711 | 50,645 | — | 178 |
| Evaluation runs visible here | 398 | 17 | — | — | 1,116 | <1 |
| Other or unresolved | 53,212 | 122,621 | 79,479 | 19,997 | 59,816 | 23,770 |
| **Total in this sample** | **4,180,223** | **1,493,966** | **268,233** | **162,296** | **1,587,315** | **172,028** |

The smaller hardware pools contributed another 912.5 MI355X, 398.6 B200, 9.0 GH200, 0.33 GB10 and approximately 0.84 A100 device-hours (0.66 on 40 GB and 0.18 on 80 GB). These are distinct units. Other or unresolved covers 1.3% of the v4 estimate, 8.2% of v5, 29.6% of v5 lite, 12.3% of v6 lite, 3.8% of GB200 and 13.8% of H100. Those are classification gaps within observable hours. Only a scheduler reconciliation can estimate missing coverage.

### Calendar view

![W&B device-hours by month for four hardware families](months.png)

| Month | TPU v4 | TPU v5 | TPU v5 lite | TPU v6 lite | GB200 | H100 |
|---|---:|---:|---:|---:|---:|---:|
| 2026-01 | 173,626 | 62,196 | 191,391 | — | — | — |
| 2026-02 | 383,516 | 69,390 | 27,631 | 19,212 | — | 2 |
| 2026-03 | 591,750 | 82,456 | 44,235 | 364 | — | 122 |
| 2026-04 | 480,844 | 223,242 | 12 | 10,064 | — | 20 |
| 2026-05 | 418,175 | 241,309 | 76 | 12,835 | — | 53 |
| 2026-06 | 286,449 | 155,025 | 139 | 52,986 | — | 2,146 |
| 2026-07 | 681,726 | 141,085 | 3,810 | 14,241 | 18,032 | 53,416 |
| 2026-08 | 623,320 | 110,433 | 938 | 15,345 | 386,868 | 32,651 |
| 2026-09 | 204,456 | 155,636 | — | 28,202 | 501,425 | 32,377 |
| 2026-10 | 145,707 | 129,206 | — | 585 | 526,539 | 19,095 |
| 2026-11 | 189,184 | 110,927 | 1 | 8,458 | 128,026 | 23,188 |
| 2026-12 | 1,470 | 13,061 | — | 4 | 26,425 | 8,957 |
| **Total in this sample** | **4,180,223** | **1,493,966** | **268,233** | **162,296** | **1,587,315** | **172,028** |

December is partial and the post-training projects are absent. The [Big Mochi production timeline](campaigns.md#large-post-training-runs) alone spans an interval equivalent to 44,912 GB200-hours at full occupancy, while Dec 14–20 in the public projects shows only 8,346 GB200, 102 H100 and 2,886 TPU v5 device-hours. Do not add the hypothetical occupancy to the table or treat the remainder of configured supply as idle.

### Clock sensitivity

| Device | Eligible runs | Capped estimate | Raw runtime × devices | Entire observed span × devices |
|---|---:|---:|---:|---:|
| TPU v4 | 7,194 | 4,180,223 | 4,183,369 | 5,251,873 |
| TPU v5 | 32,391 | 1,493,966 | 1,498,229 | 4,813,974 |
| TPU v5 lite | 738 | 268,233 | 268,763 | 821,027 |
| TPU v6 lite | 6,439 | 162,296 | 162,503 | 605,113 |
| GB200 | 4,318 | 1,587,315 | 1,855,692 | 1,684,772 |
| H100 | 10,199 | 172,028 | 172,513 | 226,782 |

Raw runtime can carry prior checkpoint history, and the observed span can include long restart gaps. Neither sensitivity column estimates a confidence interval. For [Mochi](https://github.com/marin-community/marin/issues/8435#issuecomment-6670507901), blindly adding runtime gives 1,542,026 GB200-hours. Capping gives 1,281,058. The original review's 1,304,595 uses the union of the 11 logged windows, removing overlapping minutes. At the segment level, the first eight runs contribute 903,168 hours and the last three from the 16K transition contribute 377,890. Additional context trials remain separate. Do not discard the 946,343 hours of main Mochi segments flagged as crashed. Training resumed from those checkpoints.

### Project coverage

| Project | Returned | Eligible | Excluded on hardware | Excluded on runtime | Excluded on clocks |
|---|---:|---:|---:|---:|---:|
| Hyperball | 711 | 579 | 129 | 3 | 0 |
| Lr_datasize | 12 | 12 | 0 | 0 | 0 |
| MuonHT | 80 | 80 | 0 | 0 | 0 |
| Ramez | 35 | 35 | 0 | 0 | 0 |
| SSO | 48 | 48 | 0 | 0 | 0 |
| Switch-Optimizer | 72 | 72 | 0 | 0 | 0 |
| amuse | 378 | 352 | 2 | 24 | 0 |
| belay-wn | 265 | 252 | 3 | 0 | 10 |
| delphi-midtraining | 232 | 221 | 11 | 0 | 0 |
| dial_moe | 2,373 | 2,231 | 52 | 90 | 0 |
| marin | 105,528 | 41,565 | 63,196 | 766 | 1 |
| marin_moe | 20,460 | 15,914 | 3,932 | 614 | 0 |
| speedrun | 257 | 197 | 50 | 10 | 0 |
| **Total in this sample** | **130,451** | **61,558** | **67,375** | **1,507** | **11** |

## Reproduction

The analysis ran on a CPU host using Python 3.12, Requests, Pillow and Matplotlib 3.11. The data inputs are public W&B summary pages, 13 cached [weekly reports](https://mws.oa.dev/), three pinned Logbooks attempt ledgers and the published Iris chart. Run from this notebook's directory. Store raw inputs, generated CSVs and individual run identifiers outside the repository. The W&B query is live, so subsequent edits to run summaries can change the digest.

```bash
out=$(mktemp -d)
python3 collect.py "$out/pages"
python3 account.py "$out/pages" "$out/report"
python3 check_dates.py "$out/pages"
python3 check_attempts.py
curl --fail --location https://marin.community/assets/openathena/assets/images/blog/cluster-scheduling-with-iris/image2.png --output "$out/iris.png"
python3 slices.py "$out/iris.png"
# Use the original 13 HTML files under ~/.cache/marin/summaries.
python3 capacity.py > "$out/report/capacity.txt"
python3 figures.py "$out/report"
```

Each weekly file is named `summary-YYYY-MM-DD_YYYY-MM-DD.html` with Monday and Sunday dates. To populate the cache without a mirror account, download the files with those names from `https://mws.oa.dev/summaries/` for Monday dates 2026-09-07 through 2026-11-30. The reproduction uses cached files and does not require access to live Finelog.

The output includes a row for each eligible project and run in `review.csv`, plus device-by-category hours, exclusions, calendar allocations, the Dec 14–20 subset, project totals, state and two alternate clock definitions. Compare hardware columns separately. W&B does not give a complete census of work, and run labels do not consistently identify funding or collaboration boundaries.

## Decision

Publish the public-run breakdown alongside independent campaign costs, with separate columns for each device. Hold any claim about annual fleet shares or idle capacity until the controller inventory and reservation history reconcile. The first useful validation period is December 14–20. Check the 640-GPU production job and failed launches, inspect unclassified roots by device-hours, and compare the [documented attempt joins](https://github.com/marin-community/marin/blob/317abff4e805f5105bffc302760d982fb511d198/lib/iris/docs/observability-rows.md#L101-L175) with worker samples by region. No training or infrastructure changes were made.
