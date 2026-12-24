# Campaigns beyond the public training runs

These records fill gaps in W&B. Keep them beside the run summaries. A research program can register the same work in several places and there is no general public join from W&B IDs to Iris attempt IDs. A blank or missing category means we lack evidence.

## Large post-training runs

| Work | Arithmetic | Scope |
|---|---|---|
| [Snowball SFT 10.05](https://github.com/marin-community/marin/issues/10521) | 125.9 h × 1,024 ≈ 128,922 TPU v4 device-hours | Runtime of the successful run. Two crashed starts took 5.2 additional hours with unconfirmed widths. |
| [Mochi SFT](https://github.com/marin-community/marin/issues/8089#issuecomment-6841382920) | 58.0 h × [704 ranks](https://github.com/marin-community/marin/issues/8089#issuecomment-6808056022) ≈ 40,832 GB200-hours | Runtime proxy across the resumed run. |
| [Big Mochi RL, first report](https://github.com/marin-community/marin/issues/12798#issuecomment-7738115362) to [finish](https://github.com/marin-community/marin/issues/12798#issuecomment-7840461170) | 70 h 10 min 30 s × (64 + 576) = 44,912 GB200-hours at continuous occupancy | A scenario for Dec 15 14:22:10 to Dec 18 12:32:40 UTC. First report already covers eight steps. Includes release gaps and [failed restarts](https://github.com/marin-community/marin/issues/12798#issuecomment-7768678261). Excludes separate evaluation. Neither a lower nor an upper bound on the whole run. |
| [Snowball mixed RLVR](https://huggingface.co/datasets/open-athena/Snowball-67B-A2B-Mixed-RLVR-Experiment-Artifacts/blob/0ed714e5afbe11c13dfb227d6b13ac911a27d253/06-analysis-and-reports/timing/SYNC_ASYNC_STEP_TIMING.md) | Sum of [step timers](https://huggingface.co/datasets/open-athena/Snowball-67B-A2B-Mixed-RLVR-Experiment-Artifacts/blob/0ed714e5afbe11c13dfb227d6b13ac911a27d253/06-analysis-and-reports/timing/sync-async-step-timing.csv) × 64 H100 / 3,600 ≈ 4,043 H100-hours | 58 synchronous and 19 asynchronous updates in the Sept 18 snapshot. Excludes async step 14, startup, retries and later steps. |

The learner's wait is not a measure of fleet idle time. During [Big Mochi update 21](https://github.com/marin-community/marin/issues/12798#issuecomment-7747592575) the learner waited 35m41s out of 39m12s. Over the first 36 minutes, 72% of inference-rank samples had a running request. The 576 inference GPUs made up 90% of this allocation. Track the two pools separately.

## Research and experimentation

| Program | Device-hours | What is included |
|---|---:|---|
| [Mochi precision](https://github.com/marin-community/marin-logbooks/blob/7d005a3b4e16865ac47e8f6b06a97449793925e9/logbooks/118-mochi-fp8-score-centering/notebook.md#L61-L75) and [score centering](https://github.com/marin-community/marin-logbooks/blob/7d005a3b4e16865ac47e8f6b06a97449793925e9/logbooks/118-mochi-fp8-score-centering/notebook.md#L162-L168) | 4,313 GB200 | 3,777.6 baseline hours including incomplete attempts, plus 535.4 hours for smoke tests and the centered arm. |
| [Mochi refill](https://github.com/marin-community/marin-logbooks/blob/6f18bc185a767a364d72f5d3d7ed0d78e7118d5d/logbooks/142-mochi-refill/notebook.md#L792-L803) | 2,096.85 GB200 | Worker clocks across 706 attempts. Includes 571.58 hours of excluded or stopped attempts. Excludes 0.75 estimated hours before worker startup. |
| [OPD and SFT interference](https://github.com/marin-community/marin/pull/11203) | ≈15,800 H100 | Experiment total including the final controls. |
| [Snowball long loop](https://github.com/marin-community/marin-logbooks/blob/e090cdca28ceeb0e4e168e28f12f69a19354aa09/logbooks/49-snowball-long-loop/evidence/timing-and-allocation.md#L12-L24) | 12,624 H100 | First round, requested hours for 659 closed attempts. Tracker total, including SFT. Excludes the second round. |
| [Agentic SFT methods](https://github.com/marin-community/marin/issues/10213#issuecomment-6618401658) | ≈6,070 H100 | Documented portion only. |
| [Rollout count](https://github.com/marin-community/marin/issues/11594#issuecomment-7016348424) | ≈5,196 H100 | First 20 steps, two arms. 3,154.1 + 1,994.2 plus [step-10 exports](https://github.com/marin-community/marin/issues/11594#cost-and-time-split) of 23.87 and 23.51. Step-20 jobs include both first jobs through checkpointing. |
| [Score centering](https://github.com/marin-community/marin-logbooks/blob/4885c973e753a4c68012ef12a68f36205d0056d5/logbooks/17-sc-default-study/final/report.md#L71) | 2,467.70 H100 | 178 attempts. Excludes pre-execution quota. |
| [Async probe](https://github.com/marin-community/marin-logbooks/blob/3641d33d551a7408d6404c387610c64be92b701c/logbooks/29-async-probe-cost/report.md#L61-L63) | 493.73 H100 | 354.48 for the main cohort plus 139.25 earlier. |
| [AgentX inference performance](https://github.com/marin-community/marin-logbooks/blob/2ae5ed7be2e979e9ecc08e7aff1de0165e5ed84e/logbooks/19-hero-agentx-throughput/handoff.md#L56) | 1,932.34 GB200 | 303 native attempt intervals. The 2,020.08-hour submission window proxy was 4.5% higher. |

[check_attempts.py](check_attempts.py) independently recomputes #17, #19 and the #29 main cohort from their public ledgers. The 516 attempt IDs are distinct. The script checks per-attempt clocks and campaign totals. Recomputed values agree within rounding.

## Task creation, evaluation and CPU costs

- [Atlas task curation](https://github.com/marin-community/marin-logbooks/blob/850ed028aa16a9bb608846033d4e8c9bea407497/logbooks/48-atlas-campaign/evidence/run-manifests.md#L261-L272) used approximately 28,901 requested CPU core-hours for oracle filtering, sample preparation and export (28,833.05 + 20.84 + 46.89). [Two quality-control windows](https://github.com/marin-community/marin-logbooks/blob/850ed028aa16a9bb608846033d4e8c9bea407497/logbooks/48-atlas-campaign/evidence/run-manifests.md#L109-L116) represent another 64.42 GB200-hours using creation-to-finish clocks. Avoid using a CPU request as CPU consumption.
- [CruxEval](https://github.com/marin-community/marin/issues/9920#issuecomment-6076348127) generated 12,800 demos for 14.62 H100-hours and ran a 0.72-hour pilot. Two SFT variants shared the generation. [Mixed transfer](https://github.com/marin-community/marin/issues/9984#issuecomment-6144923850) reused that pool and spent 8.91 new H100-hours generating demos. The two collections and pilot together cost about 24.25 H100-hours.
- The same [mixed transfer accounting](https://github.com/marin-community/marin/issues/9984#issuecomment-6144923850) examined 82 evaluation groups across the studies. Of 1,752.6 H100 serving hours, 894.5 belonged to 31 groups without a successful evaluation child. New training and export for the mixed experiment cost 834.11 + 28.3 = 862.41 H100-hours. Scope the serving survey once. The group comparison cannot establish how many hours were avoidable. [The stale endpoint issue](https://github.com/marin-community/marin/issues/10030) is closed.
- [Datakit](https://github.com/marin-community/marin/pull/8497#issuecomment-5449580933) measured 182.83 CPU-hours for one 256.4 GB processing benchmark. A [separate deduplication comparison](https://github.com/marin-community/marin/pull/8256#issuecomment-5445588883) reduced CPU time from 217 to 7.72 hours while wall time went from 54m54s to 45m14s. Those answer different questions about efficiency.
- [Two persistent Snowball servers](https://github.com/marin-community/marin/pull/12834) held 16 TPU v4 chips each for 90.8 and 74.2 hours, or 2,640 chip-hours for 20 requests. Keep serving separate from the training ledger.
- [JUWELS collaboration](https://github.com/marin-community/marin/issues/9225#issuecomment-5777718831) reports node-hours. Keep external resources separate until their funding, device count and accounting boundary are established.
