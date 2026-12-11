# What SFT learning rate should Muon-trained MoE models use, and how does it scale with width?

- Task issue — [marin-logbooks#119](https://github.com/marin-community/marin-logbooks/issues/119)
- Status — Active: on the Mix25 ladder the held-out SFT loss minimum sits at 13–26× the Mochi rule LR at every rung (0.08–0.10 nats better, at a 0.19–0.27 nat retention cost), forecasting about 5e-4 for the hero; on Snowflake, Adam at 1/16 of the Muon LR beats equal LRs by 0.021 nats at d512 and 0.068 at d768. Snowflake d1024 is still training
- Research branch — [`codex/119-sft-lr-sweep`](https://github.com/marin-community/marin-logbooks/tree/codex/119-sft-lr-sweep)
- Notebook at commit — [`7b97309e0a`](https://github.com/marin-community/marin-logbooks/blob/7b97309e0ac83d051d2795b383ddbf5f22bc891e/logbooks/119-sft-lr-sweep/notebook.md)
- Marin contributions — none yet
