# What SFT learning rate should Muon-trained MoE models use, and how does it scale with width?

- Task issue — [marin-logbooks#119](https://github.com/marin-community/marin-logbooks/issues/119)
- Status — Complete: on the Mix25 ladder the held-out SFT loss minimum sits at 13–26× the Mochi rule at the full budget (0.08–0.10 nats better, at a 0.19–0.27 nat retention cost); on Snowflake, Adam at 1/16 of the Muon rate is best at all three widths, and the d1024 optimum is not bracketed (at or below 1.25% of peak); against the measured Mochi hero the ladder forecast of loss is 14–34% low and its ratio to the pre-SFT loss 11% low; the 10%-budget recipe continues in #122
- Research branch — [`codex/119-sft-lr-sweep`](https://github.com/marin-community/marin-logbooks/tree/codex/119-sft-lr-sweep)
- Notebook at commit — [`28740bd12b`](https://github.com/marin-community/marin-logbooks/blob/28740bd12b11597b17faabb1d2e723b553db77d0/logbooks/119-sft-lr-sweep/notebook.md)
- Marin contributions — none yet
