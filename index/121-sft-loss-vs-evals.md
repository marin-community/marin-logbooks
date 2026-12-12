# Does held-out SFT loss predict downstream eval accuracy for Snowball and Mochi?

- Task issue — [marin-logbooks#121](https://github.com/marin-community/marin-logbooks/issues/121)
- Status — Complete: across 32 Snowball SFT ablations, held-out SFT loss tracks Micro210 accuracy (Pearson −0.87), but below 0.60 loss the correlation drops to −0.47 and only knowledge-recall and competition-math benchmarks keep a clear trend; replay loss does not rank checkpoints and only flags over-aggressive learning rates; keep SFT loss as the primary screening signal and treat a replay-loss rise as a learning-rate warning
- Research branch — [`codex/121-sft-loss-vs-evals`](https://github.com/marin-community/marin-logbooks/tree/codex/121-sft-loss-vs-evals)
- Notebook at commit — [`4532f00a5d`](https://github.com/marin-community/marin-logbooks/blob/4532f00a5d9c8cba75b5037729c6c89f05a81c89/logbooks/121-sft-loss-vs-evals/notebook.md)
- Marin contributions — none yet
