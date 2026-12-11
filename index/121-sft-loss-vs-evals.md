# Does held-out SFT loss predict downstream eval accuracy for Snowball and Mochi?

- Task issue — [#121](https://github.com/marin-community/marin-logbooks/issues/121)
- Status — Active: held-out SFT loss tracks Micro210 across 32 Snowball SFT ablations (Spearman −0.76) and beats replay loss as a predictor, but below 0.60 loss only TriviaQA, MMLU-Pro, AIME24 and OlympiadBench keep a clear trend
- Research branch — [`codex/121-sft-loss-vs-evals`](https://github.com/marin-community/marin-logbooks/tree/codex/121-sft-loss-vs-evals)
- Notebook at commit — [`4532f00a5d`](https://github.com/marin-community/marin-logbooks/blob/4532f00a5d9c8cba75b5037729c6c89f05a81c89/logbooks/121-sft-loss-vs-evals/notebook.md)
- Marin contributions — None yet
