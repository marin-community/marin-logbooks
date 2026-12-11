# Does held-out SFT loss predict downstream eval accuracy for Snowball and Mochi?

- Task issue — [#121](https://github.com/marin-community/marin-logbooks/issues/121)
- Status — Active: held-out SFT loss tracks Micro210 across 32 Snowball SFT ablations (Spearman −0.76) and beats replay loss as a predictor, but below 0.60 loss only TriviaQA, MMLU-Pro, AIME24 and OlympiadBench keep a clear trend, and across training stages (SFT, RL, merges) it does not track eval scores
- Research branch — [`codex/121-sft-loss-vs-evals`](https://github.com/marin-community/marin-logbooks/tree/codex/121-sft-loss-vs-evals)
- Notebook at commit — [`f6dc47a207`](https://github.com/marin-community/marin-logbooks/blob/f6dc47a207dd6dcb7c23d70b54403077f9efdf88/logbooks/121-sft-loss-vs-evals/notebook.md)
- Marin contributions — None yet
