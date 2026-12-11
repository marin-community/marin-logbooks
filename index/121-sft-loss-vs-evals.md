# Does held-out SFT loss predict downstream eval accuracy for Snowball and Mochi?

- Task issue — [#121](https://github.com/marin-community/marin-logbooks/issues/121)
- Status — Active: across 32 Snowball SFT ablations, held-out loss tracks Micro210 (Spearman −0.76), but below 0.60 loss only TriviaQA, MMLU-Pro, AIME24 and OlympiadBench keep a clear trend; a vLLM loss scorer for fully trained checkpoints is in calibration
- Research branch — [`codex/121-sft-loss-vs-evals`](https://github.com/marin-community/marin-logbooks/tree/codex/121-sft-loss-vs-evals)
- Notebook at commit — [`b175ed3e94`](https://github.com/marin-community/marin-logbooks/blob/b175ed3e94a5070966900106a519911b445b754c/logbooks/121-sft-loss-vs-evals/notebook.md)
- Marin contributions — None yet
