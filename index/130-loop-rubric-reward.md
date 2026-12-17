# Loop/stall rubric judging and dense reward-model scaling

- Task issue — [#130](https://github.com/marin-community/marin-logbooks/issues/130)
- Status — Fits complete; public models [0.8B](https://huggingface.co/open-athena/loop-rubric-reward-qwen-0.8b-2026.12), [2B](https://huggingface.co/open-athena/loop-rubric-reward-qwen-2b-2026.12), [4B](https://huggingface.co/open-athena/loop-rubric-reward-qwen-4b-2026.12); collection pending service permission. Recommend 2B (MSE 0.111733, sign 92.46%); modest size gain, no aggregate 4B benefit. Full 71-run fit unlaunched. Report `s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/reward-model-scale-v1/comparison-v1/README.md` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2Fbenfeuer%2Floop-rubric-judge%2Freward-model-scale-v1%2Fcomparison-v1%2FREADME.md)).
- Research branch — [codex/130-loop-rubric-reward](https://github.com/marin-community/marin-logbooks/tree/codex/130-loop-rubric-reward)
- Notebook at commit — [Notebook](https://github.com/marin-community/marin-logbooks/blob/3d38ba4250f7f8e8d5d2ca6863bebe08bbda18cb/logbooks/130-loop-rubric-reward/notebook.md)
- Marin contributions — No contribution PR; experimental source preserved on the research branch
