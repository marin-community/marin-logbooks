# Does within-recipe agentic SFT data scaling reproduce on Snowball?

- Task issue — [#134](https://github.com/marin-community/marin-logbooks/issues/134)
- Status — Active; four SFT endpoints and their verified HF exports are complete. The final 94,334-trace arm is training. Evaluation is blocked by Daytona's 45-snapshot quota: the frozen SWE cohort requires 100 distinct snapshots and Terminal Bench requires 89. A validated private serving transport is ready; the next baseline is unsubmitted pending a capacity plan. A temporary 136-H100 ceiling permits one eight-H100 evaluation server alongside training, then returns to 128. Model evaluations stay sequential; no valid Harbor scaling scores yet.
- Research branch — [codex/134-snowball-sft-scaling](https://github.com/marin-community/marin-logbooks/tree/codex/134-snowball-sft-scaling)
- Notebook at commit — [Notebook](https://github.com/marin-community/marin-logbooks/blob/61a8329a3fca6b366c809aadd59b892b0b12a3cb/logbooks/134-snowball-sft-scaling/notebook.md)
- Marin contributions — None yet
