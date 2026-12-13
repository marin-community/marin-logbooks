# Does within-recipe agentic SFT data scaling reproduce on Snowball?

- Task issue — [#134](https://github.com/marin-community/marin-logbooks/issues/134)
- Status — Active; four SFT endpoints and their verified HF exports are complete. The final 94,334-trace arm is training. Baseline Harbor evaluation v7 is running after real-account qualification of canonical declarative image builds, which create no named snapshots. It uses the validated private serving route and unchanged frozen cohorts. A temporary 136-H100 ceiling permits one eight-H100 evaluation server alongside training, then returns to 128. Model evaluations stay sequential on one frozen execution tree; no valid Harbor scaling scores yet.
- Research branch — [codex/134-snowball-sft-scaling](https://github.com/marin-community/marin-logbooks/tree/codex/134-snowball-sft-scaling)
- Notebook at commit — [Notebook](https://github.com/marin-community/marin-logbooks/blob/291b4eec4e243e24861e4911c36d4f1a8865e4f0/logbooks/134-snowball-sft-scaling/notebook.md)
- Marin contributions — None yet
