# Does within-recipe agentic SFT data scaling reproduce on Snowball?

- Task issue — [#134](https://github.com/marin-community/marin-logbooks/issues/134)
- Status — Active; four SFT endpoints and their verified HF exports are complete. The final 94,334-trace arm is training. Baseline Harbor evaluation v5 is starting after preflight environment and secret-binding fixes; no trials scored in previous attempts. A temporary 136-H100 ceiling permits one eight-H100 evaluation server alongside training, then returns to 128. Model evaluations stay sequential on one frozen execution tree; no Harbor scaling scores yet.
- Research branch — [codex/134-snowball-sft-scaling](https://github.com/marin-community/marin-logbooks/tree/codex/134-snowball-sft-scaling)
- Notebook at commit — [Notebook](https://github.com/marin-community/marin-logbooks/blob/433945e7491e53813a72399fc6824cbc22064657/logbooks/134-snowball-sft-scaling/notebook.md)
- Marin contributions — None yet
