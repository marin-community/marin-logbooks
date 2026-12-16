# How much does masking on hinted OlympiadBench depend on the answer being visible?

- Task issue — [#144](https://github.com/marin-community/marin-logbooks/issues/144)
- Status — Complete: supporting analysis for #67; with the final answer redacted from the hints, accuracy at a full masking hint falls from 0.647 to 0.214 on Delphi 1e23 and from 0.605 to 0.225 on Mix25 d1536, and every Delphi rung through 1e21 scores at most 0.038 at any hint level; the paper's GSM8K masking keeps the answer (visible in 248 of 256 full hints), and #67's forecasts follow that protocol
- Research branch — [codex/144-leak-free-hinted-olympiadbench](https://github.com/marin-community/marin-logbooks/tree/codex/144-leak-free-hinted-olympiadbench)
- Notebook at commit — [Notebook](https://github.com/marin-community/marin-logbooks/blob/010803c9238de1297f58fb5c369938ad116509a0/logbooks/144-leak-free-hinted-olympiadbench/notebook.md)
- Marin contributions — [marin-community/marin#12569](https://github.com/marin-community/marin/pull/12569) (open)
