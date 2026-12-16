# Do hint-compute laws forecast larger models on leak-free hinted OlympiadBench?

- Task issue — [#144](https://github.com/marin-community/marin-logbooks/issues/144)
- Status — Results in: with the answer masked out of the hints, accuracy at a full masking hint falls from 0.647 to 0.214 on Delphi 1e23 and from 0.605 to 0.225 on Mix25 d1536, and every Delphi rung through 1e21 scores at most 0.038 at any hint level; laws refitted per family still underforecast the largest model with hints (Delphi 1e23: 0.167 forecast, 0.214 observed at H = 1), and unhinted forecasts for Mochi base and Snowball base remain unreliable
- Research branch — [codex/144-leak-free-hinted-olympiadbench](https://github.com/marin-community/marin-logbooks/tree/codex/144-leak-free-hinted-olympiadbench)
- Notebook at commit — [Notebook](https://github.com/marin-community/marin-logbooks/blob/d80be928293913751b2094480c1e13848d9b495c/logbooks/144-leak-free-hinted-olympiadbench/notebook.md)
- Marin contributions — [marin-community/marin#12569](https://github.com/marin-community/marin/pull/12569) (open)
