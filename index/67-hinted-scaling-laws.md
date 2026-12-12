# Do hinted scores on the hero ladder forecast Mochi base accuracy?

- Task issue — [#67](https://github.com/marin-community/marin-logbooks/issues/67)
- Status — Active: fresh rollouts reproduce the paper's Delphi GSM8K results (251 of 252 cells within 3σ); on hinted OlympiadBench, laws fitted per recipe family (Delphi, Mix25, Snowflake) forecast the next rung up but underforecast larger models at every hint level (Delphi 1e23 at full masking hint: 0.45 forecast, 0.65 observed); fitted on all rungs, masking forecasts Mochi base at 0.33 (observed 0.38) and Snowball base at 0.12 (observed 0.36); AgenticBPB separates rungs and detects a known harmful SFT data change but forecasts Mochi and Snowball 13–38% too low
- Research branch — [codex/67-hinted-scaling-laws](https://github.com/marin-community/marin-logbooks/tree/codex/67-hinted-scaling-laws)
- Notebook at commit — [Notebook](https://github.com/marin-community/marin-logbooks/blob/a49becadd3ade09fb005fe830f83f02779a0157b/logbooks/67-hinted-scaling-laws/notebook.md)
- Marin contributions — [marin-community/marin#11891](https://github.com/marin-community/marin/pull/11891) (merged), [marin-community/marin#11905](https://github.com/marin-community/marin/pull/11905) (merged), [marin-community/marin#12569](https://github.com/marin-community/marin/pull/12569) (draft)
