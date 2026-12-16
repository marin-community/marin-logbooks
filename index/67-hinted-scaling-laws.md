# Do hinted scores on the hero ladder forecast Mochi base accuracy?

- Task issue — [#67](https://github.com/marin-community/marin-logbooks/issues/67)
- Status — Active: fresh rollouts reproduce the paper's Delphi GSM8K results (251 of 252 cells within 3σ); the hinted OlympiadBench scores recorded here used hints that showed the final answer in 263 of 421 full masking hints and are superseded by #144; corrected for fitting on every lower rung, the Delphi 1e23 masking forecast on those scores is 0.588 at H = 1 against 0.647 observed; AgenticBPB separates rungs and detects a known harmful SFT data change but forecasts Mochi and Snowball 13–38% too low
- Research branch — [codex/67-hinted-scaling-laws](https://github.com/marin-community/marin-logbooks/tree/codex/67-hinted-scaling-laws)
- Notebook at commit — [Notebook](https://github.com/marin-community/marin-logbooks/blob/c9485e04502fc73e958cd0b16d764834ae34b68f/logbooks/67-hinted-scaling-laws/notebook.md)
- Marin contributions — [marin-community/marin#11891](https://github.com/marin-community/marin/pull/11891) (merged), [marin-community/marin#11905](https://github.com/marin-community/marin/pull/11905) (merged), [marin-community/marin#12569](https://github.com/marin-community/marin/pull/12569) (draft)
