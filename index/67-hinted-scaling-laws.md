# Do hinted scaling laws forecast Mochi and Snowball from small ladder rungs?

- Task issue — [#67](https://github.com/marin-community/marin-logbooks/issues/67)
- Status — Active: fitted on four Mix25 rungs, the hinted ensemble forecasts Mochi base at 0.425 unhinted OlympiadBench accuracy (90% interval 0.332–0.479; observed 0.378); fitted on three Snowflake rungs, every hinted forecast for Snowball base is about 0.11 against 0.362 observed; hinted scores order known SFT data changes correctly on small rungs (number corruption lowers hint AUC 17–62% in dose order; pre-registered direction right for 5 of 5 and 4 of 4 arms) but do not size them at scale; the eval and fits reproduce the paper's Delphi GSM8K results (251 of 252 cells within 3σ)
- Research branch — [codex/67-hinted-scaling-laws](https://github.com/marin-community/marin-logbooks/tree/codex/67-hinted-scaling-laws)
- Notebook at commit — [Notebook](https://github.com/marin-community/marin-logbooks/blob/ad1e04f38a5dd46a0e2d50ff683d2f147a0e9197/logbooks/67-hinted-scaling-laws/notebook.md)
- Marin contributions — [marin-community/marin#11891](https://github.com/marin-community/marin/pull/11891) (merged), [marin-community/marin#11905](https://github.com/marin-community/marin/pull/11905) (merged), [marin-community/marin#12569](https://github.com/marin-community/marin/pull/12569) (draft)
