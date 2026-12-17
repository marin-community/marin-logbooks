# Does within-recipe agentic SFT data scaling reproduce on Snowball?

- Task issue — [#134](https://github.com/marin-community/marin-logbooks/issues/134)
- Status — Active. After restoring the missing end-of-turn stop token, [Phase 1 SWE-100 scores](https://github.com/marin-community/marin-logbooks/issues/134#issuecomment-7727080415) rose from 2.01% at 1,000 training traces to 46.23% at 3,162 and 54.76% at 94,334. The October base scored 36.70%. [Complete AIME runs](https://github.com/marin-community/marin-logbooks/issues/134#issuecomment-7803961943) lowered the five fine-tuned models’ reported scores by 3.93–10.86 percentage points.
- Research branch — [codex/134-snowball-sft-scaling](https://github.com/marin-community/marin-logbooks/tree/codex/134-snowball-sft-scaling)
- Notebook at commit — [Notebook](https://github.com/marin-community/marin-logbooks/blob/9fe447cf63b74235310df5f48ed94cb9556b1189/logbooks/134-snowball-sft-scaling/notebook.md)
- Marin contributions — [Preserve generation settings in Grug exports #13427](https://github.com/marin-community/marin/pull/13427), [Exclude inference transport failures from Harbor scores #13446](https://github.com/marin-community/marin/pull/13446)
