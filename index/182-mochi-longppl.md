# Where do Mochi and Qwen use distant context?

- Task issue — [#182](https://github.com/marin-community/marin-logbooks/issues/182)
- Status — Keep 16× sampling. At D1024, 32× improved full-context loss at 128 updates across three shuffles. At 254 it increased the gain over 4K because short-context loss worsened more than full-context loss. At 128 updates the baseline needed an estimated 1.36× as many tokens to match the gain, below the early 5.22× forecast.
- Research branch — [codex/182-mochi-longppl](https://github.com/marin-community/marin-logbooks/tree/codex/182-mochi-longppl)
- Notebook at commit — [Notebook](https://github.com/marin-community/marin-logbooks/blob/5b9a97180f0c265dd78ecef914f882361969092e/logbooks/182-mochi-longppl/notebook.md)
- Marin contributions — None yet
