# Which learning rate should the 10%-budget, 10%-replay Mochi SFT use?

- Task issue — [marin-logbooks#122](https://github.com/marin-community/marin-logbooks/issues/122)
- Status — Complete: with three data seeds per point, 10×, 12× and 16× the Mochi rule tie on held-out SFT loss on the Mix25 ladder and differ in retention by ten times the seed noise (replay loss up about 3%, 3.5–4% and 4.5–5.5%), so 10× is the best trade; given the hero's measured pre-SFT loss, the ratio forecast lands within 2% at the rule on one 1,500-update hero run; no hero run above the rule exists
- Research branch — [`codex/122-sft-small-mix-lr`](https://github.com/marin-community/marin-logbooks/tree/codex/122-sft-small-mix-lr)
- Notebook at commit — [`6e4cb83ba8`](https://github.com/marin-community/marin-logbooks/blob/6e4cb83ba8588b1981bad0cb136564ccb3902ae9/logbooks/122-sft-small-mix-lr/notebook.md)
- Marin contributions — none yet
