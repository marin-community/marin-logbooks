# Which learning rate should the 10%-budget, 10%-replay Mochi SFT use?

- Task issue — [marin-logbooks#122](https://github.com/marin-community/marin-logbooks/issues/122)
- Status — Active: with three data seeds per point, 10×, 12× and 16× the Mochi rule tie on held-out SFT loss on the Mix25 ladder (hero forecast 0.45–0.46 of the pre-SFT loss) and differ in retention by ten times the seed noise (replay loss forecast up 3.4%, 4.1% and 5.4%); at the rule the forecast is 0.526 ± 0.015 against 0.537 measured on a 1,500-update hero run; no hero run above the rule yet
- Research branch — [`codex/122-sft-small-mix-lr`](https://github.com/marin-community/marin-logbooks/tree/codex/122-sft-small-mix-lr)
- Notebook at commit — [`99c828308e`](https://github.com/marin-community/marin-logbooks/blob/99c828308e3ca2b95327b6b1b1ed042204dcdb6a/logbooks/122-sft-small-mix-lr/notebook.md)
- Marin contributions — none yet
