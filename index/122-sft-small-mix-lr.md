# Which learning rate should the 10%-budget, 10%-replay Mochi SFT use?

- Task issue — [marin-logbooks#122](https://github.com/marin-community/marin-logbooks/issues/122)
- Status — Active: on the Mix25 ladder, 10×, 12× and 16× the Mochi rule reach the same held-out SFT loss (0.045–0.070 nats below the rule) and differ in retention (replay loss up 2–4%, 3–5% and 4–7%); 10× and 12× are interpolated until their runs finish, and no hero measurement exists for this recipe yet
- Research branch — [`codex/122-sft-small-mix-lr`](https://github.com/marin-community/marin-logbooks/tree/codex/122-sft-small-mix-lr)
- Notebook at commit — [`6708bef2bb`](https://github.com/marin-community/marin-logbooks/blob/6708bef2bbe9546309eeee53558df5d21049dde9/logbooks/122-sft-small-mix-lr/notebook.md)
- Marin contributions — none yet
