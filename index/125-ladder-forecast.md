# Can small-width ladders forecast large-checkpoint SFT recipe results?

- Task issue — [marin-logbooks#125](https://github.com/marin-community/marin-logbooks/issues/125)
- Status — Active: with each Snowflake rung reading its Snowball pilot's own 4,800 rows, the ladder forecasts Snowball's held-out SFT loss ratio with nothing fitted on Snowball, mean absolute error 0.038 on 20 of 21 recipes against 0.063 for guessing the average (0.043 on 19 when the rungs match only the row count); it does not order the recipes Snowball measured within 0.05 of each other; for Mochi, short pilots on Mochiko rank nine recipes (rank correlation 0.97) but miss the level (0.047 against 0.026 for guessing), and exact-row pilots on two Mochi recipes are training
- Research branch — [`codex/125-ladder-forecast`](https://github.com/marin-community/marin-logbooks/tree/codex/125-ladder-forecast)
- Notebook at commit — [`d7345a24d7`](https://github.com/marin-community/marin-logbooks/blob/d7345a24d7d8d55e9890e841583064b5c43eb313/logbooks/125-ladder-forecast/notebook.md)
- Marin contributions — none yet
