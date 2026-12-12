# Does Adam on Snowball's expert weights beat MuonH in Exp7 SFT?

- Task issue — [marin-logbooks#128](https://github.com/marin-community/marin-logbooks/issues/128)
- Status — Active: SFT complete for both arms; Adam has lower train loss but higher held-out loss (0.492 vs 0.462), and leads on 7 of 11 scored mini chat evaluations within noise; agent evaluations, judged evaluations, and RL continuation blocked
- Research branch — [`codex/128-exp7-adam-expert-banks`](https://github.com/marin-community/marin-logbooks/tree/codex/128-exp7-adam-expert-banks)
- Notebook at commit — [`3b2b1e0fb`](https://github.com/marin-community/marin-logbooks/blob/3b2b1e0fbabf4778ece4bf34af53820d77f4de0d/logbooks/128-exp7-adam-expert-banks/notebook.md)
- Marin contributions — [marin#12914](https://github.com/marin-community/marin/pull/12914) (draft: Exp7 preset with Adam on the expert weights)
