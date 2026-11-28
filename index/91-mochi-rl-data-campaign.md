# Research question

- Task issue — [#91](https://github.com/marin-community/marin-logbooks/issues/91)
- Status — Data sweep paused 2026-11-28; in-flight runs finish unchanged. The best recorded control is .715 (MuonH 1e-5, 50 updates, Micro210 0.6118904207). Arm S (.731, 150 updates at MuonH 1e-5) is running with all 36 tasks on 08a; L3 (3e-5/50) and L10 (1e-4/50) await freed training slots. All arms use its exact exp3-v5 step-2100 initializer and unchanged 93,338-row training pool, independent fixed Adam, and one shared 200-row validation subset retained in training. New arm results are pending.
- Research branch — [codex/91-mochi-rl-data-campaign](https://github.com/marin-community/marin-logbooks/tree/codex/91-mochi-rl-data-campaign)
- Notebook at commit — [Notebook](https://github.com/marin-community/marin-logbooks/blob/14fe39b28f/logbooks/91-mochi-rl-data-campaign/notebook.md)
- Marin contributions — None yet; [experimental source](https://github.com/marin-community/marin/commit/8b2362c1fdd3eb8958d1905fec560920f2a21d50), related wider grid [#12103](https://github.com/marin-community/marin/issues/12103)
