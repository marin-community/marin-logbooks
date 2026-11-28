# Research question

- Task issue — [#91](https://github.com/marin-community/marin-logbooks/issues/91)
- Status — Data sweep paused. Control .715 scored 0.6118904207; final .719 scored 0.5862276597. Arm S (.731, 150 steps) reached full step 15; L3 (.732, MuonH 3e-5/50) passed CPU preflight and joined all 36 GPU tasks at 18:00 EST on 2026-11-28 with 813 GiB. Its engines are starting; the first full step is pending. L10 awaits a training slot. The arms share .715's exp3-v5 step-2100 initializer, unchanged 93,338-row training pool and one 200-row validation subset retained in training. .726 failed with a host OOM after step 49; full-state recovery from native45 is prepared. .728 continues unchanged with its Calibforge grader-defect caveat. Arm results remain pending.
- Research branch — [codex/91-mochi-rl-data-campaign](https://github.com/marin-community/marin-logbooks/tree/codex/91-mochi-rl-data-campaign)
- Notebook at commit — [Notebook](https://github.com/marin-community/marin-logbooks/blob/6642bbe581/logbooks/91-mochi-rl-data-campaign/notebook.md)
- Marin contributions — [Rejected-group telemetry #12450](https://github.com/marin-community/marin/pull/12450); [experimental source and recovery](https://github.com/marin-community/marin/commit/d0f0621e8e1928a36b5eecad037e29fd2eba08f9); related wider grid [#12103](https://github.com/marin-community/marin/issues/12103)
