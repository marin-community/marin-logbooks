# Which internal components drive Mochi SFT2's strict loops, and does dampening them cut loops without hurting scores?

- Task issue — [#198](https://github.com/marin-community/marin-logbooks/issues/198)
- Status — Completed; Layer 46 KV-group-0 OV push-pull quartet (`L46H02/03` `+` gas vs. `L46H00/01` `−` anti-copy brakes) + global `L35H01`/`L43H00` is causal: static 6-head push-pull (`Arm D`, 0.26% of heads) cuts macro runaway strict loops `43.23% -> 22.14%` (`#115` strict `45.05% -> 23.80%`, *p*=1.5e−19) and lifts 4-benchmark macro primary score `+10.57pp` (`42.81% -> 53.38%`, `70W/20L`, *p*=1.1e−7) with `0/250` rambling conversions; pure 3-head brake boost (`Arm C`, 0.13%) yields `+8.95pp`; top-14 loop MoE experts (`Arm B`) are causally null (`+0.36pp`, *p*=0.91); unsigned head dampening (`Arm A`) backfires (`−9.42pp`, *p*=1.3e−6)
- Research branch — [codex/198-mochi-loop-interp](https://github.com/marin-community/marin-logbooks/tree/codex/198-mochi-loop-interp)
- Notebook at commit — [Notebook](https://github.com/marin-community/marin-logbooks/blob/46631050673eb899177abe29ab31f0bd0da8ea25/logbooks/198-mochi-loop-interp/notebook.md)
- Marin contributions — None yet
