# Frozen Snowball 64K AgentX serving replay

- Task issue — [#113](https://github.com/marin-community/marin-logbooks/issues/113)
- Status — Archived. Per-layer KV retained on H100 after fixed-cohort replay. TPU layer scheduling remains open. Same-slice v6e replay met the throughput goal and exceeded the p90 latency allowance.
- Research branch — [codex/113-snowball-64k-agentx](https://github.com/marin-community/marin-logbooks/tree/codex/113-snowball-64k-agentx)
- Notebook at commit — [Notebook](https://github.com/marin-community/marin-logbooks/blob/fa11fced326a9290df70be4a473c0a7fbed1f9ce/logbooks/113-snowball-64k-agentx/notebook.md)
- Marin contributions — [v5p serving profile #12092](https://github.com/marin-community/marin/pull/12092), [v6e projections #12169](https://github.com/marin-community/marin/pull/12169), [decode loop #12041](https://github.com/marin-community/marin/pull/12041), [per-layer KV #12053](https://github.com/marin-community/marin/pull/12053)
