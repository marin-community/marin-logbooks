# Can pruned Mochi 535B serve on one 8x H100 node?

- Task issue — [#211](https://github.com/marin-community/marin-logbooks/issues/211)
- Status — Active. Removing 50% of the routed experts fits on one node but costs 13.6 points on a 17-benchmark chat average; removing 25% costs 3.1 points and is not expected to fit. Open decision: test a calibration mix with more chat and factual text, or stop
- Research branch — [codex/211-mochi-reap-h100](https://github.com/marin-community/marin-logbooks/tree/codex/211-mochi-reap-h100)
- Notebook at commit — [Notebook](https://github.com/marin-community/marin-logbooks/blob/077958f3ba8fca44692bbce78f71084373bf7fd8/logbooks/211-mochi-reap-h100/notebook.md)
- Marin contributions — None yet
