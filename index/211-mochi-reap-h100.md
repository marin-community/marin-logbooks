# Can pruned Mochi 535B serve on one 8x H100 node?

- Task issue — [#211](https://github.com/marin-community/marin-logbooks/issues/211)
- Status — Active. Do not use either pruned model as a general replacement. Removing 50% of the routed experts fits on one node but costs 13.6 points on a 17-benchmark chat average. Removing 25% keeps the chat average within noise but cuts SimpleQA Verified from 22.6% to 4.9%, and is not expected to fit. For H100, use the unpruned 8-bit model on two nodes. Undecided: one test of a calibration mix with more chat and factual text
- Research branch — [codex/211-mochi-reap-h100](https://github.com/marin-community/marin-logbooks/tree/codex/211-mochi-reap-h100)
- Notebook at commit — [Notebook](https://github.com/marin-community/marin-logbooks/blob/f68b7abd6921aafbfb30cc64a7d7e2268f7e6aa4/logbooks/211-mochi-reap-h100/notebook.md)
- Marin contributions — [vllm#158](https://github.com/marin-community/vllm/pull/158), empty expert layers (open)
