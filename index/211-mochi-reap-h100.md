# Can pruned Mochi 535B serve on one 8x H100 node?

- Task issue — [#211](https://github.com/marin-community/marin-logbooks/issues/211)
- Status — Active; all planned runs are finished. Use the quantized (experts-only MXFP8) version, on two 8x H100 nodes; don't use the REAP-pruned versions. REAP 50% fits on one node but costs 11 to 14 points on a 17-benchmark chat average. REAP 25% keeps the chat average within noise but cuts SimpleQA Verified from 22.6% to 4.9% or 8.7%, depending on the ranking. The experts in layers 0-2 can be removed from the full model with no measurable loss. Undecided: one test of a calibration mix with more chat and factual text
- Research branch — [codex/211-mochi-reap-h100](https://github.com/marin-community/marin-logbooks/tree/codex/211-mochi-reap-h100)
- Notebook at commit — [Notebook](https://github.com/marin-community/marin-logbooks/blob/3e8f8b0c9fdf26d2052bb5c7d6726b633f99b69a/logbooks/211-mochi-reap-h100/notebook.md)
- Marin contributions — [vllm#158](https://github.com/marin-community/vllm/pull/158), empty expert layers (open)
