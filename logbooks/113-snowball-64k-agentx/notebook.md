---
title: "Frozen Snowball 64K AgentX serving replay"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/113"
related_issues: []
research_branch: "codex/113-snowball-64k-agentx"
marin_base_revision: "88f5e2579d0651ce268cf8762497ec502aa38af6"
archive_template_revision: "a4ac990ec8f0be4cb6174c843c4643c1df1987e8"
status: active
---

# Frozen Snowball 64K AgentX serving replay

Compare native Levanter with compiled vLLM on the same TPU type using the same
checkpoint, tokenizer, and 180-second AgentX replay at offered concurrency 128.
Use aggregate output tokens/s as the throughput metric and require native p90
time to first token within 20% of compiled vLLM. Measure route capture separately
and verify 65,535 exact prompt token IDs plus one generated token.

The research checkout starts from the same-slice v6e serving source and merges
[the final frozen workload source](https://github.com/marin-community/marin/commit/519efe680f74e0278c440e8aaaf71fcf2129c4c9).
The original main base of that workload change was
`e1742c045d2ce976c6c8a78d1cf9beb439f054c3`. See
[issue #113](https://github.com/marin-community/marin-logbooks/issues/113) for
the current conclusion.
