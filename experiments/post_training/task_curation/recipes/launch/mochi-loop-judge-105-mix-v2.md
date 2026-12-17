# #105 loop-judge mix-v2 pin

[marin-logbooks #105](https://github.com/marin-community/marin-logbooks/issues/105)
pins this mix in [`mochi-loop-judge-105-mix-v2.json`](mochi-loop-judge-105-mix-v2.json):
five released families — calibforge (lowered), curriculum_easy, polaris, reasoning_gym
and swe_rebench — each declared with its canonical Atlas `source_id`, with the frozen
`mochi-closure-115` protocol panel (64 tasks per family) excluded from the final mix.
Every family retains its full post-exclusion pool; the training arms weight steps per
family at rollout time rather than sampling the pool.

How each pinned input was built. The builders are checked in at the linked revisions,
which are not all on `main`:

| Pinned input | Builder |
| --- | --- |
| `mochi-closure-115` exclusions panel | [`structure_closure/mix_v2.py` @ `e58dc1b057`](https://github.com/marin-community/marin/blob/e58dc1b057b56648dc0715525692963635390f8f/experiments/post_training/structure_closure/mix_v2.py) with the six-family recipe at that revision |
| calibforge, lowered | [`task_curation/calibforge_rebuild.py` @ `b23070b880`](https://github.com/marin-community/marin/blob/b23070b880a7e17b8d15031e841735eda110aa09/experiments/post_training/task_curation/calibforge_rebuild.py) |
| curriculum_easy, polaris, reasoning_gym `2026.12.04.1` | [`task_curation/scripts/release_mint.py` @ `71f91c2cd0`](https://github.com/marin-community/marin/blob/71f91c2cd0a184350d1686f5ef4efd130ad60a5f/experiments/post_training/task_curation/scripts/release_mint.py) over the TaskTrove, Polaris and Nemotron Ultra converters |
| swe_rebench `2026.11.26.1` | [`task_curation/datasets/repair_releases.py` @ `71f91c2cd0`](https://github.com/marin-community/marin/blob/71f91c2cd0a184350d1686f5ef4efd130ad60a5f/experiments/post_training/task_curation/datasets/repair_releases.py); `datasets/swe_rebench_v2/sealed.py` consumes the cut and binds its receipts |
