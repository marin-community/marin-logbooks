# #105 loop-judge launch branch

This branch preserves the launch code of the #105 loop-judge experiment (marin-community/marin-logbooks#105). Until 2026-12-11 it was the head of marin-community/marin PR #12840 (`run105-launch`, commit 733e0ce70c). The PR was closed without merging because:

- later launches come from the combined #105+#115 branch;
- the #105 training mix is pinned on Marin main as a selection recipe in marin-community/marin#12957;
- the PR's base, marin-community/marin#12814, has merged.

The branch holds the launch binding and the fixes that the first six launches of the pair needed:

- the .131 launch protocol: Megatron checkpoint shape, vLLM compile settings, environment and trace retention;
- interactive priority;
- the repaired calibforge release, with durable run output;
- the 48-node GB200 layout (3 racks × 16);
- the step-400407 Mochi SFT initializer;
- the math_tir tool.

Reviewers asked for code that can reproduce the .6 run (PR #12840 review, 2026-12-04). This branch is that code: check out commit 733e0ce70c and run the launch entry point in `experiments/` that the PR #12840 description names.
