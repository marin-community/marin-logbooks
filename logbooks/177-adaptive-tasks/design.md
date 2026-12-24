## 2 · What Marin should change

**Try one offline round of targeted practice. Keep the trainer and evaluator fixed.** Marin has already made a model better at the tasks its generator writes. The open question is whether a different author would notice the improvement.

### What happened when Marin tried this?

The [earlier loop](https://github.com/marin-community/marin/pull/9626) turned failures into proposed capabilities, new tasks and SkyRL batches. The [paired experiment](https://github.com/marin-community/marin/pull/10623) compared the original Smartie pool against a nominal 50% synthesized mix. Both arms took the same number of steps, with 32 groups of eight attempts per step. Here are differences in percentage points, with four evaluation attempts per task.

| Learner | Generator’s probes | Separate Smartie validation |
| --- | ---: | ---: |
| Snowball 67B-A2B, 60 steps, seed 0 | **+27.1** [23.0, 31.4] | **−5.1** [−7.8, −2.4] |
| Qwen3-4B, 240 steps, seed 1 | +20.5 on held-out families | +0.2 [−2.9, 3.3] |
| Qwen3-4B, 240 steps, seed 2 | +39.8 on held-out families | −2.4 [−5.2, 0.2] |

Snowball went from 54.9% to 82.0% on 214 probes and from 49.9% to 44.8% on 300 Smartie tasks. Qwen’s result suggests some transfer across ideas inside the generator. The wider effect remains uncertain. The intervals resample tasks within a run. The pool was 82.6% structural closure, and matching steps left authoring cost uncontrolled. The [historical implementation](https://github.com/marin-community/marin/tree/cb5a332a5b7f137fcee0eaccbfc36503a0037328/experiments/post_training/rsi) is on a closed PR.

Choosing from a bank deserves a strong baseline too. [Within-family ranking](https://github.com/marin-community/marin/pull/12313#issuecomment-7204265224) yielded 18.4% more useful groups per token on Qwen, with a broad effect of +0.69 points [−9.03, 10.42]. A [different Snowball allocation](https://github.com/marin-community/marin/pull/12313#issuecomment-7232611269) had opposite signs across seeds. Mixed groups tell us about the training signal. Transfer needs its own measurement.

### How to turn one failed group into a decision

1. **Check what failed.** Join [Finestore attempts](https://github.com/marin-community/marin/blob/317abff4e805f5105bffc302760d982fb511d198/lib/finestore/src/finestore/rl/rollouts.py#L181-L222) by run, policy step, task and group. Retain the attempt count, full reward vector, status, finish reason, verifier version and cost, including discarded groups. Restrict author input to training attempts. Retry infrastructure failures, route caps and loops to completion analysis and quarantine contradictions. A [GSM8K answer-format mismatch](https://github.com/marin-community/marin/issues/8765#issuecomment-5471696465) drove a score to zero. [35 of 40 rechecked early Polaris zero groups](https://github.com/marin-community/marin/issues/13681#issuecomment-7931162731) had defects. That is a warning about a selected sample.
2. **Try the cheapest teaching action.** For a verified recurring mistake, first retrieve a matching existing task. If none exists, ask Taskforge for one simpler sibling that preserves the failed operation. For example, if the first wrong line is a sign change in an equation, vary the coefficients and keep the sign change. Check the solution independently by substitution. Revisit the original difficulty without a hint. If the learner needs an example instead, compare [prefix-preserving trace repair](https://github.com/marin-community/marin-logbooks/issues/154) separately.
3. **Protect the test.** Use a fresh child ID. [Repair preserves source identity](https://github.com/marin-community/marin/blob/317abff4e805f5105bffc302760d982fb511d198/lib/taskforge/README.md#L46-L67). Save parent, root, template, author input, revision and verifier hash in a lineage file. Add ancestor and template exclusion to [selection’s current overlap checks](https://github.com/marin-community/marin/blob/317abff4e805f5105bffc302760d982fb511d198/experiments/post_training/task_curation/selection.py#L632-L727). Freeze the independent panel before authors see failures. Keep the grader outside the author’s edit permissions. Run the [answer contract](https://github.com/marin-community/marin/blob/317abff4e805f5105bffc302760d982fb511d198/lib/taskcompendium/src/taskcompendium/pipeline/answer_contract.py#L171-L206), positive and negative controls, shortcuts and a blind audit. [Taskforge](https://github.com/marin-community/marin/blob/317abff4e805f5105bffc302760d982fb511d198/lib/taskforge/src/taskforge/stages/rules.py#L53-L152) already supports one hardening attempt and rollback. Its [default three solver trials and empty adversary list](https://github.com/marin-community/marin/blob/317abff4e805f5105bffc302760d982fb511d198/lib/taskforge/src/taskforge/policy/defaults/policy.json#L1-L31) need explicit overrides to measure the learner and probe shortcuts.
4. **Publish the next fixed selection between runs.** Preserve family counts and a random reserve. [SkyRL’s existing sampler](https://github.com/marin-community/marin/blob/317abff4e805f5105bffc302760d982fb511d198/vendor/skyrl/skyrl-train/skyrl_train/curriculum.py#L512-L532) sees discarded groups and counts any positive reward as solved. Partial credit deserves its [own handling](https://github.com/marin-community/marin/pull/12313#issuecomment-7300844732). [Batch quotas exclude adaptive sampling](https://github.com/marin-community/marin/blob/317abff4e805f5105bffc302760d982fb511d198/vendor/skyrl/skyrl-train/skyrl_train/config/rollout_validation.py#L55-L77), and the [curriculum preset also changes validation](https://github.com/marin-community/marin/blob/317abff4e805f5105bffc302760d982fb511d198/experiments/post_training/rl_presets.py#L523-L557). Materialize each arm as a locked `NAME@VERSION` selection. Keep live task mutation out of this comparison.

The first implementation can be a reader, a proposal file and a locked selection. ArtRL’s direction signal is a candidate input to that reader. Taskforge and Marin’s selection pipeline can stay in charge of admission.

## 3 · Experiments, in spending order

**The decision is whether to pay for information about the learner.** A generator that never sees a mistake might produce equally good practice. Here is how I would try to disprove the value of that information.

### Run first on CPU

| Check | Comparison | Decision it can change |
| --- | --- | --- |
| Split integrity | Rebuild the [procedural math pilot’s medium bin](https://github.com/marin-community/marin/blob/317abff4e805f5105bffc302760d982fb511d198/experiments/post_training/curriculum_rl/pool.py#L207-L249) with its [pinned dependency](https://github.com/marin-community/marin/blob/317abff4e805f5105bffc302760d982fb511d198/experiments/post_training/curriculum_rl/pool.py#L599-L619). Compare exact train/validation pairs and a widely separated seed range before length filtering. | Any identical pair blocks using that panel as evidence of generalization. |
| Rewrite decisions | Feed clean binary, failed, capped and partial-credit groups through the [real ArtRL SDK](https://github.com/facebookresearch/ArtRL/blob/3c65dcabdcdcffff224c5289b4354e20254a817d/art_rl/sdk.py#L339-L470). Compare a rule requiring complete, clean binary groups and passing controls. | Any unsafe direction requires a filter before authoring. These are constructed cases. |
| Historical replay | On the [published Big Mochi GPQA counts](https://github.com/marin-community/marin/issues/13731#issuecomment-7924957351), ask how many unanimous SFT failures would trigger simplification. Separate capped attempts and follow the same questions to RL step 200. | Test how much a cap filter changes the queue. Use only aggregate evaluation counts for this diagnostic. Never feed benchmark material to a generator. |
| Small learning test | Train a tabular policy on four-instruction programs. Compare fixed practice, adaptive selection, short exercises chosen blindly, by parent success, or by the failed instruction. Match action counts and test new programs over 32 paired seeds. | If targeting cannot beat simple practice even with precise error locations, improve the control or the diagnosis before buying teacher calls. A win only establishes that the mechanism can work here. |

### Next, one narrow Marin comparison

1. **Split before synthesis.** Choose a rule-graded skill with repeated natural errors, such as sign changes. Hold out entire parent trees, problem templates and an independent author’s test set. Keep a separate development panel for choices and a broad retention panel. Reserve all three from the author, its retrieval store and every verifier-tuning loop. Blindly check a sample of diagnoses. Require valid positive controls, failing wrong-answer controls and zero known overlaps.
2. **Screen alternatives at one frozen checkpoint.** Start with 10% of the training budget inside a fixed family mix. Preserve the other 90%. Use the same parent opportunities, generator, proposal limit and verification budget for C–E. Keep hints and answers out of learner inputs.

| Arm | What buys the 10% | What we learn |
| --- | --- | --- |
| A | Uniform original tasks | Baseline |
| B | Rank existing tasks by historical outcomes with a random reserve | Is selection enough? |
| C | Fresh siblings from the same parent stream, blind to attempts | Does more variety help? |
| D | Same author plus counts of valid outcomes | Does knowing the difficulty help? |
| E | Same counts plus redacted failures, no memory | Is the error trace worth reading? |

Use [Snowball `data-short`](https://github.com/marin-community/marin/blob/317abff4e805f5105bffc302760d982fb511d198/docs/recipes/rl-experiments.md#L14-L22) for viable locked selections. It estimates roughly two H100-hours per 256 × 4 screen. Also report verifier defects, cap rate, accepted yield and useful groups per dollar. This screen measures feasibility. Preserve [the required exclusions](https://github.com/marin-community/marin/blob/317abff4e805f5105bffc302760d982fb511d198/docs/recipes/rl-experiments.md#L385-L391) and count every rejected proposal, retry and discarded group.

3. **Train only the informative contrasts.** Start on a small supported learner with paired seeds, immutable manifests and identical initial weights. Use development results to select one adaptive variant. Carry A, B, C and that variant into confirmation. Compare D with E directly before attributing anything to traces. On Snowball, [`data-medium`](https://github.com/marin-community/marin/blob/317abff4e805f5105bffc302760d982fb511d198/experiments/post_training/snowball_rl.py#L578-L586) uses 40 H100s for 25 updates and has no built-in guards. Budget a pilot before replication. Run the independent panel explicitly alongside EvalLite at steps 0 and 25. Hold decoding and token limits fixed.
4. **Make the spending decision.** Primary outcome is the change in unaided pass@1 on independently authored tasks at matched end-to-end cost. Charge author and judge calls, verification, rollout tokens, GPU time and waiting separately. Match total dollars within 5% and report a matched-step sensitivity. Show every seed, resample paired seeds and task roots, and report caps, partial rewards and family regressions. Proposed scale gate after a variance pilot and power calculation is a lower 95% bound above zero versus both B and C, with broad accuracy loss bounded below one point. Predeclare the comparisons and multiplicity correction. An inconclusive result buys no scale-up.

### Only after transfer

Add one feature at a time. Try memory versus no memory, a second round using fresh versus stale failures, and an assisted demonstration versus a sibling with the same spend. Replay the winning data on a fresh student. Consider SOAR-style learning-progress rewards only if that replay transfers. If improvement stays inside the generator’s families, return to the independent error sample and revise the diagnosis.
