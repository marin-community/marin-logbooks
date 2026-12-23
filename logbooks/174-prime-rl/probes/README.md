# Reproduce the CPU checks

The original measurements used Linux and Python 3.12 on CPU. Start in this archive's root at the evidence revision. Use separate environments for the two libraries. Allow local sockets. The unit suites do not require training infrastructure. Package installation and the optional live GitHub query require network access.

## MarinSkyRL

The Marin base is [3e96f12](https://github.com/marin-community/marin/tree/3e96f12aa9ef043191a67baa3f514c9143df6941). Use uv 0.13.5 or newer as required by the vendored project. The four test files cover buffer behavior, archival, batch assembly and a failure case in the advantage estimator. They do not exercise the distributed Levanter run branch.

```bash
export PROBES="$PWD/logbooks/174-prime-rl/probes"
export WANDB_MODE=offline HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1
(
  cd vendor/skyrl
  uv sync --frozen --extra cpu --group dev --python 3.12
  uv pip install --python .venv/bin/python coverage==7.18.0
  uv run --no-sync python -m coverage run --branch --source=skyrl-train/skyrl_train \
    -m pytest -q -o faulthandler_timeout=35 \
    skyrl-train/tests/test_rollout_buffer.py skyrl-train/tests/test_rollout_archive.py \
    skyrl-train/tests/cpu/test_batch_assembly.py skyrl-train/tests/cpu/test_rloo_all_fail_clamp.py
  uv run --no-sync python -m coverage json -o /tmp/mochi-174-marin.json
  uv run --no-sync python "$PROBES/marin_probe.py"
)
```

## Prime-RL

Check out [c55ee5b](https://github.com/PrimeIntellect-ai/prime-rl/tree/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c) in a separate directory. The four dependency commits are verifiers `cb3f8a0afedb339f0b3e5e7afeac2cefc48fd362`, renderers `817377dbbb695efe93e46a88851d83b71f8d7690`, pydantic-config `65b15dffba82d4be19efdaf8b2b9705cc1756be8` and prime-envs `489d8967e8853825d5b31c0c73f51303f34e575f`. The CPU environment used the inference imports, two example environments and no FlashInfer binary bundles or ModelExpress server binary. The command below assumes the exports above.

```bash
prime_dir="$(mktemp -d)"
git clone --no-checkout https://github.com/PrimeIntellect-ai/prime-rl.git "$prime_dir"
(
  cd "$prime_dir"
  git switch --detach c55ee5ba49d6b2e069126a6e0f19b825c9730f5c
  git -c url.https://github.com/.insteadOf=git@github.com: submodule update --init \
    deps/verifiers deps/renderers deps/pydantic-config deps/prime-envs
  uv sync --frozen --extra inference --package prime-rl --package reverse-text --package gsm8k \
    --no-install-package flashinfer-jit-cache --no-install-package flashinfer-cubin \
    --no-install-package modelexpress-server --no-dev --python 3.12
  uv pip install --python .venv/bin/python coverage==7.18.0 pytest==9.2.0 pytest-asyncio==1.5.0
  export GITHUB_REF_NAME=main
  .venv/bin/python -m coverage run --branch --source=src/prime_rl/orchestrator,src/prime_rl/transports \
    -m pytest -q tests/unit/orchestrator tests/unit/transports -rs
  .venv/bin/python -m coverage json -o /tmp/mochi-174-prime.json
  PYTHONPATH="$PWD" .venv/bin/python "$PROBES/prime_probe.py"
  .venv/bin/python "$PROBES/cap_probe.py"
)
```

The first fixture compares credit for the same seven graded answers. Marin also sees an eighth, masked infrastructure failure. Prime uses its GRPO unit-test helper with no length shaping. The second passes a six-token tool interaction to Prime’s actual `build_sample`. The controller fixture supplies synthetic queue measurements and tests the pause and resume callbacks. The scripts assert the credit and mask expectations. A controller recommendation can change between releases.

## Archived evidence

From the logbook directory run `uv run --no-project --python 3.12 python probes/summarize.py` to print the aggregate counts and check the arithmetic of the two other tables. Statement and branch percentages are calculated separately. The [module table](../evidence/coverage.csv) includes the Prime orchestrator and transports trees and a selection of Marin modules. The [milestones](../evidence/paper_milestones.csv) record the observed merge dates alongside the paper links.

## Contributor sample

To refresh the sample using an authenticated GitHub CLI, run this from the logbook directory.

```bash
uv run --no-project --python 3.12 python probes/cohorts.py > /tmp/mochi-174-cohorts.csv
```

The query fetches all pages for each month. It stops if the PR count or a fork discussion is incomplete. It aggregates public metadata in memory. Only monthly counts go to standard output. Standard error gives the five most frequent authors’ combined share of all merges. No identities are saved. A later query can change as PRs close, draft flags change or GitHub updates associations.

The `same` and `fork` rows partition the sample. `outside` and `fork_only_author` are separate, overlapping subsets of `fork`. Do not add them to the total. `reply_21d` is empty on same-repository branches, which were outside the reply analysis.

## Placement, packing and publication

At the root of the research branch, run the following command. The script declares its two Python dependencies. It uses CPU memory and builds metadata without allocating weights or touching accelerators.

```bash
PYTHONPATH="$PWD:$PWD/lib/skyrlrecipe/src:$PWD/vendor/skyrl/skyrl-train" uv run --no-project --python 3.12 logbooks/174-prime-rl/probes/geometry.py
```

[geometry.py](geometry.py) exercises three independent functions from the archived Marin tree.

* `plan_nvlink_roles` receives a single learner role. The comparison calls `plan_locality_groups` with the learner split into 64-GPU claims at the same total allocation. It checks packing feasibility only. Production would also need changes to role selectors and physical rank placement.
* `build_schedule` receives synthetic inventories with 48 layers, 384 routed experts, 3,072-wide latent and intermediate dimensions, BF16 gate/up and down projections and a single serving pipeline stage. Each sender owns contiguous experts in a bank. Multiple banks describe identical **hypothetical** copies. The default election sees all copies. In the alternative only the copy numbered `layer % copies` advertises each expert. The script checks the destination list for every expert transfer. Counts include local groups created by the planner. The inventories omit dense tensors. The logical byte totals exclude verification, transport overhead and physical network effects.
* `split_online` partitions 4, 5, 9 and 17 full 262,144-token packs with two synthetic documents per pack. These have fractional masks, masked model tokens and tool spans with no routes. A single miniature route channel keeps this a CPU check. Reconstruct the four channels by predictor location after expanding each slice. The packer knows about total lanes and context shards. It cannot validate model storage, replica placement, accelerator execution or policy versions. The 128- and 256-GPU inputs test indexing only.

These comparisons are independent. A successful schedule or pack split cannot establish that a proposed layout can train.

## Does the order of packs within a lane matter?

Use the same pinned Prime checkout as above. Extract just the planner and its type definitions to a fresh directory. This imports the unmodified partition function without starting Prime's transport package. Run from the archive root.

```bash
planner="$(mktemp -d)"
git -C "$prime_dir" archive c55ee5ba49d6b2e069126a6e0f19b825c9730f5c \
    src/prime_rl/trainer/rl/planner.py src/prime_rl/transports/batch/types.py | tar -xf - -C "$planner"
PYTHONPATH="$planner/src" uv run --no-project --python 3.12 logbooks/174-prime-rl/probes/pass_order.py
```

[pass_order.py](pass_order.py) fixes 32 full packs. Each contains one, two, four or eight equal-length documents. The first fixture has eight packs of each kind. The second has 3, 5, 10 and 14 respectively. Shuffle each set with seeds 0–99. Count within-document causal query-key pairs. Compare the strided order from Marin's splitter with [Prime's balanced_partition](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/src/prime_rl/trainer/rl/planner.py#L161-L167), then sort each of Prime's lanes by descending cost. Keep each pack intact.

The two calculations model lanes waiting at the end of an update or after each pass. Divide both by total pairs per lane averaged across lanes. This is a counterexample search with synthetic lengths. It omits context sharding within a pack, non-attention work, router skew, padding kernels, network time and overlap. It exercises only Prime's partition routine. No trainer, transport, objective or actual timing is involved.
