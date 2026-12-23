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
