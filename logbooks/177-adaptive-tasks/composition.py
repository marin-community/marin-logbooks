# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Small CPU policy-gradient experiment. The curriculum gets more information than the policy."""

import csv
import sys
from collections.abc import Callable
from dataclasses import astuple, dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np
from numpy.random import Generator
from numpy.typing import NDArray

Array = NDArray[np.float64]
Indices = NDArray[np.int64]
SKILLS = 24
WIDTH = 4
ACTIONS = 4
ATTEMPTS = 8
PARENTS = 192
LONG_ONLY = PARENTS * (WIDTH + 1) // WIDTH
LEARNING_RATE = 1.6
SEEDS = 32
TRAIN_SIZE = 512
TEST_SIZE = 1024
CHECKPOINTS = (0.5, 1.0)


class Arm(StrEnum):
    FIXED = "fixed"
    RANK = "rank"
    BALANCED = "balanced"
    REPLAY = "replay"
    BLIND = "blind"
    COUNTS = "counts"
    TRACE = "trace"
    SHUFFLED = "shuffled"


@dataclass(frozen=True)
class World:
    offsets: Indices
    logits: Array
    bank: Indices
    balanced: Indices
    skewed: Indices


@dataclass(frozen=True)
class Score:
    seed: int
    arm: Arm
    fraction: float
    decisions: int
    attempts: int
    informative_fraction: float
    balanced: float
    skewed: float
    rare_success: float


def programs(rng: Generator, n: int, used: set[tuple[int, ...]], weights: Array | None) -> Indices:
    """Keep even permutations of the same skill set together. Reject repeated instructions inside a program."""
    result = []
    while len(result) < n:
        for row in rng.choice(SKILLS, size=(n, WIDTH), p=weights):
            key = tuple(sorted(row.tolist()))
            if len(set(key)) == WIDTH and key not in used:
                result.append(row)
                used.add(key)
                if len(result) == n:
                    break
    return np.array(result, dtype=np.int64)


def make_world(seed: int) -> World:
    rng = np.random.default_rng([seed, 177])
    offsets = rng.integers(ACTIONS, size=SKILLS)
    initial = np.repeat([0.70, 0.40, 0.15], SKILLS // 3)
    logits = np.zeros((SKILLS, ACTIONS))
    logits[np.arange(SKILLS), offsets] = np.log((ACTIONS - 1) * initial / (1 - initial))
    shares = np.repeat([4.0, 2.0, 1.0], SKILLS // 3)
    weights = shares / shares.sum()
    used: set[tuple[int, ...]] = set()
    bank = programs(rng, TRAIN_SIZE, used, weights)
    balanced = programs(rng, TEST_SIZE, used, None)
    skewed = programs(rng, TEST_SIZE, used, weights)
    assert len(used) == TRAIN_SIZE + 2 * TEST_SIZE
    assert np.allclose(probabilities(logits)[np.arange(SKILLS), offsets], initial)
    return World(offsets, logits, bank, balanced, skewed)


def probabilities(logits: Array) -> Array:
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


def update(logits: Array, offsets: Indices, tasks: Indices, draws: Array) -> tuple[float, Array]:
    """Execute a group, update from exact whole-program reward and return diagnostics for the scheduler."""
    probs = probabilities(logits[tasks])
    actions = (draws[:, :, None] > probs.cumsum(axis=1)).sum(axis=2)
    correct = actions == offsets[tasks]
    reward = correct.all(axis=1).astype(float)
    # With mean-centered rewards the softmax baseline term sums to zero.
    advantages = reward - reward.mean()
    one_hot = np.eye(ACTIONS)[actions]
    logits[tasks] += LEARNING_RATE * np.mean(advantages[:, None, None] * one_hot, axis=0)
    return float(reward.mean()), 1.0 - correct.mean(axis=0)


def run(
    world: World,
    seed: int,
    arm: Arm,
    choose_short: Callable[[int, Indices, Array, float, Array, bool], int] | None = None,
) -> list[Score]:
    """Match action count. Keep parent proposals and random uniforms paired across child arms."""
    rng = np.random.default_rng([seed, 178])
    bank = world.bank
    schedule = rng.integers(len(bank), size=LONG_ONLY)
    draws = rng.random((LONG_ONLY, ATTEMPTS, WIDTH))
    child_draws = rng.random((PARENTS, ATTEMPTS, 1))
    tie = rng.random((LONG_ONLY, SKILLS))
    shuffle = np.array([rng.permutation(WIDTH) for _ in range(PARENTS)])
    strata = np.concatenate([rng.permutation(SKILLS) for _ in range(PARENTS // SKILLS)])
    explore = rng.random(LONG_ONLY) < 0.2
    candidates = rng.integers(len(bank), size=(LONG_ONLY, 16))
    parent_tries = np.zeros(SKILLS)
    parent_failures = np.zeros(SKILLS)
    child_tries = np.zeros(SKILLS)
    child_failures = np.zeros(SKILLS)
    logits = world.logits.copy()
    total = LONG_ONLY if arm in (Arm.FIXED, Arm.RANK) else PARENTS
    mixed = groups = decisions = 0
    scores = []
    for i in range(total):
        parent = bank[schedule[i]]
        if arm == Arm.RANK and not explore[i]:
            pool = bank[candidates[i]]
            difficulty = (parent_failures + 0.5) / (parent_tries + 1)
            parent = pool[np.argmin(abs(difficulty[pool].mean(axis=1) - 0.5))]
        rate, errors = update(logits, world.offsets, parent, draws[i])
        parent_tries[parent] += 1
        parent_failures[parent] += 1 - rate
        mixed += int(0 < rate < 1)
        groups += 1
        decisions += ATTEMPTS * WIDTH
        if total == PARENTS:
            jitter = tie[i] * 1e-8
            if arm == Arm.BALANCED:
                skill = strata[i]
            elif arm == Arm.REPLAY:
                difficulty = (child_failures + 0.5) / (child_tries + 1)
                if choose_short is None:
                    skill = strata[i] if explore[i] else np.argmax(difficulty + jitter)
                else:
                    skill = choose_short(i, parent, errors, rate, difficulty, bool(explore[i]))
            elif arm == Arm.BLIND:
                skill = parent[np.argmax(jitter[parent])]
            elif arm == Arm.COUNTS:
                difficulty = (parent_failures + 0.5) / (parent_tries + 1)
                skill = parent[np.argmax(difficulty[parent] + jitter[parent])]
            else:
                local = errors if arm == Arm.TRACE else errors[shuffle[i]]
                skill = parent[np.argmax(local + jitter[parent])]
            child_rate, _ = update(logits, world.offsets, np.array([skill]), child_draws[i])
            child_tries[skill] += 1
            child_failures[skill] += 1 - child_rate
            mixed += int(0 < child_rate < 1)
            groups += 1
            decisions += ATTEMPTS
        fraction = (i + 1) / total
        if fraction in CHECKPOINTS:
            success = probabilities(logits)[np.arange(SKILLS), world.offsets]
            assert decisions == fraction * ATTEMPTS * PARENTS * (WIDTH + 1)
            scores.append(
                Score(
                    seed,
                    arm,
                    fraction,
                    decisions,
                    groups * ATTEMPTS,
                    mixed / groups,
                    float(np.prod(success[world.balanced], axis=1).mean()),
                    float(np.prod(success[world.skewed], axis=1).mean()),
                    float(success[-(SKILLS // 3) :].mean()),
                )
            )
    return scores


def report(results: list[Score]) -> None:
    """Paired seed bootstrap. Intervals describe this simulated setting only."""
    draws = np.random.default_rng(179).integers(SEEDS, size=(10000, SEEDS))
    for fraction in CHECKPOINTS:
        samples = {}
        print(f"budget {fraction}, percent: balanced, skewed, rare instruction, mixed groups")
        for arm in Arm:
            rows = [r for r in results if r.fraction == fraction and r.arm == arm]
            assert [r.seed for r in rows] == list(range(SEEDS))
            samples[arm] = np.array([[r.balanced, r.skewed, r.rare_success, r.informative_fraction] for r in rows]) * 100
            print(arm, np.round(samples[arm].mean(axis=0), 3))
        for control in Arm:
            if control == Arm.TRACE:
                continue
            delta = samples[Arm.TRACE][:, 0] - samples[control][:, 0]
            interval = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
            print(
                f"trace minus {control}, pp: {delta.mean():.3f} [{interval[0]:.3f}, {interval[1]:.3f}]",
                "seeds ahead:",
                int((delta > 0).sum()),
            )


def main(path: Path) -> None:
    assert np.__version__ == "2.3.5"
    rows = []
    for seed in range(SEEDS):
        world = make_world(seed)
        for arm in Arm:
            rows.extend(run(world, seed, arm))
    report(rows)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(Score.__dataclass_fields__)
        writer.writerows(astuple(row) for row in rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
