# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""How much does learner feedback buy when a short-exercise bank has gaps?"""

import csv
import sys
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path

import numpy as np
from composition import ACTIONS, PARENTS, SEEDS, SKILLS, Arm, Array, Indices, World, make_world, run

EXPAND_AFTER = (24, 48, 72, 96)
CAPACITY = 12


class Expansion(StrEnum):
    LOCKED = "locked"
    BLIND = "blind"
    RARE = "rare"
    COUNTS = "counts"
    TRACE = "trace"
    COMPLETE = "complete"


@dataclass(frozen=True)
class Result:
    seed: int
    mode: Expansion
    shuffled: bool
    balanced: float
    skewed: float
    new: int


class Bank:
    """Admit at most one missing exercise at each scheduled opportunity, then replay from the bank."""

    def __init__(self, seed: int, mode: Expansion):
        rng = np.random.default_rng([seed, 180])
        self.mode = mode
        self.present = np.zeros(SKILLS, dtype=bool)
        initial = SKILLS if mode == Expansion.COMPLETE else CAPACITY
        self.present[rng.permutation(SKILLS)[:initial]] = True
        self.visits = np.zeros(SKILLS)
        self.loss = np.zeros(SKILLS)
        self.tie = rng.random((PARENTS, SKILLS))
        self.lottery = rng.random((PARENTS, SKILLS))

    def __call__(self, i: int, parent: Indices, errors: Array, rate: float, difficulty: Array, explore: bool) -> int:
        self.visits[parent] += 1
        if self.mode == Expansion.TRACE:
            self.loss[parent] += errors
        elif self.mode == Expansion.COUNTS:
            self.loss[parent] += 1 - rate
        if i + 1 in EXPAND_AFTER and self.mode not in (Expansion.LOCKED, Expansion.COMPLETE):
            priority = (self.loss + 0.5) / (self.visits + 1)
            if self.mode == Expansion.RARE:
                priority = -self.visits
            elif self.mode == Expansion.BLIND:
                priority = np.zeros(SKILLS)
            candidate = np.argmax(np.where(self.present, -np.inf, priority + self.lottery[i] * 1e-8))
            self.present[candidate] = True
        replay = self.tie[i] if explore else difficulty + self.tie[i] * 1e-8
        return int(np.argmax(np.where(self.present, replay, -np.inf)))


def decouple(world: World, seed: int) -> World:
    """Permute initial mastery across symbols without changing the correct actions."""
    rng = np.random.default_rng([seed, 181])
    strength = world.logits[np.arange(SKILLS), world.offsets]
    logits = np.zeros((SKILLS, ACTIONS))
    logits[np.arange(SKILLS), world.offsets] = rng.permutation(strength)
    return replace(world, logits=logits)


def report(rows: list[Result]) -> None:
    draws = np.random.default_rng(182).integers(SEEDS, size=(10000, SEEDS))
    for shuffled in (False, True):
        print("permuted initial mastery", shuffled)
        scores = {}
        for mode in Expansion:
            subset = [r for r in rows if r.mode == mode and r.shuffled == shuffled]
            assert [r.seed for r in subset] == list(range(SEEDS, 2 * SEEDS))
            scores[mode] = np.array([[r.balanced, r.skewed] for r in subset]) * 100
            print(mode, "balanced and skewed", np.round(scores[mode].mean(axis=0), 3))
        for control in Expansion:
            if control == Expansion.TRACE:
                continue
            delta = scores[Expansion.TRACE][:, 0] - scores[control][:, 0]
            lower, upper = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
            print(f"trace minus {control}, pp: {delta.mean():.3f} [{lower:.3f}, {upper:.3f}]")


def main(path: Path) -> None:
    rows = []
    for seed in range(SEEDS, 2 * SEEDS):
        original = make_world(seed)
        for shuffled in (False, True):
            world = decouple(original, seed) if shuffled else original
            for mode in Expansion:
                bank = Bank(seed, mode)
                start = bank.present.sum()
                final = run(world, seed, Arm.REPLAY, bank)[-1]
                new = int(bank.present.sum() - start)
                assert new == (0 if mode in (Expansion.LOCKED, Expansion.COMPLETE) else len(EXPAND_AFTER))
                rows.append(Result(seed, mode, shuffled, final.balanced, final.skewed, new))
    report(rows)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(Result.__dataclass_fields__)
        writer.writerows((r.seed, r.mode, r.shuffled, r.balanced, r.skewed, r.new) for r in rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
