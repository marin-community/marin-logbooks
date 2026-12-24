# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""CPU diagnostics for task routing. No prompt, trajectory or answer is exported."""

import csv
import hashlib
import json
import sys
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import reasoning_gym
from art_rl.sdk import ArtRL

GPQA_SHA256 = "309bff8d9a25d27e08814446ad1173f01ca5c00bb539626308b8b9c21502ab32"
TRAIN_SEED = 102
VALID_SEED = 201
SEPARATE_SEED = 1_000_003
GROUP = 8


def medium(seed: int, size: int) -> list[tuple[str, str]]:
    """Mirror the medium bin in experiments/post_training/curriculum_rl/pool.py."""
    data = reasoning_gym.create_dataset(
        "chain_sum", size=size, seed=seed, min_terms=3, max_terms=4, min_digits=2, max_digits=3
    )
    return [(row["question"], row["answer"]) for row in data]


def check_split() -> None:
    assert version("reasoning-gym") == "0.1.25"
    train = medium(TRAIN_SEED, 1200)
    train_set = set(train)
    print("train size, unique:", len(train), len(train_set))
    for seed in (VALID_SEED, SEPARATE_SEED):
        valid = medium(seed, 128)
        print(
            "validation seed, size, unique, matching training pairs:",
            seed,
            len(valid),
            len(set(valid)),
            sum(pair in train_set for pair in valid),
        )
        if seed == VALID_SEED:
            print(
                "matches at predicted offset:", sum(pair == train[i + seed - TRAIN_SEED] for i, pair in enumerate(valid))
            )


@dataclass(frozen=True)
class Case:
    name: str
    rewards: tuple[float, ...]
    failed: int = 0
    capped: bool = False
    controls_ok: bool = True


def check_reporting() -> None:
    """Use the actual default reporting path. Apply the additional gate before routing."""
    low = (0.0,) * GROUP
    high = (1.0,) * GROUP
    cases = (
        Case("fail", low),
        Case("pass", high),
        Case("mixed", (0.0, 1.0) * 4),
        Case("infra", low, failed=8),
        Case("one_valid", low, failed=7),
        Case("length_limit", low, capped=True),
        Case("partial_low", (0.1, 0.2, 0.3, 0.4) * 2),
        Case("partial_high", (0.6, 0.7, 0.8, 0.9) * 2),
        Case("bad_control", low, controls_ok=False),
    )
    with TemporaryDirectory() as root:
        sdk = ArtRL(Path(root), run="probe", seed=177)
        print("case, default, gated")
        for case in cases:
            failed = [i < case.failed for i in range(GROUP)]
            reasons = ["error" if flag else ("length" if case.capped else "submit") for flag in failed]
            path = sdk.report(
                case.name,
                rewards=case.rewards,
                infra_failed=failed,
                finish_reasons=reasons,
                traces=["synthetic"] * GROUP,
            )
            raw = json.loads(path.read_text())["direction"] if path else "none"
            eligible = (
                case.controls_ok
                and len(case.rewards) == GROUP
                and not any(failed)
                and all(reason == "submit" for reason in reasons)
                and all(score in (0, 1) for score in case.rewards)
            )
            print(case.name, raw, raw if eligible else "none")
    for p in (0.1, 0.25, 0.5):
        print(
            "true pass probability, P(zero successes) in 4 / 8 / 16 independent draws:",
            p,
            [round((1 - p) ** n, 5) for n in (4, 8, 16)],
        )


def check_replay(path: Path) -> None:
    """Group the published GPQA contingency counts. Never access benchmark items."""
    assert hashlib.sha256(path.read_bytes()).hexdigest() == GPQA_SHA256
    with path.open() as data:
        rows = list(csv.DictReader(data))
    assert sum(int(row["n"]) for row in rows) == 198
    for key in ("sft_correct", "rl_correct"):
        print(key, sum(int(row["n"]) * int(float(row[key])) for row in rows), "/ 594")
    for key in ("caps", "sft_capped_flags"):
        for capped in (False, True):
            matrix = [[0] * 4 for _ in range(4)]
            for row in rows:
                if (int(row[key]) > 0) == capped:
                    matrix[int(float(row["sft_correct"]))][int(float(row["rl_correct"]))] += int(row["n"])
            print(key, "any cap", capped, "rows SFT 0..3, columns RL 0..3:", matrix)
            print(
                "zero in SFT, later >=1, later 3, total later passes:",
                sum(matrix[0]),
                sum(matrix[0][1:]),
                matrix[0][3],
                sum(i * n for i, n in enumerate(matrix[0])),
            )
    print("questions where cap counts differ:", sum(int(r["n"]) for r in rows if r["caps"] != r["sft_capped_flags"]))


if __name__ == "__main__":
    check_split()
    check_reporting()
    check_replay(Path(sys.argv[1]))
