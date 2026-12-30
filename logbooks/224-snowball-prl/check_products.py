# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Exercise isomeric scoring and repeated-gram filtering with RDKit installed."""

from experiments.post_training.pedagogical_rl.reactions import Reaction, canonical, first_occurrences


def main() -> None:
    product = canonical("C[C@H](O)CO")
    assert product
    row = Reaction("test", (), product, "")
    assert row.correct(f"<answer>{product}</answer>", "stop")
    assert not row.correct("<answer>C[C@@H](O)CO</answer>", "stop")
    assert not row.correct(f"<answer>{product}</answer>", "length")
    demo = row.lesson(f"<student_thinking>Example</student_thinking><answer>{product}</answer>", "stop")
    assert demo and row.correct(demo.target(), "stop")
    assert first_occurrences([1, 2, 3, 4, 1, 2, 3, 4, 5]) == [0, 1, 2, 3, 4, 5, 6, 8]


if __name__ == "__main__":
    main()
