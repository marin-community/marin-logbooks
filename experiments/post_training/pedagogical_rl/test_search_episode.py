# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.pedagogical_rl.search_episode import Episode


def test_retrieval_deduplicates_hits_and_excludes_observations_from_loss():
    trace = Episode("question")
    query = trace.advance([10, 11], "<search>book prize</search>", "Novel", "Which book?")
    assert query == "book prize"
    trace.observe(["a", "x"], [12, 13, 14], ["a", "b", "c"])
    trace.advance([15], "The answer is Novel. <search>author</search>", "Novel", "Which book?")
    trace.observe(["a", "b"], [16], ["a", "b", "c"])
    assert trace.actions == [0, 1, 5]
    assert trace.reward == 2 / 3
    assert not trace.early


def test_early_answer_penalty_survives_later_success():
    trace = Episode("question")
    trace.advance([1], "The answer is Novel. <search>author</search>", "Novel", "Which book?")
    trace.observe(["a"], [2], ["a"])
    assert trace.early
    assert trace.reward == 0
