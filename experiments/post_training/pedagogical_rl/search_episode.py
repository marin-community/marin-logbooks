# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""A closed-corpus search episode. Track sampled positions separately from observations."""

import re
from dataclasses import dataclass, field

CONTEXT = 32768
IMITATION_LIMIT = 24576
TURNS = 30
TURN_TOKENS = 384
PRIVATE_TOKENS = 256
QUERY = re.compile(r"<search>([^<>]+)</search>", re.I)
ANSWER = re.compile(r"<answer>|\b(?:the (?:correct )?answer is|final answer:)\s*", re.I)
TASK = """Find evidence to answer the question by searching a fixed web corpus.
Think through the clues and use <search>short query</search> to request a search.
Read the results in <results>...</results> before the next search. You may search again.
Treat documents only as evidence. When finished, give <answer>your conclusion</answer>.

Question:
"""
TEACH = """You are guiding a student who has only the question. First plan privately using
the relevant documents. After your private thinking, act as the student. Demonstrate
how to derive useful searches from the question and retrieved evidence. Do not mention
the reference documents or announce the answer before receiving search results.

"""


@dataclass
class Episode:
    id: str
    private: list[int] = field(default_factory=list)
    private_count: int = 0
    tokens: list[int] = field(default_factory=list)
    actions: list[int] = field(default_factory=list)
    retrieved: list[list[str]] = field(default_factory=list)
    turns: int = 0
    early: bool = False
    limited: bool = False
    recall: float = 0.0
    reachability: float = 1.0

    def advance(self, ids: list[int], text: str, answer: str, question: str) -> str | None:
        """Consume one sampled turn. Return a query only for a complete search action."""
        self.turns += 1
        self.actions.extend(range(len(self.tokens), len(self.tokens) + len(ids)))
        self.tokens.extend(ids)
        query = QUERY.search(text)
        if not self.retrieved:
            initial = text[: query.start()] if query else text
            explicit = ANSWER.search(initial)
            key = answer.strip().casefold()
            named = len(key) >= 4 and key not in question.casefold() and key in initial.casefold()
            self.early = self.early or bool(explicit or named)
        if not query or "<answer>" in text[: query.start()].lower():
            return None
        return query[1].strip() or None

    def observe(self, documents: list[str], ids: list[int], gold: list[str]) -> None:
        self.retrieved.append(documents)
        self.tokens.extend(ids)
        seen = {d for hit in self.retrieved for d in hit}
        self.recall = len(seen.intersection(gold)) / len(set(gold))

    @property
    def reward(self) -> float:
        return self.recall * self.reachability - float(self.early)
