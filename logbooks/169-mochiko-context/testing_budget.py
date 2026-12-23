# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build a temporary byte-weighted book and code panel with checkpoint scores."""

import json

from .budget_scorecard import PILOTS
from .corpus import Example
from .long_agents import write_panel
from .prefix_swap import _hash


def budget_panel(tmp_path, examples=None):
    """Return the synthetic corpus path and a writer for matched 4K/full pilot scores."""
    if examples is None:
        examples = [
            Example(source, str(n), {"4k": "s", "full": "prefix s"}, token * n)
            for source, token in (("book", "a"), ("code", "é"))
            for n in (1, 3)
        ]
    corpus = tmp_path / "panel.gz"
    digest = write_panel(corpus, examples)

    def save(size, arm, steps, gain, *, run=None, qk=None, short_bpb=None):
        start = {"d512": 5083, "d768": 14769, "d1024": 39512, "d1536": 117386, "d2048": 222836}[size]
        tag = f"4f{arm[1:]}" if size == "d512" and arm.startswith("4") else arm
        run = run or PILOTS[size, arm]
        for t in steps:
            path = tmp_path / f"cg169-p65-{size}-65x{tag}-u{t}-a.jsonl"
            with path.open("w") as f:
                for doc in examples:
                    n = len(doc.target.encode())
                    short = 1.25 if short_bpb is None else short_bpb(t, doc)
                    for condition, prompt in doc.prompts.items():
                        row = dict(
                            source=doc.source,
                            uid=doc.uid,
                            condition=condition,
                            size=size,
                            stage="ctx65k",
                            checkpoint=f"root/{run}/2026.12.23/checkpoints/step-{start + t}",
                            bits=n * (short if condition == "4k" else short - gain(t, doc)),
                            n_bytes=n,
                            n_tokens=len(doc.target),
                            target_hash=_hash(doc.target),
                            prompt_hash=_hash(prompt),
                            dataset_hash=digest,
                            distance=None,
                            needles=None,
                            greedy_exact=None,
                            qk=qk,
                        )
                        if arm.endswith("g"):
                            row.update(qk=1.48, log_scaling_n_floor=16384, log_scaling_alpha=0.2, log_scaling_power=1.0)
                        f.write(json.dumps(row) + "\n")

    return corpus, save
