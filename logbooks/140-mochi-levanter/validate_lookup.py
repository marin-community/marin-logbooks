# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Local CPU oracle and synthetic panel checks. No external reads."""

import hashlib
import json
import random
import time
from array import array
from collections import Counter
from types import SimpleNamespace

from .lookup_diagnostic import CAP, Group, aggregate, fingerprint, select_panel, validate
from .lookup_simulate import Variant, report, simulate, suffix_matches


def naive(prompt, answer, width, variant):
    prefix = prompt + answer[:1]
    pending = answer[1:]
    score = Counter(sequences=1, emitted=len(answer), rounds=1)
    while pending:
        score["rounds"] += 1
        for n in (4, 3, 2):
            positions = [i for i in range(len(prefix) - n) if prefix[i : i + n] == prefix[-n:]]
            if positions:
                score[f"n{n}"] += 1
                index = positions[0] if variant == Variant.FIRST else positions[-1]
                proposal = prefix[index + n : index + n + width]
                break
        else:
            score["no_match"] += 1
            proposal = []
        copied = len(proposal)
        if variant == Variant.LAST_FILL:
            proposal += [prefix[-1]] * (width - copied)
        proposal = proposal[: len(pending)]
        score["slots"] += len(proposal)
        score["fill_slots"] += max(0, len(proposal) - copied)
        for i, token in enumerate(proposal):
            if token != pending[0]:
                score["corrections"] += 1
                break
            score["accepted"] += 1
            score["fill_accepted"] += int(i >= copied)
            prefix.append(pending.pop(0))
        else:
            if not pending:
                score["terminal_hits"] += 1
                break
            score["bonuses" if proposal else "ordinary"] += 1
        prefix.append(pending.pop(0))
    return score


def check_oracle():
    cases = [
        ([1], [1]),
        ([1], [2, 2, 2, 2]),
        ([1] * 7, [1] * 16),
        ([1, 2, 3, 4, 1], [2, 3, 4]),
        ([1, 2, 3, 4, 1], [2, 3, 9]),
        ([1, 2, 3, 1, 2, 7, 1], [2, 3, 1, 2, 7, 1, 2, 3]),
    ]
    rng = random.Random(12345)
    for _ in range(250):
        alphabet = range(rng.randint(1, 8))
        cases.append((rng.choices(alphabet, k=rng.randint(1, 25)), rng.choices(alphabet, k=rng.randint(1, 40))))
    for prompt, answer in cases:
        seq = tuple(prompt + answer)
        index = suffix_matches(seq, len(prompt))
        for variant in Variant:
            for width in range(1, 5):
                actual = simulate(seq, index, variant, width)
                assert actual == naive(prompt, answer, width, variant)
                report(actual)
    print("Oracle comparisons passed", len(cases) * len(Variant) * 4, flush=True)


def check_selection():
    # The extra 17th complete group forces the sliding-window comparison.
    group_keys = sorted(range(18), key=lambda uid: hashlib.sha256(str((1, uid)).encode()).hexdigest())
    expected = []
    records = []
    for position, uid in enumerate(group_keys):
        prompt = [uid + 1000, 1234]
        lengths = []
        for rep in range(8):
            length = 1 if position == 0 else rep + 2
            lengths.append(length)
            attempt = SimpleNamespace(policy_step=1, native_uid=uid, repetition_index=rep, phase="train", retry_index=0)
            turn = SimpleNamespace(prompt_token_ids=prompt, response_token_ids=[rep] * length)
            if position == 17 and rep == 7:
                turn.prompt_token_ids = [95]
            conversation = SimpleNamespace(messages=[SimpleNamespace(generation=turn)])
            records.append(SimpleNamespace(attempt=attempt, conversations=[conversation]))
        if 1 <= position <= 16:
            expected.append(dict(prompt=prompt, lengths=lengths))
    panel = select_panel(reversed(records))
    assert fingerprint(panel) == hashlib.sha256(json.dumps(expected, separators=(",", ":")).encode()).hexdigest()
    assert all(answer[0] == rep for group in panel for rep, answer in enumerate(group.responses))
    try:
        validate(panel)
    except ValueError:
        pass
    else:
        raise AssertionError("synthetic panel passed production guard")


def check_full_size():
    # Synthetic lengths reproduce aggregate counts only. This is a CPU cost check.
    rng = random.Random(987)
    sizes = [CAP] * 28 + [3200] * 68 + [253] * 31 + [450]
    assert len(sizes) == 128 and sum(sizes) == 684645
    panel = [
        Group(
            array("I", rng.choices(range(128), k=2048)),
            [array("I", rng.choices(range(128), k=n)) for n in sizes[i : i + 8]],
        )
        for i in range(0, 128, 8)
    ]
    try:
        validate(panel)
    except ValueError:
        pass
    else:
        raise AssertionError("incorrect panel fingerprint accepted")
    start = time.monotonic()
    rows = list(aggregate(panel))
    assert len(rows) == 36
    assert all(
        (r["sequences"], r["emitted"])
        == {"capped": (28, 458752), "other": (100, 225893), "all": (128, 684645)}[r["bucket"]]
        for r in rows
    )
    print(f"Synthetic panel, 36 aggregates verified in {time.monotonic() - start:.2f} seconds")


if __name__ == "__main__":
    check_oracle()
    check_selection()
    check_full_size()
