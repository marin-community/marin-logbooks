# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Recheck screen: flags reasoning that restarts or rechecks many times."""

import re
import zlib
from collections import Counter

LOOPING_SIGNALS = {"recheck_density", "repeated_restart"}
RESTART = re.compile(
    r"(?im)(?:^|(?<=[.!?])\s+)(?:wait\b|hold on\b|let me (?:re[ -]?(?:check|think|consider|calculate|evaluate)|"
    r"try again)|(?:no|hmm|actually),\s+(?:let|that|this|wait))[^\n.!?]{0,180}"
)
RECHECK = re.compile(
    r"(?i)\b(?:re[- ]?(?:read|check|verify|derive|calculate|compute|examin\w+|consider|visit)|"
    r"try (?:again|another time)|check (?:again|one more time)|maybe .*?maybe)\b"
)
WORDS = re.compile(r"[^\W\d_]+", re.UNICODE)
SENTENCE = re.compile(r"(?<![^\n.!?])[^\n.!?]{32,}[.!?]")
DELIMITER = re.compile(r"(?:[^\w\s]|_){64,}")


def periodic_suffix(data):
    """A compressed suffix is only a screen. Require a verified repeated byte motif."""
    tail = data[-6000:]
    if len(tail) < 300 or len(zlib.compress(tail)) / len(tail) >= 0.28:
        return False
    # Tolerate a partial final period, as in timeout-cut generations.
    for period in range(2, min(400, len(tail) // 8) + 1):
        run = tail[-period * 8 :]
        if run == run[:period] * 8 and len(set(run)) >= 2:
            return True
    return False


def prose_signals(prose):
    signals = {}
    data = prose.encode()
    if periodic_suffix(data):
        signals["periodic_tail"] = 1
    if len(data) >= 3000 and len(zlib.compress(data[-6000:])) / min(len(data), 6000) < 0.2:
        signals["compressed_tail"] = 1
    if any(len(set(m[0].strip())) <= 4 and len(m[0].strip()) >= 64 for m in DELIMITER.finditer(prose)):
        signals["delimiter_run"] = 1
    if len(prose) < 400:
        return signals
    restarts = RESTART.findall(prose)
    keys = [" ".join(WORDS.findall(item.lower())[:14]) for item in restarts]
    same = max(Counter(key for key in keys if len(key.split()) >= 6).values(), default=0)
    if same >= 3:
        signals["repeated_restart"] = same
    rechecks = len(RECHECK.findall(prose))
    if len(restarts) >= 6 or rechecks >= 7:
        signals["recheck_density"] = max(len(restarts), rechecks)
    if len(prose) >= 1200:
        counts = Counter(" ".join(m[0].lower().split()) for m in SENTENCE.finditer(prose))
        most = max(counts.values(), default=0)
        if most >= 5:
            signals["repeated_sentence"] = most
    return signals
