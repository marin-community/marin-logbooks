# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Loop detector for long model text. Pure Python, no dependencies.

Use one call per text field:

    from loopdetect import detect
    r = detect(text, stop_reason="length", raw_has_unclosed_think=False)
    # r is None (nothing to report) or a dict:
    # {"loop_kind", "loop_start_char", "period_chars", "repeat_count", "repeated_spans": [{"start","end","label"}], "summary"}

Offsets are Python str indexes (Unicode code points), half-open [start, end).

loop_kind, in priority order:
  degenerate_tail  the text ends in a run of one short unit (period < 20 chars) covering >= 200 chars,
                   e.g. "\n\n\n...", "!!!!", "0 0 0 0".
  exact_repeat     a unit of >= 20 chars repeats back to back >= 4 times, covering >= 800 chars, and the
                   copies match character for character over a stretch that is >= 4 periods, >= 800 chars, and
                   >= half of the periodic run (otherwise it is reported as paraphrase_loop).
                   Found with content-defined 48-char shingles, so the loop may sit anywhere in the text.
                   Shingles that are >= 80% nucleotide letters (ACGTUN) need 8 copies (quoted input sequences).
  paraphrase_loop  (a) the same unit recurs on a steady period but the copies differ (period_chars set). Needs >= 2000 chars,
                   and either stop_reason "length" with >= 4 copies or period >= 300 with >= 5 copies, and >= 70% of
                   word 6-grams in copies 2..n already in copy 1. Or
                   (b) from some point on most word 6-grams repeat earlier ones (period_chars null):
                   a 200-word window with >= 60% repeated 6-grams and >= 50% on average after it.
  unclosed_think   none of the above, and the caller says the think block was left open. Pass
                   raw_has_unclosed_think=True only when the model ended the turn itself (e.g. stop_reason "stop" or
                   max_turns). Cut-offs (stop_reason "length", "error", "timeout", "total_turn_timeout", deadlines) are
                   always inside the think block; those come out as capped_no_loop.
  capped_no_loop   none of the above, and stop_reason == "length" (the reply hit the token cap).
"""

from __future__ import annotations

import re
import statistics
import zlib
from collections import defaultdict

SHINGLE = 48
SAMPLE_MOD = 16
MAX_SPANS = 400
_WORD = re.compile(r"\S+")


def _degenerate_tail(text: str):
    tail = text[-4000:]
    m = re.search(r"(.{1,19}?)\1{9,}\Z", tail, re.S)
    if not m or len(m.group(0)) < 200:
        return None
    unit = m.group(1)
    start = len(text) - len(m.group(0))
    p = len(unit)
    # Extend backwards past the 4000-char window.
    while start - p >= 0 and text[start - p : start] == unit:
        start -= p
    count = (len(text) - start) // p
    spans = [{"start": start, "end": len(text), "label": f"{count} x {unit!r}"[:80]}]
    return {
        "loop_kind": "degenerate_tail",
        "loop_start_char": start,
        "period_chars": p,
        "repeat_count": count,
        "repeated_spans": spans,
        "summary": f"Ends with {count} copies of {unit!r} ({len(text) - start} chars)."[:300],
    }


def _ngram_reuse(first: str, rest: str) -> float:
    a = [w.lower() for w in _WORD.findall(first)]
    b = [w.lower() for w in _WORD.findall(rest)]
    seen = {tuple(a[i : i + 6]) for i in range(len(a) - 5)}
    grams = [tuple(b[i : i + 6]) for i in range(len(b) - 5)]
    if not grams:
        return 1.0 if first.strip() == rest.strip()[: len(first.strip())] else 0.0
    return sum(g in seen for g in grams) / len(grams)


def _exact_repeat(text: str, stop_reason=None):
    n = len(text)
    if n < 800:
        return None
    occ = defaultdict(list)
    for i in range(0, n - SHINGLE + 1):
        s = text[i : i + SHINGLE]
        if zlib.crc32(s.encode("utf-8", "surrogatepass")) % SAMPLE_MOD == 0:
            occ[s].append(i)
    best = None
    for s, pos in occ.items():
        # Quoting a DNA/RNA input several times is normal in GenomeQA-style reasoning:
        # shingles that are mostly nucleotide letters need 8 copies, not 4.
        need = 8 if sum(c in "ACGTUN" for c in s) >= 0.8 * len(s) else 4
        if len(pos) < need:
            continue
        # Keep the longest run of roughly evenly spaced occurrences.
        diffs = [b - a for a, b in zip(pos, pos[1:])]
        p = statistics.median(diffs)
        if p < 20:
            continue
        run_start, best_run = 0, (0, 0)
        for k, d in enumerate(diffs):
            if abs(d - p) > max(8, 0.15 * p):
                run_start = k + 1
            elif k + 1 - run_start > best_run[1] - best_run[0]:
                best_run = (run_start, k + 1)
        a, b = best_run
        run = pos[a : b + 1]
        if len(run) < need:
            continue
        cover = run[-1] + int(p) - run[0]
        if cover < 800:
            continue
        if best is None or cover > best[0]:
            best = (cover, run, int(p), need)
    if not best:
        return None
    cover, run, p, need = best
    approx_start, approx_end = run[0], min(n, run[-1] + p)
    # Longest stretch inside the periodic run where text[k] == text[k - p] holds for every k.
    best_a, best_b, cur = approx_start + p, approx_start + p, approx_start + p
    for k in range(approx_start + p, approx_end):
        if text[k] != text[k - p]:
            cur = k + 1
        elif k + 1 - cur > best_b - best_a:
            best_a, best_b = cur, k + 1
    start, end = best_a - p, best_b  # [start, end) is exactly periodic with period p
    # Extend the exact stretch outward as far as it holds.
    while start - 1 >= 0 and text[start - 1] == text[start - 1 + p]:
        start -= 1
    while end < n and text[end] == text[end - p]:
        end += 1
    kind = "exact_repeat"
    exact_len = end - start
    if exact_len < 0.5 * (approx_end - approx_start) or exact_len < 4 * p or exact_len < 800:
        # The unit recurs on a steady period but the copies differ: a near-copy loop.
        kind, start, end = "paraphrase_loop", approx_start, approx_end
        copies = (end - start) / p
        # Near-copy loops must look like a loop, not structured output (step traces, digit tables, code blocks):
        # >= 2000 chars, and either a capped reply with >= 4 copies or a period >= 300 with >= max(5, need) copies,
        # and >= 70% of word 6-grams in copies 2..n already appear in copy 1.
        ok_len = (end - start) >= 2000 and (
            (stop_reason == "length" and copies >= max(4, need)) or (p >= 300 and copies >= max(5, need))
        )
        if not ok_len or _ngram_reuse(text[start : start + p], text[start + p : end]) < 0.7:
            return None  # the 6-gram check may still fire
    count = round((end - start) / p, 1)
    spans = []
    for j, s0 in enumerate(range(start, end, p)):
        if j >= MAX_SPANS:
            break
        spans.append({"start": s0, "end": min(end, s0 + p), "label": f"repeat {j + 1}"})
    unit = text[start : start + p]
    how = "exactly" if kind == "exact_repeat" else "with small changes"
    return {
        "loop_kind": kind,
        "loop_start_char": start,
        "period_chars": p,
        "repeat_count": count,
        "repeated_spans": spans,
        "summary": f"A {p}-char unit repeats {how} about {count} times from char {start} to {end} of {n}; it starts: {unit[:120]!r}"[
            :400
        ],
    }


def _paraphrase_loop(text: str):
    words = [(m.start(), m.end(), m.group(0).lower()) for m in _WORD.finditer(text)]
    if len(words) < 600:
        return None
    seen = set()
    rep = []
    for i in range(len(words) - 5):
        g = tuple(w for _, _, w in words[i : i + 6])
        rep.append(g in seen)
        seen.add(g)
    W = 200
    ratios = [sum(rep[i : i + W]) / W for i in range(0, len(rep) - W + 1, W // 2)]
    for wi, r in enumerate(ratios):
        if r >= 0.6 and statistics.mean(ratios[wi:]) >= 0.5 and len(ratios) - wi >= 3:
            spans = []
            for wj in range(wi, len(ratios)):
                if ratios[wj] >= 0.6:
                    a = words[wj * (W // 2)][0]
                    b = words[min(len(words) - 1, wj * (W // 2) + W - 1)][1]
                    if spans and a <= spans[-1]["end"]:
                        spans[-1]["end"] = b
                    else:
                        spans.append({"start": a, "end": b, "label": "mostly repeated 6-grams"})
            start = words[wi * (W // 2)][0]
            return {
                "loop_kind": "paraphrase_loop",
                "loop_start_char": start,
                "period_chars": None,
                "repeat_count": None,
                "repeated_spans": spans[:MAX_SPANS],
                "summary": f"From char {start}, {statistics.mean(ratios[wi:]):.0%} of word 6-grams repeat earlier text (no exact period).",
            }
    return None


def detect(text: str | None, stop_reason: str | None = None, raw_has_unclosed_think: bool = False):
    text = text or ""
    r = _degenerate_tail(text) or _exact_repeat(text, stop_reason) or _paraphrase_loop(text)
    if r:
        return r
    if raw_has_unclosed_think:
        return {
            "loop_kind": "unclosed_think",
            "loop_start_char": None,
            "period_chars": None,
            "repeat_count": None,
            "repeated_spans": [],
            "summary": "Opens <think> and never closes it; no repetition detected.",
        }
    if stop_reason == "length":
        return {
            "loop_kind": "capped_no_loop",
            "loop_start_char": None,
            "period_chars": None,
            "repeat_count": None,
            "repeated_spans": [],
            "summary": f"Hit the token cap ({len(text)} chars); no repetition detected.",
        }
    return None


if __name__ == "__main__":
    unit = "Wait, let me reconsider the splice site. The GT dinucleotide suggests a donor. "
    t = "Intro text. " * 3 + "Some real reasoning here about the sequence. " * 2 + unit * 30
    r = detect(t, "length")
    print(r["loop_kind"], r["loop_start_char"], r["period_chars"], r["repeat_count"])
    r = detect("ok " * 50 + "\n" * 500, "length")
    print(r["loop_kind"], r["repeat_count"])
    import random

    random.seed(0)
    vocab = "the a splice donor acceptor site motif GT AG intron exon maybe so check again".split()
    base = [random.choice(vocab) for _ in range(120)]
    para = " ".join(" ".join(w if random.random() > 0.08 else random.choice(vocab) for w in base) for _ in range(12))
    r = detect(" ".join(random.choice(vocab) + str(i) for i in range(400)) + " " + para, "length")
    print(r and r["loop_kind"], r and r["loop_start_char"])
    print(detect("short normal answer", "stop"))
