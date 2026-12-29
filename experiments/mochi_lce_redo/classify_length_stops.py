# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""COORD-1800 Item 1: Classify stop_reason=length rollouts on MRCR (32k/65k/128k/256k)
and RULER (202k/256k) for both Mochi base checkpoints (pre-LCE step-390251 merged vs
post-LCE step-393491).

Uses the exact #203 loop-regress runaway-loop detectors on real token IDs:
  1. #198 exact-period token detector (`detect_strict_loop`: periods 1..4096, min_repeats=3.0, min_run_tokens=64)
  2. SkyRL periodic suffix detector (`detect_skyrl_suffix`: min_occurrences=8 and 4, max_period=512, tail=4096)
  3. Jais-3 4-copy character detector (`detect_jais_4copy_char`: periods 1..1024 chars, min_copies=4)
  4. #115 cheap strict detector (`_cheap_115_strict`: zlib tail ratio < 0.12, 8-gram unique < 0.45, or >=120-word repeat)

Token IDs are read from FineStore `rollouts_v1.completion_token_ids` (or `result_blob`),
falling back to `marin-community/marin-tokenizer@a5ca45f2feb6c959bd87b81689aa7279b5bdcaa2`
so every single item gets real token-level loop detection.

Also diagnoses `<|eot_id|>` / `<|start_header_id|>` leaks (base model missing `eos_token_id=128009`
in `generation_config.json`) and computes exact counterfactual MRCR SequenceMatcher score
if truncated at the first `<|eot_id|>` / `<|start_header_id|>` turn boundary.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import zlib
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any

import numpy as np
from evalrecords.records import EvalRunRecord, RunStatus, read_record, record_path
from evalrecords.rollout_attempts import RUN_OBJECT
from evalrecords.rollout_results import (
    SCORED_OUTCOMES,
    logical_samples,
    terminal_attempts,
    upgraded_protocol,
)
from finestore.eval import ARCHIVE_ROLLOUTS_TABLE
from finestore.reader import ReadView
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from taskcompendium.evaluation.spec import EvaluationProtocol
from transformers import AutoTokenizer

DEFAULT_RECORDS_PREFIX = "s3://marin-us-east-08a/marin/evals"
TOKENIZER_ID = "marin-community/marin-tokenizer"
TOKENIZER_REV = "a5ca45f2feb6c959bd87b81689aa7279b5bdcaa2"
EOT_TOKEN_ID = 128009
EOT_MARKERS = ("<|eot_id|>", "<|start_header_id|>", "<|end_of_text|>")
TARGET_BENCHMARKS: tuple[str, ...] = (
    "mrcr-32k",
    "mrcr-65k",
    "mrcr-128k",
    "mrcr-256k",
    "ruler-202k",
    "ruler-256k",
)
EXPORT_DIRS = {
    "pre_lce": "s3://marin-us-east-02a/marin/exports/mochi/merged/139b752890-cpu-20261118-a1",
    "post_lce": "s3://marin-us-east-08a/marin/users/benfeuer/mochi-bringup/models/mochi-base-step393491/2026.11.17.1/hf",
}


# ---------------------------------------------------------------------------
# Exact #203 loop-regress detectors (loop_onset.py, detectors_3way.py, audit_arms.py)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StrictLoopMatch:
    onset_resp: int
    period: int
    run_len: int
    n_repeats: float
    reaches_end: bool
    proto_start_resp: int


@dataclass(frozen=True)
class DetectorHit:
    hit: bool
    onset: int | None
    period: int | None
    copies: int | None = None


def _maximal_true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    if mask.size == 0 or not mask.any():
        return []
    padded = np.empty(mask.size + 2, dtype=np.int8)
    padded[0] = 0
    padded[1:-1] = mask.view(np.int8)
    padded[-1] = 0
    diffs = np.diff(padded)
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


def _primitive_period(unit: np.ndarray) -> int:
    n = int(unit.size)
    if n <= 1:
        return n
    pi = [0] * n
    k = 0
    for i in range(1, n):
        while k > 0 and int(unit[i]) != int(unit[k]):
            k = pi[k - 1]
        if int(unit[i]) == int(unit[k]):
            k += 1
        pi[i] = k
    p = n - pi[-1]
    return p if (p > 0 and n % p == 0) else n


def _candidate_periods_via_hash(
    arr: np.ndarray,
    *,
    min_period: int,
    max_period: int,
    anchor_gram: int = 8,
    min_hits: int = 8,
) -> list[int]:
    n = int(arr.size)
    m = n - anchor_gram + 1
    if m < 2:
        return []
    with np.errstate(over="ignore"):
        h = np.zeros(m, dtype=np.uint64)
        mult = np.uint64(1_000_003)
        bias = np.uint64(17)
        for offset in range(anchor_gram):
            h = h * mult + (arr[offset : offset + m].astype(np.uint64) + bias)
    order = np.argsort(h, kind="mergesort")
    sh = h[order]
    same = sh[1:] == sh[:-1]
    if not same.any():
        return []
    diffs = order[1:][same] - order[:-1][same]
    in_range = diffs[(diffs >= min_period) & (diffs <= max_period)]
    if in_range.size == 0:
        return []
    uniq, counts = np.unique(in_range, return_counts=True)
    return uniq[counts >= min_hits].tolist()


def detect_strict_loop(
    response_ids: list[int] | np.ndarray,
    *,
    max_period: int = 4096,
    min_repeats: float = 3.0,
    min_run_tokens: int = 64,
    direct_max_period: int = 64,
    anchor_gram: int = 8,
) -> StrictLoopMatch | None:
    arr = np.asarray(response_ids, dtype=np.int64)
    n = int(arr.size)
    if n < min_run_tokens + 1:
        return None

    eff_max_p = min(max_period, max(1, (n - min_run_tokens) // 2))
    candidates: set[int] = set(range(1, min(direct_max_period, eff_max_p) + 1))

    if eff_max_p > direct_max_period and n >= anchor_gram * 2:
        min_hits = max(4, min(16, min_run_tokens - anchor_gram + 1))
        candidates.update(
            _candidate_periods_via_hash(
                arr,
                min_period=direct_max_period + 1,
                max_period=eff_max_p,
                anchor_gram=anchor_gram,
                min_hits=min_hits,
            )
        )

    valid_runs: list[StrictLoopMatch] = []
    for p in sorted(candidates):
        needed = max(int(np.ceil(min_repeats * p)), min_run_tokens)
        if n <= p + needed - 1:
            continue
        eq = arr[p:] == arr[:-p]
        for a, b in _maximal_true_runs(eq):
            run_len = b - a
            if run_len < needed:
                continue
            onset = a + p
            prim = _primitive_period(arr[onset : onset + p])
            if prim < p:
                t = onset
                while t > prim and arr[t - 1] == arr[t - 1 - prim]:
                    t -= 1
                end = onset + run_len
                while end < n and arr[end] == arr[end - prim]:
                    end += 1
                p_use = prim
                onset_use = t
                run_len_use = end - t
            else:
                p_use = p
                onset_use = onset
                run_len_use = run_len

            if run_len_use < max(int(np.ceil(min_repeats * p_use)), min_run_tokens):
                continue
            valid_runs.append(
                StrictLoopMatch(
                    onset_resp=onset_use,
                    period=p_use,
                    run_len=run_len_use,
                    n_repeats=round(run_len_use / p_use, 3),
                    reaches_end=(onset_use + run_len_use >= n - 32),
                    proto_start_resp=onset_use - p_use,
                )
            )

    if not valid_runs:
        return None
    dedup = {(m.onset_resp, m.period, m.run_len): m for m in valid_runs}
    runs = list(dedup.values())
    tail_runs = [r for r in runs if r.reaches_end]
    pool = tail_runs if tail_runs else runs
    max_len = max(r.run_len for r in pool)
    dominant = [r for r in pool if r.run_len >= 0.85 * max_len]
    dominant.sort(key=lambda r: (r.period, r.onset_resp, -r.run_len))
    return dominant[0]


def detect_skyrl_suffix(
    response_ids: Sequence[int],
    *,
    max_period_tokens: int = 512,
    tail_tokens: int = 4096,
    minimum_occurrences: int = 8,
) -> DetectorHit:
    if not response_ids:
        return DetectorHit(False, None, None)
    tail = response_ids[-tail_tokens:]
    max_period = min(max_period_tokens, len(tail) // minimum_occurrences)
    period = next(
        (
            cand
            for cand in range(1, max_period + 1)
            if all(
                tail[-off] == tail[-off - cand]
                for off in range(1, cand * (minimum_occurrences - 1) + 1)
            )
        ),
        None,
    )
    if period is None:
        return DetectorHit(False, None, None)
    periodic_start = len(response_ids) - period * minimum_occurrences
    while periodic_start > 0 and response_ids[periodic_start - 1] == response_ids[periodic_start - 1 + period]:
        periodic_start -= 1
    copies = (len(response_ids) - periodic_start) // period
    return DetectorHit(True, periodic_start, period, copies)


def detect_jais_4copy_char(
    text: str,
    *,
    min_period_chars: int = 8,
    max_period_chars: int = 1024,
    min_copies: int = 4,
) -> DetectorHit:
    n = len(text)
    if n < 32:
        return DetectorHit(False, None, None)
    for p in range(1, min(min_period_chars, max_period_chars + 1)):
        req = max(32, p * min_copies)
        run = 0
        for i in range(p, n):
            if text[i] == text[i - p]:
                run += 1
                if run >= req - p:
                    start = i - run
                    return DetectorHit(True, start, p, (run + p) // p)
            else:
                run = 0
    k = 8
    last_seen: dict[str, int] = {}
    for i in range(0, n - k + 1, 4):
        gram = text[i : i + k]
        prev = last_seen.get(gram)
        last_seen[gram] = i
        if prev is None:
            continue
        p = i - prev
        if not (min_period_chars <= p <= max_period_chars):
            continue
        if prev + p * min_copies > n:
            continue
        unit = text[prev : prev + p]
        if text[prev : prev + p * min_copies] == unit * min_copies:
            start = prev
            while start > 0 and text[start - 1] == text[start - 1 + p]:
                start -= 1
            end = start + p * min_copies
            while end < n and text[end] == text[end - p]:
                end += 1
            return DetectorHit(True, start, p, (end - start) // p)
    return DetectorHit(False, None, None)


def _cheap_115_strict(text: str) -> bool:
    raw_bytes = text.encode("utf-8", errors="replace")
    words = text.lower().split()
    n_words = len(words)
    if len(raw_bytes) >= 2048:
        tail = raw_bytes[-8192:]
        if len(zlib.compress(tail, level=6)) / len(tail) < 0.12:
            return True
    n = 8
    if n_words >= n:
        total_grams = n_words - n + 1
        seen: set[tuple[str, ...]] = set()
        last_pos: dict[tuple[str, ...], int] = {}
        active: dict[int, tuple[int, int]] = {}
        pstart = max(0, n_words - 12_000)
        max_consec = 0
        for i in range(total_grams):
            g = tuple(words[i : i + n])
            seen.add(g)
            if i >= pstart:
                prev = last_pos.get(g)
                last_pos[g] = i
                if prev is not None:
                    per = i - prev
                    if 1 <= per <= 512:
                        pi, st = active.get(per, (-2, 0))
                        st = st + 1 if pi == i - 1 else 1
                        active[per] = (i, st)
                        if st >= 3 * per:
                            rw = st + n - 1 + per
                            if rw > max_consec:
                                max_consec = rw
        if (n_words >= 64 and len(seen) / total_grams < 0.45) or max_consec >= 120:
            return True
    return False


# ---------------------------------------------------------------------------
# FineStore extraction, EOT diagnosis, and COORD-1800 Item 1 classification
# ---------------------------------------------------------------------------


def _eval_label_from_record(record: EvalRunRecord) -> str | None:
    curated = record.evaluation.curated
    if curated is not None and curated.selection is not None:
        sel = curated.selection
        if sel.benchmark == "mrcr" and sel.protocol in ("32k", "65k", "128k", "256k"):
            return f"mrcr-{sel.protocol}"
        if sel.benchmark == "ruler" and sel.protocol in ("202k", "256k"):
            return f"ruler-{sel.protocol}"
    for label in sorted(TARGET_BENCHMARKS, key=len, reverse=True):
        if f"-{label}-" in record.run_id:
            return label
    return None


def _discover_succeeded(records_prefix: str, group_prefix: str) -> dict[str, tuple[EvalRunRecord, str]]:
    root = StoragePath(records_prefix)
    prefix_token = f"{group_prefix}-"
    candidates: dict[str, list[tuple[EvalRunRecord, str]]] = defaultdict(list)
    for child in root.ls():
        name = child.name.rstrip("/")
        if not name.startswith(prefix_token):
            continue
        rpath = record_path(records_prefix, name)
        if not StoragePath(rpath).exists():
            continue
        rec = read_record(rpath)
        if rec.status != RunStatus.SUCCEEDED:
            continue
        label = _eval_label_from_record(rec)
        if label not in TARGET_BENCHMARKS:
            continue
        candidates[label].append((rec, rpath))
    out: dict[str, tuple[EvalRunRecord, str]] = {}
    for label, entries in candidates.items():
        entries.sort(key=lambda item: item[0].created_at)
        out[label] = entries[-1]
    return out


def _truncate_at_eot(text: str) -> tuple[str, bool, str | None]:
    earliest = len(text)
    marker_hit: str | None = None
    for marker in EOT_MARKERS:
        pos = text.find(marker)
        if pos != -1 and pos < earliest:
            earliest = pos
            marker_hit = marker
    if marker_hit is not None:
        return text[:earliest], True, marker_hit
    return text, False, None


def _mrcr_expected_and_nonce(sample: dict[str, Any]) -> tuple[str | None, str | None]:
    """Recover (expected, nonce) from sample.target / sample.grading / sample.doc."""
    target = str(sample.get("target") or "")
    expected = target if target else None
    nonce: str | None = None
    grading = sample.get("grading") or {}
    if isinstance(grading, dict):
        if not expected and grading.get("expected"):
            expected = str(grading["expected"])
        detail_raw = grading.get("detail")
        detail = None
        if isinstance(detail_raw, str):
            try:
                detail = json.loads(detail_raw)
            except Exception:
                detail = None
        elif isinstance(detail_raw, dict):
            detail = detail_raw
        if isinstance(detail, dict):
            inner = detail.get("detail") if isinstance(detail.get("detail"), dict) else detail
            if not expected:
                for key in ("expected", "answer", "gold", "target"):
                    if inner.get(key):
                        expected = str(inner[key])
                        break
            for key in ("nonce", "random_string_to_prepend", "prefix"):
                if inner.get(key):
                    nonce = str(inner[key])
                    break
    if not nonce and expected and len(expected) >= 10:
        # MRCR prepends a 10-char alphanumeric nonce directly before the expected text.
        cand = expected[:10]
        if re.fullmatch(r"[A-Za-z0-9]{10}", cand):
            nonce = cand
    return expected, nonce


def _mrcr_score(expected: str, nonce: str, response: str) -> float:
    response = response.lstrip()
    if not response.startswith(nonce):
        return 0.0
    return SequenceMatcher(None, response.removeprefix(nonce), expected.removeprefix(nonce)).ratio()


def _inspect_export_configs() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for side, root in EXPORT_DIRS.items():
        info: dict[str, Any] = {"root": root}
        for fname in ("config.json", "generation_config.json", "tokenizer_config.json"):
            p = StoragePath(prefix_join(root, fname))
            if p.exists():
                try:
                    obj = json.loads(p.read_text())
                    info[fname] = {
                        k: obj.get(k)
                        for k in ("eos_token_id", "bos_token_id", "max_position_embeddings", "max_seq_len", "eos_token")
                        if k in obj
                    }
                except Exception as exc:
                    info[fname] = f"error: {exc}"
            else:
                info[fname] = None
        out[side] = info
    return out


def _classify_run(label: str, record: EvalRunRecord, rpath: str, tokenizer: Any) -> dict[str, Any]:
    reader = ReadView(record.results_path)
    run_blob = reader.read_blob(RUN_OBJECT)
    assert run_blob is not None
    run_obj = json.loads(run_blob)
    protocol = EvaluationProtocol.model_validate(upgraded_protocol(run_obj["datasets"][0]["protocol"]))
    primary = protocol.primary_metric

    attempts = terminal_attempts(
        reader,
        columns=(
            "dataset",
            "source_row",
            "task_id",
            "trial",
            "retry",
            "phase",
            "outcome",
            "stop_reason",
            "completion_tokens",
        ),
    )
    scored_attempts: dict[tuple[str, str], dict] = {}
    for row in attempts.values():
        if row["outcome"] not in SCORED_OUTCOMES:
            continue
        tkey = (f"{row['dataset']}/{row['trial']}/{row['retry']}", row["task_id"])
        scored_attempts[tkey] = row

    # Read native completion_token_ids from rollouts_v1 (lightweight assistant rows only)
    native_ids: dict[tuple[str, str], list[int]] = {}
    try:
        for rrow in reader.iter_rows(
            ARCHIVE_ROLLOUTS_TABLE,
            columns=("trial_id", "doc_id", "participant_type", "completion_token_ids"),
        ):
            tkey = (rrow["trial_id"], rrow["doc_id"])
            if tkey not in scored_attempts:
                continue
            if rrow.get("participant_type") != "assistant":
                continue
            cids = rrow.get("completion_token_ids")
            if cids:
                native_ids.setdefault(tkey, []).extend(int(x) for x in cids)
    except Exception:
        pass

    counts = Counter()
    det_counts = Counter()
    len_det_counts = Counter()
    scores_all: list[float] = []
    scores_eot_trunc: list[float] = []
    scores_by_class: dict[str, list[float]] = defaultdict(list)
    eot_scores_by_class: dict[str, list[float]] = defaultdict(list)
    toks_by_class: dict[str, list[int]] = defaultdict(list)
    periods_strict: list[int] = []
    onsets_strict: list[int] = []
    n_native_tok = 0
    n_fallback_tok = 0
    n_has_eot_tok_id = 0
    n_expected_found = 0
    prefix_hits_all = 0
    prefix_hits_len = 0

    for s in logical_samples(reader, columns=("trial_id", "doc_id", "metrics", "grading", "output", "target")):
        tkey = (s["trial_id"], s["doc_id"])
        att = scored_attempts.get(tkey)
        if att is None:
            continue
        observed = dict(s["metrics"] or {})
        val = observed.get(primary)
        if val is None:
            val = (s["grading"] or {}).get("score")
        if val is None or not math.isfinite(float(val)):
            continue
        score = float(val)
        resp_text = str(s.get("output") or "")
        stop_reason = str(att.get("stop_reason") or "unknown")
        is_len = stop_reason == "length"

        resp_ids = native_ids.get(tkey)
        if resp_ids:
            n_native_tok += 1
        else:
            n_fallback_tok += 1
            resp_ids = tokenizer.encode(resp_text, add_special_tokens=False) if resp_text else []

        n_tok = int(att.get("completion_tokens") or len(resp_ids))
        has_eot_tok = EOT_TOKEN_ID in resp_ids
        if has_eot_tok:
            n_has_eot_tok_id += 1

        trunc_text, has_eot_str, _marker = _truncate_at_eot(resp_text)
        fake_chat = bool(re.search(r"\n\s*(User|Human|Assistant|Question|Q)\s*:", resp_text))
        prefix_hit = bool(observed.get("prefix_hit_rate", 0.0) >= 0.5)
        if prefix_hit:
            prefix_hits_all += 1
            if is_len:
                prefix_hits_len += 1

        # Counterfactual EOT-truncated score for MRCR
        eot_score = score
        if label.startswith("mrcr"):
            expected, nonce = _mrcr_expected_and_nonce(s)
            if expected and nonce:
                n_expected_found += 1
                eot_score = _mrcr_score(expected, nonce, trunc_text) if has_eot_str else score

        scores_all.append(score)
        scores_eot_trunc.append(eot_score)

        # Run all 4 #203 loop-regress detectors on real token IDs + text
        best_m = detect_strict_loop(resp_ids)
        sky8_hit = detect_skyrl_suffix(resp_ids, minimum_occurrences=8).hit
        sky4_hit = detect_skyrl_suffix(resp_ids, minimum_occurrences=4).hit
        jais_hit = detect_jais_4copy_char(resp_text).hit
        cheap_hit = _cheap_115_strict(resp_text)
        exact_198_hit = best_m is not None
        runaway_strict = bool(exact_198_hit and (is_len or cheap_hit))
        any_loop = bool(exact_198_hit or sky4_hit or jais_hit or cheap_hit)

        # Also check loop status BEFORE first <|eot_id|> (did the model loop INSIDE its answer, or only AFTER emitting <|eot_id|>?)
        loop_before_eot = False
        if has_eot_str and (runaway_strict or any_loop):
            pre_eot_ids = tokenizer.encode(trunc_text, add_special_tokens=False) if trunc_text else []
            loop_before_eot = bool(
                detect_strict_loop(pre_eot_ids) is not None
                or detect_skyrl_suffix(pre_eot_ids, minimum_occurrences=4).hit
                or detect_jais_4copy_char(trunc_text).hit
                or _cheap_115_strict(trunc_text)
            )

        counts["total"] += 1
        det_counts["exact_198"] += int(exact_198_hit)
        det_counts["runaway_strict"] += int(runaway_strict)
        det_counts["skyrl_suffix_8"] += int(sky8_hit)
        det_counts["skyrl_suffix_4"] += int(sky4_hit)
        det_counts["jais_4copy_char"] += int(jais_hit)
        det_counts["cheap_115"] += int(cheap_hit)
        det_counts["any_loop"] += int(any_loop)
        det_counts["has_eot_marker_in_text"] += int(has_eot_str)

        if not is_len:
            cls = "stop_non_length"
            counts["stop_non_length"] += 1
            if runaway_strict:
                counts["stop_non_length_strict_loop"] += 1
            if any_loop:
                counts["stop_non_length_any_loop"] += 1
        else:
            counts["length_stop_total"] += 1
            len_det_counts["exact_198"] += int(exact_198_hit)
            len_det_counts["runaway_strict"] += int(runaway_strict)
            len_det_counts["skyrl_suffix_8"] += int(sky8_hit)
            len_det_counts["skyrl_suffix_4"] += int(sky4_hit)
            len_det_counts["jais_4copy_char"] += int(jais_hit)
            len_det_counts["cheap_115"] += int(cheap_hit)
            len_det_counts["any_loop"] += int(any_loop)
            len_det_counts["has_eot_marker_in_text"] += int(has_eot_str)
            len_det_counts["has_eot_tok_128009"] += int(has_eot_tok)
            len_det_counts["fake_chat_continuation"] += int(fake_chat)
            len_det_counts["loop_before_eot"] += int(loop_before_eot)
            len_det_counts["loop_only_after_eot"] += int(has_eot_str and any_loop and not loop_before_eot)

            # Determine valid-answer flag:
            # - RULER: score >= 0.5 (model emitted exact/correct answer, then kept going to cap)
            # - MRCR: score >= 0.5 OR (truncated at <|eot_id|> score >= 0.5)
            is_valid_answer = (score >= 0.5) or (eot_score >= 0.5)

            # COORD-1800 3-way classification under loop-regress `runaway_strict` (primary)
            if runaway_strict:
                cls = "len_runaway_loop_strict"
                counts["strict3_runaway_loop"] += 1
            elif is_valid_answer:
                cls = "len_long_valid_answer"
                counts["strict3_long_valid"] += 1
                if score >= 0.5:
                    counts["strict3_long_valid_raw_ge_05"] += 1
                else:
                    counts["strict3_long_valid_via_eot_trunc"] += 1
            else:
                cls = "len_cap_mid_answer"
                counts["strict3_cap_mid_answer"] += 1
                if has_eot_str:
                    counts["strict3_cap_mid_with_eot_leak"] += 1
                else:
                    counts["strict3_cap_mid_no_eot"] += 1

            # Also under `any_loop` (strict union of all 4 detectors)
            if any_loop:
                counts["any3_runaway_loop"] += 1
            elif is_valid_answer:
                counts["any3_long_valid"] += 1
            else:
                counts["any3_cap_mid_answer"] += 1

            if best_m is not None:
                periods_strict.append(int(best_m.period))
                onsets_strict.append(int(best_m.onset_resp))

        scores_by_class[cls].append(score)
        eot_scores_by_class[cls].append(eot_score)
        toks_by_class[cls].append(n_tok)

    n_tot = max(1, counts["total"])
    n_len = max(1, counts["length_stop_total"])
    class_summary = {
        cls: {
            "count": len(vals),
            "pct_of_all": round(100.0 * len(vals) / n_tot, 2),
            "pct_of_len_stops": round(100.0 * len(vals) / n_len, 2) if cls.startswith("len_") else None,
            "mean_score_raw": round(statistics.fmean(vals), 4),
            "mean_score_eot_trunc": round(statistics.fmean(eot_scores_by_class[cls]), 4),
            "mean_tok": round(statistics.fmean(toks_by_class[cls]), 1),
        }
        for cls, vals in sorted(scores_by_class.items())
    }

    return {
        "label": label,
        "run_id": record.run_id,
        "n_total": counts["total"],
        "n_length_stop": counts["length_stop_total"],
        "length_stop_pct": round(100.0 * counts["length_stop_total"] / n_tot, 2),
        "token_id_source": {
            "native_rollouts_v1": n_native_tok,
            "tokenizer_fallback": n_fallback_tok,
            "has_eot_token_128009": n_has_eot_tok_id,
            "mrcr_expected_found": n_expected_found,
        },
        "mean_score_raw": round(statistics.fmean(scores_all), 4) if scores_all else None,
        "mean_score_eot_trunc": round(statistics.fmean(scores_eot_trunc), 4) if scores_eot_trunc else None,
        "prefix_hit_rate_all_pct": round(100.0 * prefix_hits_all / n_tot, 2) if label.startswith("mrcr") else None,
        "prefix_hit_rate_len_pct": round(100.0 * prefix_hits_len / n_len, 2) if label.startswith("mrcr") else None,
        "detectors_all_pct": {k: round(100.0 * v / n_tot, 2) for k, v in sorted(det_counts.items())},
        "detectors_among_len_pct": {k: round(100.0 * v / n_len, 2) for k, v in sorted(len_det_counts.items())},
        "strict3_pct_of_all": {
            "runaway_loop": round(100.0 * counts["strict3_runaway_loop"] / n_tot, 2),
            "long_valid": round(100.0 * counts["strict3_long_valid"] / n_tot, 2),
            "cap_mid_answer": round(100.0 * counts["strict3_cap_mid_answer"] / n_tot, 2),
        },
        "strict3_pct_of_len": {
            "runaway_loop": round(100.0 * counts["strict3_runaway_loop"] / n_len, 2),
            "long_valid": round(100.0 * counts["strict3_long_valid"] / n_len, 2),
            "cap_mid_answer": round(100.0 * counts["strict3_cap_mid_answer"] / n_len, 2),
        },
        "any3_pct_of_all": {
            "runaway_loop": round(100.0 * counts["any3_runaway_loop"] / n_tot, 2),
            "long_valid": round(100.0 * counts["any3_long_valid"] / n_tot, 2),
            "cap_mid_answer": round(100.0 * counts["any3_cap_mid_answer"] / n_tot, 2),
        },
        "any3_pct_of_len": {
            "runaway_loop": round(100.0 * counts["any3_runaway_loop"] / n_len, 2),
            "long_valid": round(100.0 * counts["any3_long_valid"] / n_len, 2),
            "cap_mid_answer": round(100.0 * counts["any3_cap_mid_answer"] / n_len, 2),
        },
        "counts": dict(counts),
        "strict_period_median": float(statistics.median(periods_strict)) if periods_strict else None,
        "strict_onset_median": float(statistics.median(onsets_strict)) if onsets_strict else None,
        "class_summary": class_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records-prefix", default=DEFAULT_RECORDS_PREFIX)
    parser.add_argument("--pre-group", default="mochilce-mochi-base-step390251-merged")
    parser.add_argument("--post-group", default="mochilce-mochi-base-step393491")
    parser.add_argument("--output-prefix", default="")
    args = parser.parse_args()

    configure_coreweave_s3()
    export_configs = _inspect_export_configs()
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID, revision=TOKENIZER_REV)

    results: dict[str, Any] = {"export_configs": export_configs, "pre": {}, "post": {}}
    for side, group in (("pre", args.pre_group), ("post", args.post_group)):
        found = _discover_succeeded(args.records_prefix, group)
        for label in TARGET_BENCHMARKS:
            if label not in found:
                continue
            rec, rpath = found[label]
            results[side][label] = _classify_run(label, rec, rpath, tokenizer)

    lines = [
        "### COORD-1800 Item 1: Length-Stop Classification (Real Token IDs, Exact #203 loop-regress Detectors)",
        "",
        "| Benchmark | Ckpt | Scored | `len_stop` | Runaway loop (`runaway_strict` / `any_loop`) [% of all] | Long valid (`score>=0.5` or EOT-trunc `>=0.5`) | Cap mid-answer (non-loop) | `<|eot_id|>` leak in len_stops | Raw score -> EOT-trunc score |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for label in TARGET_BENCHMARKS:
        for side, tag in (("pre", "Pre `390251`"), ("post", "Post `393491`")):
            r = results[side].get(label)
            if not r:
                continue
            s3a = r["strict3_pct_of_all"]
            a3a = r["any3_pct_of_all"]
            s3l = r["strict3_pct_of_len"]
            a3l = r["any3_pct_of_len"]
            eot_pct = r["detectors_among_len_pct"].get("has_eot_marker_in_text", 0.0)
            raw_s = r["mean_score_raw"]
            eot_s = r["mean_score_eot_trunc"]
            score_str = f"{100*raw_s:.1f}% -> {100*eot_s:.1f}%" if (raw_s is not None and eot_s is not None) else "—"
            lines.append(
                f"| `{label}` | {tag} | {r['n_total']} | {r['length_stop_pct']:.1f}% ({r['n_length_stop']}) "
                f"| **{s3a['runaway_loop']:.1f}%** / {a3a['runaway_loop']:.1f}% ({s3l['runaway_loop']:.0f}% / {a3l['runaway_loop']:.0f}% of len) "
                f"| {s3a['long_valid']:.1f}% ({s3l['long_valid']:.0f}% of len) "
                f"| {s3a['cap_mid_answer']:.1f}% ({s3l['cap_mid_answer']:.0f}% of len) "
                f"| {eot_pct:.1f}% "
                f"| {score_str} |"
            )

    md = "\n".join(lines)
    print(md)
    print("\n--- EXPORT_CONFIGS ---")
    print(json.dumps(export_configs, indent=2, sort_keys=True))
    print("\n--- COMPACT_JSON_START ---")
    print(json.dumps(results, indent=2, sort_keys=True))
    print("--- COMPACT_JSON_END ---")

    if args.output_prefix:
        StoragePath(args.output_prefix).mkdirs()
        StoragePath(prefix_join(args.output_prefix, "length_stop_audit.md")).write_text(md + "\n")
        StoragePath(prefix_join(args.output_prefix, "length_stop_audit.json")).write_text(
            json.dumps(results, indent=2, sort_keys=True) + "\n"
        )


if __name__ == "__main__":
    main()
