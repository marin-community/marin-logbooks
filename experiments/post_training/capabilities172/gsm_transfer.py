# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Offline, zero-shot GSM8K test selection and answer measurement.

The caller supplies the pinned test rows in parquet order. This module makes no
network requests and does not load any train data. Native harness scores are
reported alongside a deliberately conservative numeric extraction. Keep the
raw response because neither parser is a semantic judge.
"""

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from taskcompendium.importers.evalchemy.scorers.harness_generation import grade_harness_generation_candidate

SOURCE_REPOSITORY = "openai/gsm8k"
SOURCE_REVISION = "740312add88f781978c0658806c59bc2815b9866"
SOURCE_FILE = "main/test-00000-of-00001.parquet"
SOURCE_ROWS = 1319
DEFAULT_SELECTION_SEED = 1722026

# A signed integer or decimal, with conventional comma grouping. The lookarounds
# reject fragments of decimals, identifiers, and Unicode-minus signed numbers.
NUMBER = r"[+\-\u2212]?\s*\$?\s*(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
NUMBER_TOKEN = re.compile(rf"(?<![\w.])({NUMBER})(?![\w.]|\.\d)")
DIRECT = re.compile(rf"^\s*({NUMBER})\s*\.?\s*$")
FINAL_MARKER = re.compile(rf"(?i)\b(?:final\s+answer|answer|final\s+result|result)\s*(?:is|:|=)\s*({NUMBER})")
HASH_MARKER = re.compile(rf"(?m)^\s*####\s*({NUMBER})\s*\.?\s*$")
BOX = re.compile(r"\\(?:boxed|fbox)\s*\{([^{}]*)\}")


@dataclass(frozen=True)
class GsmCase:
    """Pinned source row, with a canonical physical parquet row index."""

    case_id: str
    source_index: int
    question: str
    expected: str


@dataclass(frozen=True)
class InferenceSettings:
    """Shared inference parameters for every request in a comparison."""

    max_tokens: int
    temperature: float
    top_p: float
    enable_thinking: bool

    def __post_init__(self) -> None:
        if self.max_tokens <= 0 or self.temperature < 0 or not 0 < self.top_p <= 1:
            raise ValueError("Invalid inference settings")


@dataclass(frozen=True)
class GsmRequest:
    """An inference request without the reference answer."""

    case_id: str
    messages: tuple[dict[str, str], ...]
    settings: InferenceSettings


def _number(text: str) -> Decimal | None:
    raw = text.strip().replace("\u2212", "-").replace(",", "").replace("$", "")
    raw = re.sub(r"\s+", "", raw)
    try:
        value = Decimal(raw)
    except InvalidOperation:
        return None
    return value if value.is_finite() else None


def make_cases(rows: Sequence[Mapping[str, object]], *, expected_count: int = SOURCE_ROWS) -> list[GsmCase]:
    """Convert the complete ordered test parquet into stable physical row IDs.

    Supply rows from SOURCE_FILE at SOURCE_REVISION in their original order.
    `expected_count` is overridable only to permit explicit fixture tests. The
    module cannot authenticate bytes supplied by the caller; the caller must
    record and verify their origin and, where possible, their content hash.
    """
    if len(rows) != expected_count:
        raise ValueError(f"Expected {expected_count} test rows, got {len(rows)}")
    result = []
    for index, row in enumerate(rows):
        question, solution = row.get("question"), row.get("answer")
        if not isinstance(question, str) or not question.strip() or not isinstance(solution, str):
            raise ValueError(f"Invalid GSM8K row {index}")
        prefix, delimiter, expected = solution.rpartition("####")
        if not delimiter or not prefix.strip() or not DIRECT.fullmatch(expected) or _number(expected) is None:
            raise ValueError(f"Invalid GSM8K reference at row {index}")
        case_id = f"{SOURCE_REPOSITORY}@{SOURCE_REVISION}:{SOURCE_FILE}:{index}"
        result.append(GsmCase(case_id, index, question, expected.strip()))
    return result


def select_cases(
    cases: Sequence[GsmCase], *, count: int | None = 256, seed: int = DEFAULT_SELECTION_SEED
) -> list[GsmCase]:
    """Select by stable hash, returning source order; count=None selects all.

    The ID, selection seed and source revision enter the hash. Input ordering
    does not change the selection. Supply the entire frozen source panel before
    selection so sampling cannot accidentally become a prefix sample.
    """
    ids = [case.case_id for case in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate GSM8K IDs")
    if count is not None and (count <= 0 or count > len(cases)):
        raise ValueError("Sample count must be positive and no larger than the panel")
    ranked = sorted(
        cases,
        key=lambda case: (hashlib.sha256(f"gsm172:{seed}:{case.case_id}".encode()).digest(), case.case_id),
    )
    chosen = ranked if count is None else ranked[:count]
    return sorted(chosen, key=lambda case: case.source_index)


def make_requests(cases: Sequence[GsmCase], settings: InferenceSettings) -> list[GsmRequest]:
    """Create matched, raw-question chat requests with common inference settings.

    Prompts consist solely of the source question in one user message. This is
    a documented natural-answer protocol; it is not necessarily byte-identical
    to the native GSM8K harness's completion template or its chat conversion.
    """
    return [GsmRequest(case.case_id, ({"role": "user", "content": case.question},), settings) for case in cases]


def _explicit_candidates(response: str) -> tuple[list[tuple[str, str]], bool]:
    """Return explicit scalar markers and whether any marker is nonnumeric."""
    candidates: list[tuple[str, str]] = []
    invalid_marker = False
    for match in HASH_MARKER.finditer(response):
        candidates.append(("hash_marker", match.group(1)))
    for match in BOX.finditer(response):
        inner = match.group(1).strip().replace(r"\$", "$")
        scalar = DIRECT.fullmatch(inner)
        if scalar:
            candidates.append(("boxed", scalar.group(1)))
        else:
            invalid_marker = True
    for match in FINAL_MARKER.finditer(response):
        # A second number on the same final-answer line may be an alternative,
        # a fraction, an equation, a date, or other context. Do not guess.
        end = response.find("\n", match.end())
        tail = response[match.end() : end if end >= 0 else len(response)]
        if NUMBER_TOKEN.search(tail):
            invalid_marker = True
        candidates.append(("final_marker", match.group(1)))
    return candidates, invalid_marker


def grade(case: GsmCase, response: str, finish: str) -> dict[str, object]:
    """Return native harness scores and conservative numeric evidence.

    A unique explicit scalar takes priority over incidental numbers in the
    reasoning. Conflicting explicit markers or a multi-number final line are
    unscorable. A bare-number final line is accepted when no marker exists.
    Length stops never score as success. The native results use Marin's own
    extraction and are kept separately so disagreements can be audited.
    """
    native = grade_harness_generation_candidate("gsm8k", ((case.expected,),), response, case.question)
    detail = native.detail
    assert isinstance(detail, dict)
    native_metrics = detail["metrics"]
    native_extracted = detail["extracted"]
    all_numbers = [m.group(1).strip() for m in NUMBER_TOKEN.finditer(response)]
    explicit, invalid_marker = _explicit_candidates(response)
    values = {_number(value) for _, value in explicit}
    if None in values:
        invalid_marker = True
        values.discard(None)
    conflicting = len(values) > 1
    source = "none"
    extracted = None
    if explicit and not invalid_marker and not conflicting:
        source, extracted = explicit[-1]
    elif not explicit and not invalid_marker:
        direct = DIRECT.fullmatch(response)
        if direct:
            source, extracted = "direct", direct.group(1)
        else:
            lines = [line.strip() for line in response.splitlines() if line.strip()]
            last = lines[-1] if lines else ""
            last_number = DIRECT.fullmatch(last)
            if last_number:
                source, extracted = "last_line", last_number.group(1)
    expected = _number(case.expected)
    value = _number(extracted) if extracted is not None else None
    stopped = finish == "stop"
    single = DIRECT.fullmatch(response)
    raw_marker = bool(HASH_MARKER.search(response))
    flexible = None if value is None or not stopped else value == expected
    return {
        "terminated_normally": stopped,
        "strict_single_compliant": stopped and single is not None,
        "strict_single_correct": stopped and single is not None and _number(single.group(1)) == expected,
        "strict_hash_compliant": stopped and raw_marker and not conflicting and not invalid_marker,
        "strict_hash_correct": stopped and raw_marker and not conflicting and not invalid_marker and value == expected,
        "flexible_correct": flexible,
        "extraction_source": source,
        "extracted": extracted,
        "numeric_tokens": len(all_numbers),
        "multiple_numeric_tokens": len(all_numbers) > 1,
        "explicit_marker_count": len(explicit),
        "conflicting_explicit_values": conflicting,
        "invalid_or_multivalue_marker": invalid_marker,
        "native_strict_correct": stopped and bool(native_metrics["exact_match,strict-match"]),
        "native_flexible_correct": stopped and bool(native_metrics["exact_match,flexible-extract"]),
        "native_extracted_strict": native_extracted["strict-match"],
        "native_extracted_flexible": native_extracted["flexible-extract"],
    }
