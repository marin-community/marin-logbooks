# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""AgenticBPB at multiple context caps on paired SWE-PreTrain public dev sessions.

Each cap uses the original half-window stride with no added BOS. A target at
session position i is predicted at i-1 in the earliest window including i.
Unused windows and vocabulary projections can be skipped by causal models.
"""

import hashlib
import json
import math
import time
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import batched

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.buckets import filesystem_for

from .agent_causality import check_causality
from .measure import load_scorer, parse_args

CAPS = {"4k": 4096, "16k": 16384, "65k": 65536}
PANEL_DIGEST = "ece785ef260dd601df336c9a7b20ea2eb19841eaa174d2565b3aade0900bf51d"
MIN_WIDTH = 4096
MIN_TARGETS = 1024


@dataclass(frozen=True)
class Session:
    index: int
    repo: int
    sizes: np.ndarray
    histories: np.ndarray
    ids: np.ndarray
    targets: np.ndarray
    calls: np.ndarray


def sessions(path: str, tokenizer: str) -> list[Session]:
    """Read the frozen paired panel without loading any raw session text."""
    fs, key = filesystem_for(path)
    data = fs.cat(key)
    if hashlib.sha256(data).hexdigest() != PANEL_DIGEST:
        raise ValueError("Expected the frozen SWE-PreTrain dev panel")
    columns = ["session", "repo", "bytes", "common_history", *(f"{tokenizer}_{k}" for k in ("ids", "targets", "calls"))]
    table = pq.read_table(pa.BufferReader(data), columns=columns)
    result = []
    for i in range(len(table)):
        arrays = [table[k][i].values.to_numpy() for k in columns[2:]]
        result.append(Session(table["session"][i].as_py(), table["repo"][i].as_py(), *arrays))
    return result


@dataclass(frozen=True)
class Window:
    session: int
    start: int
    end: int
    first: int
    stop: int

    @property
    def shape(self):
        width = max(MIN_WIDTH, 1 << (self.end - self.start - 1).bit_length())
        count = max(MIN_TARGETS, 1 << (self.stop - self.first - 1).bit_length())
        return width, count


def windows(session: Session, cap: int) -> Iterator[Window]:
    """Partition scored token indices once, including calls split across windows."""
    if cap < 2 or np.any(np.diff(session.targets) <= 0):
        raise ValueError("Expected a valid cap and sorted unique token indices")
    first = 0
    for start in range(0, len(session.ids), cap // 2):
        end = min(len(session.ids), start + cap)
        stop = int(session.targets.searchsorted(end))
        if stop > first:
            if session.targets[first] <= start:
                raise ValueError("Missing causal predictor for an argument token")
            yield Window(session.index, start, end, first, stop)
            first = stop
        if end == len(session.ids):
            break
    if first != len(session.targets):
        raise ValueError("Missing argument tokens at end of session")


def score_calls(scorer, inputs: list[Session], cap: int, batch_tokens: int, devices: int) -> list[np.ndarray]:
    """Accumulate natural log probabilities into bits per recorded call."""
    groups = defaultdict(list)
    scores = []
    for index, sample in enumerate(inputs):
        if sample.index != index or len(sample.targets) != len(sample.calls):
            raise ValueError("Inconsistent session or call indexing")
        scores.append(np.full(len(sample.targets), np.nan))
        for window in windows(sample, cap):
            groups[window.shape].append(window)
    start_time = time.monotonic()
    for (width, count), group in sorted(groups.items()):
        rows = max(1, batch_tokens // width) * devices
        for batch in batched(group, rows):
            tokens = np.zeros((rows, width), np.int32)
            positions = np.zeros((rows, count), np.int32)
            targets = np.zeros_like(positions)
            for j, w in enumerate(batch):
                sample = inputs[w.session]
                where = sample.targets[w.first : w.stop]
                tokens[j, : w.end - w.start] = sample.ids[w.start : w.end]
                positions[j, : len(where)] = where - w.start - 1
                targets[j, : len(where)] = sample.ids[where]
            logps = np.asarray(scorer.score(tokens, positions, targets))
            if logps.shape != positions.shape:
                raise ValueError("Unexpected log probability shape")
            for j, w in enumerate(batch):
                scores[w.session][w.first : w.stop] = logps[j, : w.stop - w.first]
        print(
            "cap, shape, windows, seconds",
            cap,
            (width, count),
            len(group),
            round(time.monotonic() - start_time, 2),
            flush=True,
        )
    result = []
    for sample, logp in zip(inputs, scores, strict=True):
        if not np.isfinite(logp).all():
            raise ValueError("Missing or invalid argument scores")
        result.append(np.bincount(sample.calls, weights=-logp / math.log(2), minlength=len(sample.sizes)))
    return result


def read_sessions(args) -> list[Session]:
    """Validate the panel and output path before loading model weights."""
    requested = args.conditions or list(CAPS)
    if (
        set(requested) - set(CAPS)
        or len(set(requested)) != len(requested)
        or args.sources
        or args.per_source
        or args.token_losses
        or args.context_scales
    ):
        raise ValueError("Use distinct dev conditions from 4k, 16k, 65k and the complete sample")
    fs, key = filesystem_for(args.out)
    if fs.exists(key):
        raise FileExistsError(args.out)
    return sessions(args.corpus, "qwen" if args.stage == "qwen" else "mochiko")


def session_rows(
    args, inputs: list[Session], results, config, provenance: dict, condition: str, max_diff: float
) -> Iterator[dict]:
    """Attach paired call metadata to a cap's losses using the original session IDs."""
    for sample, bits in zip(inputs, results, strict=True):
        yield dict(
            dataset_hash=PANEL_DIGEST,
            source="argument",
            uid=str(sample.index),
            repo=sample.repo,
            size=args.size,
            stage=args.stage,
            **provenance,
            condition=condition,
            qk=args.qk,
            depth_ramp=args.depth_ramp,
            uniform_ramp=args.uniform_ramp,
            query_adapter=args.query_adapter,
            log_scaling_n_floor=config.log_scaling_n_floor if config is not None else None,
            log_scaling_alpha=config.log_scaling_alpha if config is not None else None,
            log_scaling_power=config.log_scaling_power if config is not None else None,
            max_logit_change=max_diff,
            tokens=len(sample.ids),
            argument_tokens=len(sample.targets),
            common_history=sample.histories.tolist(),
            call_bytes=sample.sizes.tolist(),
            call_bits=bits.tolist(),
        )


def write_rows(path: str, rows: list[dict]) -> None:
    fs, key = filesystem_for(path)
    with fs.open(key, "wt") as output:
        for row in rows:
            output.write(json.dumps(row, allow_nan=False) + "\n")
    print("wrote", len(rows), path, flush=True)


def score_sessions(args, inputs: list[Session], scorer, config, devices: int, provenance: dict) -> None:
    """Evaluate the pinned argument panel under one scorer and checkpoint identity."""
    longest = max(inputs, key=lambda s: len(s.ids))
    rows = []
    for condition in args.conditions or CAPS:
        cap = CAPS[condition]
        checks = check_causality(scorer, longest.ids, cap, devices)
        print("causal", condition, checks, flush=True)
        if not checks["ok"]:
            raise ValueError("Argument scorer failed the suffix perturbation check")
        results = score_calls(scorer, inputs, cap, args.batch_tokens, devices)
        rows.extend(session_rows(args, inputs, results, config, provenance, condition, checks["max_diff"]))
        print("finished", condition, "bits", math.fsum(b.sum() for b in results), flush=True)
    write_rows(args.out, rows)


def main():
    args = parse_args()
    inputs = read_sessions(args)
    scorer, config, devices = load_scorer(args)
    score_sessions(
        args, inputs, scorer, config, devices, dict(checkpoint=scorer.checkpoint, adapter_sha256=args.adapter_sha256)
    )


if __name__ == "__main__":
    main()
