# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Evaluate native 262K quality and the share of the Qwen G64 gap closed.

    uv run python -m logbooks.169-mochiko-context.joint_quality \
        --panel BOOKS PARENT_BOOKS TREATMENT_BOOKS QWEN_BOOKS \
        --panel CODE PARENT_CODE TREATMENT_CODE QWEN_CODE

Use six-cap conditional scores with token losses, guard 0 and similarity
scale 16 on both Mochiko arms. Either may be a derived checkpoint. Qwen
uses native token losses. All calculations use uncorrected likelihoods.

Differences subtract parent from treatment. Passing requires lower full
BPB, higher G64 and at most .0005 added BPB at 4K, 16K and 64K. The minimum
margin is the smallest slack across these five criteria. both_sources needs
both domains to pass on the same draw. book_code averages them equally.

Gaps subtract Mochiko G64 from Qwen G64. Report treatment improvement divided
by initial gap only if that gap exceeds 1e-12 on the point and all 4000
paired document draws. Fractions can exceed one after crossing Qwen or be
negative after regression. Intervals condition on the three checkpoints.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import history_contrast, history_transfer
from .analysis import ATTENTION_FIELDS, Estimate, _check_corpus, _check_match, _estimate, _select, read_scores
from .budget_decision import TOLERANCE
from .conditional_ensemble import _samples, _token_losses
from .conditional_report import TEMPERATURE
from .history_ensemble import _losses
from .policy_comparison import STAGE_CAPS, Panel, _ordered_models

CAPS = STAGE_CAPS["ctx262k"]
ROLES = ("parent", "treatment", "qwen")
GUARDS = ("4k", "16k", "64k")
GAP_FLOOR = 1e-12
IDENTITY = (
    "size",
    "checkpoint",
    "tokenizer_revision",
    *ATTENTION_FIELDS,
    "depth_ramp",
    "uniform_ramp",
    "adapter_sha256",
)
HISTORY_IDS = {"history_contrast": history_contrast.checkpoint_id, "history_transfer": history_transfer.checkpoint_id}


@dataclass(frozen=True)
class Joint:
    passed: bool
    pass_fraction: float
    minimum_margin: Estimate


@dataclass(frozen=True)
class Outcome:
    documents: int
    levels: dict[str, dict[str, Estimate]]
    difference: dict[str, Estimate]
    joint: Joint
    initial_gap: Estimate
    remaining_gap: Estimate
    positive_gap_fraction: float
    fraction_closed: Estimate | None


@dataclass(frozen=True)
class Result:
    models: dict[str, dict]
    panel_hashes: dict[str, str]
    tolerance: float
    ratio_rule: str
    outcomes: dict[str, Outcome]
    both_sources: Joint


def _variant(path: Path) -> dict:
    # _ordered_models verifies interpolation and temporal means. Also bind any
    # signed combinations of means and global-KV overrides to a single identity.
    settings = None
    with path.open() as rows:
        for row in map(json.loads, rows):
            if validate := HISTORY_IDS.get(row["checkpoint"].partition(":")[0]):
                validate(row)
            extra = {k: row.get(k) for k in ("global_kv", "kv_handoff", "checkpoint_metadata_sha256")}
            if settings is not None and settings != extra:
                raise ValueError(f"Mixed KV settings in {path}")
            settings = extra
    assert settings is not None
    return settings


def _joint(passed: np.ndarray, margin: np.ndarray) -> Joint:
    return Joint(bool(passed[0]), float(passed[1:].mean()), _estimate(margin))


def _outcome(n: int, views: dict[str, np.ndarray]) -> tuple[Outcome, np.ndarray, np.ndarray]:
    levels = {role: {k: _estimate(x[:, i]) for k, x in views.items()} for i, role in enumerate(ROLES)}
    delta = {k: x[:, 1] - x[:, 0] for k, x in views.items()}
    slack = np.minimum.reduce([TOLERANCE - delta[cap] for cap in GUARDS])
    passed = (slack >= 0) & (delta["full"] < 0) & (delta["G64"] > 0)
    margin = np.minimum.reduce([slack, -delta["full"], delta["G64"]])
    parent, treatment, qwen = views["G64"].T
    initial, remaining = qwen - parent, qwen - treatment
    positive = initial > GAP_FLOOR
    outcome = Outcome(
        n,
        levels,
        {k: _estimate(x) for k, x in delta.items()},
        _joint(passed, margin),
        _estimate(initial),
        _estimate(remaining),
        float(positive[1:].mean()),
        _estimate(delta["G64"] / initial) if positive.all() else None,
    )
    return outcome, passed, margin


def compare(panels: list[Panel]) -> Result:
    """Compare one book panel and one code panel, matching exact inputs across models."""
    if len(panels) != 2 or any(len(panel) != 4 for panel in panels):
        raise ValueError("Supply two panels with CORPUS PARENT TREATMENT QWEN")
    identities = _ordered_models(panels, "ctx262k")
    models = {k: dict(zip(IDENTITY, identity, strict=True)) for k, identity in zip(ROLES, identities, strict=True)}
    docs, hashes, draws = {}, {}, {}
    for corpus, parent, treatment, qwen in panels:
        a, b, q = read_scores(parent), read_scores(treatment), _select(qwen, CAPS, None)
        _check_match(a, b)
        _check_match(a, q)
        if any(row.n_tokens != b[k].n_tokens for k, row in a.items()):
            raise ValueError("Different Mochiko target token counts")
        sources = {row.source for row in a.values()}
        if len(sources) != 1 or not sources <= {"book", "code"} or sources.intersection(docs):
            raise ValueError("Expected disjoint book and code panels")
        (source,) = sources
        _check_corpus(corpus, a, CAPS, [source], 0)
        for role, path, rows in (("parent", parent, a), ("treatment", treatment, b)):
            extra = _variant(path)
            if models[role].setdefault("kv", extra) != extra:
                raise ValueError("Different KV settings across sources")
            _token_losses(path, rows, guard=0, temperature=TEMPERATURE)
        _losses(qwen, q)
        docs[source] = sum(row.condition == "full" for row in a.values())
        hashes[source] = next(iter(a.values())).dataset_hash
        views = _samples(a, [source], list(CAPS), [a, b, q])[source]
        for cap in GUARDS:
            views[f"G{cap[:-1]}"] = views[cap] - views["full"]
        draws[source] = views

    docs["book_code"] = docs["book"] + docs["code"]
    draws["book_code"] = {k: (x + draws["code"][k]) / 2 for k, x in draws["book"].items()}
    outcomes, passed, margins = {}, {}, {}
    for source, views in draws.items():
        outcomes[source], passed[source], margins[source] = _outcome(docs[source], views)
    both = _joint(passed["book"] & passed["code"], np.minimum(margins["book"], margins["code"]))
    rule = f"Qwen minus parent G64 exceeds {GAP_FLOOR:g} at the point and on every paired draw"
    return Result(models, hashes, TOLERANCE, rule, outcomes, both)


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--panel", type=Path, nargs=4, action="append", required=True, metavar="PATH")
    args = parser.parse_args(argv)
    print(json.dumps(asdict(compare(args.panel)), allow_nan=False))


if __name__ == "__main__":
    main()
