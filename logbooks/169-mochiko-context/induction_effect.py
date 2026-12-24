# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare frozen lag-one induction against lag two and native direct u64.

    uv run python -m logbooks.169-mochiko-context.induction_effect --panel cross --recipient d768 --swapped

Changes subtract the second arm from the first. Require at least .0005 lower
full BPB, positive G64 change and at most .0005 higher 4K, 16K and 64K BPB.
The separate exchange test requires at least .0005 higher benefit (swapped
minus full) with no increase in swapped BPB. Here short is 64K and gain is
G64. Test both controls on each draw, then require both domains to pass.

Intervals resample paired documents for ordinary scores or whole donor
blocks for exchanges. BPB pools bytes within each source. The book_code
average gives the two sources equal weight. The 4096-byte sensitivity keeps
only pairs meeting the limit in both directions. Project exclusion removes
the audited project and its entire donor block from the respective tests.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import _check_corpus, _check_match, attention_settings, read_scores
from .budget_decision import TOLERANCE
from .chunk_effect import panel_paths
from .conditional_ensemble import _samples
from .contrast_effect import Joint
from .corpus import TOKENIZER_REVISION
from .density_effect import PANELS_USED, PROJECT_OVERLAP, _joint, _passes
from .direct_262 import PILOTS
from .direct_transfer import Panel
from .displacement_effect import Outcome
from .exchange_gap import BRIDGE_LIMIT, Block, _check_models, _draws, _metrics
from .exchange_gap import _read as _read_exchange
from .horizon_262 import METRICS, _summary
from .induction_read import InductionRead
from .long_books import HISTORY_GRID
from .matched_continuation import DIRECT_65K
from .matched_exposure import INHERITED
from .periodic_effect import DOMAINS, TARGET
from .pool_audit import overlapping_uid
from .pool_effect import Scores
from .prefix_swap import _bridges, paired_blocks, verified_scores
from .repeat_262 import GROUPS, PANELS, _checkpoint

RULES = {"dir": {}, "induction1": InductionRead(1).metadata(), "induction2": InductionRead(2).metadata()}
COMPARISONS = (("induction1", "induction2"), ("induction1", "dir"), ("induction2", "dir"))
type TokenCounts = dict[tuple[str, str], tuple[int, int]]


@dataclass(frozen=True)
class Coverage:
    documents: int
    pairs: int
    trios: int
    max_bridge_bytes: int | None


@dataclass(frozen=True)
class Sensitivity:
    bridge_limit_bytes: int | None
    coverage: dict[str, Coverage]
    outcomes: dict[str, Outcome]
    both_sources: dict[str, Joint] | None


@dataclass(frozen=True)
class Result:
    recipient: str
    target: int
    checkpoint: str
    rules: dict[str, dict]
    panels: dict[str, str]
    documents: dict[str, int]
    excluded: str | None
    outcomes: dict[str, Outcome]
    both_sources: dict[str, Joint]
    swapped: dict[str, Sensitivity]


def _validate(
    path: Path,
    source: str,
    size: str,
    checkpoint: str,
    digest: str,
    arm: str,
    counts: TokenCounts,
    *,
    swapped: bool,
) -> None:
    rule = RULES[arm]
    expected = (source, size, checkpoint, digest, (*INHERITED[:-1], rule.get("adapter_sha256")))
    with path.open() as stream:
        for row in map(json.loads, stream):
            identity = row["source"], row["size"], row["checkpoint"], row["dataset_hash"], attention_settings(row)
            overrides = {
                k: v
                for k, v in row.items()
                if v is not None
                and (
                    k.startswith(("induction_", "tail_", "recent_", "query_gate_"))
                    or k in ("adapter_sha256", "query_adapter", "global_kv", "kv_handoff")
                )
            }
            if identity != expected or overrides != rule:
                raise ValueError(f"Unexpected checkpoint, corpus or induction rule in {path}")
            if row.get("tokenizer_revision", TOKENIZER_REVISION) != TOKENIZER_REVISION:
                raise ValueError(f"Changed tokenizer in {path}")
            if row["condition"] not in (("swapped",) if swapped else HISTORY_GRID):
                raise ValueError(f"Unexpected condition in {path}")
            key = row["uid"], "full" if swapped else row["condition"]
            lengths = row["prompt_tokens"], row["n_tokens"]
            if any(type(t) is not int or t <= 0 for t in lengths) or counts.setdefault(key, lengths) != lengths:
                raise ValueError(f"Changed prompt or target token count in {path}")


def _blocks(
    tag: str,
    panel: Panel,
    size: str,
    checkpoint: str,
    paths: dict[str, Path],
    counts: TokenCounts,
    hashes: dict[str, str],
    skip: str | None,
) -> list[Block]:
    directory = panel.corpus.parent
    digest, examples = _read_exchange(directory / f"m169-{tag}-m64-marin.jsonl.gz")
    plan = directory / f"m169-{tag}-pairs64.json"
    source = PANELS[tag][0]
    if examples[0].source != source:
        raise ValueError(f"Unexpected exchange domain for {tag}")
    scores = []
    for arm, path in paths.items():
        swapped = path.with_name(path.name.replace("cg169-", "cg169-m64", 1))
        _validate(swapped, source, size, checkpoint, digest, arm, counts, swapped=True)
        data = verified_scores(examples, digest, path, swapped, "64k")
        if scores:
            _check_models(scores[0], data, "64k", native_pair=True)
        scores.append(data)
    groups = paired_blocks(examples, "64k", plan, scores)
    hashes[tag + "_exchange"] = digest
    hashes[tag + "_plan"] = json.loads(plan.read_text())["sha256"]
    units = []
    for group in groups:
        bridge = _bridges(group, "64k")
        if any(ex.uid == skip for ex in group):
            continue
        bits = np.array(
            [[sum(s.bits[source, ex.uid, cap] for ex in group) for cap in ("64k", "full", "swapped")] for s in scores]
        )
        units.append(Block(len(group), sum(len(ex.target.encode()) for ex in group), (bridge, bridge), bits))
    return units


def _summarize(samples: dict[str, np.ndarray], *, exchange: bool) -> tuple[dict[str, Outcome], dict[str, Joint] | None]:
    """Keep all three arms together on each draw, including the intersection across controls."""
    summary = _metrics if exchange else _summary
    outcomes, masks = {}, {}
    for source, data in samples.items():
        levels = dict(zip(RULES, data.swapaxes(0, 1), strict=True))
        changes = {f"{a}_minus_{b}": levels[a] - levels[b] for a, b in COMPARISONS}
        checks = {}
        for name, delta in changes.items():
            if not name.startswith("induction1_"):
                continue
            if exchange:
                _, full, swapped = delta.T
                checks[name] = (swapped - full >= TOLERANCE) & (swapped <= 0)
            else:
                checks[name] = _passes(delta)
        checks["all"] = np.logical_and.reduce(list(checks.values()))
        masks[source] = checks
        outcomes[source] = Outcome(
            {k: summary(v) for k, v in levels.items()},
            {k: summary(v) for k, v in changes.items()},
            {k: _joint(v) for k, v in checks.items()},
        )
    both = None
    if "book" in masks and "code" in masks:
        both = {k: _joint(v & masks["code"][k]) for k, v in masks["book"].items()}
    return outcomes, both


def _exchange(blocks: dict[str, list[Block]], limit: int | None) -> Sensitivity:
    groups = {
        source: [b for b in units if limit is None or (b.documents == 2 and max(b.max_bridge_bytes) <= limit)]
        for source, units in blocks.items()
    }
    samples = {source: _draws(source, units) for source, units in groups.items() if units}
    if len(samples) == 2:
        samples["book_code"] = (samples["book"] + samples["code"]) / 2
        groups["book_code"] = groups["book"] + groups["code"]
    coverage = {
        source: Coverage(
            sum(b.documents for b in units),
            sum(b.documents == 2 for b in units),
            sum(b.documents == 3 for b in units),
            max((max(b.max_bridge_bytes) for b in units), default=None),
        )
        for source, units in groups.items()
    }
    return Sensitivity(limit, coverage, *_summarize(samples, exchange=True))


def compare(
    root: Path,
    panels: dict[str, Panel],
    recipient: str,
    *,
    swapped: bool = False,
    exclude_overlap: str | None = None,
) -> Result:
    """Read only the raw direct checkpoint and its two frozen induction evaluations."""
    if recipient not in DIRECT_65K or not any(panels.keys() == set(GROUPS[g]) for g in PANELS_USED):
        raise ValueError("Select a registered width and one complete cross or fresh panel")
    if exclude_overlap is not None and "project262" not in panels:
        raise ValueError("Exclusion requires project262")
    checkpoint = _checkpoint(f"grug/{PILOTS[recipient]}", DIRECT_65K[recipient][1] + TARGET)
    hashes = {tag: panel.sha256 for tag, panel in panels.items()}
    files: dict[str, Scores] = {key: {} for key in RULES}
    documents, blocks = {}, {}
    for tag, panel in panels.items():
        source = PANELS[tag][0]
        paths = {arm: root / f"cg169-{tag}-{recipient}-262x16{arm}-u{TARGET}-a.jsonl" for arm in RULES}
        counts, original = {}, {}
        skip = None
        for arm, path in paths.items():
            _validate(path, source, recipient, checkpoint, panel.sha256, arm, counts, swapped=False)
            rows = read_scores(path)
            caps = {row.condition for row in rows.values()}
            if not set(METRICS[:4]) <= caps:
                raise ValueError(f"Missing required history in {path}")
            if arm == "dir":
                _check_corpus(panel.corpus, rows, HISTORY_GRID, [source], 0)
                original = rows
                if tag == "project262" and exclude_overlap is not None:
                    skip = overlapping_uid(panel.sha256, (r.uid for r in rows.values()), exclude_overlap)
                documents[source] = sum(r.condition == "full" and r.uid != skip for r in rows.values())
                if not documents[source]:
                    raise ValueError("Empty evaluation domain")
            else:
                # The induction runs may omit 32K and 128K. Check every supplied view.
                _check_match({k: r for k, r in original.items() if r.condition in caps}, rows)
            files[arm].update({k: r for k, r in rows.items() if r.uid != skip})
        if swapped:
            blocks[source] = _blocks(tag, panel, recipient, checkpoint, paths, counts, hashes, skip)

    views = _samples(files["dir"], list(DOMAINS), list(METRICS[:3]), list(files.values()))
    samples = {}
    for source, levels in views.items():
        levels["G64"] = levels["64k"] - levels["full"]
        samples[source] = np.stack([levels[k] for k in METRICS], axis=-1)
    outcomes, both = _summarize(samples, exchange=False)
    assert both is not None
    exchange = {}
    if swapped:
        exchange = {"all": _exchange(blocks, None), "pairs4096": _exchange(blocks, BRIDGE_LIMIT)}
    return Result(recipient, TARGET, checkpoint, RULES, hashes, documents, exclude_overlap, outcomes, both, exchange)


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--panel", choices=PANELS_USED, required=True)
    parser.add_argument("--recipient", choices=DIRECT_65K, required=True)
    parser.add_argument("--swapped", action="store_true")
    parser.add_argument("--exclude-overlap", nargs="?", const=PROJECT_OVERLAP, type=str.lower, metavar="HEX")
    args = parser.parse_args(argv)
    result = compare(
        args.root,
        panel_paths(args.corpus_dir, args.panel),
        args.recipient,
        swapped=args.swapped,
        exclude_overlap=args.exclude_overlap,
    )
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
