# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Forecast the effect of switching to 262K at half of a width-scaled budget.

    uv run python -m logbooks.169-mochiko-context.switch_transfer --recipient d2048
    uv run python -m logbooks.169-mochiko-context.switch_transfer --recipient d2048 --verify scaled fixed

Each effect compares a single switched path to continuing at 65K. Both
average the same three 65K saves and one, different, final save. Fit only
on narrower widths. Fixed uses 64 equivalent updates. Scaled uses 128/754
of the reference budget, rounded to the nearest even number of updates.

The primary forecast is the mean scaled effect. Controls predict the nearest
effect, a log-width projection, the mean fixed effect and zero. Verification
opens only the requested recipient arms. For --fresh, condition on the
forecasts from the first panel and resample only the replication documents.
On the first panel refit within each paired draw. The joint pass requires
lower full BPB and higher G64 with at most .0005 additional loss per short
history. Intervals are conditional on the observed training runs.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import Estimate, _check_corpus, _check_match, _estimate, attention_settings, read_scores
from .chunk_effect import panel_paths
from .conditional_ensemble import _samples
from .corpus import TOKENIZER_REVISION
from .direct_transfer import Panel
from .dose import extrapolate
from .horizon_262 import METRICS, _summary
from .long_books import HISTORY_GRID
from .matched_continuation import DIRECT_65K, MATCHED_PILOTS, offsets
from .matched_exposure import INHERITED
from .mean_horizon import Comparison, _compare, _domains
from .mean_transfer import _mean_id
from .pool_audit import overlapping_uid
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .split_plan import (
    FRACTIONAL_CUT,
    FRACTIONAL_MATCHED,
    FRACTIONAL_OFFSETS,
    FRACTIONAL_SPLIT,
    FRACTIONAL_TARGETS,
    SPLIT_PILOTS,
)
from .switch_weight import checkpoint_id
from .temporal_mean import _source_paths

WIDTHS = tuple(sorted(FRACTIONAL_TARGETS, key=lambda d: int(d[1:])))
PRIMARY = "scaled_mean"
FIXED = 64
POLICIES = ("scaled", "fixed")


@dataclass(frozen=True)
class Error:
    signed: dict[str, Estimate]
    max_error: Estimate
    primary_minus_method: Estimate


@dataclass(frozen=True)
class Result:
    recipient: str
    targets: dict[str, int]
    panels: dict[str, str]
    exclude_overlap: str | None
    mean_ids: dict[str, str]
    donors: dict[str, dict[str, Comparison]]
    forecast: dict[str, Comparison]
    actual: dict[str, Comparison]
    errors: dict[str, dict[str, Error]]
    difference_of_effects: Comparison | None


def _files(root: Path, tag: str, size: str, policy: str) -> list[tuple[Path, list[str]]]:
    if policy in ("scaled", "cut"):
        target = FRACTIONAL_TARGETS[size]
        control = FRACTIONAL_MATCHED[size]
        switch = (FRACTIONAL_CUT if policy == "cut" else FRACTIONAL_SPLIT)[size]
        saves = FRACTIONAL_OFFSETS[size]
    else:
        target = FIXED
        control, switch = MATCHED_PILOTS[size], SPLIT_PILOTS[size, FIXED]
        saves = offsets(size)[:4]
    steps = [DIRECT_65K[size][1] + n for n in saves]
    aligned = [*steps[:-1], steps[-2] + target // 2]
    files = []
    switch_label = "262x16splitcutmean" if policy == "cut" else "262x16splitalignedmean"
    for name, run, window in (("65matchedmean", control, steps), (switch_label, switch, aligned)):
        path = root / f"cg169-{tag}-{size}-{name}-u{target}-a.jsonl"
        endpoint = _checkpoint(f"grug/{run}", window[-1])
        files.append((path, list(_source_paths(endpoint, window))))
    return files


def _panel_levels(
    root: Path,
    tag: str,
    panel: Panel,
    trials: list[tuple[str, str]],
    identities: dict[str, str],
    exclude_overlap: str | None,
    *,
    weighted: bool = False,
) -> np.ndarray:
    source = PANELS[tag][0]
    files = []
    shared = {}
    for size, policy in trials:
        ordinary = _files(root, tag, size, policy)
        paths = [(path, expected, False) for path, expected in ordinary]
        if weighted:
            paths.extend(
                (p.with_name(p.name.replace("mean-u", "lightmean-u")), expected, True) for p, expected in ordinary
            )
        for path, checkpoints, light in paths:
            if light:
                with path.open() as stream:
                    first = json.loads(next(stream))
                mean = checkpoint_id(first)
                if [x["path"] for x in first["temporal_sources"]] != checkpoints:
                    raise ValueError(f"Unexpected weighted window in {path}")
            else:
                mean = _mean_id(path, checkpoints)
            key = path.name.removeprefix(f"cg169-{tag}-")
            if identities.setdefault(key, mean) != mean:
                raise ValueError(f"Different mean manifests across panels for {key}")
            expected = source, size, panel.sha256, INHERITED
            with path.open() as stream:
                for i, row in enumerate(map(json.loads, stream)):
                    if light and checkpoint_id(row) != mean:
                        raise ValueError(f"Changed weighted manifest in {path}")
                    if row.get("tokenizer_revision", TOKENIZER_REVISION) != TOKENIZER_REVISION:
                        raise ValueError(f"Unexpected tokenizer in {path}")
                    if i == 0:
                        for endpoint in row["temporal_sources"]:
                            if shared.setdefault(endpoint["path"], endpoint) != endpoint:
                                raise ValueError(f"Different manifest for a shared checkpoint in {path}")
                    identity = row["source"], row["size"], row["dataset_hash"], attention_settings(row)
                    if identity != expected or any(
                        row.get(k) is not None for k in ("global_kv", "tail_slope", "query_gate_scale", "recent_beta")
                    ):
                        raise ValueError(f"Unexpected model, corpus or attention in {path}")
            scores = read_scores(path)
            if files:
                _check_match(files[0], scores)
                if any(r.n_tokens != files[0][k].n_tokens for k, r in scores.items()):
                    raise ValueError(f"Changed token counts in {path}")
            else:
                _check_corpus(panel.corpus, scores, HISTORY_GRID, [source], 0)
            files.append(scores)

    if exclude_overlap is not None and tag == "project262":
        docs = [r.uid for r in files[0].values() if r.condition == "full"]
        skip = overlapping_uid(panel.sha256, docs, exclude_overlap)
        if len(docs) <= 1:
            raise ValueError("Exclusion leaves an empty panel")
        files = [{k: r for k, r in scores.items() if r.uid != skip} for scores in files]

    views = _samples(files[0], [source], list(METRICS[:3]), files)[source]
    views["G64"] = views["64k"] - views["full"]
    values = np.stack([views[k] for k in METRICS], axis=-1)
    return values.swapaxes(0, 1)


def _predict(donors: dict[str, dict[str, np.ndarray]], recipient: str) -> dict[str, np.ndarray]:
    if not donors:
        return {}
    scaled = np.stack([v["scaled"] for v in donors.values()])
    fixed = np.stack([v["fixed"] for v in donors.values()])
    result = {
        PRIMARY: scaled.mean(axis=0),
        "nearest": scaled[-1],
        "fixed_mean": fixed.mean(axis=0),
        "zero": np.zeros_like(scaled[-1]),
    }
    if len(donors) >= 3:
        weights = extrapolate([int(d[1:]) for d in donors], int(recipient[1:]), np.eye(len(donors)))["log"]
        result["log_width"] = np.tensordot(weights, scaled, axes=1)
    return result


def _errors(
    predictions: dict[str, np.ndarray], actual: np.ndarray, primary: str = PRIMARY
) -> dict[str, dict[str, Error]]:
    if not predictions:
        return {}
    errors = {k: _domains(v - actual) for k, v in predictions.items()}
    result = {}
    for source in _domains(actual):
        worst = {k: abs(v[source]).max(axis=1) for k, v in errors.items()}
        result[source] = {
            k: Error(_summary(v[source]), _estimate(worst[k]), _estimate(worst[primary] - worst[k]))
            for k, v in errors.items()
        }
    return result


def fit(
    root: Path,
    panels: dict[str, Panel],
    recipient: str,
    verify: tuple[str, ...] = (),
    *,
    fresh: dict[str, Panel] | None = None,
    exclude_overlap: str | None = None,
) -> Result:
    """Predict control-relative effects on narrower models and check requested recipient policies."""
    if panels.keys() != set(GROUPS["cross"]) or recipient not in WIDTHS:
        raise ValueError("Expected both calibration panels and a registered width")
    if len(verify) != len(set(verify)) or not set(verify) <= set(POLICIES):
        raise ValueError("Expected distinct recipient policies")
    if fresh is not None and (not verify or fresh.keys() != set(GROUPS["fresh"])):
        raise ValueError("Supply both replication panels with a verification request")
    identities = {}

    def effects(
        group: str, inputs: dict[str, Panel], trials: list[tuple[str, str]]
    ) -> dict[tuple[str, str], np.ndarray]:
        if not trials:
            return {}
        levels = np.stack(
            [_panel_levels(root, tag, inputs[tag], trials, identities, exclude_overlap) for tag in GROUPS[group]],
            axis=1,
        )
        return dict(zip(trials, levels[1::2] - levels[::2], strict=True))

    sizes = WIDTHS[: WIDTHS.index(recipient)]
    calibration = effects("cross", panels, [(s, p) for s in sizes for p in POLICIES])
    donors = {s: {p: calibration[s, p] for p in POLICIES} for s in sizes}
    forecast = _predict(donors, recipient)
    held = effects("fresh" if fresh else "cross", fresh or panels, [(recipient, p) for p in verify])
    actual = {p: held[recipient, p] for p in verify}
    predictions = {k: x[:, :1] for k, x in forecast.items()} if fresh else forecast
    return Result(
        recipient=recipient,
        targets={d: FRACTIONAL_TARGETS[d] for d in (*sizes, recipient)},
        panels={k: v.sha256 for k, v in (panels | (fresh or {})).items()},
        exclude_overlap=exclude_overlap,
        mean_ids=identities,
        donors={s: {p: _compare(x) for p, x in arms.items()} for s, arms in donors.items()},
        forecast={k: _compare(x) for k, x in forecast.items()},
        actual={p: _compare(x) for p, x in actual.items()},
        errors=_errors(predictions, actual["scaled"]) if "scaled" in actual else {},
        difference_of_effects=_compare(actual["scaled"] - actual["fixed"]) if len(actual) == 2 else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--recipient", choices=WIDTHS, required=True)
    parser.add_argument("--verify", choices=POLICIES, nargs="+", default=())
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--exclude-overlap", type=str.lower, metavar="HEX")
    args = parser.parse_args()
    result = fit(
        args.root,
        panel_paths(args.corpus_dir, "cross"),
        args.recipient,
        tuple(args.verify),
        fresh=panel_paths(args.corpus_dir, "fresh") if args.fresh else None,
        exclude_overlap=args.exclude_overlap,
    )
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
