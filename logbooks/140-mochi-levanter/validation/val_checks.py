# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score frozen-prefix teacher forcing against cached decoding and check the sampling distribution."""

import math
from dataclasses import dataclass, field
from statistics import mean

import numpy as np
from skyrl_train.trajectory_runners.routed_experts import decode_routed_experts

LIMIT = 128
WIDTH = 4
K = 8
STOP = [128001, 128009]
MIN_CLASS = 24
# Predeclared triage thresholds, not a model-quality or statistical equivalence guarantee.
GATES = dict(
    mean_odds=0.25,
    p95_odds=0.85,
    direct_mae=0.15,
    route_overlap=0.80,
    alignment_margin=0.12,
    extra_mean_odds=0.08,
    extra_route_loss=0.05,
    extra_direct_mae=0.06,
    alpha_per_test=0.001,
)


@dataclass(frozen=True)
class Draw:
    ordinal: int
    group: int
    temperature: float
    min_tokens: int
    seed: int


@dataclass(frozen=True)
class Trajectory:
    tokens: list[int]
    scores: list[dict[int, float]]
    routes: np.ndarray


@dataclass(frozen=True)
class FirstToken:
    anchor: int
    temperature: float
    scores: dict[int, float]
    route: np.ndarray


@dataclass(frozen=True)
class Gap:
    odds: float
    direct: float | None
    overlap: float
    previous: float | None
    following: float
    first: FirstToken | None = field(default=None, repr=False, compare=False)


def plan():
    # First four draws match the training filters. Two match eval filters and two enable direct score comparison.
    return [Draw(i, i // 8, 1.0 if i % 8 >= 6 else 0.7, int(i % 8 in (4, 5)), 81920 + i) for i in range(128)]


def prompts(panel):
    if len(panel) != 16:
        raise ValueError("Unexpected panel cardinality")
    selected = []
    for i, group in enumerate(panel):
        prefix = group["prompt"]
        cap = 2049 if i % 4 == 0 else 512
        # Retain the initial token and assistant end of long prompts.
        selected.append(prefix if len(prefix) <= cap else prefix[:1] + prefix[1 - cap :])
    if len({tuple(p) for p in selected}) != 16 or not all(selected):
        raise ValueError("Panel has duplicate or empty validation contexts")
    return selected


def choice(data, prefix):
    (row,) = data["choices"]
    if row["prompt_token_ids"] != prefix or row["finish_reason"] not in ("length", "stop"):
        raise ValueError("Prompt or finish reason mismatch")
    if not row["token_ids"] or data["usage"]["completion_tokens"] != len(row["token_ids"]):
        raise ValueError("Output length mismatch")
    return row


def routes(row, start, count, *, skipped=0):
    n = len(row["prompt_token_ids"]) + len(row["token_ids"]) - 1 - skipped
    data = decode_routed_experts(row["routed_experts"], n)[start : start + count]
    if data.shape != (count, 48, 8) or not np.issubdtype(data.dtype, np.integer):
        raise ValueError("Missing predictor routes for the 48-layer top-8 target")
    if data.min() < 0 or data.max() >= 384:
        raise ValueError("Out of range expert")
    result = np.sort(data, axis=-1)
    if (np.diff(result, axis=-1) == 0).any():
        raise ValueError("Repeated expert within top-8")
    return result


def parse_generation(data, prefix):
    row = choice(data, prefix)
    ids = row["token_ids"]
    if len(ids) > LIMIT or (row["finish_reason"] == "length" and len(ids) != LIMIT):
        raise ValueError("Unexpected action count")
    scores = []
    lp = row["logprobs"]
    for t, label, sampled, table in zip(ids, lp["tokens"], lp["token_logprobs"], lp["top_logprobs"], strict=True):
        if label != f"token_id:{t}" or not all(name.startswith("token_id:") for name in table):
            raise ValueError("Token ID and selected logprob misaligned")
        by_id = {int(name[9:]): float(v) for name, v in table.items()}
        if len(by_id) < K or by_id[t] != sampled or any(not math.isfinite(s) or s > 1e-4 for s in by_id.values()):
            raise ValueError("Invalid chosen/top-K scores")
        if sum(math.exp(x) for x in by_id.values()) > 1.001:
            raise ValueError("Invalid probability mass")
        scores.append(by_id)
    return Trajectory(ids, scores, routes(row, len(prefix) - 1, len(ids)))


def overlap(a, b):
    return float(np.mean((a[:, :, None] == b[:, None, :]).any(axis=-1)))


def replay_gaps(data, prefix, seq, temperature):
    # Prompt scores at P+i predict action i from the route at P+i-1.
    row = choice(data, prefix + seq.tokens)
    p = len(prefix)
    n = len(seq.tokens)
    if len(row["token_ids"]) != 1 or len(row["prompt_logprobs"]) != p + n:
        raise ValueError("Missing teacher-forced prompt positions")
    ref_routes = routes(row, 0, n + 1, skipped=p - 1)
    result = []
    for i, (t, scores) in enumerate(zip(seq.tokens, seq.scores, strict=True)):
        table = row["prompt_logprobs"][p + i]
        target = {int(k): float(v["logprob"]) for k, v in table.items()}
        if len(target) < K or t not in target or not all(math.isfinite(s) for s in target.values()):
            raise ValueError("Invalid teacher-forced score")
        common = (target.keys() & scores.keys()) - {t}
        if not common:
            raise ValueError("No common alternative to compare")
        anchor = max(common, key=target.__getitem__)
        gap = abs((scores[t] - scores[anchor]) - (target[t] - target[anchor]) / temperature)
        direct = abs(scores[t] - target[t]) if temperature == 1.0 else None
        a = seq.routes[i]
        result.append(
            Gap(
                gap,
                direct,
                overlap(a, ref_routes[i]),
                overlap(a, ref_routes[i - 1]) if i else None,
                overlap(a, ref_routes[i + 1]),
                FirstToken(anchor, temperature, target, ref_routes[0].copy()) if i == 0 else None,
            )
        )
    return result


def annotate(events, n):
    """Label actual emitted tokens. A cropped terminal burst may contain only accepted drafts."""
    if not events or list(events[0]) != [0, 1, 1]:
        raise ValueError("First action must be the uncached prefill draw")
    labels = [["prefill"]]
    for j, (width, raw, emitted) in enumerate(events[1:], start=1):
        if not 0 <= width <= WIDTH or not 1 <= emitted <= raw <= width + 1 or (emitted != raw and j != len(events) - 1):
            raise ValueError("Invalid verifier widths")
        for pos in range(emitted):
            if not width:
                kind = "ordinary"
            elif pos < raw - 1:
                kind = "accepted"
            elif raw == width + 1:
                kind = "bonus"
            else:
                kind = "replacement"
            tags = [kind]
            if kind == "accepted":
                tags.append(f"accepted_{pos + 1}")
            if kind == "replacement":
                tags.append(f"rejected_after_{raw - 1}")
            if "replacement" in labels[-1]:
                tags.append("after_rejection")
            if "bonus" in labels[-1]:
                tags.append("after_bonus")
            if j == len(events) - 1:
                tags.append("terminal_block")
            labels.append(tags)
    if len(labels) != n:
        raise ValueError("Missing or duplicate committed actions")
    return labels


def calibration(trajectories, draws):
    """Test first-order top-1 calibration across all eligible positions, independently of accept/reject."""
    if len({d.seed for d in draws}) != len(draws):
        raise ValueError("Repeated random stream")
    n = 0
    hits = 0
    expected = variance = 0.0
    unique = set()
    for seq, d in zip(trajectories, draws, strict=True):
        unique.add((d.group, d.temperature, d.min_tokens, tuple(seq.tokens)))
        for t, scores in zip(seq.tokens[1:], seq.scores[1:], strict=True):
            # Selection order begins with the sampled token. Break ties by ID instead.
            choice_id = min(scores, key=lambda t: (-scores[t], t))
            if sum(v == scores[choice_id] for v in scores.values()) >= K:
                continue
            p = min(1.0, math.exp(scores[choice_id]))
            n += 1
            hits += int(t == choice_id)
            expected += p
            variance += p * (1 - p)
    # A bounded martingale difference per position, zero after early stop. Fixed maximum horizon.
    bound = math.sqrt(0.5 * len(draws) * (LIMIT - 1) * math.log(2 / GATES["alpha_per_test"]))
    if not n or variance < 50:
        raise ValueError("Insufficient stochastic positions for calibration")
    return dict(
        requests=len(draws),
        seeds=len({d.seed for d in draws}),
        duplicate_paths=len(draws) - len(unique),
        n=n,
        observed=hits / n,
        expected=expected / n,
        delta=(hits - expected) / n,
        sensitivity=bound / n,
        variance=variance,
        alert=abs(hits - expected) > bound,
    )


def summary(points):
    odds = [p.odds for p in points]
    if not odds:
        raise ValueError("Empty alignment sample")
    direct = [p.direct for p in points if p.direct is not None]
    prior = [p.previous for p in points if p.previous is not None]
    return dict(
        n=len(points),
        mean_odds=mean(odds),
        p95_odds=float(np.quantile(odds, 0.95)),
        max_odds=max(odds),
        direct_n=len(direct),
        direct_mae=mean(direct) if direct else None,
        route_overlap=mean(p.overlap for p in points),
        previous=mean(prior) if prior else None,
        following=mean(p.following for p in points),
    )


def assess(by_arm, samples):
    findings = []
    for arm, tables in by_arm.items():
        for group, values in samples[arm].items():
            if values["alert"]:
                findings.append(f"{arm}/{group} top-1 sampling residual")
        for name, table in tables.items():
            if name == "ordinary" and table["n"] < MIN_CLASS:
                continue
            if table["n"] < MIN_CLASS:
                findings.append(f"{arm}/{name} insufficient coverage")
                continue
            for key in ("mean_odds", "p95_odds"):
                if table[key] > GATES[key]:
                    findings.append(f"{arm}/{name} {key}")
            if table["direct_n"] >= MIN_CLASS and table["direct_mae"] > GATES["direct_mae"]:
                findings.append(f"{arm}/{name} direct score error")
            if table["route_overlap"] < GATES["route_overlap"]:
                findings.append(f"{arm}/{name} route overlap")
            if (
                name == "all"
                and table["route_overlap"] - max(table["previous"], table["following"]) < GATES["alignment_margin"]
            ):
                findings.append(f"{arm}/{name} route alignment")
    for name in ("all", "train", "eval", "unit_temperature"):
        ds, plain = (by_arm[arm][name] for arm in ("tp1ds4", "tp1"))
        if ds["mean_odds"] - plain["mean_odds"] > GATES["extra_mean_odds"]:
            findings.append(f"{name} excess DS4 log-odds error")
        if plain["route_overlap"] - ds["route_overlap"] > GATES["extra_route_loss"]:
            findings.append(f"{name} excess DS4 routing error")
        if name == "all" and ds["direct_mae"] - plain["direct_mae"] > GATES["extra_direct_mae"]:
            findings.append("excess DS4 absolute logprob error")
    return findings


def regime(draw):
    return "unit_temperature" if draw.temperature == 1.0 else ("eval" if draw.min_tokens else "train")


def calibration_by_regime(seqs):
    """Retain the aggregate sampling screen even if the subsequent teacher pass fails."""
    result = {}
    for name in ("train", "eval", "unit_temperature"):
        selected = [d for d in plan() if regime(d) == name]
        result[name] = calibration([seqs[d.ordinal] for d in selected], selected)
    return result


def analyze(trajectories, gaps, events):
    draws = plan()
    tables = {}
    distributions = {}
    for arm, seqs in trajectories.items():
        groups = {}
        distributions[arm] = calibration_by_regime(seqs)
        for d, seq, rows in zip(draws, seqs, gaps[arm], strict=True):
            classes = annotate(events[d.ordinal], len(seq.tokens)) if arm == "tp1ds4" else [[] for _ in seq.tokens]
            for i, (point, tags) in enumerate(zip(rows, classes, strict=True)):
                # The first draw is an ordinary prefill, and eval min_tokens masks stops on it.
                for name in ["all", regime(d), *tags] if i else ["prefill"]:
                    groups.setdefault(name, []).append(point)
        tables[arm] = {k: summary(v) for k, v in groups.items()}
    findings = assess(tables, distributions)
    for key in (
        "accepted_1",
        "accepted_2",
        "accepted_3",
        "accepted_4",
        "rejected_after_0",
        "rejected_after_1",
        "rejected_after_2",
        "rejected_after_3",
        "bonus",
        "after_rejection",
        "after_bonus",
    ):
        if key not in tables["tp1ds4"]:
            findings.append(f"missing DS4 class {key}")
    return dict(tables=tables, calibration=distributions, gates=GATES, findings=findings)
