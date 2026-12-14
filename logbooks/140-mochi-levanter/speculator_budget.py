# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Price two-token DSpark acceptance against plain TP1 capacity at 50% projected update duty."""

import argparse
import json
import math
from pathlib import Path

from .capacity_report import SYNC, TRAINED, UPDATE, examine
from .length_budget import PANEL

NEED = TRAINED / (12 * (2 * UPDATE - SYNC))


def solve(a, b, needed):
    """Return the minimum equal additive lift in both conditional acceptance rates."""
    if needed > 3:
        return None
    if 1 + a * (1 + b) >= needed:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        delta = (lo + hi) / 2
        if 1 + min(1, a + delta) * (1 + min(1, b + delta)) < needed:
            lo = delta
        else:
            hi = delta
    return hi


def fixed(directory, width):
    """Reconcile request-level round counts with the fixed panel and wall clock."""
    arm = f"tp1ds{width}" if width else "tp1"
    run = "02" if width else "01"
    receipt = json.loads((directory / f"{arm}-{run}.json").read_bytes())
    summary = receipt["summary"]
    if receipt["arm"] != arm or receipt["panel"] != PANEL or summary["output_tokens"] != 684_645:
        raise ValueError(f"Wrong arm or panel for {arm}")
    elapsed = summary["makespan"]
    if not (
        len(receipt["times"]) == 128
        and all(0 < t < math.inf for t in receipt["times"])
        and math.isclose(elapsed, max(receipt["times"]))
        and math.isclose(summary["tokens_per_second"], 684_645 / elapsed)
    ):
        raise ValueError(f"Invalid elapsed times for {arm}")
    if not width:
        return dict(rate=summary["tokens_per_second"])
    counters = receipt["counters"]
    rounds = counters["vllm:spec_decode_num_drafts_total"]
    accepted = summary["accepted_counts"]
    if not (
        summary["proposals"] == len(accepted) == width
        and summary["gpus"] == 16
        and 0 < accepted[0] <= rounds
        and all(x == int(x) and x >= 0 for x in [rounds, *accepted])
        and sorted(accepted, reverse=True) == accepted
        and width * rounds == counters["vllm:spec_decode_num_draft_tokens_total"]
        and sum(accepted) == counters["vllm:spec_decode_num_accepted_tokens_total"]
    ):
        raise ValueError(f"Inconsistent proposal or acceptance counts for {arm}")
    tail = summary["output_tokens"] - rounds - sum(accepted)
    if abs(tail) > 128:
        raise ValueError(f"More than one boundary token per request on average for {arm}")
    return dict(
        rate=summary["tokens_per_second"],
        round_rate=rounds / elapsed,
        mean=1 + sum(accepted) / rounds,
        rounds=rounds,
        accepted=accepted,
        residual=tail,
    )


def sensitivity(directory):
    plain = fixed(directory, 0)
    ds2 = fixed(directory, 2)
    first, second = ds2["accepted"]
    a, b = first / ds2["rounds"], second / first
    tokens = 1 + a * (1 + b)
    ratio = plain["rate"] / ds2["round_rate"]
    windows = {}
    for clients, suffix in ((85, "02"), (128, "01"), (192, "04")):
        receipt = json.loads((directory / f"capacity-tp1-{suffix}.json").read_bytes())
        data = examine(receipt)
        if receipt["arm"] != "tp1" or data["clients"] != clients:
            raise ValueError(f"Expected plain TP1 at {clients} clients")
        windows[clients] = data["rate"]
    scenarios = []
    for useful in (1.0, 0.9, 0.8):
        for clients, rate in windows.items():
            speedup = NEED / (rate * useful)
            alternatives = []
            for cost in (1.20, ratio, 1.50):
                target = cost * speedup
                delta = solve(a, b, target)
                alternatives.append(
                    dict(cost=cost, required_yield=target, lift_pp=None if delta is None else 100 * delta)
                )
            scenarios.append(
                dict(
                    clients=clients,
                    useful=useful,
                    required_output=NEED / useful,
                    required_rounds=NEED / (useful * tokens),
                    required_speedup=speedup,
                    allowed_cost=tokens / speedup,
                    alternatives=alternatives,
                )
            )
    wider = {}
    for width in (4, 8):
        trial = fixed(directory, width)
        wider[width] = dict(
            observed_yield=trial["mean"], tie_yield_at_observed_round_rate=ds2["rate"] / trial["round_rate"]
        )
    return dict(ds2=ds2, conditional=[a, b], fixed_cost=ratio, scenarios=scenarios, wider=wider)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(sensitivity(parser.parse_args().directory), indent=2, allow_nan=False))
