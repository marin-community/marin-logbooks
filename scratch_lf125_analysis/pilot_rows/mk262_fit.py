# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Mochiko exact-row pilots at 262,144 tokens: forecast Mochi's loss ratio from the four rungs (marin-logbooks#125).

Reads the per-run, per-set held-out losses printed by ``scratch_lf125_dump.py`` (family ``mochiko262``) and Mochi's
own per-set held-out losses for its base checkpoint and pilots (``mochi_targets.json``). For each recipe it fits a
power law of the loss ratio in hidden width over the rungs and reads it at Mochi's width: for all SFT sets, for the
nine source sets other than identity-data, for identity-data, and for each held-out set on its own. It refits on
rung subsets, forecasts the widest rung from the rungs below it, and weights each set's error by the set's share of
Mochi's starting loss.

Usage: mk262_fit.py <dump.jsonl> <mochi_targets.json> <out.json>
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

TARGET_WIDTH = 6144
IDENTITY = "sft/source/identity-data"
SET_NAME = {
    "sft/pooled": "pooled small sources",
    "sft/source/agenttrove": "agenttrove",
    IDENTITY: "identity-data",
    "sft/source/nemotron_sft_v3/agentic_v2/interactive_agent": "interactive agent",
    "sft/source/nemotron_sft_v3/competitive_programming_v2/competitive_coding_python": "competitive coding",
    "sft/source/nemotron_sft_v3/finance_v1/train": "finance",
    "sft/source/nemotron_sft_v3/math_proofs_v1/lean": "Lean proofs",
    "sft/source/nemotron_sft_v3/math_v3/train": "math",
    "sft/source/nemotron_sft_v3/multilingual_v1/code_zh": "code (zh)",
    "sft/source/nemotron_sft_v3/multilingual_v1/stem_ja": "STEM (ja)",
    "sft/source/nemotron_sft_v3/science_v2/vendor": "science",
}
SETS = list(SET_NAME)
SOURCES = [name for name in SETS if name.startswith("sft/source/") and name != IDENTITY]
RECIPES = ("m5", "m2")
SCORED_PILOTS = ("m2", "m3", "m4", "m5", "m7", "m8")


def power_law_read(widths: list[int], ratios: list[float], target: int) -> float:
    slope, intercept = np.polyfit(np.log(widths), np.log(ratios), 1)
    return math.exp(intercept + slope * math.log(target))


def fit_record(widths: list[int], ratios: list[float], measured: float) -> dict:
    forecast = power_law_read(widths, ratios, TARGET_WIDTH)
    in_ladder = power_law_read(widths[:-1], ratios[:-1], widths[-1])
    return {
        "rung_ratios": ratios,
        "forecast": forecast,
        "measured": measured,
        "error": forecast - measured,
        "forecast_three_narrowest": power_law_read(widths[:3], ratios[:3], TARGET_WIDTH),
        "forecast_three_widest": power_law_read(widths[1:], ratios[1:], TARGET_WIDTH),
        "in_ladder_forecast": in_ladder,
        "in_ladder_error": in_ladder - ratios[-1],
    }


def mean_loss(sets: dict, names: list[str]) -> float:
    return float(np.mean([sets[name] for name in names]))


def main() -> None:
    dump_path, targets_path, out_path = sys.argv[1:4]
    rows = [json.loads(line[4:]) for line in Path(dump_path).read_text().splitlines() if line.startswith("ROW ")]
    rows = [row for row in rows if row["family"] == "mochiko262"]
    base = {row["width"]: {k: v["loss"] for k, v in row["sets"].items()} for row in rows if row["kind"] == "base"}
    runs = {
        (row["recipe"], row["width"]): {k: v["loss"] for k, v in row["sets"].items()}
        for row in rows
        if row["kind"] == "run"
    }
    tokens = next({k: v["tokens"] for k, v in row["sets"].items()} for row in rows if row["kind"] == "base")
    mochi = json.loads(Path(targets_path).read_text())["losses"]
    widths = sorted(base)
    assert set(SETS) <= set(base[widths[0]]) and len(SOURCES) == 9, (len(SETS), len(SOURCES))

    total_tokens = sum(tokens[name] for name in SETS)
    mochi_start = sum(tokens[name] * mochi["base"][name] for name in SETS) / total_tokens
    share_all = {name: tokens[name] * mochi["base"][name] / (total_tokens * mochi_start) for name in SETS}
    share_sources = {name: mochi["base"][name] / sum(mochi["base"][s] for s in SOURCES) for name in SOURCES}

    out = {
        "widths": widths,
        "target_width": TARGET_WIDTH,
        "rung_start": {
            str(w): {
                "all_sets": base[w]["sft"],
                "identity": base[w][IDENTITY],
                "sources": mean_loss(base[w], SOURCES),
                "identity_share_of_all_sets": tokens[IDENTITY] * base[w][IDENTITY] / (total_tokens * base[w]["sft"]),
            }
            for w in widths
        },
        "mochi_start": {
            "all_sets": mochi["base"]["sft"],
            "identity": mochi["base"][IDENTITY],
            "sources": mean_loss(mochi["base"], SOURCES),
            "all_sets_from_per_set": mochi_start,
        },
        "share_of_all_sets_start": {SET_NAME[name]: share_all[name] for name in SETS},
        "mochi_pilot_set_ratios": {
            pilot: {SET_NAME[name]: mochi[pilot][name] / mochi["base"][name] for name in SETS} for pilot in SCORED_PILOTS
        },
        "recipes": {},
    }
    for recipe in RECIPES:
        after = {w: runs[(recipe, w)] for w in widths}
        pilot = mochi[recipe]
        per_set = []
        for name in SETS:
            record = fit_record(
                widths, [after[w][name] / base[w][name] for w in widths], pilot[name] / mochi["base"][name]
            )
            record["set"] = SET_NAME[name]
            record["share_of_all_sets_start"] = share_all[name]
            record["moves_all_sets_forecast"] = share_all[name] * record["error"]
            if name in share_sources:
                record["share_of_sources_start"] = share_sources[name]
                record["moves_sources_forecast"] = share_sources[name] * record["error"]
            per_set.append(record)
        errors = [abs(record["error"]) for record in per_set]
        out["recipes"][recipe] = {
            "all_sets": fit_record(
                widths, [after[w]["sft"] / base[w]["sft"] for w in widths], pilot["sft"] / mochi["base"]["sft"]
            ),
            "without_identity": fit_record(
                widths,
                [mean_loss(after[w], SOURCES) / mean_loss(base[w], SOURCES) for w in widths],
                mean_loss(pilot, SOURCES) / mean_loss(mochi["base"], SOURCES),
            ),
            "identity": fit_record(
                widths,
                [after[w][IDENTITY] / base[w][IDENTITY] for w in widths],
                pilot[IDENTITY] / mochi["base"][IDENTITY],
            ),
            "per_set": per_set,
            "per_set_mean_abs_error": float(np.mean(errors)),
            "per_set_median_abs_error": float(np.median(errors)),
            "per_set_within_0_05": sum(e <= 0.05 for e in errors),
            "per_set_errors_weighted_sum": sum(record["moves_all_sets_forecast"] for record in per_set),
        }
    Path(out_path).write_text(json.dumps(out, indent=1) + "\n")

    for recipe in RECIPES:
        record = out["recipes"][recipe]
        print(recipe.upper())
        for key in ("all_sets", "without_identity", "identity"):
            r = record[key]
            print(
                f"  {key:17s} rungs {[round(v, 3) for v in r['rung_ratios']]} -> {r['forecast']:.3f}"
                f" | Mochi {r['measured']:.3f} | error {r['error']:+.3f}"
                f" | three narrowest {r['forecast_three_narrowest']:.3f}, three widest {r['forecast_three_widest']:.3f}"
                f" | in-ladder d{widths[-1]} {r['in_ladder_error']:+.3f}"
            )
        for r in sorted(record["per_set"], key=lambda r: r["moves_all_sets_forecast"]):
            print(
                f"  {r['set']:21s} forecast {r['forecast']:.3f} | Mochi {r['measured']:.3f} | error {r['error']:+.3f}"
                f" | share {r['share_of_all_sets_start']:.3f} -> moves all sets {r['moves_all_sets_forecast']:+.4f}"
                f" | in-ladder {r['in_ladder_error']:+.3f}"
            )
        print(
            f"  per set: mean abs. error {record['per_set_mean_abs_error']:.3f},"
            f" within 0.05 on {record['per_set_within_0_05']} of {len(SETS)},"
            f" weighted sum {record['per_set_errors_weighted_sum']:+.3f}"
        )


if __name__ == "__main__":
    main()
