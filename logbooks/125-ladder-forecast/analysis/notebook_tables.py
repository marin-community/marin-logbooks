# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Collect the per-recipe numbers the #125 notebook cites into one small JSON file.

Inputs are the outputs of the refit scripts under ``scratch_lf125_analysis/``:
``debug_ex_all.py`` (Snowflake same-count pilots), ``pilot_rows/debug_sb.py`` (Snowflake exact-row pilots),
``pilot_rows/gen_identity.py`` (identity-data rows each Snowball pilot drew), ``v3_fit.py`` (Mochiko short pilots),
``pilot_rows/debug_sb.py`` in its ``xu`` mode (identical-update pilots, tabulated per recipe),
``pilot_rows/mk262_fit.py`` (Mochiko exact-row pilots), ``pilot_rows/heldout_overlap.py`` and
``pilot_rows/heldout_repeats.py`` (held-out text that repeats training rows), and ``pilot_rows/decision_metrics.py``
and ``pilot_rows/set_decomposition.py`` (the verdict's screening metrics and per-set decomposition).
The output holds one record per recipe for each design, plus the summary statistics the notebook quotes, so the
figures can be redrawn without the score files.
"""

import argparse
import json
from pathlib import Path

RECIPES = {
    "S1": ("Muon-H banks (control)", "20%"),
    "S2": ("Muon-H banks", "5%"),
    "S3": ("Muon-H banks", "10%"),
    "S4": ("Muon-H banks", "40%"),
    "S5": ("Muon-H banks", "60%"),
    "S9": ("Adam banks", "20%"),
    "S10": ("Adam banks", "10%"),
    "S11": ("Adam banks", "0%"),
    "S14": ("Adam banks at 0.3x", "20%"),
    "S15": ("Adam banks at 3x", "20%"),
    "S16": ("Adam banks at 10x", "20%"),
    "S17": ("Muon-H banks at 10x", "20%"),
    "S18": ("Muon-H banks at 100x", "20%"),
    "S19": ("Muon-H banks at 300x", "20%"),
    "S20": ("Muon-H on all weights at 3x", "20%"),
    "S21": ("Muon-H on all weights at 10x", "20%"),
    "S22": ("Muon-H on all weights at 30x", "20%"),
    "S23": ("Muon-H on all weights at 100x", "20%"),
    "S24": ("Adam on all weights", "20%"),
    "S25": ("RMSProp-style banks", "20%"),
    "S27": ("Muon-H banks, BF16 weights", "20%"),
}

# Three colour families for the figures: the banks under Muon-H, the banks under Adam, and every other optimizer
# change (Muon-H on all weights at a multiplier, Adam on all weights, RMSProp-style banks). The shape carries whether
# the recipe changes a learning-rate multiplier.
FAMILY = {
    "Muon-H banks, 1x": "Muon-H banks",
    "Muon-H banks at 10x-300x": "Muon-H banks",
    "Adam banks": "Adam banks",
    "Adam banks at 0.3x-10x": "Adam banks",
    "Muon-H all weights, 3x-100x": "Other optimizer change",
    "Other": "Other optimizer change",
}
BASE_RATE_GROUPS = {"Muon-H banks, 1x", "Adam banks"}

MOCHI_RECIPES = {
    "M1": ("Full 10.05 SFT at the Mochi rule", "Larger share of the SFT budget"),
    "M2": ("Adam banks, 20% replay", "Adam banks"),
    "M3": ("Adam banks, 10% replay", "Adam banks"),
    "M4": ("Adam banks, 5% replay", "Adam banks"),
    "M5": ("Muon-H banks at 1x (control)", "Muon-H banks"),
    "M6": ("Muon-H banks at 10x", "Muon-H banks"),
    "M7": ("Muon-H banks at 100x", "Muon-H banks"),
    "M8": ("Adam banks plus long-context rows", "Adam banks"),
    "M9": ("12-08 cleaned mix, Muon-H banks at 10x", "Larger share of the SFT budget"),
}
# Short-pilot forecast and Mochi measured loss ratio without identity-data, for the six recipes with per-set Mochi
# scores. Printed by scratch_lf125_analysis/debug_identity_mochi.py.
MOCHI_WITHOUT_IDENTITY = {
    "M2": (0.796, 0.667),
    "M3": (0.793, 0.658),
    "M4": (0.790, 0.654),
    "M5": (0.876, 0.749),
    "M7": (0.772, 0.660),
    "M8": (0.797, 0.666),
}


def rounded(value: float | None) -> float | None:
    return None if value is None else round(value, 4)


def same_count_rows(fit: dict) -> list[dict]:
    rows = []
    for recipe, record in fit["R"].items():
        name, replay = RECIPES[recipe]
        rows.append(
            {
                "recipe": recipe,
                "name": name,
                "replay_share": replay,
                "group": record["group"],
                "family": "Muon-H banks" if recipe == "S27" else FAMILY[record["group"]],
                "base_rate": record["group"] in BASE_RATE_GROUPS and recipe != "S27",
                "set_aside": recipe in fit_flags(fit),
                "rung_ratio_all_sets": [rounded(v) for v in record["sft"]],
                "forecast_all_sets": rounded(record["fc_sft"]),
                "measured_all_sets": rounded(record["meas_sft"]),
                "forecast_without_identity": rounded(record["fc_macro"]),
                "measured_without_identity": rounded(record.get("meas_macro")),
                "short_pilot_all_sets": rounded(record.get("short3_sft")),
                "short_pilot_without_identity": rounded(record.get("short3_macro")),
                "short_pilot_corrected_rate_all_sets": rounded(record.get("short4_sft")),
            }
        )
    return rows


def fit_flags(fit: dict) -> set[str]:
    return {recipe for recipe, record in fit["R"].items() if max(record["sft"]) > 1.0}


def exact_row_rows(fit: dict) -> list[dict]:
    rows = []
    for key, record in fit["SB"].items():
        recipe, seed = key.split(":")
        measured = fit["meas"][key]
        recipe_record = fit["R"][recipe]
        rows.append(
            {
                "recipe": recipe,
                "pilot_seed": int(seed),
                "name": RECIPES[recipe][0],
                "group": recipe_record["group"],
                "family": "Muon-H banks" if recipe == "S27" else FAMILY[recipe_record["group"]],
                "rungs_scored": record["n"],
                "set_aside": bool(record["flag"]),
                "rung_ratio_all_sets": [rounded(v) for v in record["sft"]],
                "rung_ratio_identity": [rounded(v) for v in record["ident"]],
                "forecast_all_sets": rounded(record["fc_sft"]),
                "measured_all_sets": rounded(measured["sft"]),
                "forecast_without_identity": rounded(record["fc_macro"]),
                "measured_without_identity": rounded(measured.get("macro")),
                "forecast_identity": rounded(record["fc_ident"]),
                "measured_identity": rounded(measured.get("ident")),
                "same_count_forecast_all_sets": rounded(recipe_record.get("ex_sft")),
                "same_count_forecast_identity": rounded(recipe_record.get("ex_ident")),
            }
        )
    return rows


def exact_row_recipes(fit: dict) -> list[dict]:
    """Recipe-level exact-row forecasts: S1 and S9 average their two pilot seeds."""
    rows = []
    for recipe, record in fit["R"].items():
        rows.append(
            {
                "recipe": recipe,
                "name": RECIPES[recipe][0],
                "group": record["group"],
                "family": "Muon-H banks" if recipe == "S27" else FAMILY[record["group"]],
                "base_rate": record["group"] in BASE_RATE_GROUPS and recipe != "S27",
                "set_aside": bool(record["flag"]),
                "forecast_all_sets": rounded(record["fc_sft"]),
                "measured_all_sets": rounded(record["meas_sft"]),
                "forecast_without_identity": rounded(record["fc_macro"]),
                "measured_without_identity": rounded(record.get("meas_macro")),
                "forecast_identity": rounded(record["fc_ident"]),
                "measured_identity": rounded(record.get("meas_ident")),
                "same_count_forecast_all_sets": rounded(record.get("ex_sft")),
                "same_count_forecast_without_identity": rounded(record.get("ex_macro")),
                "same_count_forecast_identity": rounded(record.get("ex_ident")),
            }
        )
    return rows


def rank_correlation(xs: list[float], ys: list[float]) -> float:
    def ranks(values: list[float]) -> list[float]:
        order = sorted(range(len(values)), key=lambda i: values[i])
        out = [0.0] * len(values)
        for rank, index in enumerate(order):
            out[index] = float(rank)
        return out

    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    return cov / (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5


def forecast_stats(rows: list[dict], forecast_key: str, measured_key: str, leave_out: set[str]) -> dict:
    """Mean error, mean absolute error, rank correlation and the guess-the-average baseline over ``rows``."""
    kept = [
        r for r in rows if r["recipe"] not in leave_out and r[forecast_key] is not None and r[measured_key] is not None
    ]
    forecast = [r[forecast_key] for r in kept]
    measured = [r[measured_key] for r in kept]
    errors = [f - m for f, m in zip(forecast, measured, strict=True)]
    guess = [abs(m - (sum(measured) - m) / (len(measured) - 1)) for m in measured]
    return {
        "n": len(kept),
        "bias": rounded(sum(errors) / len(errors)),
        "mae": rounded(sum(abs(e) for e in errors) / len(errors)),
        "rho": rounded(rank_correlation(forecast, measured)),
        "null": rounded(sum(guess) / len(guess)),
    }


def exact_row_summaries(rows: list[dict]) -> dict:
    """Exact-row and same-count statistics on the same recipes, with S27 set aside and with S23 set aside too."""
    out = {}
    for label, leave_out in (("s27_aside", {"S27"}), ("s23_s27_aside", {"S23", "S27"})):
        out[label] = {
            "exact_row_all_sets": forecast_stats(rows, "forecast_all_sets", "measured_all_sets", leave_out),
            "same_count_all_sets": forecast_stats(rows, "same_count_forecast_all_sets", "measured_all_sets", leave_out),
            "exact_row_without_identity": forecast_stats(
                rows, "forecast_without_identity", "measured_without_identity", leave_out
            ),
            "same_count_without_identity": forecast_stats(
                rows, "same_count_forecast_without_identity", "measured_without_identity", leave_out
            ),
            "exact_row_identity": forecast_stats(rows, "forecast_identity", "measured_identity", leave_out),
            "same_count_identity": forecast_stats(rows, "same_count_forecast_identity", "measured_identity", leave_out),
        }
    return out


def identical_update_rows(rows: list[dict]) -> list[dict]:
    """Forecast errors for the recipes run with Snowball's own 32-row update, beside the 4-row exact-row design."""
    out = []
    for row in rows:
        recipe, seed = row["key"].split(":")
        out.append(
            {
                "recipe": recipe,
                "pilot_seed": int(seed),
                "name": RECIPES[recipe][0],
                "replay_share": RECIPES[recipe][1],
                "rungs_scored": row["n"],
                "set_aside": bool(row["flag"]),
                "rung_ratio_all_sets": [rounded(v) for v in row["rungs"]],
                "error_all_sets_4_row_updates": rounded(row["sb_all"]),
                "error_all_sets_32_row_update": rounded(row["xu_all"]),
                "error_without_identity_4_row_updates": rounded(row["sb_mac"]),
                "error_without_identity_32_row_update": rounded(row["xu_mac"]),
                "error_identity_4_row_updates": rounded(row["sb_id"]),
                "error_identity_32_row_update": rounded(row["xu_id"]),
            }
        )
    return out


def mochi_rows(fit: dict) -> list[dict]:
    rows = []
    for record in fit["mochiko"]:
        name, family = MOCHI_RECIPES[record["recipe"]]
        forecast, measured = MOCHI_WITHOUT_IDENTITY.get(record["recipe"], (None, None))
        rows.append(
            {
                "recipe": record["recipe"],
                "name": name,
                "family": family,
                "seeds_per_rung": record["seeds"],
                "rung_ratio_all_sets": {width: rounded(v) for width, v in record["rungs"].items()},
                "forecast_all_sets": rounded(record["ratio"]),
                "forecast_seed_sd": rounded(record["ratio_sd"]),
                "measured_all_sets": rounded(record["measured"]),
                "forecast_without_identity": forecast,
                "measured_without_identity": measured,
            }
        )
    return rows


# Short-pilot forecasts for the two recipes with exact-row pilots: (all SFT sets, without identity-data).
MOCHI_SHORT_PILOT_FORECAST = {"m5": (0.742, 0.876), "m2": (0.618, 0.796)}
MOCHI_EXACT_ROW_NAMES = {"m5": "Muon-H banks", "m2": "Adam banks"}
# Absolute error of guessing the average of the other recipes: (all SFT sets, over the other eight recipes;
# without identity-data, over the other five pilots with per-set scores).
MOCHI_GUESS_ERROR = {"m5": (0.067, 0.088), "m2": (0.008, 0.010)}
MOCHI_FIT_KEYS = (
    "forecast",
    "measured",
    "error",
    "forecast_three_narrowest",
    "forecast_three_widest",
    "in_ladder_forecast",
    "in_ladder_error",
)


def mochi_fit_record(record: dict) -> dict:
    out = {key: rounded(record[key]) for key in MOCHI_FIT_KEYS}
    out["rung_ratios"] = [rounded(v) for v in record["rung_ratios"]]
    return out


def mochi_exact_row(fit: dict) -> dict:
    recipes = []
    for recipe, record in fit["recipes"].items():
        short_all, short_without = MOCHI_SHORT_PILOT_FORECAST[recipe]
        guess_all, guess_without = MOCHI_GUESS_ERROR[recipe]
        per_set = []
        for row in record["per_set"]:
            entry = mochi_fit_record(row)
            entry["set"] = row["set"]
            entry["share_of_all_sets_start"] = rounded(row["share_of_all_sets_start"])
            entry["moves_all_sets_forecast"] = rounded(row["moves_all_sets_forecast"])
            per_set.append(entry)
        recipes.append(
            {
                "recipe": recipe.upper(),
                "name": MOCHI_EXACT_ROW_NAMES[recipe],
                "all_sets": mochi_fit_record(record["all_sets"]),
                "without_identity": mochi_fit_record(record["without_identity"]),
                "identity": mochi_fit_record(record["identity"]),
                "short_pilot_forecast_all_sets": short_all,
                "short_pilot_forecast_without_identity": short_without,
                "guess_error_all_sets": guess_all,
                "guess_error_without_identity": guess_without,
                "per_set": per_set,
                "per_set_mean_abs_error": rounded(record["per_set_mean_abs_error"]),
                "per_set_within_0_05": record["per_set_within_0_05"],
                "per_set_errors_weighted_sum": rounded(record["per_set_errors_weighted_sum"]),
            }
        )
    return {
        "widths": fit["widths"],
        "target_width": fit["target_width"],
        "rung_start": {w: {k: rounded(v) for k, v in start.items()} for w, start in fit["rung_start"].items()},
        "mochi_start": {k: rounded(v) for k, v in fit["mochi_start"].items()},
        "mochi_pilot_set_ratios": {
            pilot.upper(): {name: rounded(v) for name, v in ratios.items()}
            for pilot, ratios in fit["mochi_pilot_set_ratios"].items()
        },
        "recipes": recipes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--same-count", type=Path, required=True, help="debug_ex_all.json")
    parser.add_argument("--same-count-summary", type=Path, required=True, help="debug_ex_summary.json")
    parser.add_argument("--exact-row", type=Path, required=True, help="debug_sb.json")
    parser.add_argument("--identity-draws", type=Path, required=True, help="identity_draws.json")
    parser.add_argument("--mochi-short-pilots", type=Path, required=True, help="v3_fit.json")
    parser.add_argument("--identical-update", type=Path, required=True, help="xu_rows.json")
    parser.add_argument("--mochi-exact-row", type=Path, required=True, help="output of mk262_fit.py")
    parser.add_argument("--heldout-overlap", type=Path, required=True, help="heldout_overlap.json")
    parser.add_argument("--verdict", type=Path, required=True, help="decision metrics and per-set decomposition")
    parser.add_argument("--exact-row-runs-scored", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    same_count = json.loads(args.same_count.read_text())
    summary = json.loads(args.same_count_summary.read_text())
    exact_row = json.loads(args.exact_row.read_text())
    draws = json.loads(args.identity_draws.read_text())
    mochi = json.loads(args.mochi_short_pilots.read_text())
    identical_update = json.loads(args.identical_update.read_text())

    keep = ("n", "bias", "mae", "rho", "null")
    tables = {
        "same_count": {
            "recipes": same_count_rows(same_count),
            "summary": {
                name: {k: rounded(summary[name][k]) for k in keep if k in summary[name]}
                for name in ("all19", "mac18", "short3_19", "short3_mac18", "inl_sft", "inl_mac", "comp")
            },
        },
        "exact_row": {
            "runs_scored": args.exact_row_runs_scored,
            "runs_planned": 69,
            "recipe_seeds": exact_row_rows(exact_row),
            "recipes": exact_row_recipes(exact_row),
            "summary_by_set_aside": exact_row_summaries(exact_row_recipes(exact_row)),
            "summary": {
                name: {k: rounded(v) for k, v in exact_row["S"][name].items() if k in ("n", "bias", "mae", "rho")}
                for name in ("sb_sft", "ex_sft", "sb_macro", "ex_macro", "sb_ident", "ex_ident", "inl_sft")
            },
        },
        "identical_update": identical_update_rows(identical_update),
        "mochi_short_pilots": mochi_rows(mochi),
        "mochi_exact_row": mochi_exact_row(json.loads(args.mochi_exact_row.read_text())),
        "mochi_heldout_overlap": json.loads(args.heldout_overlap.read_text()),
        "verdict": json.loads(args.verdict.read_text()),
        "snowball_identity_rows": [
            {
                "recipe": d["rid"],
                "pilot_seed": d["seed"],
                "group": d["group"],
                "identity_rows_drawn": d["n"],
                "at_updates": d["updates"],
                "identity_loss_ratio": rounded(d["ident"]),
            }
            for d in draws
        ],
        # All-sets forecasts for the four recipes that got the same-count pilot first.
        "row_count_ablation": [
            {
                "recipe": "S1",
                "name": "Muon-H control",
                "short": 0.954,
                "short_corrected": 0.815,
                "same_count": 0.730,
                "measured": 0.694,
            },
            {
                "recipe": "S9",
                "name": "Adam banks",
                "short": 0.698,
                "short_corrected": 0.713,
                "same_count": 0.626,
                "measured": 0.535,
            },
            {
                "recipe": "S18",
                "name": "Muon-H banks at 100x",
                "short": 0.681,
                "short_corrected": 0.725,
                "same_count": 0.531,
                "measured": 0.534,
            },
            {
                "recipe": "S22",
                "name": "Muon-H on all weights at 30x",
                "short": 0.672,
                "short_corrected": 0.717,
                "same_count": 0.525,
                "measured": 0.545,
            },
        ],
    }
    args.out.write_text(json.dumps(tables, indent=1) + "\n")


if __name__ == "__main__":
    main()
