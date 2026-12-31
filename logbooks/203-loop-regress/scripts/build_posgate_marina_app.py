#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Build the public static Marina Stage Ladder report for posgate128 (USER-1250-seal / COORD-0745).

Structure:
  4-stage single-change ladder:
    Stage 1: SFT1 (step 400407) — BF16, original standard clock
    Stage 2: SFT2 (step 404731, unpatched) — training change only, same original BF16 standard protocol
    Stage 3: SFT2 (step 404731, unpatched) @ 7,200 s tool clock + MXFP8 — protocol package change only
    Stage 4: posgate128 @ 7,200 s tool clock + MXFP8 — inference-time loop fix (weight edit + runtime hook), no retraining
  Standalone sidecars (outside the ladder):
    Sidecar A: RL200 (BF16, standard clock)
    Sidecar B: Earlier static 6-head loop fix (Arm D, 7,200 s tool clock + MXFP8 + DSpark + sticky)

Reads local evidence JSONs:
  - logbooks/203-loop-regress/evidence/coord_1110_dec2026_ranking.json
  - logbooks/203-loop-regress/evidence/ladder_steps_paired_02a.json
  - logbooks/203-loop-regress/evidence/posgate128_pass36.json (passed via --posgate-json)

Generates:
  - <out_dir>/applet.toml
  - <out_dir>/dist/main_figure.png      (Ladder step chart: 23-fam / chat-17 / agent-6 + RL200 sidecar)
  - <out_dir>/dist/delta_heatmap.png    (23 x 3 paired-delta heatmap with sig borders, protocol hatching, provisional borders)
  - <out_dir>/dist/index.html

Enforces zero PII (emails, usernames, account names, job IDs) and zero inline <script>.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import re
from pathlib import Path
from urllib.parse import quote

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

EVALS_ROOT_02A = "s3://marin-us-east-02a/marin/evals"
FILER_PREFIX = "https://filer.marina.oa.dev/#"

MODEL_SLUGS = {
    "sft1": "mochi-sft-step400407",
    "sft2_bf16": "mochi-sft2-step404731",
    "sft2_mxfp8": "mochi-sft2-step404731-mxfp8",
    "rl200": "mochi-sft-step400407-big-mochi-rl-step200",
    "armd": "mochi-sft2-step404731-loopfix-armd-mxfp8",
}

CHAT_17 = [
    "gpqa-diamond",
    "arc-agi-2",
    "simpleqa-verified",
    "facts-grounding-v2",
    "imo-answerbench",
    "imo-proofbench",
    "genomeqa",
    "physics-verified",
    "pdbthink",
    "frontierscience-olympiad",
    "frontierscience-research",
    "ifbench",
    "livecodebench",
    "mrcr",
    "longbench-v2",
    "multichallenge",
    "supergpqa-2500",
]

AGENT_6 = [
    "tb2",
    "ds-1000",
    "ot-tblite",
    "swebench-multilingual",
    "swebench-pro-hard",
    "swebench-science",
]

ALL_23 = CHAT_17 + AGENT_6

# Exact benchmark denominators for the 3 provisional posgate128 families (Pass 36)
PROVISIONAL_FAMILIES: dict[str, dict[str, int]] = {
    "tb2": {"scored": 242, "attempted": 264, "benchmark": 267},
    "ot-tblite": {"scored": 284, "attempted": 300, "benchmark": 300},
    "swebench-science": {"scored": 116, "attempted": 118, "benchmark": 118},
}

# CVD-validated palette (from Cold-Read visual design spec: validate_palette.py CVD ΔE 12.6)
PALETTE = {
    "all23": "#257de0",      # Blue (23-family mean)
    "chat17": "#f47230",     # Orange (chat-17 mean; direct-labeled)
    "agent6": "#00b894",     # Aqua (agent-6 mean; direct-labeled)
    "rl200": "#475569",      # Hollow gray sidecar marker
    "gain": "#047857",
    "loss": "#be123c",
}

PLAIN_MODEL_NAMES = {
    "mochi-sft-step400407": "Mochi SFT1 (step 400407, BF16 original)",
    "mochi-sft-step400407-big-mochi-rl-step200": "Mochi RL200 (step 200 on SFT1, BF16 original)",
    "mochi-sft-step400407-big-mochi-rl-step150": "Mochi RL150 (step 150 on SFT1, BF16 original)",
    "mochi-sft-step400407-big-mochi-rl-step105": "Mochi RL105 (step 105 on SFT1, BF16 original)",
    "mochi-sft2-step404731": "Mochi SFT2 (step 404731, BF16 original)",
    "mochi-sft2-step404731-mxfp8": "Mochi SFT2 unpatched (7,200 s tool clock + MXFP8)",
    "mochi-sft2-step404731-loopfix-armd-mxfp8": "Mochi SFT2 + earlier static 6-head loop fix (7,200 s + MXFP8)",
}

PII_FORBIDDEN_PATTERNS = [
    re.compile(r"\bbenfeuer\b", re.IGNORECASE),
    re.compile(r"\bpenfever\b", re.IGNORECASE),
    re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    re.compile(r"<script\b", re.IGNORECASE),
    re.compile(r"/Users/", re.IGNORECASE),
]


def filer_url(s3_uri: str) -> str:
    return FILER_PREFIX + quote(s3_uri, safe="")


def fmt_pct(val: float) -> str:
    return f"{val:.2f}%"


def fmt_delta(val: float, digits: int = 2) -> str:
    sign = "+" if val >= 0 else "\u2212"
    return f"{sign}{abs(val):.{digits}f} pp"


def fmt_p(p: float) -> str:
    if p < 1e-6:
        return "p < 1e-6"
    if p < 0.001:
        return f"p = {p:.1e}"
    return f"p = {p:.3f}"


def fmt_p_html(p: float) -> str:
    return html.escape(fmt_p(p))


def mcnemar_exact_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    log_half = math.log(0.5)
    log_n_fact = math.lgamma(n + 1)
    log_terms = [log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) + n * log_half for i in range(k + 1)]
    m = max(log_terms)
    tail = math.exp(m) * sum(math.exp(lt - m) for lt in log_terms)
    return min(1.0, 2.0 * tail)


def _unpack_step(d: dict) -> dict:
    pb = d["paired_boot"]
    fl = d["paired_flips"]
    sig = (pb["ci_lo"] > 0.0) or (pb["ci_hi"] < 0.0)
    return {
        "n_paired": int(d["n_paired"]),
        "base": float(pb["base"]) * 100.0,
        "edit": float(pb["edit"]) * 100.0,
        "delta": float(pb["delta"]) * 100.0,
        "ci_lo": float(pb["ci_lo"]) * 100.0,
        "ci_hi": float(pb["ci_hi"]) * 100.0,
        "wins": int(fl["wins"]),
        "losses": int(fl["losses"]),
        "p": float(fl["mcnemar_p"]),
        "sig": sig,
        "sig_dir": 1 if pb["ci_lo"] > 0.0 else (-1 if pb["ci_hi"] < 0.0 else 0),
    }


def load_data(coord_path: Path, ladder_path: Path, posgate_path: Path) -> dict:
    coord = json.loads(coord_path.read_text(encoding="utf-8"))
    ladder = json.loads(ladder_path.read_text(encoding="utf-8"))
    posgate = json.loads(posgate_path.read_text(encoding="utf-8"))

    by_slug = {r["model_slug"]: r for r in coord["leaderboard_ge15"]}
    sft1_r = by_slug[MODEL_SLUGS["sft1"]]
    sft2_b_r = by_slug[MODEL_SLUGS["sft2_bf16"]]
    sft2_m_r = by_slug[MODEL_SLUGS["sft2_mxfp8"]]
    rl200_r = by_slug[MODEL_SLUGS["rl200"]]
    armd_r = by_slug[MODEL_SLUGS["armd"]]

    rows = []
    for fam in ALL_23:
        ld = ladder["families"][fam]
        pd = posgate["families"][fam]
        is_agent = fam in AGENT_6
        prov = PROVISIONAL_FAMILIES.get(fam)

        pos_scored, pos_att = (int(x) for x in str(pd["edit_coverage"]).split("/"))
        pos_bench = prov["benchmark"] if prov else int(sft1_r["per_family_meta"][fam]["n_benchmark"])
        if fam == "mrcr":
            pos_bench = 1196  # standard December-policy subset size

        st1 = _unpack_step(ld["step1_sft1_to_sft2_bf16"])
        st2 = _unpack_step(ld["step2_sft2_bf16_to_mxfp8_7200"])
        st3 = _unpack_step(pd["vs_mxfp8_tool7200"])
        rl_vs_sft1 = _unpack_step(ld["sidecar_sft1_to_rl200"])
        rl_vs_sft2 = _unpack_step(ld["sidecar_sft2_bf16_to_rl200"])
        armd_vs_mxfp8 = _unpack_step(ld["mxfp8_7200_to_armd"])
        pos_vs_armd = _unpack_step(pd["vs_armd_mxfp8_tool7200"])

        # Extraction boundary errors & token deltas from Step 3 (vs unpatched MXFP8) and Arm D
        ext3 = pd["vs_mxfp8_tool7200"]["extraction_110"]
        tok3 = pd["vs_mxfp8_tool7200"]["tokens"]["delta_pct"]
        tok_armd = pd["vs_armd_mxfp8_tool7200"]["tokens"]["delta_pct"]

        s1_meta = sft1_r["per_family_meta"][fam]
        s2_meta = sft2_b_r["per_family_meta"][fam]
        s3_meta = sft2_m_r["per_family_meta"][fam]
        rl_meta = rl200_r["per_family_meta"][fam]
        ad_meta = armd_r["per_family_meta"][fam]

        rows.append(
            {
                "family": fam,
                "category": "agent" if is_agent else "chat",
                "provisional": prov is not None,
                "pos_scored": pos_scored,
                "pos_attempted": pos_att,
                "pos_benchmark": pos_bench,
                "sft1": float(sft1_r["per_family_pct"][fam]),
                "sft2_bf16": float(sft2_b_r["per_family_pct"][fam]),
                "sft2_mxfp8": float(sft2_m_r["per_family_pct"][fam]),
                "posgate": float(pd["edit_recorded_score"]) * 100.0,
                "rl200": float(rl200_r["per_family_pct"][fam]),
                "armd": float(armd_r["per_family_pct"][fam]),
                "cov": {
                    "sft1": f"{s1_meta['n_scored']}/{s1_meta['n_attempted']}",
                    "sft2_bf16": f"{s2_meta['n_scored']}/{s2_meta['n_attempted']}",
                    "sft2_mxfp8": f"{s3_meta['n_scored']}/{s3_meta['n_attempted']}",
                    "posgate": f"{pos_scored}/{pos_att}" if not prov else f"{pos_scored}/{pos_bench} ({pos_att} att.)",
                    "rl200": f"{rl_meta['n_scored']}/{rl_meta['n_attempted']}",
                    "armd": f"{ad_meta['n_scored']}/{ad_meta['n_attempted']}",
                },
                "status": {
                    "sft1": s1_meta["status"],
                    "sft2_bf16": s2_meta["status"],
                    "sft2_mxfp8": s3_meta["status"],
                    "posgate": "provisional" if prov else "sealed",
                    "rl200": rl_meta["status"],
                    "armd": ad_meta["status"],
                },
                "step1": st1,
                "step2": st2,
                "step3": st3,
                "rl_vs_sft1": rl_vs_sft1,
                "rl_vs_sft2": rl_vs_sft2,
                "armd_vs_mxfp8": armd_vs_mxfp8,
                "pos_vs_armd": pos_vs_armd,
                "tok_delta_step3": float(tok3),
                "tok_delta_armd": float(tok_armd),
                "merged_110": int(ext3["edit_merged_110"]),
                "empty_nonlen": int(ext3["edit_empty_nonlen"]),
                "uris": {
                    "sft1": f"{EVALS_ROOT_02A}/{s1_meta['run_id']}",
                    "sft2_bf16": f"{EVALS_ROOT_02A}/{s2_meta['run_id']}",
                    "sft2_mxfp8": f"{EVALS_ROOT_02A}/{s3_meta['run_id']}",
                    "posgate": str(pd["edit_run_dir"]),
                    "rl200": f"{EVALS_ROOT_02A}/{rl_meta['run_id']}",
                    "armd": f"{EVALS_ROOT_02A}/{ad_meta['run_id']}",
                },
            }
        )

    # Sort rows: chat-17 sorted by step3 delta desc, then agent-6 sorted by step3 delta desc
    chat_rows = sorted([r for r in rows if r["category"] == "chat"], key=lambda r: r["step3"]["delta"], reverse=True)
    agent_rows = sorted([r for r in rows if r["category"] == "agent"], key=lambda r: r["step3"]["delta"], reverse=True)
    ordered_rows = chat_rows + agent_rows

    def _agg(subset: list[dict]) -> dict:
        n = len(subset)

        def _agg_step(k: str) -> dict:
            wins = sum(r[k]["wins"] for r in subset)
            losses = sum(r[k]["losses"] for r in subset)
            return {
                "delta": sum(r[k]["delta"] for r in subset) / n,
                "wins": wins,
                "losses": losses,
                "n_paired": sum(r[k]["n_paired"] for r in subset),
                "p_pooled": mcnemar_exact_p(wins, losses),
                "fam_w": sum(1 for r in subset if r[k]["delta"] > 1e-6),
                "fam_t": sum(1 for r in subset if abs(r[k]["delta"]) <= 1e-6),
                "fam_l": sum(1 for r in subset if r[k]["delta"] < -1e-6),
                "sig_w": sum(1 for r in subset if r[k]["sig_dir"] > 0),
                "sig_l": sum(1 for r in subset if r[k]["sig_dir"] < 0),
            }

        return {
            "n_fams": n,
            "sft1": sum(r["sft1"] for r in subset) / n,
            "sft2_bf16": sum(r["sft2_bf16"] for r in subset) / n,
            "sft2_mxfp8": sum(r["sft2_mxfp8"] for r in subset) / n,
            "posgate": sum(r["posgate"] for r in subset) / n,
            "rl200": sum(r["rl200"] for r in subset) / n,
            "armd": sum(r["armd"] for r in subset) / n,
            "step1": _agg_step("step1"),
            "step2": _agg_step("step2"),
            "step3": _agg_step("step3"),
            "rl_vs_sft1": _agg_step("rl_vs_sft1"),
            "rl_vs_sft2": _agg_step("rl_vs_sft2"),
            "armd_vs_mxfp8": _agg_step("armd_vs_mxfp8"),
            "pos_vs_armd": _agg_step("pos_vs_armd"),
            "merged_110": sum(r["merged_110"] for r in subset),
            "empty_nonlen": sum(r["empty_nonlen"] for r in subset),
        }

    sealed20_rows = [r for r in ordered_rows if not r["provisional"]]
    prov3_rows = [r for r in ordered_rows if r["provisional"]]

    lb23 = sorted(coord["leaderboard_ge15"], key=lambda x: x["mean_23_pct"], reverse=True)
    lb17 = sorted(coord["leaderboard_ge15"], key=lambda x: x["mean_chat17_pct"], reverse=True)

    return {
        "rows": ordered_rows,
        "chat_rows": chat_rows,
        "agent_rows": agent_rows,
        "all23": _agg(ordered_rows),
        "sealed20": _agg(sealed20_rows),
        "prov3": _agg(prov3_rows),
        "chat17": _agg(chat_rows),
        "agent6": _agg(agent_rows),
        "lb23": lb23,
        "lb17": lb17,
        "posgate_json_name": posgate_path.name,
        "ladder_json_name": ladder_path.name,
    }


def render_ladder_chart(data: dict, out_png: Path) -> None:
    """Main Figure 1: 4-Stage Ladder Step Chart (23-fam, chat-17, agent-6) + RL200 standalone sidecar."""
    a23 = data["all23"]
    c17 = data["chat17"]
    g6 = data["agent6"]

    xs = np.array([0.0, 1.0, 2.0, 3.0])
    y23 = np.array([a23["sft1"], a23["sft2_bf16"], a23["sft2_mxfp8"], a23["posgate"]])
    y17 = np.array([c17["sft1"], c17["sft2_bf16"], c17["sft2_mxfp8"], c17["posgate"]])
    y6 = np.array([g6["sft1"], g6["sft2_bf16"], g6["sft2_mxfp8"], g6["posgate"]])

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
        }
    )

    fig, ax = plt.subplots(figsize=(13.2, 6.9), dpi=220)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    # Subtle shaded vertical bands separating single-change transitions
    ax.axvspan(1.0, 2.0, color="#fff7ed", alpha=0.55, zorder=0)
    ax.axvspan(2.0, 3.0, color="#eff6ff", alpha=0.45, zorder=0)

    # Horizontal gridlines every 5%
    for gy in range(25, 60, 5):
        ax.axhline(gy, color="#e2e8f0", linewidth=0.8, zorder=0)

    # Plot the three ladder lines (CVD-validated blue / orange / aqua)
    ax.plot(xs, y17, color=PALETTE["chat17"], linewidth=2.4, marker="s", markersize=7.5,
            markeredgecolor="#ffffff", markeredgewidth=1.0, zorder=4)
    ax.plot(xs, y6, color=PALETTE["agent6"], linewidth=2.4, marker="^", markersize=8.0,
            markeredgecolor="#ffffff", markeredgewidth=1.0, zorder=4)
    ax.plot(xs, y23, color=PALETTE["all23"], linewidth=3.1, marker="o", markersize=8.6,
            markeredgecolor="#ffffff", markeredgewidth=1.2, zorder=5)

    # Point value labels on each stage vertex (zero line crossings)
    # Stage 1: chat17=40.24, all23=37.35, agent6=29.16
    ax.text(0.0, y17[0] + 0.90, f"{y17[0]:.2f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#c2410c")
    ax.text(0.0, y23[0] - 1.25, f"{y23[0]:.2f}%", ha="center", va="top", fontsize=9.0, fontweight="bold", color="#1d4ed8")
    ax.text(0.0, y6[0] - 1.15, f"{y6[0]:.2f}%", ha="center", va="top", fontsize=8.8, fontweight="bold", color="#047857")

    # Stage 2: chat17=44.03, all23=42.44 (below-right so zero overlap with blue line!), agent6=37.94
    ax.text(0.96, y17[1] + 0.95, f"{y17[1]:.2f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#c2410c")
    ax.text(1.07, y23[1] - 0.95, f"{y23[1]:.2f}%", ha="left", va="top", fontsize=9.0, fontweight="bold", color="#1d4ed8")
    ax.text(0.96, y6[1] - 1.20, f"{y6[1]:.2f}%", ha="center", va="top", fontsize=8.8, fontweight="bold", color="#047857")

    # Stage 3: agent6=44.88, all23=44.46, chat17=44.31 (stagger above and below-right cleanly!)
    ax.annotate(
        f"agent-6: {y6[2]:.2f}%",
        xy=(2.0, y6[2] + 0.3),
        xytext=(2.0, 47.0),
        ha="center",
        va="bottom",
        fontsize=8.3,
        fontweight="bold",
        color="#047857",
        arrowprops=dict(arrowstyle="-", color="#00b894", lw=1.0),
        zorder=6,
    )
    ax.annotate(
        f"all 23: {y23[2]:.2f}%\nchat-17: {y17[2]:.2f}%",
        xy=(2.02, y17[2] - 0.25),
        xytext=(2.18, 41.8),
        ha="left",
        va="top",
        fontsize=8.1,
        fontweight="bold",
        color="#1e293b",
        linespacing=1.25,
        arrowprops=dict(arrowstyle="-", color="#64748b", lw=1.0),
        zorder=6,
    )

    # Stage 4: direct right-end labels staggered vertically with leader lines (ample right margin)
    end_labels = [
        (y17[3], 53.0, f"chat-17 (17/17 sealed): {y17[3]:.2f}%", PALETTE["chat17"], "#c2410c"),
        (y23[3], 50.65, f"23-Family Mean*: {y23[3]:.2f}%", PALETTE["all23"], "#1d4ed8"),
        (y6[3], 48.2, f"agent-6 (3 prov.*): {y6[3]:.2f}%", PALETTE["agent6"], "#047857"),
    ]
    for y_actual, y_lbl, txt, line_c, txt_c in end_labels:
        ax.plot([3.05, 3.15], [y_actual, y_lbl], color=line_c, linewidth=1.2, zorder=3)
        ax.text(3.18, y_lbl, txt, va="center", ha="left", fontsize=9.0, fontweight="bold", color=txt_c)

    # Step delta callout boxes at the top of each transition band (generous gaps between boxes!)
    step_boxes = [
        (
            0.50,
            "Step 1: Training\n"
            f"All 23: {fmt_delta(a23['step1']['delta'])} ({a23['step1']['wins']:,}W/{a23['step1']['losses']:,}L)\n"
            f"{fmt_p(a23['step1']['p_pooled'])} · chat {fmt_delta(c17['step1']['delta'], 1)} · agent {fmt_delta(g6['step1']['delta'], 1)}",
            "#f8fafc",
            "#94a3b8",
        ),
        (
            1.50,
            "Step 2: Protocol Package\n"
            f"All 23: {fmt_delta(a23['step2']['delta'])} ({a23['step2']['wins']:,}W/{a23['step2']['losses']:,}L)\n"
            f"{fmt_p(a23['step2']['p_pooled'])} · chat {fmt_delta(c17['step2']['delta'], 1)} · agent {fmt_delta(g6['step2']['delta'], 1)}",
            "#fff7ed",
            "#f59e0b",
        ),
        (
            2.50,
            "Step 3: Loop Fix (No Retraining)\n"
            f"All 23: {fmt_delta(a23['step3']['delta'])} ({a23['step3']['wins']:,}W/{a23['step3']['losses']:,}L)\n"
            f"{fmt_p(a23['step3']['p_pooled'])} · chat {fmt_delta(c17['step3']['delta'], 1)} · agent {fmt_delta(g6['step3']['delta'], 1)}",
            "#eff6ff",
            "#257de0",
        ),
    ]
    for sx, txt, bg, ec in step_boxes:
        ax.text(
            sx,
            56.4,
            txt,
            ha="center",
            va="top",
            fontsize=7.6,
            color="#0f172a",
            linespacing=1.32,
            bbox=dict(boxstyle="round,pad=0.35", facecolor=bg, edgecolor=ec, linewidth=1.0),
            zorder=6,
        )

    # RL200 standalone sidecar (hollow gray markers near Stage 2, NO connecting line to ladder!)
    rl_x = 1.18
    ax.scatter([rl_x], [a23["rl200"]], s=76, facecolors="#ffffff", edgecolors=PALETTE["rl200"], linewidths=2.0, marker="o", zorder=6)
    ax.scatter([rl_x], [c17["rl200"]], s=62, facecolors="#ffffff", edgecolors=PALETTE["rl200"], linewidths=1.8, marker="s", zorder=6)
    ax.scatter([rl_x], [g6["rl200"]], s=68, facecolors="#ffffff", edgecolors=PALETTE["rl200"], linewidths=1.8, marker="^", zorder=6)
    ax.text(rl_x + 0.05, c17["rl200"], f"RL200 chat-17: {c17['rl200']:.2f}%", ha="left", va="center", fontsize=7.9, color="#334155")
    ax.text(rl_x + 0.05, a23["rl200"] + 0.25, f"RL200 23-fam: {a23['rl200']:.2f}%", ha="left", va="center", fontsize=8.1, fontweight="bold", color="#334155")
    ax.text(rl_x + 0.05, g6["rl200"], f"RL200 agent-6: {g6['rl200']:.2f}%", ha="left", va="center", fontsize=7.9, color="#334155")

    ax.set_xticks(xs)
    ax.set_xticklabels(
        [
            "Stage 1\nSFT1 (step 400407)\nBF16, original clock",
            "Stage 2\nSFT2 (step 404731)\nBF16, original clock",
            "Stage 3\nSFT2 unpatched\n7,200 s tool clock + MXFP8",
            "Stage 4\nposgate128*\n7,200 s tool clock + MXFP8",
        ],
        fontsize=9.1,
        fontweight="bold",
        color="#0f172a",
    )
    ax.set_xlim(-0.28, 4.18)
    ax.set_ylim(25.0, 57.6)
    ax.set_yticks(range(25, 56, 5))
    ax.set_yticklabels([f"{y}%" for y in range(25, 56, 5)], fontsize=9.2, color="#334155")
    ax.set_ylabel("Equal-weight mean score (%)", fontsize=10.0, fontweight="bold", color="#0f172a", labelpad=8)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", length=0, pad=8)

    # Compact legend in bottom-right clear area
    handles = [
        mlines.Line2D([], [], color=PALETTE["all23"], marker="o", linewidth=2.8, markersize=7.5, label="23-Family Equal-Weight Mean"),
        mlines.Line2D([], [], color=PALETTE["chat17"], marker="s", linewidth=2.2, markersize=7.0, label="chat-17 Mean (clock-invariant)"),
        mlines.Line2D([], [], color=PALETTE["agent6"], marker="^", linewidth=2.2, markersize=7.5, label="agent-6 Mean (clock-sensitive)"),
        mlines.Line2D([], [], color=PALETTE["rl200"], marker="o", markerfacecolor="#ffffff", markeredgewidth=1.8, linestyle="None", markersize=7.5, label="RL200 sidecar (BF16 original, outside ladder)"),
    ]
    ax.legend(
        handles=handles,
        loc="lower right",
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#cbd5e1",
        fontsize=8.2,
    )

    fig.suptitle(
        "Stage ladder: training \u2192 eval protocol \u2192 loop fix (23 December-policy families)",
        fontsize=13.0,
        fontweight="bold",
        color="#0f172a",
        y=0.975,
    )
    fig.text(
        0.5,
        0.014,
        "Step callouts report equal-weight item-paired \u0394 (shared items) with pooled W/L and two-sided exact McNemar p.\n"
        "*Stage 4 includes 3 provisional agent families (tb2 242/267, ot-tblite 284/300, swebench-science 116/118); 20-sealed-family mean is 52.04%.",
        ha="center",
        fontsize=8.0,
        color="#475569",
        style="italic",
        linespacing=1.35,
    )

    plt.subplots_adjust(left=0.075, right=0.985, top=0.915, bottom=0.155)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def render_delta_heatmap(data: dict, out_png: Path) -> None:
    """Figure 2: 23 x 3 Paired-Delta Heatmap (chat-17 | agent-6, sorted by Step 3 delta desc)."""
    chat_rows = data["chat_rows"]
    agent_rows = data["agent_rows"]
    rows = chat_rows + agent_rows
    n_rows = len(rows)

    mat = np.zeros((n_rows, 3), dtype=float)
    sig = np.zeros((n_rows, 3), dtype=bool)
    hatch_mask = np.zeros((n_rows, 3), dtype=bool)
    prov_mask = np.zeros((n_rows, 3), dtype=bool)

    y_labels = []
    for i, r in enumerate(rows):
        for j, sk in enumerate(("step1", "step2", "step3")):
            mat[i, j] = r[sk]["delta"]
            sig[i, j] = r[sk]["sig"]
        # Protocol mismatch / bundled clock-change hatching:
        # Step 2 agent-6: bundled 7,200 s tool clock + MXFP8 + DSpark + sticky
        # Step 3 agent-6: sandbox output-collection timeout 60 s -> 300 s mismatch
        if r["category"] == "agent":
            hatch_mask[i, 1] = True
            hatch_mask[i, 2] = True
        if r["provisional"]:
            prov_mask[i, 2] = True

        lbl = r["family"]
        if lbl == "arc-agi-2":
            lbl += "\u2020"
        if r["provisional"]:
            lbl += f"  [PROVISIONAL n={r['pos_scored']}/{r['pos_benchmark']}]"
        y_labels.append(lbl)

    # Custom diverging colormap: Red (#be123c) <-> Light Gray (#f1f5f9 at 0) <-> Blue (#1d4ed8)
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "div_red_gray_blue",
        ["#b91c1c", "#ef4444", "#fca5a5", "#f1f5f9", "#93c5fd", "#2563eb", "#1d4ed8"],
    )
    vmin, vmax = -15.0, 15.0
    norm = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        }
    )

    fig, ax = plt.subplots(figsize=(11.8, 11.2), dpi=220)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    # Add a 1.10-row visual gap between chat-17 (rows 0..16) and agent-6 (rows 17..22)
    y_coords = [float(i) if i < 17 else float(i) + 1.10 for i in range(n_rows)]
    cell_h = 0.86
    cell_w = 0.90

    for i, yc in enumerate(y_coords):
        for j in range(3):
            val = mat[i, j]
            clipped = max(vmin, min(vmax, val))
            fc = cmap(norm(clipped))
            rect = mpatches.Rectangle(
                (j - cell_w / 2, yc - cell_h / 2),
                cell_w,
                cell_h,
                facecolor=fc,
                edgecolor="#cbd5e1",
                linewidth=0.6,
                zorder=2,
            )
            ax.add_patch(rect)

            if hatch_mask[i, j]:
                # High-contrast diagonal hatching on ALL 12 agent cells (white over saturated dark blue/red, slate over light)
                is_dark = abs(clipped) >= 8.5
                h_rect = mpatches.Rectangle(
                    (j - cell_w / 2 + 0.02, yc - cell_h / 2 + 0.04),
                    cell_w - 0.04,
                    cell_h - 0.08,
                    facecolor="none",
                    edgecolor="#ffffff" if is_dark else "#334155",
                    linewidth=0.0,
                    hatch="///",
                    alpha=0.38 if is_dark else 0.30,
                    zorder=6,
                )
                ax.add_patch(h_rect)

            if sig[i, j]:
                s_rect = mpatches.Rectangle(
                    (j - cell_w / 2 + 0.015, yc - cell_h / 2 + 0.03),
                    cell_w - 0.03,
                    cell_h - 0.06,
                    facecolor="none",
                    edgecolor="#0f172a",
                    linewidth=2.0,
                    zorder=5,
                )
                ax.add_patch(s_rect)

            if prov_mask[i, j]:
                p_rect = mpatches.Rectangle(
                    (j - cell_w / 2 + 0.015, yc - cell_h / 2 + 0.03),
                    cell_w - 0.03,
                    cell_h - 0.06,
                    facecolor="none",
                    edgecolor="#b45309",
                    linewidth=2.0,
                    linestyle=(0, (4, 2.5)),
                    zorder=7,
                )
                ax.add_patch(p_rect)

            txt_col = "#ffffff" if abs(clipped) >= 8.5 else "#0f172a"
            sign = "+" if val >= 0 else "\u2212"
            # Half-away-from-zero rounding to 1 decimal so -2.45 displays as -2.5
            rounded_1 = math.floor(abs(val) * 10.0 + 0.5) / 10.0
            fw = "bold" if sig[i, j] else "normal"
            # R4: show Stage 3 incomplete note inside Step 2 tb2 (242/267) and ot-tblite (287/300) cells
            fam_name = rows[i]["family"]
            s3_incomp = None
            if j == 1 and fam_name == "tb2":
                s3_incomp = "S3: 242/267"
            elif j == 1 and fam_name == "ot-tblite":
                s3_incomp = "S3: 287/300"

            if s3_incomp:
                ax.text(j, yc - 0.13, f"{sign}{rounded_1:.1f}", ha="center", va="center", fontsize=8.4, fontweight=fw, color=txt_col, zorder=8)
                ax.text(j, yc + 0.23, s3_incomp, ha="center", va="center", fontsize=6.4, fontweight="bold", color=txt_col, zorder=8)
            else:
                ax.text(j, yc, f"{sign}{rounded_1:.1f}", ha="center", va="center", fontsize=8.8, fontweight=fw, color=txt_col, zorder=8)

    # Divider label between chat-17 and agent-6 with ample padding above swebench-pro-hard
    sep_y = 16.72
    ax.axhline(sep_y, color="#64748b", linewidth=1.2, linestyle="-", zorder=4)
    ax.text(-0.46, -0.78, "chat-17 (clock-invariant, sorted by Step 3 \u0394)", ha="left", va="bottom", fontsize=8.8, fontweight="bold", color="#334155")
    ax.text(-0.46, 17.22, "agent-6 (clock-sensitive, sorted by Step 3 \u0394)", ha="left", va="center", fontsize=8.8, fontweight="bold", color="#1e3a8a")

    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(
        [
            "Step 1: Training\nSFT1 \u2192 SFT2\n(BF16 matched)",
            "Step 2: Protocol\nBF16 \u2192 7,200 s + MXFP8\n(clock + serving stack)",
            "Step 3: Loop Fix\nSFT2 \u2192 posgate128\n(no retraining)",
        ],
        fontsize=9.1,
        fontweight="bold",
        color="#0f172a",
    )
    ax.xaxis.tick_top()

    ax.set_yticks(y_coords)
    yt = ax.set_yticklabels(y_labels, fontsize=8.9)
    for lbl, r in zip(yt, rows):
        if r["provisional"]:
            lbl.set_fontweight("bold")
            lbl.set_color("#92400e")
        elif r["category"] == "agent":
            lbl.set_color("#1e3a8a")
        else:
            lbl.set_color("#1e293b")

    ax.set_xlim(-0.58, 2.58)
    ax.set_ylim(y_coords[-1] + 0.65, -1.15)
    for sp in ("top", "right", "bottom", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="both", length=0, pad=7)

    # Colorbar on the right
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.032, pad=0.03, shrink=0.55)
    cbar.set_label("Item-Paired \u0394 (pp, clipped at \u00b115 pp)", fontsize=9.0, fontweight="bold", color="#0f172a")
    cbar.set_ticks([-15, -10, -5, 0, 5, 10, 15])
    cbar.set_ticklabels(["\u2264\u221215", "\u221210", "\u22125", "0", "+5", "+10", "\u2265+15"])

    # Visual key at bottom
    leg_handles = [
        mpatches.Patch(facecolor="#ffffff", edgecolor="#0f172a", linewidth=2.0, label="Bold outline: 95% cluster-bootstrap CI excludes 0"),
        mpatches.Patch(facecolor="#f1f5f9", edgecolor="#475569", hatch="///", alpha=0.65, label="Hatched: agent-6 protocol difference (Step 2 clock+stack; Step 3 sandbox 60 s \u2192 300 s)"),
        mpatches.Patch(facecolor="#ffffff", edgecolor="#b45309", linewidth=2.0, linestyle="--", label="Dashed border: provisional posgate128 count (sealed at 12:50 EST)"),
    ]
    ax.legend(
        handles=leg_handles,
        loc="upper center",
        bbox_to_anchor=(0.45, -0.015),
        ncol=1,
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        fontsize=8.3,
    )

    fig.suptitle(
        "Per-Family Paired Deltas Across the Three Ladder Steps (Percentage Points)",
        fontsize=12.6,
        fontweight="bold",
        color="#0f172a",
        y=0.985,
    )
    fig.text(
        0.5,
        0.008,
        "\u2020 arc-agi-2 recorded score is pass@2; paired heatmap cells report item-paired trial accuracy on all 334 shared trials.",
        ha="center",
        fontsize=8.0,
        color="#475569",
        style="italic",
    )

    plt.subplots_adjust(left=0.33, right=0.90, top=0.885, bottom=0.115)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def _fmt_step_cell(st: dict, *, hatched: bool = False) -> str:
    cls = "delta-pos" if st["delta"] >= 0 else "delta-neg"
    star = '<span class="sig-star" title="95% cluster-bootstrap CI excludes zero">*</span>' if st["sig"] else ""
    flag = ' <span class="badge badge-proto" title="Protocol difference applies to this cell">proto</span>' if hatched else ""
    return (
        f'<td class="num {cls}"><strong>{fmt_delta(st["delta"])}{star}</strong>{flag}<br>'
        f'<span class="sub">{st["wins"]}W/{st["losses"]}L · {fmt_p_html(st["p"])} (n={st["n_paired"]:,})</span></td>'
    )


def render_html(data: dict, commit_sha: str, generated_ts: str) -> str:
    rows = data["rows"]
    a23 = data["all23"]
    s20 = data["sealed20"]
    p3 = data["prov3"]
    c17 = data["chat17"]
    g6 = data["agent6"]

    lb23 = data["lb23"]
    lb17 = data["lb17"]
    est_rank_23 = 1 + sum(1 for r in lb23 if r["mean_23_pct"] > a23["posgate"])
    est_rank_17 = 1 + sum(1 for r in lb17 if r["mean_chat17_pct"] > c17["posgate"])

    # Per-family stage ladder rows
    fam_rows_html = []
    for grp_title, grp_rows in [
        ("chat-17 — Clock-Invariant Benchmarks (17/17 Sealed, Sorted by Step 3 Paired Δ)", data["chat_rows"]),
        ("agent-6 — Clock-Sensitive Agent Benchmarks (3 Sealed + 3 Provisional, Sorted by Step 3 Paired Δ)", data["agent_rows"]),
    ]:
        fam_rows_html.append(f'<tr class="group-hdr"><td colspan="9">{html.escape(grp_title)}</td></tr>')
        for r in grp_rows:
            fam_label = html.escape(r["family"])
            if r["family"] == "arc-agi-2":
                fam_label += "<sup>&dagger;</sup>"
            prov_badge = ""
            if r["provisional"]:
                prov_badge = f' <span class="badge badge-prov">PROVISIONAL n={r["pos_scored"]}/{r["pos_benchmark"]} ({r["pos_attempted"]} att.)</span>'
            s2_note = ""
            if r["family"] == "genomeqa":
                s2_note = '<br><span class="sub">4,693/4,928 att. (of 5,200)</span>'
            elif r["family"] == "tb2":
                s2_note = '<br><span class="sub">264/267</span>'
            s3_note = ""
            if r["family"] == "tb2":
                s3_note = '<br><span class="sub">incomplete: n=242/267</span>'
            elif r["family"] == "ot-tblite":
                s3_note = '<br><span class="sub">incomplete: n=287/300</span>'
            pos_cov_note = f'<br><span class="sub">{html.escape(r["cov"]["posgate"])}</span>'

            fam_rows_html.append(
                f"""<tr{' class="row-prov"' if r['provisional'] else ''}>
                  <td><strong>{fam_label}</strong>{prov_badge}</td>
                  <td class="num">{fmt_pct(r['sft1'])}</td>
                  <td class="num">{fmt_pct(r['sft2_bf16'])}{s2_note}</td>
                  {_fmt_step_cell(r['step1'])}
                  <td class="num">{fmt_pct(r['sft2_mxfp8'])}{s3_note}</td>
                  {_fmt_step_cell(r['step2'], hatched=(r['category'] == 'agent'))}
                  <td class="num col-pos"><strong>{fmt_pct(r['posgate'])}</strong>{pos_cov_note}</td>
                  {_fmt_step_cell(r['step3'], hatched=(r['category'] == 'agent'))}
                  <td class="num">{r['tok_delta_step3']:+.1f}%</td>
                </tr>"""
            )

    # Summary rows for Stage Ladder Table
    def _summary_row(title: str, agg: dict, css_cls: str, footnote_sup: str = "") -> str:
        return f"""<tr class="{css_cls}">
          <td>{html.escape(title)}{footnote_sup}</td>
          <td class="num">{fmt_pct(agg['sft1'])}</td>
          <td class="num">{fmt_pct(agg['sft2_bf16'])}</td>
          <td class="num {'delta-pos' if agg['step1']['delta'] >= 0 else 'delta-neg'}"><strong>{fmt_delta(agg['step1']['delta'])}</strong><br><span class="sub">{agg['step1']['wins']:,}W/{agg['step1']['losses']:,}L · {fmt_p_html(agg['step1']['p_pooled'])} ({agg['step1']['sig_w']} sig W, {agg['step1']['sig_l']} sig L)</span></td>
          <td class="num">{fmt_pct(agg['sft2_mxfp8'])}</td>
          <td class="num {'delta-pos' if agg['step2']['delta'] >= 0 else 'delta-neg'}"><strong>{fmt_delta(agg['step2']['delta'])}</strong><br><span class="sub">{agg['step2']['wins']:,}W/{agg['step2']['losses']:,}L · {fmt_p_html(agg['step2']['p_pooled'])} ({agg['step2']['sig_w']} sig W, {agg['step2']['sig_l']} sig L)</span></td>
          <td class="num col-pos"><strong>{fmt_pct(agg['posgate'])}</strong></td>
          <td class="num {'delta-pos' if agg['step3']['delta'] >= 0 else 'delta-neg'}"><strong>{fmt_delta(agg['step3']['delta'])}</strong><br><span class="sub">{agg['step3']['wins']:,}W/{agg['step3']['losses']:,}L · {fmt_p_html(agg['step3']['p_pooled'])} ({agg['step3']['sig_w']} sig W, {agg['step3']['sig_l']} sig L)</span></td>
          <td class="num">&mdash;</td>
        </tr>"""

    summary_rows_html = (
        _summary_row("23-Family Equal-Weight Mean", a23, "summary-row", "<sup>*</sup>")
        + _summary_row("20 Sealed Families (excl. 3 provisional)", s20, "summary-sub")
        + _summary_row("3 Provisional Agent Families (tb2, ot-tblite, swebench-science)", p3, "summary-sub", "<sup>*</sup>")
        + _summary_row("chat-17 Mean (Clock-Invariant, 17/17 Sealed)", c17, "summary-sub")
        + _summary_row("agent-6 Mean (Clock-Sensitive, 3 Sealed + 3 Provisional)", g6, "summary-sub", "<sup>*</sup>")
    )

    # RL200 & Earlier Static Loop Fix (Arm D) collapsible per-family sidecar table
    sidecar_rows_html = []
    for r in rows:
        fam_label = html.escape(r["family"]) + ("<sup>&dagger;</sup>" if r["family"] == "arc-agi-2" else "")
        sidecar_rows_html.append(
            f"""<tr>
              <td><strong>{fam_label}</strong> <span class="badge badge-{r['category']}">{r['category']}</span></td>
              <td class="num">{fmt_pct(r['rl200'])}</td>
              {_fmt_step_cell(r['rl_vs_sft1'])}
              {_fmt_step_cell(r['rl_vs_sft2'])}
              <td class="num">{fmt_pct(r['armd'])}</td>
              {_fmt_step_cell(r['armd_vs_mxfp8'])}
              {_fmt_step_cell(r['pos_vs_armd'], hatched=(r['category'] == 'agent'))}
            </tr>"""
        )

    # Leaderboard helpers (23-family sorted AND chat-17 sorted, plain readable names)
    def _build_lb_rows(sorted_lb: list[dict], sort_key: str, pos_val: float, est_rank: int, lo_idx: int, hi_idx: int) -> str:
        entries = []
        for idx, r in enumerate(sorted_lb, 1):
            if lo_idx <= idx <= hi_idx:
                slug = r["model_slug"]
                entries.append(
                    {
                        "name": PLAIN_MODEL_NAMES.get(slug, slug),
                        "proto": "7,200 s tool clock + MXFP8" if r["protocol"] == "tool7200" else "BF16 original",
                        "m23": r["mean_23_pct"],
                        "m17": r["mean_chat17_pct"],
                        "m6": r["mean_agent6_pct"],
                        "val": r[sort_key],
                        "is_pos": False,
                        "orig_rank": idx,
                    }
                )
        entries.append(
            {
                "name": "posgate128 (this report — hypothetical placement; 3 agent families provisional)",
                "proto": "7,200 s tool clock + MXFP8 + 300 s sandbox",
                "m23": a23["posgate"],
                "m17": c17["posgate"],
                "m6": g6["posgate"],
                "val": pos_val,
                "is_pos": True,
                "orig_rank": est_rank,
            }
        )
        entries.sort(key=lambda x: x["val"], reverse=True)
        out = []
        for e in entries:
            rc = ' class="row-highlight"' if e["is_pos"] else ""
            rk = f"<strong>~#{est_rank}</strong>" if e["is_pos"] else f"#{e['orig_rank']}"
            out.append(
                f"""<tr{rc}>
                  <td class="num">{rk}</td>
                  <td>{html.escape(e['name'])}</td>
                  <td>{html.escape(e['proto'])}</td>
                  <td class="num">{'<strong>' if sort_key == 'mean_23_pct' else ''}{fmt_pct(e['m23'])}{'</strong>' if sort_key == 'mean_23_pct' else ''}</td>
                  <td class="num">{'<strong>' if sort_key == 'mean_chat17_pct' else ''}{fmt_pct(e['m17'])}{'</strong>' if sort_key == 'mean_chat17_pct' else ''}</td>
                  <td class="num">{fmt_pct(e['m6'])}</td>
                </tr>"""
            )
        return "".join(out)

    lb23_html = _build_lb_rows(lb23, "mean_23_pct", a23["posgate"], est_rank_23, 8, 16)
    lb17_html = _build_lb_rows(lb17, "mean_chat17_pct", c17["posgate"], est_rank_17, 8, 16)

    # Per-family collapsible receipts (<details> per family; 6 models x 23 families = 138 verified S3 + Filer links)
    receipt_details_html = []
    model_labels = [
        ("sft1", "Stage 1 — SFT1 (step 400407, BF16 original)"),
        ("sft2_bf16", "Stage 2 — SFT2 unpatched (step 404731, BF16 original)"),
        ("sft2_mxfp8", "Stage 3 — SFT2 unpatched (7,200 s tool clock + MXFP8)"),
        ("posgate", "Stage 4 — posgate128 (7,200 s tool clock + MXFP8 + 300 s sandbox)"),
        ("rl200", "Sidecar A — RL200 (BF16 original)"),
        ("armd", "Sidecar B — Earlier static 6-head loop fix (7,200 s + MXFP8)"),
    ]
    for fam in ALL_23:
        r = next(x for x in rows if x["family"] == fam)
        items = []
        for mk, mtitle in model_labels:
            uri = r["uris"][mk]
            fl = filer_url(uri)
            items.append(
                f'<li><strong>{html.escape(mtitle)}</strong> ({html.escape(r["cov"][mk])}): '
                f'<a href="{html.escape(fl)}" target="_blank" rel="noopener">Open in Filer</a><br>'
                f'<code class="uri-mono">{html.escape(uri)}</code></li>'
            )
        prov_tag = f" — PROVISIONAL ({r['pos_scored']}/{r['pos_benchmark']})" if r["provisional"] else ""
        receipt_details_html.append(
            f'<details class="receipt-fam"><summary>{html.escape(fam)} ({r["category"]}){html.escape(prov_tag)}</summary>'
            f'<ul class="receipt-list">{"".join(items)}</ul></details>'
        )

    tb2_r = next(r for r in rows if r["family"] == "tb2")
    ot_r = next(r for r in rows if r["family"] == "ot-tblite")
    arc_r = next(r for r in rows if r["family"] == "arc-agi-2")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Mochi 535B posgate128 — December Policy Single-Change Stage Ladder</title>
  <style>
    :root {{
      --bg: #f8fafc;
      --card: #ffffff;
      --ink: #0f172a;
      --muted: #475569;
      --border: #e2e8f0;
      --blue: {PALETTE['all23']};
      --orange: {PALETTE['chat17']};
      --aqua: {PALETTE['agent6']};
      --gain: {PALETTE['gain']};
      --loss: {PALETTE['loss']};
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
      background: var(--bg);
      color: var(--ink);
      line-height: 1.58;
      font-size: 15.5px;
    }}
    .wrap {{
      max-width: 1320px;
      margin: 0 auto;
      padding: 26px 22px 64px;
    }}
    .prose {{
      max-width: 75ch;
    }}
    header {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 22px 26px;
      margin-bottom: 20px;
      box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }}
    .eyebrow {{
      display: inline-block;
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      color: #92400e;
      background: #fef3c7;
      border: 1px solid #f59e0b;
      padding: 3px 10px;
      border-radius: 999px;
      margin-bottom: 10px;
    }}
    h1 {{
      margin: 0 0 8px;
      font-size: 25px;
      line-height: 1.24;
    }}
    .subtitle {{
      margin: 0;
      color: var(--muted);
      font-size: 14.5px;
      max-width: 82ch;
    }}
    .ladder-strip {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
      gap: 14px;
      margin: 18px 0 22px;
    }}
    .stage-card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-top: 4px solid #94a3b8;
      border-radius: 10px;
      padding: 15px 17px;
    }}
    .stage-card.s2 {{ border-top-color: #64748b; }}
    .stage-card.s3 {{ border-top-color: #f59e0b; }}
    .stage-card.s4 {{ border-top-color: var(--blue); background: #eff6ff; }}
    .stage-kicker {{
      font-size: 11.5px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--muted);
    }}
    .stage-title {{
      font-size: 14.5px;
      font-weight: 700;
      margin: 2px 0 6px;
    }}
    .stage-val {{
      font-size: 29px;
      font-weight: 800;
      line-height: 1.15;
      font-variant-numeric: tabular-nums;
    }}
    .stage-sub {{
      font-size: 12.5px;
      color: var(--muted);
      margin-top: 5px;
    }}
    .step-pill {{
      display: inline-block;
      font-size: 11.5px;
      font-weight: 700;
      padding: 2px 7px;
      border-radius: 6px;
      background: #dcfce7;
      color: #065f46;
      margin-top: 6px;
    }}
    .step-pill-warn {{
      background: #fef3c7;
      color: #92400e;
    }}
    section {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 22px 26px;
      margin-bottom: 20px;
      box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }}
    h2 {{
      margin: 0 0 12px;
      font-size: 19px;
      border-bottom: 1px solid var(--border);
      padding-bottom: 8px;
    }}
    h3 {{
      margin: 18px 0 8px;
      font-size: 15.5px;
    }}
    p {{ margin: 0 0 12px; }}
    ul, ol {{ margin: 0 0 14px; padding-left: 22px; }}
    li {{ margin-bottom: 6px; }}
    .fig-wrap {{
      text-align: center;
      margin: 12px 0 6px;
    }}
    .fig-wrap img {{
      max-width: 100%;
      height: auto;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #fff;
    }}
    .table-scroll {{
      overflow-x: auto;
      margin-top: 10px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
      font-variant-numeric: tabular-nums;
    }}
    th, td {{
      padding: 7px 9px;
      border-bottom: 1px solid var(--border);
      text-align: left;
      vertical-align: top;
    }}
    th {{
      background: #f1f5f9;
      font-weight: 700;
      color: #1e293b;
    }}
    td.num, th.num {{ text-align: right; }}
    tr.summary-row td {{
      background: #eff6ff;
      font-weight: 700;
      border-top: 2px solid #64748b;
      border-bottom: 2px solid #94a3b8;
    }}
    tr.summary-sub td {{
      background: #f8fafc;
      font-weight: 600;
    }}
    tr.group-hdr td {{
      background: #e2e8f0;
      font-weight: 700;
      font-size: 12.5px;
      color: #1e293b;
      letter-spacing: 0.02em;
    }}
    tr.row-prov td {{
      background: #fffbeb;
    }}
    tr.row-highlight td {{
      background: #eff6ff;
    }}
    .col-pos {{ background: rgba(37, 125, 224, 0.07); }}
    .delta-pos {{ color: var(--gain); }}
    .delta-neg {{ color: var(--loss); }}
    .sig-star {{ font-weight: 900; }}
    .sub {{
      font-size: 11px;
      color: var(--muted);
      font-weight: 400;
    }}
    .badge {{
      display: inline-block;
      font-size: 10px;
      font-weight: 700;
      padding: 1px 5px;
      border-radius: 4px;
      vertical-align: middle;
      text-transform: uppercase;
    }}
    .badge-chat {{ background: #e2e8f0; color: #334155; }}
    .badge-agent {{ background: #dbeafe; color: #1e40af; }}
    .badge-prov {{ background: #fef3c7; color: #92400e; border: 1px solid #f59e0b; margin-left: 4px; }}
    .badge-proto {{ background: #ffedd5; color: #9a3412; border: 1px solid #fb923c; }}
    .badge-ok {{ background: #dcfce7; color: #065f46; }}
    .callout {{
      border-left: 4px solid var(--blue);
      background: #eff6ff;
      padding: 12px 16px;
      border-radius: 0 8px 8px 0;
      margin: 12px 0;
      max-width: 82ch;
    }}
    .callout-warn {{
      border-left-color: #d97706;
      background: #fffbeb;
    }}
    .sidecar-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
      gap: 16px;
      margin: 12px 0;
    }}
    .sidecar-box {{
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px 18px;
      background: #f8fafc;
    }}
    code {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-size: 12px;
      background: #f1f5f9;
      padding: 1px 5px;
      border-radius: 4px;
    }}
    .uri-mono {{
      font-size: 11px;
      word-break: break-all;
      display: inline-block;
      margin-top: 2px;
    }}
    details {{
      margin: 8px 0;
    }}
    details.receipt-fam {{
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 12px;
      background: #f8fafc;
    }}
    details summary {{
      cursor: pointer;
      font-weight: 700;
      color: #1e40af;
    }}
    .receipt-list {{
      margin: 8px 0 2px;
      font-size: 12.5px;
    }}
    .receipt-list li {{
      margin-bottom: 6px;
    }}
    .rank-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(520px, 1fr));
      gap: 18px;
      margin-top: 12px;
    }}
    a {{ color: #1d4ed8; text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    footer {{
      text-align: center;
      color: var(--muted);
      font-size: 12.5px;
      margin-top: 24px;
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div class="eyebrow">Sealed 2026-12-31 12:50 EST at current state &middot; 20/23 sealed, 3 agent families provisional</div>
      <h1>Mochi 535B <code>posgate128</code>: Single-Change Stage Ladder on the December Policy</h1>
      <p class="subtitle">
        A four-stage decomposition separating <strong>checkpoint training</strong> (SFT1 &rarr; SFT2),
        <strong>evaluation protocol package</strong> (BF16 original &rarr; 7,200 s tool clock + MXFP8 serving stack), and
        <strong>inference-time loop fix</strong> (<code>posgate128</code>: baked brake-head boost + position-gated runtime hook, zero retraining)
        across all 23 <code>marin-2026-12-10</code> benchmarks, with <strong>RL200</strong> and the <strong>earlier static 6-head loop fix</strong> shown as standalone sidecars.
        Generated {html.escape(generated_ts)} &middot; Research logbook: <a href="https://github.com/marin-community/marin-logbooks/issues/203" target="_blank" rel="noopener">marin-community/marin-logbooks#203</a>.
      </p>
      <div class="callout callout-warn" style="margin-bottom:0; margin-top:12px;">
        <strong>Seal scope &amp; provisional families:</strong>
        <code>posgate128</code> is sealed at its 12:50 EST state with all 23 families above the 90% coverage bar.
        20 of 23 families (all 17 chat benchmarks plus <code>ds-1000</code>, <code>swebench-multilingual</code>, and <code>swebench-pro-hard</code>) are fully sealed.
        Three agent families remain <strong>PROVISIONAL</strong> at their current scored counts:
        <code>tb2</code> (<strong>242/267</strong>, 264 attempted), <code>ot-tblite</code> (<strong>284/300</strong>), and <code>swebench-science</code> (<strong>116/118</strong>).
        No new evaluations were launched for this seal; the <code>SFT1 @ 7,200 s</code> evaluation running on H100 is <strong>not</strong> part of this page.
      </div>
    </header>

    <div class="ladder-strip">
      <div class="stage-card">
        <div class="stage-kicker">Stage 1 &middot; Baseline</div>
        <div class="stage-title">SFT1 (step 400407)</div>
        <div class="stage-val">{fmt_pct(a23['sft1'])}</div>
        <div class="stage-sub">chat-17: {fmt_pct(c17['sft1'])} &middot; agent-6: {fmt_pct(g6['sft1'])}<br>BF16, original standard clock</div>
      </div>
      <div class="stage-card s2">
        <div class="stage-kicker">Stage 2 &middot; Training Change Only</div>
        <div class="stage-title">SFT2 unpatched (step 404731)</div>
        <div class="stage-val">{fmt_pct(a23['sft2_bf16'])}</div>
        <div class="step-pill">Step 1: {fmt_delta(a23['step1']['delta'])} paired ({a23['step1']['wins']:,}W/{a23['step1']['losses']:,}L)</div>
        <div class="stage-sub">chat-17: {fmt_pct(c17['sft2_bf16'])} ({fmt_delta(c17['step1']['delta'])}) &middot; agent-6: {fmt_pct(g6['sft2_bf16'])} ({fmt_delta(g6['step1']['delta'])})<br>Same BF16 original standard protocol</div>
      </div>
      <div class="stage-card s3">
        <div class="stage-kicker">Stage 3 &middot; Protocol Package Only</div>
        <div class="stage-title">SFT2 unpatched @ 7,200 s + MXFP8</div>
        <div class="stage-val">{fmt_pct(a23['sft2_mxfp8'])}</div>
        <div class="step-pill step-pill-warn">Step 2: {fmt_delta(a23['step2']['delta'])} paired ({a23['step2']['wins']:,}W/{a23['step2']['losses']:,}L)</div>
        <div class="stage-sub">chat-17: {fmt_pct(c17['sft2_mxfp8'])} (<strong>{fmt_delta(c17['step2']['delta'])}</strong>, 0 sig) &middot; agent-6: {fmt_pct(g6['sft2_mxfp8'])} (<strong>{fmt_delta(g6['step2']['delta'])}</strong>)<br>Zero weight/hook edit; clock + serving stack only</div>
      </div>
      <div class="stage-card s4">
        <div class="stage-kicker">Stage 4 &middot; Inference-Time Loop Fix</div>
        <div class="stage-title">posgate128 @ 7,200 s + MXFP8*</div>
        <div class="stage-val">{fmt_pct(a23['posgate'])}</div>
        <div class="step-pill">Step 3: {fmt_delta(a23['step3']['delta'])} paired ({a23['step3']['wins']:,}W/{a23['step3']['losses']:,}L, 13 sig W / 0 sig L)</div>
        <div class="stage-sub">chat-17: <strong>{fmt_pct(c17['posgate'])}</strong> ({fmt_delta(c17['step3']['delta'])}) &middot; agent-6: <strong>{fmt_pct(g6['posgate'])}</strong> ({fmt_delta(g6['step3']['delta'])})<br>20 sealed families: <strong>{fmt_pct(s20['posgate'])}</strong> &middot; 0 answer-extraction boundary errors</div>
      </div>
    </div>

    <section>
      <h2>1. Main Figure &mdash; Single-Change Stage Ladder</h2>
      <p class="prose">
        Progression across the four ladder stages for the 23-family equal-weight mean (blue), the 17 clock-invariant chat benchmarks (<code>chat-17</code>, orange), and the 6 clock-sensitive agent benchmarks (<code>agent-6</code>, aqua).
        <strong>RL200</strong> (trained from SFT1 under the original BF16 standard protocol) is plotted as a standalone hollow gray sidecar beside Stage 2 with no connecting line.
        Step 2 confirms that switching to the 7,200 s tool clock + MXFP8 serving package leaves <code>chat-17</code> essentially unchanged (<strong>{fmt_delta(c17['step2']['delta'])}</strong> paired, 0 significant shifts) while lifting <code>agent-6</code> by <strong>{fmt_delta(g6['step2']['delta'])}</strong>; Step 3 (<code>posgate128</code>) then lifts both <code>chat-17</code> (<strong>{fmt_delta(c17['step3']['delta'])}</strong>, 11 significant wins) and <code>agent-6</code> (<strong>{fmt_delta(g6['step3']['delta'])}</strong>, 2 significant wins) with zero significant regressions.
      </p>
      <div class="fig-wrap">
        <img src="./main_figure.png" alt="Stage ladder step chart comparing SFT1, SFT2 BF16, SFT2 7200s+MXFP8, and posgate128 across 23-family, chat-17, and agent-6 means, with RL200 as a standalone sidecar">
      </div>
    </section>

    <section>
      <h2>2. Per-Family Paired-Delta Heatmap (All 23 Benchmarks &times; 3 Steps)</h2>
      <p class="prose">
        Item-paired percentage-point deltas on shared scored items for each of the three ladder transitions, grouped into <code>chat-17</code> and <code>agent-6</code> and sorted within each group by Step 3 delta.
        Cells whose 95% cluster-bootstrap confidence interval (question-level resampled CI) excludes zero carry a bold black outline; cells involving an agent protocol difference are hatched; provisional <code>posgate128</code> cells carry a dashed amber border and show their exact scored count <code>n</code>.
      </p>
      <div class="fig-wrap">
        <img src="./delta_heatmap.png" alt="23 by 3 heatmap of paired deltas across Step 1 (training), Step 2 (protocol package), and Step 3 (posgate128 loop fix)">
      </div>
    </section>

    <section>
      <h2>3. Stage Ladder Table &amp; Protocol-Matching Matrix</h2>
      <p class="prose">
        Every stage column shows a single canonical recorded primary score per family.
        Because paired deltas are computed strictly on the intersection of scored items shared by both runs (and because <code>arc-agi-2</code><sup>&dagger;</sup> uses <code>pass@2</code> for recorded scores versus trial-level accuracy for pairing), paired deltas differ slightly from raw column subtraction; each paired column states its shared item count <code>n</code>, exact Win/Loss flips, and exact two-sided McNemar test <em>p</em>-value (exact paired sign test).
        Step 3 is an <strong>inference-time loop fix (weight edit + runtime hook) with no retraining</strong>; where the project brief refers to Step 3 informally as a &ldquo;training intervention,&rdquo; it denotes this weight-and-hook intervention applied to the frozen SFT2 checkpoint.
      </p>

      <h3>Protocol-Matching Status by Ladder Step</h3>
      <div class="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Ladder Step</th>
              <th>What Changes</th>
              <th>chat-17 (17 families)</th>
              <th>agent-6 (6 families)</th>
              <th>Coverage / Missingness Notes</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><strong>Step 1</strong><br><span class="sub">SFT1 &rarr; SFT2 (BF16)</span></td>
              <td>Checkpoint training only (step 400407 &rarr; 404731)</td>
              <td><span class="badge badge-ok">Matched</span> BF16, same benchmarks &amp; judges</td>
              <td><span class="badge badge-ok">Matched</span> BF16, original wall-clock timeout &amp; sandbox</td>
              <td>SFT2 BF16 <code>genomeqa</code> scored 4,693 of 4,928 attempted items (5,200 benchmark total; paired on n=4,693) and <code>tb2</code> scored 264/267. All other cells 100% matched.</td>
            </tr>
            <tr>
              <td><strong>Step 2</strong><br><span class="sub">SFT2 BF16 &rarr; SFT2 @ 7,200 s + MXFP8</span></td>
              <td>Protocol package only (zero weight/hook edit): experts-only MXFP8 (8-bit microscaling float), DSpark speculative decoding (k=4), sticky session routing, plus 7,200 s tool-only clock on agents</td>
              <td><span class="badge badge-proto">Serving stack only</span> MXFP8 + DSpark + sticky routing (no agent clock); measures pure serving drift: <strong>{fmt_delta(c17['step2']['delta'])}</strong> (0 sig)</td>
              <td><span class="badge badge-proto">Bundled protocol package</span> 7,200 s tool clock + MXFP8 + DSpark + sticky routing; lifts agent-6 by <strong>{fmt_delta(g6['step2']['delta'])}</strong></td>
              <td>Stage 3 unpatched MXFP8 hit sandbox infra failures on <code>ot-tblite</code> (287/300) and <code>tb2</code> (242/267); paired on shared items (n=287, n=240).</td>
            </tr>
            <tr>
              <td><strong>Step 3</strong><br><span class="sub">SFT2 @ 7,200 s + MXFP8 &rarr; posgate128</span></td>
              <td>Inference-time loop fix (baked brake-head boost + position-gated runtime hook, no retraining)</td>
              <td><span class="badge badge-ok">Exact match</span> Identical MXFP8, DSpark k=4, sticky routing, benchmarks &amp; judges</td>
              <td><span class="badge badge-proto">Partial mismatch</span> Same 7,200 s clock, MXFP8, DSpark &amp; sticky routing, but <code>posgate128</code> adds the <strong>sandbox output-collection fix (60 s &rarr; 300 s)</strong>; Stage 3 ran pre-fix (60 s)</td>
              <td>Three <code>posgate128</code> agent families sealed <strong>PROVISIONAL</strong>: <code>tb2</code> 242/267 (264 att.), <code>ot-tblite</code> 284/300, <code>swebench-science</code> 116/118. Paired strictly on shared scored intersections.</td>
            </tr>
          </tbody>
        </table>
      </div>

      <h3>Complete 23-Family Stage Ladder</h3>
      <div class="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Benchmark Family</th>
              <th class="num">Stage 1<br><span class="sub">SFT1 BF16</span></th>
              <th class="num">Stage 2<br><span class="sub">SFT2 BF16</span></th>
              <th class="num">Step 1: Training<br><span class="sub">Paired &Delta; on shared (n)</span></th>
              <th class="num">Stage 3<br><span class="sub">SFT2 7200+MXFP8</span></th>
              <th class="num">Step 2: Protocol<br><span class="sub">Paired &Delta; on shared (n)</span></th>
              <th class="num col-pos">Stage 4<br><span class="sub">posgate128</span></th>
              <th class="num">Step 3: Loop Fix<br><span class="sub">Paired &Delta; on shared (n)</span></th>
              <th class="num">Mean Output<br><span class="sub">Tokens &Delta; (Step 3)</span></th>
            </tr>
          </thead>
          <tbody>
            {summary_rows_html}
            {''.join(fam_rows_html)}
          </tbody>
        </table>
      </div>
      <p class="sub" style="margin-top:8px; max-width:95ch;">
        <sup>*</sup>Means that include the three provisional <code>posgate128</code> agent families (<code>tb2</code> 242/267, <code>ot-tblite</code> 284/300, <code>swebench-science</code> 116/118) sealed at 12:50 EST; the 20 fully sealed families average <strong>{fmt_pct(s20['posgate'])}</strong> (vs. 44.73% at Stage 3, <strong>{fmt_delta(s20['step3']['delta'])}</strong> paired).<br>
        <sup>&dagger;</sup>On <code>arc-agi-2</code>, canonical recorded columns report <code>pass@2</code> (SFT1 {fmt_pct(arc_r['sft1'])}, SFT2 BF16 {fmt_pct(arc_r['sft2_bf16'])}, SFT2 MXFP8 {fmt_pct(arc_r['sft2_mxfp8'])}, <code>posgate128</code> {fmt_pct(arc_r['posgate'])}), whereas item-paired deltas and W/L counts evaluate trial-level accuracy across all 334 shared trials.<br>
        Safety gate across all {a23['step3']['n_paired']:,} shared Step 3 items: <strong>{a23['merged_110']} answer-extraction boundary errors</strong> (0.00%) and {a23['empty_nonlen']} non-length empty finals ({a23['empty_nonlen']/max(1,a23['step3']['n_paired'])*100:.2f}%, concentrated in <code>genomeqa</code> where <code>posgate128</code> still gains +18.60 pp over unpatched Stage 3). Asterisks (<code>*</code>) denote 95% cluster-bootstrap CIs excluding zero.
      </p>
    </section>

    <section>
      <h2>4. Standalone Sidecar Comparisons (Outside the Ladder)</h2>
      <p class="prose">
        Two additional models provide essential context but do not sit on the single-change ladder:
        <strong>RL200</strong> branches directly off SFT1 via reinforcement learning under the original BF16 protocol, and the
        <strong>earlier static 6-head loop fix</strong> is an intermediate inference-time weight edit under the 7,200 s + MXFP8 protocol.
      </p>
      <div class="sidecar-grid">
        <div class="sidecar-box">
          <h3 style="margin-top:0;">Sidecar A: RL200 (BF16 Original Protocol)</h3>
          <p style="font-size:14px;">
            <strong>23-family mean: {fmt_pct(a23['rl200'])}</strong> &middot; <code>chat-17</code>: <strong>{fmt_pct(c17['rl200'])}</strong> &middot; <code>agent-6</code>: <strong>{fmt_pct(g6['rl200'])}</strong>
          </p>
          <ul style="font-size:13.5px; margin-bottom:0;">
            <li><strong>vs. Stage 1 (SFT1, matched BF16 protocol):</strong> <strong>{fmt_delta(a23['rl_vs_sft1']['delta'])}</strong> paired ({a23['rl_vs_sft1']['wins']:,}W/{a23['rl_vs_sft1']['losses']:,}L, {fmt_p_html(a23['rl_vs_sft1']['p_pooled'])}, {a23['rl_vs_sft1']['sig_w']} sig W / {a23['rl_vs_sft1']['sig_l']} sig L; <code>chat-17</code> {fmt_delta(c17['rl_vs_sft1']['delta'])}, <code>agent-6</code> {fmt_delta(g6['rl_vs_sft1']['delta'])}).</li>
            <li><strong>vs. Stage 2 (SFT2 unpatched, matched BF16 protocol):</strong> <strong>{fmt_delta(a23['rl_vs_sft2']['delta'])}</strong> paired ({a23['rl_vs_sft2']['wins']:,}W/{a23['rl_vs_sft2']['losses']:,}L, {fmt_p_html(a23['rl_vs_sft2']['p_pooled'])}; <code>chat-17</code> {fmt_delta(c17['rl_vs_sft2']['delta'])}, <code>agent-6</code> {fmt_delta(g6['rl_vs_sft2']['delta'])}).</li>
            <li><strong>vs. Stage 4 (<code>posgate128</code>):</strong> On clock-invariant <code>chat-17</code>, <code>posgate128</code> ({fmt_pct(c17['posgate'])}) leads RL200 ({fmt_pct(c17['rl200'])}) by <strong>{fmt_delta(c17['posgate'] - c17['rl200'])}</strong> (where Step 2 measured only {fmt_delta(c17['step2']['delta'])} serving-stack drift). On <code>agent-6</code>, RL200 (36.33%) and <code>posgate128</code> ({fmt_pct(g6['posgate'])}) are <em>not</em> directly comparable due to the standard &rarr; 7,200 s tool-clock change.</li>
          </ul>
        </div>
        <div class="sidecar-box">
          <h3 style="margin-top:0;">Sidecar B: Earlier Static 6-Head Loop Fix (7,200 s + MXFP8)</h3>
          <p style="font-size:14px;">
            <strong>23-family mean: {fmt_pct(a23['armd'])}</strong> &middot; <code>chat-17</code>: <strong>{fmt_pct(c17['armd'])}</strong> &middot; <code>agent-6</code>: <strong>{fmt_pct(g6['armd'])}</strong>
          </p>
          <ul style="font-size:13.5px; margin-bottom:0;">
            <li><strong>Over Stage 3 (unpatched SFT2 @ 7,200 s + MXFP8, matched protocol):</strong> <strong>{fmt_delta(a23['armd_vs_mxfp8']['delta'])}</strong> paired ({a23['armd_vs_mxfp8']['wins']:,}W/{a23['armd_vs_mxfp8']['losses']:,}L, {fmt_p_html(a23['armd_vs_mxfp8']['p_pooled'])}, {a23['armd_vs_mxfp8']['sig_w']} sig W / {a23['armd_vs_mxfp8']['sig_l']} sig L), showing how much of Step 3 is recovered by a simple always-on 6-head weight edit.</li>
            <li><strong>Incremental gain of <code>posgate128</code> over the earlier static fix:</strong> <strong>{fmt_delta(a23['pos_vs_armd']['delta'])}</strong> paired across all 23 families ({a23['pos_vs_armd']['wins']:,}W/{a23['pos_vs_armd']['losses']:,}L, {fmt_p_html(a23['pos_vs_armd']['p_pooled'])}, n={a23['pos_vs_armd']['n_paired']:,}; {a23['pos_vs_armd']['sig_w']} sig W on <code>genomeqa</code>, <code>gpqa-diamond</code>, <code>supergpqa-2500</code> vs. {a23['pos_vs_armd']['sig_l']} sig L on <code>mrcr</code>; <code>chat-17</code> {fmt_delta(c17['pos_vs_armd']['delta'])}, <code>agent-6</code> {fmt_delta(g6['pos_vs_armd']['delta'])}), while eliminating the static fix&rsquo;s &minus;7.50 pp long-range legitimate-copy regression.</li>
          </ul>
        </div>
      </div>

      <details>
        <summary>Expand full 23-family paired sidecar table (RL200 &amp; Earlier Static 6-Head Loop Fix)</summary>
        <div class="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Benchmark Family</th>
                <th class="num">RL200<br><span class="sub">BF16 std</span></th>
                <th class="num">RL200 &minus; SFT1<br><span class="sub">Paired &Delta; (matched)</span></th>
                <th class="num">RL200 &minus; SFT2 BF16<br><span class="sub">Paired &Delta; (matched)</span></th>
                <th class="num">Static Fix<br><span class="sub">7200+MXFP8</span></th>
                <th class="num">Static Fix &minus; Stage 3<br><span class="sub">Paired &Delta; (matched)</span></th>
                <th class="num">posgate128 &minus; Static Fix<br><span class="sub">Paired &Delta; on shared</span></th>
              </tr>
            </thead>
            <tbody>
              {''.join(sidecar_rows_html)}
            </tbody>
          </table>
        </div>
      </details>
    </section>

    <section>
      <h2>5. What <code>posgate128</code> Changes</h2>
      <p class="prose">
        Unmodified Mochi SFT2 (<code>step-404731</code>) suffered severe inference-time repetition loops &mdash; especially long-period loops (period &gt; 2,048 tokens) that filled the 131,072-token context window before emitting a final answer.
        The earlier static 6-head loop fix (always-on brake boosts plus always-on copier cuts) recovered substantial accuracy, but its always-on copier cuts degraded legitimate long-range copying (&minus;7.50 pp on long-range code edits in a 400-prompt oracle-verified copy suite) and left long-period loops active.
        <strong><code>posgate128</code></strong> replaces always-on copier cuts with a three-layer, position-gated, exit-safe intervention on the same frozen SFT2 checkpoint with <strong>zero retraining</strong>.
      </p>

      <h3>A. Baked Directly into the Weights vs. Applied by the Runtime Hook</h3>
      <ul class="prose">
        <li>
          <strong>Baked linearly into BF16 weights (brake-head boost):</strong>
          Only three safe static brake-head boosts are folded directly into the attention output projection columns of layers 35 and 46 (technical head IDs: <code>L35H01 &times; 2.0</code>, <code>L46H00 &times; 2.0</code>, <code>L46H01 &times; 1.5</code> in <code>self_attn.o_proj.weight</code>).
          Every other parameter is byte-for-byte identical to SFT2 <code>step-404731</code>. Loading the checkpoint <em>without</em> the runtime hook yields the pure baked brake-head boost (which scores <code>400/400 = 100.00%</code> on the legitimate-copy suite).
        </li>
        <li>
          <strong>Applied by the companion nonlinear runtime hook (<code>h3_orth_runtime_hook.npz</code>):</strong>
          Three branchless, static-shape, CUDA-graph-safe operations (<code>0.00 GiB</code> extra graph memory) handle the input-dependent components that cannot be folded into static weights:
          <ol>
            <li>
              <strong>Probe-gated copier cuts:</strong>
              Linear loop detectors trained on 387,467 pure unmodified SFT2 tokens (loop corpus, benign ARC grids, and disjoint legitimate-copy examples; <code>0.00%</code> legitimate-copy false-positive rate, <code>0.01%</code> benign ARC FPR, <code>0.9968</code> AUC on period &gt; 2k loops) compute a per-token loop probability and attenuate copier heads (layers 35, 39, 43, 46: <code>L35H02/03</code>, <code>L39H01&ndash;03</code>, <code>L43H00</code>, <code>L46H02/03</code>) plus an extra <code>+0.5&times;</code> brake boost on <code>L46H00</code> <em>only</em> while the model is actively looping.
            </li>
            <li>
              <strong>Latched sparse autoencoder (SAE) residual clamps with exit-subspace orthogonalization:</strong>
              A shared latch gate on layer 45 triggers sparse loop-feature subtraction at layers 45 (<code>d=32k</code>, 16 features) and RMS-normalized 46 (<code>d=16k</code>, 12 features; scale <code>8.0</code>). Earlier ungated SAEs produced premature empty finals (<code>5.56%</code>) by pushing logits toward end-of-turn before closing the thinking block; orthogonalizing both SAE decoder matrices against 9 exit tokens (<code>&lt;|end_think|&gt;</code>, <code>&lt;|eot_id|&gt;</code>, <code>Answer</code>, <code>Final</code>, etc.) retains <code>99.3%</code> of decoder norm while reversing the premature end-of-turn logit bias by <code>7,600&times;&ndash;172,000&times;</code>.
            </li>
            <li>
              <strong>Position gate <code>pos_gate = [128, 256]</code> (what separates <code>posgate128</code> from the ungated intervention):</strong>
              Applies a linear ramp <code>pg(pos) = clamp((pos &minus; 128) / 128, 0, 1)</code> across both the runtime hook gates and an inverse scale <code>1 / s_static</code> on the baked brake heads. For positions <code>&le; 128</code> (<code>pg = 0</code>), the baked boosts are cancelled back to <code>1.0&times;</code> and all hook edits are zeroed, making early-token generation <strong>bit-for-bit unmodified SFT2</strong>; between positions 128 and 256 it ramps smoothly to 100% full loop suppression.
            </li>
          </ol>
        </li>
      </ul>

      <h3>B. Why <code>pos_gate = [128, 256]</code> Exists (SimpleQA Token-Anomaly Diagnosis)</h3>
      <p class="prose">
        During BF16 evaluation of the ungated intervention (<code>posgate128</code> without the position gate), output tokens fell sharply on nearly every reasoning family (&minus;6% to &minus;55%), yet <code>simpleqa-verified</code> output tokens rose by +23.8%.
        Paired trace forensics isolated a single mechanism: on 42 of 1,000 short factual prompts where unmodified SFT2 immediately closed reasoning at turn 0 (positions 31&ndash;94, all below 128) and gave a one-line answer, the always-on baked brake boost slightly perturbed early exit logits and flipped those items from direct answers into long thinking chains &mdash; accounting for &gt;200% of the net token increase.
        Turning the entire intervention off for <code>pos &le; 128</code> eliminated those flips (cutting <code>simpleqa-verified</code> tokens from +50.0% to &minus;29.0% on the 400-prompt held-out slice and &minus;31.7% on the full 1,000-prompt run) while keeping full loop suppression at <code>pos &ge; 256</code>.
      </p>

      <h3>C. MXFP8 + DSpark Parity Validation</h3>
      <div class="callout">
        Experts-only MXFP8 export (8-bit microscaling float for MoE expert weights, <code>8&times; GB200</code>, <code>--moe-backend=deep_gemm</code>, CUDA graphs enabled, DSpark speculative decoding <code>k=4</code>) passed the standing log-probability parity gate against BF16 <code>posgate128</code> with the runtime hook verified active on 100% of workers:
        <strong>12-prompt parity suite:</strong> <code>mean |&Delta;logprob| = 0.05327</code> (earlier static fix reference <code>0.05335</code>), <code>p95 = 0.23057</code> (<code>0.24980</code>), <code>mean top-k KL = 0.00314</code> (<code>0.00316</code>), <code>greedy exact = 6/12 (50%)</code>, DSpark <code>k=4</code> acceptance <code>35.91%</code> (mean accept length <code>2.436</code>).
        <strong>Active <code>pos &ge; 256</code> long-context prompts:</strong> <code>mean |&Delta;logprob| = 0.042 / 0.071 / 0.064</code>.
      </div>
    </section>

    <section>
      <h2>6. Estimated Rank Among 21 Indexed December-Policy Models</h2>
      <p class="prose">
        If added to the 21 indexed December-policy models (14 canonical baseline models plus 7 Mochi/Snowball runs, 483/483 cells verified from the evaluation record store):
      </p>
      <ul class="prose">
        <li><strong>23-family equal-weight mean (estimated):</strong> <code>posgate128</code> ({fmt_pct(a23['posgate'])}, with 3 provisional agent families; 20-sealed mean {fmt_pct(s20['posgate'])}) <strong>would place 11th if added to the 21 indexed December-policy models</strong> &mdash; ahead of the earlier static 6-head loop fix (49.01%, currently 11th) and RL200 (45.54%, 13th), and {52.24 - a23['posgate']:.2f} pp behind 10th-place <code>k2-horizon-375b-a23b</code> (52.24%).</li>
        <li><strong>Clock-invariant <code>chat-17</code> mean (estimated, all 17 families sealed):</strong> <code>posgate128</code> ({fmt_pct(c17['posgate'])}) <strong>would place 10th if added to the 21 indexed models</strong>, passing <code>k2-horizon-375b-a23b</code> (50.04%) by {c17['posgate'] - 50.04:+.2f} pp and leading the earlier static loop fix (49.22%) by {c17['posgate'] - 49.22:+.2f} pp and RL200 (48.79%) by {c17['posgate'] - 48.79:+.2f} pp.</li>
        <li><strong>Estimate basis &amp; caveat:</strong> Most of the 21 indexed models ran under the original BF16 wall-clock protocol, whereas <code>posgate128</code> ran under the 7,200 s tool clock + MXFP8 + DSpark + sticky routing + 300 s sandbox fix. The 23-family rank therefore includes agent-clock differences; the <code>chat-17</code> rank is unaffected by the agent clock (and Step 2 measured only {fmt_delta(c17['step2']['delta'])} serving-stack drift on <code>chat-17</code>).</li>
      </ul>

      <p class="sub" style="margin-top:4px;">
        <strong>Rank-column note:</strong> Ranks shown are positions in the 21-model index; <code>posgate128</code> is inserted hypothetically, and models below it would shift down one place.
      </p>
      <div class="rank-grid">
        <div>
          <h3>Sorted by 23-Family Mean (Ranks 8&ndash;16)</h3>
          <div class="table-scroll">
            <table>
              <thead>
                <tr>
                  <th class="num">Rank</th>
                  <th>Model</th>
                  <th>Protocol</th>
                  <th class="num">23-Fam</th>
                  <th class="num">chat-17</th>
                  <th class="num">agent-6</th>
                </tr>
              </thead>
              <tbody>{lb23_html}</tbody>
            </table>
          </div>
        </div>
        <div>
          <h3>Sorted by Clock-Invariant chat-17 Mean (Ranks 8&ndash;16)</h3>
          <div class="table-scroll">
            <table>
              <thead>
                <tr>
                  <th class="num">Rank</th>
                  <th>Model</th>
                  <th>Protocol</th>
                  <th class="num">23-Fam</th>
                  <th class="num">chat-17</th>
                  <th class="num">agent-6</th>
                </tr>
              </thead>
              <tbody>{lb17_html}</tbody>
            </table>
          </div>
        </div>
      </div>
    </section>

    <section>
      <h2>7. Protocol Confounds &amp; What Can (and Cannot) Be Concluded</h2>
      <div class="callout callout-warn">
        <strong>Protocol differences are strongest on <code>tb2</code> and the other five agent benchmarks.</strong>
        Step 2 directly measures the protocol package on unpatched SFT2: <strong>{fmt_delta(c17['step2']['delta'])}</strong> on <code>chat-17</code> (0 significant shifts) versus <strong>{fmt_delta(g6['step2']['delta'])}</strong> on <code>agent-6</code>, led by <code>ot-tblite</code> ({fmt_delta(ot_r['step2']['delta'])}) and <code>tb2</code> ({fmt_delta(tb2_r['step2']['delta'])}).
      </div>

      <h3>Every Factor Bundled Across the Ladder &amp; Sidecars</h3>
      <ul class="prose">
        <li><strong>Serving precision (MXFP8 vs. BF16):</strong> Stages 1&ndash;2 and RL200 served full BF16 weights; Stages 3&ndash;4 and the earlier static fix served experts-only MXFP8 (8-bit microscaling float on <code>8&times; GB200</code> with <code>deep_gemm</code>).</li>
        <li><strong>Speculative decoding &amp; session routing (DSpark k=4 + sticky routing):</strong> Stages 3&ndash;4 and the earlier static fix enabled DSpark speculative decoding (<code>k=4</code>) and sticky KV-prefix routing across multi-turn sessions; Stages 1&ndash;2 and RL200 did not.</li>
        <li><strong>Agent timeout clock (7,200 s tool clock vs. original wall clock):</strong> Under the original December-policy wall clock, long-thinking Mochi models spent a large share of each episode timeout waiting on LLM decoding rather than executing shell tools, triggering frequent premature turn timeouts. Switching to the 7,200 s tool clock (charging only tool execution time up to 7,200 s, excluding LLM decode time) accounts for most of the Step 2 jump on <code>agent-6</code> (alongside sticky session routing, which helps multi-turn sessions; <code>chat-17</code> shows the serving stack alone is &approx;0), most visibly on <code>tb2</code> ({fmt_delta(tb2_r['step2']['delta'])} paired) and <code>ot-tblite</code> ({fmt_delta(ot_r['step2']['delta'])} paired), where multi-step shell workflows routinely exceed the original wall clock.</li>
        <li><strong>Sandbox output-collection timeout (60 s vs. 300 s):</strong> Stage 4 (<code>posgate128</code>) ran with the cherry-picked sandbox output-collection fix (raising the Daytona output-collection timeout from 60 s to 300 s with retry) to reduce dropped agent episodes. Stage 3 (unpatched SFT2 @ 7,200 s + MXFP8) and Sidecar B (earlier static fix) ran pre-fix (60 s), causing infra drops on <code>tb2</code> (242/267 and 228/267) and <code>ot-tblite</code> (287/300 and 288/300). This makes Step 3 on <code>agent-6</code> a <em>partial</em> protocol match; item-for-item pairing on the shared scored intersection controls for survivor selection bias, though residual sandbox differences remain.</li>
        <li><strong>Benchmarks &amp; judges:</strong> All stages and sidecars used the identical <code>marin-2026-12-10</code> benchmark tasks and LLM judges.</li>
      </ul>

      <h3>What Can and Cannot Be Concluded</h3>
      <ul class="prose">
        <li><strong>Cleanly supported &mdash; Step 1 (SFT1 &rarr; SFT2 BF16):</strong> Exact matched protocol across all 23 families; SFT2 training gains <strong>{fmt_delta(a23['step1']['delta'])}</strong> paired ({a23['step1']['sig_w']} sig W / {a23['step1']['sig_l']} sig L; notably regressing on <code>genomeqa</code> by &minus;6.79 pp, consistent with SFT2 looping &mdash; see Section 5).</li>
        <li><strong>Cleanly supported &mdash; Step 2 serving-stack parity on <code>chat-17</code>:</strong> Because chat benchmarks have no agent clock or sandbox, Step 2 on <code>chat-17</code> directly measures the combined effect of MXFP8 + DSpark k=4 + sticky routing: <strong>{fmt_delta(c17['step2']['delta'])}</strong> paired (1,401W/1,374L, 0 significant wins, 0 significant losses).</li>
        <li><strong>Cleanly supported &mdash; Step 3 on <code>chat-17</code> (17/17 exact match):</strong> With identical precision, DSpark, sticky routing, and judges, <code>posgate128</code> gains <strong>{fmt_delta(c17['step3']['delta'])}</strong> paired (2,497W/953L, 11 significant wins, 0 significant losses), showing that the weight edit + runtime hook drives the chat improvement under a matched protocol (and puts <code>posgate128</code> {fmt_delta(c17['posgate'] - c17['rl200'])} ahead of RL200 on <code>chat-17</code>, far exceeding the {fmt_delta(c17['step2']['delta'])} measured Step 2 serving-stack drift).</li>
        <li><strong>Partially supported &mdash; Step 3 on <code>agent-6</code>:</strong> <code>posgate128</code> gains <strong>{fmt_delta(g6['step3']['delta'])}</strong> paired (2 significant wins on <code>swebench-pro-hard</code> +21.57 pp and <code>swebench-multilingual</code> +12.00 pp; exact +0.00 pp tie on <code>tb2</code>), under identical 7,200 s clock and serving stack, subject to the 60 s &rarr; 300 s sandbox fix and provisional status of 3 families.</li>
        <li><strong>NOT supported &mdash; Cross-clock agent comparisons (Stages 3&ndash;4 vs. Stages 1&ndash;2 or RL200 on <code>agent-6</code> / <code>tb2</code>):</strong> Do not attribute the +12 to +21 pp <code>agent-6</code> gap between Stages 3&ndash;4 and SFT1/RL200 solely to model weights or <code>posgate128</code>; Step 2 attributes {fmt_delta(g6['step2']['delta'])} of that gap ({fmt_delta(tb2_r['step2']['delta'])} on <code>tb2</code>) to the protocol package. <code>chat-17</code> shows the serving stack alone is &approx;0 ({fmt_delta(c17['step2']['delta'])}), so the agent gain comes mainly from the 7,200 s tool clock (and possibly sticky routing, which matters only for multi-turn sessions).</li>
      </ul>
    </section>

    <section>
      <h2>8. Checkpoint Artifact (Private Hugging Face Repository)</h2>
      <div class="callout">
        <strong>Hugging Face repository:</strong>
        <a href="https://huggingface.co/open-athena/mochi-sft2-step404731-armH3-orth/tree/1dff08c78994ff4e8356db30ebcd9a3070bcb625" target="_blank" rel="noopener"><code>open-athena/mochi-sft2-step404731-armH3-orth</code></a>
        at commit <code>1dff08c78994</code> (full SHA <code>1dff08c78994ff4e8356db30ebcd9a3070bcb625</code>).<br>
        <strong>Visibility:</strong> <em>Private repository</em> (requires authorized <code>open-athena</code> Hugging Face access; repository visibility has not been changed). Contains baked brake-head BF16 weights, the companion <code>posgate128</code> runtime hook, and documentation.
      </div>
    </section>

    <section>
      <h2>9. Receipts &mdash; S3 Eval Traces (with Filer Links), Evidence JSONs &amp; Commits</h2>
      <ul class="prose">
        <li><strong>Research branch:</strong> <code>marin-community/marin-logbooks</code> branch <code>codex/203-loop-regress</code> (commit <code>{html.escape(commit_sha)}</code>)</li>
        <li><strong>21-model December-policy leaderboard index:</strong> <code>logbooks/203-loop-regress/evidence/coord_1110_dec2026_ranking.json</code> (commit <code>2c073172f16</code>)</li>
        <li><strong>Ladder Steps 1&ndash;2 &amp; Sidecars paired evidence:</strong> <code>logbooks/203-loop-regress/evidence/{html.escape(data['ladder_json_name'])}</code> (<a href="{html.escape(filer_url('s3://marin-us-east-02a/marin/experiments/mochi-loop-v2/regressions/ladder_steps_paired_02a.json'))}" target="_blank" rel="noopener">Filer</a>)</li>
        <li><strong>Step 3 (<code>posgate128</code>) 23-family paired audit evidence:</strong> <code>logbooks/203-loop-regress/evidence/{html.escape(data['posgate_json_name'])}</code> (<a href="{html.escape(filer_url('s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/regressions/posgate128_pass36.json'))}" target="_blank" rel="noopener">Filer</a>)</li>
        <li><strong>Pre-extracted compact baseline indexes:</strong>
          <ul>
            <li>Unpatched SFT2 BF16 &amp; MXFP8 7,200 s: <a href="{html.escape(filer_url('s3://marin-us-east-02a/marin/experiments/mochi-loop-v2/regressions/sft2_dec2026_baselines_compact.json.gz'))}" target="_blank" rel="noopener">Filer</a> <code class="uri-mono">s3://marin-us-east-02a/marin/experiments/mochi-loop-v2/regressions/sft2_dec2026_baselines_compact.json.gz</code></li>
            <li>Earlier static 6-head loop fix (7,200 s + MXFP8): <a href="{html.escape(filer_url('s3://marin-us-east-02a/marin/experiments/mochi-loop-v2/regressions/armd_mxfp8_tool7200_compact.json.gz'))}" target="_blank" rel="noopener">Filer</a> <code class="uri-mono">s3://marin-us-east-02a/marin/experiments/mochi-loop-v2/regressions/armd_mxfp8_tool7200_compact.json.gz</code></li>
          </ul>
        </li>
      </ul>
      <h3>Per-Family S3 Eval Trace Receipts (138 Traces: 23 Families &times; 4 Ladder Stages + 2 Sidecars)</h3>
      <p class="sub">Expand any benchmark family below to inspect all 6 S3 trace URIs and Filer links (Filer requires Marina login).</p>
      {''.join(receipt_details_html)}
    </section>

    <footer>
      Marin Evaluation Forensics &middot; Static Public Marina Report &middot; Zero PII &middot; No External Scripts
    </footer>
  </div>
</body>
</html>
"""


def assert_clean_public_html(html_text: str) -> None:
    for pat in PII_FORBIDDEN_PATTERNS:
        m = pat.search(html_text)
        if m:
            raise ValueError(f"Public-page hygiene check FAILED on pattern {pat.pattern!r}: matched {m.group(0)!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build static public Marina Stage Ladder app for posgate128.")
    parser.add_argument("--coord-json", default="logbooks/203-loop-regress/evidence/coord_1110_dec2026_ranking.json")
    parser.add_argument("--ladder-json", default="logbooks/203-loop-regress/evidence/ladder_steps_paired_02a.json")
    parser.add_argument("--posgate-json", default="logbooks/203-loop-regress/evidence/posgate128_pass36.json")
    parser.add_argument("--out-dir", default="/Users/benfeuer/Documents/experiments/active/loop-regress/marina-posgate128-report")
    parser.add_argument("--commit-sha", default="pending")
    parser.add_argument("--timestamp", default="2026-12-31 12:50 EST")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    dist_dir = out_dir / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)

    data = load_data(Path(args.coord_json), Path(args.ladder_json), Path(args.posgate_json))
    render_ladder_chart(data, dist_dir / "main_figure.png")
    render_delta_heatmap(data, dist_dir / "delta_heatmap.png")

    html_text = render_html(data, args.commit_sha, args.timestamp)
    assert_clean_public_html(html_text)
    (dist_dir / "index.html").write_text(html_text, encoding="utf-8")

    applet_toml = (
        'title = "Mochi 535B posgate128 — December Policy Stage Ladder"\n'
        'description = "Four-stage single-change ladder (SFT1 -> SFT2 BF16 -> SFT2 7200s+MXFP8 -> posgate128) with RL200 and static-fix sidecars, paired deltas, mechanism, confounds, and S3/Filer receipts."\n'
    )
    (out_dir / "applet.toml").write_text(applet_toml, encoding="utf-8")

    print(f"Built Stage Ladder Marina app in {out_dir}")
    print(f"  23-fam ladder: {data['all23']['sft1']:.2f}% -> {data['all23']['sft2_bf16']:.2f}% -> {data['all23']['sft2_mxfp8']:.2f}% -> {data['all23']['posgate']:.2f}% (RL200={data['all23']['rl200']:.2f}%, StaticFix={data['all23']['armd']:.2f}%)")
    print(f"  chat-17 ladder: {data['chat17']['sft1']:.2f}% -> {data['chat17']['sft2_bf16']:.2f}% -> {data['chat17']['sft2_mxfp8']:.2f}% -> {data['chat17']['posgate']:.2f}% (RL200={data['chat17']['rl200']:.2f}%)")
    print(f"  agent-6 ladder: {data['agent6']['sft1']:.2f}% -> {data['agent6']['sft2_bf16']:.2f}% -> {data['agent6']['sft2_mxfp8']:.2f}% -> {data['agent6']['posgate']:.2f}% (RL200={data['agent6']['rl200']:.2f}%)")
    print("  PII/script hygiene check: PASSED (0 matches)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
