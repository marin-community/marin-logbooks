#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Build the v2 minimalist public static Marina report for posgate128 (USER-V2-SPEC + USER-tokens).

Generates:
  - <out_dir>/applet.toml
  - <out_dir>/dist/index.html
  - <out_dir>/dist/main_figure.png   (2-panel side-by-side: LEFT 23-fam score, RIGHT 17-chat tokens)
  - <out_dir>/dist/step3_deltas.png  (single-series per-family paired delta for Step 3 only)

Reads existing verified evidence JSONs:
  - logbooks/203-loop-regress/evidence/coord_1110_dec2026_ranking.json
  - logbooks/203-loop-regress/evidence/ladder_steps_paired_02a.json
  - logbooks/203-loop-regress/evidence/posgate128_pass36.json
  - logbooks/203-loop-regress/evidence/sft1_rl200_tokens_02a.json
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

PROVISIONAL_FAMILIES: dict[str, dict[str, int]] = {
    "tb2": {"scored": 242, "attempted": 264, "benchmark": 267},
    "ot-tblite": {"scored": 284, "attempted": 300, "benchmark": 300},
    "swebench-science": {"scored": 116, "attempted": 118, "benchmark": 118},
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


def fmt_k(val: float) -> str:
    return f"{val / 1000.0:.1f}k"


def fmt_delta(val: float, digits: int = 2) -> str:
    sign = "+" if val >= 0 else "\u2212"
    return f"{sign}{abs(val):.{digits}f} pp"


def fmt_p_plain(p: float) -> str:
    if p < 1e-6:
        return "p < 1e-6"
    if p < 0.001:
        return f"p = {p:.1e}"
    return f"p = {p:.3f}"


def fmt_p_html(p: float) -> str:
    return html.escape(fmt_p_plain(p))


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
        "delta": float(pb["delta"]) * 100.0,
        "wins": int(fl["wins"]),
        "losses": int(fl["losses"]),
        "p": float(fl["mcnemar_p"]),
        "sig": sig,
        "sig_dir": 1 if pb["ci_lo"] > 0.0 else (-1 if pb["ci_hi"] < 0.0 else 0),
    }


def load_data(coord_path: Path, ladder_path: Path, posgate_path: Path, sft1_tok_path: Path) -> dict:
    coord = json.loads(coord_path.read_text(encoding="utf-8"))
    ladder = json.loads(ladder_path.read_text(encoding="utf-8"))
    posgate = json.loads(posgate_path.read_text(encoding="utf-8"))
    sft1_tok = json.loads(sft1_tok_path.read_text(encoding="utf-8"))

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
        prov = PROVISIONAL_FAMILIES.get(fam)
        pos_scored, pos_att = (int(x) for x in str(pd["edit_coverage"]).split("/"))
        pos_bench = prov["benchmark"] if prov else int(sft1_r["per_family_meta"][fam]["n_benchmark"])
        if fam == "mrcr":
            pos_bench = 1196

        s1_meta = sft1_r["per_family_meta"][fam]
        s2_meta = sft2_b_r["per_family_meta"][fam]
        s3_meta = sft2_m_r["per_family_meta"][fam]
        rl_meta = rl200_r["per_family_meta"][fam]
        ad_meta = armd_r["per_family_meta"][fam]

        # Per-family mean completion tokens per response (measured from eval records)
        tok_s1 = float(sft1_tok["families"][fam]["sft1"]["mean_tokens"])
        tok_s2 = float(pd["vs_bf16"]["tokens"]["base_total"]) / float(pd["vs_bf16"]["n_paired"])
        tok_s3 = float(pd["vs_mxfp8_tool7200"]["tokens"]["base_total"]) / float(pd["vs_mxfp8_tool7200"]["n_paired"])
        tok_s4 = float(pd["vs_mxfp8_tool7200"]["tokens"]["edit_total"]) / float(pd["vs_mxfp8_tool7200"]["n_paired"])

        rows.append(
            {
                "family": fam,
                "category": "agent" if fam in AGENT_6 else "chat",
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
                "tok_sft1": tok_s1,
                "tok_sft2_bf16": tok_s2,
                "tok_sft2_mxfp8": tok_s3,
                "tok_posgate": tok_s4,
                "step1": _unpack_step(ld["step1_sft1_to_sft2_bf16"]),
                "step2": _unpack_step(ld["step2_sft2_bf16_to_mxfp8_7200"]),
                "step3": _unpack_step(pd["vs_mxfp8_tool7200"]),
                "rl_vs_sft1": _unpack_step(ld["sidecar_sft1_to_rl200"]),
                "rl_vs_sft2": _unpack_step(ld["sidecar_sft2_bf16_to_rl200"]),
                "armd_vs_mxfp8": _unpack_step(ld["mxfp8_7200_to_armd"]),
                "pos_vs_armd": _unpack_step(pd["vs_armd_mxfp8_tool7200"]),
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

    rows.sort(key=lambda r: r["step3"]["delta"], reverse=True)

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
                "sig_w": sum(1 for r in subset if r[k]["sig_dir"] > 0),
                "sig_l": sum(1 for r in subset if r[k]["sig_dir"] < 0),
            }

        t1 = sum(r["tok_sft1"] for r in subset) / n
        t2 = sum(r["tok_sft2_bf16"] for r in subset) / n
        t3 = sum(r["tok_sft2_mxfp8"] for r in subset) / n
        t4 = sum(r["tok_posgate"] for r in subset) / n
        return {
            "sft1": sum(r["sft1"] for r in subset) / n,
            "sft2_bf16": sum(r["sft2_bf16"] for r in subset) / n,
            "sft2_mxfp8": sum(r["sft2_mxfp8"] for r in subset) / n,
            "posgate": sum(r["posgate"] for r in subset) / n,
            "rl200": sum(r["rl200"] for r in subset) / n,
            "armd": sum(r["armd"] for r in subset) / n,
            "tok_sft1": t1,
            "tok_sft2_bf16": t2,
            "tok_sft2_mxfp8": t3,
            "tok_posgate": t4,
            "tok_step3_pct": 100.0 * (t4 - t3) / t3,
            "step1": _agg_step("step1"),
            "step2": _agg_step("step2"),
            "step3": _agg_step("step3"),
            "rl_vs_sft1": _agg_step("rl_vs_sft1"),
            "rl_vs_sft2": _agg_step("rl_vs_sft2"),
            "armd_vs_mxfp8": _agg_step("armd_vs_mxfp8"),
            "pos_vs_armd": _agg_step("pos_vs_armd"),
        }

    chat_rows = [r for r in rows if r["category"] == "chat"]
    agent_rows = [r for r in rows if r["category"] == "agent"]
    sealed20 = [r for r in rows if not r["provisional"]]

    lb23 = sorted(coord["leaderboard_ge15"], key=lambda x: x["mean_23_pct"], reverse=True)
    lb17 = sorted(coord["leaderboard_ge15"], key=lambda x: x["mean_chat17_pct"], reverse=True)
    all23 = _agg(rows)
    chat17 = _agg(chat_rows)

    return {
        "rows": rows,
        "all23": all23,
        "sealed20": _agg(sealed20),
        "chat17": chat17,
        "agent6": _agg(agent_rows),
        "est_rank_23": 1 + sum(1 for r in lb23 if r["mean_23_pct"] > all23["posgate"]),
        "est_rank_17": 1 + sum(1 for r in lb17 if r["mean_chat17_pct"] > chat17["posgate"]),
    }


def render_main_figure(data: dict, out_png: Path) -> None:
    """Two simple side-by-side panels over the same 4 stages:
    LEFT: 23-family mean score (4 bars, 4 values, 3 small step deltas; no arrows, no gridlines).
    RIGHT: 17 chat families mean completion tokens per response (4 bars, 4 values, 1 Step-3 callout; no gridlines).
    """
    a23 = data["all23"]
    c17 = data["chat17"]

    score_vals = [a23["sft1"], a23["sft2_bf16"], a23["sft2_mxfp8"], a23["posgate"]]
    score_deltas = [a23["step1"]["delta"], a23["step2"]["delta"], a23["step3"]["delta"]]

    tok_vals_k = [
        c17["tok_sft1"] / 1000.0,
        c17["tok_sft2_bf16"] / 1000.0,
        c17["tok_sft2_mxfp8"] / 1000.0,
        c17["tok_posgate"] / 1000.0,
    ]
    tok_step3_pct = c17["tok_step3_pct"]  # -34.5%

    labels = [
        "SFT1\n(BF16)",
        "SFT2\n(BF16)",
        "SFT2\n7,200 s +\nMXFP8",
        "posgate128\n7,200 s +\nMXFP8",
    ]
    colors = ["#93c5fd", "#60a5fa", "#2563eb", "#1e3a8a"]

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        }
    )

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(10.4, 3.85), dpi=220)
    fig.patch.set_facecolor("#ffffff")
    xs = np.arange(4)

    # --- LEFT PANEL: 23-family mean score ---
    ax_l.set_facecolor("#ffffff")
    ax_l.bar(xs, score_vals, width=0.56, color=colors, edgecolor="none")
    for x, v in zip(xs, score_vals):
        ax_l.text(x, v + 1.0, f"{v:.2f}%", ha="center", va="bottom", fontsize=9.6, fontweight="bold", color="#0f172a")
    for i, d in enumerate(score_deltas):
        mid_x = i + 0.5
        mid_y = max(score_vals[i], score_vals[i + 1]) + 5.2
        ax_l.text(mid_x, mid_y, fmt_delta(d), ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#1e40af")

    ax_l.set_xticks(xs)
    ax_l.set_xticklabels(labels, fontsize=8.4, color="#0f172a")
    ax_l.set_ylim(0, 62)
    ax_l.set_yticks(range(0, 61, 20))
    ax_l.set_yticklabels([f"{y}%" for y in range(0, 61, 20)], fontsize=8.6, color="#475569")
    ax_l.set_ylabel("Equal-weight mean (%)", fontsize=9.2, color="#0f172a", labelpad=6)
    ax_l.set_title("23-family mean score", fontsize=11.0, fontweight="bold", color="#0f172a", pad=10)

    # --- RIGHT PANEL: 17 chat families mean output tokens ---
    ax_r.set_facecolor("#ffffff")
    ax_r.bar(xs, tok_vals_k, width=0.56, color=colors, edgecolor="none")
    for x, v in zip(xs, tok_vals_k):
        ax_r.text(x, v + 0.85, f"{v:.1f}k", ha="center", va="bottom", fontsize=9.6, fontweight="bold", color="#0f172a")

    # Single callout: Step-3 token reduction (-34.5%)
    ax_r.text(
        2.5,
        max(tok_vals_k[2], tok_vals_k[3]) + 3.8,
        f"\u2212{abs(tok_step3_pct):.1f}%",
        ha="center",
        va="bottom",
        fontsize=10.2,
        fontweight="bold",
        color="#047857",
    )

    ax_r.set_xticks(xs)
    ax_r.set_xticklabels(labels, fontsize=8.4, color="#0f172a")
    ax_r.set_ylim(0, 46.5)
    ax_r.set_yticks(range(0, 41, 10))
    ax_r.set_yticklabels([f"{y}k" for y in range(0, 41, 10)], fontsize=8.6, color="#475569")
    ax_r.set_ylabel("Mean completion tokens", fontsize=9.2, color="#0f172a", labelpad=6)
    ax_r.set_title("Chat families (17): tokens per response", fontsize=11.0, fontweight="bold", color="#0f172a", pad=10)

    for ax in (ax_l, ax_r):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#cbd5e1")
        ax.spines["bottom"].set_color("#94a3b8")
        ax.tick_params(axis="x", length=0, pad=6)
        ax.grid(False)

    # Single short footnote right-aligned beneath right panel so zero clipping
    fig.text(
        0.985,
        0.015,
        "Right panel excludes agent benchmarks: their token counts cover whole multi-turn sessions and depend on the time limit.",
        ha="right",
        va="bottom",
        fontsize=7.4,
        color="#475569",
        style="italic",
    )

    plt.subplots_adjust(left=0.07, right=0.985, top=0.88, bottom=0.23, wspace=0.24)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def render_step3_figure(data: dict, out_png: Path) -> None:
    """One clean secondary figure: per-family paired delta for Step 3 only (no *, no †, no n= clutter)."""
    rows = data["rows"]  # sorted by step3 delta descending
    labels = [r["family"] for r in rows]
    vals = [r["step3"]["delta"] for r in rows]
    colors = []
    for r, d in zip(rows, vals):
        if d >= 0:
            colors.append("#1d4ed8" if r["step3"]["sig"] else "#93c5fd")
        else:
            colors.append("#be123c" if r["step3"]["sig"] else "#fca5a5")

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        }
    )

    fig, ax = plt.subplots(figsize=(8.4, 6.9), dpi=220)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    ys = np.arange(len(rows))
    ax.barh(ys, vals, height=0.68, color=colors, edgecolor="none", zorder=3)
    ax.axvline(0.0, color="#64748b", linewidth=1.0, zorder=4)

    for y, v in zip(ys, vals):
        sign = "+" if v >= 0 else "\u2212"
        rounded_1 = math.floor(abs(v) * 10.0 + 0.5) / 10.0
        if v >= 0:
            ax.text(v + 0.45, y, f"{sign}{rounded_1:.1f}", va="center", ha="left", fontsize=8.4, color="#0f172a")
        else:
            ax.text(v - 0.45, y, f"{sign}{rounded_1:.1f}", va="center", ha="right", fontsize=8.4, color="#0f172a")

    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=8.9, color="#1e293b")
    ax.invert_yaxis()
    ax.set_xlim(-5.5, 25.5)
    ax.set_xlabel("Gain from posgate128 (percentage points)", fontsize=9.4, color="#0f172a", labelpad=8)
    ax.set_title("Per-family gain from posgate128", fontsize=11.0, fontweight="bold", color="#0f172a", pad=10)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#94a3b8")
    ax.tick_params(axis="y", length=0, pad=6)
    ax.grid(False)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def render_html(data: dict, commit_sha: str) -> str:
    rows = data["rows"]
    a23 = data["all23"]
    s20 = data["sealed20"]
    c17 = data["chat17"]
    g6 = data["agent6"]
    arc_r = next(r for r in rows if r["family"] == "arc-agi-2")
    tb2_r = next(r for r in rows if r["family"] == "tb2")
    ot_r = next(r for r in rows if r["family"] == "ot-tblite")

    # Plain per-family rows (4 scores + posgate128 gain only; ‡ for provisional, † for arc-agi-2)
    fam_trs = []
    for r in rows:
        name = html.escape(r["family"])
        if r["family"] == "arc-agi-2":
            name += "<sup>&dagger;</sup>"
        if r["provisional"]:
            name += "<sup>&ddagger;</sup>"
        st3 = r["step3"]
        star3 = "*" if st3["sig"] else ""
        fam_trs.append(
            f"""<tr>
              <td>{name}</td>
              <td class="num">{fmt_pct(r['sft1'])}</td>
              <td class="num">{fmt_pct(r['sft2_bf16'])}</td>
              <td class="num">{fmt_pct(r['sft2_mxfp8'])}</td>
              <td class="num"><strong>{fmt_pct(r['posgate'])}</strong></td>
              <td class="num"><strong>{fmt_delta(st3['delta'])}{star3}</strong> <span class="muted">({st3['wins']}W/{st3['losses']}L, {fmt_p_html(st3['p'])})</span></td>
            </tr>"""
        )

    # All 23 per-family S3 receipts inside ONE outer <details> (C8)
    receipt_items = []
    m_labels = [
        ("sft1", "SFT1"),
        ("sft2_bf16", "SFT2 BF16"),
        ("sft2_mxfp8", "SFT2 7200+MXFP8"),
        ("posgate", "posgate128"),
        ("rl200", "RL200"),
        ("armd", "Earlier static fix"),
    ]
    for fam in ALL_23:
        r = next(x for x in rows if x["family"] == fam)
        links = " &middot; ".join(
            f'<a href="{html.escape(filer_url(r["uris"][mk]))}" target="_blank" rel="noopener" title="{html.escape(r["uris"][mk])}">{html.escape(ml)}</a>'
            for mk, ml in m_labels
        )
        uris = "<br>".join(
            f'<span class="muted">{html.escape(ml)}:</span> <code class="uri">{html.escape(r["uris"][mk])}</code>'
            for mk, ml in m_labels
        )
        receipt_items.append(
            f'<li><strong>{html.escape(fam)}</strong> ({links})<div class="uri-block">{uris}</div></li>'
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Mochi 535B posgate128 — December Policy Results</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
      color: #0f172a;
      background: #ffffff;
      line-height: 1.52;
      font-size: 15px;
    }}
    main {{
      max-width: 900px;
      margin: 0 auto;
      padding: 24px 20px 52px;
    }}
    h1 {{
      margin: 0 0 6px;
      font-size: 25px;
      line-height: 1.2;
      letter-spacing: -0.01em;
    }}
    .lead {{
      margin: 0 0 14px;
      color: #334155;
      max-width: 76ch;
    }}
    .fig {{
      margin: 10px 0 14px;
      text-align: center;
    }}
    .fig img {{
      max-width: 100%;
      height: auto;
      display: block;
      margin: 0 auto;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13.5px;
      font-variant-numeric: tabular-nums;
      margin: 10px 0 6px;
    }}
    th, td {{
      padding: 6px 8px;
      border-bottom: 1px solid #e2e8f0;
      text-align: left;
      vertical-align: top;
    }}
    th {{
      border-bottom: 2px solid #cbd5e1;
      font-weight: 600;
      color: #1e293b;
      background: #f8fafc;
    }}
    td.num, th.num {{ text-align: right; white-space: nowrap; }}
    .table-scroll {{ overflow-x: auto; }}
    .muted {{ color: #64748b; font-size: 12px; }}
    .note {{ color: #475569; font-size: 12.5px; margin: 4px 0 14px; }}
    ul.takeaways {{
      margin: 10px 0 20px;
      padding-left: 20px;
      max-width: 76ch;
    }}
    ul.takeaways li {{ margin-bottom: 6px; }}
    details.section {{
      border-top: 1px solid #e2e8f0;
      padding: 11px 0;
    }}
    details.section:last-of-type {{
      border-bottom: 1px solid #e2e8f0;
    }}
    details.section > summary {{
      cursor: pointer;
      font-size: 15.5px;
      font-weight: 600;
      color: #0f172a;
    }}
    details.section > div {{
      margin-top: 10px;
    }}
    details.nested {{
      margin-top: 10px;
    }}
    details.nested > summary {{
      cursor: pointer;
      font-size: 14px;
      font-weight: 600;
      color: #1d4ed8;
    }}
    ul.receipts {{
      margin: 8px 0 0;
      padding-left: 18px;
      font-size: 12.5px;
    }}
    ul.receipts li {{ margin-bottom: 8px; }}
    .uri-block {{ margin-top: 2px; line-height: 1.4; }}
    p {{ margin: 0 0 10px; max-width: 74ch; }}
    code {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-size: 12px;
      background: #f1f5f9;
      padding: 1px 4px;
      border-radius: 3px;
    }}
    code.uri {{
      font-size: 10.5px;
      word-break: break-all;
    }}
    a {{ color: #1d4ed8; text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
  </style>
</head>
<body>
  <main>
    <h1>Mochi 535B <code>posgate128</code></h1>
    <p class="lead">
      <strong><code>posgate128</code></strong> is an inference-time loop fix on Mochi SFT2 (a 3-head weight edit plus a position-gated runtime hook, with no retraining) that lifts the 23-benchmark December-policy mean from <strong>{fmt_pct(a23['sft2_mxfp8'])}</strong> to <strong>{fmt_pct(a23['posgate'])}</strong> while cutting chat response length by a third.
    </p>

    <div class="fig">
      <img src="./main_figure.png" alt="Two-panel bar chart: left shows 23-family mean score rising from 37.35% to 50.67%; right shows 17-chat mean completion tokens dropping 34.5% from 37.6k to 24.6k">
    </div>

    <div class="table-scroll">
      <table>
        <thead>
          <tr>
            <th>Stage</th>
            <th>What changed</th>
            <th class="num">23-family mean</th>
            <th class="num">&Delta; vs. previous (p)</th>
            <th class="num">Mean output tokens (chat)</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>1. SFT1 (step 400407)</td>
            <td>Baseline (BF16, original clock)</td>
            <td class="num">{fmt_pct(a23['sft1'])}</td>
            <td class="num">&mdash;</td>
            <td class="num">{fmt_k(c17['tok_sft1'])}</td>
          </tr>
          <tr>
            <td>2. SFT2 (step 404731)</td>
            <td>Training checkpoint only (same BF16 protocol)</td>
            <td class="num">{fmt_pct(a23['sft2_bf16'])}</td>
            <td class="num">{fmt_delta(a23['step1']['delta'])} ({fmt_p_html(a23['step1']['p_pooled'])})</td>
            <td class="num">{fmt_k(c17['tok_sft2_bf16'])}</td>
          </tr>
          <tr>
            <td>3. SFT2 @ 7,200 s + MXFP8</td>
            <td>Eval protocol only (7,200 s tool clock, 8-bit expert weights, speculative decoding, session routing)</td>
            <td class="num">{fmt_pct(a23['sft2_mxfp8'])}</td>
            <td class="num">{fmt_delta(a23['step2']['delta'])} ({fmt_p_html(a23['step2']['p_pooled'])})</td>
            <td class="num">{fmt_k(c17['tok_sft2_mxfp8'])}</td>
          </tr>
          <tr>
            <td><strong>4. posgate128 @ 7,200 s + MXFP8</strong></td>
            <td><strong>Inference-time loop fix (weight edit + runtime hook, no retraining)</strong></td>
            <td class="num"><strong>{fmt_pct(a23['posgate'])}</strong></td>
            <td class="num"><strong>{fmt_delta(a23['step3']['delta'])} ({fmt_p_html(a23['step3']['p_pooled'])})</strong></td>
            <td class="num"><strong>{fmt_k(c17['tok_posgate'])} (&minus;{abs(c17['tok_step3_pct']):.1f}%)</strong></td>
          </tr>
        </tbody>
      </table>
    </div>
    <p class="note">
      &Delta; = mean paired difference on shared items; <em>p</em> from a paired sign test. Token counts are per-family means averaged equally across the 17 chat benchmarks.
    </p>

    <ul class="takeaways">
      <li>
        <strong>Score:</strong> Under the same 7,200 s + MXFP8 protocol, <code>posgate128</code> adds <strong>{fmt_delta(a23['step3']['delta'])}</strong> ({fmt_p_html(a23['step3']['p_pooled'])}), with {a23['step3']['sig_w']} significant family wins and {a23['step3']['sig_l']} significant losses ({fmt_delta(c17['step3']['delta'])} on the 17 chat benchmarks, {fmt_delta(g6['step3']['delta'])} on the 6 agent benchmarks).
      </li>
      <li>
        <strong>Tokens:</strong> <code>posgate128</code> also writes about a third fewer tokens per answer on the 17 chat benchmarks ({fmt_k(c17['tok_sft2_mxfp8'])} &rarr; {fmt_k(c17['tok_posgate'])}, <strong>&minus;{abs(c17['tok_step3_pct']):.1f}%</strong>).
      </li>
      <li>
        <strong>Rank &amp; seal state:</strong> Would rank <strong>{data['est_rank_23']}th of 22</strong> on the December leaderboard (<strong>{data['est_rank_17']}th</strong> on the 17 chat benchmarks). Sealed 2026-12-31 12:50 EST with 20 of 23 families complete ({fmt_pct(s20['posgate'])} mean) and 3 agent families provisional above 90% coverage (<code>tb2</code> 242/267, <code>ot-tblite</code> 284/300, <code>swebench-science</code> 116/118); the <code>SFT1 @ 7,200 s</code> H100 run is excluded.
      </li>
    </ul>

    <details class="section">
      <summary>Per-family results (23 benchmarks)</summary>
      <div>
        <div class="fig">
          <img src="./step3_deltas.png" alt="Horizontal bar chart of per-family gain from posgate128 over unpatched SFT2 at 7200s + MXFP8">
        </div>
        <p class="note" style="text-align:center;">
          Dark blue bars mark benchmarks whose 95% bootstrap confidence interval excludes zero.
        </p>
        <div class="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Benchmark</th>
                <th class="num">SFT1</th>
                <th class="num">SFT2</th>
                <th class="num">SFT2 7200+MXFP8</th>
                <th class="num">posgate128</th>
                <th class="num">posgate128 gain (W/L, p)</th>
              </tr>
            </thead>
            <tbody>
              {''.join(fam_trs)}
            </tbody>
          </table>
        </div>
        <p class="note">
          Sorted by <code>posgate128</code> paired gain; asterisks (*) mark 95% bootstrap CIs excluding zero.
          <sup>&ddagger;</sup>Provisional at 12:50 EST: <code>tb2</code> (242/267 scored, 264 attempted), <code>ot-tblite</code> (284/300), <code>swebench-science</code> (116/118); Stage 3 was also incomplete on <code>tb2</code> (242/267) and <code>ot-tblite</code> (287/300).
          <sup>&dagger;</sup><code>arc-agi-2</code> scores use <code>pass@2</code> (SFT1 {fmt_pct(arc_r['sft1'])}, SFT2 {fmt_pct(arc_r['sft2_bf16'])}, Stage 3 {fmt_pct(arc_r['sft2_mxfp8'])}, <code>posgate128</code> {fmt_pct(arc_r['posgate'])}); paired gain uses trial accuracy on 334 shared trials.
        </p>
      </div>
    </details>

    <details class="section">
      <summary>Sidecars: RL200 and earlier static loop fix</summary>
      <div>
        <div class="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Model (protocol)</th>
                <th class="num">23-fam</th>
                <th class="num">17 chat</th>
                <th class="num">6 agent</th>
                <th>Summary</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>RL200</strong> (BF16 original)</td>
                <td class="num">{fmt_pct(a23['rl200'])}</td>
                <td class="num">{fmt_pct(c17['rl200'])}</td>
                <td class="num">{fmt_pct(g6['rl200'])}</td>
                <td>Branches directly from SFT1 via RL under the original BF16 protocol ({fmt_delta(a23['rl_vs_sft1']['delta'])} paired vs. SFT1, {fmt_p_html(a23['rl_vs_sft1']['p_pooled'])}; {fmt_delta(a23['rl_vs_sft2']['delta'])} vs. SFT2 BF16).</td>
              </tr>
              <tr>
                <td><strong>Earlier static 6-head loop fix</strong> (7,200 s + MXFP8)</td>
                <td class="num">{fmt_pct(a23['armd'])}</td>
                <td class="num">{fmt_pct(c17['armd'])}</td>
                <td class="num">{fmt_pct(g6['armd'])}</td>
                <td>An earlier static weight edit ({fmt_delta(a23['armd_vs_mxfp8']['delta'])} over Stage 3) that <code>posgate128</code> beats by {fmt_delta(a23['pos_vs_armd']['delta'])} paired ({a23['pos_vs_armd']['wins']:,}W/{a23['pos_vs_armd']['losses']:,}L, {fmt_p_html(a23['pos_vs_armd']['p_pooled'])}).</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </details>

    <details class="section">
      <summary>What <code>posgate128</code> changes</summary>
      <div>
        <p>
          Unmodified SFT2 often falls into repetition loops that run to the end of its context window.
          <code>posgate128</code> fixes this without retraining: a small weight edit to 3 attention heads, plus a runtime hook that steps in only when a loop starts.
          Both parts stay off for the first 128 tokens, so short answers are unchanged.
        </p>
      </div>
    </details>

    <details class="section">
      <summary>Protocol caveats</summary>
      <div>
        <ul>
          <li><strong>Step 2 protocol bundle:</strong> Stage 3 changes four serving settings together (7,200 s tool clock, 8-bit expert weights, speculative decoding, and session routing); the 17 chat benchmarks barely moved ({fmt_delta(c17['step2']['delta'])}), so the {fmt_delta(g6['step2']['delta'])} agent gain comes mainly from the tool clock and session routing.</li>
          <li><strong>Strongest confound on <code>tb2</code>:</strong> Switching from the original wall clock to the 7,200 s tool clock lifted unpatched SFT2 by {fmt_delta(tb2_r['step2']['delta'])} on <code>tb2</code> ({fmt_delta(ot_r['step2']['delta'])} on <code>ot-tblite</code>), so cross-clock agent gains over SFT1 or RL200 cannot be attributed to model weights or <code>posgate128</code>.</li>
          <li><strong>Step 3 sandbox timeout (agents only):</strong> <code>posgate128</code> used a 300 s sandbox output-collection timeout while Stage 3 used 60 s (leaving Stage 3 incomplete on <code>tb2</code> 242/267 and <code>ot-tblite</code> 287/300), whereas the 17 chat benchmarks match exactly.</li>
          <li><strong>Provisional families:</strong> Three <code>posgate128</code> agent benchmarks were sealed above 90% coverage before final retries finished: <code>tb2</code> (242/267 scored, 264 attempted), <code>ot-tblite</code> (284/300), and <code>swebench-science</code> (116/118).</li>
        </ul>
      </div>
    </details>

    <details class="section">
      <summary>Links &amp; receipts</summary>
      <div>
        <ul>
          <li><strong>Hugging Face model (private):</strong> <a href="https://huggingface.co/open-athena/mochi-sft2-step404731-armH3-orth/tree/1dff08c78994ff4e8356db30ebcd9a3070bcb625" target="_blank" rel="noopener"><code>open-athena/mochi-sft2-step404731-armH3-orth</code></a> @ <code>1dff08c78994</code> (private repository; visibility unchanged).</li>
          <li><strong>Logbook &amp; code:</strong> <a href="https://github.com/marin-community/marin-logbooks/issues/203" target="_blank" rel="noopener">marin-community/marin-logbooks#203</a> &middot; branch <code>codex/203-loop-regress</code> @ commit <code>{html.escape(commit_sha)}</code>.</li>
          <li><strong>Paired evidence JSONs:</strong>
            <a href="{html.escape(filer_url('s3://marin-us-east-02a/marin/experiments/mochi-loop-v2/regressions/ladder_steps_paired_02a.json'))}" target="_blank" rel="noopener">Stages 1&ndash;3 &amp; sidecars (Filer)</a> &middot;
            <a href="{html.escape(filer_url('s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/regressions/posgate128_pass36.json'))}" target="_blank" rel="noopener">Stage 4 posgate128 (Filer)</a> &middot;
            <a href="{html.escape(filer_url('s3://marin-us-east-02a/marin/experiments/mochi-loop-v2/regressions/sft1_rl200_tokens_02a.json'))}" target="_blank" rel="noopener">SFT1 tokens (Filer)</a>.
          </li>
        </ul>
        <details class="nested">
          <summary>S3 receipts (23 benchmarks)</summary>
          <ul class="receipts">
            {''.join(receipt_items)}
          </ul>
        </details>
      </div>
    </details>
  </main>
</body>
</html>
"""


def assert_clean_public_html(html_text: str) -> None:
    for pat in PII_FORBIDDEN_PATTERNS:
        m = pat.search(html_text)
        if m:
            raise ValueError(f"Public-page hygiene check FAILED on pattern {pat.pattern!r}: matched {m.group(0)!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build v2 minimalist public Marina report for posgate128.")
    parser.add_argument("--coord-json", default="logbooks/203-loop-regress/evidence/coord_1110_dec2026_ranking.json")
    parser.add_argument("--ladder-json", default="logbooks/203-loop-regress/evidence/ladder_steps_paired_02a.json")
    parser.add_argument("--posgate-json", default="logbooks/203-loop-regress/evidence/posgate128_pass36.json")
    parser.add_argument("--sft1-tokens-json", default="logbooks/203-loop-regress/evidence/sft1_rl200_tokens_02a.json")
    parser.add_argument("--out-dir", default="/Users/benfeuer/Documents/experiments/active/loop-regress/marina-posgate128-report")
    parser.add_argument("--commit-sha", default="b67a32ab4b5")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    dist_dir = out_dir / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    stale = dist_dir / "delta_heatmap.png"
    if stale.exists():
        stale.unlink()

    data = load_data(
        Path(args.coord_json),
        Path(args.ladder_json),
        Path(args.posgate_json),
        Path(args.sft1_tokens_json),
    )
    render_main_figure(data, dist_dir / "main_figure.png")
    render_step3_figure(data, dist_dir / "step3_deltas.png")

    html_text = render_html(data, args.commit_sha)
    assert_clean_public_html(html_text)
    (dist_dir / "index.html").write_text(html_text, encoding="utf-8")

    applet_toml = (
        'title = "Mochi 535B posgate128 — December Policy Results"\n'
        'description = "Concise 4-stage ladder (score + chat tokens) for SFT1 -> SFT2 -> SFT2 @ 7,200 s + MXFP8 -> posgate128."\n'
    )
    (out_dir / "applet.toml").write_text(applet_toml, encoding="utf-8")

    print(f"Built v2 minimalist Marina app (with token panel) in {out_dir}")
    print(f"  HTML size: {len(html_text):,} bytes")
    print(
        f"  Chat-17 tokens/resp: {data['chat17']['tok_sft1']:,.0f} -> {data['chat17']['tok_sft2_bf16']:,.0f} "
        f"-> {data['chat17']['tok_sft2_mxfp8']:,.0f} -> {data['chat17']['tok_posgate']:,.0f} ({data['chat17']['tok_step3_pct']:+.1f}%)"
    )
    print("  PII/script hygiene check: PASSED (0 matches)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
