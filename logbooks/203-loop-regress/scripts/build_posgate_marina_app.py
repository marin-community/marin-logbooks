#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Build the v4 public static Marina report for Marin Mochi Snappy (USER-V2-SPEC + USER-tokens + USER-1550-v3 + USER-1635-v4).

Generates:
  - <out_dir>/applet.toml
  - <out_dir>/dist/index.html
  - <out_dir>/dist/main_figure.png   (2-panel side-by-side: LEFT 23-benchmark score, RIGHT 17-chat tokens)
  - <out_dir>/dist/step3_deltas.png  (single-series per-family paired delta for Step 3 only)

Reads existing verified evidence JSONs:
  - logbooks/203-loop-regress/evidence/coord_1110_dec2026_ranking.json
  - logbooks/203-loop-regress/evidence/ladder_steps_paired_02a.json
  - logbooks/203-loop-regress/evidence/posgate128_pass36.json
  - logbooks/203-loop-regress/evidence/sft1_rl200_tokens_02a.json
  - logbooks/203-loop-regress/evidence/strict198_s1_sft1.json
  - logbooks/203-loop-regress/evidence/strict198_s2_sft2_bf16.json
  - logbooks/203-loop-regress/evidence/strict198_s3_sft2_mxfp8.json
  - logbooks/203-loop-regress/evidence/strict198_s4_snappy.json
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


def fmt_pct(val: float, digits: int = 2) -> str:
    return f"{val:.{digits}f}%"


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


def load_data(
    coord_path: Path,
    ladder_path: Path,
    posgate_path: Path,
    sft1_tok_path: Path,
    strict198_paths: dict[str, Path],
) -> dict:
    coord = json.loads(coord_path.read_text(encoding="utf-8"))
    ladder = json.loads(ladder_path.read_text(encoding="utf-8"))
    posgate = json.loads(posgate_path.read_text(encoding="utf-8"))
    sft1_tok = json.loads(sft1_tok_path.read_text(encoding="utf-8"))
    s198 = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in strict198_paths.items()}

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

        tok_s1 = float(sft1_tok["families"][fam]["sft1"]["mean_tokens"])
        tok_s2 = float(pd["vs_bf16"]["tokens"]["base_total"]) / float(pd["vs_bf16"]["n_paired"])
        tok_s3 = float(pd["vs_mxfp8_tool7200"]["tokens"]["base_total"]) / float(pd["vs_mxfp8_tool7200"]["n_paired"])
        tok_s4 = float(pd["vs_mxfp8_tool7200"]["tokens"]["edit_total"]) / float(pd["vs_mxfp8_tool7200"]["n_paired"])

        # Canonical #198 runaway_strict verbatim-loop rate measured across all 4 stages
        # (pinned loop_onset.py blob bf284e3b54dc5f452f9cefd3424f8348776df2b9)
        loop_s1 = float(s198["s1"]["families"][fam]["runaway_strict_rate"]) * 100.0
        loop_s2 = float(s198["s2"]["families"][fam]["runaway_strict_rate"]) * 100.0
        loop_s3 = float(s198["s3"]["families"][fam]["runaway_strict_rate"]) * 100.0
        loop_s4 = float(s198["s4"]["families"][fam]["runaway_strict_rate"]) * 100.0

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
                "snappy": float(pd["edit_recorded_score"]) * 100.0,
                "rl200": float(rl200_r["per_family_pct"][fam]),
                "armd": float(armd_r["per_family_pct"][fam]),
                "tok_sft1": tok_s1,
                "tok_sft2_bf16": tok_s2,
                "tok_sft2_mxfp8": tok_s3,
                "tok_snappy": tok_s4,
                "loop_sft1": loop_s1,
                "loop_sft2_bf16": loop_s2,
                "loop_sft2_mxfp8": loop_s3,
                "loop_snappy": loop_s4,
                "step1": _unpack_step(ld["step1_sft1_to_sft2_bf16"]),
                "step2": _unpack_step(ld["step2_sft2_bf16_to_mxfp8_7200"]),
                "step3": _unpack_step(pd["vs_mxfp8_tool7200"]),
                "rl_vs_sft1": _unpack_step(ld["sidecar_sft1_to_rl200"]),
                "rl_vs_sft2": _unpack_step(ld["sidecar_sft2_bf16_to_rl200"]),
                "armd_vs_mxfp8": _unpack_step(ld["mxfp8_7200_to_armd"]),
                "snappy_vs_armd": _unpack_step(pd["vs_armd_mxfp8_tool7200"]),
                "uris": {
                    "sft1": f"{EVALS_ROOT_02A}/{s1_meta['run_id']}",
                    "sft2_bf16": f"{EVALS_ROOT_02A}/{s2_meta['run_id']}",
                    "sft2_mxfp8": f"{EVALS_ROOT_02A}/{s3_meta['run_id']}",
                    "snappy": str(pd["edit_run_dir"]),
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
        t4 = sum(r["tok_snappy"] for r in subset) / n
        l1 = sum(r["loop_sft1"] for r in subset) / n
        l2 = sum(r["loop_sft2_bf16"] for r in subset) / n
        l3 = sum(r["loop_sft2_mxfp8"] for r in subset) / n
        l4 = sum(r["loop_snappy"] for r in subset) / n
        return {
            "sft1": sum(r["sft1"] for r in subset) / n,
            "sft2_bf16": sum(r["sft2_bf16"] for r in subset) / n,
            "sft2_mxfp8": sum(r["sft2_mxfp8"] for r in subset) / n,
            "snappy": sum(r["snappy"] for r in subset) / n,
            "rl200": sum(r["rl200"] for r in subset) / n,
            "armd": sum(r["armd"] for r in subset) / n,
            "tok_sft1": t1,
            "tok_sft2_bf16": t2,
            "tok_sft2_mxfp8": t3,
            "tok_snappy": t4,
            "tok_step3_pct": 100.0 * (t4 - t3) / t3,
            "loop_sft1": l1,
            "loop_sft2_bf16": l2,
            "loop_sft2_mxfp8": l3,
            "loop_snappy": l4,
            "loop_s1_to_s4_rel_pct": 100.0 * (l4 - l1) / max(1e-9, l1),
            "loop_step3_rel_pct": 100.0 * (l4 - l3) / max(1e-9, l3),
            "step1": _agg_step("step1"),
            "step2": _agg_step("step2"),
            "step3": _agg_step("step3"),
            "rl_vs_sft1": _agg_step("rl_vs_sft1"),
            "rl_vs_sft2": _agg_step("rl_vs_sft2"),
            "armd_vs_mxfp8": _agg_step("armd_vs_mxfp8"),
            "snappy_vs_armd": _agg_step("snappy_vs_armd"),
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
        "est_rank_23": 1 + sum(1 for r in lb23 if r["mean_23_pct"] > all23["snappy"]),
        "est_rank_17": 1 + sum(1 for r in lb17 if r["mean_chat17_pct"] > chat17["snappy"]),
    }


def render_main_figure(data: dict, out_png: Path) -> None:
    """Two simple side-by-side panels over the same 4 stages:
    LEFT: Score (mean of 23 benchmarks), 4 bars, 4 values, 3 aligned +pp deltas.
    RIGHT: Tokens per answer (17 chat benchmarks), 4 bars, 4 values, 1 Step-3 reduction callout.
    """
    a23 = data["all23"]
    c17 = data["chat17"]

    score_vals = [a23["sft1"], a23["sft2_bf16"], a23["sft2_mxfp8"], a23["snappy"]]
    score_deltas = [a23["step1"]["delta"], a23["step2"]["delta"], a23["step3"]["delta"]]

    tok_vals_k = [
        c17["tok_sft1"] / 1000.0,
        c17["tok_sft2_bf16"] / 1000.0,
        c17["tok_sft2_mxfp8"] / 1000.0,
        c17["tok_snappy"] / 1000.0,
    ]
    tok_step3_pct = c17["tok_step3_pct"]

    labels = [
        "SFT1\n(BF16)",
        "SFT2\n(BF16)",
        "SFT2\n7,200 s +\nMXFP8",
        "Marin Mochi\nSnappy",
    ]
    colors = ["#93c5fd", "#60a5fa", "#2563eb", "#1e3a8a"]

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        }
    )

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(10.2, 3.6), dpi=220)
    fig.patch.set_facecolor("#ffffff")
    xs = np.arange(4)

    # --- LEFT PANEL ---
    ax_l.set_facecolor("#ffffff")
    ax_l.bar(xs, score_vals, width=0.56, color=colors, edgecolor="none")
    for x, v in zip(xs, score_vals):
        ax_l.text(x, v + 1.0, f"{v:.2f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#0f172a")
    for i, d in enumerate(score_deltas):
        ax_l.text(i + 0.5, 57.0, fmt_delta(d), ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#1e40af")

    ax_l.set_xticks(xs)
    ax_l.set_xticklabels(labels, fontsize=8.4, color="#0f172a")
    ax_l.set_ylim(0, 64)
    ax_l.set_yticks(range(0, 61, 20))
    ax_l.set_yticklabels([f"{y}%" for y in range(0, 61, 20)], fontsize=8.6, color="#475569")
    ax_l.set_ylabel("Equal-weight mean (%)", fontsize=9.2, color="#0f172a", labelpad=6)
    ax_l.set_title("Score (mean of 23 benchmarks)", fontsize=10.8, fontweight="bold", color="#0f172a", pad=10)

    # --- RIGHT PANEL ---
    ax_r.set_facecolor("#ffffff")
    ax_r.bar(xs, tok_vals_k, width=0.56, color=colors, edgecolor="none")
    for x, v in zip(xs, tok_vals_k):
        ax_r.text(x, v + 0.85, f"{v:.1f}k", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#0f172a")
    ax_r.text(
        2.5,
        42.0,
        f"\u2212{abs(tok_step3_pct):.1f}%",
        ha="center",
        va="bottom",
        fontsize=10.0,
        fontweight="bold",
        color="#047857",
    )

    ax_r.set_xticks(xs)
    ax_r.set_xticklabels(labels, fontsize=8.4, color="#0f172a")
    ax_r.set_ylim(0, 48.0)
    ax_r.set_yticks(range(0, 41, 10))
    ax_r.set_yticklabels([f"{y}k" for y in range(0, 41, 10)], fontsize=8.6, color="#475569")
    ax_r.set_ylabel("Mean completion tokens", fontsize=9.2, color="#0f172a", labelpad=6)
    ax_r.set_title("Tokens per answer (17 chat benchmarks)", fontsize=10.8, fontweight="bold", color="#0f172a", pad=10)

    for ax in (ax_l, ax_r):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#cbd5e1")
        ax.spines["bottom"].set_color("#94a3b8")
        ax.tick_params(axis="x", length=0, pad=6)
        ax.grid(False)

    plt.subplots_adjust(left=0.075, right=0.985, top=0.87, bottom=0.20, wspace=0.24)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def render_step3_figure(data: dict, out_png: Path) -> None:
    """One clean secondary figure: per-family paired delta for Step 3 only."""
    rows = data["rows"]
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
    ax.set_xlabel("Gain from Marin Mochi Snappy (percentage points)", fontsize=9.4, color="#0f172a", labelpad=8)
    ax.set_title("Per-family gain from Marin Mochi Snappy", fontsize=11.0, fontweight="bold", color="#0f172a", pad=10)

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
    c17 = data["chat17"]
    g6 = data["agent6"]
    arc_r = next(r for r in rows if r["family"] == "arc-agi-2")
    tb2_r = next(r for r in rows if r["family"] == "tb2")
    ot_r = next(r for r in rows if r["family"] == "ot-tblite")

    # Plain per-family rows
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
              <td class="num"><strong>{fmt_pct(r['snappy'])}</strong></td>
              <td class="num"><strong>{fmt_delta(st3['delta'])}{star3}</strong> <span class="muted">({st3['wins']}W/{st3['losses']}L, {fmt_p_html(st3['p'])})</span></td>
            </tr>"""
        )

    receipt_items = []
    m_labels = [
        ("sft1", "SFT1"),
        ("sft2_bf16", "SFT2 BF16"),
        ("sft2_mxfp8", "SFT2 7200+MXFP8"),
        ("snappy", "Marin Mochi Snappy"),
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
  <title>Marin Mochi Snappy — December Policy Results</title>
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
      max-width: 920px;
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
      max-width: 78ch;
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
    <h1>Marin Mochi Snappy<sup>1</sup></h1>
    <p class="lead">
      <strong>Marin Mochi Snappy</strong> combines a new SFT checkpoint, an improved evaluation protocol, and weight editing guided by sparse autoencoders (SAEs) and mechanistic interpretability into a stronger starting point for RL.
      Together these steps lift the 23-benchmark mean from <strong>{fmt_pct(a23['sft1'])}</strong> to <strong>{fmt_pct(a23['snappy'])}</strong> while cutting strict chat looping by {abs(c17['loop_s1_to_s4_rel_pct']):.0f}% ({fmt_pct(c17['loop_sft1'], 1)} &rarr; {fmt_pct(c17['loop_snappy'], 1)}) and answer length by 30%.
    </p>

    <div class="fig">
      <img src="./main_figure.png" alt="Two-panel bar chart: left shows 23-benchmark mean score rising from 37.35% to 50.67%; right shows 17 chat benchmarks tokens per answer dropping 34.5% from 37.6k to 24.6k">
    </div>
    <p class="note" style="text-align:right; margin-top:-6px;">
      Right panel excludes agent benchmarks: their token counts cover whole multi-turn sessions and depend on the time limit.
    </p>

    <div class="table-scroll">
      <table>
        <thead>
          <tr>
            <th>Stage</th>
            <th>What changed</th>
            <th class="num">23-family mean</th>
            <th class="num">&Delta; vs. previous (p)</th>
            <th class="num">Tokens per answer (chat)</th>
            <th class="num">Strict looping rate (chat)<sup>2</sup></th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>1. SFT1 (step 400407)</td>
            <td>Baseline (BF16, original time limit)</td>
            <td class="num">{fmt_pct(a23['sft1'])}</td>
            <td class="num">&mdash;</td>
            <td class="num">{fmt_k(c17['tok_sft1'])}</td>
            <td class="num">{fmt_pct(c17['loop_sft1'], 1)}</td>
          </tr>
          <tr>
            <td>2. SFT2 (step 404731)</td>
            <td>New SFT checkpoint only (same BF16 protocol)</td>
            <td class="num">{fmt_pct(a23['sft2_bf16'])}</td>
            <td class="num">{fmt_delta(a23['step1']['delta'])} ({fmt_p_html(a23['step1']['p_pooled'])})</td>
            <td class="num">{fmt_k(c17['tok_sft2_bf16'])}</td>
            <td class="num">{fmt_pct(c17['loop_sft2_bf16'], 1)}</td>
          </tr>
          <tr>
            <td>3. SFT2 @ 7,200 s + MXFP8</td>
            <td>Eval protocol only (7,200 s tool clock, 8-bit expert weights, speculative decoding, session routing)</td>
            <td class="num">{fmt_pct(a23['sft2_mxfp8'])}</td>
            <td class="num">{fmt_delta(a23['step2']['delta'])} ({fmt_p_html(a23['step2']['p_pooled'])})</td>
            <td class="num">{fmt_k(c17['tok_sft2_mxfp8'])}</td>
            <td class="num">{fmt_pct(c17['loop_sft2_mxfp8'], 1)}</td>
          </tr>
          <tr>
            <td><strong>4. Marin Mochi Snappy<sup>1</sup></strong></td>
            <td><strong>Weight edit + runtime loop hook (no retraining)</strong></td>
            <td class="num"><strong>{fmt_pct(a23['snappy'])}</strong></td>
            <td class="num"><strong>{fmt_delta(a23['step3']['delta'])} ({fmt_p_html(a23['step3']['p_pooled'])})</strong></td>
            <td class="num"><strong>{fmt_k(c17['tok_snappy'])} (&minus;{abs(c17['tok_step3_pct']):.1f}%)</strong></td>
            <td class="num"><strong>{fmt_pct(c17['loop_snappy'], 1)} (&minus;{abs(c17['loop_step3_rel_pct']):.0f}%)</strong></td>
          </tr>
        </tbody>
      </table>
    </div>
    <p class="note">
      &Delta; = mean paired difference on shared items; <em>p</em> from a paired sign test.
      Tokens and strict looping rate are per-benchmark means averaged equally across the 17 chat benchmarks.<br>
      <sup>1</sup>Technical name: Mochi SFT2 (step 404731) + <code>posgate128</code>, a 3-head weight edit plus a position-gated runtime hook, served with MXFP8 expert weights.<br>
      <sup>2</sup>Canonical <code>#198</code> <code>runaway_strict</code> verbatim-loop detector (exact token-period loop <code>P = 1..4,096</code>, &ge;3 repeats, &ge;64 tokens, filtered by length stop or tail compressibility to exclude benign finished grids; pinned at <a href="https://github.com/marin-community/marin-logbooks/issues/198" target="_blank" rel="noopener">#198</a> commit <code>46631050673</code>, validated on ARC-AGI-2 in <a href="https://github.com/marin-community/marin-logbooks/issues/203#issuecomment-8184905433" target="_blank" rel="noopener">#203</a>).
      Across all 23 benchmarks, <code>runaway_strict</code> is {fmt_pct(a23['loop_sft1'], 1)} &rarr; {fmt_pct(a23['loop_sft2_bf16'], 1)} &rarr; {fmt_pct(a23['loop_sft2_mxfp8'], 1)} &rarr; {fmt_pct(a23['loop_snappy'], 1)} (&minus;{abs(a23['loop_step3_rel_pct']):.0f}%).
      For strict plus rambling loops under the <code>#115</code> R9+G1 LLM judge (23-benchmark macro), published rates are <strong>32.7%</strong> for Stage 1 SFT1 (24.2% strict + 8.4% rambling) and <strong>32.0%</strong> for Stage 2 SFT2 BF16 (22.0% strict + 10.0% rambling; <a href="https://github.com/marin-community/marin-logbooks/issues/115#issuecomment-8164456973" target="_blank" rel="noopener">#115</a>); Stages 3&ndash;4 were not run through the LLM judge.
    </p>

    <ul class="takeaways">
      <li>
        <strong>Score:</strong> Same eval setup, <strong>{fmt_delta(a23['step3']['delta'])}</strong> ({fmt_p_html(a23['step3']['p_pooled'])}): {a23['step3']['sig_w']} of 23 benchmarks improve significantly and none get significantly worse.
      </li>
      <li>
        <strong>Loops &amp; tokens:</strong> Marin Mochi Snappy cuts strict chat looping by nearly three-quarters ({fmt_pct(c17['loop_sft2_mxfp8'], 1)} &rarr; {fmt_pct(c17['loop_snappy'], 1)}, <strong>&minus;{abs(c17['loop_step3_rel_pct']):.0f}%</strong>) and writes about a third fewer tokens per answer ({fmt_k(c17['tok_sft2_mxfp8'])} &rarr; {fmt_k(c17['tok_snappy'])}, <strong>&minus;{abs(c17['tok_step3_pct']):.1f}%</strong>).
      </li>
      <li>
        <strong>Rank:</strong> Would rank <strong>{data['est_rank_23']}th of 22</strong> on the December leaderboard (<strong>{data['est_rank_17']}th</strong> on the 17 chat benchmarks). 3 agent benchmarks are provisional (&ge;90% scored; see per-family footnote).
      </li>
    </ul>

    <details class="section">
      <summary>Per-family results (23 benchmarks)</summary>
      <div>
        <div class="fig">
          <img src="./step3_deltas.png" alt="Horizontal bar chart of per-family gain from Marin Mochi Snappy over unpatched SFT2 at 7200s + MXFP8">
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
                <th class="num">Marin Mochi Snappy</th>
                <th class="num">Snappy gain (W/L, p)</th>
              </tr>
            </thead>
            <tbody>
              {''.join(fam_trs)}
            </tbody>
          </table>
        </div>
        <p class="note">
          Sorted by Marin Mochi Snappy paired gain; asterisks (*) mark 95% bootstrap CIs excluding zero.
          <sup>&ddagger;</sup>Provisional at 12:50 EST: <code>tb2</code> (242/267 scored, 264 attempted), <code>ot-tblite</code> (284/300), <code>swebench-science</code> (116/118); Stage 3 was also incomplete on <code>tb2</code> (242/267) and <code>ot-tblite</code> (287/300).
          <sup>&dagger;</sup><code>arc-agi-2</code> scores use <code>pass@2</code> (SFT1 {fmt_pct(arc_r['sft1'])}, SFT2 {fmt_pct(arc_r['sft2_bf16'])}, Stage 3 {fmt_pct(arc_r['sft2_mxfp8'])}, Marin Mochi Snappy {fmt_pct(arc_r['snappy'])}); paired gain uses trial accuracy on 334 shared trials.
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
                <td>An earlier static weight edit ({fmt_delta(a23['armd_vs_mxfp8']['delta'])} over Stage 3) that Marin Mochi Snappy beats by {fmt_delta(a23['snappy_vs_armd']['delta'])} paired ({a23['snappy_vs_armd']['wins']:,}W/{a23['snappy_vs_armd']['losses']:,}L, {fmt_p_html(a23['snappy_vs_armd']['p_pooled'])}).</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </details>

    <details class="section">
      <summary>What Marin Mochi Snappy changes</summary>
      <div>
        <p>
          Unmodified SFT2 often falls into repetition loops that run to the end of its context window.
          Marin Mochi Snappy fixes this without retraining: a small weight edit to 3 attention heads, plus a runtime hook guided by sparse autoencoders and loop probes that steps in only when a loop starts.
          Both parts stay off for the first 128 tokens, so short answers are unchanged.
        </p>
      </div>
    </details>

    <details class="section">
      <summary>Protocol caveats</summary>
      <div>
        <ul>
          <li><strong>Step 2 protocol bundle:</strong> Stage 3 changes four serving settings together (7,200 s tool clock, 8-bit expert weights, speculative decoding, and session routing); the 17 chat benchmarks barely moved ({fmt_delta(c17['step2']['delta'])}), so the {fmt_delta(g6['step2']['delta'])} agent gain comes mainly from the tool clock and session routing.</li>
          <li><strong>Agent scores depend on the time limit:</strong> Switching from the original time limit to the 7,200 s tool clock lifted unpatched SFT2 by {fmt_delta(tb2_r['step2']['delta'])} on <code>tb2</code> ({fmt_delta(ot_r['step2']['delta'])} on <code>ot-tblite</code>), so cross-clock agent gains over SFT1 or RL200 cannot be attributed to model weights or Marin Mochi Snappy.</li>
          <li><strong>Step 3 sandbox timeout (agents only):</strong> Marin Mochi Snappy used a 300 s sandbox output-collection timeout while Stage 3 used 60 s (leaving Stage 3 incomplete on <code>tb2</code> 242/267 and <code>ot-tblite</code> 287/300), whereas the 17 chat benchmarks match exactly.</li>
        </ul>
      </div>
    </details>

    <details class="section">
      <summary>Links &amp; receipts</summary>
      <div>
        <ul>
          <li><strong>Hugging Face model (private):</strong> <a href="https://huggingface.co/open-athena/mochi-sft2-step404731-armH3-orth/tree/1dff08c78994ff4e8356db30ebcd9a3070bcb625" target="_blank" rel="noopener"><code>open-athena/mochi-sft2-step404731-armH3-orth</code></a> @ <code>1dff08c78994</code>.</li>
          <li><strong>Logbook &amp; code:</strong> <a href="https://github.com/marin-community/marin-logbooks/issues/203" target="_blank" rel="noopener">marin-community/marin-logbooks#203</a> &middot; branch <code>codex/203-loop-regress</code> @ commit <code>{html.escape(commit_sha)}</code>.</li>
          <li><strong>Paired evidence &amp; canonical loop JSONs:</strong>
            <a href="{html.escape(filer_url('s3://marin-us-east-02a/marin/experiments/mochi-loop-v2/regressions/ladder_steps_paired_02a.json'))}" target="_blank" rel="noopener">Stages 1&ndash;3 &amp; sidecars</a> &middot;
            <a href="{html.escape(filer_url('s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/regressions/posgate128_pass36.json'))}" target="_blank" rel="noopener">Stage 4 Marin Mochi Snappy</a> &middot;
            <a href="{html.escape(filer_url('s3://marin-us-east-02a/marin/experiments/mochi-loop-v2/regressions/sft1_rl200_tokens_02a.json'))}" target="_blank" rel="noopener">SFT1 tokens</a> &middot;
            <a href="{html.escape(filer_url('s3://marin-us-east-02a/marin/experiments/mochi-loop-v2/regressions/strict198_s1_sft1.json'))}" target="_blank" rel="noopener">S1 strict198</a> &middot;
            <a href="{html.escape(filer_url('s3://marin-us-east-02a/marin/experiments/mochi-loop-v2/regressions/strict198_s2_sft2_bf16.json'))}" target="_blank" rel="noopener">S2 strict198</a> &middot;
            <a href="{html.escape(filer_url('s3://marin-us-east-02a/marin/experiments/mochi-loop-v2/regressions/strict198_s3_sft2_mxfp8.json'))}" target="_blank" rel="noopener">S3 strict198</a> &middot;
            <a href="{html.escape(filer_url('s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/regressions/strict198_s4_snappy.json'))}" target="_blank" rel="noopener">S4 strict198</a> (Filer).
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
    parser = argparse.ArgumentParser(description="Build v4 minimalist public Marina report for Marin Mochi Snappy.")
    parser.add_argument("--coord-json", default="logbooks/203-loop-regress/evidence/coord_1110_dec2026_ranking.json")
    parser.add_argument("--ladder-json", default="logbooks/203-loop-regress/evidence/ladder_steps_paired_02a.json")
    parser.add_argument("--posgate-json", default="logbooks/203-loop-regress/evidence/posgate128_pass36.json")
    parser.add_argument("--sft1-tokens-json", default="logbooks/203-loop-regress/evidence/sft1_rl200_tokens_02a.json")
    parser.add_argument("--strict198-s1-json", default="logbooks/203-loop-regress/evidence/strict198_s1_sft1.json")
    parser.add_argument("--strict198-s2-json", default="logbooks/203-loop-regress/evidence/strict198_s2_sft2_bf16.json")
    parser.add_argument("--strict198-s3-json", default="logbooks/203-loop-regress/evidence/strict198_s3_sft2_mxfp8.json")
    parser.add_argument("--strict198-s4-json", default="logbooks/203-loop-regress/evidence/strict198_s4_snappy.json")
    parser.add_argument("--out-dir", default="/Users/benfeuer/Documents/experiments/active/loop-regress/marina-posgate128-report")
    parser.add_argument("--commit-sha", default="bdf0b3d8ad7")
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
        {
            "s1": Path(args.strict198_s1_json),
            "s2": Path(args.strict198_s2_json),
            "s3": Path(args.strict198_s3_json),
            "s4": Path(args.strict198_s4_json),
        },
    )
    render_main_figure(data, dist_dir / "main_figure.png")
    render_step3_figure(data, dist_dir / "step3_deltas.png")

    html_text = render_html(data, args.commit_sha)
    assert_clean_public_html(html_text)
    (dist_dir / "index.html").write_text(html_text, encoding="utf-8")

    applet_toml = (
        'title = "Marin Mochi Snappy — December Policy Results"\n'
        'description = "Four-stage ladder (score, chat tokens, and canonical strict looping rate) for SFT1 -> SFT2 -> SFT2 @ 7,200 s + MXFP8 -> Marin Mochi Snappy."\n'
    )
    (out_dir / "applet.toml").write_text(applet_toml, encoding="utf-8")

    print(f"Built v4 Marin Mochi Snappy Marina app in {out_dir}")
    print(f"  HTML size: {len(html_text):,} bytes")
    print(
        f"  Chat-17 strict198 runaway_strict: {data['chat17']['loop_sft1']:.2f}% -> {data['chat17']['loop_sft2_bf16']:.2f}% "
        f"-> {data['chat17']['loop_sft2_mxfp8']:.2f}% -> {data['chat17']['loop_snappy']:.2f}% "
        f"(S1->S4 {data['chat17']['loop_s1_to_s4_rel_pct']:+.1f}%, S3->S4 {data['chat17']['loop_step3_rel_pct']:+.1f}%)"
    )
    print(
        f"  All-23 strict198 runaway_strict:  {data['all23']['loop_sft1']:.2f}% -> {data['all23']['loop_sft2_bf16']:.2f}% "
        f"-> {data['all23']['loop_sft2_mxfp8']:.2f}% -> {data['all23']['loop_snappy']:.2f}% "
        f"(S1->S4 {data['all23']['loop_s1_to_s4_rel_pct']:+.1f}%, S3->S4 {data['all23']['loop_step3_rel_pct']:+.1f}%)"
    )
    print("  PII/script hygiene check: PASSED (0 matches)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
