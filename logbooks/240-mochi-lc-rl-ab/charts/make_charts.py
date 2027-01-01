"""Generate audited experiment-design diagram and result charts for Mochi 535B Long-Context RL A/B."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

OUT = Path(__file__).resolve().parent
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.edgecolor": "#CCCCCC",
    "axes.linewidth": 0.9,
    "grid.color": "#E6E6E6",
    "grid.linewidth": 0.7,
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

C_SLATE = "#718096"
C_LIGHT_SLATE = "#CBD5E0"
C_BLUE = "#2B6CB0"
C_BLUE_BG = "#EBF8FF"
C_TEAL = "#2C7A7B"
C_TEAL_BG = "#E6FFFA"
C_ORANGE = "#DD6B20"
C_DARK = "#1A202C"
C_MUTED = "#4A5568"
C_BOX_BG = "#F7FAFC"


def _draw_box(ax, x, y, w, h, title, lines, edge_color, fill_color, title_color=None, title_size=10.3, body_size=8.9):
    if title_color is None:
        title_color = edge_color
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.008,rounding_size=0.018",
        linewidth=1.8, edgecolor=edge_color, facecolor=fill_color, zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + 0.012, y + h - 0.024, title,
        ha="left", va="top", fontsize=title_size, fontweight="bold",
        color=title_color, zorder=4,
    )
    body = "\n".join(lines)
    ax.text(
        x + 0.012, y + h - 0.076, body,
        ha="left", va="top", fontsize=body_size, color=C_DARK,
        linespacing=1.36, zorder=4,
    )


def _draw_arrow(ax, x1, y1, x2, y2, color=C_MUTED, rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=7.5,head_width=4.5",
        connectionstyle=f"arc3,rad={rad}",
        linewidth=1.9, color=color, zorder=5,
    )
    ax.add_patch(arr)


def make_experiment_arms_diagram() -> Path:
    fig, ax = plt.subplots(figsize=(15.4, 6.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Header
    ax.text(
        0.5, 0.968,
        "Mochi 535B Long-Context RL A/B: Shared Start, Identical Draw, Matched Arms",
        ha="center", va="top", fontsize=14.0, fontweight="bold", color=C_DARK,
    )
    ax.text(
        0.5, 0.922,
        "Both arms share identical starting weights, tokenizer, prompt order, and RLOO-N hyperparameters; only the join reward differs.",
        ha="center", va="top", fontsize=10.2, color=C_MUTED,
    )

    # Column 1: Shared Start (x=0.015..0.205, padded edges ~0.007..0.213)
    _draw_box(
        ax, 0.015, 0.22, 0.19, 0.59,
        "1. Shared Start (Step 0)",
        [
            "Mochi 535B SFT2",
            "(step-404731) + Arm D",
            "",
            "• 6 scaled o_proj heads",
            "  across L35 / L43 / L46",
            "• BF16 weight parity:",
            "  0 / 1.48 TB mismatch",
            "  pre-install & all 30 steps",
            "• Step-0 baselines:",
            "  LBv2: 52.09% (3 seeds)",
            "  MRCR: 38.69 (seed 0)",
        ],
        edge_color=C_SLATE, fill_color=C_BOX_BG, title_color=C_DARK,
    )

    # Column 2: Shared Training Draw (x=0.252..0.467, padded edges ~0.244..0.475)
    _draw_box(
        ax, 0.252, 0.22, 0.215, 0.59,
        "2. Shared 960-Prompt Draw",
        [
            "30 updates × 32 prompts",
            "× 8 rollouts (RLOO-N,",
            "token-mean, thinking off)",
            "",
            "• 480 Dialogue Copy rows",
            "  120 groups × 4 variants",
            "  n ∈ {2, 4, 8}, balanced k",
            "• 480 Multi-Source Joins",
            "  prose & code (chain-2,",
            "  chain-3, compare)",
            "• Decontaminated; ≤200K tok",
        ],
        edge_color="#4A5568", fill_color=C_BOX_BG, title_color=C_DARK,
    )

    # Column 3 Top: Arm A (x=0.520..0.758, padded edges ~0.512..0.766)
    _draw_box(
        ax, 0.520, 0.555, 0.238, 0.30,
        "3A. Arm A — Answer Only",
        [
            "• Dialogue Copy reward:",
            "  1 if prefix + ratio ≥ 0.9, else 0",
            "• Multi-Source Join reward:",
            "  binary answer_ok ∈ {0, 1}",
            "• Step-30 LBv2: 52.88% (+0.80)",
            "• Step-30 MRCR: 38.97 (+0.28)",
        ],
        edge_color=C_BLUE, fill_color=C_BLUE_BG, title_color=C_BLUE,
    )

    # Column 3 Bottom: Arm B (x=0.520..0.758, padded edges ~0.512..0.766)
    _draw_box(
        ax, 0.520, 0.145, 0.238, 0.365,
        "3B. Arm B — Answer + Evidence",
        [
            "• Dialogue Copy reward:",
            "  identical binary indicator",
            "• Multi-Source Join reward:",
            "  answer_ok × (1 + 0.5·E) / 1.5",
            "  bounded ∈ [0, 1]; E = verified",
            "  verbatim span support (anti-dump)",
            "• Step-30 LBv2: 54.74% (+2.65*)",
            "• Step-30 MRCR: 38.94 (+0.25)",
        ],
        edge_color=C_TEAL, fill_color=C_TEAL_BG, title_color=C_TEAL,
    )

    # Column 4: Shared Matched Evals (x=0.806..0.985, padded edges ~0.798..0.993)
    _draw_box(
        ax, 0.806, 0.22, 0.179, 0.59,
        "4. Matched BF16 Evals",
        [
            "CPU HF export at step 30",
            "evaluated identically to",
            "step-0 Arm D baseline:",
            "",
            "• LongBench-v2 (primary)",
            "  thinking on, 503 × 3 seeds",
            "  (42/43/44), 131K / 32K",
            "• MRCR (primary)",
            "  thinking off, 1,196 rows,",
            "  seed 0, 73.7K / 4K",
            "• In-run held-out val:",
            "  1,840 disjoint tasks",
        ],
        edge_color="#4A5568", fill_color=C_BOX_BG, title_color=C_DARK,
    )

    # Arrows cleanly spanning padded gaps
    _draw_arrow(ax, 0.214, 0.515, 0.243, 0.515, color=C_MUTED)
    _draw_arrow(ax, 0.476, 0.60, 0.511, 0.70, color=C_BLUE, rad=0.06)
    _draw_arrow(ax, 0.476, 0.43, 0.511, 0.33, color=C_TEAL, rad=-0.06)
    _draw_arrow(ax, 0.767, 0.70, 0.797, 0.58, color=C_BLUE, rad=-0.06)
    _draw_arrow(ax, 0.767, 0.33, 0.797, 0.45, color=C_TEAL, rad=0.06)

    # Footer note
    ax.text(
        0.5, 0.055,
        "*B − start = +2.65 pp [+0.53, +4.77] nominal 95% paired question bootstrap (borderline after 3-contrast adjustment); "
        "B − A = +1.86 pp [−0.33, +4.11] (not cleanly separated). One training run per arm.",
        ha="center", va="center", fontsize=8.9, color=C_MUTED, style="italic",
    )

    out_path = OUT / "experiment_arms.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def make_external_evals_chart() -> Path:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.4, 5.8), gridspec_kw={"width_ratios": [1.0, 1.18]}
    )

    # Panel A: LongBench-v2 (3 seeds, thinking on)
    arms = ["Step-0 Start\n(SFT2 + Arm D)", "Arm A\n(Answer Only)", "Arm B\n(Answer + Evidence)"]
    means = [52.09, 52.88, 54.74]
    seeds = [
        [51.29, 51.09, 53.88],  # start 42, 43, 44
        [50.70, 54.67, 53.28],  # A 42, 43, 44
        [53.28, 54.47, 56.46],  # B 42, 43, 44
    ]
    cuts = [145, 133, 123]
    colors = [C_SLATE, C_BLUE, C_TEAL]
    x = np.arange(len(arms))
    w = 0.50

    bars = ax1.bar(x, means, width=w, color=colors, edgecolor="white", linewidth=1.0, zorder=3)
    ax1.axhline(means[0], color=C_SLATE, linestyle="--", linewidth=1.1, alpha=0.75, zorder=2)

    # Individual seed points
    seed_offsets = [-0.12, 0.0, 0.12]
    seed_markers = ["o", "s", "^"]
    seed_labels = ["Seed 42", "Seed 43", "Seed 44"]
    for s_idx in range(3):
        xs = [xi + seed_offsets[s_idx] for xi in x]
        ys = [seeds[a_idx][s_idx] for a_idx in range(3)]
        ax1.scatter(
            xs, ys, marker=seed_markers[s_idx], s=36,
            facecolor="white", edgecolor=C_DARK, linewidth=1.2,
            label=seed_labels[s_idx], zorder=5,
        )

    # Bar value labels & cut counts
    for idx, (bar, mean_v, cut_v) in enumerate(zip(bars, means, cuts)):
        ax1.text(
            bar.get_x() + w / 2, 41.2, f"{cut_v} cut\n(3 seeds)",
            ha="center", va="bottom", fontsize=8.4, color="white", fontweight="bold", zorder=4,
        )
        top_y = max(mean_v, max(seeds[idx])) + 0.75
        ax1.text(
            bar.get_x() + w / 2, top_y, f"{mean_v:.2f}%",
            ha="center", va="bottom", fontsize=10.2, fontweight="bold", color=colors[idx], zorder=5,
        )

    # Paired delta callout boxes
    ax1.text(
        1, 59.3, "A − start: +0.80 pp\n[−1.19, +2.78]",
        ha="center", va="bottom", fontsize=8.5, color=C_BLUE,
        bbox=dict(boxstyle="round,pad=0.28", facecolor=C_BLUE_BG, edgecolor=C_BLUE, linewidth=0.9),
    )
    ax1.text(
        2, 59.3, "B − start: +2.65 pp*\n[+0.53, +4.77]",
        ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.28", facecolor=C_TEAL_BG, edgecolor=C_TEAL, linewidth=1.0),
    )
    ax1.text(
        1.5, 63.4, "B − A: +1.86 pp [−0.33, +4.11]  (not cleanly separated)",
        ha="center", va="bottom", fontsize=8.4, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F7FAFC", edgecolor="#CBD5E0", linewidth=0.8),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(arms)
    ax1.set_ylim(40, 66.5)
    ax1.set_ylabel("Accuracy (%) — 3-Seed Mean (503 questions)")
    ax1.set_title("A. LongBench-v2 (Thinking On, Seeds 42 / 43 / 44)")
    ax1.grid(axis="y", linestyle="--", alpha=0.6)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.4)

    # Panel B: MRCR (thinking off, 1,196 rows, seed 0)
    slices = ["All Tasks\n(n = 1,196)", "Last Copy Asked\n(n = 342)", "Earlier Copy Asked\n(n = 854)"]
    start_m = [38.69, 66.67, 27.49]
    arma_m = [38.97, 67.20, 27.67]
    armb_m = [38.94, 67.43, 27.53]

    x2 = np.arange(len(slices))
    w2 = 0.25

    b0 = ax2.bar(x2 - w2, start_m, w2, label="Step-0 Start (Arm D)", color=C_SLATE, edgecolor="white", zorder=3)
    b1 = ax2.bar(x2, arma_m, w2, label="Arm A (Answer Only)", color=C_BLUE, edgecolor="white", zorder=3)
    b2 = ax2.bar(x2 + w2, armb_m, w2, label="Arm B (Answer + Evidence)", color=C_TEAL, edgecolor="white", zorder=3)

    for grp, col in [(b0, C_SLATE), (b1, C_BLUE), (b2, C_TEAL)]:
        for bar in grp:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + w2 / 2, h + 1.0, f"{h:.2f}",
                ha="center", va="bottom", fontsize=8.4, fontweight="bold" if col != C_SLATE else "normal",
                color=col if col != C_SLATE else C_DARK,
            )

    ax2.text(
        1.98, 55.5,
        "Paired 95% CIs (all 1,196 rows):\n"
        "• A − start: +0.28 [−0.84, +1.40]\n"
        "• B − start: +0.25 [−0.78, +1.29]\n"
        "• B − A:     −0.03 [−1.12, +1.06]\n"
        "No transfer detected in either arm.",
        ha="center", va="center", fontsize=8.6, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#F7FAFC", edgecolor="#CBD5E0", linewidth=0.9),
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(slices)
    ax2.set_ylim(0, 82)
    ax2.set_ylabel("Prefix-Gated Text Similarity (points)")
    ax2.set_title("B. MRCR (Thinking Off, Seed 0, Earlier vs. Last Split)")
    ax2.grid(axis="y", linestyle="--", alpha=0.6)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.6)

    fig.suptitle(
        "Mochi 535B Long-Context RL A/B (Step 30 vs. Step-0 Arm D): External Benchmark Results",
        fontsize=13.2, fontweight="bold", y=1.01, color=C_DARK,
    )
    fig.text(
        0.5, -0.03,
        "*LongBench-v2 intervals are nominal 95% paired question bootstraps (seeds averaged within question; borderline after 3-contrast adjustment; 1 run/arm).\n"
        "Note: Arm D was selected after its 23-benchmark policy results were available, so step-0 scores are not fully held out (B − A unaffected).",
        ha="center", va="top", fontsize=8.5, color=C_MUTED, style="italic",
    )

    plt.tight_layout()
    out_path = OUT / "external_evals.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def make_in_run_validation_chart() -> Path:
    fig, ax = plt.subplots(figsize=(11.8, 5.4))

    metrics = [
        "Join Answer Accuracy\n(n = 608)",
        "Dialogue Copy Success\n(n = 1,232; 308 groups)",
        "Join Evidence Score\n(n = 608)",
    ]
    a0 = [35.86, 22.24, 8.17]
    a30 = [52.47, 23.70, 11.65]
    b0 = [32.73, 20.45, 8.33]
    b30 = [50.49, 22.32, 11.68]

    da = ["+16.6 pp\n[+11.8, +21.4]", "+1.5 pp\n[−0.9, +3.8]", "+3.5 pp\n[+1.1, +5.9]"]
    db = ["+17.8 pp\n[+13.2, +22.4]", "+1.9 pp\n[−0.4, +4.1]", "+3.3 pp\n[+0.8, +5.9]"]

    x = np.arange(len(metrics))
    w = 0.17

    r1 = ax.bar(x - 1.5 * w, a0, w, label="Arm A — Step 0", color="#A0C4E2", edgecolor="white", zorder=3)
    r2 = ax.bar(x - 0.5 * w, a30, w, label="Arm A — Step 30", color=C_BLUE, edgecolor="white", zorder=3)
    r3 = ax.bar(x + 0.5 * w, b0, w, label="Arm B — Step 0", color="#9DE0DD", edgecolor="white", zorder=3)
    r4 = ax.bar(x + 1.5 * w, b30, w, label="Arm B — Step 30", color=C_TEAL, edgecolor="white", zorder=3)

    for bars_grp, bold, col in [
        (r1, False, C_MUTED),
        (r2, True, C_BLUE),
        (r3, False, C_MUTED),
        (r4, True, C_TEAL),
    ]:
        for bar in bars_grp:
            h = bar.get_height()
            ax.text(
                bar.get_x() + w / 2, h + 0.9, f"{h:.1f}%",
                ha="center", va="bottom", fontsize=8.4,
                fontweight="bold" if bold else "normal", color=col,
            )

    # Delta badges above each arm's pair
    for idx in range(len(metrics)):
        top_a = max(a0[idx], a30[idx]) + 5.2
        top_b = max(b0[idx], b30[idx]) + 5.2
        ax.text(
            x[idx] - 1.0 * w, top_a, da[idx],
            ha="center", va="bottom", fontsize=8.1, color=C_BLUE, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor=C_BLUE_BG, edgecolor=C_BLUE, linewidth=0.8),
        )
        ax.text(
            x[idx] + 1.0 * w, top_b, db[idx],
            ha="center", va="bottom", fontsize=8.1, color=C_TEAL, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor=C_TEAL_BG, edgecolor=C_TEAL, linewidth=0.8),
        )

    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 68)
    ax.set_ylabel("Score (%) — Full Denominators (timeouts/failures = 0)")
    ax.set_title("In-Run Source-Disjoint Validation (1,840 Tasks): Strong Join Learning, Flat Copy")
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=8.8)

    fig.text(
        0.5, -0.02,
        "Paired 95% group bootstrap CIs conditional on this task pool (seed None at step 0 reflects sampling/timeout variation). "
        "Step-30 B − A is flat on all three metrics:\n"
        "join answer −1.97 pp [−6.91, +2.96], copy −1.38 pp [−3.81, +1.06], evidence +0.03 pp [−2.80, +2.85]; "
        "Arm B had more join timeouts (39 vs 27) and submission failures (34 vs 15).",
        ha="center", va="top", fontsize=8.5, color=C_MUTED, style="italic",
    )

    plt.tight_layout()
    out_path = OUT / "in_run_validation.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    for fn in (make_experiment_arms_diagram, make_external_evals_chart, make_in_run_validation_chart):
        p = fn()
        print(f"Wrote {p}")
