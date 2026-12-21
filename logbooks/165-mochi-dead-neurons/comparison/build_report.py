# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build the self-contained HTML report and summary CSV for Snowball & Mochiko prefix loss."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from eval_prefix import ALL_SPECS, DOMAINS, PREFIX_JSONL_TAG

DOMAIN_LABELS = ("both", "web", "code")
Z_95 = 1.96
TEMPLATE_PATH = Path(__file__).with_name("template.html")
MINUS = "\u2212"
EN_DASH = "\u2013"


@dataclass(frozen=True)
class RunSummary:
    run: str
    family: str
    variant: str
    stage: str
    step: int | None
    depth: int
    hidden_dim: int
    latent_dim: int | None
    num_experts: int
    top_k: int
    num_shared: int
    uri: str
    # data[domain_idx] = [means_by_n, err196_by_n] where domain_idx in (0=both, 1=web, 2=code)
    data: list[list[list[float]]]


def parse_jsonl_logs(paths: list[Path]) -> list[dict]:
    """Extract PREFIX_JSONL records from Iris log files or raw JSONL files."""
    seen: dict[tuple[str, str, int], dict] = {}
    for path in paths:
        for line in path.read_text().splitlines():
            idx = line.find(PREFIX_JSONL_TAG)
            if idx < 0:
                continue
            record = json.loads(line[idx + len(PREFIX_JSONL_TAG) :])
            key = (record["run"], record["domain"], int(record["n"]))
            seen[key] = record
    return list(seen.values())


def paired_stats(loss_matrix: np.ndarray) -> tuple[list[float], list[float]]:
    """Compute per-N mean loss and 1.96 * paired document SE of (loss(N) - loss(0)).

    ``loss_matrix`` has shape ``(depth + 1, num_docs)``.
    """
    if loss_matrix.ndim != 2 or loss_matrix.shape[1] < 2:
        raise ValueError(f"Expected 2D matrix with >= 2 docs, got {loss_matrix.shape}")
    means = loss_matrix.mean(axis=1)
    deltas = loss_matrix - loss_matrix[0:1, :]
    se = deltas.std(axis=1, ddof=1) / math.sqrt(loss_matrix.shape[1])
    err196 = Z_95 * se
    err196[0] = 0.0
    return [round(float(x), 8) for x in means], [round(float(x), 8) for x in err196]


def aggregate_records(records: list[dict]) -> list[RunSummary]:
    """Aggregate per-(run, domain, n) document vectors into RunSummary objects."""
    by_run: dict[str, dict[str, dict[int, np.ndarray]]] = defaultdict(lambda: defaultdict(dict))
    meta_by_run: dict[str, dict] = {}
    for rec in records:
        run = rec["run"]
        by_run[run][rec["domain"]][int(rec["n"])] = np.asarray(rec["losses"], dtype=np.float64)
        meta_by_run[run] = rec

    ordered_runs = [r for r in ALL_SPECS if r in by_run] + [r for r in sorted(by_run) if r not in ALL_SPECS]
    summaries: list[RunSummary] = []
    for run in ordered_runs:
        meta = meta_by_run[run]
        depth = int(meta["depth"])
        expected_n = list(range(depth + 1))
        domain_matrices: list[np.ndarray] = []
        for domain in DOMAINS:
            per_n = by_run[run].get(domain, {})
            missing = [n for n in expected_n if n not in per_n]
            if missing:
                raise ValueError(f"{run} ({domain}) missing N values: {missing}")
            domain_matrices.append(np.stack([per_n[n] for n in expected_n], axis=0))
        web_mat, code_mat = domain_matrices
        both_mat = np.concatenate([web_mat, code_mat], axis=1)
        data = [list(paired_stats(both_mat)), list(paired_stats(web_mat)), list(paired_stats(code_mat))]
        summaries.append(
            RunSummary(
                run=run,
                family=meta["family"],
                variant=meta["variant"],
                stage=meta["stage"],
                step=meta["step"],
                depth=depth,
                hidden_dim=int(meta["hidden_dim"]),
                latent_dim=meta["latent_dim"],
                num_experts=int(meta["num_experts"]),
                top_k=int(meta["top_k"]),
                num_shared=int(meta["num_shared"]),
                uri=meta["uri"],
                data=data,
            )
        )
    return summaries


def first_crossing(means: list[float], threshold: float) -> int | None:
    base = means[0]
    for i, val in enumerate(means):
        if val - base >= threshold:
            return i
    return None


def write_summary_csv(summaries: list[RunSummary], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "run",
                "family",
                "variant",
                "stage",
                "step",
                "depth",
                "hidden_dim",
                "latent_dim",
                "num_experts",
                "top_k",
                "num_shared",
                "domain",
                "n",
                "loss_nats_per_token",
                "delta_loss",
                "delta_1.96se",
            ]
        )
        for s in summaries:
            for d_idx, d_name in enumerate(DOMAIN_LABELS):
                means, errs = s.data[d_idx]
                base = means[0]
                for n, (loss_val, err_val) in enumerate(zip(means, errs, strict=True)):
                    w.writerow(
                        [
                            s.run,
                            s.family,
                            s.variant,
                            s.stage,
                            "" if s.step is None else s.step,
                            s.depth,
                            s.hidden_dim,
                            "" if s.latent_dim is None else s.latent_dim,
                            s.num_experts,
                            s.top_k,
                            s.num_shared,
                            d_name,
                            n,
                            f"{loss_val:.8f}",
                            f"{loss_val - base:.8f}",
                            f"{err_val:.8f}",
                        ]
                    )


def write_raw_doc_csv(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    records_sorted = sorted(records, key=lambda r: (r["run"], r["domain"], int(r["n"])))
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "family", "variant", "stage", "step", "depth", "hidden_dim", "domain", "doc", "n", "loss"])
        for rec in records_sorted:
            step_val = "" if rec["step"] is None else rec["step"]
            for doc_idx, val in enumerate(rec["losses"]):
                w.writerow(
                    [
                        rec["run"],
                        rec["family"],
                        rec["variant"],
                        rec["stage"],
                        step_val,
                        rec["depth"],
                        rec["hidden_dim"],
                        rec["domain"],
                        doc_idx,
                        rec["n"],
                        f"{float(val):.8f}",
                    ]
                )


def _fmt_delta(val: float, digits: int = 4) -> str:
    sign = "+" if val > 0 else (MINUS if val < 0 else "")
    return f"{sign}{abs(val):.{digits}f}"


def _auto_caption(s: RunSummary, ref: RunSummary | None) -> str:
    means, errs = s.data[0]
    base = means[0]
    d1 = means[1] - base
    n3 = min(3, s.depth)
    d3 = means[n3] - base
    d_full = means[s.depth] - base
    c01 = first_crossing(means, 0.01)
    c_str = f"first reaches +0.01 nats/token at N = {c01}" if c01 is not None else "stays below +0.01 nats/token"
    arch = (
        f"{s.depth}L, d={s.hidden_dim}, {s.num_experts} routed (top-{s.top_k}), "
        + (f"latent={s.latent_dim}, " if s.latent_dim is not None else "no latent proj, ")
        + f"{s.num_shared} shared"
    )
    parts = [
        f"{arch}. Intact loss is {base:.4f} nats/token. "
        f"Muting layer 0 changes loss by {_fmt_delta(d1)} (±{errs[1]:.4f}); "
        f"N = {n3} changes it by {_fmt_delta(d3)} (±{errs[n3]:.4f}), "
        f"and full routed muting (N = {s.depth}) adds {_fmt_delta(d_full)}. The curve {c_str}."
    ]
    if ref is not None and ref.depth == s.depth:
        r_means, _ = ref.data[0]
        r_c01 = first_crossing(r_means, 0.01)
        r_full = r_means[ref.depth] - r_means[0]
        parts.append(
            f" Compared with {ref.stage} (intact {r_means[0]:.4f}, full Δ {_fmt_delta(r_full)}"
            + (f", 0.01 crossing N = {r_c01}" if r_c01 is not None else "")
            + ")."
        )
    return "".join(parts)


def build_groups(summaries: list[RunSummary], custom_captions: dict[str, str] | None = None) -> list[dict]:
    """Organize runs into interactive tabs with references and captions."""
    idx_by_run = {s.run: i for i, s in enumerate(summaries)}
    custom_captions = custom_captions or {}
    groups: list[dict] = []

    def item(run: str, ref_run: str | None, title: str, ref_label: str = "Baseline") -> list:
        i = idx_by_run[run]
        ref_i = idx_by_run[ref_run] if (ref_run is not None and ref_run in idx_by_run and ref_run != run) else None
        cap = custom_captions.get(run) or _auto_caption(summaries[i], summaries[ref_i] if ref_i is not None else None)
        return [i, ref_i, title, cap, ref_label]

    snow_titles = {
        "snowball-base-42150": "Snowball Base · 65K cooldown (step 42,150)",
        "snowball-sft-s2-thinking-630": "Snowball SFT · Stage-2 thinking (step 630)",
        "snowball-sft-s3-agentic-1903": "Snowball SFT · Stage-3 agentic (step 1,903)",
        "snowball-datakit-sft-262k-0921": "Snowball SFT · Datakit 262K (2026-09-21)",
    }
    snow_present = [r for r in snow_titles if r in idx_by_run]
    if snow_present:
        base_ref = "snowball-base-42150" if "snowball-base-42150" in idx_by_run else snow_present[0]
        groups.append(
            {
                "id": "snowball",
                "tab": "Snowball (67B-A2B)",
                "title": "Snowball 67B-A2B · 26 routed layers",
                "note": (
                    "Hidden width is 2,560. Each token uses four of 256 routed experts and one shared expert. "
                    "The dashed line shows the 65K base checkpoint (step 42,150)."
                ),
                "items": [
                    item(r, None if r == base_ref else base_ref, snow_titles[r], "Base (step 42,150)")
                    for r in snow_present
                ],
            }
        )

    scale_runs = [f"mochiko-{v}-ctx4k" for v in ("d512", "d768", "d1024", "d1536") if f"mochiko-{v}-ctx4k" in idx_by_run]
    if scale_runs:
        groups.append(
            {
                "id": "mochiko-scale",
                "tab": "Mochiko · Scale (4K)",
                "title": "Mochiko scaling ladder · 4K pretraining endpoints",
                "note": (
                    "The four base models range from 6 to 16 layers. Each token uses eight of 384 routed experts "
                    "and two shared experts. The latent dimension is half the residual width."
                ),
                "items": [
                    item(
                        r,
                        None,
                        f"Mochiko {summaries[idx_by_run[r]].variant} · 4K base ({summaries[idx_by_run[r]].depth}L)",
                    )
                    for r in scale_runs
                ],
            }
        )

    stage_labels = {
        "ctx4k": "4K pretraining",
        "ctx16k": "16K context extension",
        "ctx65k": "65K context extension",
        "ctx262k": "262K context extension",
        "sft": "262K SFT",
    }
    for variant in ("d1536", "d1024", "d768", "d512"):
        present = [f"mochiko-{variant}-{st}" for st in stage_labels if f"mochiko-{variant}-{st}" in idx_by_run]
        if not present:
            continue
        ref_run = f"mochiko-{variant}-ctx4k" if f"mochiko-{variant}-ctx4k" in idx_by_run else present[0]
        depth = summaries[idx_by_run[present[0]]].depth
        groups.append(
            {
                "id": f"mochiko-{variant}",
                "tab": f"Mochiko {variant} ({depth}L)",
                "title": f"Mochiko {variant} · {depth} layers across recipe stages",
                "note": (
                    f"All stages of the {variant} rung (4K → 16K → 65K → 262K → SFT). "
                    "Dashed reference is the 4K pretraining endpoint of the same rung."
                ),
                "items": [
                    item(
                        r,
                        None if r == ref_run else ref_run,
                        f"Mochiko {variant} · {stage_labels[summaries[idx_by_run[r]].stage]}",
                        "4K base",
                    )
                    for r in present
                ],
            }
        )

    return groups


def _lead_cards(summaries: list[RunSummary]) -> str:
    if len(summaries) != 24:
        return "<p>Select a tab to compare checkpoints.</p>"
    return (
        "<p><b>Snowball.</b> Muting the routed output of layer 0 raises loss by 0.0235 nats/token "
        "at the base checkpoint. Muting the first three costs 0.2341. "
        "The curve flattens briefly around N = 11 to 15.</p>"
        "<p><b>Mochiko.</b> Across 20 checkpoints the first routed layer alone costs 0.029 to 0.265 nats/token "
        "to mute. At each width this penalty falls between 4K and 16K training.</p>"
    )


def render_html(
    summaries: list[RunSummary],
    *,
    custom_captions: dict[str, str] | None = None,
) -> str:
    groups = build_groups(summaries, custom_captions=custom_captions)
    payload = {
        "runs": [
            {
                "run": s.run,
                "family": s.family,
                "variant": s.variant,
                "stage": s.stage,
                "step": s.step,
                "depth": s.depth,
                "hidden_dim": s.hidden_dim,
                "latent_dim": s.latent_dim,
                "num_experts": s.num_experts,
                "top_k": s.top_k,
                "num_shared": s.num_shared,
                "uri": s.uri,
                "data": s.data,
            }
            for s in summaries
        ],
        "groups": groups,
    }
    total_combos = sum(s.depth + 1 for s in summaries)
    footer_stats = (
        f"{len(summaries)} checkpoints · {total_combos:,} measured (checkpoint, N) combinations · "
        "64 held-out Paloma documents (32 C4 web + 32 Dolma code) \u00d7 1,023 next-token targets · "
        "Companion to Logbook 165"
    )
    html = TEMPLATE_PATH.read_text()
    html = html.replace("__LEAD_CARDS__", _lead_cards(summaries))
    html = html.replace("__FOOTER_STATS__", footer_stats)
    data_json = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    html = html.replace("__DATA_JSON__", data_json)
    return html


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build HTML report and summary CSV from prefix eval logs.")
    parser.add_argument("inputs", nargs="+", type=Path, help="Log/JSONL files containing PREFIX_JSONL lines")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for HTML and CSV files")
    parser.add_argument("--captions-json", type=Path, default=None, help="Optional JSON map of run -> custom caption")
    args = parser.parse_args(argv)

    records = parse_jsonl_logs(args.inputs)
    if not records:
        raise ValueError("No PREFIX_JSONL records found in inputs")
    summaries = aggregate_records(records)
    captions = json.loads(args.captions_json.read_text()) if args.captions_json is not None else None

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_summary_csv(summaries, args.out_dir / "snowball-mochiko-prefix-summary.csv")
    write_raw_doc_csv(records, args.out_dir / "raw_doc_losses.csv")
    html = render_html(summaries, custom_captions=captions)
    (args.out_dir / "snowball-mochiko-prefix-loss.html").write_text(html)
    print(f"Wrote {len(summaries)} runs to {args.out_dir}")


if __name__ == "__main__":
    main()
