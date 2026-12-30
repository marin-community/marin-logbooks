# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Analyze Phase 2 Variant C refinements on the 20 checkpoints + repeat-serve control (#193).

Strictly splits questions into `dev` and `held_out` (stratified 50/50 by pool_task_key, fixed seed).
Evaluates 10 reasoned C variants plus axis ablations (K=2/4/6/10/16, distractor tiers, turn thirds,
decisive vs all steps, 6-domain vs 5-domain drop tool_schemas, full vs <=4k truncated context,
scoring rules, and shuffled-option position bias audit) on BOTH dev and held_out.
Selects at most 2 finalists strictly on `dev` and reports ALL variants honestly on `held_out`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from scipy.stats import kendalltau, pearsonr, rankdata, spearmanr

from experiments.data_belay.accuracy import gold_choice_bits

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DEC_JSON = REPO_ROOT / "logbooks/193-agentic-macro-bpb/data/december_scores.json"
DEFAULT_RNO_SCORES = "s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v2/scores"
DEFAULT_E08_SCORES = "s3://marin-us-east-08a/marin/users/<user>/agentic-macro-bpb/v2/scores"
DEFAULT_OUT_S3 = "s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v2/phase2_step1_report.json"

ALL_6_DOMAINS = (
    "swe_repair",
    "terminal",
    "browsing_search",
    "tool_schemas",
    "math_code",
    "long_context_retrieval",
)
FIVE_REAL_DOMAINS = (
    "swe_repair",
    "terminal",
    "browsing_search",
    "math_code",
    "long_context_retrieval",
)


def _batch_rank_corr(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    rx = rankdata(X, axis=1)
    ry = rankdata(Y, axis=1)
    rx = rx - rx.mean(axis=1, keepdims=True)
    ry = ry - ry.mean(axis=1, keepdims=True)
    num = np.sum(rx * ry, axis=1)
    den = np.sqrt(np.sum(rx * rx, axis=1) * np.sum(ry * ry, axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / den, np.nan)


def aligned_spearman(x: np.ndarray, y: np.ndarray, sign: int) -> float:
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(spearmanr(sign * x, y)[0])


def bootstrap_corr_ci(
    x: np.ndarray, y: np.ndarray, sign: int, *, n_boot: int = 10_000, seed: int = 20261228
) -> tuple[float, float, float]:
    pt = aligned_spearman(x, y, sign)
    n = len(x)
    if n < 4 or math.isnan(pt):
        return pt, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    vals = _batch_rank_corr(sign * x[idx], y[idx])
    vals = vals[~np.isnan(vals)]
    if not len(vals):
        return pt, float("nan"), float("nan")
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return pt, float(lo), float(hi)


def select_candidate_positions(
    tiers: list[str],
    ranks: list[int],
    gold_pos: int,
    *,
    pool_recipe: str,
    k: int,
) -> list[int]:
    """Select local positions [0..len-1] including gold_pos and k-1 distractors according to pool_recipe."""
    n = len(tiers)
    picked = [gold_pos]
    need = k - 1
    if need <= 0:
        return picked

    def _by_tier(want: str) -> list[int]:
        items = [(ranks[i], i) for i in range(n) if i != gold_pos and tiers[i] == want]
        items.sort()
        return [i for _, i in items]

    nm = _by_tier("near_miss")
    st = _by_tier("same_trace")
    hd = _by_tier("hard_domain")
    ez = _by_tier("easy_domain")

    if pool_recipe == "v1_plausible":
        # v1 recipe: up to 3 same_trace, then hard_domain, then near_miss, then easy_domain
        order = st[:3] + hd + st[3:] + nm + ez
    elif pool_recipe == "mixed":
        # Balanced round-robin across all 4 tiers (gives graded difficulty at every K)
        order = []
        for r in range(max(len(nm), len(st), len(hd), len(ez))):
            for bucket in (nm, st, hd, ez):
                if r < len(bucket):
                    order.append(bucket[r])
    elif pool_recipe == "hard_only":
        # Hard near-misses + same-trace wrong-step first
        order = nm + st + hd + ez
    elif pool_recipe == "easy_only":
        # Easy random domain actions first, then hard_domain
        order = ez + hd + st + nm
    elif pool_recipe == "all":
        order = [i for i in range(n) if i != gold_pos]
    else:
        raise ValueError(f"Unknown pool_recipe {pool_recipe!r}")

    for i in order:
        if len(picked) >= k:
            break
        if i not in picked:
            picked.append(i)
    return sorted(picked)


def score_single_question_metric(
    lls: np.ndarray,
    nbytes: np.ndarray,
    gold_local_idx: int,
    metric: str,
    *,
    model_temp: float = 1.0,
    shuffle_tie_rng: np.random.Generator | None = None,
) -> float:
    """Compute a single scalar score on one question's selected candidate subset."""
    norm_s = lls / np.maximum(nbytes, 1.0)
    k = len(lls)
    if metric == "acc":
        if shuffle_tie_rng is not None:
            perm = shuffle_tie_rng.permutation(k)
            best = perm[int(np.argmax(lls[perm]))]
            return 1.0 if int(best) == gold_local_idx else 0.0
        return 1.0 if int(np.argmax(lls)) == gold_local_idx else 0.0
    if metric == "acc_norm":
        if shuffle_tie_rng is not None:
            perm = shuffle_tie_rng.permutation(k)
            best = perm[int(np.argmax(norm_s[perm]))]
            return 1.0 if int(best) == gold_local_idx else 0.0
        return 1.0 if int(np.argmax(norm_s)) == gold_local_idx else 0.0
    if metric == "winrate_norm":
        # Fraction of distractors beaten by gold on byte-normalized LL (strictly scale-invariant AUC in [0, 1]).
        g = norm_s[gold_local_idx]
        others = np.delete(norm_s, gold_local_idx)
        return float(np.mean((g > others).astype(np.float64) + 0.5 * (g == others).astype(np.float64)))
    if metric == "winrate_raw":
        g = lls[gold_local_idx]
        others = np.delete(lls, gold_local_idx)
        return float(np.mean((g > others).astype(np.float64) + 0.5 * (g == others).astype(np.float64)))
    if metric == "mrr_norm":
        # 1 / rank(gold), where rank 1 is highest norm_s (ties get average rank).
        g = norm_s[gold_local_idx]
        strictly_better = int(np.sum(norm_s > g))
        tied = int(np.sum(norm_s == g)) - 1
        rank = 1.0 + strictly_better + 0.5 * tied
        return 1.0 / rank
    if metric == "zbits_norm":
        # Standardize ll/bytes within each question so softmax scale is 100% invariant to model baseline BPB.
        mu = float(np.mean(norm_s))
        sd = float(np.std(norm_s))
        z = (norm_s - mu) / max(sd, 1e-6)
        return float(gold_choice_bits(z, gold_local_idx))
    if metric == "temp_bits_norm":
        # Per-model temperature-calibrated choice loss: divide norm_s by model-level scale tau.
        scaled = norm_s / max(model_temp, 1e-6)
        return float(gold_choice_bits(scaled, gold_local_idx))
    if metric == "zmargin_norm":
        # Standardized margin of gold over best distractor.
        g = norm_s[gold_local_idx]
        best_other = float(np.max(np.delete(norm_s, gold_local_idx)))
        sd = float(np.std(norm_s))
        return float((g - best_other) / max(sd, 1e-6))
    if metric == "bits_norm_raw":
        return float(gold_choice_bits(norm_s, gold_local_idx))
    raise ValueError(f"Unknown metric {metric!r}")


def compute_model_norm_scale(doc: dict[str, Any], domains: tuple[str, ...], split: str | None) -> float:
    """Compute per-model median within-question std of ll/bytes (for per-model temperature calibration)."""
    sds = []
    for q in doc["questions"]:
        if not q.get("is_decisive", True) or q["domain"] not in domains:
            continue
        if split is not None and q["split"] != split:
            continue
        lls = np.asarray(q["choice_lls"], dtype=np.float64)
        nb = np.asarray(q["choice_bytes"], dtype=np.float64)
        s = float(np.std(lls / np.maximum(nb, 1.0)))
        if s > 1e-9:
            sds.append(s)
    return float(np.median(sds)) if sds else 1.0


def evaluate_variant_on_doc(
    doc: dict[str, Any],
    *,
    domains: tuple[str, ...],
    pool_recipe: str,
    k: int,
    metric: str,
    split: str | None,
    decisive_only: bool = True,
    turn_third: str | None = None,
    use_trunc: bool = False,
    domain_weights: dict[str, float] | None = None,
    model_temp: float = 1.0,
) -> tuple[float, dict[str, list[float]]]:
    """Return macro score and per-domain per-question score lists (for item bootstrap)."""
    by_dom: dict[str, list[float]] = {d: [] for d in domains}
    for q in doc["questions"]:
        d = q["domain"]
        if d not in domains:
            continue
        if split is not None and q["split"] != split:
            continue
        if decisive_only and not q.get("is_decisive", True):
            continue
        if turn_third is not None:
            if isinstance(turn_third, (tuple, list, set)):
                if q.get("turn_third") not in turn_third:
                    continue
            elif q.get("turn_third") != turn_third:
                continue

        if use_trunc and q.get("has_trunc_prefix") and q.get("trunc_lls"):
            # Use paired <=4k truncated context scores.
            t_idxs = q["trunc_indices"]
            gold_orig = int(q["gold_index"])
            if gold_orig not in t_idxs:
                continue
            scored_map = {orig_i: pos for pos, orig_i in enumerate(q["scored_indices"])}
            lls = np.asarray(q["trunc_lls"], dtype=np.float64)
            nbytes = np.asarray([q["choice_bytes"][scored_map[orig_i]] for orig_i in t_idxs], dtype=np.float64)
            gold_local = t_idxs.index(gold_orig)
        else:
            scored_idxs = q["scored_indices"]
            gold_orig = int(q["gold_index"])
            if gold_orig not in scored_idxs:
                continue
            gold_pos = scored_idxs.index(gold_orig)
            sel = select_candidate_positions(
                q["choice_tiers"],
                q["choice_tier_ranks"],
                gold_pos,
                pool_recipe=pool_recipe,
                k=min(k, len(scored_idxs)),
            )
            lls = np.asarray([q["choice_lls"][i] for i in sel], dtype=np.float64)
            nbytes = np.asarray([q["choice_bytes"][i] for i in sel], dtype=np.float64)
            gold_local = sel.index(gold_pos)

        val = score_single_question_metric(lls, nbytes, gold_local, metric, model_temp=model_temp)
        by_dom[d].append(val)

    # Equal-weight (or explicitly weighted) macro average across domains with data.
    dom_means = {d: float(np.mean(vs)) for d, vs in by_dom.items() if vs}
    if not dom_means:
        return float("nan"), by_dom
    if domain_weights:
        num = sum(dom_means[d] * domain_weights.get(d, 1.0) for d in dom_means)
        den = sum(domain_weights.get(d, 1.0) for d in dom_means)
        macro = num / max(den, 1e-9)
    else:
        macro = float(np.mean(list(dom_means.values())))
    return macro, by_dom


def item_bootstrap_sd(by_dom: dict[str, list[float]], *, n_boot: int = 400, seed: int = 20261228) -> float:
    rng = np.random.default_rng(seed)
    dom_arrs = [np.asarray(vs, dtype=np.float64) for vs in by_dom.values() if vs]
    if not dom_arrs:
        return float("nan")
    boots = np.zeros(n_boot, dtype=np.float64)
    for arr in dom_arrs:
        n = len(arr)
        idx = rng.integers(0, n, size=(n_boot, n))
        boots += arr[idx].mean(axis=1)
    boots /= len(dom_arrs)
    return float(np.std(boots, ddof=1))


def position_bias_audit(docs: dict[str, dict[str, Any]], split: str | None = None) -> dict[str, Any]:
    """Check whether gold_index position (0..15) or tie-breaking order introduces any systematic bias."""
    by_pos_acc: dict[int, list[float]] = {i: [] for i in range(16)}
    by_pos_norm: dict[int, list[float]] = {i: [] for i in range(16)}
    for doc in docs.values():
        for q in doc["questions"]:
            if not q.get("is_decisive", True):
                continue
            if split is not None and q["split"] != split:
                continue
            g = int(q["gold_index"])
            if g not in q["scored_indices"]:
                continue
            gpos = q["scored_indices"].index(g)
            lls = np.asarray(q["choice_lls"], dtype=np.float64)
            nb = np.asarray(q["choice_bytes"], dtype=np.float64)
            by_pos_acc[gpos].append(score_single_question_metric(lls, nb, gpos, "acc"))
            by_pos_norm[gpos].append(score_single_question_metric(lls, nb, gpos, "acc_norm"))
    pos_means_acc = {p: round(float(np.mean(v)), 4) for p, v in by_pos_acc.items() if v}
    pos_means_norm = {p: round(float(np.mean(v)), 4) for p, v in by_pos_norm.items() if v}
    # Spearman of position index vs accuracy (should be ~0 with independent LL scoring).
    ps = np.array(sorted(pos_means_norm.keys()), dtype=np.float64)
    ys = np.array([pos_means_norm[int(p)] for p in ps], dtype=np.float64)
    rho_pos = float(spearmanr(ps, ys)[0]) if len(ps) >= 4 else float("nan")
    return {
        "acc_by_gold_pos": pos_means_acc,
        "acc_norm_by_gold_pos": pos_means_norm,
        "pos_vs_acc_norm_spearman": round(rho_pos, 4),
        "pos_spread_pp": round((max(ys) - min(ys)) * 100.0, 2) if len(ys) else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Phase 2 Variant C refinements on dev and held_out (#193).")
    parser.add_argument("--december-json", default=str(DEFAULT_DEC_JSON))
    parser.add_argument("--rno-scores-root", default=DEFAULT_RNO_SCORES)
    parser.add_argument("--e08-scores-root", default=DEFAULT_E08_SCORES)
    parser.add_argument("--out-s3", default=DEFAULT_OUT_S3)
    args = parser.parse_args()

    configure_coreweave_s3()
    dec = json.loads(Path(args.december_json).read_text())
    ckpts = dec["checkpoints"]
    for c in ckpts:
        s = c["scores"]
        if "swebench-multilingual" in s and "ds-1000" in s:
            s["swe_ds_mean"] = round(0.5 * (s["swebench-multilingual"] + s["ds-1000"]), 3)

    docs: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for c in ckpts:
        cid = c["id"]
        root = args.rno_scores_root if c["family"] == "snowball" else args.e08_scores_root
        sp = StoragePath(prefix_join(root, f"{cid}.json"))
        if sp.exists():
            docs[cid] = json.loads(sp.read_text())
        else:
            missing.append(cid)

    rep_doc = None
    rep_sp = StoragePath(prefix_join(args.rno_scores_root, "snowball-v0.2-repeat.json"))
    if rep_sp.exists():
        rep_doc = json.loads(rep_sp.read_text())

    # 10 reasoned C variants + clean axis ablations.
    # Each spec: (id, label, sign, kwargs)
    # sign = +1 means higher is better, -1 means lower is better.
    variant_specs: list[tuple[str, str, int, dict[str, Any]]] = [
        ("C0_v1_k6_6dom_acc", "C0: v1 baseline (K=6 plausible, 6dom, unnorm acc)", +1,
         {"domains": ALL_6_DOMAINS, "pool_recipe": "v1_plausible", "k": 6, "metric": "acc"}),
        ("C1_v1_k6_6dom_accN", "C1: v1 byte-norm (K=6 plausible, 6dom, acc_norm)", +1,
         {"domains": ALL_6_DOMAINS, "pool_recipe": "v1_plausible", "k": 6, "metric": "acc_norm"}),
        ("C2_k6_5dom_accN", "C2: Drop tool_schemas (K=6 plausible, 5dom, acc_norm)", +1,
         {"domains": FIVE_REAL_DOMAINS, "pool_recipe": "v1_plausible", "k": 6, "metric": "acc_norm"}),
        ("C3_k16_5dom_winrate", "C3: K=16 mixed, 5dom, byte-norm pairwise win-rate (AUC)", +1,
         {"domains": FIVE_REAL_DOMAINS, "pool_recipe": "mixed", "k": 16, "metric": "winrate_norm"}),
        ("C4_k16_5dom_zbits", "C4: K=16 mixed, 5dom, per-Q z-scored choice loss (zbits)", -1,
         {"domains": FIVE_REAL_DOMAINS, "pool_recipe": "mixed", "k": 16, "metric": "zbits_norm"}),
        ("C5_k16_5dom_tempbits", "C5: K=16 mixed, 5dom, per-model temp-calibrated choice loss", -1,
         {"domains": FIVE_REAL_DOMAINS, "pool_recipe": "mixed", "k": 16, "metric": "temp_bits_norm"}),
        ("C6_k16_5dom_mrr", "C6: K=16 mixed, 5dom, byte-norm MRR", +1,
         {"domains": FIVE_REAL_DOMAINS, "pool_recipe": "mixed", "k": 16, "metric": "mrr_norm"}),
        ("C7_k16_5dom_zmargin", "C7: K=16 mixed, 5dom, standardized margin over best distractor", +1,
         {"domains": FIVE_REAL_DOMAINS, "pool_recipe": "mixed", "k": 16, "metric": "zmargin_norm"}),
        ("C8_k6_hard_zbits", "C8: K=6 hard near-miss+same-trace, 5dom, zbits", -1,
         {"domains": FIVE_REAL_DOMAINS, "pool_recipe": "hard_only", "k": 6, "metric": "zbits_norm"}),
        ("C9_trunc4k_k6_zbits", "C9: Truncated <=4k ctx, K=6 mixed, 5dom, zbits", -1,
         {"domains": FIVE_REAL_DOMAINS, "pool_recipe": "mixed", "k": 6, "metric": "zbits_norm", "use_trunc": True}),
        ("C10_midlate_k6_hard_zbits", "C10: Mid+late turns, K=6 hard (near-miss+same-trace), 5dom, zbits", -1,
         {"domains": FIVE_REAL_DOMAINS, "pool_recipe": "hard_only", "k": 6, "metric": "zbits_norm", "turn_third": ("mid", "late")}),
        ("C11_midlate_k6_hard_winrate", "C11: Mid+late turns, K=6 hard, 5dom, byte-norm win-rate (AUC)", +1,
         {"domains": FIVE_REAL_DOMAINS, "pool_recipe": "hard_only", "k": 6, "metric": "winrate_norm", "turn_third": ("mid", "late")}),
        ("C12_midlate_k16_winrate", "C12: Mid+late turns, K=16 mixed, 5dom, byte-norm win-rate (AUC)", +1,
         {"domains": FIVE_REAL_DOMAINS, "pool_recipe": "mixed", "k": 16, "metric": "winrate_norm", "turn_third": ("mid", "late")}),
        # Axis ablations (reported alongside):
        ("ABL_k2_mixed_zbits", "Abl: K=2 mixed, 5dom, zbits", -1,
         {"domains": FIVE_REAL_DOMAINS, "pool_recipe": "mixed", "k": 2, "metric": "zbits_norm"}),
        ("ABL_k4_mixed_zbits", "Abl: K=4 mixed, 5dom, zbits", -1,
         {"domains": FIVE_REAL_DOMAINS, "pool_recipe": "mixed", "k": 4, "metric": "zbits_norm"}),
        ("ABL_k6_mixed_zbits", "Abl: K=6 mixed, 5dom, zbits", -1,
         {"domains": FIVE_REAL_DOMAINS, "pool_recipe": "mixed", "k": 6, "metric": "zbits_norm"}),
        ("ABL_k10_mixed_zbits", "Abl: K=10 mixed, 5dom, zbits", -1,
         {"domains": FIVE_REAL_DOMAINS, "pool_recipe": "mixed", "k": 10, "metric": "zbits_norm"}),
        ("ABL_k6_easy_zbits", "Abl: K=6 easy-only domain, 5dom, zbits", -1,
         {"domains": FIVE_REAL_DOMAINS, "pool_recipe": "easy_only", "k": 6, "metric": "zbits_norm"}),
        ("ABL_k16_6dom_zbits", "Abl: K=16 mixed, ALL 6dom (incl tool_schemas), zbits", -1,
         {"domains": ALL_6_DOMAINS, "pool_recipe": "mixed", "k": 16, "metric": "zbits_norm"}),
        ("ABL_k16_6dom_winrate", "Abl: K=16 mixed, ALL 6dom (incl tool_schemas), winrate", +1,
         {"domains": ALL_6_DOMAINS, "pool_recipe": "mixed", "k": 16, "metric": "winrate_norm"}),
        ("ABL_k16_5dom_allsteps_zbits", "Abl: K=16 mixed, 5dom, all steps (incl non-decisive), zbits", -1,
         {"domains": FIVE_REAL_DOMAINS, "pool_recipe": "mixed", "k": 16, "metric": "zbits_norm", "decisive_only": False}),
        ("ABL_k16_early_zbits", "Abl: K=16 mixed, 5dom, early turns only, zbits", -1,
         {"domains": FIVE_REAL_DOMAINS, "pool_recipe": "mixed", "k": 16, "metric": "zbits_norm", "turn_third": "early"}),
        ("ABL_k16_mid_zbits", "Abl: K=16 mixed, 5dom, mid turns only, zbits", -1,
         {"domains": FIVE_REAL_DOMAINS, "pool_recipe": "mixed", "k": 16, "metric": "zbits_norm", "turn_third": "mid"}),
        ("ABL_k16_late_zbits", "Abl: K=16 mixed, 5dom, late turns only, zbits", -1,
         {"domains": FIVE_REAL_DOMAINS, "pool_recipe": "mixed", "k": 16, "metric": "zbits_norm", "turn_third": "late"}),
    ]

    full23 = [c for c in ckpts if c.get("complete_23") and c["id"] in docs]
    sb_full = [c for c in full23 if c["family"] == "snowball"]
    mo_full = [c for c in full23 if c["family"] == "mochi"]
    mo_rl = [c for c in mo_full if c["stage"] == "rl"]
    sb_all = [c for c in ckpts if c["family"] == "snowball" and c["id"] in docs]
    sb_merges = [c for c in sb_all if c["stage"] == "merge" or c["id"] == "snowball-v0.2"]

    panels_def = (
        ("all_full23_ag6", full23, "agent_6_mean"),
        ("all_full23_swe", full23, "swebench-multilingual"),
        ("all_full23_tb2", full23, "tb2"),
        ("snowball_full23_ag6", sb_full, "agent_6_mean"),
        ("mochi_full23_ag6", mo_full, "agent_6_mean"),
        ("mochi_rl_ag6", mo_rl, "agent_6_mean"),
        ("snowball_all_sweds", sb_all, "swe_ds_mean"),
        ("snowball_merges_sweds", sb_merges, "swe_ds_mean"),
    )

    results_by_split: dict[str, dict[str, Any]] = {}
    for split_name in ("dev", "held_out", "full"):
        sp_arg = None if split_name == "full" else split_name
        # Precompute per-model temperature scale on this split for 5-dom and 6-dom.
        temps_5 = {cid: compute_model_norm_scale(d, FIVE_REAL_DOMAINS, sp_arg) for cid, d in docs.items()}
        temps_6 = {cid: compute_model_norm_scale(d, ALL_6_DOMAINS, sp_arg) for cid, d in docs.items()}
        rep_temp_5 = compute_model_norm_scale(rep_doc, FIVE_REAL_DOMAINS, sp_arg) if rep_doc else 1.0
        rep_temp_6 = compute_model_norm_scale(rep_doc, ALL_6_DOMAINS, sp_arg) if rep_doc else 1.0

        split_out: dict[str, Any] = {}
        for vid, label, sign, kw in variant_specs:
            vals: dict[str, float] = {}
            noises: dict[str, float] = {}
            doms = kw["domains"]
            for cid, doc in docs.items():
                mt = (temps_5[cid] if doms == FIVE_REAL_DOMAINS else temps_6[cid])
                m, by_dom = evaluate_variant_on_doc(doc, split=sp_arg, model_temp=mt, **kw)
                vals[cid] = m
                noises[cid] = item_bootstrap_sd(by_dom)

            rep_diff = None
            if rep_doc is not None and "snowball-v0.2" in vals:
                rmt = rep_temp_5 if doms == FIVE_REAL_DOMAINS else rep_temp_6
                rep_val, _ = evaluate_variant_on_doc(rep_doc, split=sp_arg, model_temp=rmt, **kw)
                rep_diff = abs(vals["snowball-v0.2"] - rep_val)

            panel_metrics = {}
            for pname, grp, tgt in panels_def:
                sub = [c for c in grp if c["scores"].get(tgt) is not None and not math.isnan(vals[c["id"]])]
                if len(sub) < 3:
                    continue
                x = np.array([vals[c["id"]] for c in sub], dtype=np.float64)
                y = np.array([c["scores"][tgt] for c in sub], dtype=np.float64)
                rho, lo, hi = bootstrap_corr_ci(x, y, sign)
                sig_sd = float(np.std(x, ddof=1))
                item_sd = float(np.sqrt(np.mean([noises[c["id"]] ** 2 for c in sub])))
                # Adjacent-pair resolution: fraction of pairs separated by > 1 item_sd and > 2 repeat_diffs.
                n_pairs = 0
                res_item = 0
                res_rep = 0
                for i in range(len(x)):
                    for j in range(i + 1, len(x)):
                        n_pairs += 1
                        diff = abs(x[i] - x[j])
                        if item_sd > 0 and diff > item_sd:
                            res_item += 1
                        if rep_diff is not None and diff > max(2.0 * rep_diff, 1e-9):
                            res_rep += 1
                panel_metrics[pname] = {
                    "n": len(sub),
                    "spearman": round(rho, 4),
                    "ci95": [round(lo, 4) if not math.isnan(lo) else None, round(hi, 4) if not math.isnan(hi) else None],
                    "pearson": round(float(pearsonr(sign * x, y)[0]), 4) if np.std(x) > 0 else None,
                    "kendall": round(float(kendalltau(sign * x, y)[0]), 4) if np.std(x) > 0 else None,
                    "signal_sd": round(sig_sd, 5),
                    "item_noise_sd": round(item_sd, 5),
                    "item_snr": round(sig_sd / item_sd, 2) if item_sd > 0 else None,
                    "serve_snr": round(sig_sd / rep_diff, 1) if (rep_diff is not None and rep_diff > 0) else (999.0 if rep_diff == 0 else None),
                    "pair_res_item": round(res_item / max(n_pairs, 1), 3),
                    "pair_res_serve": round(res_rep / max(n_pairs, 1), 3) if rep_diff is not None else None,
                }

            split_out[vid] = {
                "label": label,
                "sign": sign,
                "repeat_serve_abs_diff": round(rep_diff, 6) if rep_diff is not None else None,
                "panels": panel_metrics,
                "per_checkpoint": {cid: round(v, 5) for cid, v in vals.items()},
            }
        results_by_split[split_name] = split_out

    cost = {}
    for fam in ("snowball", "mochi"):
        fdocs = [d for d in docs.values() if d.get("family") == fam]
        if not fdocs:
            continue
        cost[fam] = {
            "n_scored": len(fdocs),
            "mean_startup_s": round(float(np.mean([d["timing"]["startup_seconds"] for d in fdocs])), 1),
            "mean_scoring_s": round(float(np.mean([d["timing"]["scoring_seconds"] for d in fdocs])), 1),
            "mean_total_s": round(float(np.mean([d["timing"]["total_seconds"] for d in fdocs])), 1),
            "mean_gpu_hours": round(float(np.mean([d["timing"]["gpu_hours"] for d in fdocs])), 3),
            "mean_tokens_M": round(float(np.mean([d["timing"]["tokens_scored"] for d in fdocs])) / 1e6, 2),
        }

    report = {
        "scored_checkpoints": sorted(docs.keys()),
        "missing_checkpoints": missing,
        "has_repeat_control": rep_doc is not None,
        "position_bias_audit": position_bias_audit(docs, split="full" if False else None),
        "cost": cost,
        "splits": results_by_split,
    }
    StoragePath(args.out_s3).write_text(json.dumps(report, indent=2))
    print("=== PHASE 2 STEP 1 REPORT ===")
    compact = dict(report)
    compact["splits"] = {
        sp: {
            vid: {k: v for k, v in vdict.items() if k != "per_checkpoint"}
            for vid, vdict in spdict.items()
        }
        for sp, spdict in results_by_split.items()
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
