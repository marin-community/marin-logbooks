#!/usr/bin/env python3
"""Global reduce for Stack v3 resolvability census: resolution rates, depth, and token-yield projection."""

from __future__ import annotations

import argparse
import collections
import json
import os
import time
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from rigging.filesystem.buckets import filesystem_for

LENGTH_BUCKETS = [
    ("<32k", 0, 32_768),
    ("32k-64k", 32_768, 65_536),
    ("64k-128k", 65_536, 131_072),
    ("128k-256k", 131_072, 262_144),
    ("256k-1M", 262_144, 1_048_576),
    ("1M+", 1_048_576, 10**12),
]


def _bucket_name(tokens: int) -> str:
    for name, lo, hi in LENGTH_BUCKETS:
        if lo <= tokens < hi:
            return name
    return "1M+"


def _resolve_go_module(imp: str, go_pkg_map: dict[str, int]) -> int | None:
    """Longest-prefix match a Go import path against indexed go.mod module paths."""
    if imp in go_pkg_map:
        return go_pkg_map[imp]
    parts = imp.split("/")
    for i in range(len(parts) - 1, 1, -1):
        prefix = "/".join(parts[:i])
        if prefix in go_pkg_map:
            return go_pkg_map[prefix]
    return None


def _percentiles(values: list[int]) -> dict[str, int]:
    if not values:
        return {"p50": 0, "p90": 0, "p95": 0, "p99": 0, "max": 0}
    s = sorted(values)
    n = len(s)
    return {
        "p50": s[int(0.50 * (n - 1))],
        "p90": s[int(0.90 * (n - 1))],
        "p95": s[int(0.95 * (n - 1))],
        "p99": s[int(0.99 * (n - 1))],
        "max": s[-1],
    }


def _compute_closure_metrics(
    repo_ids: list[int],
    repo_tokens: dict[int, int],
    adj: dict[int, list[int]],
    max_depth_cap: int = 12,
    max_nodes_cap: int = 200,
) -> tuple[list[int], list[int], list[int], dict[str, int], dict[str, int]]:
    """BFS reachable dependency closure per repo; returns depths, repos_count, tokens, and bucket yields."""
    depths: list[int] = []
    num_repos_list: list[int] = []
    total_tokens_list: list[int] = []
    bucket_docs: dict[str, int] = {name: 0 for name, _, _ in LENGTH_BUCKETS}
    bucket_tokens: dict[str, int] = {name: 0 for name, _, _ in LENGTH_BUCKETS}

    for root in repo_ids:
        visited: dict[int, int] = {root: 0}
        queue = collections.deque([(root, 0)])
        tot_tok = repo_tokens.get(root, 0)
        max_d = 0
        while queue and len(visited) < max_nodes_cap:
            u, d = queue.popleft()
            if d >= max_depth_cap:
                continue
            for v in adj.get(u, ()):
                if v not in visited:
                    visited[v] = d + 1
                    if d + 1 > max_d:
                        max_d = d + 1
                    tot_tok += repo_tokens.get(v, 0)
                    queue.append((v, d + 1))
                    if len(visited) >= max_nodes_cap:
                        break
        depths.append(max_d)
        num_repos_list.append(len(visited))
        total_tokens_list.append(tot_tok)
        b = _bucket_name(tot_tok)
        bucket_docs[b] += 1
        bucket_tokens[b] += tot_tok

    return depths, num_repos_list, total_tokens_list, bucket_docs, bucket_tokens


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-prefix", required=True)
    parser.add_argument("--output-report", required=True)
    args = parser.parse_args()

    t0 = time.time()
    in_prefix = args.input_prefix.rstrip("/")
    fs, base_path = filesystem_for(in_prefix)

    # 1. Merge stats JSONs
    stat_files = sorted([e for e in fs.ls(f"{base_path}/stats", detail=False) if e.endswith(".json")])
    merged_stats: dict[str, Any] = {}
    for sf in stat_files:
        with fs.open(sf, "rb") as fh:
            part = json.loads(fh.read().decode("utf-8"))
        for k, v in part.items():
            if k in ("total_corpus_shards", "selected_shards", "num_tasks"):
                merged_stats[k] = v
            elif k in ("task_idx", "elapsed_sec"):
                continue
            elif isinstance(v, dict):
                cur = merged_stats.setdefault(k, {})
                for sub_k, sub_v in v.items():
                    cur[sub_k] = cur.get(sub_k, 0) + sub_v
            else:
                merged_stats[k] = merged_stats.get(k, 0) + v

    scale_factor = float(merged_stats.get("total_corpus_shards", 8196)) / max(
        1.0, float(merged_stats.get("shards", 1))
    )
    print(f"Loaded {len(stat_files)} stat parts. shards={merged_stats.get('shards')}, scale_factor={scale_factor:.2f}")

    # 2. Load providers and pick canonical best repo per (lang, pkg_name)
    # Two maps: best_any[(lang, pkg)] and best_permissive[(lang, pkg)]
    prov_files = sorted([e for e in fs.ls(f"{base_path}/providers", detail=False) if e.endswith(".parquet")])
    best_any: dict[str, dict[str, tuple[tuple[int, ...], int]]] = collections.defaultdict(dict)
    best_perm: dict[str, dict[str, tuple[tuple[int, ...], int]]] = collections.defaultdict(dict)
    provider_meta: dict[tuple[str, int], dict[str, Any]] = {}

    for pf_path in prov_files:
        with fs.open(pf_path, "rb") as fh:
            tbl = pq.read_table(fh)
        for row in tbl.to_pylist():
            lang = row["lang"]
            pkg = row["pkg_name"]
            rid = int(row["repo_id"])
            is_perm = bool(row["is_permissive"])
            rank = (
                1 if is_perm else 0,
                1 if row["has_manifest"] else 0,
                0 if row["is_fork"] else 1,
                int(row["stars"]),
                int(row["total_tokens"]),
            )
            cur = best_any[lang].get(pkg)
            if cur is None or rank > cur[0]:
                best_any[lang][pkg] = (rank, rid)
            if is_perm:
                cur_p = best_perm[lang].get(pkg)
                if cur_p is None or rank > cur_p[0]:
                    best_perm[lang][pkg] = (rank, rid)
            provider_meta[(lang, rid)] = {
                "repo_path": row["repo_path"],
                "commit_id": row["commit_id"],
                "shard_idx": int(row["shard_idx"]),
                "stars": int(row["stars"]),
                "is_permissive": is_perm,
                "total_tokens": int(row["total_tokens"]),
            }

    pkg_map_any: dict[str, dict[str, int]] = {
        lang: {pkg: val[1] for pkg, val in d.items()} for lang, d in best_any.items()
    }
    pkg_map_perm: dict[str, dict[str, int]] = {
        lang: {pkg: val[1] for pkg, val in d.items()} for lang, d in best_perm.items()
    }

    # 3. Load repo_edges and resolve imports per language
    edge_files = sorted([e for e in fs.ls(f"{base_path}/repo_edges", detail=False) if e.endswith(".parquet")])
    lang_summary: dict[str, dict[str, Any]] = {}
    for lang in ("Go", "Rust", "Python", "JS/TS"):
        lang_summary[lang] = {
            "unique_provided_pkgs_any": len(pkg_map_any.get(lang, {})),
            "unique_provided_pkgs_permissive": len(pkg_map_perm.get(lang, {})),
            "repos_all": 0,
            "repos_permissive": 0,
            "files_all": 0,
            "files_permissive": 0,
            "tokens_all": 0,
            "tokens_permissive": 0,
            # Import counts (all repos)
            "all_same_repo_imports": 0,
            "all_stdlib_imports": 0,
            "all_cross_repo_resolved_any": 0,
            "all_cross_repo_resolved_perm": 0,
            "all_unresolved_external": 0,
            "all_unresolved_local": 0,
            # Import counts (permissive repos only)
            "perm_same_repo_imports": 0,
            "perm_stdlib_imports": 0,
            "perm_cross_repo_resolved_perm": 0,
            "perm_cross_repo_resolved_any": 0,
            "perm_unresolved_external": 0,
            "perm_unresolved_local": 0,
        }

    # Inter-repo graphs for closure depth & yield estimation
    perm_adj: dict[str, dict[int, list[int]]] = {l: {} for l in ("Go", "Rust", "Python", "JS/TS")}
    perm_tokens: dict[str, dict[int, int]] = {l: {} for l in ("Go", "Rust", "Python", "JS/TS")}
    any_adj: dict[str, dict[int, list[int]]] = {l: {} for l in ("Go", "Rust", "Python", "JS/TS")}
    any_tokens: dict[str, dict[int, int]] = {l: {} for l in ("Go", "Rust", "Python", "JS/TS")}

    for ef_path in edge_files:
        with fs.open(ef_path, "rb") as fh:
            tbl = pq.read_table(fh)
        for row in tbl.to_pylist():
            lang = row["lang"]
            s = lang_summary[lang]
            rid = int(row["repo_id"])
            is_perm = bool(row["is_permissive"])
            n_files = int(row["num_files"])
            tot_tok = int(row["total_tokens"])
            same_r = int(row["same_repo_imports"])
            std_r = int(row["stdlib_imports"])
            unres_l = int(row["unresolved_local_imports"])

            s["repos_all"] += 1
            s["files_all"] += n_files
            s["tokens_all"] += tot_tok
            s["all_same_repo_imports"] += same_r
            s["all_stdlib_imports"] += std_r
            s["all_unresolved_local"] += unres_l

            if is_perm:
                s["repos_permissive"] += 1
                s["files_permissive"] += n_files
                s["tokens_permissive"] += tot_tok
                s["perm_same_repo_imports"] += same_r
                s["perm_stdlib_imports"] += std_r
                s["perm_unresolved_local"] += unres_l

            p_map_any = pkg_map_any.get(lang, {})
            p_map_perm = pkg_map_perm.get(lang, {})
            ext_pkgs = row["external_pkgs"] or []
            ext_cnts = row["external_pkg_counts"] or []

            targets_any: list[int] = []
            targets_perm: list[int] = []
            for pkg, cnt in zip(ext_pkgs, ext_cnts):
                cnt = int(cnt)
                if lang == "Go":
                    t_any = _resolve_go_module(pkg, p_map_any)
                    t_perm = _resolve_go_module(pkg, p_map_perm)
                else:
                    t_any = p_map_any.get(pkg)
                    t_perm = p_map_perm.get(pkg)

                if t_any is not None and t_any != rid:
                    s["all_cross_repo_resolved_any"] += cnt
                    targets_any.append(t_any)
                else:
                    s["all_unresolved_external"] += cnt

                if t_perm is not None and t_perm != rid:
                    s["all_cross_repo_resolved_perm"] += cnt

                if is_perm:
                    if t_perm is not None and t_perm != rid:
                        s["perm_cross_repo_resolved_perm"] += cnt
                        targets_perm.append(t_perm)
                    else:
                        s["perm_unresolved_external"] += cnt
                    if t_any is not None and t_any != rid:
                        s["perm_cross_repo_resolved_any"] += cnt

            any_tokens[lang][rid] = tot_tok
            if targets_any:
                any_adj[lang][rid] = list(dict.fromkeys(targets_any))
            if is_perm:
                perm_tokens[lang][rid] = tot_tok
                if targets_perm:
                    perm_adj[lang][rid] = list(dict.fromkeys(targets_perm))

    # 4. Compute resolution percentages, closure depth, and projected full-corpus token yields
    for lang in ("Go", "Rust", "Python", "JS/TS"):
        s = lang_summary[lang]
        # Non-stdlib import denominators
        all_non_std = (
            s["all_same_repo_imports"]
            + s["all_cross_repo_resolved_any"]
            + s["all_unresolved_external"]
            + s["all_unresolved_local"]
        )
        perm_non_std = (
            s["perm_same_repo_imports"]
            + s["perm_cross_repo_resolved_perm"]
            + s["perm_unresolved_external"]
            + s["perm_unresolved_local"]
        )
        s["rates_all_non_stdlib"] = {
            "same_repo_pct": round(100.0 * s["all_same_repo_imports"] / max(1, all_non_std), 2),
            "cross_repo_in_stack_v3_pct": round(100.0 * s["all_cross_repo_resolved_any"] / max(1, all_non_std), 2),
            "neither_pct": round(
                100.0 * (s["all_unresolved_external"] + s["all_unresolved_local"]) / max(1, all_non_std), 2
            ),
        }
        s["rates_permissive_non_stdlib"] = {
            "same_repo_pct": round(100.0 * s["perm_same_repo_imports"] / max(1, perm_non_std), 2),
            "cross_repo_in_stack_v3_perm_pct": round(
                100.0 * s["perm_cross_repo_resolved_perm"] / max(1, perm_non_std), 2
            ),
            "neither_pct": round(
                100.0 * (s["perm_unresolved_external"] + s["perm_unresolved_local"]) / max(1, perm_non_std), 2
            ),
        }

        # Closure metrics on permissive repos (with >=1 cross-repo edge AND all permissive repos)
        perm_rids = list(perm_tokens[lang].keys())
        p_depths, p_nrepos, p_toks, p_bdocs, p_btoks = _compute_closure_metrics(
            perm_rids, perm_tokens[lang], perm_adj[lang]
        )
        s["permissive_closure"] = {
            "repos_evaluated": len(perm_rids),
            "repos_with_cross_repo_dep": sum(1 for d in p_depths if d >= 1),
            "depth_percentiles": _percentiles(p_depths),
            "repos_per_closure_percentiles": _percentiles(p_nrepos),
            "tokens_per_closure_percentiles": _percentiles(p_toks),
            "sample_bucket_docs": p_bdocs,
            "sample_bucket_tokens": p_btoks,
            "projected_full_corpus_bucket_docs": {k: int(round(v * scale_factor)) for k, v in p_bdocs.items()},
            "projected_full_corpus_bucket_tokens_B": {
                k: round((v * scale_factor) / 1e9, 3) for k, v in p_btoks.items()
            },
        }

        # Also report closure metrics on all repos (for upper-bound / no_license comparison)
        any_rids = list(any_tokens[lang].keys())[:200_000]  # cap at 200k for fast BFS if huge
        any_scale = scale_factor * (len(any_tokens[lang]) / max(1, len(any_rids)))
        a_depths, a_nrepos, a_toks, a_bdocs, a_btoks = _compute_closure_metrics(
            any_rids, any_tokens[lang], any_adj[lang]
        )
        s["all_repos_closure"] = {
            "repos_evaluated": len(any_rids),
            "repos_with_cross_repo_dep": sum(1 for d in a_depths if d >= 1),
            "depth_percentiles": _percentiles(a_depths),
            "tokens_per_closure_percentiles": _percentiles(a_toks),
            "projected_full_corpus_bucket_tokens_B": {
                k: round((v * any_scale) / 1e9, 3) for k, v in a_btoks.items()
            },
        }

    report = {
        "input_prefix": in_prefix,
        "scale_factor": round(scale_factor, 3),
        "elapsed_sec": round(time.time() - t0, 2),
        "corpus_stats": merged_stats,
        "languages": lang_summary,
    }

    out_fs, out_path = filesystem_for(args.output_report)
    with out_fs.open(out_path, "wb") as fh:
        fh.write(json.dumps(report, indent=2).encode("utf-8"))

    out_dir = os.environ.get("IRIS_OUTPUT_DIR")
    if out_dir:
        (Path(out_dir) / "census_report.json").write_text(json.dumps(report, indent=2))

    print("=== CENSUS REPORT ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
