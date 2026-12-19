#!/usr/bin/env python3
"""Global reduce for Stack v3 resolvability census: exact permissive & full-corpus resolution, depth, and yield."""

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
    max_nodes_cap: int = 128,
) -> dict[str, Any]:
    """BFS reachable dependency closure per repo; reports both raw closure and capped-1M realistic context yields."""
    depths: list[int] = []
    num_repos_list: list[int] = []
    total_tokens_list: list[int] = []
    bucket_docs: dict[str, int] = {name: 0 for name, _, _ in LENGTH_BUCKETS}
    bucket_tokens: dict[str, int] = {name: 0 for name, _, _ in LENGTH_BUCKETS}
    # Realistic capped yield: each cross-repo dependency repo contributes min(repo_tokens, 64k)
    # because file-level AST resolution pulls referenced modules rather than the entire dependency repo.
    realistic_bucket_docs: dict[str, int] = {name: 0 for name, _, _ in LENGTH_BUCKETS}
    realistic_bucket_tokens: dict[str, int] = {name: 0 for name, _, _ in LENGTH_BUCKETS}
    depth_hist: collections.Counter[int] = collections.Counter()

    for root in repo_ids:
        visited: dict[int, int] = {root: 0}
        queue = collections.deque([(root, 0)])
        root_tok = repo_tokens.get(root, 0)
        tot_tok = root_tok
        real_tok = root_tok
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
                    v_tok = repo_tokens.get(v, 0)
                    tot_tok += v_tok
                    real_tok += min(v_tok, 65_536)
                    queue.append((v, d + 1))
                    if len(visited) >= max_nodes_cap:
                        break
        depths.append(max_d)
        depth_hist[min(max_d, 10)] += 1
        num_repos_list.append(len(visited))
        total_tokens_list.append(tot_tok)
        b = _bucket_name(tot_tok)
        bucket_docs[b] += 1
        bucket_tokens[b] += min(tot_tok, 1_048_576)
        rb = _bucket_name(real_tok)
        realistic_bucket_docs[rb] += 1
        realistic_bucket_tokens[rb] += min(real_tok, 1_048_576)

    return {
        "repos_evaluated": len(repo_ids),
        "repos_with_cross_repo_dep": sum(1 for d in depths if d >= 1),
        "depth_percentiles": _percentiles(depths),
        "depth_histogram_capped10": {str(k): int(v) for k, v in sorted(depth_hist.items())},
        "repos_per_closure_percentiles": _percentiles(num_repos_list),
        "tokens_per_closure_percentiles": _percentiles(total_tokens_list),
        "raw_closure_bucket_docs": bucket_docs,
        "raw_closure_bucket_tokens_capped1M": bucket_tokens,
        "file_level_est_bucket_docs": realistic_bucket_docs,
        "file_level_est_bucket_tokens_capped1M": realistic_bucket_tokens,
    }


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
            if k in ("total_corpus_shards", "selected_shards", "num_tasks", "nonperm_edge_stride"):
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
    nonperm_stride = int(merged_stats.get("nonperm_edge_stride", 1))
    print(
        f"Loaded {len(stat_files)} stat parts. shards={merged_stats.get('shards')}, "
        f"scale_factor={scale_factor:.3f}, nonperm_stride={nonperm_stride}",
        flush=True,
    )

    # 2. Load providers and pick canonical best repo per (lang, pkg_name)
    prov_files = sorted([e for e in fs.ls(f"{base_path}/providers", detail=False) if e.endswith(".parquet")])
    best_any: dict[str, dict[str, tuple[tuple[int, ...], int]]] = collections.defaultdict(dict)
    best_perm: dict[str, dict[str, tuple[tuple[int, ...], int]]] = collections.defaultdict(dict)
    provider_tokens: dict[tuple[str, int], int] = {}

    for idx, pf_path in enumerate(prov_files):
        with fs.open(pf_path, "rb") as fh:
            tbl = pq.read_table(
                fh,
                columns=[
                    "lang",
                    "pkg_name",
                    "repo_id",
                    "stars",
                    "is_fork",
                    "is_permissive",
                    "has_manifest",
                    "total_tokens",
                ],
            )
        cols = tbl.to_pydict()
        n = tbl.num_rows
        for i in range(n):
            lang = cols["lang"][i]
            pkg = cols["pkg_name"][i]
            rid = int(cols["repo_id"][i])
            is_perm = bool(cols["is_permissive"][i])
            tot_tok = int(cols["total_tokens"][i])
            rank = (
                1 if is_perm else 0,
                1 if cols["has_manifest"][i] else 0,
                0 if cols["is_fork"][i] else 1,
                int(cols["stars"][i]),
                tot_tok,
            )
            cur = best_any[lang].get(pkg)
            if cur is None or rank > cur[0]:
                best_any[lang][pkg] = (rank, rid)
            if is_perm:
                cur_p = best_perm[lang].get(pkg)
                if cur_p is None or rank > cur_p[0]:
                    best_perm[lang][pkg] = (rank, rid)
            provider_tokens[(lang, rid)] = tot_tok
        if (idx + 1) % 50 == 0 or (idx + 1) == len(prov_files):
            print(f"Loaded {idx + 1}/{len(prov_files)} provider files ({time.time() - t0:.1f}s)", flush=True)

    pkg_map_any: dict[str, dict[str, int]] = {
        lang: {pkg: val[1] for pkg, val in d.items()} for lang, d in best_any.items()
    }
    pkg_map_perm: dict[str, dict[str, int]] = {
        lang: {pkg: val[1] for pkg, val in d.items()} for lang, d in best_perm.items()
    }
    del best_any, best_perm

    # 3. Load repo_edges and resolve imports per language
    edge_files = sorted([e for e in fs.ls(f"{base_path}/repo_edges", detail=False) if e.endswith(".parquet")])
    lang_summary: dict[str, dict[str, Any]] = {}
    for lang in ("Go", "Rust", "Python", "JS/TS"):
        lang_summary[lang] = {
            "unique_provided_pkgs_any": len(pkg_map_any.get(lang, {})),
            "unique_provided_pkgs_permissive": len(pkg_map_perm.get(lang, {})),
            "repos_sampled_nonperm": 0,
            "repos_permissive": 0,
            "files_permissive": 0,
            "tokens_permissive": 0,
            # Weighted all-repo imports (perm * 1 + nonperm * nonperm_stride)
            "all_same_repo_imports": 0,
            "all_stdlib_imports": 0,
            "all_cross_repo_resolved_any": 0,
            "all_cross_repo_resolved_perm": 0,
            "all_unresolved_external": 0,
            "all_unresolved_local": 0,
            # Exact permissive-only imports
            "perm_same_repo_imports": 0,
            "perm_stdlib_imports": 0,
            "perm_cross_repo_resolved_perm": 0,
            "perm_cross_repo_resolved_any": 0,
            "perm_unresolved_external": 0,
            "perm_unresolved_local": 0,
        }

    perm_adj: dict[str, dict[int, list[int]]] = {l: {} for l in ("Go", "Rust", "Python", "JS/TS")}
    perm_tokens: dict[str, dict[int, int]] = {l: {} for l in ("Go", "Rust", "Python", "JS/TS")}
    pretrain_adj: dict[str, dict[int, list[int]]] = {l: {} for l in ("Go", "Rust", "Python", "JS/TS")}
    pretrain_tokens: dict[str, dict[int, int]] = {l: {} for l in ("Go", "Rust", "Python", "JS/TS")}
    pretrain_nonperm_roots: dict[str, list[int]] = {l: [] for l in ("Go", "Rust", "Python", "JS/TS")}

    # Seed pretrain_tokens with all known provider repos so cross-repo targets have accurate token counts
    for (lang, rid), tok in provider_tokens.items():
        if lang in pretrain_tokens:
            pretrain_tokens[lang][rid] = tok

    for idx, ef_path in enumerate(edge_files):
        with fs.open(ef_path, "rb") as fh:
            tbl = pq.read_table(
                fh,
                columns=[
                    "lang",
                    "repo_id",
                    "is_permissive",
                    "num_files",
                    "total_tokens",
                    "same_repo_imports",
                    "stdlib_imports",
                    "unresolved_local_imports",
                    "external_pkgs",
                    "external_pkg_counts",
                ],
            )
        cols = tbl.to_pydict()
        n = tbl.num_rows
        for i in range(n):
            lang = cols["lang"][i]
            s = lang_summary[lang]
            rid = int(cols["repo_id"][i])
            is_perm = bool(cols["is_permissive"][i])
            w = 1 if is_perm else nonperm_stride
            n_files = int(cols["num_files"][i])
            tot_tok = int(cols["total_tokens"][i])
            same_r = int(cols["same_repo_imports"][i])
            std_r = int(cols["stdlib_imports"][i])
            unres_l = int(cols["unresolved_local_imports"][i])

            s["all_same_repo_imports"] += same_r * w
            s["all_stdlib_imports"] += std_r * w
            s["all_unresolved_local"] += unres_l * w
            if not is_perm:
                s["repos_sampled_nonperm"] += 1

            if is_perm:
                s["repos_permissive"] += 1
                s["files_permissive"] += n_files
                s["tokens_permissive"] += tot_tok
                s["perm_same_repo_imports"] += same_r
                s["perm_stdlib_imports"] += std_r
                s["perm_unresolved_local"] += unres_l

            p_map_any = pkg_map_any.get(lang, {})
            p_map_perm = pkg_map_perm.get(lang, {})
            ext_pkgs = cols["external_pkgs"][i] or []
            ext_cnts = cols["external_pkg_counts"][i] or []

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
                    s["all_cross_repo_resolved_any"] += cnt * w
                    targets_any.append(t_any)
                else:
                    s["all_unresolved_external"] += cnt * w

                if t_perm is not None and t_perm != rid:
                    s["all_cross_repo_resolved_perm"] += cnt * w

                if is_perm:
                    if t_perm is not None and t_perm != rid:
                        s["perm_cross_repo_resolved_perm"] += cnt
                        targets_perm.append(t_perm)
                    else:
                        s["perm_unresolved_external"] += cnt
                    if t_any is not None and t_any != rid:
                        s["perm_cross_repo_resolved_any"] += cnt

            pretrain_tokens[lang][rid] = tot_tok
            if targets_any:
                pretrain_adj[lang][rid] = list(dict.fromkeys(targets_any))
            if is_perm:
                perm_tokens[lang][rid] = tot_tok
                if targets_perm:
                    perm_adj[lang][rid] = list(dict.fromkeys(targets_perm))
            else:
                pretrain_nonperm_roots[lang].append(rid)

        if (idx + 1) % 50 == 0 or (idx + 1) == len(edge_files):
            print(f"Processed {idx + 1}/{len(edge_files)} edge files ({time.time() - t0:.1f}s)", flush=True)

    # 4. Compute resolution percentages, closure depth, and projected full-corpus token yields
    for lang in ("Go", "Rust", "Python", "JS/TS"):
        s = lang_summary[lang]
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
        s["rates_pretraining_policy_non_stdlib"] = {
            "same_repo_pct": round(100.0 * s["all_same_repo_imports"] / max(1, all_non_std), 2),
            "cross_repo_in_stack_v3_pct": round(100.0 * s["all_cross_repo_resolved_any"] / max(1, all_non_std), 2),
            "neither_pct": round(
                100.0 * (s["all_unresolved_external"] + s["all_unresolved_local"]) / max(1, all_non_std), 2
            ),
        }
        s["rates_permissive_only_non_stdlib"] = {
            "same_repo_pct": round(100.0 * s["perm_same_repo_imports"] / max(1, perm_non_std), 2),
            "cross_repo_in_stack_v3_perm_pct": round(
                100.0 * s["perm_cross_repo_resolved_perm"] / max(1, perm_non_std), 2
            ),
            "neither_pct": round(
                100.0 * (s["perm_unresolved_external"] + s["perm_unresolved_local"]) / max(1, perm_non_std), 2
            ),
        }

        # PRIMARY: Stack v3 pretraining policy (permissive + no_license)
        # Evaluate closure over up to 250k sampled non-permissive roots (scaled by nonperm_stride * sub_scale)
        # plus permissive roots (in pretrain_adj)
        np_roots = pretrain_nonperm_roots[lang]
        cap_np = min(len(np_roots), 250_000)
        np_sub_scale = (len(np_roots) / max(1, cap_np)) * nonperm_stride * scale_factor
        np_closure = _compute_closure_metrics(np_roots[:cap_np], pretrain_tokens[lang], pretrain_adj[lang])

        perm_rids = list(perm_tokens[lang].keys())
        p_in_pretrain = _compute_closure_metrics(perm_rids, pretrain_tokens[lang], pretrain_adj[lang])

        pretrain_docs = {
            k: int(round(np_closure["file_level_est_bucket_docs"][k] * np_sub_scale + p_in_pretrain["file_level_est_bucket_docs"][k] * scale_factor))
            for k, _, _ in LENGTH_BUCKETS
        }
        pretrain_toks_B = {
            k: round(
                (np_closure["file_level_est_bucket_tokens_capped1M"][k] * np_sub_scale
                 + p_in_pretrain["file_level_est_bucket_tokens_capped1M"][k] * scale_factor) / 1e9,
                3,
            )
            for k, _, _ in LENGTH_BUCKETS
        }
        pretrain_raw_toks_B = {
            k: round(
                (np_closure["raw_closure_bucket_tokens_capped1M"][k] * np_sub_scale
                 + p_in_pretrain["raw_closure_bucket_tokens_capped1M"][k] * scale_factor) / 1e9,
                3,
            )
            for k, _, _ in LENGTH_BUCKETS
        }
        s["pretraining_policy_closure"] = {
            "nonperm_roots_evaluated": cap_np,
            "nonperm_effective_scale": round(np_sub_scale, 3),
            "nonperm_with_cross_repo_dep_pct": round(100.0 * np_closure["repos_with_cross_repo_dep"] / max(1, cap_np), 2),
            "depth_percentiles_nonperm": np_closure["depth_percentiles"],
            "depth_histogram_nonperm": np_closure["depth_histogram_capped10"],
            "repos_per_closure_percentiles_nonperm": np_closure["repos_per_closure_percentiles"],
            "tokens_per_closure_percentiles_nonperm": np_closure["tokens_per_closure_percentiles"],
            "projected_full_corpus_raw_tokens_B": pretrain_raw_toks_B,
            "projected_full_corpus_file_level_est_docs": pretrain_docs,
            "projected_full_corpus_file_level_est_tokens_B": pretrain_toks_B,
        }

        # SECONDARY: Strict permissive-only
        closure = _compute_closure_metrics(perm_rids, perm_tokens[lang], perm_adj[lang])
        closure["projected_full_corpus_raw_tokens_B"] = {
            k: round((v * scale_factor) / 1e9, 3) for k, v in closure["raw_closure_bucket_tokens_capped1M"].items()
        }
        closure["projected_full_corpus_file_level_est_docs"] = {
            k: int(round(v * scale_factor)) for k, v in closure["file_level_est_bucket_docs"].items()
        }
        closure["projected_full_corpus_file_level_est_tokens_B"] = {
            k: round((v * scale_factor) / 1e9, 3)
            for k, v in closure["file_level_est_bucket_tokens_capped1M"].items()
        }
        s["permissive_only_closure"] = closure

    report = {
        "input_prefix": in_prefix,
        "scale_factor": round(scale_factor, 3),
        "nonperm_edge_stride": nonperm_stride,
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
