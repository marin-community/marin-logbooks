"""Cross-repository dependency-linked code context builder for Python, Go, Rust, and JS/TS.

Resolves intra-repo and cross-repo dependencies recursively at the AST / syntax level,
enforces configurable license filtering (``stack_v3_pretraining`` or ``permissive_only``),
pins every source repo by ``commit_id``, caps cross-repo file repetition, and orders files
topologically (definitions before uses) across repos in Stack v3 header style.
"""

from __future__ import annotations

import collections
import dataclasses
import heapq
import os
import re
from pathlib import PurePosixPath
from typing import Any, Protocol

from crossrepo.licenses import LicensePolicy, classify_file_license
from crossrepo.parsers import (
    PYTHON_STDLIB,
    GoFileInfo,
    JsTsFileInfo,
    PythonImport,
    RustFileInfo,
    estimate_tokens,
    is_go_stdlib,
    parse_cargo_toml,
    parse_go_file,
    parse_go_mod,
    parse_jsts_file,
    parse_python_file,
    parse_rust_file,
    resolve_python_relative_module,
)

REPOSITORY_HEADER = "Repository:"
FILE_HEADER = "File:"
SERIALIZATION_FORMAT = "crossrepo_topological_defs_before_uses_v1"

JSTS_EXTS: tuple[str, ...] = (".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs")

LENGTH_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("32k-64k", 32_768, 65_536),
    ("64k-128k", 65_536, 131_072),
    ("128k-256k", 131_072, 262_144),
    ("256k-1M", 262_144, 1_048_576),
    ("1M+", 1_048_576, 10**12),
)


def classify_length_bucket(tokens: int) -> str:
    if tokens < 32_768:
        return "<32k"
    for name, lo, hi in LENGTH_BUCKETS:
        if lo <= tokens < hi:
            return name
    return "1M+"


@dataclasses.dataclass(frozen=True)
class PermissiveFile:
    repo_id: int
    repo_path: str
    commit_id: str
    file_path: str
    content_id: str
    content: str
    license: str
    est_tokens: int


@dataclasses.dataclass
class ParsedRepo:
    repo_id: int
    repo_path: str
    commit_id: str
    language: str  # "Python", "Go", "Rust", or "JS/TS"
    files_by_path: dict[str, PermissiveFile]
    # Python-specific indices
    py_mod_to_file: dict[str, str] = dataclasses.field(default_factory=dict)
    py_file_symbols: dict[str, frozenset[str]] = dataclasses.field(default_factory=dict)
    py_symbol_to_files: dict[str, list[str]] = dataclasses.field(default_factory=dict)
    py_file_imports: dict[str, tuple[PythonImport, ...]] = dataclasses.field(default_factory=dict)
    # Go-specific indices
    go_module_path: str = ""
    go_dir_to_files: dict[str, list[str]] = dataclasses.field(default_factory=dict)
    go_file_symbols: dict[str, frozenset[str]] = dataclasses.field(default_factory=dict)
    go_file_info: dict[str, GoFileInfo] = dataclasses.field(default_factory=dict)
    # Rust-specific indices
    rust_crate_names: tuple[str, ...] = ()
    rust_entry_files: tuple[str, ...] = ()
    rust_file_info: dict[str, RustFileInfo] = dataclasses.field(default_factory=dict)
    # JS/TS-specific indices
    jsts_entry_files: tuple[str, ...] = ()
    jsts_file_info: dict[str, JsTsFileInfo] = dataclasses.field(default_factory=dict)


class RepoProvider(Protocol):
    """Protocol for fetching parsed repos by (repo_id, language)."""

    def get_repo(self, repo_id: int, language: str) -> ParsedRepo | None: ...


def _matches_language_ext(file_path: str, language: str) -> bool:
    if language == "Python":
        return file_path.endswith(".py")
    if language == "Go":
        return file_path.endswith(".go") and not file_path.endswith("_test.go")
    if language == "Rust":
        return file_path.endswith(".rs")
    if language == "JS/TS":
        return file_path.endswith(JSTS_EXTS) and "node_modules/" not in file_path
    return False


def build_parsed_repo(
    raw_row: dict[str, Any],
    language: str,
    *,
    license_policy: LicensePolicy = LicensePolicy.STACK_V3_PRETRAINING,
    eager_parse: bool = True,
) -> ParsedRepo | None:
    """Filter a raw Stack v3 repository row to files passing ``license_policy`` for ``language``."""
    repo_id = int(raw_row.get("repo_id") or 0)
    repo_path = str(raw_row.get("repo_path") or "")
    commit_id = str(raw_row.get("commit_id") or "")
    if not commit_id:
        return None

    seen: dict[tuple[str, str], dict[str, Any]] = {}
    for f in raw_row.get("files") or []:
        seen.setdefault((f.get("file_path") or "", f.get("content_id") or ""), f)
    dedup_files = list(seen.values())

    files_by_path: dict[str, PermissiveFile] = {}
    go_mod_path = ""
    rust_crates: list[str] = []

    if language == "Go":
        for f in dedup_files:
            fp = f.get("file_path") or ""
            if fp == "go.mod" or fp.endswith("/go.mod"):
                info = parse_go_mod(f.get("content") or "")
                if info:
                    go_mod_path = info.module_path
                    if fp == "go.mod":
                        break
        if not go_mod_path and repo_path and "/" in repo_path:
            go_mod_path = f"github.com/{repo_path}"
    elif language == "Rust":
        for f in dedup_files:
            fp = f.get("file_path") or ""
            if PurePosixPath(fp).name == "Cargo.toml":
                cinfo = parse_cargo_toml(f.get("content") or "")
                if cinfo.crate_name:
                    rust_crates.append(cinfo.crate_name)

    for f in dedup_files:
        fp = f.get("file_path") or ""
        if bool(f.get("is_vendor")) or not _matches_language_ext(fp, language):
            continue
        allowed, lic_label = classify_file_license(f, policy=license_policy)
        if not allowed:
            continue
        content = f.get("content") or ""
        if not content.strip():
            continue
        # Skip minified JS/TS bundles in context assembly
        if language == "JS/TS" and len(content) > 4096:
            n_lines = content.count("\n") + 1
            if (len(content) / n_lines) > 400:
                continue
        files_by_path[fp] = PermissiveFile(
            repo_id=repo_id,
            repo_path=repo_path,
            commit_id=commit_id,
            file_path=fp,
            content_id=str(f.get("content_id") or ""),
            content=content,
            license=lic_label,
            est_tokens=estimate_tokens(content),
        )

    if not files_by_path:
        return None

    parsed = ParsedRepo(
        repo_id=repo_id,
        repo_path=repo_path,
        commit_id=commit_id,
        language=language,
        files_by_path=files_by_path,
        go_module_path=go_mod_path,
        rust_crate_names=tuple(dict.fromkeys(rust_crates)),
    )

    if language == "Python":
        sym_to_files: dict[str, list[str]] = collections.defaultdict(list)
        for fp, pf in files_by_path.items():
            parts = list(PurePosixPath(fp).parts)
            norm = parts[1:] if parts and parts[0] == "src" and len(parts) > 1 else parts
            if not norm:
                continue
            mod_parts = norm[:-1] if norm[-1] == "__init__.py" else norm[:-1] + [norm[-1][:-3]]
            if mod_parts:
                parsed.py_mod_to_file[".".join(mod_parts)] = fp
            if eager_parse:
                pinfo = parse_python_file(pf.content, extract_symbols=True)
                parsed.py_file_imports[fp] = pinfo.imports
                syms = frozenset(pinfo.defined_symbols)
                parsed.py_file_symbols[fp] = syms
                for s in syms:
                    sym_to_files[s].append(fp)
        if eager_parse:
            parsed.py_symbol_to_files = dict(sym_to_files)
    elif language == "Go":
        dir_to_files: dict[str, list[str]] = collections.defaultdict(list)
        for fp, pf in sorted(files_by_path.items()):
            d = str(PurePosixPath(fp).parent)
            d = "" if d == "." else d
            dir_to_files[d].append(fp)
            if eager_parse:
                ginfo = parse_go_file(pf.content, extract_symbols=True)
                parsed.go_file_info[fp] = ginfo
                parsed.go_file_symbols[fp] = frozenset(ginfo.exported_symbols)
        parsed.go_dir_to_files = dict(dir_to_files)
    elif language == "Rust":
        entries: list[str] = []
        for fp, pf in sorted(files_by_path.items()):
            if eager_parse:
                parsed.rust_file_info[fp] = parse_rust_file(pf.content)
            if fp.endswith("src/lib.rs") or fp == "lib.rs" or fp.endswith("/lib.rs"):
                entries.append(fp)
        if not entries:
            entries = sorted(files_by_path.keys(), key=lambda p: (p.count("/"), p))[:4]
        parsed.rust_entry_files = tuple(entries[:4])
    elif language == "JS/TS":
        entries = []
        for fp, pf in sorted(files_by_path.items()):
            if eager_parse:
                parsed.jsts_file_info[fp] = parse_jsts_file(pf.content)
            name = PurePosixPath(fp).name
            if name in ("index.ts", "index.js", "index.tsx", "index.mjs", "mod.ts"):
                entries.append(fp)
        entries.sort(key=lambda p: (p.count("/"), p))
        if not entries:
            entries = sorted(files_by_path.keys(), key=lambda p: (p.count("/"), p))[:4]
        parsed.jsts_entry_files = tuple(entries[:4])

    return parsed


def _resolve_go_module_prefix(imp: str, go_pkg_map: dict[str, int]) -> tuple[int, str] | None:
    if imp in go_pkg_map:
        return go_pkg_map[imp], imp
    parts = imp.split("/")
    for i in range(len(parts) - 1, 1, -1):
        prefix = "/".join(parts[:i])
        if prefix in go_pkg_map:
            return go_pkg_map[prefix], prefix
    return None


def topological_order_defs_before_uses(
    nodes: list[tuple[int, str]],
    uses_edges: dict[tuple[int, str], set[tuple[int, str]]],
    depths: dict[tuple[int, str], int],
    node_sort_key: dict[tuple[int, str], tuple[str, str]],
) -> list[tuple[int, str]]:
    """Order ``nodes`` so definitions precede their uses (Kahn's algorithm with deterministic cycle breaking)."""
    node_set = set(nodes)
    dependents: dict[tuple[int, str], set[tuple[int, str]]] = {n: set() for n in nodes}
    in_degree: dict[tuple[int, str], int] = {n: 0 for n in nodes}

    for u, deps in uses_edges.items():
        if u not in node_set:
            continue
        for v in deps:
            if v in node_set and v != u:
                if u not in dependents[v]:
                    dependents[v].add(u)
                    in_degree[u] += 1

    ready: list[tuple[int, str, str, tuple[int, str]]] = []
    for n in nodes:
        if in_degree[n] == 0:
            rp, fp = node_sort_key[n]
            heapq.heappush(ready, (-depths.get(n, 0), rp, fp, n))

    ordered: list[tuple[int, str]] = []
    emitted: set[tuple[int, str]] = set()

    while len(ordered) < len(nodes):
        while ready:
            _, _, _, cur = heapq.heappop(ready)
            if cur in emitted:
                continue
            emitted.add(cur)
            ordered.append(cur)
            for user in dependents[cur]:
                in_degree[user] -= 1
                if in_degree[user] == 0 and user not in emitted:
                    rp, fp = node_sort_key[user]
                    heapq.heappush(ready, (-depths.get(user, 0), rp, fp, user))

        if len(ordered) < len(nodes):
            remaining = [n for n in nodes if n not in emitted]
            best = min(
                remaining,
                key=lambda n: (in_degree[n], -depths.get(n, 0), node_sort_key[n][0], node_sort_key[n][1]),
            )
            rp, fp = node_sort_key[best]
            heapq.heappush(ready, (-depths.get(best, 0), rp, fp, best))

    return ordered


def format_crossrepo_context(ordered_files: list[PermissiveFile]) -> str:
    """Serialize ordered files in Stack v3 style with commit-pinned Repository headers."""
    sections: list[str] = []
    last_repo_key: tuple[str, str] | None = None
    for pf in ordered_files:
        repo_key = (pf.repo_path, pf.commit_id)
        if repo_key != last_repo_key:
            sections.append(f"{REPOSITORY_HEADER} {pf.repo_path}@{pf.commit_id}")
            last_repo_key = repo_key
        sections.append(f"{FILE_HEADER} {pf.file_path}\n{pf.content}")
    return "\n\n".join(sections)


def _python_resolve_neighbors(
    cur_repo: ParsedRepo,
    cur_file: PermissiveFile,
    pkg_to_repo: dict[str, int],
    provider: RepoProvider,
) -> list[tuple[int, str]]:
    cached_imports = cur_repo.py_file_imports.get(cur_file.file_path)
    if cached_imports is None:
        cached_imports = parse_python_file(cur_file.content, extract_symbols=False).imports
        cur_repo.py_file_imports[cur_file.file_path] = cached_imports
    targets: list[tuple[int, str]] = []
    seen: set[tuple[int, str]] = set()

    def _add(rid: int, fp: str) -> None:
        key = (rid, fp)
        if key not in seen and key != (cur_repo.repo_id, cur_file.file_path):
            seen.add(key)
            targets.append(key)

    for imp in cached_imports:
        if imp.level > 0:
            resolved_mod = resolve_python_relative_module(cur_file.file_path, imp.level, imp.module)
            if resolved_mod in cur_repo.py_mod_to_file:
                _add(cur_repo.repo_id, cur_repo.py_mod_to_file[resolved_mod])
            for nm in imp.names:
                cand = f"{resolved_mod}.{nm}" if resolved_mod else nm
                if cand in cur_repo.py_mod_to_file:
                    _add(cur_repo.repo_id, cur_repo.py_mod_to_file[cand])
                elif nm in cur_repo.py_symbol_to_files:
                    for sfp in cur_repo.py_symbol_to_files[nm][:2]:
                        _add(cur_repo.repo_id, sfp)
            continue

        if not imp.module:
            continue
        top = imp.module.split(".", 1)[0]
        if top in PYTHON_STDLIB:
            continue

        matched_local = False
        if imp.module in cur_repo.py_mod_to_file:
            _add(cur_repo.repo_id, cur_repo.py_mod_to_file[imp.module])
            matched_local = True
        for nm in imp.names:
            cand = f"{imp.module}.{nm}"
            if cand in cur_repo.py_mod_to_file:
                _add(cur_repo.repo_id, cur_repo.py_mod_to_file[cand])
                matched_local = True
        if matched_local:
            continue

        target_rid = pkg_to_repo.get(top)
        if target_rid is None or target_rid == cur_repo.repo_id:
            continue
        target_repo = provider.get_repo(target_rid, "Python")
        if target_repo is None:
            continue

        hit_exact = False
        if imp.module in target_repo.py_mod_to_file:
            _add(target_rid, target_repo.py_mod_to_file[imp.module])
            hit_exact = True
        for nm in imp.names:
            cand = f"{imp.module}.{nm}"
            if cand in target_repo.py_mod_to_file:
                _add(target_rid, target_repo.py_mod_to_file[cand])
                hit_exact = True
            elif nm in target_repo.py_symbol_to_files:
                for sfp in target_repo.py_symbol_to_files[nm][:2]:
                    _add(target_rid, sfp)
                    hit_exact = True
        if not hit_exact and top in target_repo.py_mod_to_file:
            _add(target_rid, target_repo.py_mod_to_file[top])

    return targets


def _go_resolve_neighbors(
    cur_repo: ParsedRepo,
    cur_file: PermissiveFile,
    pkg_to_repo: dict[str, int],
    provider: RepoProvider,
) -> list[tuple[int, str]]:
    ginfo = cur_repo.go_file_info.get(cur_file.file_path)
    if ginfo is None:
        ginfo = parse_go_file(cur_file.content, extract_symbols=True)
        cur_repo.go_file_info[cur_file.file_path] = ginfo
    refs_by_ident: dict[str, set[str]] = collections.defaultdict(set)
    for ident, sym in ginfo.referenced_qualified:
        refs_by_ident[ident].add(sym)

    targets: list[tuple[int, str]] = []
    seen: set[tuple[int, str]] = set()

    def _add(rid: int, fp: str) -> None:
        key = (rid, fp)
        if key not in seen and key != (cur_repo.repo_id, cur_file.file_path):
            seen.add(key)
            targets.append(key)

    def _select_go_dir_files(repo: ParsedRepo, subdir: str, wanted_syms: set[str]) -> list[str]:
        candidates = repo.go_dir_to_files.get(subdir, [])
        if not candidates:
            return []
        if wanted_syms:
            matched = [fp for fp in candidates if repo.go_file_symbols.get(fp, frozenset()) & wanted_syms]
            if matched:
                return matched[:8]
        return candidates[:4]

    for alias, imp in ginfo.imports:
        if is_go_stdlib(imp):
            continue
        ident = alias if (alias and alias not in ("_", ".")) else imp.rstrip("/").rsplit("/", 1)[-1]
        if re.fullmatch(r"v\d+", ident) and "/" in imp:
            ident = imp.rstrip("/").rsplit("/", 2)[-2]
        ident = ident.replace("-", "_")
        wanted = refs_by_ident.get(ident, set())

        mod = cur_repo.go_module_path
        if mod and (imp == mod or imp.startswith(mod + "/")):
            sub = "" if imp == mod else imp[len(mod) + 1 :]
            for fp in _select_go_dir_files(cur_repo, sub, wanted):
                _add(cur_repo.repo_id, fp)
            continue

        res = _resolve_go_module_prefix(imp, pkg_to_repo)
        if res is None:
            continue
        target_rid, matched_mod = res
        if target_rid == cur_repo.repo_id:
            continue
        target_repo = provider.get_repo(target_rid, "Go")
        if target_repo is None:
            continue
        sub = "" if imp == matched_mod else imp[len(matched_mod) + 1 :]
        picked = _select_go_dir_files(target_repo, sub, wanted)
        if not picked and "" in target_repo.go_dir_to_files:
            picked = _select_go_dir_files(target_repo, "", wanted)
        for fp in picked:
            _add(target_rid, fp)

    return targets


def _rust_resolve_neighbors(
    cur_repo: ParsedRepo,
    cur_file: PermissiveFile,
    pkg_to_repo: dict[str, int],
    provider: RepoProvider,
) -> list[tuple[int, str]]:
    rinfo = cur_repo.rust_file_info.get(cur_file.file_path)
    if rinfo is None:
        rinfo = parse_rust_file(cur_file.content)
        cur_repo.rust_file_info[cur_file.file_path] = rinfo

    targets: list[tuple[int, str]] = []
    seen: set[tuple[int, str]] = set()

    def _add(rid: int, fp: str) -> None:
        key = (rid, fp)
        if key not in seen and key != (cur_repo.repo_id, cur_file.file_path):
            seen.add(key)
            targets.append(key)

    parent = str(PurePosixPath(cur_file.file_path).parent)
    parent = "" if parent == "." else parent
    for lref in rinfo.local_refs:
        if lref.startswith("mod:"):
            mname = lref[4:]
            for cand in (
                f"{parent}/{mname}.rs" if parent else f"{mname}.rs",
                f"{parent}/{mname}/mod.rs" if parent else f"{mname}/mod.rs",
            ):
                if cand in cur_repo.files_by_path:
                    _add(cur_repo.repo_id, cand)
                    break
        elif lref == "crate":
            for ep in cur_repo.rust_entry_files[:2]:
                _add(cur_repo.repo_id, ep)

    local_crates = set(cur_repo.rust_crate_names)
    for crate in rinfo.external_crates:
        if crate in local_crates:
            for ep in cur_repo.rust_entry_files[:2]:
                _add(cur_repo.repo_id, ep)
            continue
        target_rid = pkg_to_repo.get(crate)
        if target_rid is None or target_rid == cur_repo.repo_id:
            continue
        target_repo = provider.get_repo(target_rid, "Rust")
        if target_repo is None:
            continue
        for ep in target_repo.rust_entry_files[:2]:
            _add(target_rid, ep)

    return targets


def _resolve_js_relative_path(cur_file: str, rel_spec: str, files_by_path: dict[str, PermissiveFile]) -> str | None:
    cur_dir = PurePosixPath(cur_file).parent
    base = str(PurePosixPath(os.path.normpath(str(cur_dir / rel_spec)))).lstrip("./")
    if base in files_by_path:
        return base
    for ext in JSTS_EXTS:
        if base + ext in files_by_path:
            return base + ext
        if f"{base}/index{ext}" in files_by_path:
            return f"{base}/index{ext}"
    return None


def _jsts_resolve_neighbors(
    cur_repo: ParsedRepo,
    cur_file: PermissiveFile,
    pkg_to_repo: dict[str, int],
    provider: RepoProvider,
) -> list[tuple[int, str]]:
    jinfo = cur_repo.jsts_file_info.get(cur_file.file_path)
    if jinfo is None:
        jinfo = parse_jsts_file(cur_file.content)
        cur_repo.jsts_file_info[cur_file.file_path] = jinfo

    targets: list[tuple[int, str]] = []
    seen: set[tuple[int, str]] = set()

    def _add(rid: int, fp: str) -> None:
        key = (rid, fp)
        if key not in seen and key != (cur_repo.repo_id, cur_file.file_path):
            seen.add(key)
            targets.append(key)

    for rel in jinfo.relative_imports:
        target = _resolve_js_relative_path(cur_file.file_path, rel, cur_repo.files_by_path)
        if target:
            _add(cur_repo.repo_id, target)

    for pkg in jinfo.package_imports:
        target_rid = pkg_to_repo.get(pkg)
        if target_rid is None or target_rid == cur_repo.repo_id:
            continue
        target_repo = provider.get_repo(target_rid, "JS/TS")
        if target_repo is None:
            continue
        for ep in target_repo.jsts_entry_files[:2]:
            _add(target_rid, ep)

    return targets


@dataclasses.dataclass
class BuiltContext:
    context_id: str
    language: str
    root_repo_id: int
    root_repo_path: str
    root_commit_id: str
    root_file_path: str
    text: str
    total_tokens: int
    length_bucket: str
    dependency_depth: int
    num_repos: int
    num_files: int
    cross_repo_tokens: int
    cross_repo_token_fraction: float
    included_repos: list[dict[str, Any]]
    included_files: list[dict[str, Any]]
    content_ids: list[str]
    serialization_format: str = SERIALIZATION_FORMAT


def build_dependency_context(
    *,
    root_repo_id: int,
    root_file_path: str,
    language: str,
    pkg_to_repo: dict[str, int],
    provider: RepoProvider,
    max_tokens: int = 262_144,
    max_depth: int = 12,
    max_files: int = 400,
    cross_file_use_counts: dict[str, int] | None = None,
    max_cross_file_uses: int | None = None,
) -> BuiltContext | None:
    """Recursively resolve dependencies from ``(root_repo_id, root_file_path)`` and emit a topologically ordered context."""
    root_repo = provider.get_repo(root_repo_id, language)
    if root_repo is None or root_file_path not in root_repo.files_by_path:
        return None

    root_key = (root_repo_id, root_file_path)
    root_pf = root_repo.files_by_path[root_file_path]
    if root_pf.est_tokens > max_tokens:
        return None

    included: dict[tuple[int, str], PermissiveFile] = {root_key: root_pf}
    depths: dict[tuple[int, str], int] = {root_key: 0}
    uses_edges: dict[tuple[int, str], set[tuple[int, str]]] = collections.defaultdict(set)
    total_tokens = root_pf.est_tokens

    queue: collections.deque[tuple[int, str, int]] = collections.deque([(root_repo_id, root_file_path, 0)])

    while queue and len(included) < max_files and total_tokens < max_tokens:
        cur_rid, cur_fp, cur_d = queue.popleft()
        if cur_d >= max_depth:
            continue
        cur_repo = provider.get_repo(cur_rid, language)
        if cur_repo is None:
            continue
        cur_pf = cur_repo.files_by_path.get(cur_fp)
        if cur_pf is None:
            continue

        if language == "Python":
            neighbors = _python_resolve_neighbors(cur_repo, cur_pf, pkg_to_repo, provider)
        elif language == "Go":
            neighbors = _go_resolve_neighbors(cur_repo, cur_pf, pkg_to_repo, provider)
        elif language == "Rust":
            neighbors = _rust_resolve_neighbors(cur_repo, cur_pf, pkg_to_repo, provider)
        elif language == "JS/TS":
            neighbors = _jsts_resolve_neighbors(cur_repo, cur_pf, pkg_to_repo, provider)
        else:
            neighbors = []

        for n_rid, n_fp in neighbors:
            n_key = (n_rid, n_fp)
            if n_key in included:
                uses_edges[(cur_rid, cur_fp)].add(n_key)
                continue
            n_repo = provider.get_repo(n_rid, language)
            if n_repo is None or n_fp not in n_repo.files_by_path:
                continue
            n_pf = n_repo.files_by_path[n_fp]
            # Enforce optional cross-repo file repetition cap to prevent oversampling popular library files
            if (
                n_rid != root_repo_id
                and cross_file_use_counts is not None
                and max_cross_file_uses is not None
                and cross_file_use_counts.get(n_pf.content_id, 0) >= max_cross_file_uses
            ):
                continue
            if total_tokens + n_pf.est_tokens > max_tokens:
                continue
            included[n_key] = n_pf
            depths[n_key] = cur_d + 1
            uses_edges[(cur_rid, cur_fp)].add(n_key)
            total_tokens += n_pf.est_tokens
            queue.append((n_rid, n_fp, cur_d + 1))
            if len(included) >= max_files or total_tokens >= max_tokens:
                break

    nodes = list(included.keys())
    node_sort_key = {k: (pf.repo_path, pf.file_path) for k, pf in included.items()}
    ordered_keys = topological_order_defs_before_uses(nodes, uses_edges, depths, node_sort_key)
    ordered_files = [included[k] for k in ordered_keys]

    text = format_crossrepo_context(ordered_files)
    final_tokens = estimate_tokens(text)
    cross_tokens = sum(pf.est_tokens for pf in ordered_files if pf.repo_id != root_repo_id)
    sum_file_tokens = max(1, sum(pf.est_tokens for pf in ordered_files))

    repos_seen: dict[int, dict[str, Any]] = {}
    files_meta: list[dict[str, Any]] = []
    for k, pf in zip(ordered_keys, ordered_files):
        repos_seen.setdefault(
            pf.repo_id,
            {"repo_id": pf.repo_id, "repo_path": pf.repo_path, "commit_id": pf.commit_id},
        )
        files_meta.append(
            {
                "repo_id": pf.repo_id,
                "repo_path": pf.repo_path,
                "commit_id": pf.commit_id,
                "file_path": pf.file_path,
                "content_id": pf.content_id,
                "license": pf.license,
                "est_tokens": pf.est_tokens,
                "depth": depths[k],
                "is_cross_repo": pf.repo_id != root_repo_id,
            }
        )

    return BuiltContext(
        context_id=f"{language.lower().replace('/', '_')}:{root_repo_id}:{root_repo.commit_id[:12]}:{root_file_path}",
        language=language,
        root_repo_id=root_repo_id,
        root_repo_path=root_repo.repo_path,
        root_commit_id=root_repo.commit_id,
        root_file_path=root_file_path,
        text=text,
        total_tokens=final_tokens,
        length_bucket=classify_length_bucket(final_tokens),
        dependency_depth=max(depths.values()) if depths else 0,
        num_repos=len(repos_seen),
        num_files=len(ordered_files),
        cross_repo_tokens=cross_tokens,
        cross_repo_token_fraction=round(cross_tokens / sum_file_tokens, 4),
        included_repos=list(repos_seen.values()),
        included_files=files_meta,
        content_ids=[pf.content_id for pf in ordered_files],
    )
