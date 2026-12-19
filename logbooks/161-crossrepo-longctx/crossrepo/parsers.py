"""Syntax-aware import, manifest, and symbol extractors for Go, Rust, Python, and JS/TS."""

from __future__ import annotations

import ast
import configparser
import dataclasses
import json
import re
import sys
import tomllib
import warnings
from pathlib import PurePosixPath
from typing import Any

warnings.filterwarnings("ignore", category=SyntaxWarning)

PYTHON_STDLIB: frozenset[str] = frozenset(sys.stdlib_module_names) | frozenset(
    {"__future__", "builtins", "typing_extensions"}
)
# Exclude typing_extensions from stdlib so we measure it accurately as third-party
PYTHON_STDLIB = frozenset(sys.stdlib_module_names) | frozenset({"__future__", "builtins"})

RUST_STDLIB: frozenset[str] = frozenset({"std", "core", "alloc", "proc_macro", "test"})

NODE_BUILTINS: frozenset[str] = frozenset(
    {
        "assert",
        "async_hooks",
        "buffer",
        "child_process",
        "cluster",
        "console",
        "constants",
        "crypto",
        "dgram",
        "diagnostics_channel",
        "dns",
        "domain",
        "events",
        "fs",
        "http",
        "http2",
        "https",
        "inspector",
        "module",
        "net",
        "os",
        "path",
        "perf_hooks",
        "process",
        "punycode",
        "querystring",
        "readline",
        "repl",
        "stream",
        "string_decoder",
        "sys",
        "timers",
        "tls",
        "trace_events",
        "tty",
        "url",
        "util",
        "v8",
        "vm",
        "wasi",
        "worker_threads",
        "zlib",
    }
)

# Canonical PyPI distribution name (normalized) -> top-level import package name
PYPI_DIST_TO_IMPORT: dict[str, str] = {
    "pillow": "PIL",
    "pyyaml": "yaml",
    "scikit-learn": "sklearn",
    "scikit-image": "skimage",
    "beautifulsoup4": "bs4",
    "opencv-python": "cv2",
    "opencv-python-headless": "cv2",
    "python-dateutil": "dateutil",
    "pycryptodome": "Crypto",
    "pyjwt": "jwt",
    "pyopenssl": "OpenSSL",
    "python-dotenv": "dotenv",
    "attrs": "attr",
    "protobuf": "google.protobuf",
    "google-protobuf": "google.protobuf",
    "grpcio": "grpc",
    "pymongo": "pymongo",
    "psycopg2-binary": "psycopg2",
    "mysqlclient": "MySQLdb",
    "pymysql": "pymysql",
    "pynacl": "nacl",
    "python-magic": "magic",
    "pytz": "pytz",
    "websocket-client": "websocket",
    "python-slugify": "slugify",
    "pygments": "pygments",
    "pytest": "pytest",
    "pytorch-lightning": "pytorch_lightning",
    "torch": "torch",
    "torchvision": "torchvision",
    "transformers": "transformers",
    "huggingface-hub": "huggingface_hub",
    "fastapi": "fastapi",
    "pydantic": "pydantic",
    "sqlalchemy": "sqlalchemy",
    "flask": "flask",
    "django": "django",
    "requests": "requests",
    "httpx": "httpx",
    "aiohttp": "aiohttp",
    "numpy": "numpy",
    "scipy": "scipy",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
    "click": "click",
    "typer": "typer",
    "rich": "rich",
    "celery": "celery",
    "redis": "redis",
    "boto3": "boto3",
    "botocore": "botocore",
    "cryptography": "cryptography",
    "jinja2": "jinja2",
    "werkzeug": "werkzeug",
    "starlette": "starlette",
    "uvicorn": "uvicorn",
    "gunicorn": "gunicorn",
    "tornado": "tornado",
    "twisted": "twisted",
    "scrapy": "scrapy",
    "lxml": "lxml",
    "urllib3": "urllib3",
    "certifi": "certifi",
    "idna": "idna",
    "charset-normalizer": "charset_normalizer",
    "packaging": "packaging",
    "setuptools": "setuptools",
    "wheel": "wheel",
    "pip": "pip",
    "tqdm": "tqdm",
    "loguru": "loguru",
    "structlog": "structlog",
    "tenacity": "tenacity",
    "marshmallow": "marshmallow",
    "jsonschema": "jsonschema",
    "networkx": "networkx",
    "sympy": "sympy",
    "polars": "polars",
    "pyarrow": "pyarrow",
    "duckdb": "duckdb",
    "ray": "ray",
    "jax": "jax",
    "flax": "flax",
    "optax": "optax",
    "einops": "einops",
    "datasets": "datasets",
    "tokenizers": "tokenizers",
    "accelerate": "accelerate",
    "peft": "peft",
    "vllm": "vllm",
    "openai": "openai",
    "anthropic": "anthropic",
    "langchain": "langchain",
}


def normalize_pypi_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.strip().lower())


def normalize_rust_crate(name: str) -> str:
    return name.strip().replace("-", "_")


# ---------------------------------------------------------------------------
# Go parsers
# ---------------------------------------------------------------------------

_GO_MODULE_RE = re.compile(r"^\s*module\s+(\S+)", re.MULTILINE)
_GO_REQUIRE_SINGLE_RE = re.compile(r"^\s*require\s+([^\s(]\S*)\s+v?\S+", re.MULTILINE)
_GO_REQUIRE_BLOCK_RE = re.compile(r"require\s*\((.*?)\)", re.DOTALL)
_GO_REQUIRE_LINE_RE = re.compile(r"^\s*(\S+)\s+v?\S+", re.MULTILINE)


@dataclasses.dataclass(frozen=True)
class GoModInfo:
    module_path: str
    requires: tuple[str, ...]


def parse_go_mod(content: str) -> GoModInfo | None:
    cleaned = re.sub(r"//[^\n]*", "", content)
    m = _GO_MODULE_RE.search(cleaned)
    if not m:
        return None
    mod_path = m.group(1).strip().strip('"').strip("'")
    requires: list[str] = []
    for rm in _GO_REQUIRE_SINGLE_RE.finditer(cleaned):
        requires.append(rm.group(1).strip().strip('"'))
    for block in _GO_REQUIRE_BLOCK_RE.finditer(cleaned):
        for lm in _GO_REQUIRE_LINE_RE.finditer(block.group(1)):
            dep = lm.group(1).strip().strip('"')
            if dep:
                requires.append(dep)
    return GoModInfo(module_path=mod_path, requires=tuple(dict.fromkeys(requires)))


_GO_COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
_GO_PACKAGE_RE = re.compile(r"^\s*package\s+([A-Za-z_][A-Za-z0-9_]*)", re.MULTILINE)
_GO_IMPORT_BLOCK_RE = re.compile(r"\bimport\s*\(([^)]{0,65536})\)")
_GO_IMPORT_SINGLE_RE = re.compile(r'\bimport\s+(?:([A-Za-z_.][A-Za-z0-9_.]*)\s+)?"([^"\n]{1,300})"')
_GO_IMPORT_ITEM_RE = re.compile(r'(?:([A-Za-z_.][A-Za-z0-9_.]*)\s+)?"([^"\n]{1,300})"')
_GO_EXPORTED_DECL_RE = re.compile(
    r"^\s*(?:func\s+(?:\([^)]*\)\s*)?|type\s+|const\s+|var\s+)([A-Z][A-Za-z0-9_]*)\b",
    re.MULTILINE,
)

MAX_PARSE_CHARS = 512_000


@dataclasses.dataclass(frozen=True)
class GoFileInfo:
    package_name: str
    imports: tuple[tuple[str, str], ...]  # (alias_or_empty, import_path)
    exported_symbols: tuple[str, ...]
    referenced_qualified: tuple[tuple[str, str], ...]  # (pkg_ident, Symbol)


def is_go_stdlib(import_path: str) -> bool:
    if not import_path:
        return False
    first = import_path.split("/", 1)[0]
    if first == "C":
        return True
    return "." not in first


def parse_go_file(content: str, *, extract_symbols: bool = False) -> GoFileInfo:
    if len(content) > MAX_PARSE_CHARS:
        content = content[:MAX_PARSE_CHARS]
    stripped = _GO_COMMENT_RE.sub("", content)
    pkg_match = _GO_PACKAGE_RE.search(stripped)
    pkg_name = pkg_match.group(1) if pkg_match else ""

    imports: list[tuple[str, str]] = []
    seen_paths: set[str] = set()
    for block in _GO_IMPORT_BLOCK_RE.finditer(stripped):
        for item in _GO_IMPORT_ITEM_RE.finditer(block.group(1)):
            alias = item.group(1) or ""
            imp_path = item.group(2).strip()
            if imp_path and imp_path not in seen_paths:
                seen_paths.add(imp_path)
                imports.append((alias, imp_path))
    for single in _GO_IMPORT_SINGLE_RE.finditer(stripped):
        alias = single.group(1) or ""
        imp_path = single.group(2).strip()
        if imp_path and imp_path not in seen_paths:
            seen_paths.add(imp_path)
            imports.append((alias, imp_path))

    exported: tuple[str, ...] = ()
    referenced: tuple[tuple[str, str], ...] = ()
    if extract_symbols:
        exported = tuple(dict.fromkeys(_GO_EXPORTED_DECL_RE.findall(stripped)))
        # Find qualified references `<ident>.<UpperSymbol>` for imported package names
        pkg_idents: set[str] = set()
        for alias, imp_path in imports:
            if alias and alias not in ("_", "."):
                pkg_idents.add(alias)
            elif not alias:
                tail = imp_path.rstrip("/").rsplit("/", 1)[-1]
                # Handle version suffix like /v2
                if re.fullmatch(r"v\d+", tail) and "/" in imp_path:
                    tail = imp_path.rstrip("/").rsplit("/", 2)[-2]
                tail = tail.replace("-", "_")
                pkg_idents.add(tail)
        if pkg_idents:
            refs = set()
            for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\.([A-Z][A-Za-z0-9_]*)\b", stripped):
                if m.group(1) in pkg_idents:
                    refs.add((m.group(1), m.group(2)))
            referenced = tuple(sorted(refs))

    return GoFileInfo(
        package_name=pkg_name,
        imports=tuple(imports),
        exported_symbols=exported,
        referenced_qualified=referenced,
    )


# ---------------------------------------------------------------------------
# Python parsers
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class PythonManifestInfo:
    dist_name: str | None
    dependencies: tuple[str, ...]


def parse_pyproject_toml(content: str) -> PythonManifestInfo:
    try:
        data = tomllib.loads(content)
    except Exception:
        return PythonManifestInfo(dist_name=None, dependencies=())
    if not isinstance(data, dict):
        return PythonManifestInfo(dist_name=None, dependencies=())
    project = data.get("project")
    if not isinstance(project, dict):
        project = {}
    tool = data.get("tool")
    poetry = tool.get("poetry") if isinstance(tool, dict) else {}
    if not isinstance(poetry, dict):
        poetry = {}
    dist_name = project.get("name") or poetry.get("name")
    if isinstance(dist_name, str):
        dist_name = normalize_pypi_name(dist_name)
    else:
        dist_name = None

    deps: list[str] = []
    raw_proj_deps = project.get("dependencies")
    if isinstance(raw_proj_deps, list):
        for raw_dep in raw_proj_deps:
            if isinstance(raw_dep, str):
                m = re.match(r"^\s*([A-Za-z0-9_.-]+)", raw_dep)
                if m:
                    deps.append(normalize_pypi_name(m.group(1)))
    if isinstance(poetry.get("dependencies"), dict):
        for k in poetry["dependencies"]:
            if isinstance(k, str) and k.lower() != "python":
                deps.append(normalize_pypi_name(k))
    return PythonManifestInfo(dist_name=dist_name, dependencies=tuple(dict.fromkeys(deps)))


def parse_setup_cfg(content: str) -> PythonManifestInfo:
    cp = configparser.ConfigParser()
    try:
        cp.read_string(content)
    except Exception:
        return PythonManifestInfo(dist_name=None, dependencies=())
    dist_name = cp.get("metadata", "name", fallback=None)
    if dist_name:
        dist_name = normalize_pypi_name(dist_name)
    deps: list[str] = []
    raw_req = cp.get("options", "install_requires", fallback="")
    for line in raw_req.splitlines():
        m = re.match(r"^\s*([A-Za-z0-9_.-]+)", line)
        if m:
            deps.append(normalize_pypi_name(m.group(1)))
    return PythonManifestInfo(dist_name=dist_name, dependencies=tuple(dict.fromkeys(deps)))


def parse_setup_py(content: str) -> PythonManifestInfo:
    dist_name: str | None = None
    deps: list[str] = []
    try:
        tree = ast.parse(content)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn_name = ""
                if isinstance(node.func, ast.Name):
                    fn_name = node.func.id
                elif isinstance(node.func, ast.Attribute):
                    fn_name = node.func.attr
                if fn_name == "setup":
                    for kw in node.keywords:
                        if kw.arg == "name" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                            dist_name = normalize_pypi_name(kw.value.value)
                        elif kw.arg == "install_requires" and isinstance(kw.value, (ast.List, ast.Tuple)):
                            for elt in kw.value.elts:
                                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                                    m = re.match(r"^\s*([A-Za-z0-9_.-]+)", elt.value)
                                    if m:
                                        deps.append(normalize_pypi_name(m.group(1)))
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        m = re.search(r'\bname\s*=\s*["\']([A-Za-z0-9_.-]+)["\']', content)
        if m:
            dist_name = normalize_pypi_name(m.group(1))
    return PythonManifestInfo(dist_name=dist_name, dependencies=tuple(dict.fromkeys(deps)))


@dataclasses.dataclass(frozen=True)
class PythonImport:
    module: str  # e.g., "os.path" or "foo.bar" (empty if `from . import x`)
    level: int  # 0 = absolute, >0 = relative dots
    names: tuple[str, ...]  # imported symbols/submodules


@dataclasses.dataclass(frozen=True)
class PythonFileInfo:
    imports: tuple[PythonImport, ...]
    defined_symbols: tuple[str, ...]
    parse_ok: bool


_PY_FALLBACK_IMPORT_RE = re.compile(
    r"^\s*(?:from\s+(\.*)([A-Za-z_][A-Za-z0-9_.]*)?\s+import\s+([^\n#]+)|import\s+([A-Za-z_][A-Za-z0-9_.,\s]*))",
    re.MULTILINE,
)


def parse_python_file(content: str, *, extract_symbols: bool = False) -> PythonFileInfo:
    if len(content) > MAX_PARSE_CHARS:
        return PythonFileInfo(imports=(), defined_symbols=(), parse_ok=False)
    imports: list[PythonImport] = []
    defined: list[str] = []
    try:
        tree = ast.parse(content)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append(PythonImport(module=alias.name, level=0, names=()))
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                names = tuple(a.name for a in node.names if a.name != "*")
                imports.append(PythonImport(module=mod, level=node.level, names=names))
        if extract_symbols:
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    defined.append(node.name)
                elif isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            defined.append(target.id)
                elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    defined.append(node.target.id)
        return PythonFileInfo(imports=tuple(imports), defined_symbols=tuple(dict.fromkeys(defined)), parse_ok=True)
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        # Regex fallback for Python 2, null-byte, or deeply nested files
        for m in _PY_FALLBACK_IMPORT_RE.finditer(content):
            if m.group(4):
                for part in m.group(4).split(","):
                    mod = part.strip().split()[0] if part.strip() else ""
                    if mod:
                        imports.append(PythonImport(module=mod, level=0, names=()))
            else:
                dots = m.group(1) or ""
                mod = m.group(2) or ""
                raw_names = m.group(3) or ""
                names = tuple(
                    p.strip().split()[0] for p in raw_names.strip("()").split(",") if p.strip() and p.strip() != "*"
                )
                imports.append(PythonImport(module=mod, level=len(dots), names=names))
        return PythonFileInfo(imports=tuple(imports), defined_symbols=(), parse_ok=False)


def resolve_python_relative_module(file_path: str, level: int, module: str) -> str:
    """Resolve a relative Python import against ``file_path`` into a repo-relative dotted path."""
    parts = list(PurePosixPath(file_path).parts)
    if not parts:
        return module
    # Drop filename; for __init__.py the directory IS the package
    if parts[-1] == "__init__.py":
        pkg_parts = parts[:-1]
    else:
        pkg_parts = parts[:-1]
    # level=1 means current package, level=2 means parent, etc.
    up = level - 1
    if up > len(pkg_parts):
        return module
    base = pkg_parts[: len(pkg_parts) - up] if up > 0 else pkg_parts
    # Strip leading src/ if present
    if base and base[0] == "src":
        base = base[1:]
    if module:
        return ".".join(base + module.split("."))
    return ".".join(base)


# ---------------------------------------------------------------------------
# Rust parsers
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class CargoTomlInfo:
    crate_name: str | None
    dependencies: tuple[str, ...]


def parse_cargo_toml(content: str) -> CargoTomlInfo:
    try:
        data = tomllib.loads(content)
    except Exception:
        return CargoTomlInfo(crate_name=None, dependencies=())
    if not isinstance(data, dict):
        return CargoTomlInfo(crate_name=None, dependencies=())
    pkg = data.get("package")
    if not isinstance(pkg, dict):
        pkg = {}
    lib = data.get("lib")
    if not isinstance(lib, dict):
        lib = {}
    raw_name = lib.get("name") or pkg.get("name")
    crate_name = normalize_rust_crate(raw_name) if isinstance(raw_name, str) and raw_name.strip() else None

    deps: list[str] = []
    for section in ("dependencies", "dev-dependencies", "build-dependencies"):
        sec = data.get(section)
        if isinstance(sec, dict):
            for k in sec:
                if isinstance(k, str):
                    deps.append(normalize_rust_crate(k))
    ws = data.get("workspace")
    if isinstance(ws, dict) and isinstance(ws.get("dependencies"), dict):
        for k in ws["dependencies"]:
            if isinstance(k, str):
                deps.append(normalize_rust_crate(k))
    return CargoTomlInfo(crate_name=crate_name, dependencies=tuple(dict.fromkeys(deps)))


_RUST_COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
_RUST_USE_RE = re.compile(r"\buse\s+(?:::\s*)?([A-Za-z_][A-Za-z0-9_]*)\s*(?:::|;|\s+as\b)")
_RUST_EXTERN_CRATE_RE = re.compile(r"\bextern\s+crate\s+([A-Za-z_][A-Za-z0-9_]*)\b")
_RUST_MOD_DECL_RE = re.compile(r"\bmod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;")


@dataclasses.dataclass(frozen=True)
class RustFileInfo:
    local_refs: tuple[str, ...]  # crate/self/super + mod declarations
    external_crates: tuple[str, ...]  # normalized crate roots (excluding stdlib)
    stdlib_refs: tuple[str, ...]


def parse_rust_file(content: str) -> RustFileInfo:
    if len(content) > MAX_PARSE_CHARS:
        content = content[:MAX_PARSE_CHARS]
    stripped = _RUST_COMMENT_RE.sub("", content)
    local_refs: list[str] = []
    ext_crates: list[str] = []
    stdlib_refs: list[str] = []

    for m in _RUST_MOD_DECL_RE.finditer(stripped):
        local_refs.append(f"mod:{m.group(1)}")

    for m in _RUST_USE_RE.finditer(stripped):
        root = m.group(1)
        if root in ("crate", "self", "super"):
            local_refs.append(root)
        elif root in RUST_STDLIB:
            stdlib_refs.append(root)
        else:
            ext_crates.append(normalize_rust_crate(root))

    for m in _RUST_EXTERN_CRATE_RE.finditer(stripped):
        root = m.group(1)
        if root in RUST_STDLIB:
            stdlib_refs.append(root)
        else:
            ext_crates.append(normalize_rust_crate(root))

    return RustFileInfo(
        local_refs=tuple(dict.fromkeys(local_refs)),
        external_crates=tuple(dict.fromkeys(ext_crates)),
        stdlib_refs=tuple(dict.fromkeys(stdlib_refs)),
    )


# ---------------------------------------------------------------------------
# JS / TS parsers
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class PackageJsonInfo:
    package_name: str | None
    dependencies: tuple[str, ...]


def parse_package_json(content: str) -> PackageJsonInfo:
    try:
        data = json.loads(content)
    except Exception:
        return PackageJsonInfo(package_name=None, dependencies=())
    if not isinstance(data, dict):
        return PackageJsonInfo(package_name=None, dependencies=())
    name = data.get("name")
    pkg_name = name.strip() if isinstance(name, str) and name.strip() else None
    deps: list[str] = []
    for key in ("dependencies", "devDependencies", "peerDependencies", "optionalDependencies"):
        sec = data.get(key)
        if isinstance(sec, dict):
            for k in sec:
                if isinstance(k, str) and k.strip():
                    deps.append(k.strip())
    return PackageJsonInfo(package_name=pkg_name, dependencies=tuple(dict.fromkeys(deps)))


_JS_COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
_JS_IMPORT_RE = re.compile(
    r"""\b(?:import|export)\s+(?:[^'"\n;]{0,200}?\s+from\s+)?['"]([^'"\n]{1,200})['"]|"""
    r"""\b(?:require|import)\s*\(\s*['"]([^'"\n]{1,200})['"]\s*\)"""
)


def js_package_root(specifier: str) -> str:
    """Extract npm package root from an import specifier (e.g. ``@scope/pkg/a`` -> ``@scope/pkg``)."""
    if specifier.startswith("@"):
        parts = specifier.split("/")
        return "/".join(parts[:2]) if len(parts) >= 2 else specifier
    return specifier.split("/", 1)[0]


def is_node_builtin(specifier: str) -> bool:
    if specifier.startswith("node:"):
        return True
    return js_package_root(specifier) in NODE_BUILTINS


@dataclasses.dataclass(frozen=True)
class JsTsFileInfo:
    relative_imports: tuple[str, ...]
    package_imports: tuple[str, ...]  # npm package roots (excluding node builtins)
    stdlib_imports: tuple[str, ...]


def parse_jsts_file(content: str) -> JsTsFileInfo:
    if not content or len(content) > MAX_PARSE_CHARS:
        return JsTsFileInfo(relative_imports=(), package_imports=(), stdlib_imports=())
    # Skip minified/bundled JS files (avg line length > 500 chars)
    n_lines = content.count("\n") + 1
    if len(content) > 4096 and (len(content) / n_lines) > 500:
        return JsTsFileInfo(relative_imports=(), package_imports=(), stdlib_imports=())
    stripped = _JS_COMMENT_RE.sub("", content)
    rel: list[str] = []
    pkgs: list[str] = []
    stdlib: list[str] = []
    for m in _JS_IMPORT_RE.finditer(stripped):
        spec = (m.group(1) or m.group(2) or "").strip()
        if not spec:
            continue
        if spec.startswith(".") or spec.startswith("/"):
            rel.append(spec)
        elif is_node_builtin(spec):
            stdlib.append(spec)
        else:
            pkgs.append(js_package_root(spec))
    return JsTsFileInfo(
        relative_imports=tuple(dict.fromkeys(rel)),
        package_imports=tuple(dict.fromkeys(pkgs)),
        stdlib_imports=tuple(dict.fromkeys(stdlib)),
    )


def estimate_tokens(text_or_bytes: str | int) -> int:
    """Fast token estimate (~3.5 chars/token for code, matching Llama/Marin BPE)."""
    n_chars = text_or_bytes if isinstance(text_or_bytes, int) else len(text_or_bytes)
    return max(1, int(n_chars / 3.5))
