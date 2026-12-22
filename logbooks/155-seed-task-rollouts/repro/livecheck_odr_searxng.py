#!/usr/bin/env python3
"""Self-host SearXNG (public searxng/searxng image, keyless, bing/duckduckgo/baidu/wikipedia en+zh)
+ HTTP fetch_url (readability text extraction) + Wikipedia/Wikimedia keyless fallback
+ OpenResearcher BM25 corpus in-region on cw-rno2a, expose all 4 tools into Daytona DATA
sandboxes via /tmp/retrieval_rpc, and run 6 Open-DeepResearch live checks with GLM-5.3-Flash."""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import logging
import os
import random
import re
import shutil
import subprocess
import tempfile
import threading
import time
import traceback
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import fsspec
import pyarrow.parquet as pq
from bs4 import BeautifulSoup
from daytona import CreateSandboxFromImageParams, Daytona, DaytonaConfig, Resources

from livecheck_agentic import (
    grade_with_llm,
    prepare_harness_bundles,
    read_secret,
    run_harness_in_sandbox,
)
from livecheck_odr_openresearcher import (
    INDEX_URI,
    RETRIEVAL_STATE,
    call_local_retrieval,
    stage_index,
    start_retrieval_server,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("livecheck_odr_searxng")

SEED = 20261217
V3_S3 = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v3"
SEARXNG_PORT = 8888
SEARXNG_URL = f"http://127.0.0.1:{SEARXNG_PORT}"

SEARXNG_SETTINGS_YML = f"""use_default_settings: true
general:
  debug: false
  instance_name: "Marin SeedTasks SearXNG"
search:
  safe_search: 0
  autocomplete: ""
  default_lang: "all"
  formats:
    - html
    - json
server:
  port: {SEARXNG_PORT}
  bind_address: "127.0.0.1"
  secret_key: "marin-seedtasks-local-searxng-key-20261218"
  limiter: false
  public_instance: false
  image_proxy: false
outgoing:
  request_timeout: 12.0
  max_request_timeout: 20.0
  pool_connections: 32
  pool_maxsize: 16
  enable_http2: false
engines:
  - name: bing
    disabled: false
  - name: duckduckgo
    disabled: false
  - name: baidu
    disabled: false
  - name: wikipedia
    disabled: false
  - name: wikidata
    disabled: false
"""


def _make_cli_script(tool_name: str, arg_key: str) -> str:
    return f"""#!/usr/bin/env python3
import json, os, sys, time, uuid
val = " ".join(sys.argv[1:]).strip()
if not val:
    print("Usage: {tool_name} <{arg_key}>", file=sys.stderr)
    sys.exit(2)
rpc = "/tmp/retrieval_rpc"
os.makedirs(rpc, exist_ok=True)
rid = uuid.uuid4().hex
req_p = f"{{rpc}}/req_{{rid}}.json"
resp_p = f"{{rpc}}/resp_{{rid}}.json"
with open(req_p + ".tmp", "w", encoding="utf-8") as f:
    json.dump({{"name": "{tool_name}", "arguments": {{"{arg_key}": val}}}}, f, ensure_ascii=False)
os.rename(req_p + ".tmp", req_p)
t0 = time.time()
while time.time() - t0 < 120:
    if os.path.exists(resp_p):
        with open(resp_p, "r", encoding="utf-8") as f:
            print(f.read())
        try:
            os.remove(resp_p)
        except OSError:
            pass
        sys.exit(0)
    time.sleep(0.15)
print(json.dumps({{"error": "{tool_name} timed out waiting for retrieval relay"}}))
sys.exit(1)
"""


def start_searxng() -> tuple[subprocess.Popen | None, dict[str, Any]]:
    """Unpack public searxng/searxng image via skopeo + umoci and run it in bwrap on 127.0.0.1:8888."""
    info: dict[str, Any] = {"image": "docker.io/searxng/searxng:latest", "started": False, "error": ""}
    work = Path("/tmp/searxng_run")
    shutil.rmtree(work, ignore_errors=True)
    oci_dir = work / "oci"
    bundle_dir = work / "bundle"
    work.mkdir(parents=True, exist_ok=True)
    try:
        log.info("Pulling docker.io/searxng/searxng:latest via skopeo...")
        subprocess.run(
            [
                "skopeo", "--insecure-policy", "copy",
                "--override-os", "linux", "--override-arch", "amd64",
                "--digestfile", str(work / "digest.txt"),
                "docker://docker.io/searxng/searxng:latest",
                f"oci:{oci_dir}:latest",
            ],
            check=True, capture_output=True, text=True, timeout=300,
        )
        info["digest"] = (work / "digest.txt").read_text().strip()
        log.info("Unpacking SearXNG OCI bundle (digest=%s)...", info["digest"])
        subprocess.run(["umoci", "unpack", "--image", f"{oci_dir}:latest", str(bundle_dir)], check=True, capture_output=True, text=True, timeout=180)
        rootfs = bundle_dir / "rootfs"
        settings_p = rootfs / "etc" / "searxng" / "settings.yml"
        settings_p.parent.mkdir(parents=True, exist_ok=True)
        settings_p.write_text(SEARXNG_SETTINGS_YML, encoding="utf-8")
        if Path("/etc/resolv.conf").exists():
            shutil.copy2("/etc/resolv.conf", rootfs / "etc" / "resolv.conf")

        # Locate python/granian inside searxng rootfs
        venv_py = "/usr/local/searxng/.venv/bin/python"
        if not (rootfs / venv_py.lstrip("/")).exists():
            venv_py = "/usr/bin/python3"

        log_f = open(work / "searxng.log", "wb")
        cmd = [
            "bwrap",
            "--bind", str(rootfs), "/",
            "--proc", "/proc",
            "--dev", "/dev",
            "--tmpfs", "/tmp",
            "--share-net",
            "--setenv", "SEARXNG_SETTINGS_PATH", "/etc/searxng/settings.yml",
            "--setenv", "PYTHONPATH", "/usr/local/searxng",
            "--setenv", "PATH", "/usr/local/searxng/.venv/bin:/usr/local/bin:/usr/bin:/bin",
            venv_py, "-m", "searx.webapp",
        ]
        log.info("Starting SearXNG on %s ...", SEARXNG_URL)
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)

        for _ in range(45):
            if proc.poll() is not None:
                err_txt = (work / "searxng.log").read_text(errors="replace")[-1000:]
                info["error"] = f"SearXNG exited {proc.returncode}: {err_txt}"
                log.error("SearXNG failed to start: %s", info["error"])
                return None, info
            try:
                with urllib.request.urlopen(f"{SEARXNG_URL}/healthz", timeout=3) as r:
                    if r.status == 200:
                        info["started"] = True
                        log.info("SearXNG READY on %s", SEARXNG_URL)
                        return proc, info
            except Exception:
                try:
                    with urllib.request.urlopen(f"{SEARXNG_URL}/", timeout=3) as r:
                        if r.status < 500:
                            info["started"] = True
                            log.info("SearXNG READY on %s (root=%d)", SEARXNG_URL, r.status)
                            return proc, info
                except Exception:
                    pass
            time.sleep(1.0)
        err_txt = (work / "searxng.log").read_text(errors="replace")[-1000:]
        info["error"] = f"SearXNG health timeout: {err_txt}"
        log.error("%s", info["error"])
        proc.terminate()
        return None, info
    except Exception as e:
        info["error"] = f"{type(e).__name__}: {str(e)[:400]}"
        log.error("SearXNG setup error: %s", info["error"])
        return None, info


def has_cjk(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", text))


def wikimedia_search(query: str, lang: str = "en", limit: int = 5) -> list[dict[str, Any]]:
    """Keyless Wikipedia/Wikimedia MediaWiki search API fallback."""
    url = (
        f"https://{lang}.wikipedia.org/w/api.php?"
        + urllib.parse.urlencode({
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": limit,
            "format": "json",
            "utf8": 1,
        })
    )
    req = urllib.request.Request(url, headers={"User-Agent": "MarinResearch/1.0 (https://marin.community)"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
        hits = []
        for item in data.get("query", {}).get("search", []):
            title = item.get("title", "")
            snippet = re.sub(r"<[^>]+>", "", item.get("snippet", ""))
            hits.append({
                "title": title,
                "url": f"https://{lang}.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}",
                "content": snippet,
                "engine": f"wikimedia_{lang}_fallback",
            })
        return hits
    except Exception as e:
        return [{"error": f"wikimedia_{lang} error: {str(e)[:150]}"}]


_ENGINE_STATS_LOCK = threading.Lock()
_ENGINE_HITS: Counter[str] = Counter()
_ENGINE_UNRESPONSIVE: Counter[str] = Counter()
_FALLBACK_CALLS = 0


def live_web_search(query: str, searxng_alive: bool) -> dict[str, Any]:
    global _FALLBACK_CALLS
    results: list[dict[str, Any]] = []
    unresponsive: list[Any] = []
    searx_err = ""
    if searxng_alive:
        params = urllib.parse.urlencode({
            "q": query,
            "format": "json",
            "engines": "bing,duckduckgo,baidu,wikipedia",
            "language": "zh-CN" if has_cjk(query) else "en",
        })
        try:
            req = urllib.request.Request(
                f"{SEARXNG_URL}/search?{params}",
                headers={"User-Agent": "MarinSeedTasks/1.0", "Accept": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=25) as r:
                data = json.loads(r.read().decode("utf-8", "replace"))
            unresponsive = data.get("unresponsive_engines", [])
            with _ENGINE_STATS_LOCK:
                for u in unresponsive:
                    ename = u[0] if isinstance(u, list) and u else str(u)
                    reason = u[1] if isinstance(u, list) and len(u) > 1 else ""
                    _ENGINE_UNRESPONSIVE[f"{ename}:{reason[:60]}"] += 1
            for item in data.get("results", [])[:8]:
                eng = item.get("engine", "searxng")
                with _ENGINE_STATS_LOCK:
                    _ENGINE_HITS[eng] += 1
                results.append({
                    "title": item.get("title", ""),
                    "url": item.get("url", ""),
                    "content": (item.get("content") or "")[:600],
                    "engine": eng,
                })
        except Exception as e:
            searx_err = f"{type(e).__name__}: {str(e)[:200]}"

    used_fallback = False
    if len(results) < 3:
        used_fallback = True
        with _ENGINE_STATS_LOCK:
            _FALLBACK_CALLS += 1
        langs = ["zh", "en"] if has_cjk(query) else ["en", "zh"]
        for lg in langs:
            fb = wikimedia_search(query, lang=lg, limit=4)
            for item in fb:
                if "url" in item:
                    results.append(item)
            if len(results) >= 6:
                break

    return {
        "query": query,
        "results": results[:8],
        "unresponsive_engines": unresponsive,
        "searxng_error": searx_err,
        "used_wikimedia_fallback": used_fallback,
    }


def fetch_url_text(url: str) -> dict[str, Any]:
    """HTTP GET + readability/BeautifulSoup clean text extraction."""
    url = url.strip()
    if not url.startswith(("http://", "https://")):
        return {"url": url, "error": "URL must start with http:// or https://"}
    # If Wikipedia article URL, use MediaWiki extracts API for crisp, reliable text
    m_wiki = re.match(r"^https?://([a-z-]+)\.wikipedia\.org/wiki/(.+)$", url)
    if m_wiki:
        lang, title_enc = m_wiki.group(1), m_wiki.group(2).split("#")[0]
        title = urllib.parse.unquote(title_enc).replace("_", " ")
        api_url = (
            f"https://{lang}.wikipedia.org/w/api.php?"
            + urllib.parse.urlencode({
                "action": "query",
                "prop": "extracts",
                "explaintext": 1,
                "titles": title,
                "format": "json",
            })
        )
        try:
            req = urllib.request.Request(api_url, headers={"User-Agent": "MarinResearch/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                data = json.loads(r.read().decode("utf-8", "replace"))
            pages = data.get("query", {}).get("pages", {})
            for p in pages.values():
                ext = p.get("extract", "")
                if ext:
                    return {"url": url, "title": p.get("title", title), "text": ext[:15000]}
        except Exception:
            pass

    try:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
                "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
            },
        )
        with urllib.request.urlopen(req, timeout=20) as r:
            raw = r.read(1_500_000)
            ct = r.headers.get("Content-Type", "")
        html = raw.decode("utf-8", "replace")
        if "html" not in ct.lower() and "<html" not in html[:500].lower():
            return {"url": url, "text": html[:15000]}
        soup = BeautifulSoup(html, "html.parser")
        title = soup.title.get_text(" ", strip=True) if soup.title else ""
        for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "header"]):
            tag.decompose()
        main_el = soup.find("article") or soup.find("main") or soup.body or soup
        text = re.sub(r"\n{3,}", "\n\n", main_el.get_text("\n", strip=True))
        return {"url": url, "title": title, "text": text[:15000]}
    except Exception as e:
        return {"url": url, "error": f"{type(e).__name__}: {str(e)[:250]}"}


def dispatch_tool(name: str, arguments: dict[str, Any], searxng_alive: bool) -> Any:
    if name == "web_search":
        return live_web_search(str(arguments.get("query", "")), searxng_alive)
    if name == "fetch_url":
        return fetch_url_text(str(arguments.get("url", "")))
    if name == "corpus_search":
        return call_local_retrieval("search", arguments)
    if name == "get_document":
        return call_local_retrieval("get_document", arguments)
    return {"error": f"Unknown tool {name}"}


def relay_loop(sandbox: Any, stop_ev: threading.Event, call_log: list[dict[str, Any]], searxng_alive: bool) -> None:
    while not stop_ev.is_set():
        try:
            ls = sandbox.process.exec("ls -1 /tmp/retrieval_rpc/req_*.json 2>/dev/null || true", timeout=15)
            files = [ln.strip() for ln in str(getattr(ls, "result", "") or "").splitlines() if ln.strip().endswith(".json")]
            for req_p in files:
                rid = Path(req_p).name[len("req_") : -len(".json")]
                try:
                    raw = sandbox.fs.download_file(req_p)
                    req_obj = json.loads(raw.decode("utf-8"))
                    sandbox.process.exec(f"rm -f '{req_p}'", timeout=10)
                    t0 = time.time()
                    result = dispatch_tool(req_obj["name"], req_obj["arguments"], searxng_alive)
                    dt = round(time.time() - t0, 2)
                    entry: dict[str, Any] = {
                        "tool": req_obj["name"],
                        "arguments": req_obj["arguments"],
                        "elapsed_sec": dt,
                    }
                    if req_obj["name"] == "web_search" and isinstance(result, dict):
                        entry["n_hits"] = len(result.get("results", []))
                        entry["engines"] = [x.get("engine") for x in result.get("results", [])]
                        entry["unresponsive"] = result.get("unresponsive_engines", [])
                        entry["used_fallback"] = result.get("used_wikimedia_fallback", False)
                    elif req_obj["name"] == "fetch_url" and isinstance(result, dict):
                        entry["text_len"] = len(result.get("text", ""))
                        entry["error"] = result.get("error", "")
                    elif req_obj["name"] == "corpus_search" and isinstance(result, list):
                        entry["n_hits"] = len(result)
                    call_log.append(entry)
                    resp_bytes = json.dumps(result, ensure_ascii=False).encode("utf-8")
                    tmp_p = f"/tmp/retrieval_rpc/resp_{rid}.json.tmp"
                    fin_p = f"/tmp/retrieval_rpc/resp_{rid}.json"
                    sandbox.fs.upload_file(resp_bytes, tmp_p)
                    sandbox.process.exec(f"mv '{tmp_p}' '{fin_p}'", timeout=10)
                except Exception as e:
                    err_b = json.dumps({"error": str(e)[:300]}).encode("utf-8")
                    sandbox.fs.upload_file(err_b, f"/tmp/retrieval_rpc/resp_{rid}.json")
        except Exception:
            pass
        stop_ev.wait(0.4)


def check_one_odr_task(
    row: dict[str, Any],
    daytona: Daytona,
    together_key: str,
    oc_bin: Path,
    pi_tar: Path,
    searxng_alive: bool,
) -> dict[str, Any]:
    task_text = row["TASK"]
    trace: dict[str, Any] = {
        "task_id": row["TASK_ID"],
        "source": row["SOURCE"],
        "harness": row["HARNESS"],
        "workdir": "/workspace",
        "status": "unknown",
        "score": None,
        "cause": "",
        "tool_calls": [],
    }
    sandbox = None
    stop_ev = threading.Event()
    relay_thr = None
    try:
        params = CreateSandboxFromImageParams(
            image="python:3.12-slim",
            resources=Resources(cpu=2, memory=4),
            auto_stop_interval=20,
        )
        sandbox = daytona.create(params, timeout=180)
        sandbox.process.exec("mkdir -p /workspace /tmp/retrieval_rpc", timeout=15)
        for tname, argk in [
            ("web_search", "query"),
            ("fetch_url", "url"),
            ("corpus_search", "query"),
            ("get_document", "docid"),
        ]:
            sandbox.fs.upload_file(_make_cli_script(tname, argk).encode("utf-8"), f"/usr/local/bin/{tname}")
        sandbox.process.exec("chmod +x /usr/local/bin/web_search /usr/local/bin/fetch_url /usr/local/bin/corpus_search /usr/local/bin/get_document", timeout=15)

        relay_thr = threading.Thread(target=relay_loop, args=(sandbox, stop_ev, trace["tool_calls"], searxng_alive), daemon=True)
        relay_thr.start()

        prompt_with_tools = (
            "You have four local CLI research tools in PATH:\n"
            "- `web_search \"<query>\"` — live web search via self-hosted SearXNG (bing, duckduckgo, baidu, wikipedia en+zh, with Wikimedia API fallback).\n"
            "- `fetch_url \"<url>\"` — HTTP GET + readable text extraction for reading web pages returned by `web_search`.\n"
            "- `corpus_search \"<query>\"` — searches the pinned OpenResearcher BM25 corpus (top-5 JSON snippets).\n"
            "- `get_document \"<docid>\"` — fetches the full document from the OpenResearcher BM25 corpus.\n"
            "Use `web_search` and `fetch_url` (and `corpus_search` if helpful) via bash to verify facts before writing your final answer.\n\n"
            f"{task_text}"
        )
        h_res = run_harness_in_sandbox(
            sandbox,
            row["HARNESS"],
            prompt_with_tools,
            "/workspace",
            together_key,
            oc_bin,
            pi_tar,
            harness_timeout=600,
        )
        trace["harness_result"] = h_res
        if h_res["exit_code"] != 0 or not h_res["stdout"].strip():
            trace["status"] = "harness error"
            trace["cause"] = f"{row['HARNESS']} exited {h_res['exit_code']}: {h_res['stdout'][-350:]}"
            return trace

        g_res = grade_with_llm(together_key, task_text, row["GRADER"], h_res["stdout"], h_res["workspace_summary"])
        trace["grade"] = g_res
        trace["score"] = g_res["score"]
        trace["status"] = "ran OK" if g_res["task_has_full_context"] else "task missing context"
        trace["cause"] = g_res["reason"]
    except Exception as e:
        trace["status"] = "environment failed to build"
        trace["cause"] = f"{type(e).__name__}: {str(e)[:300]}"
        trace["traceback"] = traceback.format_exc()[-600:]
    finally:
        stop_ev.set()
        if relay_thr is not None:
            relay_thr.join(timeout=5)
        if sandbox is not None:
            try:
                daytona.delete(sandbox)
            except Exception:
                pass
    return trace


def main() -> None:
    daytona_key = read_secret("DAYTONA_DATA_API_KEY")
    together_key = read_secret("TOGETHER_API_KEY")
    daytona = Daytona(DaytonaConfig(api_key=daytona_key))

    # 1. Start SearXNG + probe one English and one Chinese query directly
    searx_proc, searx_info = start_searxng()
    searx_alive = bool(searx_info.get("started"))
    probes = {}
    for label, q in [("en_probe", "OpenAI GPT-4 release date"), ("zh_probe", "2025 NBA 总冠军")]:
        probes[label] = live_web_search(q, searx_alive)
        log.info("Direct %s -> %d hits, engines=%s, unresponsive=%s, fallback=%s",
                 label, len(probes[label]["results"]),
                 [x.get("engine") for x in probes[label]["results"]],
                 probes[label]["unresponsive_engines"],
                 probes[label]["used_wikimedia_fallback"])

    # 2. Stage OpenResearcher BM25 alongside SearXNG
    stage_index()
    start_retrieval_server()

    try:
        oc_bin, pi_tar = prepare_harness_bundles(Path("/tmp/harness_cache"))

        fs, root = fsspec.core.url_to_fs(V3_S3)
        root = root.rstrip("/")
        with tempfile.TemporaryDirectory(prefix="odr_sx_") as td:
            lp = Path(td) / "seed_tasks.parquet"
            fs.get_file(f"{root}/seed_tasks.parquet", str(lp))
            tbl = pq.read_table(lp)

        tids = tbl["TASK_ID"].to_pylist()
        idxs = [i for i, tid in enumerate(tids) if tid.startswith("alibaba_nlp_open_deepresearch:")]
        rng = random.Random(int.from_bytes(hashlib.sha256(f"{SEED}:livecheck:alibaba_nlp_open_deepresearch".encode()).digest()[:8], "big"))
        picked = sorted(rng.sample(idxs, min(6, len(idxs))))
        rows = tbl.take(picked).to_pylist()
        log.info("Running 6 Open-DeepResearch live checks (SearXNG + fetch_url + OpenResearcher BM25)...")

        traces: list[dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            futs = [ex.submit(check_one_odr_task, r, daytona, together_key, oc_bin, pi_tar, searx_alive) for r in rows]
            for fut in concurrent.futures.as_completed(futs):
                tr = fut.result()
                traces.append(tr)
                log.info(
                    "[%s] harness=%s status=%s score=%s calls=%d cause=%s",
                    tr["task_id"], tr["harness"], tr["status"], tr["score"],
                    len(tr["tool_calls"]), tr["cause"][:140],
                )

        statuses = [t["status"] for t in traces]
        scores = [t["score"] for t in traces if t["score"] is not None]
        rec = {
            "slug": "alibaba_nlp_open_deepresearch",
            "source": rows[0]["SOURCE"],
            "retrieval_backend": {
                "searxng": searx_info,
                "direct_probes": probes,
                "engine_hits": dict(_ENGINE_HITS),
                "engine_unresponsive": dict(_ENGINE_UNRESPONSIVE),
                "wikimedia_fallback_calls": _FALLBACK_CALLS,
                "openresearcher_index_uri": INDEX_URI,
                "openresearcher_state": RETRIEVAL_STATE,
            },
            "n_tasks": len(traces),
            "statuses": statuses,
            "scores": scores,
            "mean_score": (sum(scores) / len(scores)) if scores else None,
            "traces": traces,
        }
        out_p = f"{root}/livecheck/agentic/alibaba_nlp_open_deepresearch_searxng.json"
        with fs.open(out_p, "wb") as f:
            f.write(json.dumps(rec, indent=2, ensure_ascii=False).encode("utf-8"))
        log.info("=== ODR_SEARXNG_DONE statuses=%s scores=%s engine_hits=%s unresponsive=%s fallback=%d ===",
                 statuses, scores, dict(_ENGINE_HITS), dict(_ENGINE_UNRESPONSIVE), _FALLBACK_CALLS)
    finally:
        if searx_proc is not None:
            searx_proc.terminate()
            try:
                searx_proc.wait(timeout=10)
            except Exception:
                searx_proc.kill()


if __name__ == "__main__":
    main()
