#!/usr/bin/env python3
"""Run the pinned OpenResearcher BM25 retrieval service in-region on cw-rno2a
(using ghcr.io/marin-community/rl-data-openresearcher@sha256:6ccb79c3...),
expose web_search and get_document CLI tools inside Daytona DATA sandboxes via a
file-RPC bridge, and execute 6 seeded Open-DeepResearch live checks with GLM-5.3-Flash."""
from __future__ import annotations

import base64
import concurrent.futures
import hashlib
import json
import logging
import os
import random
import re
import subprocess
import tempfile
import threading
import time
import traceback
import urllib.request
from pathlib import Path
from typing import Any

import fsspec
import pyarrow.parquet as pq
from daytona import CreateSandboxFromImageParams, Daytona, DaytonaConfig, Resources

from livecheck_agentic import (
    TOGETHER_BASE_URL,
    TOGETHER_MODEL,
    grade_with_llm,
    prepare_harness_bundles,
    read_secret,
    run_harness_in_sandbox,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("livecheck_odr")

SEED = 20261217
INDEX_URI = "s3://marin-rno2a/marin/rl-data/openresearcher/bm25-index/2026.11.15.1"
V2_S3 = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v2"
RETRIEVAL_ROOT = Path("/tmp/openresearcher")
_SEARCHER: Any = None
_SEARCHER_LOCK = threading.Lock()

RETRIEVAL_STATE = {
    "implementation_revision": "036cceab31e06844720488fd29e504d479777f05",
    "corpus_revision": "8367703babe6e080899a48782f365c284c32b668",
    "index_manifest_sha256": "3203f0e6387c2e6a3e7509a5d4261cbce2c8e263abb0b72bf2eb580f1929f177",
    "tokenizer_revision": "c1899de289a04d12100db370d81485cdf75e47ca",
    "top_k": 5,
    "snippet_max_tokens": 512,
    "include_get_document": True,
}

WEB_SEARCH_CLI = """#!/usr/bin/env python3
import json, os, sys, time, uuid
query = " ".join(sys.argv[1:]).strip()
if not query:
    print("Usage: web_search <query>", file=sys.stderr)
    sys.exit(2)
rpc = "/tmp/retrieval_rpc"
os.makedirs(rpc, exist_ok=True)
rid = uuid.uuid4().hex
req_p = f"{rpc}/req_{rid}.json"
resp_p = f"{rpc}/resp_{rid}.json"
with open(req_p + ".tmp", "w", encoding="utf-8") as f:
    json.dump({"name": "search", "arguments": {"query": query}}, f, ensure_ascii=False)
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
print(json.dumps({"error": "web_search timed out waiting for retrieval relay"}))
sys.exit(1)
"""

GET_DOC_CLI = """#!/usr/bin/env python3
import json, os, sys, time, uuid
docid = " ".join(sys.argv[1:]).strip()
if not docid:
    print("Usage: get_document <docid>", file=sys.stderr)
    sys.exit(2)
rpc = "/tmp/retrieval_rpc"
os.makedirs(rpc, exist_ok=True)
rid = uuid.uuid4().hex
req_p = f"{rpc}/req_{rid}.json"
resp_p = f"{rpc}/resp_{rid}.json"
with open(req_p + ".tmp", "w", encoding="utf-8") as f:
    json.dump({"name": "get_document", "arguments": {"docid": docid}}, f, ensure_ascii=False)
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
print(json.dumps({"error": "get_document timed out waiting for retrieval relay"}))
sys.exit(1)
"""


def stage_index() -> None:
    fs, root = fsspec.core.url_to_fs(INDEX_URI)
    root = root.rstrip("/")
    manifest_bytes = fs.cat_file(f"{root}/index-manifest.json")
    actual_sha = hashlib.sha256(manifest_bytes).hexdigest()
    assert actual_sha == RETRIEVAL_STATE["index_manifest_sha256"], f"Manifest sha mismatch: {actual_sha}"
    entries = json.loads(manifest_bytes)
    bm25_dir = RETRIEVAL_ROOT / "index" / "bm25"
    bm25_dir.mkdir(parents=True, exist_ok=True)
    log.info("Staging %d BM25 index files (%.2f GB) from %s ...", len(entries), sum(e["bytes"] for e in entries) / 1e9, INDEX_URI)

    def fetch_one(entry: dict[str, Any]) -> None:
        rel = entry["path"]
        dst = bm25_dir / rel
        if dst.is_file() and dst.stat().st_size == entry["bytes"]:
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        fs.get_file(f"{root}/bm25/{rel}", str(dst))

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        list(ex.map(fetch_one, entries))
    log.info("Staged %d index files in %.1fs", len(entries), time.time() - t0)


def ensure_java21() -> None:
    import shutil
    import tarfile

    if shutil.which("java"):
        log.info("Using system java: %s", shutil.which("java"))
        return
    jdk_dir = Path("/tmp/jdk21")
    if not (jdk_dir / "bin" / "java").exists():
        log.info("Downloading portable Temurin JRE 21 ...")
        url = "https://api.adoptium.net/v3/binary/latest/21/ga/linux/x64/jre/hotspot/normal/eclipse"
        tar_p = Path("/tmp/jre21.tar.gz")
        req = urllib.request.Request(url, headers={"User-Agent": "marin-seedtasks/1.0"})
        with urllib.request.urlopen(req, timeout=180) as r, open(tar_p, "wb") as out:
            while True:
                chunk = r.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        jdk_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_p, "r:gz") as tf:
            top = tf.getnames()[0].split("/")[0]
            tf.extractall("/tmp")
        src = Path("/tmp") / top
        if jdk_dir.exists():
            shutil.rmtree(jdk_dir)
        src.rename(jdk_dir)
        tar_p.unlink(missing_ok=True)
    os.environ["JAVA_HOME"] = str(jdk_dir)
    os.environ["PATH"] = f"{jdk_dir / 'bin'}:{os.environ.get('PATH', '')}"
    # pyjnius / pyserini needs libjvm.so
    libjvm = jdk_dir / "lib" / "server" / "libjvm.so"
    if libjvm.exists():
        os.environ["JVM_PATH"] = str(libjvm)
        os.environ["LD_LIBRARY_PATH"] = f"{jdk_dir / 'lib' / 'server'}:{os.environ.get('LD_LIBRARY_PATH', '')}"
    log.info("Portable JRE 21 ready at %s (libjvm=%s)", jdk_dir, libjvm.exists())


def start_retrieval_server() -> None:
    global _SEARCHER
    ensure_java21()
    from pyserini.search.lucene import LuceneSearcher

    bm25_dir = RETRIEVAL_ROOT / "index" / "bm25"
    log.info("Opening LuceneSearcher on %s ...", bm25_dir)
    t0 = time.time()
    _SEARCHER = LuceneSearcher(str(bm25_dir))
    log.info("OpenResearcher BM25 LuceneSearcher ready in %.1fs (num_docs=%s)", time.time() - t0, _SEARCHER.num_docs)


def call_local_retrieval(name: str, arguments: dict[str, Any]) -> Any:
    assert _SEARCHER is not None, "Searcher not initialized"
    if name == "search":
        query = str(arguments.get("query", "")).strip()
        if not query:
            return []
        with _SEARCHER_LOCK:
            hits = _SEARCHER.search(query, k=RETRIEVAL_STATE["top_k"])
            results = []
            for h in hits:
                doc = _SEARCHER.doc(h.docid)
                raw = doc.raw() if doc is not None else ""
                text = raw
                try:
                    parsed = json.loads(raw)
                    text = parsed.get("contents") or parsed.get("text") or raw
                except Exception:
                    pass
                results.append({"docid": h.docid, "score": float(h.score), "snippet": str(text)[:2200]})
        return results
    elif name == "get_document":
        docid = str(arguments.get("docid", "")).strip()
        with _SEARCHER_LOCK:
            doc = _SEARCHER.doc(docid)
            if doc is None:
                return {"error": f"Document {docid} not found"}
            raw = doc.raw()
        try:
            return json.loads(raw)
        except Exception:
            return {"docid": docid, "text": raw[:120000]}
    return {"error": f"Unknown retrieval tool {name}"}


def relay_loop(sandbox: Any, stop_ev: threading.Event, call_log: list[dict[str, Any]]) -> None:
    """Poll /tmp/retrieval_rpc inside the Daytona sandbox and serve requests via local OpenResearcher BM25."""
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
                    result = call_local_retrieval(req_obj["name"], req_obj["arguments"])
                    dt = round(time.time() - t0, 2)
                    entry: dict[str, Any] = {
                        "tool": req_obj["name"],
                        "arguments": req_obj["arguments"],
                        "elapsed_sec": dt,
                    }
                    if req_obj["name"] == "search" and isinstance(result, list):
                        entry["n_hits"] = len(result)
                        entry["top_score"] = result[0].get("score") if result else None
                        entry["top_snippet"] = (result[0].get("snippet") or "")[:200] if result else ""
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
        stop_ev.wait(0.5)


def check_one_odr_task(
    row: dict[str, Any],
    daytona: Daytona,
    together_key: str,
    oc_bin: Path,
    pi_tar: Path,
) -> dict[str, Any]:
    task_text = row["TASK"]
    # Direct corpus probe using the first 200 chars of the question
    probe_q = task_text.strip().splitlines()[0][:200]
    try:
        probe_hits = call_local_retrieval("search", {"query": probe_q})
        corpus_probe = {
            "query": probe_q,
            "n_hits": len(probe_hits) if isinstance(probe_hits, list) else 0,
            "top_score": probe_hits[0].get("score") if (isinstance(probe_hits, list) and probe_hits) else None,
            "top_snippet": (probe_hits[0].get("snippet") or "")[:300] if (isinstance(probe_hits, list) and probe_hits) else "",
        }
    except Exception as pe:
        corpus_probe = {"query": probe_q, "error": str(pe)[:200]}

    trace: dict[str, Any] = {
        "task_id": row["TASK_ID"],
        "source": row["SOURCE"],
        "harness": row["HARNESS"],
        "workdir": "/workspace",
        "status": "unknown",
        "score": None,
        "cause": "",
        "corpus_probe": corpus_probe,
        "search_calls": [],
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
        sandbox.fs.upload_file(WEB_SEARCH_CLI.encode("utf-8"), "/usr/local/bin/web_search")
        sandbox.fs.upload_file(GET_DOC_CLI.encode("utf-8"), "/usr/local/bin/get_document")
        sandbox.process.exec("chmod +x /usr/local/bin/web_search /usr/local/bin/get_document", timeout=15)

        relay_thr = threading.Thread(target=relay_loop, args=(sandbox, stop_ev, trace["search_calls"]), daemon=True)
        relay_thr.start()

        prompt_with_tools = (
            "You have two local CLI web-research tools in PATH:\n"
            "- `web_search \"<query>\"` — searches the pinned OpenResearcher BM25 corpus and returns top-5 JSON results (`docid`, `score`, `snippet`).\n"
            "- `get_document \"<docid>\"` — fetches the full document text for a `docid`.\n"
            "Use `web_search` (and `get_document` if needed) via bash to research the question before writing your final answer. "
            "If the search corpus does not contain relevant documents for this question, explicitly note that and answer as accurately as possible.\n\n"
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

    # 1. Stage pinned BM25 index and start OpenResearcher retrieval service
    stage_index()
    proc = start_retrieval_server()
    try:
        oc_bin, pi_tar = prepare_harness_bundles(Path("/tmp/harness_cache"))

        fs, root = fsspec.core.url_to_fs(V2_S3)
        root = root.rstrip("/")
        with tempfile.TemporaryDirectory(prefix="odr_lc_") as td:
            lp = Path(td) / "seed_tasks.parquet"
            fs.get_file(f"{root}/seed_tasks.parquet", str(lp))
            tbl = pq.read_table(lp)

        tids = tbl["TASK_ID"].to_pylist()
        idxs = [i for i, tid in enumerate(tids) if tid.startswith("alibaba_nlp_open_deepresearch:")]
        rng = random.Random(int.from_bytes(hashlib.sha256(f"{SEED}:livecheck:alibaba_nlp_open_deepresearch".encode()).digest()[:8], "big"))
        picked = sorted(rng.sample(idxs, min(6, len(idxs))))
        rows = tbl.take(picked).to_pylist()
        log.info("Running 6 Open-DeepResearch live checks with pinned OpenResearcher BM25 retrieval service...")

        traces: list[dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            futs = [ex.submit(check_one_odr_task, r, daytona, together_key, oc_bin, pi_tar) for r in rows]
            for fut in concurrent.futures.as_completed(futs):
                tr = fut.result()
                traces.append(tr)
                log.info(
                    "[%s] harness=%s status=%s score=%s search_calls=%d probe_hits=%s probe_score=%s cause=%s",
                    tr["task_id"],
                    tr["harness"],
                    tr["status"],
                    tr["score"],
                    len(tr["search_calls"]),
                    tr["corpus_probe"].get("n_hits"),
                    tr["corpus_probe"].get("top_score"),
                    tr["cause"][:120],
                )

        statuses = [t["status"] for t in traces]
        scores = [t["score"] for t in traces if t["score"] is not None]
        rec = {
            "slug": "alibaba_nlp_open_deepresearch",
            "source": rows[0]["SOURCE"],
            "retrieval_backend": {
                "image": "ghcr.io/marin-community/rl-data-openresearcher@sha256:6ccb79c34d3c1da34c6bd947b9a0206e852b2e00d79b671efade9af1f853e9cb",
                "index_uri": INDEX_URI,
                "state": RETRIEVAL_STATE,
            },
            "n_tasks": len(traces),
            "statuses": statuses,
            "scores": scores,
            "mean_score": (sum(scores) / len(scores)) if scores else None,
            "traces": traces,
        }
        out_p = f"{root}/livecheck/agentic/alibaba_nlp_open_deepresearch.json"
        with fs.open(out_p, "wb") as f:
            f.write(json.dumps(rec, indent=2, ensure_ascii=False).encode("utf-8"))
        log.info("=== ODR_OPENRESEARCHER_DONE statuses=%s scores=%s ===", statuses, scores)
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except Exception:
                proc.kill()


if __name__ == "__main__":
    main()
