#!/usr/bin/env python3
"""Live-check 6 seeded tasks each for the 4 NVIDIA NeMo Gym sources:
1. nvidia/Nemotron-RL-litmus-bench-v0.3 (Daytona DATA + rdkit + deterministic task_config regex/tolerance grader)
2. nvidia/Nemotron-RL-Agentic-Finance-v1 (Daytona DATA + live SEC EDGAR CLI tools mirroring finance_sec_search + judge vs expected_answer)
3. nvidia/Nemotron-RL-Finance-Tool-Calling-v1 (Daytona DATA + live SEC EDGAR CLI tools mirroring finance_sec_search + judge vs expected_answer)
4. nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1 (multi-turn user+tool simulator mirroring conversational_tool_use_simulation + judge)
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import logging
import math
import os
import random
import re
import tempfile
import time
import traceback
import urllib.request
from pathlib import Path
from typing import Any

import fsspec
from daytona import CreateSandboxFromImageParams, Daytona, DaytonaConfig, Image, Resources
from huggingface_hub import hf_hub_download

from livecheck_agentic import (
    TOGETHER_BASE_URL,
    TOGETHER_MODEL,
    grade_with_llm,
    prepare_harness_bundles,
    read_secret,
    run_harness_in_sandbox,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("livecheck_nemo4")

SEED = 20261217
V2_S3 = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v2"

LITMUS_DOCKERFILE = """FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends bash ca-certificates curl git && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir rdkit numpy scipy pandas sympy
WORKDIR /workspace
"""

FINANCE_DOCKERFILE = """FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends bash ca-certificates curl git jq && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir requests beautifulsoup4 lxml pandas numpy
WORKDIR /workspace
"""

SEC_CLI = """#!/usr/bin/env python3
\"\"\"SEC EDGAR CLI mirroring NVIDIA-NeMo/Gym finance_sec_search / sec_local_index.\"\"\"
import json, re, sys, urllib.request

HEADERS = {"User-Agent": "MarinResearchSeedTasks contact@marin.community", "Accept": "application/json,text/html"}

def fetch(url):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read().decode("utf-8", errors="replace")

def load_tickers():
    raw = fetch("https://www.sec.gov/files/company_tickers.json")
    return json.loads(raw)

def cmd_lookup(query):
    q = query.lower().strip()
    data = load_tickers()
    matches = []
    for entry in data.values():
        t = str(entry.get("ticker", "")).lower()
        title = str(entry.get("title", "")).lower()
        if q == t or q in title:
            matches.append({"ticker": entry["ticker"], "cik": str(entry["cik_str"]).zfill(10), "title": entry["title"]})
    matches.sort(key=lambda x: (0 if x["ticker"].lower() == q else 1, len(x["title"])))
    print(json.dumps(matches[:10], indent=2))

def cmd_filings(cik, form_filter=""):
    cik10 = str(cik).zfill(10)
    data = json.loads(fetch(f"https://data.sec.gov/submissions/CIK{cik10}.json"))
    recent = data.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    dates = recent.get("filingDate", [])
    acc = recent.get("accessionNumber", [])
    docs = recent.get("primaryDocument", [])
    out = []
    for f, d, a, doc in zip(forms, dates, acc, docs):
        if form_filter and form_filter.upper() not in f.upper():
            continue
        acc_nodash = a.replace("-", "")
        cik_int = str(int(cik10))
        out.append({
            "form": f,
            "filingDate": d,
            "accessionNumber": a,
            "url": f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}/{doc}",
        })
        if len(out) >= 20:
            break
    print(json.dumps(out, indent=2))

def cmd_read(url, query=""):
    from bs4 import BeautifulSoup
    html = fetch(url)
    soup = BeautifulSoup(html, "lxml")
    for s in soup(["script", "style"]):
        s.decompose()
    text = re.sub(r"\\s+", " ", soup.get_text(" ", strip=True))
    if not query:
        print(text[:12000])
        return
    q = query.lower()
    hits = []
    pos = 0
    while len(hits) < 5:
        idx = text.lower().find(q, pos)
        if idx < 0:
            break
        start = max(0, idx - 600)
        end = min(len(text), idx + 1400)
        hits.append(text[start:end])
        pos = idx + len(q)
    print(json.dumps({"url": url, "query": query, "n_hits": len(hits), "excerpts": hits}, indent=2))

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: sec_edgar lookup <ticker_or_name> | filings <cik> [form] | read <url> [search_term]")
        sys.exit(2)
    sub = sys.argv[1]
    if sub == "lookup":
        cmd_lookup(" ".join(sys.argv[2:]))
    elif sub == "filings":
        cmd_filings(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "")
    elif sub == "read":
        cmd_read(sys.argv[2], " ".join(sys.argv[3:]) if len(sys.argv) > 3 else "")
    else:
        print(f"Unknown subcommand {sub}")
        sys.exit(2)
"""


def together_chat(api_key: str, messages: list[dict[str, str]], max_tokens: int = 2048, temperature: float = 0.0) -> str:
    payload = {
        "model": TOGETHER_MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    req = urllib.request.Request(
        f"{TOGETHER_BASE_URL}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "marin-seedtasks/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.loads(r.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    return (msg.get("content") or msg.get("reasoning") or "").strip()


def grade_litmus_deterministic(response: str, expected: Any, task_config: dict[str, Any]) -> tuple[float, str]:
    regex = task_config.get("output_regex") or r"Answer:\s*([^\s<>\n]+)"
    matches = re.findall(regex, response, flags=re.I)
    if not matches:
        return 0.0, f"no regex match for {regex}"
    extracted = matches[-1]
    if isinstance(extracted, tuple):
        extracted = next((x for x in extracted if x), "")
    extracted = str(extracted).strip()
    match_cfg = task_config.get("match") or {}
    rule = str(match_cfg.get("rule", "exact")).lower()
    if rule in ("abs_window", "rel_window", "float", "numeric"):
        try:
            pred = float(extracted)
            gold = float(expected)
        except Exception as exc:
            return 0.0, f"float parse err ({extracted!r} vs {expected!r}): {exc}"
        abs_tol = float(match_cfg.get("abs_tol", 0.02))
        rel_tol = float(match_cfg.get("rel_tol", 0.0))
        ok = abs(pred - gold) <= abs_tol if rule == "abs_window" else math.isclose(pred, gold, rel_tol=rel_tol or 0.02, abs_tol=abs_tol)
        return (1.0 if ok else 0.0), f"pred={pred} gold={gold} rule={rule} tol={abs_tol}/{rel_tol}"
    ok = extracted.lower() == str(expected).strip().lower()
    return (1.0 if ok else 0.0), f"pred={extracted!r} gold={expected!r} rule={rule}"


def run_litmus(daytona: Daytona, together_key: str, oc_bin: Path, pi_tar: Path) -> dict[str, Any]:
    lp = hf_hub_download("nvidia/Nemotron-RL-litmus-bench-v0.3", "train.jsonl", repo_type="dataset")
    rows = []
    with open(lp, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    rng = random.Random(int.from_bytes(hashlib.sha256(f"{SEED}:litmus".encode()).digest()[:8], "big"))
    picks = rng.sample(rows, min(6, len(rows)))

    def one(idx: int, row: dict[str, Any]) -> dict[str, Any]:
        tid = f"nvidia_nemotron_rl_litmus_bench_v0_3:{row['uuid']}"
        harness = "pi" if idx % 2 == 0 else "opencode"
        prompt = "\n\n".join(m.get("content", "") for m in row["messages"] if isinstance(m, dict))
        prompt += "\n\nYou have Python 3 with rdkit, numpy, scipy, pandas, and sympy installed in this sandbox."
        tr: dict[str, Any] = {"task_id": tid, "harness": harness, "question_family": row.get("question_family"), "status": "unknown", "score": None, "cause": ""}
        sandbox = None
        try:
            with tempfile.TemporaryDirectory() as td:
                df = Path(td) / "Dockerfile"
                df.write_text(LITMUS_DOCKERFILE, encoding="utf-8")
                sandbox = daytona.create(CreateSandboxFromImageParams(image=Image.from_dockerfile(df), resources=Resources(cpu=2, memory=4, disk=10), auto_stop_interval=30), timeout=300)
            res = run_harness_in_sandbox(sandbox, harness, prompt, "/workspace", together_key, oc_bin, pi_tar, harness_timeout=360)
            tr["harness_rc"] = res["exit_code"]
            tr["elapsed"] = res.get("elapsed_s", 0)
            tr["response_preview"] = (res["stdout"] or "")[:400]
            score, note = grade_litmus_deterministic(res["stdout"] or "", row["expected_answer"], row.get("task_config") or {})
            tr["score"] = score
            tr["status"] = "ran OK"
            tr["cause"] = note
        except Exception as exc:
            tr["status"] = "error"
            tr["cause"] = f"{type(exc).__name__}: {exc}"
        finally:
            if sandbox is not None:
                try:
                    daytona.delete(sandbox)
                except Exception:
                    pass
        return tr

    traces = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        for fut in concurrent.futures.as_completed([ex.submit(one, i, r) for i, r in enumerate(picks)]):
            tr = fut.result()
            traces.append(tr)
            log.info("[litmus %s] status=%s score=%s cause=%s", tr["task_id"], tr["status"], tr["score"], tr["cause"][:100])
    scores = [t["score"] for t in traces if t["score"] is not None]
    return {"slug": "nvidia_nemotron_rl_litmus_bench_v0_3", "source": "nvidia/Nemotron-RL-litmus-bench-v0.3", "n_tasks": len(traces), "statuses": [t["status"] for t in traces], "scores": scores, "mean_score": sum(scores) / len(scores) if scores else None, "traces": traces}


def run_finance(repo: str, filename: str, slug: str, daytona: Daytona, together_key: str, oc_bin: Path, pi_tar: Path) -> dict[str, Any]:
    lp = hf_hub_download(repo, filename, repo_type="dataset")
    rows = []
    with open(lp, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    rng = random.Random(int.from_bytes(hashlib.sha256(f"{SEED}:{slug}".encode()).digest()[:8], "big"))
    picks = rng.sample(rows, min(6, len(rows)))

    def one(idx: int, row: dict[str, Any]) -> dict[str, Any]:
        tid = f"{slug}:{row.get('uuid', idx)}"
        harness = "pi" if idx % 2 == 0 else "opencode"
        question = row.get("question") or row.get("problem") or ""
        cur_date = row.get("current_date") or ""
        expected = str(row.get("expected_answer") or row.get("generation") or "")
        prompt = (
            f"You are a financial analyst with live SEC EDGAR access via the CLI tool `sec_edgar`:\n"
            f"- `sec_edgar lookup <ticker_or_company_name>` -> returns CIK and company title\n"
            f"- `sec_edgar filings <cik> [10-K|10-Q|8-K]` -> lists recent SEC filings and URLs\n"
            f"- `sec_edgar read <filing_url> [search_term]` -> extracts filing text or matching excerpts\n"
            f"Current reference date: {cur_date}\n\n"
            f"Question:\n{question}\n\n"
            f"Use `sec_edgar` to look up the relevant SEC filings and provide a clear, accurate final answer."
        )
        tr: dict[str, Any] = {"task_id": tid, "harness": harness, "status": "unknown", "score": None, "cause": ""}
        sandbox = None
        try:
            with tempfile.TemporaryDirectory() as td:
                df = Path(td) / "Dockerfile"
                df.write_text(FINANCE_DOCKERFILE, encoding="utf-8")
                sandbox = daytona.create(CreateSandboxFromImageParams(image=Image.from_dockerfile(df), resources=Resources(cpu=2, memory=4, disk=10), auto_stop_interval=30), timeout=300)
            sandbox.fs.upload_file(SEC_CLI.encode("utf-8"), "/usr/local/bin/sec_edgar")
            sandbox.process.exec("chmod +x /usr/local/bin/sec_edgar", timeout=15)
            res = run_harness_in_sandbox(sandbox, harness, prompt, "/workspace", together_key, oc_bin, pi_tar, harness_timeout=480)
            tr["harness_rc"] = res["exit_code"]
            tr["elapsed"] = res.get("elapsed_s", 0)
            tr["response_preview"] = (res["stdout"] or "")[:400]
            g = grade_with_llm(together_key, question, f"Reference answer:\n{expected[:4000]}", res["stdout"] or "", "(SEC EDGAR finance task)")
            sc = g.get("score")
            rationale = str(g.get("reason") or g.get("error") or "")
            tr["score"] = sc
            tr["status"] = "ran OK" if sc is not None else "grader_err"
            tr["cause"] = rationale[:200]
        except Exception as exc:
            tr["status"] = "error"
            tr["cause"] = f"{type(exc).__name__}: {exc}"
        finally:
            if sandbox is not None:
                try:
                    daytona.delete(sandbox)
                except Exception:
                    pass
        return tr

    traces = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        for fut in concurrent.futures.as_completed([ex.submit(one, i, r) for i, r in enumerate(picks)]):
            tr = fut.result()
            traces.append(tr)
            log.info("[%s %s] status=%s score=%s cause=%s", slug, tr["task_id"], tr["status"], tr["score"], tr["cause"][:100])
    scores = [t["score"] for t in traces if t["score"] is not None]
    return {"slug": slug, "source": repo, "n_tasks": len(traces), "statuses": [t["status"] for t in traces], "scores": scores, "mean_score": sum(scores) / len(scores) if scores else None, "traces": traces}


def run_conv_tool_use(together_key: str) -> dict[str, Any]:
    """Mirror NVIDIA-NeMo/Gym conversational_tool_use_simulation: multi-turn agent <-> simulated user + tool executor."""
    lp = hf_hub_download("nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1", "data/train.jsonl", repo_type="dataset")
    rows = []
    with open(lp, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if line.strip():
                rows.append(json.loads(line))
            if len(rows) >= 2000:
                break
    rng = random.Random(int.from_bytes(hashlib.sha256(f"{SEED}:conv_tool_use".encode()).digest()[:8], "big"))
    picks = rng.sample(rows, min(6, len(rows)))

    def one(idx: int, row: dict[str, Any]) -> dict[str, Any]:
        tid = f"nvidia_nemotron_rl_agentic_conversational_tool_use_seed_v1:{row['id']}"
        policy = row.get("policy", "")
        tools = row.get("tools", [])
        scenario = row.get("customer_scenario", {})
        tools_summary = json.dumps(tools, ensure_ascii=False)[:6000]
        agent_sys = (
            f"You are a customer service agent. Follow this policy strictly:\n<policy>\n{policy[:6000]}\n</policy>\n\n"
            f"Available tools (JSON schema):\n{tools_summary}\n\n"
            f"On each turn, either output a tool call as `TOOL_CALL: {{\"name\": \"...\", \"arguments\": {{...}}}}` "
            f"OR send a reply to the customer. When the customer's issue is fully resolved, include `[RESOLVED]`."
        )
        user_sys = (
            f"You are simulating a customer contacting support.\nScenario:\n{json.dumps(scenario, ensure_ascii=False)}\n"
            f"Stay in character, provide details when asked, and say `GOODBYE` once resolved."
        )
        tool_sys = (
            f"You are a deterministic mock backend simulator for these tools:\n{tools_summary}\n"
            f"Context: {json.dumps(scenario, ensure_ascii=False)}\n"
            f"Return realistic JSON tool output consistent with the scenario and prior calls."
        )
        tr: dict[str, Any] = {"task_id": tid, "domain": row.get("domain_name"), "status": "unknown", "score": None, "cause": "", "turns": 0, "tool_calls": 0}
        try:
            transcript: list[dict[str, str]] = []
            # Customer opens
            u_msg = together_chat(together_key, [{"role": "system", "content": user_sys}, {"role": "user", "content": "Start the conversation with your request."}], max_tokens=512)
            transcript.append({"role": "user", "content": u_msg})
            agent_msgs = [{"role": "system", "content": agent_sys}, {"role": "user", "content": u_msg}]
            for turn in range(6):
                tr["turns"] = turn + 1
                a_reply = together_chat(together_key, agent_msgs, max_tokens=1024)
                transcript.append({"role": "assistant", "content": a_reply})
                agent_msgs.append({"role": "assistant", "content": a_reply})
                if "TOOL_CALL:" in a_reply:
                    tr["tool_calls"] += 1
                    t_out = together_chat(together_key, [{"role": "system", "content": tool_sys}, {"role": "user", "content": f"Conversation so far:\n{json.dumps(transcript[-4:], ensure_ascii=False)}\nExecute the TOOL_CALL and return JSON."}], max_tokens=512)
                    transcript.append({"role": "tool", "content": t_out})
                    agent_msgs.append({"role": "user", "content": f"TOOL_RESULT: {t_out}"})
                    continue
                if "[RESOLVED]" in a_reply:
                    break
                u_reply = together_chat(together_key, [{"role": "system", "content": user_sys}, {"role": "user", "content": f"Transcript:\n{json.dumps(transcript[-6:], ensure_ascii=False)}\nRespond as the customer."}], max_tokens=512)
                transcript.append({"role": "user", "content": u_reply})
                agent_msgs.append({"role": "user", "content": u_reply})
                if "GOODBYE" in u_reply.upper():
                    break
            g = grade_with_llm(
                together_key,
                f"Customer scenario: {json.dumps(scenario, ensure_ascii=False)}\nPolicy excerpt:\n{policy[:2500]}",
                "Grade 0 or 1 on whether the agent followed the policy, used tools appropriately, and resolved the customer scenario.",
                json.dumps(transcript, ensure_ascii=False)[:8000],
                f"turns={tr['turns']} tool_calls={tr['tool_calls']}",
            )
            sc = g.get("score")
            rationale = str(g.get("reason") or g.get("error") or "")
            tr["score"] = sc
            tr["status"] = "ran OK" if sc is not None else "grader_err"
            tr["cause"] = f"turns={tr['turns']} tool_calls={tr['tool_calls']} {rationale[:160]}"
        except Exception as exc:
            tr["status"] = "error"
            tr["cause"] = f"{type(exc).__name__}: {exc}"
        return tr

    traces = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        for fut in concurrent.futures.as_completed([ex.submit(one, i, r) for i, r in enumerate(picks)]):
            tr = fut.result()
            traces.append(tr)
            log.info("[conv_tool_use %s] status=%s score=%s cause=%s", tr["task_id"], tr["status"], tr["score"], tr["cause"][:100])
    scores = [t["score"] for t in traces if t["score"] is not None]
    return {"slug": "nvidia_nemotron_rl_agentic_conversational_tool_use_seed_v1", "source": "nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1", "n_tasks": len(traces), "statuses": [t["status"] for t in traces], "scores": scores, "mean_score": sum(scores) / len(scores) if scores else None, "traces": traces}


def main() -> None:
    together_key = read_secret("TOGETHER_API_KEY")
    daytona_key = read_secret("DAYTONA_DATA_API_KEY")
    daytona = Daytona(DaytonaConfig(api_key=daytona_key))
    oc_bin, pi_tar = prepare_harness_bundles(Path("/tmp/seedtasks_harnesses"))
    fs, root = fsspec.core.url_to_fs(V2_S3)
    root = root.rstrip("/")

    results = [
        run_litmus(daytona, together_key, oc_bin, pi_tar),
        run_finance("nvidia/Nemotron-RL-Agentic-Finance-v1", "data/train.jsonl", "nvidia_nemotron_rl_agentic_finance_v1", daytona, together_key, oc_bin, pi_tar),
        run_finance("nvidia/Nemotron-RL-Finance-Tool-Calling-v1", "final_result_rl_shuffled_kept.jsonl", "nvidia_nemotron_rl_finance_tool_calling_v1", daytona, together_key, oc_bin, pi_tar),
        run_conv_tool_use(together_key),
    ]
    for rec in results:
        out_p = f"{root}/livecheck/agentic/{rec['slug']}.json"
        with fs.open(out_p, "wb") as f:
            f.write(json.dumps(rec, indent=2, ensure_ascii=False).encode("utf-8"))
        log.info("=== NEMO_SOURCE_DONE %s statuses=%s scores=%s ===", rec["slug"], rec["statuses"], rec["scores"])


if __name__ == "__main__":
    main()
