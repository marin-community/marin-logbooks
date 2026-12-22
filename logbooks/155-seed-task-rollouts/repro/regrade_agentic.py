#!/usr/bin/env python3
"""Re-grade all completed agentic traces in S3 using GLM-5.3-Flash on Together
(with proper User-Agent header) and print full per-source trace diagnostics."""
from __future__ import annotations

import json
import os
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any

import fsspec

TOGETHER_BASE_URL = "https://api.together.xyz/v1"
TOGETHER_MODEL = "zai-org/GLM-5.3-Flash"


def read_secret(name: str) -> str:
    p = Path(f"/run/rigging/secrets/{name}")
    if p.is_file():
        return p.read_text(encoding="utf-8").strip()
    return os.environ[name].strip()


def together_chat(api_key: str, prompt: str) -> str:
    payload = {
        "model": TOGETHER_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 4096,
        "response_format": {"type": "json_object"},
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
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    msg = body["choices"][0]["message"]
    return str(msg.get("content") or msg.get("reasoning") or "")


def grade_trace(api_key: str, task_id: str, source: str, grader_desc: str, stdout: str, ws: str) -> dict[str, Any]:
    prompt = (
        "You are a strict grading verifier. Evaluate whether the agent's response and workspace output "
        "satisfy the task and grader specification.\n"
        "Respond with valid JSON ONLY: {\"score\": 0 or 1, \"task_has_full_context\": true or false, "
        "\"reason\": \"one concise sentence\"}.\n\n"
        f"SOURCE: {source}\nTASK_ID: {task_id}\nGRADER SPEC:\n{grader_desc}\n\n"
        f"AGENT OUTPUT (truncated to 4000 chars):\n{stdout[:4000]}\n\n"
        f"WORKSPACE SUMMARY:\n{ws[:1500]}"
    )
    raw = together_chat(api_key, prompt)
    m = re.search(r"\{[^{}]*\"score\"[^{}]*\}", raw, flags=re.S)
    if m:
        parsed = json.loads(m.group(0))
    else:
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.S)
        try:
            parsed = json.loads(cleaned)
        except Exception:
            sm = re.search(r'"score"\s*:\s*([01](?:\.\d+)?)', raw)
            parsed = {
                "score": float(sm.group(1)) if sm else 0.0,
                "task_has_full_context": "missing" not in raw.lower()[:300],
                "reason": raw[:280] if raw else "empty judge output",
            }
    return {
        "grader_mode": "llm_judge_glm53_flash",
        "score": float(parsed["score"]),
        "task_has_full_context": bool(parsed.get("task_has_full_context", True)),
        "reason": str(parsed.get("reason", ""))[:300],
    }


def main() -> None:
    s3_v2_prefix = sys.argv[1].rstrip("/")
    together_key = read_secret("TOGETHER_API_KEY")
    fs, root = fsspec.core.url_to_fs(s3_v2_prefix)
    lc_dir = f"{root.rstrip('/')}/livecheck/agentic"

    # Load grader descriptions from manifest.json
    manifest = json.loads(fs.cat_file(f"{root.rstrip('/')}/manifest.json").decode("utf-8"))
    grader_by_slug = {m["slug"]: m.get("grader", "") for m in manifest}

    files = sorted(p for p in fs.ls(lc_dir) if p.endswith(".json") and not p.endswith("_summary.json"))
    summary = []
    for p in files:
        rec = json.loads(fs.cat_file(p).decode("utf-8"))
        slug = rec["slug"]
        grader_desc = grader_by_slug.get(slug, "")
        changed = False
        for t in rec["traces"]:
            hr = t.get("harness_result") or {}
            if t.get("status") == "grader error" and hr.get("exit_code") == 0 and (hr.get("stdout") or "").strip():
                try:
                    g = grade_trace(together_key, t["task_id"], t["source"], grader_desc, hr["stdout"], hr.get("workspace_summary", ""))
                    t["grade"] = g
                    t["score"] = g["score"]
                    t["status"] = "ran OK" if g["task_has_full_context"] else "task missing context"
                    t["cause"] = g["reason"]
                    changed = True
                except Exception as e:
                    t["cause"] = f"Regrade error ({type(e).__name__}): {str(e)[:200]}"
                    changed = True
        if changed:
            rec["statuses"] = [t["status"] for t in rec["traces"]]
            rec["scores"] = [t["score"] for t in rec["traces"] if t["score"] is not None]
            rec["mean_score"] = (sum(rec["scores"]) / len(rec["scores"])) if rec["scores"] else None
            with fs.open(p, "wb") as f:
                f.write(json.dumps(rec, indent=2).encode("utf-8"))
        summary.append(rec)

    with fs.open(f"{lc_dir}/_summary.json", "wb") as f:
        f.write(json.dumps(summary, indent=2).encode("utf-8"))

    print(f"=== AGENTIC LIVECHECK FULL SUMMARY ({len(summary)} sources) ===")
    for rec in summary:
        slug = rec["slug"]
        st = rec["statuses"]
        sc = rec["scores"]
        n_ok = sum(1 for x in st if x == "ran OK")
        causes = [f"{t['harness']}:{t['status']}:{t.get('cause','')[:90]}" for t in rec["traces"]]
        print(f"{slug:55s} | ok={n_ok}/3 | scores={sc} | {' ; '.join(causes)[:200]}")


if __name__ == "__main__":
    main()
