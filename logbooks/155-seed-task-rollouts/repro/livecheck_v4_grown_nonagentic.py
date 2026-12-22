#!/usr/bin/env python3
"""Run 3 live checks per grown non-agentic source in 20261217-v4/seed_tasks.parquet
with GLM-5.3-Flash on Together + grading, verifying every grown shard renders and grades cleanly."""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import logging
import os
import random
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import fsspec
import pyarrow.parquet as pq

from livecheck_agentic import TOGETHER_BASE_URL, TOGETHER_MODEL, grade_with_llm, read_secret

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("livecheck_v4_nonagentic")

SEED = 20261217
V4_S3 = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v4"


def call_together(api_key: str, prompt: str) -> str:
    payload = json.dumps({
        "model": TOGETHER_MODEL,
        "messages": [{"role": "user", "content": prompt[:16000]}],
        "max_tokens": 2048,
        "temperature": 0.2,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{TOGETHER_BASE_URL}/chat/completions",
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "MarinSeedTasks/1.0",
        },
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = json.loads(r.read().decode("utf-8"))
            msg = data["choices"][0]["message"]
            txt = (msg.get("content") or msg.get("reasoning") or "").strip()
            if txt:
                return txt
        except Exception as e:
            if attempt == 2:
                return f"[ERROR: {type(e).__name__}: {str(e)[:200]}]"
            time.sleep(2 ** attempt)
    return ""


def check_one(slug: str, row: dict[str, Any], api_key: str) -> dict[str, Any]:
    t0 = time.time()
    resp = call_together(api_key, row["TASK"])
    if not resp or resp.startswith("[ERROR:"):
        return {
            "slug": slug,
            "task_id": row["TASK_ID"],
            "status": "model error",
            "score": None,
            "elapsed_s": round(time.time() - t0, 1),
            "cause": resp[:200],
        }
    for g_try in range(2):
        try:
            g = grade_with_llm(api_key, row["TASK"], row["GRADER"], resp, "")
            return {
                "slug": slug,
                "task_id": row["TASK_ID"],
                "status": "ran OK" if g.get("task_has_full_context", True) else "task missing context",
                "score": g.get("score"),
                "elapsed_s": round(time.time() - t0, 1),
                "cause": g.get("reason", "")[:200],
            }
        except Exception as e:
            if g_try == 1:
                return {
                    "slug": slug,
                    "task_id": row["TASK_ID"],
                    "status": "judge error",
                    "score": None,
                    "elapsed_s": round(time.time() - t0, 1),
                    "cause": f"{type(e).__name__}: {str(e)[:180]}",
                }
            time.sleep(1)


def main() -> None:
    api_key = read_secret("TOGETHER_API_KEY")
    fs = fsspec.filesystem("s3")
    report = json.loads(fs.cat_file(f"{V4_S3}/growth_report.json"))
    grown_slugs = [g["slug"] for g in report["grown_sources"]]

    with tempfile.TemporaryDirectory() as td:
        lp = Path(td) / "seed_tasks.parquet"
        fs.get_file(f"{V4_S3}/seed_tasks.parquet", str(lp))
        tbl = pq.read_table(lp, columns=["TASK", "SOURCE", "GRADER", "TASK_ID", "BACKEND"])

    tids = tbl["TASK_ID"].to_pylist()
    backends = tbl["BACKEND"].to_pylist()
    slug_to_idxs: dict[str, list[int]] = {}
    for i, (tid, bk) in enumerate(zip(tids, backends)):
        slug = tid.split(":", 1)[0]
        if slug in grown_slugs and bk in ("", "none"):
            slug_to_idxs.setdefault(slug, []).append(i)

    jobs = []
    for slug, idxs in sorted(slug_to_idxs.items()):
        rng = random.Random(int.from_bytes(hashlib.sha256(f"{SEED}:v4_lc:{slug}".encode()).digest()[:8], "big"))
        picked = sorted(rng.sample(idxs, min(3, len(idxs))))
        for i in picked:
            jobs.append((slug, {c: tbl[c][i].as_py() for c in tbl.column_names}))

    log.info("Running %d non-agentic live checks across %d grown sources...", len(jobs), len(slug_to_idxs))
    by_slug: dict[str, list[dict[str, Any]]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(check_one, slug, r, api_key) for slug, r in jobs]
        for fut in concurrent.futures.as_completed(futs):
            tr = fut.result()
            by_slug.setdefault(tr["slug"], []).append(tr)

    summary = {}
    for slug, traces in sorted(by_slug.items()):
        statuses = [t["status"] for t in traces]
        scores = [t["score"] for t in traces if t["score"] is not None]
        summary[slug] = {"statuses": statuses, "scores": scores, "traces": traces}
        log.info("NONAGENTIC %-58s statuses=%s scores=%s", slug, statuses, scores)

    with fs.open(f"{V4_S3}/livecheck/grown_nonagentic.json", "wb") as f:
        f.write(json.dumps(summary, indent=2, ensure_ascii=False).encode("utf-8"))
    log.info("=== GROWN_NONAGENTIC_LIVECHECK_DONE %d sources ===", len(summary))


if __name__ == "__main__":
    main()
