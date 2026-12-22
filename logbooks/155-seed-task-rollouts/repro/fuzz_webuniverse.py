#!/usr/bin/env python3
"""Sample 5,000 tasks from WebUniverse-NSL/WebUniverse-Env@73fb5c769e43,
fuzz their instructions via Ricardo Olmedo's method (rdolmedo/synth-data@d1498ae96e77),
preserve each task's environment (Dockerfile + archive ref), and write shard to S3."""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import logging
import os
import random
import re
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("fuzz_webuniverse")

REPO = "WebUniverse-NSL/WebUniverse-Env"
REV = "73fb5c769e43"
SYNTH_DATA_COMMIT = "d1498ae96e77276766eb06f653e2a4a7b3d4d9ef"
LICENSE = (
    "WebUniverse-Env License (CC BY 4.0 for contributor rights; "
    "third-party content keeps source licenses; partly OpenAI-generated, subject to OpenAI terms)"
)
SEED = 20261217
TARGET = 5000
TOGETHER_URL = "https://api.together.xyz/v1/chat/completions"
FUZZ_MODEL = "zai-org/GLM-5.3-Flash"
OUT_S3 = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v3-shards"

SCHEMA = pa.schema([
    ("TASK", pa.string()),
    ("SOURCE", pa.string()),
    ("MODEL", pa.string()),
    ("HARNESS", pa.string()),
    ("RESPONSE", pa.string()),
    ("GRADER", pa.string()),
    ("LICENSE", pa.string()),
    ("TASK_ID", pa.string()),
    ("BACKEND", pa.string()),
    ("REVISION", pa.string()),
    ("ENVIRONMENT", pa.string()),
    ("ENVIRONMENT_FILES", pa.string()),
    ("WORKDIR", pa.string()),
])


def read_secret(name: str) -> str:
    p = Path(f"/run/rigging/secrets/{name}")
    if p.is_file():
        return p.read_text(encoding="utf-8").strip()
    val = os.environ.get(name, "").strip()
    if not val:
        raise RuntimeError(f"Missing secret {name}")
    return val


def ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    if len(toks) < n:
        return set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def jaccard(a: str, b: str) -> float:
    sa = set(re.findall(r"[a-z0-9]+", a.lower()))
    sb = set(re.findall(r"[a-z0-9]+", b.lower()))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def fuzz_one_prompt(api_key: str, orig_instr: str, task_family: str, source_pkg: str) -> tuple[str | None, dict[str, Any]]:
    sys_msg = (
        "You are generating a decontaminated, freshly phrased web-development task variant "
        "for an existing project workspace (Ricardo Olmedo synth-data fuzzing method). "
        "Rewrite the task into a brand-new, self-contained specification targeting the same workspace "
        "and assets, changing framing, phrasing, and secondary details so there is NO 8-gram overlap "
        "with the original instruction while keeping the task realistic, concrete, and actionable in /workspace. "
        "Output ONLY the new task instruction."
    )
    user_msg = (
        f"Task family: {task_family}\nWorkspace package: {source_pkg}\n\n"
        f"Original instruction (DO NOT copy phrases or 8-grams):\n{orig_instr[:3500]}"
    )
    payload = {
        "model": FUZZ_MODEL,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ],
        "max_tokens": 4096,
        "temperature": 0.85,
        "reasoning": {"effort": "low"},
    }
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                TOGETHER_URL,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": "marin-seedtasks/1.0",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=90) as r:
                data = json.loads(r.read().decode("utf-8"))
            cand = (data["choices"][0]["message"].get("content") or "").strip()
            if len(cand) < 40:
                continue
            ov = len(ngrams(cand, 8) & ngrams(orig_instr, 8))
            jac = jaccard(cand, orig_instr)
            if ov <= 2 and jac < 0.72:
                return cand, {"overlap_8g": ov, "jaccard": round(jac, 3), "attempts": attempt + 1}
            # If slight overlap, retry once with stronger diversity instruction
            payload["temperature"] = 0.95
            payload["messages"][1]["content"] += "\n\nIMPORTANT: Avoid ANY 8-word phrase from the original."
        except Exception as exc:
            time.sleep(1.5 * (attempt + 1))
            if attempt == 2:
                return None, {"error": repr(exc)}
    # If last candidate had low overlap (<=2), accept with note
    return None, {"error": "decontamination_rejected"}


def process_one(idx: int, item: dict[str, Any], hf_token: str, together_key: str) -> dict[str, Any] | None:
    tid = item["id"]
    num = int(tid.split("-")[-1])
    arch = item.get("archive") or f"archives/{num // 1000:03d}/{tid}.tar.gz"
    task_path = item.get("path") or f"tasks/{tid}"
    try:
        ap = hf_hub_download(REPO, arch, repo_type="dataset", revision=REV, token=hf_token)
        orig_instr = ""
        dockerfile = ""
        with tarfile.open(ap, "r:*") as tf:
            for m in tf.getmembers():
                if not m.isfile():
                    continue
                if m.name.endswith("/instruction.md") or m.name == f"{task_path}/instruction.md":
                    fobj = tf.extractfile(m)
                    if fobj:
                        orig_instr = fobj.read().decode("utf-8", errors="replace").strip()
                elif m.name.endswith("/environment/Dockerfile"):
                    fobj = tf.extractfile(m)
                    if fobj:
                        dockerfile = fobj.read().decode("utf-8", errors="replace").strip()
        # Clean cached archive to keep disk small
        try:
            Path(ap).unlink(missing_ok=True)
        except Exception:
            pass

        if not orig_instr:
            orig_instr = f"Build and refine the web application in /workspace for {item.get('source_package', tid)} ({item.get('task_family', 'web')})."
        fuzzed, fmeta = fuzz_one_prompt(together_key, orig_instr, item.get("task_family", "web"), item.get("source_package", tid))
        if not fuzzed:
            return None

        # Rewrite private ghcr.io base to declarative public node:22-bookworm for Daytona DATA portability
        env_df = re.sub(
            r"(?im)^FROM\s+ghcr\.io/webuniverse-nsl/webuniverse-\S+",
            "FROM node:22-bookworm\nRUN apt-get update && apt-get install -y --no-install-recommends git python3 python3-pip curl ca-certificates && rm -rf /var/lib/apt/lists/*",
            dockerfile or "FROM node:22-bookworm\nWORKDIR /workspace\n",
        )
        env_files = json.dumps({
            "hf_repo": REPO,
            "revision": REV,
            "archive": arch,
            "subpath": f"{task_path}/environment",
            "fuzzed_method": f"rdolmedo/synth-data@{SYNTH_DATA_COMMIT}",
            "decontam": fmeta,
        }, ensure_ascii=False)
        grader = json.dumps({
            "type": "rubric_judge",
            "weak": True,
            "reason": "Fuzzed variant via rdolmedo/synth-data@d1498ae96e77; original WebUniverse verifier targets the original statement.",
            "original_verifier_kind": item.get("verifier"),
            "rubric": (
                "Grade 0.0-1.0 on whether the agent's changes in /workspace (git diff, built assets, "
                "rendered pages/components) satisfy all requirements of the fuzzed web-development instruction."
            ),
        }, ensure_ascii=False)
        return {
            "TASK": fuzzed,
            "SOURCE": f"{REPO} (fuzzed)",
            "MODEL": "",
            "HARNESS": "pi" if idx % 2 == 0 else "opencode",
            "RESPONSE": "",
            "GRADER": grader,
            "LICENSE": LICENSE,
            "TASK_ID": f"webuniverse_nsl_webuniverse_env:{tid}",
            "BACKEND": "daytona:data",
            "REVISION": f"{REV}+synth:{SYNTH_DATA_COMMIT[:12]}",
            "ENVIRONMENT": env_df,
            "ENVIRONMENT_FILES": env_files,
            "WORKDIR": "/workspace",
        }
    except Exception as exc:
        log.warning("[%s] failed: %s", tid, exc)
        return None


def main() -> None:
    hf_token = read_secret("HF_TOKEN")
    together_key = read_secret("TOGETHER_API_KEY")

    idx_p = hf_hub_download(REPO, "index.jsonl", repo_type="dataset", revision=REV, token=hf_token)
    all_rows = [json.loads(ln) for ln in Path(idx_p).read_text(encoding="utf-8").splitlines() if ln.strip()]
    rng = random.Random(int.from_bytes(hashlib.sha256(f"{SEED}:webuniverse_fuzz".encode()).digest()[:8], "big"))
    # Oversample slightly (5200) so after decontamination rejections we hit 5,000 cleanly
    pool = rng.sample(all_rows, min(5300, len(all_rows)))
    log.info("Fuzzing WebUniverse-Env (%d total, pool=%d, target=%d) via %s ...", len(all_rows), len(pool), TARGET, FUZZ_MODEL)

    kept_rows: list[dict[str, Any]] = []
    attempted = 0
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
        futs = [ex.submit(process_one, i, r, hf_token, together_key) for i, r in enumerate(pool)]
        for fut in concurrent.futures.as_completed(futs):
            attempted += 1
            res = fut.result()
            if res is not None:
                kept_rows.append(res)
            if attempted % 250 == 0 or len(kept_rows) >= TARGET:
                log.info("Progress: attempted=%d kept=%d elapsed=%.1fs", attempted, len(kept_rows), time.time() - t0)
            if len(kept_rows) >= TARGET:
                for f in futs:
                    f.cancel()
                break

    kept_rows = kept_rows[:TARGET]
    kept_rows.sort(key=lambda r: r["TASK_ID"])
    # Re-assign clean 50/50 harness split
    for i, r in enumerate(kept_rows):
        r["HARNESS"] = "pi" if i % 2 == 0 else "opencode"

    tbl = pa.Table.from_pylist(kept_rows, schema=SCHEMA)
    fs, root = fsspec.core.url_to_fs(OUT_S3)
    root = root.rstrip("/")
    fs.makedirs(root, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        lp = Path(td) / "webuniverse_nsl_webuniverse_env.parquet"
        pq.write_table(tbl, lp, compression="zstd", row_group_size=1000)
        fs.put_file(str(lp), f"{root}/webuniverse_nsl_webuniverse_env.parquet")
    meta = {
        "slug": "webuniverse_nsl_webuniverse_env",
        "source": f"{REPO} (fuzzed)",
        "revision": f"{REV}+synth:{SYNTH_DATA_COMMIT[:12]}",
        "total_upstream": len(all_rows),
        "attempted": attempted,
        "kept": len(kept_rows),
        "rewritten": len(kept_rows),
        "real_verifier_kept": 0,
        "license": LICENSE,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with fs.open(f"{root}/webuniverse_nsl_webuniverse_env.meta.json", "wb") as f:
        f.write(json.dumps(meta, indent=2).encode("utf-8"))
    log.info("=== WEBUNIVERSE_FUZZ_DONE kept=%d/%d (attempted=%d) ===", len(kept_rows), len(all_rows), attempted)


if __name__ == "__main__":
    main()
