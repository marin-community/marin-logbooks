#!/usr/bin/env python3
"""Live-check 3 seeded tasks per source pulling our newly published digest-pinned
cr.hf.co/open-athena/seedtasks-envs@sha256:... images on Daytona DATA."""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import logging
import random
import tempfile
import traceback
from pathlib import Path
from typing import Any

import fsspec
import pyarrow.parquet as pq
from daytona import CreateSandboxFromImageParams, Daytona, DaytonaConfig, Resources

from livecheck_agentic import (
    grade_with_llm,
    prepare_harness_bundles,
    read_secret,
    run_harness_in_sandbox,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("livecheck_crhf")

SEED = 20261217
V3_S3 = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v3"
DIGESTS_S3 = f"{V3_S3}/published_images/batch1_digests.json"

TARGETS = [
    ("envcommons_enigmadecrypt", "envcommons_enigmadecrypt"),
    ("baidu_frontier_research_officerl_500", "baidu_frontier_research_officerl_500"),
    ("silicon_evol_silicongym_data", "silicon_evol_silicongym_data"),
    ("nvidia_nemotron_rl_litmus_bench_v0_3", "nvidia_nemotron_rl_litmus_bench_v0_3"),
    ("nvidia_nemotron_rl_finance_tool_calling_v1", "nvidia_nemotron_rl_finance"),
    ("zhanli_li_dataworld_train_2k_part1", "zhanli_li_dataworld_train_2k_part1"),
]


def check_one(
    slug: str,
    image_ref: str,
    row: dict[str, Any],
    daytona: Daytona,
    together_key: str,
    oc_bin: Path,
    pi_tar: Path,
) -> dict[str, Any]:
    tr: dict[str, Any] = {
        "slug": slug,
        "task_id": row["TASK_ID"],
        "harness": row["HARNESS"] or "pi",
        "image": image_ref,
        "status": "unknown",
        "score": None,
        "cause": "",
    }
    sb = None
    try:
        params = CreateSandboxFromImageParams(
            image=image_ref,
            resources=Resources(cpu=2, memory=4),
            auto_stop_interval=15,
        )
        sb = daytona.create(params, timeout=180)
        sb.process.exec("mkdir -p /workspace", timeout=15)

        # For OfficeRL-500, copy baked seed files from /opt/officerl/seeds/<inst>/ into /workspace/
        if slug == "baidu_frontier_research_officerl_500":
            inst = row["TASK_ID"].split(":", 1)[1]
            sb.process.exec(f"cp -r /opt/officerl/seeds/{inst}/* /workspace/ 2>/dev/null || true", timeout=15)

        h_res = run_harness_in_sandbox(
            sb,
            tr["harness"],
            row["TASK"],
            "/workspace",
            together_key,
            oc_bin,
            pi_tar,
            harness_timeout=360,
        )
        tr["elapsed_s"] = h_res.get("elapsed_s")
        if h_res["exit_code"] != 0 or not h_res["stdout"].strip():
            tr["status"] = "harness error"
            tr["cause"] = f"{tr['harness']} rc={h_res['exit_code']}: {h_res['stdout'][-250:]}"
            return tr

        g = grade_with_llm(together_key, row["TASK"], row["GRADER"], h_res["stdout"], h_res["workspace_summary"])
        tr["score"] = g["score"]
        tr["status"] = "ran OK" if g.get("task_has_full_context", True) else "task missing context"
        tr["cause"] = g.get("reason", "")[:200]
    except Exception as e:
        tr["status"] = "environment failed to build"
        tr["cause"] = f"{type(e).__name__}: {str(e)[:250]}"
        tr["traceback"] = traceback.format_exc()[-400:]
    finally:
        if sb is not None:
            try:
                daytona.delete(sb)
            except Exception:
                pass
    return tr


def main() -> None:
    daytona = Daytona(DaytonaConfig(api_key=read_secret("DAYTONA_DATA_API_KEY")))
    together_key = read_secret("TOGETHER_API_KEY")
    oc_bin, pi_tar = prepare_harness_bundles(Path("/tmp/harness_cache"))

    fs, root = fsspec.core.url_to_fs(V3_S3)
    root = root.rstrip("/")
    digests = json.loads(fs.cat_file(DIGESTS_S3))

    with tempfile.TemporaryDirectory() as td:
        lp = Path(td) / "seed_tasks.parquet"
        fs.get_file(f"{root}/seed_tasks.parquet", str(lp))
        tbl = pq.read_table(lp)

    tids = tbl["TASK_ID"].to_pylist()
    jobs = []
    for slug, dkey in TARGETS:
        img = digests[dkey]
        idxs = [i for i, tid in enumerate(tids) if tid.startswith(f"{slug}:")]
        rng = random.Random(int.from_bytes(hashlib.sha256(f"{SEED}:crhf:{slug}".encode()).digest()[:8], "big"))
        picked = sorted(rng.sample(idxs, min(3, len(idxs))))
        for r in tbl.take(picked).to_pylist():
            jobs.append((slug, img, r))

    log.info("Running %d live checks across %d published cr.hf.co images...", len(jobs), len(TARGETS))
    by_slug: dict[str, list[dict[str, Any]]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(check_one, slug, img, r, daytona, together_key, oc_bin, pi_tar) for slug, img, r in jobs]
        for fut in concurrent.futures.as_completed(futs):
            tr = fut.result()
            by_slug.setdefault(tr["slug"], []).append(tr)
            log.info("[%s %s] status=%s score=%s cause=%s", tr["slug"], tr["task_id"], tr["status"], tr["score"], tr["cause"][:100])

    summary = {}
    for slug, traces in sorted(by_slug.items()):
        statuses = [t["status"] for t in traces]
        scores = [t["score"] for t in traces if t["score"] is not None]
        summary[slug] = {"image": traces[0]["image"], "statuses": statuses, "scores": scores, "traces": traces}
        log.info("SUMMARY %-45s statuses=%s scores=%s", slug, statuses, scores)

    with fs.open(f"{root}/livecheck/crhf_batch1_livecheck.json", "wb") as f:
        f.write(json.dumps(summary, indent=2, ensure_ascii=False).encode("utf-8"))
    log.info("=== CRHF_BATCH1_LIVECHECK_DONE ===")


if __name__ == "__main__":
    main()
