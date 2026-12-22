#!/usr/bin/env python3
"""Run 3 live checks per grown agentic source (excluding the 6 already live-checked
in livecheck-crhf-local-v3) against 20261217-v4/seed_tasks.parquet on Daytona DATA
with pi/opencode + GLM-5.3-Flash + grading."""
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
log = logging.getLogger("livecheck_v4_agentic")

SEED = 20261217
V4_S3 = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v4"

# The 11 grown agentic sources not covered by livecheck-crhf-local-v3
AGENTIC_GROWN_SLUGS = [
    "artillerywu_deepresearch_9k",
    "extreme1228_scalecua",
    "facet_terminal_facet_terminal_facet_terminal_tasks_6k",
    "litefold_retroenv_curated",
    "nvidia_nemotron_rl_agentic_conversational_tool_use_seed_v1",
    "nvidia_nemotron_rl_agentic_finance_v1",
    "openswe_oss",
    "spreadsheet_rl_spreadsheet_rl",
    "swe_rebench_v2_1",
    "tasktrove_laion_nemotron_gym_arc_agi_python_inductive_v2",
    "xlangai_cua_gym",
]


def pick_base_image(slug: str, env_str: str) -> str:
    if slug == "swe_rebench_v2_1":
        try:
            img = json.loads(env_str).get("image", "")
            if img:
                return img
        except Exception:
            pass
    if slug == "openswe_oss":
        return "continuumio/miniconda3:25.3.1-1"
    if slug in ("facet_terminal_facet_terminal_facet_terminal_tasks_6k", "xlangai_cua_gym", "extreme1228_scalecua"):
        return "ubuntu:22.04"
    return "python:3.12-slim"


def check_one(
    slug: str,
    row: dict[str, Any],
    daytona: Daytona,
    together_key: str,
    oc_bin: Path,
    pi_tar: Path,
) -> dict[str, Any]:
    img = pick_base_image(slug, row.get("ENVIRONMENT", ""))
    tr: dict[str, Any] = {
        "slug": slug,
        "task_id": row["TASK_ID"],
        "harness": row["HARNESS"] or "pi",
        "image": img,
        "status": "unknown",
        "score": None,
        "cause": "",
    }
    sb = None
    try:
        params = CreateSandboxFromImageParams(
            image=img,
            resources=Resources(cpu=2, memory=4),
            auto_stop_interval=15,
        )
        sb = daytona.create(params, timeout=180)
        wd = row.get("WORKDIR") or "/workspace"
        sb.process.exec(f"mkdir -p '{wd}'", timeout=15)

        h_res = run_harness_in_sandbox(
            sb,
            tr["harness"],
            row["TASK"],
            wd,
            together_key,
            oc_bin,
            pi_tar,
            harness_timeout=300,
        )
        tr["elapsed_s"] = h_res.get("elapsed_s")
        if h_res["exit_code"] != 0 or not h_res["stdout"].strip():
            tr["status"] = "harness error"
            tr["cause"] = f"{tr['harness']} rc={h_res['exit_code']}: {h_res['stdout'][-200:]}"
            return tr

        g = grade_with_llm(together_key, row["TASK"], row["GRADER"], h_res["stdout"], h_res["workspace_summary"])
        tr["score"] = g.get("score")
        tr["status"] = "ran OK" if g.get("task_has_full_context", True) else "task missing context"
        tr["cause"] = g.get("reason", "")[:200]
    except Exception as e:
        tr["status"] = "environment failed to build"
        tr["cause"] = f"{type(e).__name__}: {str(e)[:250]}"
        tr["traceback"] = traceback.format_exc()[-300:]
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

    fs = fsspec.filesystem("s3")
    with tempfile.TemporaryDirectory() as td:
        lp = Path(td) / "seed_tasks.parquet"
        fs.get_file(f"{V4_S3}/seed_tasks.parquet", str(lp))
        tbl = pq.read_table(lp, columns=["TASK", "SOURCE", "HARNESS", "GRADER", "TASK_ID", "ENVIRONMENT", "WORKDIR"])

    tids = tbl["TASK_ID"].to_pylist()
    want = set(AGENTIC_GROWN_SLUGS)
    slug_to_idxs: dict[str, list[int]] = {}
    for i, tid in enumerate(tids):
        slug = tid.split(":", 1)[0]
        if slug in want:
            slug_to_idxs.setdefault(slug, []).append(i)

    jobs = []
    for slug in AGENTIC_GROWN_SLUGS:
        idxs = slug_to_idxs.get(slug, [])
        if not idxs:
            continue
        rng = random.Random(int.from_bytes(hashlib.sha256(f"{SEED}:v4_ag_lc:{slug}".encode()).digest()[:8], "big"))
        picked = sorted(rng.sample(idxs, min(3, len(idxs))))
        for i in picked:
            jobs.append((slug, {c: tbl[c][i].as_py() for c in tbl.column_names}))

    log.info("Running %d grown agentic live checks across %d sources...", len(jobs), len(slug_to_idxs))
    by_slug: dict[str, list[dict[str, Any]]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(check_one, slug, r, daytona, together_key, oc_bin, pi_tar) for slug, r in jobs]
        for fut in concurrent.futures.as_completed(futs):
            tr = fut.result()
            by_slug.setdefault(tr["slug"], []).append(tr)
            log.info("[%s %s] status=%s score=%s cause=%s", tr["slug"], tr["task_id"], tr["status"], tr["score"], tr["cause"][:100])

    summary = {}
    for slug, traces in sorted(by_slug.items()):
        statuses = [t["status"] for t in traces]
        scores = [t["score"] for t in traces if t["score"] is not None]
        summary[slug] = {"statuses": statuses, "scores": scores, "traces": traces}
        log.info("AGENTIC_V4 %-58s statuses=%s scores=%s", slug, statuses, scores)

    with fs.open(f"{V4_S3}/livecheck/grown_agentic.json", "wb") as f:
        f.write(json.dumps(summary, indent=2, ensure_ascii=False).encode("utf-8"))
    log.info("=== GROWN_AGENTIC_LIVECHECK_DONE %d sources ===", len(summary))


if __name__ == "__main__":
    main()
