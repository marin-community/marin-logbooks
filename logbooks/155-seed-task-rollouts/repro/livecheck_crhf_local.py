#!/usr/bin/env python3
"""Live-check 3 seeded tasks per source pulling our 6 newly published digest-pinned
cr.hf.co/open-athena/seedtasks-envs@sha256:... images anonymously via skopeo + umoci + bwrap
in-region on cw-rno2a, running opencode against GLM-5.3-Flash and grading every answer."""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import logging
import os
import random
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import fsspec
import pyarrow.parquet as pq

from livecheck_agentic import (
    TOGETHER_BASE_URL,
    TOGETHER_MODEL,
    grade_with_llm,
    prepare_harness_bundles,
    read_secret,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("livecheck_crhf_local")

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


def unpack_image_anon(image_ref: str, cache_dir: Path) -> Path:
    key = hashlib.sha256(image_ref.encode()).hexdigest()[:16]
    bundle = cache_dir / key / "bundle"
    rootfs = bundle / "rootfs"
    if rootfs.is_dir():
        return rootfs
    oci_dir = cache_dir / key / "oci"
    oci_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "skopeo", "--insecure-policy", "copy",
            "--override-os", "linux", "--override-arch", "amd64",
            f"docker://{image_ref}",
            f"oci:{oci_dir}:img",
        ],
        check=True, capture_output=True, text=True, timeout=300,
    )
    subprocess.run(["umoci", "unpack", "--image", f"{oci_dir}:img", str(bundle)], check=True, capture_output=True, text=True, timeout=300)
    if Path("/etc/resolv.conf").exists():
        resolv = rootfs / "etc" / "resolv.conf"
        resolv.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2("/etc/resolv.conf", resolv)
    (rootfs / "workspace").mkdir(parents=True, exist_ok=True)
    (rootfs / "root" / ".config" / "opencode").mkdir(parents=True, exist_ok=True)
    oc_stub = rootfs / "usr" / "local" / "bin" / "opencode"
    oc_stub.parent.mkdir(parents=True, exist_ok=True)
    if not oc_stub.exists():
        oc_stub.touch()
    log.info("Unpacked %s anonymously -> %s", image_ref, rootfs)
    return rootfs


def run_one_local(
    slug: str,
    image_ref: str,
    rootfs: Path,
    row: dict[str, Any],
    together_key: str,
    oc_bin: Path,
) -> dict[str, Any]:
    t0 = time.time()
    tr: dict[str, Any] = {
        "slug": slug,
        "task_id": row["TASK_ID"],
        "image": image_ref,
        "backend": "local_bwrap_anon_skopeo",
        "status": "unknown",
        "score": None,
        "cause": "",
    }
    work = Path(tempfile.mkdtemp(prefix=f"lc_{slug[:12]}_"))
    try:
        ws = work / "workspace"
        ws.mkdir(parents=True, exist_ok=True)
        # Copy OfficeRL baked seed files if present
        if slug == "baidu_frontier_research_officerl_500":
            inst = row["TASK_ID"].split(":", 1)[1]
            seed_dir = rootfs / "opt" / "officerl" / "seeds" / inst
            if seed_dir.is_dir():
                for fp in seed_dir.iterdir():
                    if fp.is_file():
                        shutil.copy2(fp, ws / fp.name)
        elif slug == "envcommons_enigmadecrypt":
            src_repo = rootfs / "workspace" / "EnigmaDecrypt"
            if src_repo.is_dir():
                shutil.copytree(src_repo, ws / "EnigmaDecrypt", dirs_exist_ok=True)

        # OpenCode config
        oc_cfg_dir = work / "oc_cfg"
        oc_cfg_dir.mkdir(parents=True, exist_ok=True)
        (oc_cfg_dir / "opencode.json").write_text(json.dumps({
            "$schema": "https://opencode.ai/config.json",
            "provider": {
                "together": {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "Together",
                    "options": {"baseURL": TOGETHER_BASE_URL, "apiKey": together_key},
                    "models": {TOGETHER_MODEL: {"name": TOGETHER_MODEL}},
                }
            },
            "model": f"together/{TOGETHER_MODEL}",
        }))
        prompt_file = work / "prompt.txt"
        prompt_file.write_text(row["TASK"][:16000], encoding="utf-8")

        cmd = [
            "bwrap",
            "--ro-bind", str(rootfs), "/",
            "--tmpfs", "/root",
            "--bind", str(ws), "/workspace",
            "--ro-bind", str(oc_bin), "/usr/local/bin/opencode",
            "--bind", str(oc_cfg_dir), "/root/.config/opencode",
            "--proc", "/proc",
            "--dev", "/dev",
            "--tmpfs", "/tmp",
            "--ro-bind", str(prompt_file), "/tmp/prompt.txt",
            "--share-net",
            "--chdir", "/workspace",
            "--setenv", "HOME", "/root",
            "--setenv", "PATH", "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "--setenv", "OPENAI_API_KEY", together_key,
            "/bin/sh", "-c", "opencode run \"$(cat /tmp/prompt.txt)\"",
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
        tr["elapsed_s"] = round(time.time() - t0, 1)
        out = (r.stdout or "").strip()
        if r.returncode != 0 or not out:
            tr["status"] = "harness error"
            tr["cause"] = f"rc={r.returncode} out={out[-150:]} err={(r.stderr or '')[-200:]}"
            return tr

        ws_files = [str(p.relative_to(ws)) for p in ws.rglob("*") if p.is_file()][:30]
        g = grade_with_llm(together_key, row["TASK"], row["GRADER"], out, f"Workspace files: {ws_files}")
        tr["score"] = g.get("score")
        tr["status"] = "ran OK" if g.get("task_has_full_context", True) else "task missing context"
        tr["cause"] = g.get("reason", "")[:200]
    except Exception as e:
        tr["status"] = "runtime error"
        tr["cause"] = f"{type(e).__name__}: {str(e)[:250]}"
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return tr


def main() -> None:
    together_key = read_secret("TOGETHER_API_KEY")
    oc_bin, _ = prepare_harness_bundles(Path("/tmp/harness_cache"))
    fs = fsspec.filesystem("s3")
    digests = json.loads(fs.cat_file(DIGESTS_S3))

    with tempfile.TemporaryDirectory() as td:
        lp = Path(td) / "seed_tasks.parquet"
        fs.get_file(f"{V3_S3}/seed_tasks.parquet", str(lp))
        tbl = pq.read_table(lp, columns=["TASK", "SOURCE", "GRADER", "TASK_ID"])

    tids = tbl["TASK_ID"].to_pylist()
    cache = Path("/tmp/crhf_img_cache")
    rootfs_map: dict[str, Path] = {}
    for slug, dkey in TARGETS:
        img = digests[dkey]
        if img not in rootfs_map:
            rootfs_map[img] = unpack_image_anon(img, cache)

    jobs = []
    for slug, dkey in TARGETS:
        img = digests[dkey]
        idxs = [i for i, tid in enumerate(tids) if tid.startswith(f"{slug}:")]
        rng = random.Random(int.from_bytes(hashlib.sha256(f"{SEED}:crhf:{slug}".encode()).digest()[:8], "big"))
        picked = sorted(rng.sample(idxs, min(3, len(idxs))))
        for r in tbl.take(picked).to_pylist():
            jobs.append((slug, img, rootfs_map[img], r))

    log.info("Running %d local bwrap live checks across %d published cr.hf.co images...", len(jobs), len(TARGETS))
    by_slug: dict[str, list[dict[str, Any]]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(run_one_local, slug, img, rf, r, together_key, oc_bin) for slug, img, rf, r in jobs]
        for fut in concurrent.futures.as_completed(futs):
            tr = fut.result()
            by_slug.setdefault(tr["slug"], []).append(tr)
            log.info("[%s %s] status=%s score=%s cause=%s", tr["slug"], tr["task_id"], tr["status"], tr["score"], tr["cause"][:100])

    summary = {}
    for slug, traces in sorted(by_slug.items()):
        statuses = [t["status"] for t in traces]
        scores = [t["score"] for t in traces if t["score"] is not None]
        summary[slug] = {"image": traces[0]["image"], "statuses": statuses, "scores": scores, "traces": traces}
        log.info("LOCAL_CRHF %-45s statuses=%s scores=%s", slug, statuses, scores)

    with fs.open(f"{V3_S3}/livecheck/crhf_batch1_local_livecheck.json", "wb") as f:
        f.write(json.dumps(summary, indent=2, ensure_ascii=False).encode("utf-8"))
    log.info("=== CRHF_LOCAL_LIVECHECK_DONE ===")


if __name__ == "__main__":
    main()
