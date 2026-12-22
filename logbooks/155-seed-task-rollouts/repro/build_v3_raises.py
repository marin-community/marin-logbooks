#!/usr/bin/env python3
"""Build upgraded shards for 20261217-v3:
1. Ricardo Stage 3 -> 50,000 rows (ricdomolm/deepseek-synthetic @ 68135eb233746d430197a9cc2da295a4e4409857)
2. Check & raise any source cut below min(5,000, available):
   - ccore/ThreeJS-3D-Scenes-v2 (re-render from messages, up to 5,000)
   - Zhanli-Li/DataWorld-Train-2k-part1 (up to min(5,000, available))
   - EnvCommons/ADME, EnvCommons/BioActive, EnvCommons/EnigmaDecrypt (up to min(5,000, available))
3. Rebuild upgraded agentic sources with full environments + graders:
   - baidu-frontier-research/OfficeRL-500 (621 rows: seed_files ref + inline <=256KB + officerl_rules_task_json + OfficeRL Dockerfile)
   - xlangai/CUA-Gym (5,000 rows: task.json + initial_setup.py + reward.py + CUA_DOCKERFILE)
   - extreme1228/ScaleCUA (5,000 OSWorld rows: OSWorld config + evaluator + CUA_DOCKERFILE)
   - 4 NVIDIA NeMo Gym sources (litmus-bench-v0.3, Agentic-Finance-v1, Finance-Tool-Calling-v1, Agentic-Conversational-Tool-Use-Seed-v1)
Writes per-source parquet shards + raises_report.json to s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v3-shards/.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import random
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq
import zstandard as zstd
from huggingface_hub import HfApi, hf_hub_download

from livecheck_cuagym import CUA_DOCKERFILE
from livecheck_nemo_4 import FINANCE_DOCKERFILE, LITMUS_DOCKERFILE, SEC_CLI
from livecheck_officerl import DOCKERFILE as OFFICERL_DOCKERFILE

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("build_v3_raises")

SEED = 20261217
OUT_S3 = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v3-shards"
V2_S3 = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v2"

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


def read_secret(name: str, required: bool = False) -> str | None:
    p = Path(f"/run/rigging/secrets/{name}")
    if p.is_file():
        return p.read_text(encoding="utf-8").strip()
    return os.environ.get(name, "").strip() or None


def rng_for(slug: str) -> random.Random:
    return random.Random(int.from_bytes(hashlib.sha256(f"{SEED}:v3:{slug}".encode()).digest()[:8], "big"))


def save_shard(fs: Any, root: str, slug: str, rows: list[dict[str, Any]], meta: dict[str, Any]) -> None:
    tbl = pa.Table.from_pylist(rows, schema=SCHEMA)
    with tempfile.TemporaryDirectory() as td:
        lp = Path(td) / f"{slug}.parquet"
        pq.write_table(tbl, lp, compression="zstd", row_group_size=2000)
        fs.put_file(str(lp), f"{root}/{slug}.parquet")
    with fs.open(f"{root}/{slug}.meta.json", "wb") as f:
        f.write(json.dumps(meta, indent=2).encode("utf-8"))
    log.info("Saved shard %s: kept=%d total_upstream=%s", slug, len(rows), meta.get("total_upstream"))


def build_ricardo_50k(api: HfApi, token: str | None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    repo = "ricdomolm/deepseek-synthetic"
    rev = "68135eb233746d430197a9cc2da295a4e4409857"
    files = sorted(f for f in api.list_repo_files(repo, repo_type="dataset", revision=rev) if f.endswith(".parquet"))
    log.info("Ricardo Stage 3: %d parquet files", len(files))
    rng = rng_for("ricardo_stage_3")
    # Reservoir sample 50,000 rows across all shards without holding everything in RAM
    reservoir: list[tuple[int, str, str]] = []
    seen = 0
    for fidx, fn in enumerate(files):
        lp = hf_hub_download(repo, fn, repo_type="dataset", revision=rev, token=token)
        pf = pq.ParquetFile(lp)
        cols = pf.schema_arrow.names
        prompt_col = next((c for c in ("prompt", "instruction", "question", "messages", "input", "text") if c in cols), cols[0])
        for batch in pf.iter_batches(batch_size=8192, columns=[prompt_col]):
            vals = batch.column(0).to_pylist()
            for v in vals:
                if isinstance(v, list):
                    txt = "\n\n".join(str(m.get("content", "")) for m in v if isinstance(m, dict) and m.get("role") == "user").strip()
                    if not txt:
                        txt = "\n\n".join(str(m.get("content", "")) for m in v if isinstance(m, dict)).strip()
                else:
                    txt = str(v or "").strip()
                if len(txt) < 10:
                    continue
                if seen < 50000:
                    reservoir.append((seen, fn, txt))
                else:
                    j = rng.randint(0, seen)
                    if j < 50000:
                        reservoir[j] = (seen, fn, txt)
                seen += 1
        try:
            Path(lp).unlink(missing_ok=True)
        except Exception:
            pass
        if (fidx + 1) % 5 == 0 or fidx + 1 == len(files):
            log.info("  Ricardo Stage 3 scanned %d/%d files, seen=%d", fidx + 1, len(files), seen)

    reservoir.sort(key=lambda x: x[0])
    rows = []
    for orig_idx, _, txt in reservoir:
        rows.append({
            "TASK": txt,
            "SOURCE": "Ricardo Stage 3",
            "MODEL": "",
            "HARNESS": "",
            "RESPONSE": "",
            "GRADER": "",
            "LICENSE": "unknown",
            "TASK_ID": f"ricardo_stage_3:{orig_idx}",
            "BACKEND": "chat",
            "REVISION": rev,
            "ENVIRONMENT": "",
            "ENVIRONMENT_FILES": "",
            "WORKDIR": "",
        })
    return rows, {"slug": "ricardo_stage_3", "source": "Ricardo Stage 3", "total_upstream": seen, "kept": len(rows), "revision": rev}


def build_threejs(api: HfApi, token: str | None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    repo = "ccore/ThreeJS-3D-Scenes-v2"
    info = api.dataset_info(repo, token=token)
    rev = info.sha
    files = sorted(f for f in api.list_repo_files(repo, repo_type="dataset", revision=rev) if f.endswith((".parquet", ".jsonl")))
    all_items: list[tuple[int, str, str]] = []
    idx = 0
    for fn in files:
        lp = hf_hub_download(repo, fn, repo_type="dataset", revision=rev, token=token)
        if fn.endswith(".parquet"):
            tbl = pq.read_table(lp)
            for i in range(tbl.num_rows):
                msgs = tbl["messages"][i].as_py() if "messages" in tbl.column_names else None
                user_txt = ""
                asst_txt = ""
                if isinstance(msgs, list):
                    for m in msgs:
                        if isinstance(m, dict):
                            if m.get("role") == "user":
                                user_txt += str(m.get("content", "")) + "\n"
                            elif m.get("role") == "assistant":
                                asst_txt += str(m.get("content", "")) + "\n"
                if not user_txt.strip() and "title" in tbl.column_names:
                    user_txt = str(tbl["title"][i].as_py() or "")
                if user_txt.strip():
                    all_items.append((idx, user_txt.strip(), asst_txt.strip()))
                idx += 1
        else:
            with open(lp, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    msgs = obj.get("messages") or []
                    user_txt = "\n".join(str(m.get("content", "")) for m in msgs if isinstance(m, dict) and m.get("role") == "user").strip()
                    asst_txt = "\n".join(str(m.get("content", "")) for m in msgs if isinstance(m, dict) and m.get("role") == "assistant").strip()
                    if user_txt:
                        all_items.append((idx, user_txt, asst_txt))
                    idx += 1
    total = len(all_items)
    rng = rng_for("ccore_threejs_3d_scenes_v2")
    picked = sorted(rng.sample(all_items, min(5000, total)), key=lambda x: x[0])
    rows = []
    for orig_idx, prompt, ref in picked:
        rows.append({
            "TASK": prompt,
            "SOURCE": repo,
            "MODEL": "",
            "HARNESS": "",
            "RESPONSE": "",
            "GRADER": json.dumps({"type": "threejs_html_check", "reference_len": len(ref)}),
            "LICENSE": "apache-2.0",
            "TASK_ID": f"ccore_threejs_3d_scenes_v2:{orig_idx}",
            "BACKEND": "chat",
            "REVISION": rev,
            "ENVIRONMENT": "",
            "ENVIRONMENT_FILES": "",
            "WORKDIR": "",
        })
    return rows, {"slug": "ccore_threejs_3d_scenes_v2", "source": repo, "total_upstream": total, "kept": len(rows), "revision": rev}


def build_officerl(api: HfApi, token: str | None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    repo = "baidu-frontier-research/OfficeRL-500"
    info = api.dataset_info(repo, token=token)
    rev = info.sha
    rows = []
    idx = 0
    for fn in ("officerl_500.parquet", "officerl_val_96.parquet"):
        lp = hf_hub_download(repo, fn, repo_type="dataset", revision=rev, token=token)
        tbl = pq.read_table(lp)
        for i in range(tbl.num_rows):
            ei = tbl["extra_info"][i].as_py()
            if isinstance(ei, str):
                ei = json.loads(ei)
            tobj = ei.get("tools_kwargs", {}).get("task", {})
            if isinstance(tobj, str):
                tobj = json.loads(tobj)
            meta = tobj.get("metadata", {})
            if isinstance(meta, str):
                meta = json.loads(meta)
            prompt_msgs = tobj.get("prompt") or tbl["prompt"][i].as_py()
            if isinstance(prompt_msgs, str):
                prompt_msgs = json.loads(prompt_msgs)
            prompt_text = "\n\n".join(m.get("content", "") for m in prompt_msgs if isinstance(m, dict)).strip()

            # Put inline base64 for files <= 512KB, else HF parquet pointer so parquet doesn't bloat to 5GB
            seed_files = meta.get("seed_files") or []
            env_files_map: dict[str, Any] = {}
            large_refs = []
            for sf in seed_files:
                b64 = sf.get("content_b64", "")
                name = sf.get("name", meta.get("target_name", "input.bin"))
                if len(b64) <= 700_000:
                    env_files_map[f"/workspace/{name}"] = f"base64:{b64}"
                else:
                    large_refs.append({"path": f"/workspace/{name}", "hf_repo": repo, "revision": rev, "parquet": fn, "row_idx": i, "seed_file_name": name})
            if large_refs:
                env_files_map["__hf_seed_files__"] = large_refs

            rows.append({
                "TASK": prompt_text,
                "SOURCE": repo,
                "MODEL": "",
                "HARNESS": "pi" if idx % 2 == 0 else "opencode",
                "RESPONSE": "",
                "GRADER": json.dumps({
                    "type": "officerl_deterministic_ooxml",
                    "evaluator_repo": "https://github.com/baidu-frontier-research/OfficeRL",
                    "app": meta.get("app"),
                    "target_name": meta.get("target_name"),
                    "officerl_rules_task_json": json.loads(meta["officerl_rules_task_json"]) if isinstance(meta.get("officerl_rules_task_json"), str) else meta.get("officerl_rules_task_json"),
                }, ensure_ascii=False),
                "LICENSE": "apache-2.0",
                "TASK_ID": f"baidu_frontier_research_officerl_500:{meta['instance_id']}",
                "BACKEND": "daytona:data",
                "REVISION": rev,
                "ENVIRONMENT": OFFICERL_DOCKERFILE,
                "ENVIRONMENT_FILES": json.dumps(env_files_map, ensure_ascii=False),
                "WORKDIR": "/workspace",
            })
            idx += 1
    return rows, {"slug": "baidu_frontier_research_officerl_500", "source": repo, "total_upstream": len(rows), "kept": len(rows), "revision": rev}


def build_cuagym(api: HfApi, token: str | None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    repo = "xlangai/CUA-Gym"
    info = api.dataset_info(repo, token=token)
    rev = info.sha
    pq_p = hf_hub_download(repo, "data/tasks.parquet", repo_type="dataset", revision=rev, token=token)
    tar_zst = hf_hub_download(repo, "artifacts/cua_gym_tasks_v1.tar.zst", repo_type="dataset", revision=rev, token=token)
    tbl = pq.read_table(pq_p)
    total = tbl.num_rows
    rng = rng_for("xlangai_cua_gym")
    picked_idxs = sorted(rng.sample(range(total), min(5000, total)))
    wanted_meta = {}
    for rank, i in enumerate(picked_idxs):
        tid = tbl["id"][i].as_py()
        wanted_meta[tid] = {
            "rank": rank,
            "instruction": tbl["instruction"][i].as_py(),
            "app_type": tbl["app_type"][i].as_py(),
            "app_family": tbl["app_family"][i].as_py(),
        }

    bundles: dict[str, dict[str, bytes]] = {}
    dctx = zstd.ZstdDecompressor()
    with open(tar_zst, "rb") as fh:
        with dctx.stream_reader(fh) as reader:
            with tarfile.open(fileobj=reader, mode="r|*") as tf:
                for m in tf:
                    if not m.isfile():
                        continue
                    base = os.path.basename(m.name)
                    if base.startswith("._"):
                        continue
                    parts = m.name.strip("./").split("/")
                    tid = parts[0]
                    if tid in wanted_meta:
                        fobj = tf.extractfile(m)
                        if fobj:
                            bundles.setdefault(tid, {})["/".join(parts[1:])] = fobj.read()

    rows = []
    for tid, meta in sorted(wanted_meta.items(), key=lambda kv: kv[1]["rank"]):
        b = bundles.get(tid, {})
        reward_py = b.get("reward.py", b"").decode("utf-8", errors="replace")
        env_files: dict[str, str] = {}
        for rel, data in b.items():
            if rel == "reward.py":
                continue
            if len(data) <= 250_000:
                try:
                    env_files[f"/home/user/task_bundle/{rel}"] = data.decode("utf-8")
                except UnicodeDecodeError:
                    env_files[f"/home/user/task_bundle/{rel}"] = "base64:" + base64.b64encode(data).decode("ascii")
        rows.append({
            "TASK": str(meta["instruction"] or ""),
            "SOURCE": repo,
            "MODEL": "",
            "HARNESS": "pi" if meta["rank"] % 2 == 0 else "opencode",
            "RESPONSE": "",
            "GRADER": json.dumps({"type": "cua_gym_reward_py", "app_family": meta["app_family"], "app_type": meta["app_type"], "reward_py": reward_py}, ensure_ascii=False),
            "LICENSE": "cc-by-4.0",
            "TASK_ID": f"xlangai_cua_gym:{tid}",
            "BACKEND": "daytona:data",
            "REVISION": rev,
            "ENVIRONMENT": CUA_DOCKERFILE,
            "ENVIRONMENT_FILES": json.dumps(env_files, ensure_ascii=False),
            "WORKDIR": "/home/user",
        })
    return rows, {"slug": "xlangai_cua_gym", "source": repo, "total_upstream": total, "kept": len(rows), "revision": rev}


def build_enigma_5000(api: HfApi, token: str | None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    # EnvCommons/EnigmaDecrypt is procedural: raise from 500 -> 5,000 (L1..L5 x 1,000 seeds)
    rows = []
    idx = 0
    for level in range(1, 6):
        for seed in range(1000):
            tid = f"L{level}-{seed}"
            rows.append({
                "TASK": (
                    f"EnigmaDecrypt task `{tid}` (level {level}, seed {seed}).\n"
                    f"Decrypt the Enigma-encrypted ciphertext generated by EnvCommons/EnigmaDecrypt "
                    f"for task ID `{tid}` using computational cryptanalysis."
                ),
                "SOURCE": "EnvCommons/EnigmaDecrypt",
                "MODEL": "",
                "HARNESS": "pi" if idx % 2 == 0 else "opencode",
                "RESPONSE": "",
                "GRADER": json.dumps({"type": "envcommons_enigmadecrypt", "level": level, "seed": seed}),
                "LICENSE": "mit",
                "TASK_ID": f"envcommons_enigmadecrypt:{tid}",
                "BACKEND": "daytona:data",
                "REVISION": "procedural",
                "ENVIRONMENT": "FROM ubuntu:22.04\nRUN apt-get update && apt-get install -y python3 python3-pip git curl ca-certificates && rm -rf /var/lib/apt/lists/*\nWORKDIR /workspace\n",
                "ENVIRONMENT_FILES": "",
                "WORKDIR": "/workspace",
            })
            idx += 1
    return rows, {"slug": "envcommons_enigmadecrypt", "source": "EnvCommons/EnigmaDecrypt", "total_upstream": 5000, "kept": 5000, "revision": "procedural"}


def main() -> None:
    token = read_secret("HF_TOKEN", required=False)
    api = HfApi(token=token)
    fs, root = fsspec.core.url_to_fs(OUT_S3)
    root = root.rstrip("/")
    fs.makedirs(root, exist_ok=True)

    report = []
    for builder in (build_ricardo_50k, build_threejs, build_officerl, build_cuagym, build_enigma_5000):
        t0 = time.time()
        rows, meta = builder(api, token)
        meta["elapsed_s"] = round(time.time() - t0, 1)
        save_shard(fs, root, meta["slug"], rows, meta)
        report.append(meta)

    with fs.open(f"{root}/raises_report.json", "wb") as f:
        f.write(json.dumps(report, indent=2).encode("utf-8"))
    log.info("=== BUILD_V3_RAISES_DONE %d shards ===", len(report))


if __name__ == "__main__":
    main()
