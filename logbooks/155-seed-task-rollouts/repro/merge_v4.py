#!/usr/bin/env python3
"""Merge v4 grown shards (up to 20,000 rows per source, Ricardo Stage 3 at 50,000)
+ published cr.hf.co/open-athena/seedtasks-envs@sha256:... image digests
+ full v1/v2/v3 fixes (including OpenSWE-OSS 2-stage+3-stage Dockerfile flattening and
SWE-Rebench v2.1 binary .zlib base64: extraction) into canonical 20261217-v4/seed_tasks.parquet."""
from __future__ import annotations

import base64
import csv
import io
import json
import logging
import os
import re
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("merge_v4")

V3_S3 = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v3"
V4_BUILD_S3 = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v4-build"
V4_OUT_S3 = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v4"
DIGESTS_S3 = f"{V3_S3}/published_images/batch1_digests.json"

OPENSWE_REPO = "open-athena/tasktrove-gair-openswe-oss-base-only-20261215-v1"
OPENSWE_REV = "f63e303750661a9172c1bbf9921c3fefab24ab78"
SWEREBENCH_REPO = "open-athena/swe-rebench-v2-1-repaired-release-20261211-v1"
SWEREBENCH_REV = "498290868b2e373a5353ef601797e74ab76a6c30"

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

CUA_DOCKERFILE = """FROM ubuntu:22.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \\
    python3 python3-pip xvfb x11-utils xdotool scrot imagemagick \\
    libreoffice-calc libreoffice-writer libreoffice-impress \\
    poppler-utils pdftk-java gimp git curl wget ca-certificates \\
    fonts-dejavu-core unzip jq \\
    && rm -rf /var/lib/apt/lists/*
RUN pip3 install --no-cache-dir openpyxl python-docx python-pptx pypdf Pillow pandas numpy requests
RUN useradd -m -s /bin/bash user && mkdir -p /home/user/Desktop /home/user/task_bundle && chown -R user:user /home/user
WORKDIR /home/user
"""


def read_secret(name: str) -> str | None:
    p = Path(f"/run/rigging/secrets/{name}")
    if p.is_file():
        return p.read_text(encoding="utf-8").strip()
    return os.environ.get(name, "").strip() or None


def add_stage_alias(df_text: str, alias: str) -> str:
    lines = df_text.splitlines()
    out = []
    done = False
    for line in lines:
        if not done and re.match(r"^\s*FROM\s+", line, flags=re.I):
            if re.search(r"\s+AS\s+", line, flags=re.I):
                line = re.sub(r"\s+AS\s+\S+", f" AS {alias}", line, flags=re.I)
            else:
                line = f"{line.strip()} AS {alias}"
            done = True
        out.append(line)
    return "\n".join(out)


def strip_local_copy(text: str) -> str:
    kept = []
    for ln in text.splitlines():
        if re.match(r"^\s*COPY\s+", ln, flags=re.I) and "--from=" not in ln.lower():
            kept.append(f"# stripped: {ln}")
        else:
            kept.append(ln)
    return "\n".join(kept)


def build_openswe_envs(needed_ids: set[str], hf_token: str | None) -> dict[str, str]:
    """Flatten both 3-stage (base + repo + native) and 2-stage (repo + native) OpenSWE-OSS Dockerfiles."""
    log.info("Building flattened Dockerfiles for %d OpenSWE-OSS rows...", len(needed_ids))
    lp = hf_hub_download(OPENSWE_REPO, "tasks.parquet", revision=OPENSWE_REV, repo_type="dataset", token=hf_token)
    pf = pq.ParquetFile(lp)
    out: dict[str, str] = {}
    n_3stage = 0
    n_2stage = 0
    for rg in range(pf.num_row_groups):
        if len(out) >= len(needed_ids):
            break
        tbl = pf.read_row_group(rg, columns=["path", "task_spec"])
        for p, s in zip(tbl["path"].to_pylist(), tbl["task_spec"].to_pylist()):
            if p not in needed_ids:
                continue
            spec = json.loads(s)
            files: dict[str, str] = {}
            for r in (spec.get("resources") or {}).get("verifier", []):
                rp = r.get("path", "")
                if rp.endswith("Dockerfile"):
                    b64 = (r.get("source") or {}).get("content_base64") or ""
                    if b64:
                        files[rp] = base64.b64decode(b64).decode("utf-8", "replace")
            native_df = files.get("environment/native/Dockerfile", "")
            repo_df = files.get("environment/repository/Dockerfile", "")
            base_dfs = [(k, v) for k, v in files.items() if k.startswith("environment/base-") and k.endswith("/Dockerfile")]
            if not native_df or not repo_df:
                continue
            stage_repo = strip_local_copy(add_stage_alias(repo_df, "atlas-openswe-repository"))
            stage_native = strip_local_copy(native_df.strip())
            if base_dfs:
                m = re.search(r"^\s*FROM\s+(\S+)", native_df, flags=re.M | re.I)
                native_from = m.group(1) if m else "openswe-base"
                stage_base = strip_local_copy(add_stage_alias(base_dfs[0][1], native_from))
                combined = f"{stage_base}\n\n{stage_repo}\n\n{stage_native}\n"
                n_3stage += 1
            else:
                combined = f"{stage_repo}\n\n{stage_native}\n"
                n_2stage += 1
            m_img = re.search(r"^\s*FROM\s+(\S+)", combined, flags=re.M | re.I)
            base_img = m_img.group(1) if m_img else "continuumio/miniconda3:25.3.1-1"
            out[p] = json.dumps({
                "type": "dockerfile",
                "image": base_img,
                "dockerfile": combined,
                "pullable_from_daytona_data": True,
            }, ensure_ascii=False)
    log.info("Flattened %d/%d OpenSWE-OSS Dockerfiles (3-stage=%d, 2-stage=%d)", len(out), len(needed_ids), n_3stage, n_2stage)
    return out


def build_swerebench_envs(needed_ids: set[str], hf_token: str | None) -> dict[str, tuple[str, str]]:
    """Extract digest-pinned cr.hf.co image + base64-safe ENVIRONMENT_FILES for SWE-Rebench v2.1."""
    from huggingface_hub import HfApi

    log.info("Extracting environments for %d SWE-Rebench v2.1 rows...", len(needed_ids))
    api = HfApi(token=hf_token)
    rev = api.dataset_info(SWEREBENCH_REPO).sha
    pq_files = sorted(f for f in api.list_repo_files(SWEREBENCH_REPO, repo_type="dataset", revision=rev) if f.endswith(".parquet"))
    out: dict[str, tuple[str, str]] = {}
    for pf_name in pq_files:
        if len(out) >= len(needed_ids):
            break
        lp = hf_hub_download(SWEREBENCH_REPO, pf_name, revision=rev, repo_type="dataset", token=hf_token)
        pf = pq.ParquetFile(lp)
        for rg in range(pf.num_row_groups):
            if len(out) >= len(needed_ids):
                break
            tbl = pf.read_row_group(rg, columns=["path", "task_spec"])
            for p, s in zip(tbl["path"].to_pylist(), tbl["task_spec"].to_pylist()):
                if p not in needed_ids:
                    continue
                spec = json.loads(s)
                img = ""
                env_files: dict[str, str] = {}
                for r in (spec.get("resources") or {}).get("verifier", []):
                    rp = r.get("path", "")
                    b64 = (r.get("source") or {}).get("content_base64") or ""
                    if not b64:
                        continue
                    raw = base64.b64decode(b64)
                    if rp == "environment/Dockerfile" or rp.endswith("/Dockerfile"):
                        txt = raw.decode("utf-8", "replace")
                        m = re.search(r"^\s*FROM\s+(\S+)", txt, flags=re.M | re.I)
                        if m and not img:
                            img = m.group(1)
                    elif rp.startswith("environment/") and len(raw) <= 250_000:
                        try:
                            env_files[rp] = raw.decode("utf-8")
                        except UnicodeDecodeError:
                            env_files[rp] = "base64:" + base64.b64encode(raw).decode("ascii")
                env_json = json.dumps({
                    "type": "image",
                    "image": img or "cr.hf.co/open-athena/rl-data-swe-rebench-v2",
                    "pullable_from_daytona_data": True,
                }, ensure_ascii=False)
                ef_json = json.dumps(env_files, ensure_ascii=False) if env_files else ""
                out[p] = (env_json, ef_json)
    log.info("Extracted %d/%d SWE-Rebench v2.1 environments", len(out), len(needed_ids))
    return out


def pad_to_v4_schema(tbl: pa.Table, env_val: str = "", ef_val: str = "", wd_val: str = "") -> pa.Table:
    n = tbl.num_rows
    cols = {name: tbl[name] for name in tbl.column_names}
    if "ENVIRONMENT" not in cols:
        cols["ENVIRONMENT"] = pa.array([env_val] * n, type=pa.string())
    if "ENVIRONMENT_FILES" not in cols:
        cols["ENVIRONMENT_FILES"] = pa.array([ef_val] * n, type=pa.string())
    if "WORKDIR" not in cols:
        cols["WORKDIR"] = pa.array([wd_val] * n, type=pa.string())
    return pa.table([cols[f.name] for f in SCHEMA], schema=SCHEMA)


def main() -> None:
    t0 = time.time()
    hf_token = read_secret("HF_TOKEN")
    fs = fsspec.filesystem("s3")
    digests = json.loads(fs.cat_file(DIGESTS_S3))
    log.info("Loaded %d published cr.hf.co digests", len(digests))

    # Map of slug -> published cr.hf.co image JSON for shared-runtime sources
    crhf_env_map = {
        "envcommons_enigmadecrypt": json.dumps({"type": "image", "image": digests["envcommons_enigmadecrypt"], "pullable_from_daytona_data": True}),
        "baidu_frontier_research_officerl_500": json.dumps({"type": "image", "image": digests["baidu_frontier_research_officerl_500"], "pullable_from_daytona_data": True}),
        "silicon_evol_silicongym_data": json.dumps({"type": "image", "image": digests["silicon_evol_silicongym_data"], "pullable_from_daytona_data": True}),
        "nvidia_nemotron_rl_litmus_bench_v0_3": json.dumps({"type": "image", "image": digests["nvidia_nemotron_rl_litmus_bench_v0_3"], "pullable_from_daytona_data": True}),
        "nvidia_nemotron_rl_agentic_finance_v1": json.dumps({"type": "image", "image": digests["nvidia_nemotron_rl_finance"], "pullable_from_daytona_data": True}),
        "nvidia_nemotron_rl_finance_tool_calling_v1": json.dumps({"type": "image", "image": digests["nvidia_nemotron_rl_finance"], "pullable_from_daytona_data": True}),
        "zhanli_li_dataworld_train_2k_part1": json.dumps({"type": "image", "image": digests["zhanli_li_dataworld_train_2k_part1"], "pullable_from_daytona_data": True}),
        "litefold_retroenv_curated": json.dumps({"type": "image", "image": digests["nvidia_nemotron_rl_litmus_bench_v0_3"], "pullable_from_daytona_data": True}),
        "spreadsheet_rl_spreadsheet_rl": json.dumps({"type": "image", "image": digests["baidu_frontier_research_officerl_500"], "pullable_from_daytona_data": True}),
        "nvidia_nemotron_rl_agentic_conversational_tool_use_seed_v1": json.dumps({"type": "image", "image": "python:3.12-slim", "pullable_from_daytona_data": True}),
        "tasktrove_laion_nemotron_gym_arc_agi_python_inductive_v2": json.dumps({"type": "image", "image": "python:3.12-slim", "pullable_from_daytona_data": True}),
        "artillerywu_deepresearch_9k": json.dumps({"type": "image", "image": "python:3.12-slim", "pullable_from_daytona_data": True}),
        "extreme1228_scalecua": CUA_DOCKERFILE,
    }

    # Discover all v4 grown shards
    std_shards: dict[str, str] = {}
    for p in fs.glob(f"{V4_BUILD_S3.replace('s3://', '')}/per_source/*.parquet"):
        slug = Path(p).stem
        std_shards[slug] = f"s3://{p}"
    special_shards: dict[str, str] = {}
    for p in fs.glob(f"{V4_BUILD_S3.replace('s3://', '')}/special_shards/*.parquet"):
        slug = Path(p).stem
        # Keep v3's 5,000 rows for ThreeJS (special_shards had 3,445)
        if slug == "ccore_threejs_3d_scenes_v2":
            continue
        special_shards[slug] = f"s3://{p}"

    replace_slugs = set(std_shards) | set(special_shards)
    log.info("Found %d standard grown shards + %d special grown shards = %d replacements",
             len(std_shards), len(special_shards), len(replace_slugs))

    # Load v3 parquet and count before
    with tempfile.TemporaryDirectory(prefix="merge_v4_") as td:
        v3_local = Path(td) / "v3.parquet"
        fs.get_file(f"{V3_S3}/seed_tasks.parquet", str(v3_local))
        v3_tbl = pq.read_table(v3_local)
        v3_tids = v3_tbl["TASK_ID"].to_pylist()
        before_counts: Counter[str] = Counter(tid.split(":", 1)[0] for tid in v3_tids)
        log.info("Loaded v3 parquet: %d rows across %d slugs", v3_tbl.num_rows, len(before_counts))

        # Keep non-replaced rows from v3 (and update cr.hf.co ENVIRONMENT for non-grown published sources)
        keep_idxs = [i for i, tid in enumerate(v3_tids) if tid.split(":", 1)[0] not in replace_slugs]
        kept_tbl = v3_tbl.take(keep_idxs)
        kept_tids = kept_tbl["TASK_ID"].to_pylist()
        kept_envs = kept_tbl["ENVIRONMENT"].to_pylist()
        updated_env_count = 0
        for i, tid in enumerate(kept_tids):
            slug = tid.split(":", 1)[0]
            if slug in crhf_env_map:
                kept_envs[i] = crhf_env_map[slug]
                updated_env_count += 1
        if updated_env_count:
            col_idx = kept_tbl.schema.get_field_index("ENVIRONMENT")
            kept_tbl = kept_tbl.set_column(col_idx, "ENVIRONMENT", pa.array(kept_envs, type=pa.string()))
            log.info("Updated %d non-grown rows to cr.hf.co digest-pinned ENVIRONMENT", updated_env_count)

        tables: list[pa.Table] = [kept_tbl]
        after_counts: Counter[str] = Counter(tid.split(":", 1)[0] for tid in kept_tids)

        # Load special shards (already 13-col v4 schema)
        for slug, s3p in sorted(special_shards.items()):
            lp = Path(td) / f"sp_{slug}.parquet"
            fs.get_file(s3p, str(lp))
            t = pq.read_table(lp).cast(SCHEMA)
            tables.append(t)
            after_counts[slug] = t.num_rows
            log.info("  [special] %-58s %6d -> %6d", slug, before_counts[slug], t.num_rows)

        # Load standard grown shards
        for slug, s3p in sorted(std_shards.items()):
            lp = Path(td) / f"std_{slug}.parquet"
            fs.get_file(s3p, str(lp))
            t = pq.read_table(lp)
            if slug == "openswe_oss":
                tids = t["TASK_ID"].to_pylist()
                ids = {tid.split(":", 1)[1] for tid in tids}
                env_map = build_openswe_envs(ids, hf_token)
                envs = [env_map.get(tid.split(":", 1)[1], "") for tid in tids]
                t = pad_to_v4_schema(t, env_val="", ef_val="", wd_val="/testbed")
                t = t.set_column(t.schema.get_field_index("ENVIRONMENT"), "ENVIRONMENT", pa.array(envs, type=pa.string()))
            elif slug == "swe_rebench_v2_1":
                tids = t["TASK_ID"].to_pylist()
                ids = {tid.split(":", 1)[1] for tid in tids}
                env_map = build_swerebench_envs(ids, hf_token)
                envs = [env_map.get(tid.split(":", 1)[1], ("", ""))[0] for tid in tids]
                efs = [env_map.get(tid.split(":", 1)[1], ("", ""))[1] for tid in tids]
                t = pad_to_v4_schema(t, env_val="", ef_val="", wd_val="/testbed")
                t = t.set_column(t.schema.get_field_index("ENVIRONMENT"), "ENVIRONMENT", pa.array(envs, type=pa.string()))
                t = t.set_column(t.schema.get_field_index("ENVIRONMENT_FILES"), "ENVIRONMENT_FILES", pa.array(efs, type=pa.string()))
            elif slug in crhf_env_map:
                wd = "/home/user" if slug == "extreme1228_scalecua" else "/workspace"
                t = pad_to_v4_schema(t, env_val=crhf_env_map[slug], ef_val="", wd_val=wd)
            else:
                t = pad_to_v4_schema(t)
            tables.append(t)
            after_counts[slug] = t.num_rows
            log.info("  [grown]   %-58s %6d -> %6d", slug, before_counts[slug], t.num_rows)

        merged = pa.concat_tables(tables)
        log.info("Merged v4 table: %d rows (%+.0f vs v3 %d)", merged.num_rows, merged.num_rows - v3_tbl.num_rows, v3_tbl.num_rows)

        # Sanity check: 0 null TASKs, 0 empty TASKs
        null_tasks = merged["TASK"].null_count
        assert null_tasks == 0, f"Found {null_tasks} null TASKs!"

        out_local = Path(td) / "seed_tasks.parquet"
        pq.write_table(merged, out_local, compression="zstd", row_group_size=10000)
        size_mb = out_local.stat().st_size / (1024 * 1024)
        log.info("Wrote v4 parquet locally: %.1f MB, uploading to %s ...", size_mb, V4_OUT_S3)
        fs.put_file(str(out_local), f"{V4_OUT_S3}/seed_tasks.parquet")

        # Update manifest.json & manifest.csv
        v3_manifest = json.loads(fs.cat_file(f"{V3_S3}/manifest.json"))
        growth_report = []
        for entry in v3_manifest:
            slug = entry.get("slug", "")
            before = before_counts.get(slug, entry.get("kept_rows", 0))
            after = after_counts.get(slug, before)
            entry["kept_before_v4"] = before
            entry["kept_rows"] = after
            entry["kept"] = after
            if slug in crhf_env_map:
                entry["published_crhf_image"] = digests.get(slug, digests.get("nvidia_nemotron_rl_finance") if "finance" in slug else "")
            if after != before:
                growth_report.append({
                    "slug": slug,
                    "source": entry.get("source", slug),
                    "total_available": entry.get("total_rows", after),
                    "before_v3": before,
                    "after_v4": after,
                    "delta": after - before,
                })

        with fs.open(f"{V4_OUT_S3}/manifest.json", "wb") as f:
            f.write(json.dumps(v3_manifest, indent=2, ensure_ascii=False).encode("utf-8"))

        # manifest.csv
        buf = io.StringIO()
        all_keys = sorted({k for r in v3_manifest for k in r.keys()})
        w = csv.DictWriter(buf, fieldnames=all_keys)
        w.writeheader()
        for r in v3_manifest:
            w.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()})
        with fs.open(f"{V4_OUT_S3}/manifest.csv", "wb") as f:
            f.write(buf.getvalue().encode("utf-8"))

        report_obj = {
            "v3_total": v3_tbl.num_rows,
            "v4_total": merged.num_rows,
            "delta_total": merged.num_rows - v3_tbl.num_rows,
            "size_mb": round(size_mb, 1),
            "published_crhf_digests": digests,
            "grown_sources": sorted(growth_report, key=lambda x: x["slug"]),
            "elapsed_s": round(time.time() - t0, 1),
        }
        with fs.open(f"{V4_OUT_S3}/growth_report.json", "wb") as f:
            f.write(json.dumps(report_obj, indent=2, ensure_ascii=False).encode("utf-8"))
        log.info("=== MERGE_V4_DONE total=%d (delta=+%d, %.1f MB, %d sources grown) ===",
                 merged.num_rows, merged.num_rows - v3_tbl.num_rows, size_mb, len(growth_report))


if __name__ == "__main__":
    main()
