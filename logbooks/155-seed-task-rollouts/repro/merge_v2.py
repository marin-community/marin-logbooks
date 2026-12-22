#!/usr/bin/env python3
"""Merge 14 v2 containerized agentic sources + 53 v1 sources into 20261217-v2 in s3://marin-rno2a."""
from __future__ import annotations

import csv
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq

from build_seed_tasks import MASTER_SEED
from build_v2_envs import SCHEMA_V2

V2_REBUILT_SLUGS = {
    "openswe_oss",
    "swe_rebench_v2_1",
    "calibforge",
    "math_tir",
    "cli_gym",
    "facet_terminal_facet_terminal_facet_terminal_tasks_6k",
    "tasktrove_laion_toolscale_v4",
    "tasktrove_laion_nemotron_gym_arc_agi_python_inductive_v2",
    "programgym_programgym_1648",
    "zhanli_li_dataworld_train_2k_part1",
    "ai_and_termgrade_environments",
    "harness_hub_ultracyber",
    "harness_hub_automation_adapter_envs",
    "envcommons_enigmadecrypt",
}

MISSING_ENV_NOTES: dict[str, tuple[str, str]] = {
    "alibaba_nlp_open_deepresearch": ("Upstream ships prompts/QA only; no Dockerfile or container image.", ""),
    "artillerywu_deepresearch_9k": ("Upstream ships prompts/QA only; no Dockerfile or container image.", ""),
    "baidu_frontier_research_officerl_500": ("Upstream parquet ships task prompts only; no Dockerfile or office container image.", ""),
    "birdsql_six_gym_pg_1_5": ("Upstream ships SQL dumps + init_databases.sh in repo but no Dockerfile/pinned container image.", "hf://datasets/birdsql/six-gym-pg-1.5@99f31e959bfbfdf90d57ad3c197b887cb3a48e73/databases/"),
    "birdsql_six_gym_sqlite": ("Upstream ships SQLite DB files in repo but no Dockerfile/pinned container image.", "hf://datasets/birdsql/six-gym-sqlite@d603cc8af5294bb75415b8137d362080dab01bfd/database/"),
    "extreme1228_scalecua": ("Upstream ships OSWorld/ScienceBoard JSON task specs only; requires desktop VM/OSWorld image not included in dataset.", ""),
    "fineenvs_geoguesser_tasks": ("Upstream ships JSONL panorama tasks only; requires Mapillary/geoguesser environment & API key, no Dockerfile/image.", ""),
    "litefold_retroenv_curated": ("Upstream ships retrosynthesis JSON/stock files but no Dockerfile or container image.", "hf://datasets/LiteFold/RetroEnv-Curated@59e54ce336297dca637e0d69b6b71eddd1c6c820/"),
    "nvidia_nemotron_rl_agentic_conversational_tool_use_seed_v1": ("Upstream ships Responses-API JSONL only; requires NeMo Gym mock tool server, no Dockerfile/image.", ""),
    "nvidia_nemotron_rl_agentic_finance_v1": ("Upstream ships Responses-API JSONL only; requires NeMo Gym SEC-filing server, no Dockerfile/image.", ""),
    "nvidia_nemotron_rl_finance_tool_calling_v1": ("Upstream ships JSONL only; requires NeMo Gym finance tool server, no Dockerfile/image.", ""),
    "nvidia_nemotron_rl_litmus_bench_v0_3": ("Upstream ships JSONL only; requires NeMo Gym litmus server, no Dockerfile/image.", ""),
    "nvidia_nemotron_rl_sysbench_v1": ("Upstream ships JSONL only; requires NeMo Gym SysBench server, no Dockerfile/image.", ""),
    "silicon_evol_silicongym_data": ("Upstream ships parquet prompts only; requires external EDA/Verilog container image not pinned in dataset.", ""),
    "spreadsheet_rl_spreadsheet_rl": ("Upstream ships spreadsheets.zip + parquet prompts but no Dockerfile or container image.", "hf://datasets/Spreadsheet-RL/Spreadsheet-RL@e6a1764ce3e0b34bbd5ddd08328d12ad3dc8c952/spreadsheets.zip"),
    "xlangai_cua_gym": ("Upstream ships GUI task specs only; requires OSWorld/desktop VM image not included in dataset.", ""),
}


def main() -> None:
    sources_path = Path(sys.argv[1])
    s3_v1_prefix = sys.argv[2].rstrip("/")
    s3_v2_prefix = sys.argv[3].rstrip("/")
    sources = json.loads(sources_path.read_text(encoding="utf-8"))

    fs, v1_root = fsspec.core.url_to_fs(s3_v1_prefix)
    _, v2_root = fsspec.core.url_to_fs(s3_v2_prefix)
    v1_per = f"{v1_root.rstrip('/')}/per_source"
    v2_per = f"{v2_root.rstrip('/')}/per_source"

    tables: list[pa.Table] = []
    manifest: list[dict] = []

    for src in sources:
        slug = src["slug"]
        if slug == "webuniverse_nsl_webuniverse_env":
            manifest.append({
                "slug": slug,
                "source": src["label"],
                "repo": src["repo"],
                "revision": src["revision"],
                "kept_rows": 0,
                "total_rows": 0,
                "seed": MASTER_SEED,
                "license": src["license"],
                "agentic": True,
                "fuzzed": False,
                "env_rows": 0,
                "all_rows_have_env": False,
                "env_pullable_summary": "skipped",
                "status": "skipped",
                "notes": "Skipped gated WebUniverse-Env per user authorization.",
            })
            continue

        if slug in V2_REBUILT_SLUGS:
            meta = json.loads(fs.cat_file(f"{v2_per}/{slug}.meta.json").decode("utf-8"))
            with fs.open(f"{v2_per}/{slug}.parquet", "rb") as f:
                tbl = pq.read_table(f)
            p_yes = meta.get("env_pullable_yes", 0)
            p_creds = meta.get("env_pullable_needs_creds", 0)
            p_no = meta.get("env_pullable_no", 0)
            if meta.get("all_rows_have_env"):
                if p_no > 0:
                    meta["env_pullable_summary"] = f"unpullable ({p_no} local/invalid; {meta.get('env_sample_note','')})"
                elif p_creds > 0:
                    meta["env_pullable_summary"] = f"needs_registry_creds ({p_creds}; {meta.get('env_sample_note','')})"
                else:
                    meta["env_pullable_summary"] = f"pullable ({p_yes}; {meta.get('env_sample_note','')})"
            else:
                meta["env_pullable_summary"] = f"partial/missing ({meta.get('env_rows',0)}/{meta.get('kept_rows',0)})"
            manifest.append(meta)
            tables.append(tbl)
        else:
            meta = json.loads(fs.cat_file(f"{v1_per}/{slug}.meta.json").decode("utf-8"))
            with fs.open(f"{v1_per}/{slug}.parquet", "rb") as f:
                v1_tbl = pq.read_table(f)
            nrows = v1_tbl.num_rows
            if src["agentic"]:
                note, files_uri = MISSING_ENV_NOTES.get(slug, ("No Dockerfile or container image in upstream dataset.", ""))
                env_json = json.dumps({
                    "type": "missing",
                    "image": None,
                    "dockerfile": None,
                    "pullable_from_daytona_data": False,
                    "notes": note,
                }, ensure_ascii=False)
                env_col = pa.array([env_json] * nrows, type=pa.string())
                ef_col = pa.array([files_uri] * nrows, type=pa.string())
                wd_col = pa.array([""] * nrows, type=pa.string())
                meta["env_rows"] = 0
                meta["all_rows_have_env"] = False
                meta["env_pullable_yes"] = 0
                meta["env_pullable_needs_creds"] = 0
                meta["env_pullable_no"] = nrows
                meta["env_pullable_summary"] = f"missing ({note})"
            else:
                env_col = pa.array([""] * nrows, type=pa.string())
                ef_col = pa.array([""] * nrows, type=pa.string())
                wd_col = pa.array([""] * nrows, type=pa.string())
                meta["env_rows"] = 0
                meta["all_rows_have_env"] = None
                meta["env_pullable_summary"] = "n/a (non-agentic)"

            v2_tbl = pa.table({
                "TASK": v1_tbl["TASK"],
                "SOURCE": v1_tbl["SOURCE"],
                "MODEL": v1_tbl["MODEL"],
                "HARNESS": v1_tbl["HARNESS"],
                "RESPONSE": v1_tbl["RESPONSE"],
                "GRADER": v1_tbl["GRADER"],
                "LICENSE": v1_tbl["LICENSE"],
                "TASK_ID": v1_tbl["TASK_ID"],
                "BACKEND": v1_tbl["BACKEND"],
                "REVISION": v1_tbl["REVISION"],
                "ENVIRONMENT": env_col,
                "ENVIRONMENT_FILES": ef_col,
                "WORKDIR": wd_col,
            }, schema=SCHEMA_V2)
            manifest.append(meta)
            tables.append(v2_tbl)

    merged = pa.concat_tables(tables)
    n = merged.num_rows
    assert sum(1 for t in merged["TASK"].to_pylist() if not t or not t.strip()) == 0
    assert sum(1 for m in merged["MODEL"].to_pylist() if m != "") == 0
    assert sum(1 for r in merged["RESPONSE"].to_pylist() if r != "") == 0

    h_counts = Counter(merged["HARNESS"].to_pylist())
    b_counts = Counter(merged["BACKEND"].to_pylist())

    with tempfile.TemporaryDirectory(prefix="v2_merge_") as td:
        td_path = Path(td)
        out_pq = td_path / "seed_tasks.parquet"
        out_mj = td_path / "manifest.json"
        out_mc = td_path / "manifest.csv"

        pq.write_table(merged, out_pq, compression="zstd")
        out_mj.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        csv_fields = [
            "source", "repo", "revision", "kept_rows", "total_rows", "seed",
            "license", "agentic", "fuzzed", "env_rows", "all_rows_have_env",
            "env_pullable_summary", "status", "notes",
        ]
        with open(out_mc, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
            w.writeheader()
            for m in manifest:
                row = dict(m)
                row.setdefault("fuzzed", False)
                w.writerow(row)

        pq_mb = out_pq.stat().st_size / (1024 * 1024)
        fs.put_file(str(out_pq), f"{v2_root.rstrip('/')}/seed_tasks.parquet")
        fs.put_file(str(out_mj), f"{v2_root.rstrip('/')}/manifest.json")
        fs.put_file(str(out_mc), f"{v2_root.rstrip('/')}/manifest.csv")

    print(f"=== V2 MERGE & VALIDATION PASSED ===")
    print(f"Sources included: {len(tables)} / {len(sources)} (skipped: 1 = WebUniverse-Env)")
    print(f"Total rows: {n:,} | Parquet size (zstd): {pq_mb:.1f} MB")
    print(f"Harness counts: {dict(h_counts)} | Backend counts: {dict(b_counts)}")
    print("\n--- AGENTIC ENV COVERAGE SUMMARY ---")
    for m in manifest:
        if m.get("agentic") and m.get("status") != "skipped":
            print(f"  {m['source']:55s} | env={m.get('env_rows',0):5d}/{m.get('kept_rows',0):5d} | {m.get('env_pullable_summary','')[:85]}")


if __name__ == "__main__":
    main()
