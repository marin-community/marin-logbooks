#!/usr/bin/env python3
"""Patch birdsql_six_gym_sqlite and birdsql_six_gym_pg_1_5 in 20261217-v2/seed_tasks.parquet
to attach per-task HF database directories via ENVIRONMENT_FILES and COPY them into /workspace."""
from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("patch_sixgym_dbs")

V2_S3 = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v2"

SQLITE_DF = (
    "FROM python:3.12-slim\n"
    "RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends sqlite3 && rm -rf /var/lib/apt/lists/*\n"
    "WORKDIR /workspace\n"
    "COPY . /workspace/\n"
)

PG_DF = (
    "FROM postgres:16\n"
    "RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends python3 python3-pip && rm -rf /var/lib/apt/lists/*\n"
    "WORKDIR /workspace\n"
    "COPY . /workspace/\n"
)


def read_secret(name: str) -> str:
    p = Path(f"/run/rigging/secrets/{name}")
    if p.is_file():
        return p.read_text(encoding="utf-8").strip()
    return os.environ.get(name, "").strip()


def load_db_map(repo: str, filename: str, hf_token: str | None) -> tuple[str, dict[str, str]]:
    api = HfApi(token=hf_token)
    info = api.dataset_info(repo)
    rev = info.sha
    lp = hf_hub_download(repo, filename, revision=rev, repo_type="dataset", token=hf_token)
    db_map: dict[str, str] = {}
    with open(lp, encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            d = json.loads(line)
            db_id = str(d.get("db_id") or d.get("database") or "").strip()
            if not db_id:
                continue
            for key_field in ("question_id", "id", "task_id", "instance_id"):
                if d.get(key_field) is not None:
                    db_map[str(d[key_field])] = db_id
            db_map[str(idx)] = db_id
    log.info("Loaded %d db_id mappings for %s@%s", len(db_map), repo, rev[:10])
    return rev, db_map


def main() -> None:
    hf_token = read_secret("HF_TOKEN") or None
    sq_rev, sq_map = load_db_map("birdsql/six-gym-sqlite", "train.jsonl", hf_token)
    pg_rev, pg_map = load_db_map("birdsql/six-gym-pg-1.5", "six_gym_postgresql.jsonl", hf_token)

    # Verify exact folder structure under database/ and databases/
    api = HfApi(token=hf_token)
    sq_entries = {Path(getattr(e, "path", "")).name for e in api.list_repo_tree("birdsql/six-gym-sqlite", revision=sq_rev, repo_type="dataset", path_in_repo="database", recursive=False)}
    pg_entries = {Path(getattr(e, "path", "")).name for e in api.list_repo_tree("birdsql/six-gym-pg-1.5", revision=pg_rev, repo_type="dataset", path_in_repo="databases", recursive=False)}
    log.info("Found %d sqlite db entries, %d pg db entries", len(sq_entries), len(pg_entries))

    fs, root = fsspec.core.url_to_fs(V2_S3)
    root = root.rstrip("/")
    with tempfile.TemporaryDirectory(prefix="patch_sixgym_") as td:
        local_in = Path(td) / "in.parquet"
        local_out = Path(td) / "out.parquet"
        fs.get_file(f"{root}/seed_tasks.parquet", str(local_in))
        tbl = pq.read_table(local_in)
        cols = {name: tbl[name].to_pylist() for name in tbl.column_names}

        sq_patched = pg_patched = 0
        for i, tid in enumerate(cols["TASK_ID"]):
            slug, _, raw_id = tid.partition(":")
            if slug == "birdsql_six_gym_sqlite":
                db_id = sq_map.get(raw_id) or sq_map.get(raw_id.split("_")[-1])
                if db_id and db_id in sq_entries:
                    cols["ENVIRONMENT"][i] = json.dumps({
                        "type": "dockerfile",
                        "image": "python:3.12-slim",
                        "dockerfile": SQLITE_DF,
                        "setup": None,
                        "pullable_from_daytona_data": True,
                        "notes": f"python:3.12-slim + sqlite3 with per-task database/{db_id} baked into /workspace",
                    }, ensure_ascii=False)
                    cols["ENVIRONMENT_FILES"][i] = f"hf://datasets/birdsql/six-gym-sqlite@{sq_rev}/database/{db_id}/"
                    cols["WORKDIR"][i] = "/workspace"
                    sq_patched += 1
            elif slug == "birdsql_six_gym_pg_1_5":
                db_id = pg_map.get(raw_id) or pg_map.get(raw_id.split("_")[-1])
                matched_dir = f"{db_id}_template" if (db_id and f"{db_id}_template" in pg_entries) else (db_id if (db_id and db_id in pg_entries) else None)
                if matched_dir:
                    sub = f"databases/{matched_dir}/"
                    cols["ENVIRONMENT"][i] = json.dumps({
                        "type": "dockerfile",
                        "image": "postgres:16",
                        "dockerfile": PG_DF,
                        "setup": (
                            "su - postgres -c '/usr/lib/postgresql/16/bin/initdb -D /tmp/pgdata' >/dev/null 2>&1 || true; "
                            "su - postgres -c '/usr/lib/postgresql/16/bin/pg_ctl -D /tmp/pgdata -l /tmp/pg.log start' >/dev/null 2>&1 || true; "
                            f"su - postgres -c \"createdb {db_id} 2>/dev/null || true\"; "
                            f"find /workspace -maxdepth 3 -name '*.sql' -exec sh -c 'su - postgres -c \"psql -d {db_id} -f $1\" >/dev/null 2>&1 || true' _ {{}} \\;"
                        ),
                        "pullable_from_daytona_data": True,
                        "notes": f"postgres:16 with per-task {sub} baked into /workspace and loaded into PostgreSQL",
                    }, ensure_ascii=False)
                    cols["ENVIRONMENT_FILES"][i] = f"hf://datasets/birdsql/six-gym-pg-1.5@{pg_rev}/{sub}"
                    cols["WORKDIR"][i] = "/workspace"
                    pg_patched += 1

        out_tbl = pa.table(cols, schema=tbl.schema)
        pq.write_table(out_tbl, local_out, compression="zstd", row_group_size=10000)
        fs.put_file(str(local_out), f"{root}/seed_tasks.parquet")
        log.info("PATCH_SIXGYM_OK sq_patched=%d pg_patched=%d", sq_patched, pg_patched)


if __name__ == "__main__":
    main()
