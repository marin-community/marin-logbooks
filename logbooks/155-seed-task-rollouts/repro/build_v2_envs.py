#!/usr/bin/env python3
"""Extract complete Daytona ENVIRONMENT, ENVIRONMENT_FILES, and WORKDIR for the
14 containerized agentic sources, writing enriched per-source parquets to
s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v2/per_source/."""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import io
import json
import logging
import os
import re
import tarfile
import tempfile
import tomllib
import urllib.request
from pathlib import Path
from typing import Any

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from huggingface_hub import HfApi, hf_hub_download

from build_seed_tasks import (
    MASTER_SEED,
    get_hf_token,
    load_jsonl_sampled,
    load_parquet_sampled,
    pick_hf_files,
    render_generic_row,
    source_rng,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("build_v2_envs")

SCHEMA_V2 = pa.schema([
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

HARNESSES = ("pi", "opencode")


def parse_workdir_from_dockerfile(dockerfile: str) -> str:
    if not dockerfile:
        return ""
    wds = re.findall(r"(?im)^\s*WORKDIR\s+([^\s#]+)", dockerfile)
    return wds[-1].strip() if wds else ""


def parse_from_image(dockerfile: str) -> str:
    if not dockerfile:
        return ""
    m = re.search(r"(?im)^\s*FROM\s+(?:--platform=\S+\s+)?([^\s#]+)", dockerfile)
    return m.group(1).strip() if m else ""


def classify_pullability(image: str | None, dockerfile: str | None) -> tuple[bool | None, str]:
    """Assess whether an image or Dockerfile FROM image is pullable from Daytona DATA org."""
    ref = (image or "").strip() or parse_from_image(dockerfile or "")
    if not ref:
        return False, "missing image/dockerfile"
    low = ref.lower()
    if ":local" in low or low.startswith(("localhost/", "hb__", "atlas-openswe")) or ("/" not in low and low.startswith(("dsbase", "local-"))):
        return False, f"local-only image ({ref}); not pullable from Daytona DATA org"
    if "ghcr.io/marin-community/" in low or "us-central1-docker.pkg.dev/hai-gcp-models" in low:
        return None, f"private Marin registry image ({ref}); requires registry credentials in Daytona DATA org"
    if "@sha256:" in low:
        return True, f"digest-pinned public image ({ref})"
    return True, f"public registry image ({ref}; tag-pinned, not digest-pinned)"


def extract_task_binary_env(blob: bytes) -> tuple[str, str, str]:
    """Extract (ENVIRONMENT json, ENVIRONMENT_FILES json, WORKDIR) from TaskTrove tar/gzip archive."""
    buf = io.BytesIO(blob)
    dockerfile = ""
    docker_image = ""
    workdir = ""
    context_files: dict[str, str] = {}
    try:
        with tarfile.open(fileobj=buf, mode="r:*") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                name = member.name.lstrip("./")
                low = name.lower()
                if low.startswith(("solution/", "tests/", "verifier/")) or "/solution/" in low or "/tests/" in low:
                    continue
                if low.endswith("dockerfile"):
                    f = tf.extractfile(member)
                    if f:
                        dockerfile = f.read().decode("utf-8", errors="replace").strip()
                elif low.endswith(("task.yaml", "task.yml")):
                    f = tf.extractfile(member)
                    if f:
                        try:
                            yd = yaml.safe_load(f.read().decode("utf-8", errors="replace")) or {}
                            if isinstance(yd, dict):
                                docker_image = str(yd.get("docker_image") or docker_image)
                                workdir = str(yd.get("workdir") or yd.get("working_directory") or workdir)
                        except Exception:
                            pass
                elif low.endswith("task.toml"):
                    f = tf.extractfile(member)
                    if f:
                        try:
                            td = tomllib.loads(f.read().decode("utf-8", errors="replace"))
                            env_t = td.get("environment") or {}
                            if isinstance(env_t, dict):
                                docker_image = str(env_t.get("docker_image") or env_t.get("image") or docker_image)
                                workdir = str(env_t.get("workdir") or env_t.get("working_directory") or workdir)
                        except Exception:
                            pass
                elif "/environment/" in f"/{low}" or (not low.endswith(("instruction.md", "task.yaml", "task.yml", "task.toml"))):
                    # Build-context file (e.g. toolscale_runtime.py, setup.sh)
                    if member.size <= 64_000:
                        f = tf.extractfile(member)
                        if f:
                            raw = f.read()
                            try:
                                context_files[name] = raw.decode("utf-8")
                            except UnicodeDecodeError:
                                context_files[name] = "base64:" + base64.b64encode(raw).decode("ascii")
    except Exception:
        pass

    if not workdir and dockerfile:
        workdir = parse_workdir_from_dockerfile(dockerfile)
    pullable, note = classify_pullability(docker_image, dockerfile)
    env_obj = {
        "type": "dockerfile" if dockerfile else ("image" if docker_image else "missing"),
        "image": docker_image or parse_from_image(dockerfile) or None,
        "dockerfile": dockerfile or None,
        "pullable_from_daytona_data": pullable,
        "notes": note,
    }
    env_files_str = json.dumps(context_files, ensure_ascii=False) if context_files else ""
    return json.dumps(env_obj, ensure_ascii=False), env_files_str, workdir


def _decode_inline(obj: Any) -> str:
    """Decode text (or preserve binary as 'base64:...') from TaskCompendium InlineFile / ResourceFile dict."""
    if not isinstance(obj, dict):
        return ""
    for candidate in (obj, obj.get("source") if isinstance(obj.get("source"), dict) else None):
        if not isinstance(candidate, dict):
            continue
        if isinstance(candidate.get("text"), str) and candidate["text"]:
            return candidate["text"]
        b64 = candidate.get("content_base64")
        if isinstance(b64, str) and b64:
            try:
                raw_bytes = base64.b64decode(b64)
                try:
                    return raw_bytes.decode("utf-8")
                except UnicodeDecodeError:
                    return "base64:" + b64
            except Exception:
                pass
        raw = candidate.get("content") or candidate.get("data")
        if isinstance(raw, str) and raw:
            try:
                raw_bytes = base64.b64decode(raw, validate=True)
                try:
                    dec = raw_bytes.decode("utf-8")
                    if dec.strip():
                        return dec
                except UnicodeDecodeError:
                    return "base64:" + raw
            except Exception:
                pass
            return raw
    return ""


def extract_taskspec_env(doc_str: str) -> tuple[str, str, str]:
    """Extract (ENVIRONMENT json, ENVIRONMENT_FILES json, WORKDIR) from Marin TaskSpec JSON."""
    spec = json.loads(doc_str) if isinstance(doc_str, str) else doc_str
    er = spec.get("environment_requirements") or {}
    docker_image = er.get("docker_image") or spec.get("image") or ""
    workdir = er.get("working_directory") or er.get("workdir") or ""
    dockerfile = ""
    setup_cmd = ""
    if er.get("setup_commands"):
        setup_cmd = "\n".join(str(x) for x in er["setup_commands"])[:8000]
    context_files: dict[str, str] = {}

    db = er.get("docker_build")
    if isinstance(db, dict):
        if isinstance(db.get("dockerfile"), str):
            dockerfile = db["dockerfile"]
        for fobj in db.get("files") or []:
            if isinstance(fobj, dict) and fobj.get("path"):
                p = str(fobj["path"]).lstrip("./")
                content = _decode_inline(fobj)
                if p.lower().endswith("dockerfile") and not dockerfile and content:
                    dockerfile = content.strip()
                elif content and len(content) <= 2_000_000:
                    context_files[p] = content

    # Check resources.verifier for sealed Harbor packages (e.g. SWE-rebench v2.1, OpenSWE-OSS)
    resources = spec.get("resources") or {}
    if isinstance(resources, dict):
        for vf in resources.get("verifier") or []:
            if not isinstance(vf, dict):
                continue
            vpath = str(vf.get("path") or "").lstrip("./")
            vlow = vpath.lower()
            if vlow in ("dockerfile", "environment/dockerfile", "task.toml"):
                raw = _decode_inline(vf)
                if vlow.endswith("dockerfile") and not dockerfile and raw:
                    dockerfile = raw.strip()
                elif vlow == "task.toml" and raw:
                    try:
                        td = tomllib.loads(raw)
                        env_t = td.get("environment") or {}
                        if isinstance(env_t, dict):
                            docker_image = str(env_t.get("docker_image") or env_t.get("image") or docker_image)
                            workdir = str(env_t.get("workdir") or env_t.get("working_directory") or workdir)
                            setup_obj = env_t.get("setup") or {}
                            if isinstance(setup_obj, dict) and setup_obj.get("command") and not setup_cmd:
                                setup_cmd = str(setup_obj["command"])[:8000]
                    except Exception:
                        pass
            elif vlow.startswith("environment/") and not vlow.endswith("dockerfile"):
                raw = _decode_inline(vf)
                if raw and len(raw) <= 2_000_000:
                    context_files[vpath] = raw
        for bucket in ("worker", "all"):
            for wf in resources.get(bucket) or []:
                if isinstance(wf, dict) and wf.get("path"):
                    p = str(wf["path"]).lstrip("./")
                    c = _decode_inline(wf)
                    if c and len(c) <= 2_000_000:
                        context_files[p] = c

    if not workdir and dockerfile:
        workdir = parse_workdir_from_dockerfile(dockerfile)
    if not docker_image and dockerfile:
        docker_image = parse_from_image(dockerfile)

    pullable, note = classify_pullability(docker_image, dockerfile)
    env_obj = {
        "type": "dockerfile" if dockerfile else ("image" if docker_image else "missing"),
        "image": docker_image or None,
        "dockerfile": dockerfile or None,
        "setup": setup_cmd or None,
        "command_semantics": er.get("command_semantics"),
        "pullable_from_daytona_data": pullable,
        "notes": note,
    }
    env_files_str = json.dumps(context_files, ensure_ascii=False) if context_files else ""
    return json.dumps(env_obj, ensure_ascii=False), env_files_str, workdir


def process_harbor_repo(src: dict[str, Any], token: str | None, tmp_dir: Path) -> tuple[list[dict[str, Any]], int]:
    """Extract tasks + full ENVIRONMENT/ENVIRONMENT_FILES/WORKDIR from Harbor directory repos."""
    slug = src["slug"]
    repo = src["repo"]
    rev = src["revision"]
    rng = source_rng(slug)
    api = HfApi(token=token)

    # Determine task dirs without paginating 494k files for DataWorld
    if "dataworld" in slug:
        top = list(api.list_repo_tree(repo, revision=rev, repo_type="dataset", recursive=False))
        task_dirs = sorted(e.path for e in top if hasattr(e, "path") and e.path.startswith("dataworld-"))
        has_env_dir = True
    elif slug == "harness_hub_automation_adapter_envs":
        top = list(api.list_repo_tree(repo, path_in_repo="tasks", revision=rev, repo_type="dataset", recursive=False))
        task_dirs = sorted(e.path for e in top if hasattr(e, "path"))
        has_env_dir = True
    elif slug == "ai_and_termgrade_environments":
        top = list(api.list_repo_tree(repo, path_in_repo="environments", revision=rev, repo_type="dataset", recursive=False))
        task_dirs = sorted(e.path for e in top if hasattr(e, "path"))
        has_env_dir = True
    elif slug == "programgym_programgym_1648":
        top = list(api.list_repo_tree(repo, revision=rev, repo_type="dataset", recursive=False))
        task_dirs = sorted(e.path for e in top if hasattr(e, "path") and "--" in e.path)
        has_env_dir = False
    elif slug == "harness_hub_ultracyber":
        top = list(api.list_repo_tree(repo, path_in_repo="tasks_new", revision=rev, repo_type="dataset", recursive=False))
        task_dirs = sorted(e.path for e in top if hasattr(e, "path"))
        has_env_dir = True
    else:
        raise RuntimeError(f"Unexpected harbor repo {slug}")

    total = len(task_dirs)
    if total > 5000:
        task_dirs = sorted(rng.sample(task_dirs, 5000))

    def _fetch_one(d: str) -> dict[str, Any] | None:
        try:
            # 1. Instruction
            instr = ""
            for cand in ("instruction.md", "task.yaml", "task.yml"):
                try:
                    p = hf_hub_download(repo, f"{d}/{cand}", revision=rev, repo_type="dataset", token=token, local_dir=str(tmp_dir / "dl"))
                    txt = Path(p).read_text(encoding="utf-8", errors="replace").strip()
                    if cand.endswith((".yaml", ".yml")):
                        yd = yaml.safe_load(txt) or {}
                        instr = str(yd.get("instruction") or yd.get("prompt") or txt) if isinstance(yd, dict) else txt
                    else:
                        instr = txt
                    if instr:
                        break
                except Exception:
                    continue
            if not instr:
                return None

            # 2. task.toml + Dockerfile
            docker_image = ""
            workdir = ""
            dockerfile = ""
            try:
                tp = hf_hub_download(repo, f"{d}/task.toml", revision=rev, repo_type="dataset", token=token, local_dir=str(tmp_dir / "dl"))
                td = tomllib.loads(Path(tp).read_text(encoding="utf-8", errors="replace"))
                env_t = td.get("environment") or {}
                if isinstance(env_t, dict):
                    docker_image = str(env_t.get("docker_image") or env_t.get("image") or "")
                    workdir = str(env_t.get("workdir") or env_t.get("working_directory") or "")
            except Exception:
                pass

            for df_cand in ("environment/Dockerfile", "Dockerfile", "tests/Dockerfile"):
                try:
                    dp = hf_hub_download(repo, f"{d}/{df_cand}", revision=rev, repo_type="dataset", token=token, local_dir=str(tmp_dir / "dl"))
                    dockerfile = Path(dp).read_text(encoding="utf-8", errors="replace").strip()
                    if dockerfile:
                        break
                except Exception:
                    continue

            if not workdir and dockerfile:
                workdir = parse_workdir_from_dockerfile(dockerfile)
            if not docker_image and dockerfile:
                docker_image = parse_from_image(dockerfile)

            pullable, note = classify_pullability(docker_image, dockerfile)
            env_obj = {
                "type": "dockerfile" if dockerfile else ("image" if docker_image else "missing"),
                "image": docker_image or None,
                "dockerfile": dockerfile or None,
                "pullable_from_daytona_data": pullable,
                "notes": note,
            }
            env_files = f"hf://datasets/{repo}@{rev}/{d}/environment/" if has_env_dir else f"hf://datasets/{repo}@{rev}/{d}/"
            return {
                "id": d,
                "instruction": instr,
                "ENVIRONMENT": json.dumps(env_obj, ensure_ascii=False),
                "ENVIRONMENT_FILES": env_files,
                "WORKDIR": workdir,
            }
        except Exception:
            return None

    rows: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for item in ex.map(_fetch_one, task_dirs):
            if item:
                rows.append(item)
    return rows, total


def build_one(src: dict[str, Any], s3_v2_prefix: str, token: str | None, force: bool = False) -> dict[str, Any]:
    slug = src["slug"]
    fs_chk, root_chk = fsspec.core.url_to_fs(s3_v2_prefix)
    per_chk = f"{root_chk.rstrip('/')}/per_source"
    if not force and fs_chk.exists(f"{per_chk}/{slug}.meta.json") and fs_chk.exists(f"{per_chk}/{slug}.parquet"):
        existing = json.loads(fs_chk.cat_file(f"{per_chk}/{slug}.meta.json").decode("utf-8"))
        if existing.get("status") == "ok" and existing.get("kept_rows", 0) > 0:
            log.info("[%s] SKIP already built in v2 (%d rows, env=%d)", slug, existing["kept_rows"], existing.get("env_rows", 0))
            return existing
    rng = source_rng(slug)
    harness_rng = source_rng(f"{slug}:harness")
    api = HfApi(token=token)
    rev_str = f"{src['repo']}@{src['revision']}"

    with tempfile.TemporaryDirectory(prefix=f"v2env_{slug[:20]}_") as td:
        tmp_dir = Path(td)
        out_rows: list[dict[str, str]] = []

        if slug in (
            "zhanli_li_dataworld_train_2k_part1",
            "harness_hub_automation_adapter_envs",
            "ai_and_termgrade_environments",
            "programgym_programgym_1648",
        ):
            raw_rows, total_rows = process_harbor_repo(src, token, tmp_dir)
            for idx, r in enumerate(raw_rows):
                out_rows.append({
                    "TASK": r["instruction"],
                    "SOURCE": src["label"],
                    "MODEL": "",
                    "HARNESS": harness_rng.choice(HARNESSES),
                    "RESPONSE": "",
                    "GRADER": src["grader"],
                    "LICENSE": src["license"],
                    "TASK_ID": f"{slug}:{r['id']}",
                    "BACKEND": "daytona:data",
                    "REVISION": rev_str,
                    "ENVIRONMENT": r["ENVIRONMENT"],
                    "ENVIRONMENT_FILES": r["ENVIRONMENT_FILES"],
                    "WORKDIR": r["WORKDIR"],
                })
        elif slug == "envcommons_enigmadecrypt":
            df_url = f"https://raw.githubusercontent.com/{src['repo']}/{src['revision']}/Dockerfile"
            rm_url = f"https://raw.githubusercontent.com/{src['repo']}/{src['revision']}/README.md"
            dockerfile = urllib.request.urlopen(df_url, timeout=30).read().decode("utf-8", errors="replace").strip()
            rtxt = urllib.request.urlopen(rm_url, timeout=30).read().decode("utf-8", errors="replace")[:4000]
            workdir = parse_workdir_from_dockerfile(dockerfile)
            pullable, note = classify_pullability(None, dockerfile)
            env_json = json.dumps({
                "type": "dockerfile",
                "image": parse_from_image(dockerfile),
                "dockerfile": dockerfile,
                "pullable_from_daytona_data": pullable,
                "notes": note,
            }, ensure_ascii=False)
            env_files = f"https://codeload.github.com/{src['repo']}/tar.gz/{src['revision']}"
            total_rows = 500
            for level in range(1, 6):
                for seed in range(100):
                    tid = f"L{level}-{seed}"
                    out_rows.append({
                        "TASK": (
                            f"EnigmaDecrypt task `{tid}` (level {level}, seed {seed}).\n"
                            f"Decrypt the Enigma-encrypted ciphertext generated by EnvCommons/EnigmaDecrypt@{src['revision'][:8]} "
                            f"for task ID `{tid}` using computational cryptanalysis.\n\n"
                            f"## Environment Reference\n{rtxt}"
                        ),
                        "SOURCE": src["label"],
                        "MODEL": "",
                        "HARNESS": harness_rng.choice(HARNESSES),
                        "RESPONSE": "",
                        "GRADER": src["grader"],
                        "LICENSE": src["license"],
                        "TASK_ID": f"{slug}:{tid}",
                        "BACKEND": "daytona:data",
                        "REVISION": rev_str,
                        "ENVIRONMENT": env_json,
                        "ENVIRONMENT_FILES": env_files,
                        "WORKDIR": workdir,
                    })
        else:
            # Parquet sources: 4 open-athena TaskSpec releases + 4 TaskTrove/CLI-Gym/FACET task_binary releases
            all_files = api.list_repo_files(src["repo"], revision=src["revision"], repo_type="dataset")
            kind, matched = pick_hf_files(all_files, src.get("subset"))
            if kind == "jsonl":
                raw_rows, total_rows, _ = load_jsonl_sampled(src["repo"], src["revision"], matched, rng, token, tmp_dir)
            else:
                raw_rows, total_rows, _ = load_parquet_sampled(src["repo"], src["revision"], matched, rng, token, tmp_dir)
            for idx, r in enumerate(raw_rows):
                task_text, _, rid = render_generic_row(r, src)
                if not task_text or len(task_text.strip()) < 5:
                    continue
                if "task_binary" in r and isinstance(r["task_binary"], (bytes, bytearray)):
                    env_json, env_files, workdir = extract_task_binary_env(bytes(r["task_binary"]))
                elif "document" in r and isinstance(r["document"], str):
                    env_json, env_files, workdir = extract_taskspec_env(r["document"])
                elif "task_spec" in r and r["task_spec"]:
                    env_json, env_files, workdir = extract_taskspec_env(r["task_spec"])
                elif "dockerfile" in r or "docker_image" in r or "image_name" in r:
                    df_txt = str(r.get("dockerfile") or "").strip()
                    di_txt = str(r.get("docker_image") or r.get("image_name") or "").strip()
                    wd_txt = str(r.get("workdir") or r.get("working_directory") or "") or parse_workdir_from_dockerfile(df_txt)
                    pullable, note = classify_pullability(di_txt, df_txt)
                    env_json = json.dumps({
                        "type": "dockerfile" if df_txt else ("image" if di_txt else "missing"),
                        "image": di_txt or parse_from_image(df_txt) or None,
                        "dockerfile": df_txt or None,
                        "pullable_from_daytona_data": pullable,
                        "notes": note,
                    }, ensure_ascii=False)
                    env_files, workdir = "", wd_txt
                else:
                    ts_col = next((v for v in r.values() if isinstance(v, str) and '"environment_requirements"' in v), None)
                    if ts_col:
                        env_json, env_files, workdir = extract_taskspec_env(ts_col)
                    else:
                        if idx == 0:
                            log.warning("[%s] row0 keys=%s", slug, list(r.keys()))
                        env_json = json.dumps({"type": "missing", "image": None, "dockerfile": None, "pullable_from_daytona_data": False, "notes": f"no env field in row (keys={list(r.keys())[:10]})"})
                        env_files, workdir = "", ""
                out_rows.append({
                    "TASK": task_text,
                    "SOURCE": src["label"],
                    "MODEL": "",
                    "HARNESS": harness_rng.choice(HARNESSES),
                    "RESPONSE": "",
                    "GRADER": src["grader"],
                    "LICENSE": src["license"],
                    "TASK_ID": f"{slug}:{rid}" if rid else f"{slug}:{idx}",
                    "BACKEND": "daytona:data",
                    "REVISION": rev_str,
                    "ENVIRONMENT": env_json,
                    "ENVIRONMENT_FILES": env_files,
                    "WORKDIR": workdir,
                })

        has_env = sum(1 for x in out_rows if json.loads(x["ENVIRONMENT"]).get("type") != "missing")
        pullable_yes = sum(1 for x in out_rows if json.loads(x["ENVIRONMENT"]).get("pullable_from_daytona_data") is True)
        pullable_priv = sum(1 for x in out_rows if json.loads(x["ENVIRONMENT"]).get("pullable_from_daytona_data") is None)
        pullable_no = sum(1 for x in out_rows if json.loads(x["ENVIRONMENT"]).get("pullable_from_daytona_data") is False)
        sample_env = json.loads(out_rows[0]["ENVIRONMENT"]) if out_rows else {}

        meta = {
            "slug": slug,
            "source": src["label"],
            "repo": src["repo"],
            "revision": src["revision"],
            "subset": src.get("subset"),
            "license": src["license"],
            "agentic": True,
            "sft_tasks_only": False,
            "grader": src["grader"],
            "seed": MASTER_SEED,
            "status": "ok" if out_rows else "empty",
            "total_rows": total_rows,
            "kept_rows": len(out_rows),
            "env_rows": has_env,
            "all_rows_have_env": (len(out_rows) > 0 and has_env == len(out_rows)),
            "env_pullable_yes": pullable_yes,
            "env_pullable_needs_creds": pullable_priv,
            "env_pullable_no": pullable_no,
            "env_sample_note": sample_env.get("notes", ""),
            "notes": f"v2_env_extracted; env_rows={has_env}/{len(out_rows)}; pullable={pullable_yes}, needs_creds={pullable_priv}, unpullable={pullable_no}",
        }

        fs, root_path = fsspec.core.url_to_fs(s3_v2_prefix)
        per_dir = f"{root_path.rstrip('/')}/per_source"
        fs.makedirs(per_dir, exist_ok=True)
        local_pq = tmp_dir / f"{slug}.parquet"
        pq.write_table(pa.Table.from_pylist(out_rows, schema=SCHEMA_V2), local_pq, compression="zstd")
        fs.put_file(str(local_pq), f"{per_dir}/{slug}.parquet")
        with fs.open(f"{per_dir}/{slug}.meta.json", "wb") as f:
            f.write(json.dumps(meta, indent=2).encode("utf-8"))

        log.info(
            "[%s] ok | kept=%d/%d | env=%d/%d | pullable(yes=%d, creds=%d, no=%d) | %s",
            slug, len(out_rows), total_rows, has_env, len(out_rows),
            pullable_yes, pullable_priv, pullable_no, sample_env.get("notes", "")[:80],
        )
        return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", default="sources.json")
    parser.add_argument("--s3-v2-prefix", required=True)
    parser.add_argument("--only", nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    sources = json.loads(Path(args.sources).read_text(encoding="utf-8"))
    token = get_hf_token()
    want = set(args.only)
    selected = [s for s in sources if s["slug"] in want]
    log.info("Building v2 environments for %d sources (hf_token=%s)", len(selected), bool(token))

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(build_one, s, args.s3_v2_prefix, token, args.force) for s in selected]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()


if __name__ == "__main__":
    main()
