#!/usr/bin/env python3
"""Build and push digest-pinned task images to cr.hf.co/open-athena/... on cw-rno2a
using skopeo + umoci + chroot (no Docker daemon required), and dump the exact
specs for the 65 OpenSWE-OSS lane-local rows for batch 2."""
from __future__ import annotations

import base64
import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import fsspec
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("build_push_batch1")

V3_S3 = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v3/seed_tasks.parquet"
OUT_S3 = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v3/published_images"
OPENSWE_REPO = "open-athena/tasktrove-gair-openswe-oss-base-only-20261215-v1"
OPENSWE_REV = "f63e303750661a9172c1bbf9921c3fefab24ab78"


def read_secret(name: str) -> str:
    p = Path(f"/run/rigging/secrets/{name}")
    if p.is_file():
        return p.read_text(encoding="utf-8").strip()
    return os.environ.get(name, "").strip()


def run_cmd(cmd: list[str], timeout: int = 900, check: bool = True) -> subprocess.CompletedProcess:
    log.info("RUN: %s", " ".join(cmd[:12]) + (" ..." if len(cmd) > 12 else ""))
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if check and r.returncode != 0:
        log.error("FAILED rc=%d\nSTDOUT:\n%s\nSTDERR:\n%s", r.returncode, r.stdout[-1500:], r.stderr[-1500:])
        raise RuntimeError(f"Command failed rc={r.returncode}: {cmd[:4]}")
    return r


def make_authfile(hf_token: str) -> Path:
    path = Path("/tmp/cr-hf-auth.json")
    creds = base64.b64encode(f"hf:{hf_token}".encode()).decode()
    path.write_text(json.dumps({"auths": {"cr.hf.co": {"auth": creds}}}))
    return path


def chroot_exec(rootfs: Path, shell_cmd: str, timeout: int = 900) -> None:
    """Run a shell command inside an unpacked OCI rootfs using chroot with DNS + /proc/dev."""
    resolv = rootfs / "etc" / "resolv.conf"
    resolv.parent.mkdir(parents=True, exist_ok=True)
    if Path("/etc/resolv.conf").exists():
        shutil.copy2("/etc/resolv.conf", resolv)
    # Bind /dev, /proc, /sys temporarily using bwrap if available, else plain chroot
    cmd = [
        "bwrap",
        "--bind", str(rootfs), "/",
        "--proc", "/proc",
        "--dev", "/dev",
        "--tmpfs", "/tmp",
        "--share-net",
        "--setenv", "PATH", "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "--setenv", "DEBIAN_FRONTEND", "noninteractive",
        "--setenv", "HOME", "/root",
        "/bin/sh", "-c", "chmod 1777 /tmp; " + shell_cmd,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        log.warning("bwrap failed (rc=%d: %s), retrying with plain chroot...", r.returncode, r.stderr[-300:])
        env = os.environ.copy()
        env["PATH"] = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
        env["DEBIAN_FRONTEND"] = "noninteractive"
        env["HOME"] = "/root"
        r2 = subprocess.run(["chroot", str(rootfs), "/bin/sh", "-c", shell_cmd], capture_output=True, text=True, timeout=timeout, env=env)
        if r2.returncode != 0:
            log.error("chroot FAILED rc=%d\nSTDOUT:\n%s\nSTDERR:\n%s", r2.returncode, r2.stdout[-1500:], r2.stderr[-1500:])
            raise RuntimeError(f"chroot failed rc={r2.returncode}")
    else:
        log.info("bwrap build step OK (%d chars stdout)", len(r.stdout))


def ensure_hf_container_repo(org: str, repo_name: str, hf_token: str, private: bool = True) -> None:
    """Create a Hugging Face container repository if it does not already exist."""
    import urllib.error
    import urllib.request

    payload = json.dumps({"private": private}).encode("utf-8")
    req = urllib.request.Request(
        f"https://huggingface.co/api/containers/{org}/{repo_name}",
        data=payload,
        headers={
            "Authorization": f"Bearer {hf_token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            log.info("Created HF container repo %s/%s (status=%d)", org, repo_name, r.status)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")[:300]
        if e.code == 409 or "already" in body.lower():
            log.info("HF container repo %s/%s already exists", org, repo_name)
        else:
            log.warning("HF container repo create HTTP %d: %s", e.code, body)
            raise


def build_and_push_image(
    name: str,
    base_ref: str,
    auth_path: Path,
    mutate_fn=None,
    set_root_user: bool = True,
    workdir: str | None = "/workspace",
    tag: str = "v1",
    repo: str = "cr.hf.co/open-athena/seedtasks-envs",
) -> str:
    """Pull base_ref into OCI layout, unpack, mutate rootfs, repack, push to repo:{name}-{tag}, return digest ref."""
    t0 = time.time()
    work = Path(tempfile.mkdtemp(prefix=f"oci_{name}_"))
    try:
        oci_dir = work / "oci"
        bundle_dir = work / "bundle"
        digest_file = work / "digest.txt"
        run_cmd([
            "skopeo", "--insecure-policy", "copy",
            "--override-os", "linux", "--override-arch", "amd64",
            f"docker://{base_ref}",
            f"oci:{oci_dir}:{tag}",
        ])
        run_cmd(["umoci", "unpack", "--image", f"{oci_dir}:{tag}", str(bundle_dir)])
        rootfs = bundle_dir / "rootfs"
        if mutate_fn is not None:
            mutate_fn(rootfs)
        run_cmd(["umoci", "repack", "--image", f"{oci_dir}:{tag}", str(bundle_dir)])
        cfg_cmd = ["umoci", "config", "--image", f"{oci_dir}:{tag}"]
        if set_root_user:
            cfg_cmd.extend(["--config.user", "0:0"])
        if workdir:
            cfg_cmd.extend(["--config.workingdir", workdir])
        run_cmd(cfg_cmd)

        dest_tag = f"{name}-{tag}"
        run_cmd([
            "skopeo", "--insecure-policy", "copy",
            "--dest-authfile", str(auth_path),
            "--digestfile", str(digest_file),
            f"oci:{oci_dir}:{tag}",
            f"docker://{repo}:{dest_tag}",
        ])
        digest = digest_file.read_text().strip()
        pinned = f"{repo}@{digest}"
        log.info("PUBLISHED %s in %.1fs -> %s", dest_tag, time.time() - t0, pinned)
        return pinned
    finally:
        shutil.rmtree(work, ignore_errors=True)


SEC_EDGAR_CLI = r'''#!/usr/bin/env python3
"""Live SEC EDGAR CLI for NeMo Gym Finance tasks."""
import argparse, json, sys, urllib.request, urllib.parse

HEADERS = {"User-Agent": "MarinResearch research@marin.community", "Accept": "application/json"}

def get_json(url: str):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))

def main():
    p = argparse.ArgumentParser(description="SEC EDGAR lookup tool")
    sub = p.add_subparsers(dest="cmd", required=True)
    s1 = sub.add_parser("tickers")
    s1.add_argument("query")
    s2 = sub.add_parser("facts")
    s2.add_argument("cik")
    s2.add_argument("--tag", default="")
    s3 = sub.add_parser("submissions")
    s3.add_argument("cik")
    args = p.parse_args()
    if args.cmd == "tickers":
        data = get_json("https://www.sec.gov/files/company_tickers.json")
        q = args.query.lower()
        hits = [v for v in data.values() if q in v["ticker"].lower() or q in v["title"].lower()][:15]
        print(json.dumps(hits, indent=2))
    elif args.cmd == "facts":
        cik = str(args.cik).zfill(10)
        data = get_json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json")
        if args.tag:
            us_gaap = data.get("facts", {}).get("us-gaap", {})
            matches = {k: v for k, v in us_gaap.items() if args.tag.lower() in k.lower()}
            print(json.dumps(matches, indent=2)[:40000])
        else:
            us_gaap = data.get("facts", {}).get("us-gaap", {})
            print(json.dumps({"entityName": data.get("entityName"), "tags": sorted(us_gaap.keys())[:200]}, indent=2))
    elif args.cmd == "submissions":
        cik = str(args.cik).zfill(10)
        data = get_json(f"https://data.sec.gov/submissions/CIK{cik}.json")
        recent = data.get("filings", {}).get("recent", {})
        out = {
            "name": data.get("name"),
            "cik": cik,
            "sic": data.get("sic"),
            "sicDescription": data.get("sicDescription"),
            "recent_forms": list(zip(
                recent.get("form", [])[:25],
                recent.get("filingDate", [])[:25],
                recent.get("accessionNumber", [])[:25],
            )),
        }
        print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
'''


def main() -> None:
    hf_token = read_secret("HF_TOKEN")
    assert hf_token, "HF_TOKEN not found in /run/rigging/secrets/HF_TOKEN or env"
    ensure_hf_container_repo("open-athena", "seedtasks-envs", hf_token, private=True)
    auth_path = make_authfile(hf_token)

    fs = fsspec.filesystem("s3")
    results: dict[str, Any] = {}

    # 1. Read OfficeRL-500 seed files & OpenSWE-OSS 65 non-miniconda task_ids from v3 parquet
    log.info("Reading v3 parquet for OfficeRL-500 seed files and OpenSWE-OSS 65 IDs...")
    with fs.open(V3_S3, "rb") as f:
        tbl = pq.read_table(f, columns=["SOURCE", "TASK_ID", "ENVIRONMENT", "ENVIRONMENT_FILES"])
    sources = tbl["SOURCE"].to_pylist()
    tids = tbl["TASK_ID"].to_pylist()
    envs = tbl["ENVIRONMENT"].to_pylist()
    efiles = tbl["ENVIRONMENT_FILES"].to_pylist()

    officerl_rows: list[tuple[str, dict[str, Any]]] = []
    openswe65_ids: list[str] = []
    for s, tid, e, ef in zip(sources, tids, envs, efiles):
        if tid.startswith("baidu_frontier_research_officerl_500:"):
            try:
                officerl_rows.append((tid, json.loads(ef) if ef else {}))
            except Exception:
                pass
        elif tid.startswith("openswe_oss:"):
            try:
                d = json.loads(e)
                if "continuumio/miniconda3" not in str(d.get("image", "")):
                    openswe65_ids.append(tid.split(":", 1)[1])
            except Exception:
                pass
    log.info("Found %d OfficeRL-500 rows and %d OpenSWE-OSS non-miniconda rows", len(officerl_rows), len(openswe65_ids))

    # 2. EnigmaDecrypt: ubuntu:22.04 + python3 + git + EnvCommons/EnigmaDecrypt repo baked in
    def build_enigma(rootfs: Path) -> None:
        chroot_exec(
            rootfs,
            "apt-get -o APT::Sandbox::User=root update -qq && apt-get -o APT::Sandbox::User=root install -y -qq --no-install-recommends python3 python3-pip git ca-certificates curl && "
            "rm -rf /var/lib/apt/lists/* && mkdir -p /workspace && "
            "git clone --depth 1 https://github.com/EnvCommons/EnigmaDecrypt.git /workspace/EnigmaDecrypt",
        )

    results["envcommons_enigmadecrypt"] = build_and_push_image(
        "seedtasks-enigmadecrypt",
        "docker.io/library/ubuntu:22.04",
        auth_path,
        mutate_fn=build_enigma,
        workdir="/workspace",
    )

    # 3. OfficeRL-500: python:3.12-slim + LibreOffice + Office Python libs + ALL 621 decoded seed files baked in
    def build_officerl(rootfs: Path) -> None:
        chroot_exec(
            rootfs,
            "apt-get -o APT::Sandbox::User=root update -qq && apt-get -o APT::Sandbox::User=root install -y -qq --no-install-recommends "
            "libreoffice-core libreoffice-writer libreoffice-calc libreoffice-impress "
            "poppler-utils fonts-dejavu-core ca-certificates && "
            "rm -rf /var/lib/apt/lists/* && "
            "pip install --no-cache-dir python-docx openpyxl python-pptx lxml pypdf Pillow",
        )
        seeds_root = rootfs / "opt" / "officerl" / "seeds"
        seeds_root.mkdir(parents=True, exist_ok=True)
        n_files = 0
        for tid, ef_map in officerl_rows:
            inst = tid.split(":", 1)[1] if ":" in tid else tid
            inst_dir = seeds_root / inst
            inst_dir.mkdir(parents=True, exist_ok=True)
            if isinstance(ef_map, dict):
                for rel_path, content in ef_map.items():
                    if not isinstance(content, str):
                        continue
                    fname = Path(rel_path).name
                    dst = inst_dir / fname
                    if content.startswith("base64:"):
                        dst.write_bytes(base64.b64decode(content[len("base64:"):]))
                    else:
                        dst.write_text(content, encoding="utf-8")
                    n_files += 1
        log.info("Baked %d OfficeRL seed files for %d tasks into /opt/officerl/seeds/", n_files, len(officerl_rows))

    results["baidu_frontier_research_officerl_500"] = build_and_push_image(
        "seedtasks-officerl",
        "docker.io/library/python:3.12-slim",
        auth_path,
        mutate_fn=build_officerl,
        workdir="/workspace",
    )

    # 4. SiliconGym: ubuntu:22.04 + iverilog + verilator + python3
    def build_silicon(rootfs: Path) -> None:
        chroot_exec(
            rootfs,
            "apt-get -o APT::Sandbox::User=root update -qq && apt-get -o APT::Sandbox::User=root install -y -qq --no-install-recommends "
            "iverilog verilator yosys python3 python3-pip build-essential ca-certificates && "
            "rm -rf /var/lib/apt/lists/*",
        )

    results["silicon_evol_silicongym_data"] = build_and_push_image(
        "seedtasks-silicongym",
        "docker.io/library/ubuntu:22.04",
        auth_path,
        mutate_fn=build_silicon,
        workdir="/workspace",
    )

    # 5. NeMo Litmus: python:3.12-slim + rdkit + scipy + numpy
    def build_litmus(rootfs: Path) -> None:
        chroot_exec(
            rootfs,
            "apt-get update -qq && apt-get install -y -qq --no-install-recommends libxrender1 libxext6 libexpat1 ca-certificates && "
            "rm -rf /var/lib/apt/lists/* && "
            "pip install --no-cache-dir rdkit numpy scipy pandas",
        )

    results["nvidia_nemotron_rl_litmus_bench_v0_3"] = build_and_push_image(
        "seedtasks-nemo-litmus",
        "docker.io/library/python:3.12-slim",
        auth_path,
        mutate_fn=build_litmus,
        workdir="/workspace",
    )

    # 6. NeMo Finance: python:3.12-slim + requests + pandas + sec_edgar CLI
    def build_finance(rootfs: Path) -> None:
        chroot_exec(
            rootfs,
            "pip install --no-cache-dir requests pandas numpy",
        )
        cli_p = rootfs / "usr" / "local" / "bin" / "sec_edgar"
        cli_p.parent.mkdir(parents=True, exist_ok=True)
        cli_p.write_text(SEC_EDGAR_CLI, encoding="utf-8")
        cli_p.chmod(0o755)

    results["nvidia_nemotron_rl_finance"] = build_and_push_image(
        "seedtasks-nemo-finance",
        "docker.io/library/python:3.12-slim",
        auth_path,
        mutate_fn=build_finance,
        workdir="/workspace",
    )

    # 7. DataWorld: quay.io/jupyter/scipy-notebook repacked with USER root (0:0) for Shellbox LOCAL
    results["zhanli_li_dataworld_train_2k_part1"] = build_and_push_image(
        "seedtasks-dataworld",
        "quay.io/jupyter/scipy-notebook:latest",
        auth_path,
        mutate_fn=None,
        set_root_user=True,
        workdir="/workspace",
    )

    # 8. Inspect the 65 OpenSWE-OSS non-miniconda rows in the upstream HF parquet and dump their specs
    log.info("Inspecting %d OpenSWE-OSS non-miniconda rows in %s ...", len(openswe65_ids), OPENSWE_REPO)
    needed = set(openswe65_ids)
    lp = hf_hub_download(OPENSWE_REPO, "tasks.parquet", revision=OPENSWE_REV, repo_type="dataset", token=hf_token)
    pf = pq.ParquetFile(lp)
    openswe65_specs: dict[str, Any] = {}
    for rg in range(pf.num_row_groups):
        if len(openswe65_specs) >= len(needed):
            break
        rt = pf.read_row_group(rg, columns=["path", "task_spec"])
        for p, s in zip(rt["path"].to_pylist(), rt["task_spec"].to_pylist()):
            if p in needed:
                spec = json.loads(s)
                files: dict[str, str] = {}
                for r in (spec.get("resources") or {}).get("verifier", []):
                    rp = r.get("path", "")
                    b64 = (r.get("source") or {}).get("content_base64") or ""
                    if b64 and (rp.endswith("Dockerfile") or rp.endswith(".sh") or rp.endswith(".yml") or rp.endswith(".yaml")):
                        files[rp] = base64.b64decode(b64).decode("utf-8", "replace")
                openswe65_specs[p] = {
                    "resource_paths": [r.get("path", "") for r in (spec.get("resources") or {}).get("verifier", [])],
                    "files": files,
                }
    log.info("Collected specs for %d/%d OpenSWE-OSS non-miniconda rows", len(openswe65_specs), len(needed))
    for k in list(openswe65_specs.keys())[:3]:
        log.info("Sample OpenSWE65 %s -> paths=%s", k, openswe65_specs[k]["resource_paths"])

    # Write results + openswe65 specs to S3
    with fs.open(f"{OUT_S3}/batch1_digests.json", "wb") as f:
        f.write(json.dumps(results, indent=2).encode("utf-8"))
    with fs.open(f"{OUT_S3}/openswe65_specs.json", "wb") as f:
        f.write(json.dumps(openswe65_specs, indent=2).encode("utf-8"))
    log.info("=== BATCH1_DONE ===")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
