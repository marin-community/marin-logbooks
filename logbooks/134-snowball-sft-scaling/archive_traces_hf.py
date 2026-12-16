# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Archive sealed #134 evaluation traces from Reno S3 to private Hugging Face dataset repos."""

import argparse
import hashlib
import io
import json
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from huggingface_hub import HfApi
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import require_secret

EXPERIMENT = StoragePath("s3://marin-rno2a/marin/experiments/sftscale134")
PHASE1_REPO = "open-athena/sftscale134-phase1-eval-traces"
PHASE2_REPO = "open-athena/sftscale134-phase2-eval-traces"
PHASE3_REPO = "open-athena/sftscale134-phase3-eval-traces"
PHASE1_DOSES = (1000, 3162, 10000, 31623, 94334)
PHASE3_COHORTS = (
    ("base", "evals-v1"),
    ("pooled", "evals-eos-v1"),
    ("pooled-n3162", "evals-eos-v1"),
    ("pooled-n10000", "evals-eos-v1"),
    ("pooled-n31623", "evals-eos-v1"),
    ("pooled-nmax", "evals-eos-v1"),
    ("deepswe", "evals-eos-v1"),
    ("deepswe-n3162", "evals-eos-v1"),
    ("deepswe-nmax", "evals-eos-v1"),
)
PHASE3_AGENTIC_BENCHMARKS = ("tb21", "swebench-pro", "swebench-science", "paperbench")
PHASE3_AGENTIC_MODELS = (
    "base",
    "pooled-n1000",
    "pooled-n3162",
    "pooled-n10000",
    "pooled-n31623",
    "pooled-nmax",
    "deepswe-n1000",
    "deepswe-n3162",
    "deepswe-nmax",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pack_s3_prefix(prefix: StoragePath, archive_path: Path, workers: int = 16) -> dict:
    """Download all files under an S3 prefix and pack them into a deterministic tar.gz."""
    prefix_str = str(prefix).rstrip("/") + "/"
    files = sorted(
        (dirpath / name for dirpath, _, filenames in prefix.walk() for name in filenames),
        key=str,
    )
    files = [p for p in files if str(p).startswith(prefix_str)]

    def fetch(p: StoragePath) -> tuple[str, bytes]:
        rel = str(p)[len(prefix_str) :]
        return rel, p.read_bytes()

    count = 0
    raw_bytes = 0
    with tarfile.open(archive_path, "w:gz", compresslevel=5) as tar:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for rel, data in pool.map(fetch, files):
                info = tarfile.TarInfo(name=rel)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
                count += 1
                raw_bytes += len(data)

    return {
        "source_s3": str(prefix),
        "file_count": count,
        "raw_bytes": raw_bytes,
        "archive_bytes": archive_path.stat().st_size,
        "sha256": sha256_file(archive_path),
    }


def upload_bytes(api: HfApi, repo_id: str, path_in_repo: str, data: bytes, message: str) -> None:
    api.upload_file(
        path_or_fileobj=io.BytesIO(data),
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=message,
    )


def ensure_repo(api: HfApi, repo_id: str) -> set[str]:
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
    return set(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))


def archive_phase1(api: HfApi, *, overwrite: bool = False) -> dict:
    existing = ensure_repo(api, PHASE1_REPO)
    manifest: dict = {
        "repo_id": PHASE1_REPO,
        "phase": "phase1",
        "issue": "https://github.com/marin-community/marin-logbooks/issues/134",
        "branch": "codex/134-snowball-sft-scaling",
        "archived_at": datetime.now(UTC).isoformat(),
        "seals": {},
        "archives": {},
    }

    # 1. Analysis artifacts
    for name in ("summary.json", "trial-scores.jsonl"):
        src = EXPERIMENT / f"analysis-eos-v1/{name}"
        if src.exists():
            data = src.read_bytes()
            dest = f"analysis-eos-v1/{name}"
            upload_bytes(api, PHASE1_REPO, dest, data, f"Archive Phase 1 EOS {name}")
            manifest["seals"][dest] = {
                "source_s3": str(src),
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }

    # 2. Collect all Phase 1 seals: n0 base, n1000..n94334 EOS, n1000..n94334 full TB2
    seal_specs = [("n0-base", EXPERIMENT / "evals/seals-v1/n0.json")]
    for dose in PHASE1_DOSES:
        seal_specs.append((f"n{dose}-eos", EXPERIMENT / f"evals-eos-v1/seals-v1/n{dose}.json"))
        seal_specs.append((f"n{dose}-tb2-full-eos", EXPERIMENT / f"evals-tb2-full-eos-v1/seals-v1/n{dose}.json"))

    with tempfile.TemporaryDirectory(prefix="sftscale134-hf-p1-") as tmp:
        tmp_dir = Path(tmp)
        for label, seal_path in seal_specs:
            if not seal_path.exists():
                print(f"Skipping missing seal {seal_path}", flush=True)
                continue
            seal_bytes = seal_path.read_bytes()
            seal = json.loads(seal_bytes)
            seal_dest = f"seals/{label}.json"
            upload_bytes(api, PHASE1_REPO, seal_dest, seal_bytes, f"Archive seal {label}")
            manifest["seals"][seal_dest] = {
                "source_s3": str(seal_path),
                "bytes": len(seal_bytes),
                "sha256": hashlib.sha256(seal_bytes).hexdigest(),
            }
            for bm, info in sorted(seal["benchmarks"].items()):
                lock_uri = info.get("lock")
                if not lock_uri:
                    continue
                job_dir = StoragePath(lock_uri).parent
                rel_dest = f"traces/{label}/{bm}.tar.gz"
                if rel_dest in existing and not overwrite:
                    print(f"Already archived {rel_dest}, skipping", flush=True)
                    manifest["archives"][rel_dest] = {"source_s3": str(job_dir), "status": "existing"}
                    continue
                local_tar = tmp_dir / f"{label}-{bm}.tar.gz"
                print(f"Packing {job_dir} -> {rel_dest}", flush=True)
                meta = pack_s3_prefix(job_dir, local_tar)
                api.upload_file(
                    path_or_fileobj=str(local_tar),
                    path_in_repo=rel_dest,
                    repo_id=PHASE1_REPO,
                    repo_type="dataset",
                    commit_message=f"Archive {label}/{bm} Harbor traces ({meta['file_count']} files)",
                )
                local_tar.unlink(missing_ok=True)
                manifest["archives"][rel_dest] = meta
                print(json.dumps({"uploaded": rel_dest, **meta}), flush=True)

    readme = (
        "# Snowball SFT Data-Scaling (#134) — Phase 1 Evaluation Traces\n\n"
        "Private archive of sealed Harbor evaluation traces (Terminus-2 v2.0.0, Daytona EVAL) for "
        "[marin-community/marin-logbooks#134](https://github.com/marin-community/marin-logbooks/issues/134).\n\n"
        "Includes:\n"
        "- `seals/` — immutable `#10197` score seals (`n0-base`, `n*-eos`, `n*-tb2-full-eos`).\n"
        "- `analysis-eos-v1/` — Phase 1 EOS-repaired scaling fit summary and normalized trial scores.\n"
        "- `traces/` — per-model, per-benchmark `.tar.gz` archives of authoritative Harbor job directories "
        "(`lock.json`, `result.json`, agent `trajectory*.json`, and verifier artifacts).\n"
        "- `MANIFEST.json` — SHA-256 digests, file counts, byte sizes, and Reno S3 source URIs.\n"
    )
    upload_bytes(api, PHASE1_REPO, "README.md", readme.encode(), "Update Phase 1 trace archive README")
    upload_bytes(
        api,
        PHASE1_REPO,
        "MANIFEST.json",
        (json.dumps(manifest, indent=2) + "\n").encode(),
        "Update Phase 1 trace archive MANIFEST.json",
    )
    commit_sha = api.repo_info(PHASE1_REPO, repo_type="dataset").sha
    result = {"repo_id": PHASE1_REPO, "revision": commit_sha, "archives": len(manifest["archives"])}
    print(json.dumps(result), flush=True)
    return result


def archive_phase3(api: HfApi, *, overwrite: bool = False) -> dict:
    existing = ensure_repo(api, PHASE3_REPO)
    manifest: dict = {
        "repo_id": PHASE3_REPO,
        "phase": "phase3",
        "issue": "https://github.com/marin-community/marin-logbooks/issues/134",
        "branch": "codex/134-snowball-sft-scaling",
        "archived_at": datetime.now(UTC).isoformat(),
        "seals": {},
        "archives": {},
    }
    with tempfile.TemporaryDirectory(prefix="sftscale134-hf-p3-") as tmp:
        tmp_dir = Path(tmp)
        for suite in ("healthbench", "imo"):
            for cohort, records_dir in PHASE3_COHORTS:
                root = EXPERIMENT / f"phase3-v1/{records_dir}/{suite}/{cohort}"
                seal_path = root / "seal.json"
                if not seal_path.exists():
                    continue
                seal_bytes = seal_path.read_bytes()
                seal_dest = f"seals/{suite}/{cohort}.json"
                upload_bytes(api, PHASE3_REPO, seal_dest, seal_bytes, f"Archive Phase 3 {suite}/{cohort} seal")
                manifest["seals"][seal_dest] = {
                    "source_s3": str(seal_path),
                    "bytes": len(seal_bytes),
                    "sha256": hashlib.sha256(seal_bytes).hexdigest(),
                }
                rel_dest = f"traces/{suite}/{cohort}.tar.gz"
                if rel_dest in existing and not overwrite:
                    print(f"Already archived {rel_dest}, skipping", flush=True)
                    manifest["archives"][rel_dest] = {"source_s3": str(root / "trials"), "status": "existing"}
                    continue
                local_tar = tmp_dir / f"{suite}-{cohort}.tar.gz"
                print(f"Packing {root / 'trials'} -> {rel_dest}", flush=True)
                meta = pack_s3_prefix(root / "trials", local_tar)
                api.upload_file(
                    path_or_fileobj=str(local_tar),
                    path_in_repo=rel_dest,
                    repo_id=PHASE3_REPO,
                    repo_type="dataset",
                    commit_message=f"Archive Phase 3 {suite}/{cohort} traces ({meta['file_count']} files)",
                )
                local_tar.unlink(missing_ok=True)
                manifest["archives"][rel_dest] = meta
                print(json.dumps({"uploaded": rel_dest, **meta}), flush=True)

        for bench in PHASE3_AGENTIC_BENCHMARKS:
            for model in PHASE3_AGENTIC_MODELS:
                root = EXPERIMENT / f"phase3-v1/evals-agentic-v2/{bench}/{model}"
                seal_path = root / "seal.json"
                if not seal_path.exists():
                    continue
                seal_bytes = seal_path.read_bytes()
                seal_dest = f"seals/{bench}/{model}.json"
                upload_bytes(api, PHASE3_REPO, seal_dest, seal_bytes, f"Archive Phase 3 {bench}/{model} seal")
                manifest["seals"][seal_dest] = {
                    "source_s3": str(seal_path),
                    "bytes": len(seal_bytes),
                    "sha256": hashlib.sha256(seal_bytes).hexdigest(),
                }
                rel_dest = f"traces/{bench}/{model}.tar.gz"
                if rel_dest in existing and not overwrite:
                    print(f"Already archived {rel_dest}, skipping", flush=True)
                    manifest["archives"][rel_dest] = {"source_s3": str(root), "status": "existing"}
                    continue
                local_tar = tmp_dir / f"{bench}-{model}.tar.gz"
                print(f"Packing {root} -> {rel_dest}", flush=True)
                meta = pack_s3_prefix(root, local_tar)
                api.upload_file(
                    path_or_fileobj=str(local_tar),
                    path_in_repo=rel_dest,
                    repo_id=PHASE3_REPO,
                    repo_type="dataset",
                    commit_message=f"Archive Phase 3 {bench}/{model} traces ({meta['file_count']} files)",
                )
                local_tar.unlink(missing_ok=True)
                manifest["archives"][rel_dest] = meta
                print(json.dumps({"uploaded": rel_dest, **meta}), flush=True)

    readme = (
        "# Snowball SFT Data-Scaling (#134) — Phase 3 Evaluation Traces\n\n"
        "Private archive of sealed IMO-AnswerBench, IMO-ProofBench, HealthBench, Terminal-Bench 2.1, "
        "SWE-bench Science, SWE-bench Pro V2 (including 77-task Alpine repair), and PaperBench Code-Dev "
        "evaluation traces for "
        "[marin-community/marin-logbooks#134](https://github.com/marin-community/marin-logbooks/issues/134).\n"
    )
    upload_bytes(api, PHASE3_REPO, "README.md", readme.encode(), "Update Phase 3 trace archive README")
    upload_bytes(
        api,
        PHASE3_REPO,
        "MANIFEST.json",
        (json.dumps(manifest, indent=2) + "\n").encode(),
        "Update Phase 3 trace archive MANIFEST.json",
    )
    commit_sha = api.repo_info(PHASE3_REPO, repo_type="dataset").sha
    result = {"repo_id": PHASE3_REPO, "revision": commit_sha, "archives": len(manifest["archives"])}
    print(json.dumps(result), flush=True)
    return result


def archive_phase2(api: HfApi, *, overwrite: bool = False) -> dict:
    existing = ensure_repo(api, PHASE2_REPO)
    v4_root = EXPERIMENT / "phase2-v1/evals-transport-v4"
    summary_path = v4_root / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Phase 2 summary not yet sealed: {summary_path}")
    manifest: dict = {
        "repo_id": PHASE2_REPO,
        "phase": "phase2",
        "issue": "https://github.com/marin-community/marin-logbooks/issues/134",
        "branch": "codex/134-snowball-sft-scaling",
        "archived_at": datetime.now(UTC).isoformat(),
        "seals": {},
        "archives": {},
    }
    summary_bytes = summary_path.read_bytes()
    upload_bytes(api, PHASE2_REPO, "summary.json", summary_bytes, "Archive Phase 2 paired summary.json")
    manifest["seals"]["summary.json"] = {
        "source_s3": str(summary_path),
        "bytes": len(summary_bytes),
        "sha256": hashlib.sha256(summary_bytes).hexdigest(),
    }
    summary = json.loads(summary_bytes)
    with tempfile.TemporaryDirectory(prefix="sftscale134-hf-p2-") as tmp:
        tmp_dir = Path(tmp)
        for arm in ("base", "sft"):
            seal_path = v4_root / f"seals-v1/{arm}.json"
            if seal_path.exists():
                sb = seal_path.read_bytes()
                upload_bytes(api, PHASE2_REPO, f"seals/{arm}.json", sb, f"Archive Phase 2 {arm} seal")
                manifest["seals"][f"seals/{arm}.json"] = {
                    "source_s3": str(seal_path),
                    "bytes": len(sb),
                    "sha256": hashlib.sha256(sb).hexdigest(),
                }
            lock_uri = summary["coverage"][arm].get("lock")
            if not lock_uri:
                continue
            job_dir = StoragePath(lock_uri).parent
            rel_dest = f"traces/{arm}.tar.gz"
            if rel_dest in existing and not overwrite:
                manifest["archives"][rel_dest] = {"source_s3": str(job_dir), "status": "existing"}
                continue
            local_tar = tmp_dir / f"{arm}.tar.gz"
            meta = pack_s3_prefix(job_dir, local_tar)
            api.upload_file(
                path_or_fileobj=str(local_tar),
                path_in_repo=rel_dest,
                repo_id=PHASE2_REPO,
                repo_type="dataset",
                commit_message=f"Archive Phase 2 {arm} Harbor traces ({meta['file_count']} files)",
            )
            local_tar.unlink(missing_ok=True)
            manifest["archives"][rel_dest] = meta
    readme = (
        "# Snowball SFT Data-Scaling (#134) — Phase 2 Evaluation Traces\n\n"
        "Private archive of sealed September Snowball base & SFT MiniSweAgent SWE-bench Verified traces for "
        "[marin-community/marin-logbooks#134](https://github.com/marin-community/marin-logbooks/issues/134).\n"
    )
    upload_bytes(api, PHASE2_REPO, "README.md", readme.encode(), "Update Phase 2 trace archive README")
    upload_bytes(
        api,
        PHASE2_REPO,
        "MANIFEST.json",
        (json.dumps(manifest, indent=2) + "\n").encode(),
        "Update Phase 2 trace archive MANIFEST.json",
    )
    commit_sha = api.repo_info(PHASE2_REPO, repo_type="dataset").sha
    result = {"repo_id": PHASE2_REPO, "revision": commit_sha, "archives": len(manifest["archives"])}
    print(json.dumps(result), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phases", nargs="+", choices=("phase1", "phase2", "phase3"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    configure_coreweave_s3()
    api = HfApi(token=require_secret("HF_TOKEN"))
    dispatch = {"phase1": archive_phase1, "phase2": archive_phase2, "phase3": archive_phase3}
    for phase in args.phases:
        dispatch[phase](api, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
