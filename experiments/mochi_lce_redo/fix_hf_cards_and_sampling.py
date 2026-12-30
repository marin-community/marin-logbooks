# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Follow-up HF Hub card, LICENSE, and sampling-default remediation for COORD-1830.

Brings all 27 open-athena/* repositories touched during COORD-1830 into full compliance
with the upload-hf-model policy (OpenMDW 1.1 LICENSE + metadata, exact research-artifact
warning, exact responsible-use paragraph, and Marin sampling defaults in
generation_config.json). Never modifies model weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import fsspec
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.secrets import get_secret

RESEARCH_ARTIFACT_WARNING = (
    "Research artifact. This model has not been properly tested or evaluated and is not "
    "necessarily secure. Use at your own risk in production settings."
)
RESPONSIBLE_USE_PARAGRAPH = (
    "We release our tools to the public with the intent that they are used safely, ethically, "
    "and responsibly. They are meant to contribute to the public's understanding of science, "
    "and aid in its advancement. By using this Marin model, you agree to comply with all "
    "applicable law."
)

LICENSE_SOURCE_REPO = "open-athena/Marin-Mochi-535B-A23B"
LICENSE_SOURCE_REV = "main"

SNOWBALL_BASE_REPOS = (
    "open-athena/snowball-67b-a2b-base-262k-qk157",
    "open-athena/snowball-67b-a2b-base-262k-qk175",
    "open-athena/snowball-67b-a2b-base-262k-qk175-skew2",
    "open-athena/snowball-67b-a2b-base-262k-qk175-skew4",
    "open-athena/snowball-67b-a2b-base-262k-qk175-skew8",
)

SNOWBALL_MATH_RL_REPOS = (
    "open-athena/Snowball-67B-A2B-Math-RL-E1-ctx8k-p8-Step5",
    "open-athena/Snowball-67B-A2B-Math-RL-E2-Unreg-Step20",
    "open-athena/Snowball-67B-A2B-Math-RL-E6-Repro-Step20",
    "open-athena/Snowball-67B-A2B-Math-RL-E6-Step20-Repaired",
    "open-athena/Snowball-67B-A2B-Math-RL-E11-Step24",
    "open-athena/Snowball-67B-A2B-Math-RL-E12-Step8",
    "open-athena/Snowball-67B-A2B-Math-RL-E13-Step8",
    "open-athena/Snowball-67B-A2B-Math-RL-E14-Step16",
    "open-athena/Snowball-67B-A2B-Math-RL-E15-Step20-Repaired",
    "open-athena/Snowball-67B-A2B-Math-RL-E17a-Step16",
    "open-athena/Snowball-67B-A2B-Math-RL-E17b1-Step20-Repaired",
    "open-athena/Snowball-67B-A2B-Math-RL-E17b2-Step20-Repaired",
    "open-athena/Snowball-67B-A2B-Math-RL-E17d-Step8-Repaired",
    "open-athena/Snowball-67B-A2B-Math-RL-E17f-Step16",
    "open-athena/Snowball-67B-A2B-Math-RL-E18-Step8",
    "open-athena/Snowball-67B-A2B-Math-RL-Hero-v3g-Step12",
    "open-athena/Snowball-67B-A2B-Math-RL-Hero-v3i-Step8",
)

SNOWBALL_INTERMEDIATE_REPO = "open-athena/snowball-intermediate"
SNOWBALL_INTERMEDIATE_BRANCHES = ("main", "step-3000", "step-9000", "step-18000", "step-39000")

SNOWFLAKE_BASE_REPOS = (
    "open-athena/Snowflake-d512-Base-262K-2026.10.19",
    "open-athena/Snowflake-d768-Base-262K-2026.10.19",
    "open-athena/Snowflake-d1024-Base-262K-2026.10.19",
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_write_token() -> str:
    token = get_secret("HF_RESTRICTED_WRITE_TOKEN") or get_secret("HF_TOKEN")
    if not token:
        raise RuntimeError("Missing HF_RESTRICTED_WRITE_TOKEN / HF_TOKEN")
    return token


def _ensure_yaml_openmdw(readme: str) -> str:
    """Ensure YAML frontmatter exists and sets `license: openmdw-1.1`."""
    if readme.startswith("---\n"):
        end = readme.find("\n---", 4)
        if end != -1:
            header = readme[4:end]
            rest = readme[end + 4 :]
            if re.search(r"^license:\s*.*$", header, flags=re.MULTILINE):
                header = re.sub(
                    r"^license:\s*.*$",
                    "license: openmdw-1.1",
                    header,
                    count=1,
                    flags=re.MULTILINE,
                )
            else:
                header = "license: openmdw-1.1\n" + header
            return f"---\n{header}\n---{rest}"
    return "---\nlicense: openmdw-1.1\n---\n\n" + readme.lstrip("\n")


def _ensure_required_paragraphs(readme: str) -> str:
    """Ensure both required model-card paragraphs appear once without duplication."""
    out = readme.rstrip()
    if RESEARCH_ARTIFACT_WARNING not in out:
        if RESPONSIBLE_USE_PARAGRAPH in out:
            out = out.replace(
                RESPONSIBLE_USE_PARAGRAPH,
                f"{RESEARCH_ARTIFACT_WARNING}\n\n{RESPONSIBLE_USE_PARAGRAPH}",
                1,
            )
        else:
            out = f"{out}\n\n{RESEARCH_ARTIFACT_WARNING}"
    if RESPONSIBLE_USE_PARAGRAPH not in out:
        out = f"{out}\n\n{RESPONSIBLE_USE_PARAGRAPH}"
    return out + "\n"


def _build_intermediate_readme(branch: str) -> str:
    title = (
        "# Snowball 67B-A2B Intermediate Checkpoints"
        if branch == "main"
        else f"# Snowball 67B-A2B Intermediate Checkpoint (`{branch}`)"
    )
    body = (
        f"---\nlicense: openmdw-1.1\ntags:\n- marin\n- snowball\n- moe\n- base-model\n---\n\n"
        f"{title}\n\n"
        f"Intermediate pretraining checkpoint (`{branch}`) from the Marin Snowball 67B-A2B base model run.\n\n"
        f"{RESEARCH_ARTIFACT_WARNING}\n\n"
        f"{RESPONSIBLE_USE_PARAGRAPH}\n"
    )
    return body


def _commit_ops(
    api: HfApi,
    *,
    repo_id: str,
    branch: str,
    ops: list[CommitOperationAdd],
    message: str,
    dry_run: bool,
) -> dict[str, Any]:
    info = api.repo_info(repo_id=repo_id, revision=branch, repo_type="model")
    before_commit = info.sha
    written = [op.path_in_repo for op in ops]
    after_sha256 = {
        op.path_in_repo: _sha256(op.path_or_fileobj)
        for op in ops
        if isinstance(op.path_or_fileobj, bytes)
    }
    if dry_run:
        return {
            "repo_id": repo_id,
            "branch": branch,
            "before_commit": before_commit,
            "after_commit": None,
            "written": written,
            "after_sha256": after_sha256,
            "dry_run": True,
        }
    commit = api.create_commit(
        repo_id=repo_id,
        repo_type="model",
        revision=branch,
        operations=ops,
        commit_message=message,
    )
    time.sleep(0.5)
    return {
        "repo_id": repo_id,
        "branch": branch,
        "before_commit": before_commit,
        "after_commit": commit.oid,
        "written": written,
        "after_sha256": after_sha256,
    }


def _verify_all_87(api: HfApi, token: str, manifest_uri: str) -> dict[str, Any]:
    with fsspec.open(manifest_uri, "r") as f:
        manifest = json.load(f)
    committed = [r for r in manifest.get("hf_applied", []) if r.get("after_commit")]
    summary: Counter[str] = Counter()
    failures: list[dict[str, Any]] = []
    for r in committed:
        repo = r["repo_id"]
        br = r["branch"]
        files = set(api.list_repo_files(repo_id=repo, revision=br, repo_type="model"))
        issues: list[str] = []
        if "generation_config.json" not in files:
            issues.append("no_gc")
        else:
            gc = json.loads(
                Path(
                    hf_hub_download(repo_id=repo, filename="generation_config.json", revision=br, token=token)
                ).read_bytes()
            )
            eos = gc.get("eos_token_id")
            if not (
                isinstance(eos, list)
                and 128009 in eos
                and gc.get("do_sample") is True
                and gc.get("temperature") == 0.6
                and gc.get("top_p") == 0.95
            ):
                issues.append(f"gc_bad({gc})")
        if "README.md" not in files:
            issues.append("no_README")
        else:
            txt = Path(hf_hub_download(repo_id=repo, filename="README.md", revision=br, token=token)).read_text()
            if "license: openmdw-1.1" not in txt.lower():
                issues.append("no_openmdw_meta")
            if txt.count(RESEARCH_ARTIFACT_WARNING) != 1:
                issues.append(f"warn_count={txt.count(RESEARCH_ARTIFACT_WARNING)}")
            if txt.count(RESPONSIBLE_USE_PARAGRAPH) != 1:
                issues.append(f"resp_count={txt.count(RESPONSIBLE_USE_PARAGRAPH)}")
        if "LICENSE" not in files:
            issues.append("no_LICENSE")
        else:
            ltxt = Path(hf_hub_download(repo_id=repo, filename="LICENSE", revision=br, token=token)).read_text()
            if "OPENMDW" not in ltxt.upper():
                issues.append("lic_not_openmdw")
        if issues:
            summary["fail"] += 1
            failures.append({"repo_id": repo, "branch": br, "issues": issues})
        else:
            summary["all_ok"] += 1
    return {"checked": len(committed), "summary": dict(summary), "failures": failures}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Commit updates to HF Hub")
    parser.add_argument(
        "--prev-manifest",
        default="s3://marin-us-east-02a/marin/users/benfeuer/mochi-lce-redo/coord1830-fix-hf-write-v2.json",
    )
    parser.add_argument("--output-uri", default="")
    args = parser.parse_args()

    configure_coreweave_s3()
    token = _load_write_token()
    api = HfApi(token=token)
    dry_run = not args.apply

    license_path = hf_hub_download(
        repo_id=LICENSE_SOURCE_REPO, filename="LICENSE", revision=LICENSE_SOURCE_REV, token=token
    )
    openmdw_license_bytes = Path(license_path).read_bytes()
    assert b"OpenMDW" in openmdw_license_bytes or b"OPENMDW" in openmdw_license_bytes.upper()
    print(f"Loaded OpenMDW-1.1 LICENSE ({len(openmdw_license_bytes)} bytes, sha256={_sha256(openmdw_license_bytes)})")

    results: list[dict[str, Any]] = []

    # 1. snowball-67b-a2b-base-262k-* (5): warning only
    for repo in SNOWBALL_BASE_REPOS:
        p = hf_hub_download(repo_id=repo, filename="README.md", revision="main", token=token)
        old_txt = Path(p).read_text()
        new_txt = _ensure_required_paragraphs(old_txt)
        ops = [CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=new_txt.encode("utf-8"))]
        rec = _commit_ops(
            api,
            repo_id=repo,
            branch="main",
            ops=ops,
            message="Add required research-artifact warning paragraph to model card",
            dry_run=dry_run,
        )
        results.append(rec)
        print(f"BASE {repo}@main: {rec['before_commit'][:12]} -> {str(rec['after_commit'])[:12]} {rec['written']}")

    # 2. Snowball-67B-A2B-Math-RL-* (17): license: openmdw-1.1, LICENSE, and warning
    for repo in SNOWBALL_MATH_RL_REPOS:
        p = hf_hub_download(repo_id=repo, filename="README.md", revision="main", token=token)
        old_txt = Path(p).read_text()
        new_txt = _ensure_required_paragraphs(_ensure_yaml_openmdw(old_txt))
        ops = [
            CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=new_txt.encode("utf-8")),
            CommitOperationAdd(path_in_repo="LICENSE", path_or_fileobj=openmdw_license_bytes),
        ]
        rec = _commit_ops(
            api,
            repo_id=repo,
            branch="main",
            ops=ops,
            message="Add OpenMDW 1.1 license and required research-artifact warning to model card",
            dry_run=dry_run,
        )
        results.append(rec)
        print(f"MATH_RL {repo}@main: {rec['before_commit'][:12]} -> {str(rec['after_commit'])[:12]} {rec['written']}")

    # 3. snowball-intermediate (main + 4 step branches): README.md + LICENSE
    for br in SNOWBALL_INTERMEDIATE_BRANCHES:
        new_txt = _build_intermediate_readme(br)
        ops = [
            CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=new_txt.encode("utf-8")),
            CommitOperationAdd(path_in_repo="LICENSE", path_or_fileobj=openmdw_license_bytes),
        ]
        rec = _commit_ops(
            api,
            repo_id=SNOWBALL_INTERMEDIATE_REPO,
            branch=br,
            ops=ops,
            message="Add OpenMDW 1.1 LICENSE and compliant model card README.md",
            dry_run=dry_run,
        )
        results.append(rec)
        print(
            f"INTERMEDIATE {SNOWBALL_INTERMEDIATE_REPO}@{br}: "
            f"{rec['before_commit'][:12]} -> {str(rec['after_commit'])[:12]} {rec['written']}"
        )

    # 4. Snowflake-d{512,768,1024}-Base-262K-2026.10.19 (3): add sampling defaults to generation_config.json
    for repo in SNOWFLAKE_BASE_REPOS:
        p = hf_hub_download(repo_id=repo, filename="generation_config.json", revision="main", token=token)
        gc = json.loads(Path(p).read_bytes())
        gc["do_sample"] = True
        gc["temperature"] = 0.6
        gc["top_p"] = 0.95
        new_gc_bytes = (json.dumps(gc, indent=2, sort_keys=True) + "\n").encode("utf-8")
        ops = [CommitOperationAdd(path_in_repo="generation_config.json", path_or_fileobj=new_gc_bytes)]
        rec = _commit_ops(
            api,
            repo_id=repo,
            branch="main",
            ops=ops,
            message="Add Marin sampling defaults (do_sample, temperature=0.6, top_p=0.95) to generation_config.json",
            dry_run=dry_run,
        )
        results.append(rec)
        print(f"SNOWFLAKE {repo}@main: {rec['before_commit'][:12]} -> {str(rec['after_commit'])[:12]} {rec['written']}")

    verify = _verify_all_87(api, token, args.prev_manifest) if not dry_run else None
    report = {
        "applied_count": len(results),
        "openmdw_license_sha256": _sha256(openmdw_license_bytes),
        "commits": results,
        "verify_all_87": verify,
    }
    if args.output_uri:
        with fsspec.open(args.output_uri, "w") as f:
            json.dump(report, f, indent=2, sort_keys=True)
        print(f"Wrote manifest to {args.output_uri}")
    if verify is not None:
        print("VERIFY_ALL_87:", json.dumps(verify, sort_keys=True))


if __name__ == "__main__":
    main()
