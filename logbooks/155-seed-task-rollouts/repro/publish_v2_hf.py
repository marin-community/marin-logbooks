#!/usr/bin/env python3
"""Upload 20261217-v2 seed_tasks.parquet, manifest.json, manifest.csv, and full v2 README.md
(with 13-column dataset_info/configs, per-source table incl. env coverage & live-check status,
1-sentence descriptions, and 2 pretty-printed sample rows per source) to private HF repo."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import textwrap
from collections import Counter, defaultdict
from pathlib import Path

import fsspec
import pyarrow.parquet as pq
from huggingface_hub import HfApi

from build_readme_and_upload import DESCRIPTIONS, REPO_ID, TASK_CUT_CHARS, get_token, safe_fence, wrap_and_cut_task


def parse_board(board_path: Path) -> dict[str, tuple[str, str]]:
    res: dict[str, tuple[str, str]] = {}
    if not board_path.is_file():
        return res
    for line in board_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("| ") and not line.startswith("| slug ") and not line.startswith("| ---"):
            p = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(p) >= 6:
                res[p[0]] = (p[4], p[5])
    return res


def main() -> None:
    s3_v2_prefix = sys.argv[1].rstrip("/")
    board_path = Path(sys.argv[2])
    board = parse_board(board_path)

    fs, root = fsspec.core.url_to_fs(s3_v2_prefix)
    root = root.rstrip("/")
    manifest = json.loads(fs.cat_file(f"{root}/manifest.json").decode("utf-8"))

    # Attach live-check state/cause from SOURCES-BOARD.md into manifest.json
    for m in manifest:
        st, cause = board.get(m["slug"], ("", ""))
        if st:
            m["livecheck_state"] = st
            m["livecheck_cause"] = cause

    with tempfile.TemporaryDirectory(prefix="v2_hf_pub_") as td:
        td_path = Path(td)
        local_pq = td_path / "seed_tasks.parquet"
        local_mj = td_path / "manifest.json"
        local_mc = td_path / "manifest.csv"

        fs.get_file(f"{root}/seed_tasks.parquet", str(local_pq))
        fs.get_file(f"{root}/manifest.csv", str(local_mc))
        local_mj.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        # Also persist enriched manifest.json back to S3 v2
        fs.put_file(str(local_mj), f"{root}/manifest.json")

        pq_bytes = local_pq.stat().st_size
        tbl = pq.read_table(local_pq)
        num_rows = tbl.num_rows
        nbytes = tbl.nbytes

        src_col = tbl["SOURCE"].to_pylist()
        har_col = tbl["HARNESS"].to_pylist()
        back_col = tbl["BACKEND"].to_pylist()
        env_col = tbl["ENVIRONMENT"].to_pylist()
        harness_by_source: dict[str, Counter] = defaultdict(Counter)
        kept_by_source: Counter = Counter()
        env_ok_by_source: Counter = Counter()
        sample_indices: dict[str, list[int]] = defaultdict(list)
        agentic_rows = 0
        pi_total = 0
        oc_total = 0

        for idx, (s, h, b, e) in enumerate(zip(src_col, har_col, back_col, env_col)):
            kept_by_source[s] += 1
            harness_by_source[s][h] += 1
            if b == "daytona:data":
                agentic_rows += 1
                if h == "pi":
                    pi_total += 1
                elif h == "opencode":
                    oc_total += 1
                if e and '"type": "missing"' not in e:
                    env_ok_by_source[s] += 1
            if len(sample_indices[s]) < 2:
                sample_indices[s].append(idx)

        non_agentic_rows = num_rows - agentic_rows

        # Sync live counts back into manifest.json & manifest.csv
        manifest = [m for m in manifest if m.get("source") or m.get("kept", 0) > 0]
        for m in manifest:
            if not m.get("source"):
                m["source"] = m["slug"]
            if m.get("status") != "skipped":
                s = m["source"]
                m["kept_rows"] = kept_by_source.get(s, m.get("kept", 0))
                if m.get("agentic"):
                    m["env_rows"] = env_ok_by_source.get(s, 0)
        local_mj.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        fs.put_file(str(local_mj), f"{root}/manifest.json")
        import csv as _csv
        fnames = list(manifest[0].keys())
        for m in manifest:
            for k in m:
                if k not in fnames:
                    fnames.append(k)
        with open(local_mc, "w", newline="", encoding="utf-8") as cf:
            w = _csv.DictWriter(cf, fieldnames=fnames)
            w.writeheader()
            for m in manifest:
                w.writerow(m)
        fs.put_file(str(local_mc), f"{root}/manifest.csv")

        all_sample_idxs = sorted({i for idxs in sample_indices.values() for i in idxs})
        idx_to_row = {orig_i: {c: tbl[c][orig_i].as_py() for c in tbl.column_names} for orig_i in all_sample_idxs}

        cols = [
            "TASK", "SOURCE", "MODEL", "HARNESS", "RESPONSE", "GRADER", "LICENSE",
            "TASK_ID", "BACKEND", "REVISION", "ENVIRONMENT", "ENVIRONMENT_FILES", "WORKDIR",
        ]
        lines = [
            "---",
            "pretty_name: Seed Tasks for Frontier Open-Model Rollouts (2026-12-17 v4)",
            "dataset_info:",
            "  features:",
        ]
        for c in cols:
            lines.append(f"    - name: {c}")
            lines.append("      dtype: string")
        lines.extend([
            "  splits:",
            "    - name: train",
            f"      num_bytes: {nbytes}",
            f"      num_examples: {num_rows}",
            f"  download_size: {pq_bytes}",
            f"  dataset_size: {nbytes}",
            "configs:",
            "  - config_name: default",
            "    data_files:",
            "      - split: train",
            "        path: data/seed_tasks.parquet",
            "---",
            "",
            "# Seed Tasks for Frontier Open-Model Rollouts (`20261217-v2`)",
            "",
            f"Unified seed-task parquet (`20261217-v2`) containing **{num_rows:,} rows** across **67 included sources** "
            "(plus 1 skipped gated source, `WebUniverse-NSL/WebUniverse-Env`, authorized by the user), with declarative "
            "Daytona `ENVIRONMENT`, `ENVIRONMENT_FILES`, and `WORKDIR` columns for agentic rows (`20261217-v1` is preserved in S3).",
            "",
            "- **Schema**: `" + " | ".join(cols) + "`",
            f"- **Agentic rows (`BACKEND=\"daytona:data\"`)**: **{agentic_rows:,}** (`pi`: {pi_total:,} / `opencode`: {oc_total:,}; seeded 50/50 random)",
            f"- **Non-agentic rows (`BACKEND=\"\"`, `HARNESS=\"\"`)**: **{non_agentic_rows:,}**",
            "- **Fuzzed eval benchmarks**: **1,622** rows across 7 eval sources generated blind and decontaminated via `rdolmedo/synth-data@d1498ae96e77276766eb06f653e2a4a7b3d4d9ef` (zero original eval items included)",
            "- **Subsetting & Seeding**: Master seed `20261217`; large sources capped to 5,000 seeded random rows; `MODEL` and `RESPONSE` empty (`\"\"`); SFT sources contain tasks only.",
            "- **Row Count Delta (v1: 247,448 -> v2: 238,452)**: 8,996 rows removed across 2 sources (0 rows removed from any other source; all UNFIXABLE sources remain intact): (1) `harness_hub_ultracyber`: 4,331 imageless rows from upstream `data/train.jsonl` dropped, retaining 669 digest-pinned public Docker Hub rows; (2) `goedel_v3` rows were rebuilt: the frozen Lean theorem is in `TASK` for every row that carried one (335 rows); 4,665 rows without any statement were dropped.",
            "- **Machine-readable manifest**: See `manifest.json` and `manifest.csv`.",
            "",
            "## Per-Source Summary (Counts, Environments & Live-Check Status)",
            "",
            "| # | Source | Kept / Total | Agentic | Harness Split | Env Rows | License | Live-Check |",
            "|---:|---|---:|:---:|---|---:|---|---|",
        ])

        for i, m in enumerate(manifest, 1):
            src_name = m["source"]
            kept = m.get("kept_rows", 0)
            total = m.get("total_rows", 0)
            agentic = "yes" if m.get("agentic") else "no"
            hc = harness_by_source.get(src_name, Counter())
            if m.get("status") == "skipped":
                h_str = "skipped"
                env_str = "skipped"
            elif m.get("agentic"):
                h_str = f"pi: {hc.get('pi', 0):,} / opencode: {hc.get('opencode', 0):,}"
                env_str = f"{m.get('env_rows', 0):,}/{kept:,}"
            else:
                h_str = "none"
                env_str = "n/a"
            lic = str(m.get("license", "undeclared")).replace("|", "/")
            lc_st = m.get("livecheck_state", "PENDING")
            lines.append(f"| {i} | `{src_name}` | {kept:,} / {total:,} | {agentic} | {h_str} | {env_str} | `{lic}` | {lc_st} |")

        lines.extend([
            "",
            "## Source Descriptions & Sample Rows",
            "",
            f"Each source below includes a one-sentence description, environment/live-check notes, and 2 pretty-printed sample rows "
            f"(`TASK` wrapped at 100 chars and cut at ~{TASK_CUT_CHARS:,} chars with a truncation note; all other fields shown in full).",
            "",
        ])

        for i, m in enumerate(manifest, 1):
            slug = m["slug"]
            src_name = m["source"]
            desc = DESCRIPTIONS.get(slug, f"Tasks from `{m.get('repo', m.get('source', slug))}` at pinned revision `{str(m.get('revision', ''))[:12]}`.")
            kept = m.get("kept_rows", 0)
            total = m.get("total_rows", 0)
            lines.append(f"### {i}. `{src_name}`")
            lines.append("")
            lines.append(desc)
            if m.get("livecheck_state"):
                lines.append(f"- **Live-check ({m['livecheck_state']})**: {m.get('livecheck_cause', '')}")
            if m.get("agentic") and m.get("status") != "skipped":
                lines.append(f"- **Environment**: {m.get('env_pullable_summary', '')}")
            lines.append("")
            if m.get("status") == "skipped":
                lines.append(f"*Skipped ({m.get('notes', 'gated')}); 0 rows in parquet.*")
                lines.append("")
                continue

            for s_num, orig_idx in enumerate(sample_indices.get(src_name, []), 1):
                row = idx_to_row[orig_idx]
                task_display = wrap_and_cut_task(row["TASK"])
                meta_lines = [
                    f"SOURCE:            {row['SOURCE']}",
                    f"TASK_ID:           {row['TASK_ID']}",
                    f"MODEL:             {row['MODEL']!r}",
                    f"HARNESS:           {row['HARNESS']!r}",
                    f"RESPONSE:          {row['RESPONSE']!r}",
                    f"BACKEND:           {row['BACKEND']!r}",
                    f"LICENSE:           {row['LICENSE']}",
                    f"REVISION:          {row['REVISION']}",
                    f"GRADER:            {row['GRADER']}",
                    f"WORKDIR:           {row['WORKDIR']!r}",
                    f"ENVIRONMENT:       {row['ENVIRONMENT']}",
                    f"ENVIRONMENT_FILES: {row['ENVIRONMENT_FILES']}",
                ]
                block = "\n".join(meta_lines) + "\n\n--- TASK ---\n" + task_display
                fence = safe_fence(block)
                lines.append(f"**Sample {s_num}** (row {orig_idx:,} of {num_rows:,}; source kept {kept:,}/{total:,}):")
                lines.append("")
                lines.append(f"{fence}text")
                lines.append(block)
                lines.append(fence)
                lines.append("")

        readme_text = "\n".join(lines)
        readme_path = td_path / "README.md"
        readme_path.write_text(readme_text, encoding="utf-8")
        print(f"Generated v2 README.md: {len(readme_text):,} chars")

        token = get_token()
        api = HfApi(token=token)
        info_pre = api.dataset_info(REPO_ID)
        assert info_pre.private is True, f"Refusing upload: {REPO_ID} is NOT private"

        for local_p, repo_p in [
            (local_pq, "data/seed_tasks.parquet"),
            (local_mj, "manifest.json"),
            (local_mc, "manifest.csv"),
            (readme_path, "README.md"),
        ]:
            api.upload_file(
                path_or_fileobj=str(local_p),
                path_in_repo=repo_p,
                repo_id=REPO_ID,
                repo_type="dataset",
                commit_message=f"Publish 20261217-v2 {repo_p}",
            )

        info_post = api.dataset_info(REPO_ID)
        assert info_post.private is True, f"Post-upload check failed: private={info_post.private}"
        print(f"V2_HF_UPLOAD_OK repo={REPO_ID} private={info_post.private} sha={info_post.sha} url=https://huggingface.co/datasets/{REPO_ID}")


if __name__ == "__main__":
    main()
