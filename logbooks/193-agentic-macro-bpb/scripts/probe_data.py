# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""In-region probe of #155 rollout parquets, decontam references, and Snowball checkpoints for #193."""

from __future__ import annotations

import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pyarrow.parquet as pq
from rigging.filesystem.factory import url_to_fs
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

AGENTIC_ROOT = "s3://marin-rno2a/marin/users/<user>/seedtasks/rollouts-20261222-agentic-v2"
CHAT_ROOT = "s3://marin-rno2a/marin/users/<user>/seedtasks/rollouts-20261222/nonagentic_chat"
TARGET_TEACHER_SUBSTRS = ("muse-spark", "muse_spark")

# Source slug substrings in shard filenames or source column.
CANDIDATE_FILTERS = (
    "swe_rebench",
    "swe-rebench",
    "facet_terminal",
    "facet-terminal",
    "open_deepresearch",
    "open-deepresearch",
    "deepresearch_9k",
    "deepresearch-9k",
    "toolscale",
    "math_tir",
    "citation",
    "agentic_finance",
    "agentic-finance",
    "caselaw",
    "officerl",
    "office_rl",
)

SNOWBALL_PREFIXES = (
    "s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226/inputs/v02",
    "s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226/inputs/1005",
    "s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226/inputs/arm-a",
    "s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226/inputs/lean0921",
    "s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226/m1-b",
    "s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226/m1-c",
    "s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226/m1-d",
    "s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226/m1-ties",
    "s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226/lean-025",
    "s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226/lean-050",
    "s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226/lean-100",
    "s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226/lean-ties",
    "s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226/lean-routed",
    "s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226/lean-adaptive-100",
    "s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226/lean-adaptive-125",
    "s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226/lean-adaptive-08",
    "s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226/lean-serial-iso",
)


def list_parquets(root: str) -> list[str]:
    directory = f"{root}/rollouts"
    fs, key = url_to_fs(directory)
    items = fs.ls(key, detail=True)
    out = []
    for it in items:
        name = it["name"].rsplit("/", 1)[-1]
        if it.get("type") == "file" and name.endswith(".parquet"):
            out.append(f"{directory}/{name}")
    return sorted(out)


def matches_candidate(path: str) -> bool:
    low = path.rsplit("/", 1)[-1].lower()
    return any(f in low for f in CANDIDATE_FILTERS)


def is_muse(path: str) -> bool:
    low = path.rsplit("/", 1)[-1].lower()
    return any(t in low for t in TARGET_TEACHER_SUBSTRS)


def inspect_parquet(path: str) -> dict:
    with StoragePath(path).open("rb") as f:
        pf = pq.ParquetFile(f)
        cols = pf.schema_arrow.names
        want = [
            c
            for c in (
                "source",
                "teacher_repo",
                "harness",
                "stop_reason",
                "outcome",
                "grade",
                "prompt_tokens",
                "completion_tokens",
                "turns",
                "transcript",
            )
            if c in cols
        ]
        table = pf.read(columns=want)
    n = table.num_rows
    if n == 0:
        return {"path": path, "n": 0}
    sources = Counter(table["source"].to_pylist()) if "source" in want else {}
    teachers = Counter(table["teacher_repo"].to_pylist()) if "teacher_repo" in want else {}
    grades = table["grade"].to_pylist() if "grade" in want else []
    ptoks = [x for x in (table["prompt_tokens"].to_pylist() if "prompt_tokens" in want else []) if x is not None]
    ctoks = [x for x in (table["completion_tokens"].to_pylist() if "completion_tokens" in want else []) if x is not None]
    turns = [x for x in (table["turns"].to_pylist() if "turns" in want else []) if x is not None]
    passed = sum(1 for g in grades if g is not None and float(g) >= 0.5)
    failed = sum(1 for g in grades if g is not None and float(g) < 0.5)

    sample = None
    if "transcript" in want:
        for i in range(min(n, 5)):
            tr = table["transcript"][i].as_py()
            if tr:
                msgs = json.loads(tr)
                if isinstance(msgs, list) and msgs:
                    roles = [m.get("role") for m in msgs]
                    asst_msgs = [m for m in msgs if m.get("role") == "assistant"]
                    tc_cnt = sum(len(m.get("tool_calls") or []) for m in asst_msgs)
                    has_rc = sum(1 for m in asst_msgs if m.get("reasoning_content"))
                    has_think_tag = sum(
                        1
                        for m in asst_msgs
                        if isinstance(m.get("content"), str) and ("<think>" in m["content"] or "<|start_think|>" in m["content"])
                    )
                    init_user_chars = sum(
                        len(str(m.get("content") or "")) for m in msgs[:2] if m.get("role") in ("system", "user")
                    )
                    sample = {
                        "cols": cols,
                        "n_msgs": len(msgs),
                        "roles_head": roles[:10],
                        "n_asst": len(asst_msgs),
                        "tc_cnt": tc_cnt,
                        "has_reasoning_content": has_rc,
                        "has_think_tag": has_think_tag,
                        "init_user_chars": init_user_chars,
                        "first_asst_keys": sorted(asst_msgs[0].keys()) if asst_msgs else [],
                        "first_tc": (asst_msgs[0].get("tool_calls") or [None])[0] if asst_msgs else None,
                    }
                    break
    return {
        "path": path,
        "n": n,
        "sources": dict(sources),
        "teachers": dict(teachers),
        "passed": passed,
        "failed": failed,
        "ptok_med": sorted(ptoks)[len(ptoks) // 2] if ptoks else None,
        "ctok_med": sorted(ctoks)[len(ctoks) // 2] if ctoks else None,
        "turn_med": sorted(turns)[len(turns) // 2] if turns else None,
        "sample": sample,
    }


def main() -> None:
    configure_coreweave_s3()

    print("=== 1. Check Snowball checkpoints on s3://marin-rno2a ===")
    for p in SNOWBALL_PREFIXES:
        cfg = StoragePath(f"{p}/config.json")
        print(f"  {p.rsplit('/', 1)[-1]:20s} exists={cfg.exists()}")

    print("\n=== 2. Check decontam references on s3://marin-rno2a & s3://marin-us-east-02a ===")
    for ref in (
        "s3://marin-rno2a/marin/datakit/decontam/evals/aa-index-v4.1.1-v6/aa/_manifest.json",
        "s3://marin-rno2a/marin/datakit/decontam/evals/atlas-benchmark-references-v1/_manifest.json",
        "s3://marin-us-east-02a/marin/analysis/contam_report/sft_full_ab_step400407/reference.parquet",
        "s3://marin-us-east-02a/marin/analysis/contam_report/sft_1005_update_2026_12_08/index.npz",
    ):
        sp = StoragePath(ref)
        ex = sp.exists()
        print(f"  {ref} -> exists={ex}")
        if ex and ref.endswith("reference.parquet"):
            with sp.open("rb") as f:
                t = pq.read_table(f, columns=["eval"])
            ev_counts = Counter(t["eval"].to_pylist())
            print(f"    reference.parquet evals ({len(ev_counts)}): {dict(sorted(ev_counts.items()))}")

    print("\n=== 3. List #155 parquets matching candidates ===")
    ag_files = list_parquets(AGENTIC_ROOT)
    ch_files = list_parquets(CHAT_ROOT)
    print(f"  Total agentic parquets: {len(ag_files)}, chat parquets: {len(ch_files)}")

    ag_cand = [p for p in ag_files if matches_candidate(p)]
    ch_cand = [p for p in ch_files if matches_candidate(p)]
    print(f"  Candidate agentic parquets: {len(ag_cand)}, chat parquets: {len(ch_cand)}")
    print("  Sample agentic filenames:", [p.rsplit("/", 1)[-1] for p in ag_cand[:10]])
    print("  Sample chat filenames:", [p.rsplit("/", 1)[-1] for p in ch_cand[:10]])

    # Inspect muse-spark shards (or all shards if filename doesn't contain teacher name)
    muse_ag = [p for p in ag_cand if is_muse(p)]
    muse_ch = [p for p in ch_cand if is_muse(p)]
    print(f"  Filename-matched muse agentic: {len(muse_ag)}, chat: {len(muse_ch)}")
    probe_list = (muse_ag + muse_ch) if (muse_ag or muse_ch) else (ag_cand[:60] + ch_cand[:20])

    # Group by source prefix in filename and probe up to 3 files per prefix to get full schema + sample stats
    by_slug: dict[str, list[str]] = {}
    for p in probe_list:
        fn = p.rsplit("/", 1)[-1]
        slug = re.sub(r"^p\d+-", "", fn).split("__")[0]
        by_slug.setdefault(slug, []).append(p)
    print(f"\n  Grouped into {len(by_slug)} source slugs:")
    for slug, files in sorted(by_slug.items()):
        print(f"    {slug:60s}: {len(files)} shards")

    sample_files = [f for files in by_slug.values() for f in files[:2]]
    print(f"\n  Inspecting {len(sample_files)} sample shards in parallel...")
    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(inspect_parquet, sample_files))

    for res in results:
        fn = res["path"].rsplit("/", 1)[-1]
        print(
            f"  SHARD {fn} | n={res['n']} pass={res.get('passed')} fail={res.get('failed')} "
            f"ptok_med={res.get('ptok_med')} ctok_med={res.get('ctok_med')} turn_med={res.get('turn_med')}"
        )
        print(f"    sources={res.get('sources')} teachers={res.get('teachers')}")
        if res.get("sample"):
            s = res["sample"]
            print(
                f"    sample: msgs={s['n_msgs']} asst={s['n_asst']} tc={s['tc_cnt']} "
                f"rc={s['has_reasoning_content']} think_tag={s['has_think_tag']} "
                f"init_chars={s['init_user_chars']} asst_keys={s['first_asst_keys']}"
            )
            if s.get("first_tc"):
                print(f"    first_tc: {json.dumps(s['first_tc'])[:240]}")


if __name__ == "__main__":
    main()
