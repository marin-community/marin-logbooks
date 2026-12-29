# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""In-region CPU inventory of all Mochi trace/eval/rollout archives on cw-us-east-02a and cw-us-east-08a.

Tags every discovered archive by checkpoint (SFT2 step-404731 primary vs. auxiliary checkpoints)
and reports directory count, approximate sample/rollout counts, and formats (FineStore vs RL run-records)
so /benfeuer/loopv2-collect-* harvest jobs can shard cleanly across all sources.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter, defaultdict
from typing import Any

import rigging.filesystem.factory as fs_factory
from evalrecords.records import read_record
from evalrecords.rollout_results import SCORED_OUTCOMES, terminal_attempts
from finestore.reader import ReadView

OUT_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/loop_corpus/inventory_v1.json"


def _classify_checkpoint(name: str) -> tuple[str, str]:
    """Return (checkpoint_tag, tier: 'sft2_primary' | 'auxiliary')."""
    n = name.lower()
    if "sft2" in n or "404731" in n or "loopinterp" in n or "loopv2" in n or "loopfix" in n:
        if "armd" in n or "arm-d" in n or "armc" in n or "arme" in n or "armf" in n or "armg" in n or "arma" in n or "armb" in n:
            return "sft2-404731-edited", "sft2_primary"
        if "r12" in n or "r11" in n or "r10" in n or "r9" in n or "r7" in n or "r4" in n or "sft2-rl" in n:
            return "sft2-rl-rollout", "sft2_primary"
        return "sft2-404731", "sft2_primary"
    if "launch28" in n:
        return "launch28", "auxiliary"
    if "launch27" in n:
        return "launch27", "auxiliary"
    if "step-200" in n or "step200" in n or "rl-200" in n or "rl200" in n or "global_step_200" in n:
        return "big-mochi-rl200", "auxiliary"
    if "step-150" in n or "step150" in n:
        return "big-mochi-rl150", "auxiliary"
    if "step-105" in n or "step105" in n:
        return "big-mochi-rl105", "auxiliary"
    if "400407" in n or "sft1" in n or "mochi-sft-" in n:
        return "sft1-400407", "auxiliary"
    if "105" in n or "115" in n or "loop-judge" in n or "closure" in n:
        return "mochi-rl-105-115", "auxiliary"
    if "micro210" in n:
        return "mochi-micro210", "auxiliary"
    return "mochi-other", "auxiliary"


def _ls_safe(uri: str) -> list[str]:
    try:
        fs, path = fs_factory.url_to_fs(uri)
        return [str(p) for p in fs.ls(path, detail=False)]
    except Exception as e:
        print(f"[inv] ls failed for {uri}: {e}", flush=True)
        return []


def _count_finestore_dir(run_dir_uri: str) -> int | None:
    try:
        rec = read_record(f"{run_dir_uri}/record.json")
        reader = ReadView(rec.results_path or f"{run_dir_uri}/results")
        atts = terminal_attempts(reader)
        return sum(1 for a in atts.values() if a.get("outcome") in SCORED_OUTCOMES)
    except Exception:
        return None


def main() -> int:
    t0 = time.monotonic()
    sources: list[dict[str, Any]] = []

    # 1. Scan 02a marin/evals for all mochi / loopfix directories
    evals_02a = _ls_safe("s3://marin-us-east-02a/marin/evals")
    mochi_evals_02a = [p for p in evals_02a if any(k in p.lower() for k in ("mochi", "loopfix"))]
    print(f"[inv] 02a marin/evals total={len(evals_02a)} mochi_related={len(mochi_evals_02a)}", flush=True)
    for p in sorted(mochi_evals_02a):
        name = p.rstrip("/").rsplit("/", 1)[-1]
        ckpt, tier = _classify_checkpoint(name)
        uri = f"s3://{p}" if not p.startswith("s3://") else p
        sources.append({"source_group": "02a_policy_evals", "uri": uri, "name": name, "checkpoint": ckpt, "tier": tier})

    # 2. Scan 08a #198 and #203 eval archives
    for grp, root in (
        ("198_evals_v1", "s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/evals/v1"),
        ("203_evals_v1", "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/evals/v1"),
    ):
        entries = _ls_safe(root)
        for p in sorted(entries):
            name = p.rstrip("/").rsplit("/", 1)[-1]
            if name in ("groups", "chunks") or name.startswith("."):
                continue
            ckpt, tier = _classify_checkpoint(name)
            uri = f"s3://{p}" if not p.startswith("s3://") else p
            sources.append({"source_group": grp, "uri": uri, "name": name, "checkpoint": ckpt, "tier": tier})

    # 3. Scan 02a RL checkpoints run-records (r12, sft2-rl, #105/#115, big-mochi)
    for grp, root in (
        ("02a_mochi_rl_ckpts", "s3://marin-us-east-02a/marin/users/benfeuer/checkpoints/mochi-rl"),
        ("02a_sft2_rl_ckpts", "s3://marin-us-east-02a/marin/users/benfeuer/checkpoints/sft2-rl"),
        ("02a_dlwh_mochi_rl", "s3://marin-us-east-02a/marin/users/dlwh/checkpoints/mochi-rl"),
        ("08a_mochi_rl_traces", "s3://marin-us-east-08a/marin/users/benfeuer/checkpoints/mochi-rl"),
    ):
        entries = _ls_safe(root)
        print(f"[inv] {grp}: {len(entries)} dirs", flush=True)
        for p in sorted(entries):
            name = p.rstrip("/").rsplit("/", 1)[-1]
            ckpt, tier = _classify_checkpoint(name)
            uri = f"s3://{p}" if not p.startswith("s3://") else p
            # Check for exports/run-records or traces inside
            sub = _ls_safe(uri)
            sub_names = [s.rstrip("/").rsplit("/", 1)[-1] for s in sub]
            rr_uris = []
            for s in sub:
                s_uri = f"s3://{s}" if not s.startswith("s3://") else s
                for cand in (f"{s_uri}/exports/run-records", f"{s_uri}/run-records", f"{s_uri}/traces/loop-judge-traces"):
                    if _ls_safe(cand):
                        rr_uris.append(cand)
            sources.append(
                {
                    "source_group": grp,
                    "uri": uri,
                    "name": name,
                    "checkpoint": ckpt,
                    "tier": tier,
                    "sub_dirs": sub_names[:8],
                    "run_record_uris": rr_uris,
                }
            )

    # Summarize by (tier, checkpoint, source_group)
    summary_counts = Counter((s["tier"], s["checkpoint"], s["source_group"]) for s in sources)
    report = {
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "total_sources": len(sources),
        "counts_by_tier_ckpt_group": {f"{t}|{c}|{g}": n for (t, c, g), n in sorted(summary_counts.items())},
        "sources": sources,
    }
    ofs, op = fs_factory.url_to_fs(OUT_S3)
    raw = json.dumps(report, indent=2).encode("utf-8")
    with ofs.open(op, "wb") as f:
        f.write(raw)
    print(f"Wrote {OUT_S3} ({len(raw)} bytes)", flush=True)
    print("INVENTORY_SUMMARY_BEGIN")
    print(json.dumps({k: v for k, v in report.items() if k != "sources"}, indent=2))
    print("INVENTORY_SUMMARY_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
