# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Fast parallel inventory of all existing Mochi trace archives (08a, 02a, and public HF open-athena).

Produces s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/loop-corpus/inventory_v2.json
with strict 3-tier checkpoint separation:
  - sft2_unmodified: pure unmodified Mochi SFT2 step-404731 (BF16/MXFP8 evals, #198/#203 arm0, r12 step-0)
  - sft2_edited: SFT2 step-404731 edited arms (Arm A..G, F1, F2, loopfix, r13 Arm D start)
  - auxiliary: Big Mochi RL-200/150/105, launch27/28, SFT1 step-400407, #105/#115, Micro210, open-athena HF
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import rigging.filesystem.factory as fs_factory

OUT_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/loop-corpus/inventory_v2.json"

HF_OPEN_ATHENA_TRACE_DATASETS = (
    "open-athena/mochi-rl-129-rollout-sample",
    "open-athena/mochi-lr-study-val-traces-20261130",
    "open-athena/mochi-val-data-fixes-evidence-20261130",
    "open-athena/mochi-rl-v2-mix-026-sample-traces",
    "open-athena/mochi-rl-744-shape1-train-traces",
    "open-athena/mochi-rl-744-shape1-micro210-traces",
    "open-athena/mochi-rl-735-unshaped-train-traces",
    "open-athena/mochi-rl-735-unshaped-micro210-traces",
    "open-athena/mochi-loop-judge-artifacts-20261202",
    "open-athena/mochi-rl-campaign-retained-traces",
    "open-athena/mochi-rl-115-closure-compiler-rollouts",
    "open-athena/mochi-rl-105-loop-judge-rollouts-redacted",
)

_EDITED_ARM_RE = re.compile(
    r"(arm[a-g]\b|arm[-_]?[a-g]|armf[12]|loopfix|pushpull|brake[-_]?boost|sae[-_]?clamp|probe[-_]?arm|r13\b)",
    re.IGNORECASE,
)


def classify_checkpoint(name: str, source_group: str) -> tuple[str, str]:
    """Return (checkpoint_name, checkpoint_tier: 'sft2_unmodified' | 'sft2_edited' | 'auxiliary')."""
    n = name.lower()

    # #198 and #203 evals on 08a are all SFT2 step-404731 (either arm0 unmodified or edited arms)
    if source_group in ("198_evals_v1", "203_evals_v1"):
        if "arm0" in n or "baseline" in n:
            return "sft2-404731", "sft2_unmodified"
        m = re.search(r"(armf1[^-]*|armf2[^-]*|arm[a-g][^-]*)", n)
        tag = m.group(1) if m else "edited"
        return f"sft2-404731-{tag}", "sft2_edited"

    # SFT2 RL rollouts (r12, r13, sft2-rl-*): step-level separation happens inside harvest_rl.py
    if "sft2-rl" in n or "sft2_rl" in n or source_group == "02a_sft2_rl_ckpts":
        if "r13" in n:
            return "sft2-404731-armD-rl-r13", "sft2_edited"
        if "r12" in n:
            return "sft2-rl-r12", "sft2_unmodified"
        m = re.search(r"r(\d+)", n)
        rtag = f"r{m.group(1)}" if m else "other"
        return f"sft2-rl-{rtag}", "sft2_unmodified"

    # 02a / 08a SFT2 eval archives
    if "sft2" in n or "404731" in n or "loopfix" in n:
        if _EDITED_ARM_RE.search(n):
            if "armd" in n or "arm-d" in n:
                return "sft2-404731-armD", "sft2_edited"
            if "armc" in n or "arm-c" in n:
                return "sft2-404731-armC", "sft2_edited"
            return "sft2-404731-edited", "sft2_edited"
        if "mxfp8" in n:
            return "sft2-404731-mxfp8", "sft2_unmodified"
        return "sft2-404731", "sft2_unmodified"

    # Auxiliary checkpoints
    if "launch28" in n:
        return "launch28", "auxiliary"
    if "launch27" in n:
        return "launch27", "auxiliary"
    if any(k in n for k in ("step-200", "step200", "rl-200", "rl200", "global_step_200")):
        return "big-mochi-rl200", "auxiliary"
    if any(k in n for k in ("step-150", "step150")):
        return "big-mochi-rl150", "auxiliary"
    if any(k in n for k in ("step-105", "step105")):
        return "big-mochi-rl105", "auxiliary"
    if "micro210" in n:
        return "mochi-micro210", "auxiliary"
    if "400407" in n or "sft1" in n or "mochi-sft-" in n:
        return "sft1-400407", "auxiliary"
    if any(k in n for k in ("105", "115", "loop-judge", "closure", "12586", "ftpo")):
        return "mochi-rl-105-115", "auxiliary"
    if "big-mochi" in n or "train-long-levanter" in n:
        return "big-mochi-rl-rollout", "auxiliary"
    return "mochi-other", "auxiliary"


def _ls_safe(uri: str) -> list[str]:
    try:
        fs, path = fs_factory.url_to_fs(uri)
        return [str(p) for p in fs.ls(path, detail=False)]
    except Exception:
        return []


def _to_s3(p: str) -> str:
    return p if p.startswith("s3://") else f"s3://{p}"


def _inspect_rl_dir(grp: str, region: str, p: str) -> dict[str, Any]:
    name = p.rstrip("/").rsplit("/", 1)[-1]
    ckpt, tier = classify_checkpoint(name, grp)
    uri = _to_s3(p)
    sub = _ls_safe(uri)
    sub_names = [s.rstrip("/").rsplit("/", 1)[-1] for s in sub]
    rr_uris: list[str] = []
    trace_uris: list[str] = []

    # Check direct children and 1-level nested run date dirs (e.g., 2026.11.25/exports/run-records)
    candidates = [uri] + [_to_s3(s) for s in sub]
    for base in candidates:
        for rel in ("exports/run-records", "run-records"):
            cand = f"{base}/{rel}"
            if _ls_safe(cand):
                rr_uris.append(cand)
        for rel in ("traces/loop-judge-traces", "loop-judge-traces"):
            cand = f"{base}/{rel}"
            if _ls_safe(cand):
                trace_uris.append(cand)

    return {
        "source_group": grp,
        "source_kind": "rl_runrecords",
        "region": region,
        "uri": uri,
        "name": name,
        "checkpoint": ckpt,
        "checkpoint_tier": tier,
        "sub_dirs": sub_names[:10],
        "run_record_uris": sorted(set(rr_uris)),
        "judge_trace_uris": sorted(set(trace_uris)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-s3", default=OUT_S3)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()

    t0 = time.monotonic()
    sources: list[dict[str, Any]] = []

    # 1. Scan 08a eval archives (#198, #203, and any 08a marin/evals)
    for grp, root in (
        ("198_evals_v1", "s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/evals/v1"),
        ("203_evals_v1", "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/evals/v1"),
        ("08a_policy_evals", "s3://marin-us-east-08a/marin/evals"),
    ):
        entries = _ls_safe(root)
        if grp == "08a_policy_evals":
            entries = [
                p for p in entries
                if any(k in p.lower() for k in ("mochi", "loopfix", "404731", "400407", "micro210", "launch27", "launch28"))
            ]
        print(f"[inv] {grp}: {len(entries)} dirs", flush=True)
        for p in sorted(entries):
            name = p.rstrip("/").rsplit("/", 1)[-1]
            if name in ("groups", "chunks") or name.startswith("."):
                continue
            ckpt, tier = classify_checkpoint(name, grp)
            sources.append(
                {
                    "source_group": grp,
                    "source_kind": "finestore_eval",
                    "region": "cw-us-east-08a",
                    "uri": _to_s3(p),
                    "name": name,
                    "checkpoint": ckpt,
                    "checkpoint_tier": tier,
                }
            )

    # 2. Scan 02a marin/evals for all Mochi / SFT2 / loopfix / micro210 / launch27 / launch28 / 105 / 115
    evals_02a = _ls_safe("s3://marin-us-east-02a/marin/evals")
    mochi_evals_02a = [
        p
        for p in evals_02a
        if any(
            k in p.lower()
            for k in ("mochi", "loopfix", "404731", "400407", "micro210", "launch27", "launch28", "closure-115", "loop-judge")
        )
    ]
    print(f"[inv] 02a marin/evals total={len(evals_02a)} mochi_related={len(mochi_evals_02a)}", flush=True)
    for p in sorted(mochi_evals_02a):
        name = p.rstrip("/").rsplit("/", 1)[-1]
        ckpt, tier = classify_checkpoint(name, "02a_policy_evals")
        sources.append(
            {
                "source_group": "02a_policy_evals",
                "source_kind": "finestore_eval",
                "region": "cw-us-east-02a",
                "uri": _to_s3(p),
                "name": name,
                "checkpoint": ckpt,
                "checkpoint_tier": tier,
            }
        )

    # 3. Scan RL checkpoint trees in parallel across 02a and 08a
    rl_roots = (
        ("02a_mochi_rl_ckpts", "cw-us-east-02a", "s3://marin-us-east-02a/marin/users/benfeuer/checkpoints/mochi-rl"),
        ("02a_sft2_rl_ckpts", "cw-us-east-02a", "s3://marin-us-east-02a/marin/users/benfeuer/checkpoints/sft2-rl"),
        ("02a_dlwh_mochi_rl", "cw-us-east-02a", "s3://marin-us-east-02a/marin/users/dlwh/checkpoints/mochi-rl"),
        ("08a_mochi_rl_traces", "cw-us-east-08a", "s3://marin-us-east-08a/marin/users/benfeuer/checkpoints/mochi-rl"),
        ("08a_sft2_rl_ckpts", "cw-us-east-08a", "s3://marin-us-east-08a/marin/users/benfeuer/checkpoints/sft2-rl"),
    )
    rl_jobs: list[tuple[str, str, str]] = []
    for grp, region, root in rl_roots:
        entries = _ls_safe(root)
        print(f"[inv] {grp} ({region}): {len(entries)} dirs", flush=True)
        for p in sorted(entries):
            rl_jobs.append((grp, region, p))

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_inspect_rl_dir, grp, region, p) for grp, region, p in rl_jobs]
        for fut in as_completed(futs):
            sources.append(fut.result())

    # 4. Register public Hugging Face open-athena mochi trace datasets
    for repo in HF_OPEN_ATHENA_TRACE_DATASETS:
        short = repo.split("/")[-1]
        ckpt = "mochi-micro210" if "micro210" in short else ("mochi-rl-105-115" if ("105" in short or "115" in short or "loop-judge" in short) else "hf-open-athena-rl")
        sources.append(
            {
                "source_group": "hf_open_athena",
                "source_kind": "hf_dataset",
                "region": "hf_public",
                "uri": f"hf://datasets/{repo}",
                "name": repo,
                "checkpoint": ckpt,
                "checkpoint_tier": "auxiliary",
            }
        )

    sources.sort(key=lambda s: (s["checkpoint_tier"], s["region"], s["source_group"], s["name"]))

    counts_tier_region_group = Counter((s["checkpoint_tier"], s["region"], s["source_group"]) for s in sources)
    counts_tier_ckpt = Counter((s["checkpoint_tier"], s["checkpoint"]) for s in sources)
    n_rr_stores = sum(len(s.get("run_record_uris", [])) for s in sources)
    sft2_rl_stores = [
        {"name": s["name"], "region": s["region"], "tier": s["checkpoint_tier"], "run_record_uris": s.get("run_record_uris", [])}
        for s in sources
        if s["source_kind"] == "rl_runrecords" and s["checkpoint_tier"] in ("sft2_unmodified", "sft2_edited")
    ]

    report = {
        "schema_version": 2,
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "total_sources": len(sources),
        "total_rl_runrecord_stores": n_rr_stores,
        "counts_by_tier_region_group": {f"{t}|{r}|{g}": n for (t, r, g), n in sorted(counts_tier_region_group.items())},
        "counts_by_tier_ckpt": {f"{t}|{c}": n for (t, c), n in sorted(counts_tier_ckpt.items())},
        "sft2_rl_stores": sft2_rl_stores,
        "sources": sources,
    }
    ofs, op = fs_factory.url_to_fs(args.out_s3)
    raw = json.dumps(report, indent=2).encode("utf-8")
    with ofs.open(op, "wb") as f:
        f.write(raw)
    print(f"Wrote {args.out_s3} ({len(raw)} bytes)", flush=True)
    print("INVENTORY_V2_SUMMARY_BEGIN")
    print(json.dumps({k: v for k, v in report.items() if k != "sources"}, indent=2))
    print("INVENTORY_V2_SUMMARY_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
