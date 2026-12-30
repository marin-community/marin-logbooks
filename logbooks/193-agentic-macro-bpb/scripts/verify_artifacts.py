# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify existence and integrity of all S3 artifacts referenced in marin-logbooks#193 (Phases 1-4)."""

from __future__ import annotations

import argparse
import base64
import gzip
import json
from pathlib import Path
from typing import Any

from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "logbooks/193-agentic-macro-bpb/data"

RNO = "s3://marin-rno2a/marin/users/benfeuer/agentic-macro-bpb"
E08 = "s3://marin-us-east-08a/marin/users/benfeuer/agentic-macro-bpb"
E02 = "s3://marin-us-east-02a/marin/users/benfeuer/agentic-macro-bpb"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--emit-manifests", action="store_true")
    args = parser.parse_args()

    configure_coreweave_s3()

    direct_paths = [
        # Phase 1
        f"{RNO}/v1/manifest.json",
        f"{E08}/v1/manifest.json",
        f"{RNO}/v1/analysis_report.json",
        # Phase 2
        f"{RNO}/v2/manifest.json",
        f"{E08}/v2/manifest.json",
        f"{RNO}/v2/phase2_step1_report.json",
        f"{RNO}/v2/phase2_step2_report.json",
        f"{RNO}/v2/milestone4_report.json",
        # Phase 3
        f"{RNO}/v3/perplexity_corpus/manifest.json",
        f"{E08}/v3/perplexity_corpus/manifest.json",
        f"{E02}/v3/perplexity_corpus/manifest.json",
        f"{RNO}/v3/phase3_report.json",
        # Phase 4
        f"{RNO}/v4/bigbank/manifest.json",
        f"{E08}/v4/bigbank/manifest.json",
        f"{E08}/v4/onpolicy_choice/manifest.json",
        f"{RNO}/v4/onpolicy_choice/manifest.json",
        f"{E08}/v4/onpolicy_group/manifest.json",
        f"{RNO}/v4/onpolicy_group/manifest.json",
        f"{E08}/v4/december_eval_paired.json",
        f"{RNO}/v4/phase4_report.json",
        # Decontamination index & source roots
        "s3://marin-us-east-02a/marin/analysis/contam_report/sft_1005_update_2026_12_08/index.npz",
    ]

    p4p = json.loads((DATA_DIR / "phase4_preregistration.json").read_text())
    for c in p4p["checkpoint_sequences"]["mochi_heldout_multistep_new"]:
        direct_paths.append(prefix_join(c["weights"], "config.json"))
    for r in p4p["step2_fixes"]["fix_2d_onpolicy_rl_contexts"]["rollout_sources"]:
        direct_paths.append(prefix_join(r, "_archive.json"))

    dec = json.loads((DATA_DIR / "december_scores.json").read_text())
    for c in dec["checkpoints"]:
        w = c["weights"]
        if w.startswith("s3://"):
            direct_paths.append(prefix_join(w, "config.json"))

    summary: dict[str, Any] = {"direct_missing": [], "direct_ok": 0, "banks": {}, "score_dirs": {}}
    print("=== DIRECT ARTIFACT CHECKS ===")
    for p in direct_paths:
        ex = StoragePath(p).exists()
        if ex:
            summary["direct_ok"] += 1
        else:
            summary["direct_missing"].append(p)
        print(f"  [{'OK' if ex else 'MISSING'}] {p}")

    # Verify every shard listed in each bank manifest
    print("\n=== BANK MANIFEST SHARDS ===")
    manifests: dict[str, Any] = {}
    for name, roots in [
        ("v1", [f"{RNO}/v1", f"{E08}/v1"]),
        ("v2", [f"{RNO}/v2", f"{E08}/v2"]),
        ("v3_ppl", [f"{RNO}/v3/perplexity_corpus", f"{E08}/v3/perplexity_corpus", f"{E02}/v3/perplexity_corpus"]),
        ("v4_bigbank", [f"{RNO}/v4/bigbank", f"{E08}/v4/bigbank"]),
        ("v4_onpolicy_choice", [f"{E08}/v4/onpolicy_choice", f"{RNO}/v4/onpolicy_choice"]),
        ("v4_onpolicy_group", [f"{E08}/v4/onpolicy_group", f"{RNO}/v4/onpolicy_group"]),
    ]:
        primary = roots[0]
        mp = prefix_join(primary, "manifest.json")
        if not StoragePath(mp).exists():
            print(f"  [MISSING MANIFEST] {mp}")
            summary["banks"][name] = {"status": "missing_manifest"}
            continue
        man = json.loads(StoragePath(mp).read_text())
        if name in ("v3_ppl", "v4_bigbank", "v4_onpolicy_choice", "v4_onpolicy_group"):
            manifests[name] = man
        files = man.get("files") or {}
        if not files and ("paloma" in man or "uncheatable" in man):
            for grp in ("paloma", "uncheatable"):
                for v in (man.get(grp) or {}).values():
                    if isinstance(v, dict) and v.get("file"):
                        files[v["file"]] = v
        root_stats = {}
        for rt in roots:
            ok = 0
            bad = []
            for rel in files:
                # Normalize rel path
                fp = prefix_join(rt, rel)
                if StoragePath(fp).exists():
                    ok += 1
                else:
                    bad.append(rel)
            root_stats[rt] = {"ok": ok, "total": len(files), "missing": bad}
            print(f"  {name:20s} @ {rt}: {ok}/{len(files)} OK (missing={len(bad)})")
        summary["banks"][name] = root_stats

    print("\n=== SCORE DIRECTORY COUNTS ===")
    for d in [
        f"{RNO}/v1/scores", f"{E08}/v1/scores",
        f"{RNO}/v2/scores", f"{E08}/v2/scores", f"{E02}/v2/scores",
        f"{RNO}/v2/scores_step2", f"{E08}/v2/scores_step2", f"{E02}/v2/scores_step2",
        f"{RNO}/v2/scores_m4_diag",
        f"{RNO}/v3/scores", f"{E08}/v3/scores", f"{E02}/v3/scores",
        f"{RNO}/v4/scores/bigbank", f"{E08}/v4/scores/bigbank",
        f"{RNO}/v4/scores/onpolicy_choice", f"{E08}/v4/scores/onpolicy_choice",
        f"{RNO}/v4/scores/onpolicy_group", f"{E08}/v4/scores/onpolicy_group",
    ]:
        try:
            items = sorted(str(p).split("/")[-1] for p in StoragePath(d).ls() if str(p).endswith(".json"))
            summary["score_dirs"][d] = len(items)
            print(f"  {d:82s}: {len(items)} JSONs")
        except Exception as e:
            summary["score_dirs"][d] = f"ERR:{e}"
            print(f"  {d:82s}: ERR ({e})")

    # Verify all 15 checkpoints' eval archives exist
    ev_doc = json.loads((DATA_DIR / "phase4_december_eval_paired.json").read_text())
    ev_ok = 0
    ev_miss = []
    for cid, c in ev_doc["checkpoints"].items():
        for b, bm in c["benchmarks"].items():
            rp = f"s3://marin-us-east-02a/marin/evals/{bm['dir']}/record.json"
            if StoragePath(rp).exists():
                ev_ok += 1
            else:
                ev_miss.append(rp)
    print(f"\n=== DECEMBER EVAL ARCHIVES (15 ckpts x 6 benches) ===\n  {ev_ok}/90 record.json OK (missing={len(ev_miss)})")
    summary["eval_archives_ok"] = ev_ok
    summary["eval_archives_missing"] = ev_miss

    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))

    if args.emit_manifests:
        blob = base64.b64encode(gzip.compress(json.dumps(manifests).encode("utf-8"))).decode("ascii")
        print("<<<MANIFESTS_GZ_B64_START>>>")
        for i in range(0, len(blob), 1200):
            print(blob[i : i + 1200])
        print("<<<MANIFESTS_GZ_B64_END>>>")


if __name__ == "__main__":
    main()
