# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Audit head-of-file (limit=80) skew across all 6 #203 screen benchmarks and build
seeded difficulty/stratum-stratified evaluation YAMLs (seed=20261229) for all future
Round-2 screens and confirmation runs.

Reads the immutable prepared EvaluationCorpora referenced by our sealed 08a eval records,
inspects TaskRow tags/labels (plus task evidence if needed for difficulty), prints exact
full-population vs first-80 stratum distributions, and writes:
  - s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/analysis/stratified_panel_v2.json
"""

from __future__ import annotations

import json
import random
import time
from collections import Counter, defaultdict
from typing import Any

import rigging.filesystem.factory as fs_factory
from evalrecords.records import read_record
from taskcompendium.evaluation.corpus import EvaluationCorpus

SEED = 20261229

SEED_RECORDS = {
    "livecodebench": "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/evals/v1/loopv2-arm0-heldout-s0-r2-livecodebench/record.json",
    "pdbthink": "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/evals/v1/loopv2-arm0-heldout-s0-r2-pdbthink/record.json",
    "genomeqa": "s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/evals/v1/loopinterp-arm0-baseline-genomeqa/record.json",
    "arc-agi-2": "s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/evals/v1/loopinterp-arm0-baseline-arc-agi-2/record.json",
    "ifbench": "s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/evals/v1/loopinterp-arm0-baseline-ifbench/record.json",
    "gpqa-diamond": "s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/evals/v1/loopinterp-arm0-baseline-gpqa-diamond/record.json",
}

# Target sample sizes for fast stratified screen (None = run FULL set!)
SCREEN_TARGETS = {
    "livecodebench": 180,  # stratified by difficulty across 1,055
    "genomeqa": 180,       # stratified by file(binary/mcq) + task across 5,200
    "ifbench": None,       # FULL 300
    "pdbthink": None,      # FULL 88
    "gpqa-diamond": 99,    # stratified by domain across 198
    "arc-agi-2": 84,       # seeded uniform across 167 (120 tasks)
}

CONFIRM_TARGETS = {
    "livecodebench": None,  # FULL 1,055 (also emit livecodebench_strat300 for medium option)
    "genomeqa": 300,        # stratified across 5,200
    "ifbench": None,        # FULL 300
    "pdbthink": None,       # FULL 88
    "gpqa-diamond": None,   # FULL 198
    "arc-agi-2": None,      # FULL 167
}

OUT_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/analysis/stratified_panel_v2.json"


def _stratum_for_row(bench: str, row: Any, case_meta: dict[str, Any] | None = None) -> str:
    labels = dict(row.labels or {})
    meta = dict(case_meta or {})
    sr = str(row.source_row)

    if bench == "livecodebench":
        d = meta.get("difficulty") or labels.get("difficulty")
        if d:
            return f"difficulty:{d}"
        return f"file:{sr.split(':', 1)[0]}"

    if bench == "genomeqa":
        split = "binary" if sr.startswith("binary/") else ("mcq" if sr.startswith("mcq/") else sr.split(":", 1)[0])
        sub = meta.get("task") or meta.get("subtask") or meta.get("category") or meta.get("dataset") or ""
        return f"{split}:{sub}" if sub else split

    # For all other benchmarks, prefer explicit case.item.groups keys if present
    for k in ("difficulty", "domain", "subdomain", "task", "subtask", "category", "family", "instruction_type"):
        v = meta.get(k) or labels.get(k)
        if v:
            return f"{k}:{v}"
    if meta:
        first_k = sorted(meta.keys())[0]
        return f"{first_k}:{meta[first_k]}"
    return "all"


def _stratified_sample(rows_with_strata: list[tuple[str, str]], target_n: int, seed: int) -> tuple[list[str], dict[str, int]]:
    rng = random.Random(seed)
    total = len(rows_with_strata)
    if target_n >= total:
        counts = Counter(st for _, st in rows_with_strata)
        return [sr for sr, _ in rows_with_strata], dict(sorted(counts.items()))

    by_st: dict[str, list[str]] = defaultdict(list)
    for sr, st in rows_with_strata:
        by_st[st].append(sr)

    # Largest-remainder proportional allocation (with >=1 for non-empty strata when possible)
    strata = sorted(by_st.keys())
    raw_alloc = {st: target_n * len(by_st[st]) / total for st in strata}
    alloc = {st: min(len(by_st[st]), int(raw_alloc[st])) for st in strata}
    rem = target_n - sum(alloc.values())
    order = sorted(strata, key=lambda st: -(raw_alloc[st] - alloc[st]))
    for st in order:
        if rem <= 0:
            break
        if alloc[st] < len(by_st[st]):
            alloc[st] += 1
            rem -= 1

    chosen: list[str] = []
    chosen_counts: dict[str, int] = {}
    for st in strata:
        pool = list(by_st[st])
        rng.shuffle(pool)
        k = alloc[st]
        chosen.extend(pool[:k])
        chosen_counts[st] = k

    # Keep deterministic sorted source_row order for readability in YAML
    chosen.sort()
    return chosen, chosen_counts


def main() -> int:
    t0 = time.time()
    audit: dict[str, Any] = {"seed": SEED, "benchmarks": {}}

    from experiments.evaluation.curated import corpus_steps
    from experiments.post_training.task_curation.campaign import CampaignRuntime

    runtime = CampaignRuntime()
    for bench, rec_uri in SEED_RECORDS.items():
        rec = read_record(rec_uri)
        assert rec.evaluation.curated is not None and rec.evaluation.curated.selection is not None, (
            f"No curated selection for {bench}"
        )
        raw_paths = [str(step.lower().output_path).rstrip("/") for step in corpus_steps(rec.evaluation.curated.selection, runtime)]
        datasets: list[str] = []
        all_rows: list[Any] = []
        case_meta_by_sr: dict[str, dict[str, Any]] = {}
        for base in raw_paths:
            resolved = None
            for cand in (f"{base}/evaluation", base):
                cfs, cp = fs_factory.url_to_fs(f"{cand}/protocol.json")
                if cfs.exists(cp):
                    resolved = cand
                    break
            if resolved is None:
                raise FileNotFoundError(f"Could not find protocol.json under {base} for {bench}")
            datasets.append(resolved)
            corpus = EvaluationCorpus(resolved)
            rows = list(corpus.rows())
            all_rows.extend(rows)
            # Read case.item.groups (where livecodebench stores difficulty/platform, and other benches store groups!)
            for case in corpus.cases():
                sr = str(case.item.source_row)
                meta: dict[str, Any] = {}
                grps = getattr(case.item, "groups", None)
                if isinstance(grps, dict):
                    meta.update({str(k): str(v) for k, v in grps.items() if v is not None})
                case_meta_by_sr[sr] = meta

        rows_with_strata = [
            (str(r.source_row), _stratum_for_row(bench, r, case_meta_by_sr.get(str(r.source_row))))
            for r in all_rows
        ]
        full_dist = dict(sorted(Counter(st for _, st in rows_with_strata).items()))
        head80_dist = dict(sorted(Counter(st for _, st in rows_with_strata[:80]).items()))

        sample_row_example = None
        if all_rows:
            r0 = all_rows[0]
            sample_row_example = {
                "source_row": r0.source_row,
                "tags": list(r0.tags),
                "labels": dict(r0.labels),
                "case_meta_keys": sorted(case_meta_by_sr.get(str(r0.source_row), {}).keys())[:20],
            }

        scr_n = SCREEN_TARGETS[bench]
        if scr_n is None:
            scr_rows = None
            scr_counts = full_dist
        else:
            scr_rows, scr_counts = _stratified_sample(rows_with_strata, scr_n, SEED)

        cfm_n = CONFIRM_TARGETS[bench]
        if cfm_n is None:
            cfm_rows = None
            cfm_counts = full_dist
        else:
            cfm_rows, cfm_counts = _stratified_sample(rows_with_strata, cfm_n, SEED)

        extra = {}
        if bench == "livecodebench":
            s300_rows, s300_counts = _stratified_sample(rows_with_strata, 300, SEED)
            extra["strat300_counts"] = s300_counts
            extra["strat300_source_rows"] = s300_rows

        audit["benchmarks"][bench] = {
            "total_rows": len(all_rows),
            "datasets": datasets,
            "sample_row_example": sample_row_example,
            "full_stratum_counts": full_dist,
            "head80_stratum_counts": head80_dist,
            "screen_target": scr_n if scr_n is not None else "FULL",
            "screen_stratum_counts": scr_counts,
            "screen_source_rows": scr_rows,
            "confirm_target": cfm_n if cfm_n is not None else "FULL",
            "confirm_stratum_counts": cfm_counts,
            "confirm_source_rows": cfm_rows,
            **extra,
        }
        print(
            f"[strat] {bench:14s} total={len(all_rows):4d} | full={full_dist} | head80={head80_dist} | screen={scr_counts}",
            flush=True,
        )

    audit["elapsed_sec"] = round(time.time() - t0, 2)
    payload = json.dumps(audit, indent=2)
    fs, path = fs_factory.url_to_fs(OUT_S3)
    with fs.open(path, "wb") as f:
        f.write(payload.encode("utf-8"))
    # Print compact summary (without giant source_row lists) to stdout
    summary = {
        "seed": audit["seed"],
        "elapsed_sec": audit["elapsed_sec"],
        "out_s3": OUT_S3,
        "benchmarks": {
            b: {k: v for k, v in info.items() if not k.endswith("_source_rows")}
            for b, info in audit["benchmarks"].items()
        },
    }
    # Also emit ready-to-use Marin curated evaluation YAMLs (no silent limit=N!)
    import yaml

    def _build_yaml_doc(target_key: str, rows_key: str, counts_key: str, include_lcb300: bool = False) -> str:
        header = (
            f"# Generated by build_stratified_eval_yaml.py (seed={SEED})\n"
            f"# Replaces head-of-file --limit=N truncation on CohortOrder.SOURCE benchmarks.\n"
        )
        evals: dict[str, Any] = {}
        for b, info in audit["benchmarks"].items():
            cap = 65536 if b == "genomeqa" else 131072
            run_cfg: dict[str, Any] = {"max_tokens": cap}
            sr = info.get(rows_key)
            if sr is not None:
                run_cfg["source_rows"] = sr
            evals[b] = {"benchmark": b, "run": run_cfg}
        if include_lcb300 and audit["benchmarks"]["livecodebench"].get("strat300_source_rows"):
            evals["livecodebench-strat300"] = {
                "benchmark": "livecodebench",
                "run": {
                    "max_tokens": 131072,
                    "source_rows": audit["benchmarks"]["livecodebench"]["strat300_source_rows"],
                },
            }
        return header + yaml.safe_dump({"evaluations": evals}, sort_keys=False)

    screen_yaml = _build_yaml_doc("screen_target", "screen_source_rows", "screen_stratum_counts")
    confirm_yaml = _build_yaml_doc("confirm_target", "confirm_source_rows", "confirm_stratum_counts", include_lcb300=True)
    for fname, content in (
        ("evaluations_stratified_screen.yaml", screen_yaml),
        ("evaluations_confirm_full.yaml", confirm_yaml),
    ):
        ys, yp = fs_factory.url_to_fs(f"s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/configs/{fname}")
        with ys.open(yp, "wb") as f:
            f.write(content.encode("utf-8"))

    print("STRATIFIED_AUDIT_SUMMARY_BEGIN")
    print(json.dumps(summary, indent=2))
    print("STRATIFIED_AUDIT_SUMMARY_END")
    print("SCREEN_YAML_BEGIN")
    print(screen_yaml)
    print("SCREEN_YAML_END")
    print("CONFIRM_YAML_BEGIN")
    print(confirm_yaml)
    print("CONFIRM_YAML_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
