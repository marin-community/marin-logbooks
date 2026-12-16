# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read result_blob details for the 77 deterministic failing SWE-bench Pro V2 tasks."""

from __future__ import annotations

import json
from collections import Counter, defaultdict

from evalrecords.rollout_attempts import ATTEMPTS_TABLE, Attempt, AttemptPhase, attempt_from_row
from finestore.reader import ReadView
from phase3_agentic import EVAL_ROOT
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath


def _extract_blob_error(blob: dict) -> str:
    parts = []
    failure = blob.get("failure")
    if failure:
        parts.append(f"failure={json.dumps(failure, default=str)}")
    fe = blob.get("failure_evidence")
    if fe:
        parts.append(f"failure_evidence={json.dumps(fe, default=str)}")
    grade = blob.get("grade")
    if isinstance(grade, dict) and (grade.get("error") or grade.get("detail")):
        g = {"status": grade.get("status"), "error": grade.get("error"), "detail": grade.get("detail")}
        parts.append(f"grade={json.dumps(g, default=str)}")
    return " | ".join(parts) if parts else "<no failure fields>"


def main() -> None:
    configure_coreweave_s3()
    diag = json.loads((StoragePath(EVAL_ROOT) / "swebench-pro/diagnose-pro-v1.json").read_text())
    common = set(diag["common_failed"])
    records = diag["records"]
    print(f"Inspecting {len(common)} common failing tasks from base archive", flush=True)

    root = f"{EVAL_ROOT}/swebench-pro/base"
    reader = ReadView(root)
    latest: dict[str, tuple[Attempt, dict]] = {}
    for row in reader.iter_rows(ATTEMPTS_TABLE):
        att = attempt_from_row(row)
        if att.task_id not in common:
            continue
        prev = latest.get(att.task_id)
        if (
            prev is None
            or att.retry > prev[0].retry
            or (att.retry == prev[0].retry and att.phase is AttemptPhase.FINISHED)
        ):
            latest[att.task_id] = (att, row)

    grouped: dict[str, list[dict]] = defaultdict(list)
    by_repo_and_err: Counter[tuple[str, str]] = Counter()
    first_blob_printed = False
    detailed: dict[str, dict] = {}

    for doc_id in sorted(common):
        att, row = latest[doc_id]
        blob = {}
        if att.result_blob:
            blob = json.loads(reader.read_blob(att.result_blob).decode("utf-8"))
        if not first_blob_printed and blob:
            print("\n=== SAMPLE FAILURE FIELDS ===", flush=True)
            sample = {k: blob.get(k) for k in ("failure", "failure_evidence", "grade", "stop_reason")}
            print(json.dumps(sample, indent=2, default=str)[:3000], flush=True)
            first_blob_printed = True

        err_full = _extract_blob_error(blob)
        # Group by first 160 chars after normalizing container/sandbox IDs
        sig = err_full.splitlines()[0][:180]
        rec = records[doc_id]
        src = rec["source_row"]
        repo = src.split("__")[0].replace("tasks/instance_", "") if "__" in src else src[:30]
        entry = {
            "doc_id": doc_id,
            "source_row": src,
            "repo": repo,
            "from_lines": rec["from_lines"],
            "error_sig": sig,
            "error_full": err_full[:1500],
            "blob_keys": sorted(blob.keys()),
        }
        grouped[sig].append(entry)
        by_repo_and_err[(repo, sig)] += 1
        detailed[doc_id] = entry

    print("\n=== GROUPED BY EXACT ERROR (77 DETERMINISTIC FAILURES) ===", flush=True)
    for sig, items in sorted(grouped.items(), key=lambda kv: -len(kv[1])):
        print(f"\n[{len(items)} tasks] {sig}", flush=True)
        for it in items[:3]:
            print(f"  - {it['source_row']}", flush=True)
            print(f"    full: {it['error_full'][:600]}", flush=True)

    print("\n=== REPO x ERROR MATRIX ===", flush=True)
    for (repo, sig), cnt in by_repo_and_err.most_common():
        print(f"  {cnt:3d} | {repo:25s} | {sig[:120]}", flush=True)

    out_path = StoragePath(EVAL_ROOT) / "swebench-pro/diagnose-pro-v2.json"
    out_path.write_text(json.dumps({"count": len(detailed), "detailed": detailed}, indent=2) + "\n")
    print(f"\nWrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
