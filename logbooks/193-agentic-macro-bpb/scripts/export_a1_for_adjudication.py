# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Export enriched A1 dev or BLIND holdout items for manual label adjudication (COORD-2310-a1-labels).

Runs inside an in-region CPU Iris job (0 GPUs, zero Mac S3 reads).
- Enriches items with source choice-bank metadata (turn_third, choice_tiers) and, for math_code items
  containing Python code, runs a bounded 3s subprocess execution check on gold vs candidate snippets.
- For `--split dev`, optionally attaches saved judge verdicts (`--dev-verdicts-paths`) to flag every
  disagreement (false accept / false reject) for adjudication.
- For `--split holdout`, strictly REFUSES any judge-verdict input so holdout adjudication is 100% BLIND.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate_a1_judge import SPLIT_SEED, stratified_dev_holdout_split

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("amb193.export_a1_adj")

PY_CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
JSON_CODE_RE = re.compile(r'"code"\s*:\s*"((?:\\.|[^"\\])*)"')


def _extract_python_snippet(action_text: str) -> str | None:
    m = PY_CODE_RE.search(action_text)
    if m and len(m.group(1).strip()) >= 10:
        return m.group(1).strip()
    m2 = JSON_CODE_RE.search(action_text)
    if m2:
        try:
            code = json.loads('"' + m2.group(1) + '"')
            if isinstance(code, str) and len(code.strip()) >= 10:
                return code.strip()
        except Exception:
            pass
    return None


def _exec_python_safe(code: str, timeout: float = 3.0) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout,
            env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"},
        )
        return {
            "rc": proc.returncode,
            "stdout": proc.stdout.strip()[:240],
            "stderr": proc.stderr.strip()[:160],
        }
    except subprocess.TimeoutExpired:
        return {"rc": -1, "stdout": "", "stderr": "TIMEOUT"}
    except Exception as exc:
        return {"rc": -2, "stdout": "", "stderr": str(exc)[:120]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Export A1 dev or BLIND holdout items for adjudication.")
    parser.add_argument("--pilot-data-root", required=True)
    parser.add_argument("--split", required=True, choices=("dev", "holdout"))
    parser.add_argument("--dev-verdicts-paths", nargs="*", default=[])
    parser.add_argument("--only-disagreements", action="store_true")
    parser.add_argument("--domains", nargs="*", default=None)
    args = parser.parse_args()

    if args.split == "holdout" and (args.dev_verdicts_paths or args.only_disagreements):
        raise ValueError("Holdout export MUST remain strictly BLIND to judge verdicts!")

    configure_coreweave_s3()
    a1_data = json.loads(StoragePath(prefix_join(args.pilot_data_root, "a1_calibration.json")).read_text())
    dev_items, holdout_items = stratified_dev_holdout_split(a1_data["items"], seed=SPLIT_SEED)
    items = dev_items if args.split == "dev" else holdout_items

    # Load optional dev judge verdicts
    verdicts_by_id: dict[str, dict[str, Any]] = {}
    for vp in args.dev_verdicts_paths:
        vdata = json.loads(StoragePath(vp).read_text())
        jid = vdata.get("judge_id", vp.rsplit("/", 1)[-1])
        for rname, rres in vdata.get("dev_results", {}).items():
            for row in rres.get("item_verdicts", []):
                verdicts_by_id.setdefault(row["id"], {})[f"{jid}:{rname}"] = {
                    "verdict": row["verdict"],
                    "parse_ok": row["parse_ok"],
                    "diff": row.get("diff", ""),
                }

    out_items: list[dict[str, Any]] = []
    for it in sorted(items, key=lambda x: (x["domain"], x["label"], x["id"])):
        if args.domains and it["domain"] not in args.domains:
            continue
        jv = verdicts_by_id.get(it["id"], {})
        disagree = False
        for v in jv.values():
            expected = "MATCH" if it["label"] == "acceptable" else "MISS"
            if v["verdict"] != expected:
                disagree = True
        if args.only_disagreements and not disagree:
            continue
        rec: dict[str, Any] = {
            "id": it["id"],
            "domain": it["domain"],
            "label": it["label"],
            "source_tier": it["source_tier"],
            "jaccard": it.get("jaccard"),
            "context": it["context"],
            "gold_action": it["gold_action"],
            "candidate_action": it["candidate_action"],
        }
        if it["domain"] == "math_code":
            gc = _extract_python_snippet(it["gold_action"])
            cc = _extract_python_snippet(it["candidate_action"])
            if gc:
                rec["gold_exec"] = _exec_python_safe(gc)
            if cc:
                rec["cand_exec"] = _exec_python_safe(cc)
        if args.split == "dev" and jv:
            rec["judge_verdicts"] = jv
            rec["any_judge_disagree"] = disagree
        out_items.append(rec)

    logger.info("Exporting %d %s items (only_disagreements=%s)", len(out_items), args.split, args.only_disagreements)
    print(f"A1_ADJ_{args.split.upper()}_BEGIN")
    for rec in out_items:
        print(json.dumps(rec, ensure_ascii=False, separators=(",", ":")))
    print(f"A1_ADJ_{args.split.upper()}_END")


if __name__ == "__main__":
    main()
