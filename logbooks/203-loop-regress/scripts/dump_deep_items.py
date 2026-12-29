# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Print complete compact item-by-item forensics and clean-vs-loop enrichment from deep_0CD_heldout.json."""

from __future__ import annotations

import json
from typing import Any

import rigging.filesystem.factory as fs_factory

IN_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/regressions/deep_0CD_heldout.json"


def _one_line(s: str | None, limit: int = 180) -> str:
    if not s:
        return ""
    return " ".join(str(s).split())[:limit]


def main() -> int:
    fs, p = fs_factory.url_to_fs(IN_S3)
    with fs.open(p, "rb") as f:
        data = json.loads(f.read().decode("utf-8"))

    out: dict[str, Any] = {"name": data["name"], "groups": []}
    for g in data["groups"]:
        g_out: dict[str, Any] = {"group": g["group"], "arms": {}}
        for arm, r in g["results"].items():
            items = r["losses_items"]
            clean_items = [x for x in items if x["loss_category"] not in ("edited_new_runaway_loop", "edited_length_stop_truncation")]
            loop_items = [x for x in items if x["loss_category"] in ("edited_new_runaway_loop", "edited_length_stop_truncation")]
            compact_items = []
            for x in items:
                det = x["edited_detectors"]
                pdb = x.get("pdbthink_row") or {}
                compact_items.append(
                    {
                        "bench": x["bench"],
                        "short_key": x["short_key"],
                        "cat": x["loss_category"],
                        "near_miss": x.get("format_near_miss"),
                        "pt": x["prompt_tokens"],
                        "a0_tok": x["arm0_tokens"],
                        "ed_tok": x["edited_tokens"],
                        "stop": x["edited_stop_reason"],
                        "end_think": x["edited_has_end_think"],
                        "p198": x["edited_period"],
                        "onset": x["edited_onset"],
                        "sky8": det["skyrl_suffix_8"]["hit"],
                        "sky4": det["skyrl_suffix_4"]["hit"],
                        "jais": det["jais_4copy_char"]["hit"],
                        "cheap115": x["edited_cheap_115"],
                        "m110": x["extraction_110"]["merged_boundary_110"],
                        "gpqa_mm": x["extraction_110"]["gpqa_extraction_mismatch"],
                        "gold": x["gold_answer"],
                        "a0_ext": x["arm0_stored_extracted"],
                        "ed_ext": x["edited_stored_extracted"],
                        "ed_gpqa_pt": x["extraction_110"]["edited_indep_gpqa_post_think"],
                        "if_fail_strict": x["ifbench_failed_strict_types"],
                        "if_fail_loose": x["ifbench_failed_loose_types"],
                        "if_loose_acc": x["ifbench_loose_prompt_acc"],
                        "arc_diff": x["arc_grid_diff"],
                        "arc_reason": x["arc_reason"],
                        "pdb_schema": pdb.get("answer_schema"),
                        "pdb_cluster": pdb.get("cluster"),
                        "gqa_a0": (x.get("genomeqa_parsing_arm0") or {}).get("answer"),
                        "gqa_ed": (x.get("genomeqa_parsing_edited") or {}).get("answer"),
                        "prompt": _one_line(x["prompt_preview"], 220),
                        "a0_fin": _one_line(x["arm0_final"], 260),
                        "ed_fin": _one_line(x["edited_final"], 260),
                        "ed_think_tail": _one_line(x["edited_reasoning_tail"], 200) if not x["edited_final"] else "",
                    }
                )
            g_out["arms"][arm] = {
                "n_total_losses": len(items),
                "n_loop_or_trunc_losses": len(loop_items),
                "n_clean_nonloop_losses": len(clean_items),
                "clean_trace_ge_2048": sum(1 for x in clean_items if x["arm0_tokens"] >= 2048),
                "loop_trace_ge_2048": sum(1 for x in loop_items if x["arm0_tokens"] >= 2048),
                "items": compact_items,
            }
        out["groups"].append(g_out)

    print("DUMP_ITEMS_BEGIN")
    print(json.dumps(out, indent=2))
    print("DUMP_ITEMS_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
