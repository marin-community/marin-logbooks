# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audit historical cut rules against exact archived Mochi response-token prefixes."""

import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.bigmochi_trace_repair import common, prepare, quality, round4_inputs


def audit(item: dict[str, Any]) -> tuple[str, list[str]]:
    """Check the preserved response tokens at the historical cut."""
    if item["original"] is None:
        return "missing_pool_row", []
    raw = next(prepare.read_attempt_records([item["original"]]), None)
    if raw is None or not raw["conversations"]:
        return "missing_archive", []
    messages = raw["conversations"][-1]["messages"]
    offset = item["offset"]
    for index, entry in enumerate(messages):
        if entry["role"] != "assistant":
            continue
        generation = entry.get("generation") or {}
        prompt_ids = generation.get("prompt_token_ids") or []
        response_ids = generation.get("response_token_ids") or []
        if len(prompt_ids) + offset != item["start"] or len(response_ids) <= offset:
            continue
        retained = common.decode(response_ids[:offset], skip_special_tokens=False)
        retained = retained.split(common.START_THINK, 1)[-1].split(common.END_THINK, 1)[0]
        prompt = "\n".join(
            message.get("content") or message.get("content_json") or ""
            for message in messages[:index]
            if message["role"] == "user"
        )
        return "checked", [reason for _, reason in quality.early_cut_issues(prompt, retained, item["family"])]
    return "unresolved_prefix", []


def main() -> None:
    configure_coreweave_s3()
    items = json.loads((round4_inputs.INPUTS / "round4-cut-audit.json").read_text())
    common.mochi_tokenizer()
    counts = defaultdict(Counter)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for item, (status, flags) in zip(items, pool.map(audit, items), strict=True):
            counts[item["round"]][f"{status}:{item['verdict']}"] += 1
            for flag in flags:
                counts[item["round"]][f"{flag}:{item['verdict']}"] += 1
            if flags or status != "checked":
                print("CUT_AUDIT_ROW", item["round"], item["id"], item["verdict"], status, json.dumps(flags), flush=True)
    for round_number, count in sorted(counts.items()):
        print("CUT_AUDIT_TOTAL", round_number, json.dumps(count), flush=True)


if __name__ == "__main__":
    main()
