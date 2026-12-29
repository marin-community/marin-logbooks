# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Assemble the blinded P1 review artifact and a separate provenance key."""

import argparse
import json
import re
from collections import Counter

from export import ORACLE_ANSWER_FILE, with_oracle_answer
from p1_release_index import AUTHOR_MODELS
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import VerifyitGrader, judge_spec
from taskcompendium.runtime.resources import resource_bytes
from taskforge.model.workpiece import WORKPIECE

MAX_ENTRY_BYTES = 31_000
MAX_BUNDLE_BYTES = 8_000_000
TRUNCATED = "\n[truncated for review bundle]"
IDENTITY = re.compile(
    r"(?i)\b(?:teacher[-_][\w.\-]+|deepseek(?:[-_ ]v?4[.1\-\w ]*)?|mistral(?:[-_ ]5[-_ ]flash[-_\w ]*)?|openrouter)\b"
)
SECRET = re.compile(
    r"(?i)(?:\b(?:sk-(?:or-v1-)?[a-z0-9_-]{16,}|AKIA[A-Z0-9]{16}|gh[opusr]_[a-z0-9]{20,}|"
    r"eyJ[a-z0-9_-]{12,}\.[a-z0-9_-]{12,}\.[a-z0-9_-]{12,})\b|"
    r"\b(?:authorization|x-api-key|[a-z_]*(?:api_key|secret_key|password|access_token|openrouter_api_key))"
    r"\s*[:=]\s*(?:[\"'][a-z0-9+/_.=-]{10,}[\"']|bearer\s+[a-z0-9+/_.=-]{10,})|"
    r"https?://[^/@\s]+:[^/@\s]+@|-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----)"
)
CHECKER_FIELDS = (
    "expected",
    "expected_answers",
    "reference",
    "references",
    "choices",
    "tolerance",
    "absolute_tolerance",
    "relative_tolerance",
    "substring",
    "partial_credit",
    "require",
    "required",
    "output",
    "mode",
    "normalize",
)


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def scrub(value):
    if isinstance(value, str):
        return IDENTITY.sub("[identity removed]", SECRET.sub("[credential removed]", value))
    if isinstance(value, (list, tuple)):
        return [scrub(item) for item in value]
    if isinstance(value, dict):
        return {key: scrub(item) for key, item in value.items()}
    return value


def clip(value, limit: int | None):
    if limit is None:
        return value, False
    if isinstance(value, str):
        payload = value.encode()
        if len(payload) > limit:
            return payload[: limit - len(TRUNCATED)].decode("utf-8", errors="ignore") + TRUNCATED, True
        return value, False
    if isinstance(value, list):
        values = [clip(item, limit) for item in value]
        return [item for item, _ in values], any(cut for _, cut in values)
    if isinstance(value, dict):
        fields = [(key, *clip(item, limit)) for key, item in value.items()]
        return {key: item for key, item, _ in fields}, any(cut for _, _, cut in fields)
    return value, False


def review_entry(blinded_id, entry, pins, *, max_bytes: int | None = MAX_ENTRY_BYTES):
    workpiece = WORKPIECE.validate_json(StoragePath(entry["workpiece"]).read_bytes())
    submission = workpiece.submission
    if submission is None or submission.digest != entry["final_digest"]:
        raise ValueError(f"Audit submission changed for {blinded_id}")
    task = submission.task
    oracle_task = task
    if not any(resource.path == ORACLE_ANSWER_FILE for resource in task.resources.oracle):
        author = entry["author_role"]
        counterpart = "mistral" if author == "deepseek" else "deepseek"
        roles = {
            name: {"model": AUTHOR_MODELS[role], "revision": pins[role]}
            for name, role in (("author", author), ("validation_judge", counterpart))
        }
        oracle_task = with_oracle_answer(workpiece, {**entry, "roles": roles})
    answer = next(
        (
            resource_bytes(resource).decode(errors="replace")
            for resource in oracle_task.resources.oracle
            if resource.path == ORACLE_ANSWER_FILE
        ),
        None,
    )
    grader = task.grader
    summary = {"type": grader.kind, "placement": grader.placement.kind if grader.placement else "host"}
    if isinstance(grader, VerifyitGrader):
        summary["checker"] = grader.mode
        summary["settings"] = {key: grader.parameters[key] for key in CHECKER_FIELDS if key in grader.parameters}
    if judge := judge_spec(grader):
        summary["judge_spec"] = {
            "rubric": judge.rubric,
            "criteria": judge.criteria,
            "instructions": judge.system_prompt,
            "prompt_template": judge.prompt_template,
            "reference_answers": judge.references,
            "context_resource": judge.context,
            "label_scores": judge.label_scores,
        }
        if answer is None and judge.references:
            answer = list(judge.references)
    elif answer is None and isinstance(grader, VerifyitGrader):
        answer = next(
            (
                grader.parameters[key]
                for key in ("expected", "expected_answers", "reference", "references")
                if key in grader.parameters
            ),
            None,
        )
    elif not isinstance(grader, VerifyitGrader):
        summary["checker_path"] = getattr(grader, "entrypoint", None)
        summary["reward_contract"] = getattr(grader, "reward", None)
        reward = summary["reward_contract"]
        if hasattr(reward, "model_dump"):
            summary["reward_contract"] = reward.model_dump(mode="json")
    prompt = [event.model_dump(mode="json") for event in task.context.events]
    row = scrub(
        {
            "blinded_id": blinded_id,
            "family": entry["family"],
            "solver_prompt": prompt,
            "answer_type": task.answer_type,
            "answer_format": task.answer_format.model_dump(mode="json"),
            "reference_answer": answer,
            "grader_summary": summary,
            "output_paths": task.output_paths,
            "solver_visible_resources": [resource.path for resource in (*task.resources.all, *task.resources.worker)],
            "oracle_resources": [resource.path for resource in oracle_task.resources.oracle],
            "verifier_resources": [resource.path for resource in task.resources.verifier],
        }
    )
    if max_bytes is None:
        return row, False
    for limit in (32_000, 24_000, 16_000, 10_000, 6_000, 4_000, 2_000, 1_000, 500, 250):
        bounded, cut = clip(row, limit)
        if len(encoded(bounded)) <= max_bytes:
            return bounded, cut
    raise ValueError(f"Cannot fit review packet {blinded_id} within its budget")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("pins", type=StoragePath)
    args = parser.parse_args()
    pins = json.loads(args.pins.read_text())
    key = {}
    rows = []
    truncated = 0
    for phase in ("agentic", "chat"):
        folder = args.root / f"p1/{phase}-v1/pre-release"
        keys = [folder / "audit-key.json", *sorted((folder / "audit-key-readjudicated-*.json").glob(), key=str)]
        for source in keys:
            for blinded_id, entry in sorted(json.loads(source.read_text()).items()):
                if blinded_id in key:
                    raise ValueError("Duplicate blinded audit ID")
                row, cut = review_entry(blinded_id, entry, pins)
                rows.append(row)
                truncated += cut
                key[blinded_id] = {"phase": phase, "packet_key": str(source), **entry}
    if len(rows) != 247:
        raise ValueError(f"Expected 247 blinded entries, got {len(rows)}")
    payload = encoded(rows)
    if len(payload) > MAX_BUNDLE_BYTES or SECRET.search(payload.decode()):
        raise ValueError("Bundle failed the size or credential check")
    target = args.root / "p1/human-audit"
    (target / "review-unblinding-key-v1.json").write_text(json.dumps(key, sort_keys=True))
    (target / "review-bundle-v1.json").write_bytes(payload)
    totals = {
        "rows": len(rows),
        "bytes": len(payload),
        "truncated": truncated,
        "families": Counter(row["family"] for row in rows),
    }
    (target / "review-bundle-v1-receipt.json").write_text(json.dumps(totals, sort_keys=True))
    print("P1_REVIEW_BUNDLE", len(rows), len(payload), truncated, flush=True)


if __name__ == "__main__":
    main()
