# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Extract paired GPQA measurements. Keep both output files in private scratch storage."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from evalrecords.rollout_results import SCORED_OUTCOMES, benchmark_scores, logical_samples, terminal_attempts
from finestore.reader import ReadView
from loop_onset import detect_strict_loop
from taskcompendium.importers.evalchemy.scorers.choices import extract_gpqa_answer
from tok_helpers import reconstruct_tokens
from transformers import AutoTokenizer

ARMS = ("arm0-baseline", "armC-brake-boost", "armD-pushpull-L46")
GPQA = "gpqa-diamond"
BOX = re.compile(r"\\boxed\s*\{\s*([A-D])\s*\}")
COMMITMENT = re.compile(
    r"(?:\\boxed\s*\{\s*|(?i:\b(?:the\s+)?(?:final |correct )?(?:answer|choice|option)"
    r"\s*(?:is|would be|must be|:|=)\s*(?:option\s*)?)[\s\*($\\{}]*)([A-D])\b"
)


def read_arm(root: Path, arm: str, tokenizer, private: Path) -> list[dict]:
    """Join terminal attempts, scores, and original assistant messages at a fixed snapshot."""
    reader = ReadView(str(root / arm / "results"))
    attempts = terminal_attempts(reader)
    primary = benchmark_scores(reader, include_trials=True)[GPQA].primary_trials
    samples = {(s["trial_id"], s["doc_id"]): s for s in logical_samples(reader)}
    assert primary and len(attempts) == len(primary) == len(samples) == 240
    assert set(attempts) == set(primary)
    blobs = reader.read_blobs([v["result_blob"] for v in attempts.values()])
    rows = []
    for key, attempt in sorted(attempts.items()):
        dataset, source, trial = key
        assert attempt["outcome"] in SCORED_OUTCOMES
        uid = f"{source}::t{trial}"
        sample = samples[(f"{dataset}/{trial}/{attempt['retry']}", attempt["task_id"])]
        raw = json.loads(blobs[attempt["result_blob"]])
        (step,) = raw["conversations"][-1]["steps"]
        message = step["turn"]["metadata"]["evaluation_raw_message"]
        final = message.get("content") or ""
        reason = message.get("reasoning") or message.get("reasoning_content") or ""
        score = primary[key][0]
        assert score in (0, 1) and score == sample["grading"]["score"]
        expected = raw["grade"]["detail"]["expected"]
        assert expected in ("A", "B", "C", "D")
        _, ids, token_source, _ = reconstruct_tokens(tokenizer, sample, raw)
        match = detect_strict_loop(ids)
        prompt = json.dumps(sample["prompt_messages"], sort_keys=True)
        # Use an explicit choice in reasoning only. An isolated option, a formula or the final
        # message itself provides too little evidence of an earlier commitment.
        early = COMMITMENT.search(reason)
        boxes = BOX.findall(final)
        selected = extract_gpqa_answer(final)
        suffix = reason[early.end() :] + "\n\n" + final if early else ""
        outcome = "absent"
        if early:
            outcome = ("right" if early[1] == expected else "wrong") + ("_same" if early[1] == selected else "_changed")
        blind_id = hashlib.sha256(f"208/{arm}/{uid}".encode()).hexdigest()[:16]
        # This private artifact contains no question, model ID, verdict, gold label or score.
        with (private / f"{blind_id}.json").open("x") as f:
            json.dump(dict(reason=reason, final=final), f)
        n = attempt["completion_tokens"]
        assert n is not None
        rows.append(
            dict(
                arm=arm,
                uid=uid,
                question=source,
                trial=trial,
                blind_id=blind_id,
                prompt=hashlib.sha256(prompt.encode()).hexdigest(),
                correct=bool(score),
                tokens=n,
                token_source=token_source,
                stop=attempt["stop_reason"],
                capped=attempt["stop_reason"] == "length" or n >= 131072 - 64,
                period=match.period if match else 0,
                onset=match.onset_resp if match else None,
                nonempty=bool(final.strip()),
                box=bool(boxes),
                box_correct=bool(boxes and boxes[-1] == expected),
                extraction_matches=bool((selected == expected) == bool(score)),
                early=outcome,
                after=len(tokenizer.encode(suffix, add_special_tokens=False)) if early else None,
                explicit_target_in_judge="expected" in json.dumps(sample["grading"])[:4000],
                score_in_judge="score" in json.dumps(sample["grading"])[:4000],
            )
        )
    assert len({r["uid"] for r in rows}) == 240
    assert Counter(r["question"] for r in rows).most_common()[0][1] == 3
    assert len({r["question"] for r in rows}) == 80
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshots", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("scratch", type=Path)
    args = parser.parse_args()
    args.scratch.mkdir(mode=0o700)
    private = args.scratch / "blind"
    private.mkdir(mode=0o700)
    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer), local_files_only=True)
    paired = {}
    with (args.scratch / "trials.jsonl").open("x") as dest:
        for arm in ARMS:
            rows = read_arm(args.snapshots, arm, tokenizer, private)
            prompts = {row["uid"]: row["prompt"] for row in rows}
            if paired:
                assert prompts == paired
            paired = prompts
            for row in rows:
                print(json.dumps(row), file=dest)
            print(arm, "validated", len(rows), "trials", flush=True)


if __name__ == "__main__":
    main()
