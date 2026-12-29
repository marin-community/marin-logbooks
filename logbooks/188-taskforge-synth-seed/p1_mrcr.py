# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build long target-specific recall transcripts from qualified natural documents."""

import argparse
import hashlib
import random
import re

from p1_seeds import REPAIR_OUTPUT, authoring_record, qualified_seed_rows
from p1_specialized import REFERENCES, admit, render_proposals, seal_screened_proposals
from rigging.filesystem.storage_path import StoragePath
from transformers import AutoTokenizer

BANDS = (32_768, 65_536, 131_072)
NEEDLES = (2, 4, 8)
TOKENIZER = "marin-community/marin-tokenizer"
RECALL_REQUEST = "Please retain this passage for later reference."
MAX_CONTEXT_FACTOR = 1.02


def archive_request(excerpt_number: int, filing_id: str) -> str:
    """Ask for the exact archived excerpt with its filing identifier."""
    return (
        f"Please send me the original wording of excerpt {excerpt_number} from the passages you kept for me. "
        f"I'm filing it under {filing_id}. For the archive import, put {filing_id} directly before the excerpt "
        "with no space or other text between them."
    )


def transcript(row, rank, tokenizer, rng):
    """Build one long transcript with separately held-out target passages from the same source."""
    target_size = max((band for band in BANDS if band <= row["token_count"]), default=0)
    if not target_size:
        return None
    needle_count = NEEDLES[(rank // len(BANDS)) % len(NEEDLES)]
    paragraphs = re.split(r"\n\s*\n", row["text"])
    suitable = [
        (index, paragraph.strip()) for index, paragraph in enumerate(paragraphs) if 15 <= len(paragraph.split()) <= 120
    ]
    unique = {}
    for index, passage in suitable:
        unique.setdefault(passage, index)
    if len(unique) < needle_count:
        return None
    selected = rng.sample(sorted(unique), needle_count)
    removed = {unique[passage] for passage in selected}
    body = "\n\n".join(paragraph for index, paragraph in enumerate(paragraphs) if index not in removed)
    filler_tokens = tokenizer.encode(body, add_special_tokens=False)
    target = rng.randrange(needle_count)
    nonce = hashlib.sha256(f"mrcr-final:{row['seed_id']}".encode()).hexdigest()[:12]
    request = archive_request(target + 1, nonce)
    scaffold = "\n".join(
        [request, *(["Continue with the document."] * 32), *([RECALL_REQUEST] * needle_count), *selected]
    )
    scaffold_tokens = len(tokenizer.encode(scaffold, add_special_tokens=False))
    filler_size = target_size - scaffold_tokens + 256
    if len(filler_tokens) < filler_size:
        return None
    filler_tokens = filler_tokens[:filler_size]
    slots = sorted(rng.sample(range(1, 33), needle_count))
    positioned = dict(zip(slots, selected, strict=True))
    events = []
    for turn in range(33):
        if turn in positioned:
            events.append({"role": "user", "content": RECALL_REQUEST})
            events.append({"role": "assistant", "content": positioned[turn]})
        if turn == 32:
            continue
        start = turn * len(filler_tokens) // 32
        end = (turn + 1) * len(filler_tokens) // 32
        events.append({"role": "user", "content": "Continue with the document."})
        events.append(
            {"role": "assistant", "content": tokenizer.decode(filler_tokens[start:end], skip_special_tokens=True)}
        )
    events.append(
        {
            "role": "user",
            "content": request,
        }
    )
    screen = "\n".join(message["content"] for message in events)
    measured = len(tokenizer.encode(screen, add_special_tokens=False))
    if measured < target_size or measured > target_size * MAX_CONTEXT_FACTOR:
        return None
    return {
        **authoring_record(row),
        "transcript": events,
        "context_tokens": measured,
        "answer": nonce + selected[target],
        "nonce": nonce,
        "needles": needle_count,
        "wrong_needle": nonce + selected[(target + 1) % needle_count],
        "missing_nonce": selected[target],
        "blind_template": nonce + "I retained the passage for later reference.",
        "transcript_sha256": hashlib.sha256(screen.encode()).hexdigest(),
        "screen": screen,
    }


def records(rows, tokenizer):
    rng = random.Random(1881432)
    rank = 0
    for row in rows:
        record = transcript(row, rank, tokenizer, rng)
        if record is not None:
            yield record
            rank += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-manifest", type=StoragePath, required=True)
    parser.add_argument("--output", type=StoragePath, default=REPAIR_OUTPUT)
    parser.add_argument("--stage", choices=("all", "render", "seal"), default="all")
    args = parser.parse_args()
    output = args.output / "mrcr"
    if args.stage == "seal":
        seal_screened_proposals("mrcr", output, REFERENCES)
        return
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    candidate_rows = records(qualified_seed_rows(args.seed_manifest, "mrcr"), tokenizer)
    instruction = (
        "Use the exact supplied prior turns and the supplied final request. Use Verifyit exact equality for the "
        "recorded nonce and target passage as the authored oracle reply. Boundary whitespace may be trimmed. "
        "A different needle with the correct nonce, the correct needle without the nonce, and a nonce or template "
        "without the passage must score zero."
    )
    if args.stage == "render":
        render_proposals("mrcr", candidate_rows, instruction, output=args.output)
    else:
        admit("mrcr", candidate_rows, instruction, output=args.output)


if __name__ == "__main__":
    main()
