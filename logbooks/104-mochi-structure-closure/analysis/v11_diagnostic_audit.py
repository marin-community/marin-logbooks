# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audit which numerical causes the existing v11 archive can distinguish.

This reads the bounded 64-answer archive, never weights, and allocates no GPUs.
Write the aggregate output outside the repository. No private answer text or
token IDs are emitted.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.post_training.mismatch_probe.metrics import comparison_metrics
from experiments.post_training.mismatch_probe.report import ArchiveData, load_archive

ARCHIVE = (
    "s3://marin-us-east-08a/marin/users/benfeuer/mochi-structure-closure/runs/" "qualification/2026.12.02.11/mismatch"
)
PROBE_HASH = "sha256:ce53711f797e8f06210e8817e4a56fa3c35153c7b6bde59174b09e252a0c892d"
COMMIT_TOKEN = "12a90ca6654e4fe8bada92291f53477a"
COMPARISONS = {
    "replay_vs_generation": ("trainer@0:router_replay", "vllm.generate@0"),
    "replay_vs_uncached_rescore": ("trainer@0:router_replay", "vllm.rescore@0"),
    "uncached_rescore_vs_generation": ("vllm.rescore@0", "vllm.generate@0"),
    "native_repeat_vs_native": ("trainer@0:repeat", "trainer@0:native"),
}
METRICS = ("tokens", "k3", "abs_mean", "abs_p99", "abs_max")


def audit(archive: ArchiveData) -> dict:
    if (
        len(archive.probes) != 64
        or archive.manifest.probe_hash != PROBE_HASH
        or not archive.commit_token.startswith(f"CommitToken(commit_id='{COMMIT_TOKEN}', sequence=8,")
    ):
        raise ValueError("Expected the exact sealed v11 archive and 64-answer panel")
    if any(
        row.prompt_token_ids != row.trainer_prompt_ids or row.vllm_output_ids != row.trainer_input_ids
        for row in archive.probes
    ):
        raise ValueError("Frozen trainer/generation token identities differ")
    result = {
        "archive": ARCHIVE,
        "commit_token": archive.commit_token,
        "probe_hash": PROBE_HASH,
        "samples": len(archive.probes),
        "score_rows": sum(len(rows) for rows in archive.scores.values()),
        "scorings": {name: len(rows) for name, rows in sorted(archive.scores.items())},
        "batch_layout": json.loads(archive.manifest.batch_layout_json),
        "comparisons": {},
        "routes": {},
    }
    masks = [row.loss_mask for row in archive.probes]
    for label, (target, reference) in COMPARISONS.items():
        metrics = comparison_metrics(
            [archive.scores[target][row.sample_id].logprobs for row in archive.probes],
            [archive.scores[reference][row.sample_id].logprobs for row in archive.probes],
            masks,
        )
        result["comparisons"][label] = {name: metrics[name] for name in METRICS}
    for name, scores in sorted(archive.scores.items()):
        if not name.startswith("trainer@"):
            continue
        valid_count = ordered_count = set_count = loss_count = response_count = 0
        for probe in archive.probes:
            source = np.frombuffer(probe.routed_experts, dtype=probe.routed_experts_dtype).reshape(
                probe.routed_experts_shape
            )
            score = scores[probe.sample_id]
            actual = np.frombuffer(score.expert_choices, dtype=score.expert_choices_dtype).reshape(
                score.expert_choices_shape
            )
            if source.shape != actual.shape:
                raise ValueError("Captured and observed expert layouts differ")
            valid = np.asarray(probe.route_valid_mask, dtype=bool)
            loss = np.asarray(probe.loss_mask, dtype=bool)
            valid_count += int(valid.sum())
            ordered_count += int(((source == actual).all(axis=-1) & valid).sum())
            set_count += int(((np.sort(source, axis=-1) == np.sort(actual, axis=-1)).all(axis=-1) & valid).sum())
            loss_count += int((valid & loss[:, None]).sum())
            response_count += int(np.prod(source.shape[:2]))
        result["routes"][name] = {
            "response_layer_rows": response_count,
            "valid_response_layer_rows": valid_count,
            "loss_response_layer_rows": loss_count,
            "ordered_matches": ordered_count,
            "set_matches": set_count,
        }
    result["unmeasured"] = [
        "Repeated same-state scoring with identical fixed routes and layout",
        "Frozen-reference scoring on the 64 archived answers",
        "Generation-time prompt routes and router mixture weights",
        "Independent same-state optimizer-update repeat",
    ]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    configure_coreweave_s3()
    result = audit(load_archive(ARCHIVE))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"comparisons": result["comparisons"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
