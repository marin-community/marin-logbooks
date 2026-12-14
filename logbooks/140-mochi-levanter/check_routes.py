# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare the archived TP1 192-client runs without and with HTTP action capture."""

import argparse
import hashlib
import json
from pathlib import Path

from .capacity_report import examine

PLAIN = "4d0d98fbeff768be950561790861f563662062f1cb5db50b19f66f0ad290ca8e"
CAPTURED = "e0ca993b43dc280787052c26ecda635660bb8e381676d082c30b6cf88c376246"


def read(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Unexpected capacity receipt digest")
    receipt = json.loads(raw)
    if receipt["arm"] != "tp1" or receipt["window"] != "192":
        raise ValueError("Expected the 192-client plain TP1 configuration")
    if receipt["check"]["n"] != 32 or not 0.9 <= receipt["check"]["argmax_agreement"] <= 1:
        raise ValueError("Incomplete or failed reference probes")
    return receipt


def compare(plain, captured):
    """Check full-run action coverage separately from the shorter throughput window."""
    if any(k in plain for k in ("capture", "verified_requests", "checked_actions")):
        raise ValueError("Expected the no-capture control")
    baseline, result = examine(plain), examine(captured)
    complete = result["complete"]
    if not (
        captured["capture"] == "processed_logprobs_0_full_routes"
        and captured["checked_actions"] == complete["generated"] == complete["http_tokens_from_completions"]
        and captured["verified_requests"] == complete["starts"] == complete["http_completions"]
    ):
        raise ValueError("Responses through drain must match every reported action and request")
    return dict(
        verified_requests=captured["verified_requests"],
        checked_actions=captured["checked_actions"],
        plain=baseline["measured"],
        captured=result["measured"],
        rate_change_percent=100 * (result["rate"] / baseline["rate"] - 1),
        captured_blocks=result["blocks"],
        captured_partial=result["partial"],
        captured_cap_fraction=result["active_cap_fraction"],
        captured_running=result["running"],
        captured_peak_kv=result["max_kv"],
        twelve_engine_projection=result["fleets"][12],
        with_longer_sync=result["slower_sync"][12],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plain", type=Path)
    parser.add_argument("captured", type=Path)
    args = parser.parse_args()
    comparison = compare(read(args.plain, PLAIN), read(args.captured, CAPTURED))
    print(json.dumps(comparison, indent=2, allow_nan=False))
