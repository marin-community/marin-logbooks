"""Check the compact-loop experiment's three requests against the original EP4 worker."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import httpx
from cohort_makespan import MODEL, freeze_turns
from rank_local_workers import WORKER_OPTIONS
from experiments.evaluation.knotmeter.replicated_h100_probe import wait_ready


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()
    root = Path(os.environ["IRIS_OUTPUT_DIR"])
    warm, _ = freeze_turns(args.bundle, 1, "h100-makespan-1-warmup")
    longest = {}
    for turn in warm:
        if turn.root not in longest or len(turn.prompt) > len(longest[turn.root].prompt):
            longest[turn.root] = turn
    command = [
        sys.executable,
        "-m",
        "experiments.evaluation.knotmeter.native_snowball_probe",
        "--weights",
        str(args.weights),
        "--ready-file",
        str(root / "ready"),
        *WORKER_OPTIONS,
        "--kv-cache-contexts",
        "24",
        "--max-seqs-in-prefill",
        "8",
        "--max-retained-prompts",
        "128",
    ]
    with (root / "worker.log").open("w") as out:
        worker = subprocess.Popen(
            command,
            env=os.environ | {"JAX_PLATFORMS": "cuda,cpu", "XLA_PYTHON_CLIENT_MEM_FRACTION": ".95"},
            stdout=out,
            stderr=subprocess.STDOUT,
        )
        try:
            (url,) = wait_ready([worker], [root])
            result = []
            with httpx.Client(timeout=600, trust_env=False) as client:
                for turn in sorted(longest.values(), key=lambda t: len(t.prompt))[::3]:
                    resp = client.post(
                        url + "/v1/completions",
                        json={
                            "model": MODEL,
                            "prompt": turn.prompt,
                            "temperature": 1.0,
                            "seed": 42,
                            "max_tokens": 4,
                            "return_token_ids": True,
                            "logprobs": 1,
                        },
                    )
                    resp.raise_for_status()
                    choice = resp.json()["choices"][0]
                    result.append(
                        {
                            "length": len(turn.prompt),
                            "tokens": choice["token_ids"],
                            "logprobs": choice["logprobs"]["token_logprobs"],
                        }
                    )
            (root / "per-layer-parity.json").write_text(json.dumps(result))
            print("PER_LAYER_ORACLE " + json.dumps(result), flush=True)
        finally:
            worker.terminate()
            try:
                worker.wait(20)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()


if __name__ == "__main__":
    main()
