"""Seal a complete Phase 2b Harbor archive if the worker's outcome wrapper rejected coverage."""

import argparse
import json
from types import SimpleNamespace

from marin.evaluation.harbor.driver_config import preflight_harbor_configs
from phase2b_evaluate import POLICY, RUN_ID, score_results
from rigging.filesystem.conditional_object import ConditionalWriteError, conditional_object
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("result")
    parser.add_argument("summary")
    args = parser.parse_args()

    configure_coreweave_s3()
    archive = json.loads(StoragePath(args.result).read_text())
    if not archive.get("finished_at") or archive.get("n_total_trials") != 800:
        raise ValueError("Harbor archive must have a terminal 800-trial manifest before sealing")
    if archive.get("id") != "1e016395-a313-4785-8588-a5476e02f66f":
        raise ValueError("Unexpected original Harbor job identity")

    destination = conditional_object(args.summary)
    if existing := destination.read():
        summary = json.loads(existing.data)
    else:
        (configuration,) = preflight_harbor_configs(((POLICY, {}),), judge_model=None)
        summary = score_results(SimpleNamespace(config=configuration), args.output)
        payload = (json.dumps(summary, indent=2) + "\n").encode()
        try:
            destination.write(payload, expected_version=None)
        except ConditionalWriteError:
            existing = destination.read()
            if existing is None or existing.data != payload:
                raise

    if summary["run_id"] != RUN_ID or summary["assigned"] != 800:
        raise ValueError("Unexpected summary identity")
    print(json.dumps({key: summary[key] for key in ("run_id", "assigned", "reward_available", "pass@1", "pass@8")}))


if __name__ == "__main__":
    main()
