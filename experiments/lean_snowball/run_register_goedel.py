# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run standard SFT registration (experiments/datakit/register_sft.py) on goedel-prover-v3/iter1 & iter2 in cw-rno2a."""

import json
import logging
import os

os.environ.setdefault("MARIN_PREFIX", "s3://marin-rno2a/marin")

from marin.datakit.download.goedel_prover_v3 import ITERATIONS, REPOSITORY, REVISION, SOURCE_PREFIX
from marin.execution.step_runner import StepRunner
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.datakit.decontam.config import GPU_SCORE_WORKERS, require_decon_models
from experiments.datakit.decontam.items import prepared_items_step
from experiments.datakit.reference_pipeline import require_prebuilt_inputs
from experiments.datakit.register_sft import SftRegistrationRequest, prepared_keys_step, registration_step

REFERENCE_REQUEST_PATH = "s3://marin-rno2a/marin/datakit/sft-request/2026.12.17/proof.json"
KEYS_PATH = "s3://marin-rno2a/marin/datakit/decontam/_keys_01e772da"
REQUEST_OUT_DIR = "s3://marin-rno2a/marin/datakit/sft-request/2026.12.17"

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    configure_coreweave_s3()

    ref = SftRegistrationRequest.model_validate_json(StoragePath(REFERENCE_REQUEST_PATH).read_bytes())
    logger.info("Loaded pinned tokenizer=%s chat_template=%s from %s", ref.tokenizer.uri, ref.chat_template.uri, REFERENCE_REQUEST_PATH)

    require_prebuilt_inputs([prepared_items_step(), prepared_keys_step(KEYS_PATH)])
    require_decon_models()

    steps = []
    for iteration in ITERATIONS:
        registry_source = f"{SOURCE_PREFIX}/{iteration}"
        request = SftRegistrationRequest(
            registry_source=registry_source,
            source_id=registry_source,
            variant_id=iteration,
            repository=REPOSITORY,
            revision=REVISION,
            tokenizer=ref.tokenizer,
            chat_template=ref.chat_template,
        )
        req_path = prefix_join(REQUEST_OUT_DIR, f"goedel_prover_v3_{iteration}.json")
        StoragePath(req_path).write_text(request.model_dump_json(indent=2) + "\n")
        step = registration_step(
            request,
            score_workers=GPU_SCORE_WORKERS,
            keys_path=KEYS_PATH,
        )
        logger.info("Planned registration for %s -> %s (request=%s)", registry_source, step.output_path, req_path)
        steps.append((registry_source, step))

    StepRunner().run([s for _, s in steps], max_concurrent=2)

    for registry_source, step in steps:
        receipt_path = prefix_join(step.output_path, "receipt.json")
        receipt = json.loads(StoragePath(receipt_path).read_text())
        logger.info("=== RECEIPT %s: %s ===", registry_source, receipt_path)
        logger.info("%s", json.dumps(receipt, indent=2)[:4000])


if __name__ == "__main__":
    main()
