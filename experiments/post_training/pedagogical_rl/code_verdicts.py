# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Send batches to a separate CPU grading worker via regional object storage."""

import argparse
import asyncio
import hashlib
import json
import logging
import time
import zlib
from functools import partial
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory

import fsspec
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.post_training.pedagogical_rl.judge import LIMIT, check, grade, grader_factory
from experiments.post_training.pedagogical_rl.programs import Evaluation, problems, summarize

LOG = logging.getLogger(__name__)


async def serve(pool: str, output: str, directory: Path) -> None:
    fs, path = fsspec.core.url_to_fs(output)
    store, source = fsspec.core.url_to_fs(pool)
    valid = {row.id for row in problems(pool)}
    factory = grader_factory(directory)
    await check(factory)
    cases = {}
    index = 0
    last = time.monotonic()
    while time.monotonic() - last < 1800:
        request = f"{path}/requests/{index}.json"
        verdict = f"{path}/verdicts/{index}.json"
        if not fs.exists(request):
            if fs.exists(f"{path}/sent.json") and json.loads(fs.cat_file(f"{path}/sent.json")) == index:
                # Training consumes verdicts synchronously. Standalone evaluations leave
                # their manifest for this CPU worker so the generator can release its GPUs.
                manifest = f"{path}/evaluation.json"
                if fs.exists(manifest):
                    evaluation = Evaluation(**json.loads(fs.cat_file(manifest)))
                    if len(evaluation.digests) != index:
                        raise ValueError("Expected a verdict for each evaluation batch")
                    summarize(fs, path, evaluation)
                LOG.info("Completed %d batches", index)
                return
            await asyncio.sleep(2)
            continue
        data = fs.cat_file(request)
        digest = hashlib.sha256(data).hexdigest()
        if fs.exists(verdict):
            if json.loads(fs.cat_file(verdict))["sha256"] != digest:
                raise ValueError("Mismatched batch on resume")
            index += 1
            continue
        rows = json.loads(data)
        for row in rows:
            key = row["id"]
            if key not in valid:
                raise ValueError("Unexpected problem ID")
            if key not in cases:
                cases[key] = json.loads(zlib.decompress(store.cat_file(f"{source}/cases/{key}.zlib")))
        # A guest may hit its deadline and then fail to close. Preserve the observed
        # timeout across worker failures, bound to the exact request and row.
        deadlines = f"{path}/deadlines/{LIMIT}/{index}/{digest}"
        expired = {int(key.rsplit("/", 1)[1]) for key in fs.glob(f"{deadlines}/*")}
        results = []
        for batch in batched(enumerate(rows), 16):
            results.extend(
                await asyncio.gather(
                    *(
                        (
                            grade(
                                factory,
                                cases[r["id"]],
                                r["code"],
                                on_deadline=partial(fs.pipe_file, f"{deadlines}/{position}", str(LIMIT).encode()),
                            )
                            if r["code"] and position not in expired
                            else asyncio.sleep(0, result=False)
                        )
                        for position, r in batch
                    )
                )
            )
        fs.pipe_file(verdict, json.dumps(dict(sha256=digest, passed=results)).encode())
        LOG.info("Batch %d passed %d of %d", index, sum(results), len(rows))
        index += 1
        last = time.monotonic()
    raise TimeoutError("No new requests for 30 minutes")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    configure_coreweave_s3()
    with TemporaryDirectory() as tmp:
        asyncio.run(serve(args.pool, args.output, Path(tmp)))
