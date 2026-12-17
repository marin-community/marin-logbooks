# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Publish the repaired curriculum_easy release to a private open-athena dataset repository.

Uploads the repaired tasks.parquet, a dataset card, and a receipt manifest that lists every
changed or excluded ID with its reason, then verifies the committed files by read-back hash and
prints the pinned revision.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO = "open-athena/task-trove-curriculum-easy-qc-20261215-v1"
SOURCE = "s3://marin-us-east-02a/marin/users/benfeuer/atlas-repair/curriculum-easy-daytona-20261212-v4/tasks.parquet"
SOURCE_SHA256 = "42860414cc00406f6a0a6faeadad51e2936d9ef4e77369ddfdc9679866bb5794"
NEW_LOCK = "s3://marin-us-east-02a/marin/images/env-fc2c155fd0c2eb6c/2026.10.08/requirements.lock"

CARD = """---
license: other
---

# TaskTrove curriculum-easy QC release (2026-12-15)

Repaired derivative of the curriculum-easy daytona verifier release consumed by selection
`mochi-combined-105-115-native@2026.12.13.1` (source `open-athena/task-trove-dcagent-exp-rpt-curriculum-easy-4940c584-retained-20261116-v1@7a71017f7c78bfc7938a42e28709467fa0b08908`,
lowered to `s3://marin-us-east-02a/marin/users/benfeuer/atlas-repair/curriculum-easy-daytona-20261212-v4/tasks.parquet`).

QC lane for launch27 run `abc4bd0253f4` (issues #12695, #12449). The pinned grader
environment could not grade 25 task IDs (fail-closed invalid-task verdicts). This release
repairs 22 of them and drops 3 with evidence; every unrepaired row is byte-identical to the
pinned source.

Repairs (all verified on Iris in-region, job `qc-curriculum-validation-repaired-20261215-v1`
and `qc-curriculum-validation-riocogeo-20261215-v1`; every repaired task scores 0.0 on an empty
submission and 1.0 on a reference solution in the new grader environment):

- verifier test import contracts fixed to the prompt-declared deliverable module (one line per
  test, all assertions byte-identical), plus two tests-dir conftest bootstraps (Django settings,
  spaCy pre-E966 add_pipe) and one candidate-fail-closed loader guard (autolamella, py);
- `candidate_modules` corrected to the declared deliverable where the list omitted it;
- verifier environment switched to the extended curriculum grader lock
  `{new_lock}` (adds rasterio 1.5.2, gensim 4.4.0, spacy 3.8.16, pscript 0.8.1 to the
  already-declared torch 2.14.1, tensorflow 2.21.0, pyarrow 26.0.0, shapely 2.2.0, boto3,
  pytest-asyncio, vcrpy pins; `EXCLUDE_NEWER` 2026-10-14 unchanged).

Exclusions (fail-closed evidence in the receipt): pymc3 (Theano-PyMC cannot build on the pinned
Python 3.12), conky_manager (prompt and test describe different deliverables), gather_tree
(the prompt's stated traversal contradicts the hidden tests and the real TensorFlow-Addons
kernel).

Private pending release; upstream provenance `open-thoughts/TaskTrove @ 02923004846e4e73862c20962f823a6d05100e7a`,
importer revision 5. Graders keep failing closed: missing deliverables score 0, invalid
specifications raise.
"""


def sha256_file(path: Path) -> str:
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--release", required=True, type=Path, help="repaired tasks parquet to upload")
    parser.add_argument("--receipt", required=True, type=Path, help="build receipt JSON")
    args = parser.parse_args()

    tasks_path = args.release
    receipt = json.loads(args.receipt.read_text())
    tasks_sha256 = receipt["tasks_sha256"]
    assert sha256_file(tasks_path) == tasks_sha256

    api = HfApi()
    api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
    api.upload_file(path_or_fileobj=str(tasks_path), path_in_repo="tasks.parquet", repo_id=REPO, repo_type="dataset")
    api.upload_file(
        path_or_fileobj=CARD.format(new_lock=NEW_LOCK).encode(),
        path_in_repo="README.md",
        repo_id=REPO,
        repo_type="dataset",
    )

    manifest = {
        "version": "2026.12.15.1",
        "source": SOURCE,
        "source_sha256": SOURCE_SHA256,
        "rows": receipt["rows"],
        "source_rows": receipt["source_rows"],
        "tasks_sha256": tasks_sha256,
        "grader_lock": NEW_LOCK,
        "unrepaired_rows_byte_identical": True,
        "validation": {
            "gate": "every repaired task: empty submission scored 0.0, reference submission scored 1.0",
            "jobs": [
                "iris:/benfeuer/qc-curriculum-repro-empty-20261215-v4",
                "iris:/benfeuer/qc-curriculum-reference-pinned-20261215-v3",
                "iris:/benfeuer/qc-curriculum-validation-repaired-20261215-v1",
                "iris:/benfeuer/qc-curriculum-validation-riocogeo-20261215-v1",
                "iris:/benfeuer/qc-curriculum-grader-env-20261215-v1",
            ],
        },
        "changed": receipt["changed"],
        "excluded": receipt["excluded"],
    }
    api.upload_file(
        path_or_fileobj=(json.dumps(manifest, indent=1) + "\n").encode(),
        path_in_repo="manifest.json",
        repo_id=REPO,
        repo_type="dataset",
    )

    revision = api.list_repo_commits(REPO, repo_type="dataset")[0].commit_id
    committed_tasks = Path(hf_hub_download(REPO, "tasks.parquet", repo_type="dataset", revision=revision))
    committed_manifest = Path(hf_hub_download(REPO, "manifest.json", repo_type="dataset", revision=revision))
    assert sha256_file(committed_tasks) == tasks_sha256, "committed tasks.parquet hash mismatch"
    assert json.loads(committed_manifest.read_text()) == manifest, "committed manifest mismatch"
    print(json.dumps({"repo": REPO, "revision": revision, "tasks_sha256": tasks_sha256, "rows": manifest["rows"]}))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
