# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pin and verify the archived Snowball research inputs."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

CHECKPOINT = "snowball_v025"
BUCKET = "s3://marin-rno2a"
EVAL_ROOT = f"{BUCKET}/marin/experiments/snowball-v02-merge-20261226/m1-d-full-december"
TOKENIZER = f"{BUCKET}/marin/checkpoints/snowball/v02-merge-20261226/m1-d"
RUN_MANIFEST = Path(__file__).with_name("december-m1d-runs.json")
RAW_LOGBOOKS = "https://raw.githubusercontent.com/marin-community/marin-logbooks"
AUDIT_115 = "4d6609db2c6996013ee98d8a1c6c182b8c776a7d/logbooks/115-mochi-loop-audit/scripts"
SNAPPY = "f15e194ad9895aa2b8c7aeb68d8f0c01f8c5d935/logbooks/203-loop-regress/scripts"
ARCHIVED_SCRIPTS = {
    AUDIT_115: {
        "stage1_cheap_and_sample": "71268d8c945dbd6fd923c002aa047a76a4fcc9aa7aa272fb3dd7135249474797",
        "stage2_llm_judge": "9edcb8063059ddb7cf5e2af920f9e3f883e6f9ca1909092e3fb87f040dd8cce2",
        "stage3_aggregate": "6fc8f00e43d1e1e0a43c7cc6537188597499ab38f79c4cdf76eb3c8cc30c6f3f",
    },
    SNAPPY: {
        "audit_strict198_stage": "c923e17df880b5fc7863fa1e1be3a728af2d70af460d5ae7e480ff4158de5bb8",
        "loop_onset": "88eebdb4a42be9077d0ef65764f180ac6aeb82d5db19a54e5c32a7d67fd30858",
        "tok_helpers": "182ac0b679496a01e2f4671b6f297383df6beb95434be31b23f9536300715b65",
        "audit_arms": "3a7be9d6eadb296a8058d99bfda0f8a893c722e990646b4d46de1e37716caf64",
        "audit_mxfp8_23fam": "ff923ec37afed2f965513a78d0617c48d6175bbacefb8d75b063ef83aa778b03",
        "detectors_3way": "4962f42344d9cd99ac40f47a26ffb2ff8e847ab47644d8e0433a72009c245aff",
    },
}


def fetch_audit_sources(directory: Path, sources: dict[str, dict[str, str]] = ARCHIVED_SCRIPTS) -> None:
    """Fetch and verify the small, immutable upstream scripts."""
    for root, scripts in sources.items():
        for script, digest in scripts.items():
            filename = f"{script}.py"
            with urlopen(f"{RAW_LOGBOOKS}/{root}/{filename}", timeout=30) as response:
                source = response.read(128 * 1024)
            if hashlib.sha256(source).hexdigest() != digest:
                raise ValueError(f"Archived script checksum mismatch for {filename}")
            (directory / filename).write_bytes(source)
