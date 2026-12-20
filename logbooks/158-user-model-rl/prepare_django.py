# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare SWE-bench Verified source snapshots with the upstream test patch applied."""

import argparse
import json
import subprocess
import tarfile
from pathlib import Path

import pyarrow.parquet as pq
from django_grades import SUITES
from huggingface_hub import hf_hub_download

REVISION = "c104f840cc67f8b6eec6f759ebc8b2693d585d4a"


def prepare(root: Path) -> None:
    data = hf_hub_download(
        "princeton-nlp/SWE-bench_Verified", "data/test-00000-of-00001.parquet", repo_type="dataset", revision=REVISION
    )
    for row in pq.read_table(data).to_pylist():
        if row["instance_id"] not in SUITES:
            continue
        case = root / row["instance_id"]
        case.mkdir(parents=True)
        (case / "row.json").write_text(json.dumps(row))
        sha = row["base_commit"]
        archive = case / "src.tar.gz"
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "2",
                f"https://codeload.github.com/django/django/tar.gz/{sha}",
                "-o",
                str(archive),
            ],
            check=True,
        )
        base = case / "base"
        with tarfile.open(archive) as source:
            for item in source:
                item.name = item.name.removeprefix(f"django-{sha}/")
                if item.name.startswith(("django/", "tests/")):
                    source.extract(item, base, filter="data")
        subprocess.run(["git", "apply", "--include=tests/*"], cwd=base, text=True, input=row["test_patch"], check=True)
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--target",
            str(root / "deps"),
            "asgiref==3.8.1",
            "sqlparse==0.5.3",
            "pytz==2025.2",
            "tzdata==2025.2",
            "setuptools==84.2.1",
        ],
        check=True,
    )
    (root / "deps/distutils").symlink_to("setuptools/_distutils")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    prepare(parser.parse_args().root.resolve())
