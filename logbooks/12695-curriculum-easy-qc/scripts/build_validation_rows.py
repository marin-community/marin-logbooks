# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Assemble validation row files for the QC validation driver.

For each repaired task: the pinned (or repaired) task spec, the repaired test files and
candidate_modules override, and the submissions (empty + reference files staged under /app).
"""

import argparse
import base64
import json
from pathlib import Path

# short id -> (batch, candidate_modules correction or None)
BATCH23 = {
    "5e030af33c00": (
        "batch2",
        [
            "__init__",
            "app.__init__",
            "app.whatlies",
            "app.whatlies.language",
            "whatlies",
            "whatlies.language",
            "language",
        ],
    ),
    "cb0200d0d3c2": (
        "batch2",
        [
            "__init__",
            "app.__init__",
            "app.medspacy",
            "app.medspacy.util",
            "app.medspacy.preprocess",
            "medspacy",
            "medspacy.util",
            "medspacy.preprocess",
        ],
    ),
    "02ba41a8ce8a": ("batch2", None),
    "956111c63ce1": ("batch2", None),
    "3fedce8289dc": (
        "batch2",
        [
            "__init__",
            "app.__init__",
            "app.structure",
            "structure",
            "app.ebbef2p",
            "app.ebbef2p.__init__",
            "app.ebbef2p.structure",
            "ebbef2p",
            "ebbef2p.structure",
        ],
    ),
    "9fca091a6c28": ("batch2", None),
    "4590ef2358fa": ("batch2", None),
    "33770ab648ee": ("batch3", None),
    "be0d2eefdc64": ("batch3", None),
    "c47a3bbf4e48": ("batch3", None),
    "d51c97715a54": ("batch3", None),
    "e05d2b9a6acb": ("batch3", None),
    "e6534fddaecd": ("batch3", None),
    "a4f247d11db5": ("batch3", ["app.solution", "solution"]),
    "bcefaf6e0980": ("batch3", None),
}

BATCH1 = {
    "2a585f392b4c": ("batch1", None),
    "5b6203556832": ("batch1", None),
    "8bb8de75d128": ("batch1", None),
    "92b058433341": ("batch1", None),
    "8f79724bf9a7": ("batch1", None),
    "e7ecb480d128": ("batch1", None),
    "55c14d5b441d": ("batch1", None),
}


def encode(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def build(short_ids: dict, out_path: Path, repairs: Path, rows_pinned: Path, fixture_kv: Path | None = None) -> None:
    rows = []
    for short_id, (batch, candidates) in short_ids.items():
        row = json.loads((rows_pinned / f"{short_id}.json").read_text())
        repair = repairs / batch / short_id
        test_files = {"test_curriculum.py": encode(repair / "test_curriculum.py")}
        conftest = repair / "conftest.py"
        if conftest.is_file():
            test_files["conftest.py"] = encode(conftest)
        overrides = {"test_files": test_files}
        if candidates is not None:
            overrides["grader_parameters"] = {"candidate_modules": candidates}
        submissions = [{"name": "empty", "files": {}}]
        reference = {}
        for path in sorted((repair / "reference").rglob("*")):
            if path.is_file():
                reference[str(path.relative_to(repair / "reference"))] = encode(path)
        if short_id == "5e030af33c00" and fixture_kv is not None:
            reference["tests/cache/custom_gensim_vectors.kv"] = encode(fixture_kv)
        if reference:
            submissions.append({"name": "reference", "files": reference})
        rows.append(
            {
                "task_id": row["id"],
                "task_spec_json": json.loads(row["task_spec"]),
                "overrides": overrides,
                "submissions": submissions,
            }
        )
    out_path.write_text(json.dumps(rows, indent=1))
    print(out_path, len(rows), "rows,", sum(len(r["submissions"]) for r in rows), "submissions")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch", required=True, choices=("batch23", "batch1", "all"))
    parser.add_argument("--repairs", required=True, type=Path, help="per-task repair records: <batch>/<short id>/")
    parser.add_argument("--rows-pinned", required=True, type=Path, help="per-task pinned row JSON, named by short id")
    parser.add_argument("--gensim-fixture", type=Path, help="word2vec keyed-vectors fixture for the gensim task")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    selections = {"batch23": BATCH23, "batch1": BATCH1, "all": {**BATCH23, **BATCH1}}
    build(selections[args.batch], args.out, args.repairs, args.rows_pinned, fixture_kv=args.gensim_fixture)


if __name__ == "__main__":
    main()
