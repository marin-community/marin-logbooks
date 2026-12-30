# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from collections import Counter
from pathlib import Path

from p1_simpleqa_census import selected_claims, source_facts
from pyarrow import Table, parquet
from rigging.filesystem.storage_path import StoragePath
from taskforge.stages.quality_contract import factual_answer_tokens


def test_subject_uniqueness_uses_matching_rows_across_parquet_shards(tmp_path: Path) -> None:
    def statement(subject: str, value: str, identity: str) -> dict:
        return {
            "id": subject,
            "property": "P61",
            "statement_id": identity,
            "rank": "normal",
            "snaktype": "value",
            "datatype": "wikibase-item",
            "datavalue": {"id": value},
            "qualifiers": None,
            "references": [
                {
                    "snaks": [
                        {
                            "key": "P854",
                            "value": [{"datavalue": {"datavalue__string": "https://example.org/register"}}],
                        }
                    ],
                }
            ],
        }

    paths = [tmp_path / f"claims-{index}.parquet" for index in range(2)]
    parquet.write_table(
        Table.from_pylist([statement("Q1", "Q2", "a"), statement("Q9", "Q4", "b")]), paths[0], row_group_size=1
    )
    parquet.write_table(
        Table.from_pylist([statement("Q5", "Q4", "c"), statement("Q1", "Q3", "d")]), paths[1], row_group_size=1
    )
    claims = selected_claims([StoragePath(str(path)) for path in paths], {"Q1", "Q5"})
    titles = {
        "Q1": "Dawson process",
        "Q2": "Amelia Pass",
        "Q3": "Harold Lott",
        "Q4": "Carmen Gray",
        "Q5": "Severn process",
    }
    frequencies = Counter(factual_answer_tokens(title) for title in titles.values())
    assert set(claims) == {"Q1", "Q5"}
    assert list(source_facts("Q1", claims["Q1"], titles, frequencies)) == []
    assert [fact["answer"] for fact in source_facts("Q5", claims["Q5"], titles, frequencies)] == ["Carmen Gray"]
