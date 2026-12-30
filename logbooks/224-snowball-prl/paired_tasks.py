# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Paired intervals over held-out problems. Run in the region holding the samples."""

import argparse
import json
import logging
from collections import defaultdict
from dataclasses import dataclass

import fsspec
import numpy as np
from rigging.filesystem.s3_compat import configure_coreweave_s3

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Result:
    subset: str
    scores: tuple[float, ...]


def search_scores(row: dict, gold: set[str]) -> tuple[float, ...]:
    """Recompute recall under shorter call budgets. Repeated documents count once."""
    calls = row["retrieved"]
    seen = {doc for call in calls for doc in call}
    recall = len(seen & gold) / len(gold)
    if recall != row["recall"]:
        raise ValueError("Retrieved IDs disagree with reported recall")
    partial = []
    for k in (1, 5, 10):
        docs = {doc for call in calls[:k] for doc in call}
        partial.append(len(docs & gold) / len(gold))
    return (recall, float(row["early"]), *partial, len(calls), len(seen), float(row["limited"]))


def attempts(uri: str, task: str, questions: str | None) -> dict[str, Result]:
    fs, base = fsspec.core.url_to_fs(uri)
    manifest = json.loads(fs.cat_file(f"{base}/complete.json"))
    records = {}
    if task == "math":
        rows = json.loads(fs.cat_file(f"{base}/scores.json"))
        assert manifest["split"] == "test" and manifest["draws"] == 4 and len(rows) == 190
        for key, group in rows.items():
            assert len(group) == len({r["seed"] for r in group}) == 4
            records[key] = Result(key.split("-")[0], (float(any(r["correct"] for r in group)),))
        assert {k: sum(r.subset == k for r in records.values()) for k in manifest["results"]} == {
            "aime_2025": 30,
            "feb": 30,
            "nov": 30,
            "beyond": 100,
        }
    elif task == "code":
        assert manifest["mode"] == "test" and manifest["draws"] == 8
        for key, group in manifest["scores"].items():
            assert len(group) == 8 and key.startswith(("apps-test-", "live-"))
            records[key] = Result(key.split("-")[0], (float(any(group)),))
    elif task == "search":
        assert questions
        with fsspec.open(f"{questions}/questions.json", "rt") as fp:
            gold = {q["query_id"]: set(q["gold_docs"]) for q in json.load(fp)[630:]}
        paths = fs.glob(f"{base}/episodes/*.json")
        assert len(paths) == 150
        for value in fs.cat(paths).values():
            row = json.loads(value)
            records[row["id"]] = Result("search", search_scores(row, gold[row["id"]]))
        assert len(records) == 150 and records.keys() == gold.keys()
    elif task == "ord":
        assert manifest["split"] == "test" and manifest["draws"] == 8
        paths = fs.glob(f"{base}/ord-*.json")
        assert len(paths) == 4000
        by_id = defaultdict(list)
        for i in range(0, len(paths), 128):
            for value in fs.cat(paths[i : i + 128]).values():
                row = json.loads(value)
                by_id[row["id"]].append(row)
        assert len(by_id) == 500
        for key, group in by_id.items():
            assert len(group) == len({r["seed"] for r in group}) == 8
            n = sum(r["correct"] for r in group)
            records[key] = Result("ord", (n / 8, float(n > 0)))
    else:
        raise ValueError(task)
    return records


def difference(reference: dict[str, Result], treatment: dict[str, Result], task: str) -> dict:
    """Resample within the original strata and keep equal contest weights for math."""
    assert reference.keys() == treatment.keys()
    assert all(row.subset == treatment[key].subset for key, row in reference.items())
    rng = np.random.default_rng(224)
    subsets = {}
    for subset in sorted({row.subset for row in reference.values()}):
        ids = sorted(k for k, r in reference.items() if r.subset == subset)
        before = np.asarray([reference[k].scores for k in ids])
        after = np.asarray([treatment[k].scores for k in ids])
        delta = after - before
        draws = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=5000)
        subsets[subset] = (before.mean(axis=0), after.mean(axis=0), draws @ delta / len(ids))
    if task == "math":
        subsets["mean"] = tuple(np.mean(groups, axis=0) for groups in zip(*subsets.values(), strict=True))
    return {
        name: dict(
            base=x.tolist(),
            treatment=y.tolist(),
            change=(y - x).tolist(),
            intervals=np.quantile(samples, [0.025, 0.975], axis=0).T.tolist(),
        )
        for name, (x, y, samples) in subsets.items()
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=("math", "ord", "code", "search"))
    parser.add_argument("--reference", required=True)
    parser.add_argument("--treatment", nargs="+", required=True)
    parser.add_argument("--questions", help="BrowseComp-Plus data prefix")
    args = parser.parse_args()
    if (args.task == "search") != bool(args.questions):
        parser.error("Provide --questions for search only")
    configure_coreweave_s3()
    base = attempts(args.reference, args.task, args.questions)
    for uri in args.treatment:
        report = difference(base, attempts(uri, args.task, args.questions), args.task)
        LOG.info("paired %s %s", uri, json.dumps(report))
