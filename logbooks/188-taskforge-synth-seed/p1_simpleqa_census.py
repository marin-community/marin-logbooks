# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Count distinct Wikidata subjects with scoped, referenced SimpleQA candidate facts."""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import groupby
from random import Random
from urllib.parse import urlsplit

from huggingface_hub import HfFileSystem
from p1_factual_sources import single_valued_relation
from p1_seed_capacity import Population, near_duplicates
from p1_seeds import qualified_seed_rows
from p1_simpleqa_wikidata import TOPIC_PROPERTIES
from pyarrow import array
from pyarrow import compute as pc
from pyarrow import parquet as pq
from rigging.filesystem.factory import url_to_fs
from rigging.filesystem.storage_path import StoragePath
from taskforge.stages.quality_contract import factual_answer_tokens

PROPERTY_TOPIC = {prop: topic for topic, properties in TOPIC_PROPERTIES.items() for prop in properties}
SHORTLIST_SIZE = 220
RELEASE_WIKI = "permutans/wikidata-links"


def page_titles(source: dict) -> dict[str, str]:
    fs = HfFileSystem()
    snapshot = f"datasets/{RELEASE_WIKI}@{source['revision']}"
    titles = {}
    for shard in sorted(source["scoped_files"]):
        with fs.open(f"{snapshot}/{shard}", "rb", block_size=8 * 1024**2) as handle:
            for batch in pq.ParquetFile(handle).iter_batches(batch_size=65536, columns=["id", "title"]):
                titles.update(zip(*[column.to_pylist() for column in batch.columns], strict=True))
    return titles


def claims(paths, subjects: set[str] | None = None):
    """Scan exact claim rows, pruning unselected Parquet row groups when possible."""
    for index, path in enumerate(paths, 1):
        fs, key = url_to_fs(str(path))
        with fs.open(key, "rb", cache_type="none") as handle:
            parquet = pq.ParquetFile(handle)
            if subjects is None:
                for batch in parquet.iter_batches(batch_size=4096):
                    yield from batch.to_pylist()
                continue
            selection = array(sorted(subjects), type=parquet.schema_arrow.field("id").type)
            matching_groups = [
                group
                for group in range(parquet.num_row_groups)
                if pc.any(pc.is_in(parquet.read_row_group(group, columns=["id"])["id"], value_set=selection)).as_py()
            ]
            for batch in parquet.iter_batches(batch_size=4096, row_groups=matching_groups):
                batch = batch.filter(pc.is_in(batch["id"], value_set=selection))
                yield from batch.to_pylist()
        print("P1_SIMPLEQA_SELECTED_SHARD", index, len(paths), flush=True)


def selected_claims(paths, subjects: set[str]) -> dict[str, list[dict]]:
    """Collect every occurrence of each selected subject before measuring uniqueness."""
    by_subject = defaultdict(list)
    for row in claims(paths, subjects):
        by_subject[row["id"]].append(row)
    return dict(by_subject)


def external_references(row: dict) -> set[str]:
    urls = set()
    for reference in row["references"] or ():
        for property_group in reference["snaks"] or ():
            if property_group["key"] != "P854":
                continue
            for snak in property_group["value"]:
                value = (snak["datavalue"] or {}).get("datavalue__string")
                if not value or not value.startswith(("https://", "http://")):
                    continue
                try:
                    host = urlsplit(value).hostname
                except ValueError:
                    continue
                if host and not ("." + host).endswith((".wikipedia.org", ".wikidata.org", ".wikimedia.org")):
                    urls.add(value)
    return urls


def fact_value(row: dict, titles: dict[str, str]) -> tuple[str, str] | None:
    value = row["datavalue"]
    if row["snaktype"] != "value" or not value or row["qualifiers"]:
        return None
    if row["datatype"] == "wikibase-item" and (title := titles.get(value["id"])):
        return value["id"], title
    precision = (value["precision"] or {}).get("precision__integer")
    if row["datatype"] == "time" and precision in {9, 10, 11} and not (value["before"] or value["after"]):
        time = value["time"]
        if time and time.startswith("+") and (value["calendarmodel"] or "").endswith("/Q1985727"):
            part = time[1 : {9: 5, 10: 8, 11: 11}[precision]]
            if part[:4].isdigit() and (row["property"] not in {"P571", "P576"} or int(part[:4]) < 2000):
                return part, part
    if row["datatype"] == "quantity" and value["amount"]:
        unit = (value["unit"] or "").rsplit("/", 1)[-1]
        if unit == "1":
            return value["amount"], value["amount"].lstrip("+")
        if label := titles.get(unit):
            return f"{value['amount']}:{unit}", f"{value['amount'].lstrip('+')} {label}"
    return None


def source_facts(subject: str, rows, titles: dict[str, str], title_counts: Counter):
    if not (title := titles.get(subject)) or title.startswith(("List of ", "Category:", "Template:")):
        return
    same_label_candidates = title_counts[factual_answer_tokens(title)]
    if same_label_candidates != 1:
        return
    by_property = defaultdict(list)
    for row in rows:
        if row["rank"] != "deprecated":
            by_property[row["property"]].append(row)
    for prop, related in sorted(by_property.items()):
        if single_valued_relation({"property": prop, "title": title}) is None:
            continue
        values = {fact_value(row, titles) for row in related}
        if len(values) != 1 or None in values:
            continue
        ((value, answer),) = values
        urls = set().union(*(external_references(row) for row in related))
        if not urls or answer.casefold() in title.casefold():
            continue
        category = PROPERTY_TOPIC[prop]
        yield {
            "id": f"{subject}/{prop}",
            "subject": subject,
            "title": title,
            "property": prop,
            "category": category,
            "value": value,
            "answer": answer,
            "reference_urls": sorted(urls),
            "statement_ids": sorted(row["statement_id"] for row in related),
            "same_label_candidates": same_label_candidates,
            "relation_candidates": len(values),
            "text": f"{title} | {category} | {prop} | {answer}",
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=StoragePath)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--receipt-name", default="census")
    parser.add_argument("--selected-manifest", type=StoragePath)
    args = parser.parse_args()
    inventory = {row["source"]: row for row in json.loads((args.output / "source-inventory.json").read_text())}
    titles = page_titles(inventory[RELEASE_WIKI])
    title_counts = Counter(factual_answer_tokens(title) for title in titles.values())
    seen = sorted(
        (args.output / "scoped-claims/*.json").glob(),
        key=lambda path: int(path.name.split("-")[1]),
    )
    expected = len(inventory["permutans/wikidata-claims"]["scoped_files"])
    if (not args.smoke and len(seen) != expected) or not seen:
        raise ValueError("The claims stage needs one completion receipt per pinned Parquet shard")
    if args.smoke:
        seen = [path for path in seen if int(path.name.split("-")[1]) == expected // 2]
        if len(seen) != 1:
            raise ValueError("The smoke expects the original completed single-shard receipt")
    paths = [StoragePath(json.loads(path.read_text())["output"]) for path in seen]
    if args.selected_manifest is not None:
        selected = qualified_seed_rows(args.selected_manifest, "simpleqa-verified")
        identities = {(row["subject"], row["property"]): row for row in selected}
        chosen = {subject for subject, _ in identities}
        verified = {}
        for subject, claims_for_subject in selected_claims(paths, chosen).items():
            for fact in source_facts(subject, claims_for_subject, titles, title_counts):
                identity = (subject, fact["property"])
                source = identities.get(identity)
                if source is not None and fact["answer"] == source["answer"]:
                    verified[identity] = {
                        "same_label_candidates": fact["same_label_candidates"],
                        "relation_candidates": fact["relation_candidates"],
                        "statement_ids": fact["statement_ids"],
                    }
        output = args.output / args.receipt_name
        (output / "selected-receipt.json").write_text(
            json.dumps(
                {
                    "manifest": str(args.selected_manifest),
                    "manifest_sha256": sha256(args.selected_manifest.read_bytes()).hexdigest(),
                    "source_shards": len(paths),
                    "verified": {identities[key]["seed_id"]: fact for key, fact in verified.items()},
                },
                sort_keys=True,
            )
        )
        print("P1_SIMPLEQA_SELECTED_UNIQUE", len(verified), len(selected), flush=True)
        return
    population = Population()
    candidates = Counter()
    shortlist = defaultdict(list)
    uniq_by_prop = defaultdict(Counter)
    rng = Random(1881432)
    for subject, rows in groupby(claims(paths), key=lambda row: row["id"]):
        facts = list(source_facts(subject, rows, titles, title_counts))
        if not facts:
            continue
        fact = min(facts, key=lambda row: sha256(("188-simpleqa:" + row["id"]).encode()).digest())
        category = fact["category"]
        candidates[category] += 1
        population.add(subject, category, RELEASE_WIKI, fact)
        uniq_by_prop[category][fact["property"]] += 1
        slot = rng.randrange(candidates[category])
        if len(shortlist[category]) < SHORTLIST_SIZE:
            shortlist[category].append(fact)
        elif slot < SHORTLIST_SIZE:
            shortlist[category][slot] = fact
    duplicate_report = near_duplicates(population.sample, ngram_size=3)
    receipt = {
        "source_shards": len(paths),
        "total_source_shards": expected,
        "distinct_subjects": len(population.identities),
        "scope": population.categories,
        "scope_by_property": uniq_by_prop,
        "subject_pages": len(titles),
        "near_duplicate": duplicate_report,
    }
    prefix = args.output / ("smoke-census" if args.smoke else args.receipt_name)
    (prefix / "receipt.json").write_text(json.dumps(receipt, sort_keys=True))
    (prefix / "uniform-sample.json").write_text(json.dumps(population.sample, ensure_ascii=False))
    (prefix / "shortlist.json").write_text(json.dumps(shortlist, ensure_ascii=False))
    print("P1_SIMPLEQA_CENSUS", json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
