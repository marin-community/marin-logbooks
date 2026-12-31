# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Select the exact subset eligible to carry forward after Round 5."""

import argparse
import json
import re
from hashlib import sha256
from itertools import combinations
from pathlib import PurePosixPath

from p1_decon import read, write
from p1_factual_sources import single_valued_relation
from p1_review_dispositions import dispositions
from pdbthink_briefs import CAPABILITIES, model_contacts, queries, structure_models
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.runtime.resources import resource_bytes
from taskforge.model.workpiece import WORKPIECE
from taskforge.stages.quality_contract import short_answer_aliases

REVIEWED_FACT_DROPS = {
    "14ff4c0b30ba6d25": "contrary birthplace evidence",
    "33d06ccdabc82b9b": "contrary birthplace evidence",
    "85fa539bc9d2b3db": "contrary date evidence",
    "4a2c8acd95bdff53": "contrary discoverer evidence",
    "828cfbd7ad11ba17": "unresolved namesake",
    "cecea14f78bff179": "unresolved namesake and database descriptor",
    "bbfbb338d80df794": "missing identifying descriptor",
    "6e75acf4856ba979": "missing identifying descriptor",
    "f0b04a379774f799": "month-only reference for a date question",
}
PDB_CARRY_COUNT = 5
ASTRONOMY_PROPERTIES = frozenset({"P61", "P575"})
MONTH = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
YEAR = r"\d{4}"
DAY = r"(?:0?[1-9]|[12]\d|3[01])"
FULL_DATE = re.compile(rf"(?:{YEAR}-\d{{2}}-\d{{2}}|{DAY} {MONTH} {YEAR}|{MONTH} {DAY},? {YEAR})", re.I)
MONTH_DATE = re.compile(rf"(?:{MONTH} {YEAR}|{YEAR}-\d{{2}})", re.I)


def simpleqa_carry_reason(
    prompt: str, source: dict, aliases: tuple[str, ...], rate: float | None, reference: dict
) -> str | None:
    """Keep resolved facts in the numbered-object subset without person ambiguities."""
    if not (rate is not None and rate > 0) and not (
        reference.get("verdict") == "SUPPORTED" and reference.get("independent_reward") == 1
    ):
        return "missing independent answer support"
    prop = source.get("property")
    relation = single_valued_relation(source)
    if prop not in ASTRONOMY_PROPERTIES or relation is None:
        return "unverified person descriptor or entity scope"
    number = source["title"].split()[0]
    if re.search(rf"(?<!\w){re.escape(number)}(?!\w)", prompt) is None:
        return "missing numbered minor planet identifier"
    if not aliases:
        return "missing factual aliases"
    if prop == "P575":
        if re.search(r"\b(?:what|which|in what|in which) year\b", prompt, re.I):
            precision = re.compile(YEAR)
        elif re.search(r"\b(?:what|which|in what|in which) month\b", prompt, re.I):
            precision = MONTH_DATE
        else:
            precision = FULL_DATE
        if not all(precision.fullmatch(alias.strip()) for alias in aliases):
            return "reference precision differs from the question"
    return None


def recompute_structure_reference(text: str, source: dict) -> dict:
    """Derive the declared structural query from the solver's staged mmCIF."""
    if sha256(text.encode()).hexdigest() != source["structure_sha256"]:
        raise ValueError("The staged structure changed")
    category = source["capability_category"]
    models = structure_models(text)
    identities = sorted(set.intersection(*(set(model) for model in models)))
    contacts = model_contacts(models, category, source["cutoff_angstroms"], identities)
    matches = [
        query
        for query in queries(models, category, contacts)
        if source["task_template_key"] == f"{category}/{query.name}" and source["query"] == query.question
    ]
    if len(matches) != 1 or str(matches[0].answer) != source["reference_value"]:
        raise ValueError("The staged structure does not reproduce the advertised reference")
    return {
        "category": category,
        "query": matches[0].name,
        "answer": matches[0].answer,
        "positions": len(identities),
        "contacts_by_model": [len(edges) for edges in contacts],
    }


def select_structures(evidence: dict[str, dict]) -> frozenset[str]:
    """Reduce the family share and retain distinct queries across all three capabilities."""
    for ids in combinations(sorted(evidence), PDB_CARRY_COUNT):
        rows = [evidence[identifier] for identifier in ids]
        if (
            {row["category"] for row in rows} == set(CAPABILITIES)
            and len({row["query"] for row in rows}) == len(ids)
            and len({row["answer"] for row in rows}) == len(ids)
        ):
            return frozenset(ids)
    raise ValueError("No small PDBThink cohort covers all structural capabilities")


def judge_withdrawals(index: dict, screen: dict) -> dict:
    """Match current control failures to the exact versions in the prior packet."""
    identifiers = {
        (entry["proposal"], entry["final_digest"]): identifier for identifier, entry in index.items()
    }
    rejected = {}
    for failure in screen["withheld"]:
        identifier = identifiers.get((failure["proposal"], failure["final_digest"]))
        if identifier is None or failure["family"] != index[identifier]["family"] or identifier in rejected:
            raise ValueError("Judge control failure does not identify a unique prior packet version")
        rejected[identifier] = {
            "family": failure["family"],
            "probe": failure["probe"],
            "reward": failure["reward"],
        }
    return rejected


def select_simpleqa_templates(facts: dict, clusters: dict[str, str]) -> frozenset[str]:
    """Keep one version per sealed template and cover both scoped fact relations."""
    eligible = sorted(
        (identifier for identifier, fact in facts.items() if not fact["withdrawal"]),
        key=lambda identifier: (facts[identifier]["reference_support"] != "SUPPORTED", identifier),
    )
    for first, second in combinations(eligible, 2):
        if clusters[first] != clusters[second] and facts[first]["relation"] != facts[second]["relation"]:
            selected = {clusters[first]: first, clusters[second]: second}
            break
    else:
        raise ValueError("Qualified SimpleQA templates do not cover both fact relations")
    for identifier in eligible:
        selected.setdefault(clusters[identifier], identifier)
    return frozenset(selected.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("p1", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    parser.add_argument("--judge-screen", type=StoragePath)
    args = parser.parse_args()
    audit = args.p1 / "human-audit"
    raw = (audit / "review-bundle-v7.json").read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != read(audit / "review-bundle-v7-receipt.json")["sha256"]:
        raise ValueError("The reviewed packet differs from its seal")
    rows = json.loads(raw)
    key = read(audit / "review-unblinding-key-v7.json")
    judge = judge_withdrawals(key, read(args.judge_screen)) if args.judge_screen is not None else {}
    facts, structures, clusters = {}, {}, {}
    for row in rows:
        family, identifier = row["family"], row["blinded_id"]
        if family not in {"simpleqa-verified", "pdbthink"}:
            continue
        entry = key[identifier]
        seed = entry["proposal"].removesuffix(".proposal.json") + ".resources/seed/evidence.json"
        source = read(StoragePath(seed))
        if family == "simpleqa-verified":
            clusters[identifier] = row["capability_coverage"]["cluster"]
            prompt = "\n".join(event["content"] for event in row["solver_prompt"] if event.get("role") == "user")
            aliases = short_answer_aliases(row["grader_summary"]["judge_spec"]["reference_answers"])
            reason = simpleqa_carry_reason(
                prompt,
                source,
                aliases,
                row["difficulty"].get("counterpart_pass_rate"),
                row.get("reference_verification", {}),
            )
            facts[identifier] = {
                "relation": single_valued_relation(source),
                "reference_support": row.get("reference_verification", {}).get("verdict", "blind counterpart"),
                "withdrawal": REVIEWED_FACT_DROPS.get(identifier, reason),
            }
        else:
            piece = WORKPIECE.validate_json(StoragePath(entry["workpiece"]).read_bytes())
            if piece.submission.digest != entry["final_digest"]:
                raise ValueError("The accepted structural submission changed")
            task = piece.submission.task
            (mounted,) = [
                resource
                for resource in (*task.resources.all, *task.resources.worker)
                if PurePosixPath(resource.path).suffix.lower() in {".cif", ".mmcif"}
            ]
            structures[identifier] = recompute_structure_reference(resource_bytes(mounted).decode(), source)
    if set(REVIEWED_FACT_DROPS) - facts.keys():
        raise ValueError("A reviewed SimpleQA item is missing")
    kept = select_structures(structures)
    findings = [f"{item}=reduced structural cohort share" for item in structures if item not in kept]
    for identifier, failed in judge.items():
        reason = f"fresh judge control {failed['probe']} scored {failed['reward']}"
        if identifier in facts:
            facts[identifier]["withdrawal"] = facts[identifier]["withdrawal"] or reason
        else:
            findings.append(f"{identifier}={reason}")
    kept_facts = select_simpleqa_templates(facts, clusters)
    for identifier, fact in facts.items():
        if identifier not in kept_facts:
            fact["withdrawal"] = fact["withdrawal"] or "repeated SimpleQA template in the final cohort"
            findings.append(f"{identifier}={fact['withdrawal']}")
    for identifier, item in structures.items():
        item["retained"] = identifier in kept
    withheld, absent = dispositions(key, findings)
    result = {
        "packet_sha256": digest,
        "withheld": withheld,
        "absent_from_packet": absent,
        "simpleqa": facts,
        "structures": structures,
    }
    if judge:
        result["judge_withdrawals"] = judge
    if args.output.exists() and read(args.output) != result:
        raise ValueError("Round 5 dispositions are immutable")
    write(args.output, result)
    print(
        "P1_ROUND_FIVE_SELECTION",
        json.dumps({"simpleqa": facts, "structures": structures, "judge_withdrawals": judge}, sort_keys=True),
        flush=True,
    )


if __name__ == "__main__":
    main()
