# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Summarize blinded word problem reviews and preserve disputed cases."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import click
import numpy as np

RELEASE_DIGEST = "831e5ce40c498c78e5068e116e76f50eff8f99006dc9214365b9d24a3adf4a27"
RESAMPLES = 20000


def review_digest(root: Path) -> str:
    """Bind the answer key and both blinded orders to the same manifest."""
    files = ("cases.jsonl", "keys.json", "A/batch.md", "B/batch.md")
    hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def read_reviews(root: Path, reviewer: str) -> dict[str, dict]:
    batch = (root / reviewer / "batch.md").read_bytes()
    keys = re.findall("^CASE ([a-z0-9]+)$", batch.decode(), re.M)
    rows = [json.loads(line) for line in (root / reviewer / "labels.jsonl").read_text().splitlines()]
    if len(set(keys)) != len(keys) or keys != [row["case_id"] for row in rows]:
        raise ValueError("Missing, reordered or repeated reviews")
    for row in rows:
        if row["lean"] not in ("pass", "fail") or row["verdict"] not in ("ambiguous", row["lean"]):
            raise ValueError("Invalid review label")
        if not row["reason"] or len(row["reason"].split()) > 40 or row["confidence"] not in ("low", "medium", "high"):
            raise ValueError("Invalid review evidence")
    return {row["case_id"]: row for row in rows}


def estimate(keys: dict[str, dict], first: dict[str, dict], second: dict[str, dict], *, definite: bool) -> dict:
    groups = sorted({(k["variant"], k["registered"]) for k in keys.values()})
    disagreements = []
    counts = Counter()
    samples = []
    correct = 0
    random = np.random.default_rng(1722026)
    bootstrap = np.zeros(RESAMPLES)
    upper_weights = []
    weighted = 0.0
    for variant, passed in groups:
        ids = [key for key, row in keys.items() if row["variant"] == variant and row["registered"] == passed]
        consensus = [
            key
            for key in ids
            if first[key]["lean"] == second[key]["lean"]
            and (not definite or "ambiguous" not in (first[key]["verdict"], second[key]["verdict"]))
        ]
        if not consensus:
            raise ValueError("No consensus in stratum")
        bad = [key for key in consensus if (first[key]["lean"] == "pass") != passed]
        correct += sum(first[key]["lean"] == "pass" for key in consensus)
        counts["false_pass" if passed else "false_fail"] += len(bad)
        weight = len(ids) / len(keys)
        n = len(consensus)
        weighted += weight * len(bad) / n
        # With a binary outcome, drawing the error count from this binomial is the empirical bootstrap.
        bootstrap += weight * random.binomial(n, len(bad) / n, RESAMPLES) / n
        if not bad:
            upper_weights.append((weight, n))
        samples.append((variant, passed, len(ids), n, len(bad)))
        disagreements.extend(bad)
    lower, upper = np.quantile(bootstrap, [0.025, 0.975])
    for weight, n in upper_weights:
        upper += weight * (1 - (0.025 / len(upper_weights)) ** (1 / n))
    return dict(
        n=len(keys),
        counts=counts,
        consensus=sum(s[3] for s in samples),
        consensus_pass=correct,
        error_ids=disagreements,
        strata=samples,
        error=weighted,
        interval=[float(lower), float(min(1, upper))],
    )


def summarize(keys: dict[str, dict], first: dict[str, dict], second: dict[str, dict]) -> dict:
    disputed = [key for key in keys if first[key]["lean"] != second[key]["lean"]]
    p, q = [sum(rows[k]["lean"] == "pass" for k in keys) / len(keys) for rows in (first, second)]
    expected = p * q + (1 - p) * (1 - q)
    return dict(
        disputed=disputed,
        kappa=None if expected == 1 else 1 - len(disputed) / len(keys) / (1 - expected),
        all_leans=estimate(keys, first, second, definite=False),
        definite=estimate(keys, first, second, definite=True),
    )


@click.command()
@click.argument("root", type=click.Path(path_type=Path, exists=True, file_okay=False))
@click.option(
    "--input-sha256", default=RELEASE_DIGEST, show_default=True, help="Digest of both batches, key and manifest."
)
def main(root: Path, input_sha256: str) -> None:
    """Read frozen cases, independent reviews and the separate key."""
    manifest = (root / "cases.jsonl").read_bytes()
    if review_digest(root) != input_sha256:
        raise ValueError("Unexpected sample digest")
    first, second = (read_reviews(root, w) for w in ("A", "B"))
    keys = json.loads((root / "keys.json").read_text())
    if not (
        first.keys() == keys.keys() == second.keys() == {json.loads(line)["case_id"] for line in manifest.splitlines()}
    ):
        raise ValueError("Unexpected keys")
    reports = {"all": summarize(keys, first, second)}
    for variant in ("original", "single_number"):
        reports[variant] = summarize({k: v for k, v in keys.items() if v["variant"] == variant}, first, second)
    click.echo(json.dumps(reports, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
