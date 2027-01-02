# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build a paired transfer diagnostic from pinned training splits. Keep both files private."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import click
import pyarrow.parquet as pq

from . import release_practice, release_worked

MATH = ("algebra", "intermediate", "counting", "number_theory")
CHOICE = ("science", "boolq", "wino")
SUBJECTS = (*MATH, "gsm", *CHOICE)
DRAWS = 2
SEED = 9172000
PINS = {
    "boolq": "4f028e992c0bd4df30b9f056f4946b64f5c23028034ff0ed5ea467d8538cc623",
    "boolq_val": "52355d11524b4b874a9b9dcc278feb10f672d52c4f4eff9872e695ede59820f8",
    "counting": "d37ae017930df41678edee50dcde18c17fb06afaff9eb505c1b95f1002bfcb31",
    "intermediate": "0c87f3798ebdfb915b1f9b6fc13c1a8d064c3cb91631ccbe85b83ed5d71150f6",
    "number_theory": "81c08649149b39811f2d1d7ddf5dfccf6c4c8044a2e169cfb24db09160c941f4",
    "science": "e488c1587ffdcfc8443f916c53488a95cd471c5790e0746c6bfe4cecf20962cb",
    "science_val": "395a5c88d1580d69855fbaee9450270578df1ad5af6259771cd0a42c20e99f05",
    "wino": "5d8c38ad12b9a6c88f79b6e00aaf0f40781f93d4f94816f6cff2b67625d67399",
    "wino_val": "f9d914d1818c0aba98cabdf8af2bc4bd943c462b9c5e7062647e05c2ce3315d1",
}


def checked(path: Path, digest: str) -> Path:
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected input {path.name}")
    return path


def stem(subject: str, row: dict) -> str:
    if subject in MATH:
        return row["problem"]
    return row["sentence" if subject == "wino" else "question"]


def question_target(subject: str, row: dict) -> tuple[str, str] | None:
    """Keep the original option order and map source labels to display labels."""
    q = stem(subject, row).strip()
    if subject == "science":
        texts, labels = row["choices"]["text"], row["choices"]["label"]
        if len(texts) != 4 or len(labels) != 4 or len(set(labels)) != 4 or row["answerKey"] not in labels:
            return None
        choices = "\n".join(f"{key}. {text}" for key, text in zip("ABCD", texts, strict=True))
        return f"{q}\n{choices}\nAnswer with just the letter A, B, C, or D.", "ABCD"[labels.index(row["answerKey"])]
    if subject == "boolq":
        return f'{row["passage"]}\nQuestion: {q.rstrip("?")}?\nAnswer only yes or no.', "yes" if row["answer"] else "no"
    if subject == "wino":
        if row["answer"] not in ("1", "2"):
            return None
        return (
            f'Fill in the blank: {q}\nA. {row["option1"]}\nB. {row["option2"]}\nAnswer with just the letter A or B.',
            "AB"[int(row["answer"]) - 1],
        )
    example = release_worked.gsm_example(row) if subject == "gsm" else release_worked.algebra_example(row)
    return (example.question, example.answer) if example else None


def unique_sources(directory: Path, practice: Path, math_test: Path, gsm_test: Path) -> dict[str, list[dict]]:
    """Return pinned training rows after excluding duplicate and reserved question templates."""
    paths = {name: checked(directory / f"{name}.parquet", pin) for name, pin in PINS.items()}
    for name in ("gsm", "algebra"):
        paths[name] = checked(practice / f"{name}.parquet", release_worked.PINS[name])
    checked(math_test, release_worked.PINS["math_test"])
    checked(gsm_test, release_worked.PINS["gsm_test"])
    training = checked(practice / "verified.jsonl", release_practice.TRAIN_SHA)
    previous = checked(practice / "practice.jsonl", release_practice.PANEL_SHA)
    excluded = [json.loads(line)["problem"] for line in math_test.read_bytes().splitlines()]
    excluded.extend(pq.read_table(gsm_test, columns=["question"])["question"].to_pylist())
    excluded.extend(json.loads(line)["messages"][0]["content"] for line in training.read_bytes().splitlines())
    excluded.extend(json.loads(line)["question"] for line in previous.read_bytes().splitlines())
    for subject in CHOICE:
        excluded.extend(stem(subject, row) for row in pq.read_table(paths[subject + "_val"]).to_pylist())
    blocked = {release_worked.pattern(q) for q in excluded}
    sources = {subject: pq.read_table(paths[subject]).to_pylist() for subject in SUBJECTS}
    counts = Counter(release_worked.pattern(stem(k, r)) for k, rows in sources.items() for r in rows)

    def eligible(subject: str, row: dict) -> bool:
        key = release_worked.pattern(stem(subject, row))
        return key not in blocked and counts[key] == 1 and "[asy]" not in key

    return {s: [row for row in rows if eligible(s, row)] for s, rows in sources.items()}


def panel(directory: Path, practice: Path, math_test: Path, gsm_test: Path) -> list[dict]:
    """Exclude practice, training, test and validation templates before deterministic sampling."""
    sources = unique_sources(directory, practice, math_test, gsm_test)
    result = []
    for subject, rows in sources.items():
        candidates = []
        for row in rows:
            pair = question_target(subject, row)
            if pair and "<|" not in pair[0]:
                candidates.append(pair)
        candidates.sort(key=lambda pair: hashlib.sha256(("breadth172/" + pair[0]).encode()).digest())
        if len(candidates) < release_practice.ITEMS:
            raise ValueError(f"Only {len(candidates)} eligible questions for {subject}")
        for question, target in candidates[: release_practice.ITEMS]:
            result.append(dict(subject=subject, question=question, target=target))
    return result


def expanded(rows: list[dict]) -> list[dict]:
    if [r["subject"] for r in rows] != [s for s in SUBJECTS for _ in range(release_practice.ITEMS)] or len(
        {r["question"] for r in rows}
    ) != len(rows):
        raise ValueError("Expected unique questions in fixed subject order")
    return [{**r, "family": f'{r["subject"]}-{draw}'} for draw in range(DRAWS) for r in rows]


def options(row: dict, index: int) -> dict:
    item = {"family": "algebra" if row["subject"] in MATH else "gsm", "question": row["question"]}
    return {**release_practice.request_options(item, index), "seed": SEED + index}


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.argument("practice", type=click.Path(path_type=Path))
@click.argument("math_test", type=click.Path(path_type=Path))
@click.argument("gsm_test", type=click.Path(path_type=Path))
def prepare(directory: Path, practice: Path, math_test: Path, gsm_test: Path):
    rows = panel(directory, practice, math_test, gsm_test)
    requests = expanded(rows)
    payload = dict(
        options=[options(r, i) for i, r in enumerate(requests)], groups=Counter(r["family"] for r in requests)
    )
    for name, data in [("panel", rows), ("requests", payload)]:
        raw = json.dumps(data).encode()
        with (directory / f"{name}.json").open("xb") as stream:
            stream.write(raw)
        click.echo(f"{name} {len(raw)} {hashlib.sha256(raw).hexdigest()}")


if __name__ == "__main__":
    prepare()
