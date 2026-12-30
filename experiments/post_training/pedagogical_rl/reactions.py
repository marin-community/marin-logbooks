# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Prediction of a single ORD product, with stereochemistry and a product-scaffold split."""

import io
import random
import re
from dataclasses import dataclass
from functools import lru_cache

import pyarrow.parquet as pq
import requests

from experiments.post_training.pedagogical_rl.regression import END_THINK, EOT, THINK, visible

REVISION = "108a359d1efaa800991062ea83a44c76b1d7c367"
SOURCE = f"https://huggingface.co/datasets/smitathkr1/ord-reactions/resolve/{REVISION}/data/shard_00001.parquet"
ANSWER = re.compile(r"<answer>\s*([^<>\s]+)\s*</answer>")
LIMIT = 8192
BUDGET = 2048


@lru_cache(maxsize=100000)
def canonical(smiles: str) -> str | None:
    """Use a single isomeric canonicalization rule for targets and predictions."""
    from rdkit import Chem, rdBase  # noqa: PLC0415 - RDKit is only installed for reaction prediction.

    if not smiles or len(smiles) > 1024 or any(ch.isspace() for ch in smiles):
        return None
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        return None
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


@dataclass(frozen=True)
class ProductLesson:
    reasoning: str
    answer: str

    def target(self) -> str:
        return f"{THINK}{self.reasoning}{END_THINK}<answer>{self.answer}</answer>{EOT}"


@dataclass(frozen=True)
class Reaction:
    id: str
    inputs: tuple[str, ...]
    product: str
    scaffold: str

    def student(self) -> str:
        return (
            "Predict the major product from the reactants, reagents and solvents below. "
            "Give a single isomeric SMILES in <answer>...</answer>.\n\nInputs: " + ".".join(self.inputs)
        )

    def privileged(self) -> str:
        return f"{self.student()}\n\nThe reference product is {self.product}."

    def teacher(self) -> str:
        return f"""Teach a student to predict this product from the inputs alone. First work privately.
Then give a <student_thinking>...</student_thinking> demonstration in the student's own
voice without mentioning the reference, teacher or hint. Follow it with the answer as requested.

{self.privileged()}"""

    def lesson(self, text: str, finish: str) -> ProductLesson | None:
        match = re.fullmatch(
            r"\s*<student_thinking>(.+?)</student_thinking>\s*" + ANSWER.pattern + r"\s*", visible(text), re.DOTALL
        )
        if (
            finish != "stop"
            or not match
            or "<|" in match[0]
            or match[0].count("student_thinking") != 2
            or not match[1].strip()
        ):
            return None
        return ProductLesson(match[1].strip(), match[2])

    def correct(self, text: str, finish: str) -> bool:
        candidates = ANSWER.findall(visible(text))
        return finish == "stop" and len(candidates) == 1 and canonical(candidates[0]) == self.product


def splits() -> tuple[list[Reaction], list[Reaction], list[Reaction]]:
    """Sample distinct products, sets of inputs and nonempty product scaffolds without replacement."""
    from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles  # noqa: PLC0415 - optional dependency

    response = requests.get(SOURCE, timeout=120)
    response.raise_for_status()
    rows = pq.read_table(
        io.BytesIO(response.content), columns=["reaction_id", "inputs_smiles", "products_smiles"]
    ).to_pylist()
    random.Random(224).shuffle(rows)
    retained = []
    scaffolds = set()
    input_sets = set()
    for row in rows:
        products = row["products_smiles"]
        if len(products) != 1 or len(row["inputs_smiles"]) < 2:
            continue
        product = canonical(products[0])
        if not product or "." in product:
            continue
        scaffold = MurckoScaffoldSmiles(smiles=product, includeChirality=False)
        if not scaffold or scaffold in scaffolds:
            continue
        inputs = [canonical(x) for x in row["inputs_smiles"]]
        if None in inputs or product in inputs:
            continue
        key = tuple(sorted(set(x for x in inputs if x)))
        if len(key) < 2 or key in input_sets:
            continue
        retained.append(Reaction(row["reaction_id"], key, product, scaffold))
        input_sets.add(key)
        scaffolds.add(scaffold)
        if len(retained) == 1200:
            break
    assert len({r.id for r in retained}) == 1200 and len({r.product for r in retained}) == 1200
    return retained[:500], retained[500:700], retained[700:]


def first_occurrences(tokens: list[int]) -> list[int]:
    """Keep each final token whose four-token context including itself is new."""
    seen = set()
    keep = []
    for i in range(len(tokens)):
        key = tuple(tokens[max(0, i - 3) : i + 1])
        if key not in seen:
            keep.append(i)
            seen.add(key)
    return keep
