# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Train on verified conversations and continue instruction training on shell demonstrations."""

import hashlib
import os
from dataclasses import dataclass, replace

from levanter.models.snowball import SnowballConfig
from marin.execution.lazy import OUT, apply
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.instructions233 import collect, interleave, train, verify_training
from experiments.sft.launcher import ArtifactDatasetSpec, HFModel, SFTPreset, SFTSpec, main

DIGEST = "9e03b1284fdf93b778d0b9b85feb47a6f77e040d407b64c363d2a6872d15fec8"
MIXED_DIGEST = "fd12d3b5cf7f916b3909d87f8e4deed3c22ae7ac9e29e50c4e5deb7c19146349"
ACTION_DIGEST = "9d9a7905aca7b44cd34e1ee199efed08d90659dda10fa07410c937ceed00ec79"
SHORT_DIGEST = "3ce382194c9dde7521ed0d7c25c128c46c9f24ba8ccc58ce676b7b588576bdda"
BROAD_DIGEST = "676394c9973b64cc27cf90261894fa002b3b14e79b345d613650b69fbd2f6bd8"
PERMISSIONS_DIGEST = "d5b32c19e2f622d3d2e37f6b798ca2ccfdf5cd0efc7f7db8a29adc0d24dabee5"
PROMPTED_DIGEST = "b34bf8b86de4f4b7f770903d33962915d99e3c0a4521873726abc0ff4bb7b611"
GRADES_DIGEST = "3c348fc276e8746872eb561c6d8371d74ed128361c067d9348b6c6ac24f8363e"
INDEX_DIGEST = "993df055a40f4fa9de23b6f25706be2dbf393b461462fb86ec17b4723dbf5fbe"
REPEAT_DIGEST = "43922bb48d2b519b85b5a3c219ab8db57f89428908aeec83be736e907547adb6"
VARIETY_DIGEST = "e19a4b0c7ebd3d46a5d33f9ae0e9d8dca73902b8124350287803b5d53a2339af"
CLAUSES_DIGEST = "9750c1f957c20c5131a392f6390b883686ef934de9caf175ff75308b7a67fdc0"
RECORDS_DIGEST = "1e306c85dbcda17ddd09ac7f78031b47525f1ef3442b660a54c86960c732cdbf"
RETRACTIONS_DIGEST = "d36cbab7649607b600855cfced9874493d08cd37362bba17094c0057a45c95f1"
DECISIONS_DIGEST = "086a7485d20d0694463a7140e0a0c1a8780fdafb290b23986b3ddd91d9072344"
RENEWAL_DIGEST = "27a96368b8d8380a3a6bcfba22247da56ab32eaca0c8b6da3475c2db4b01f8aa"
FIELDS_DIGEST = "2e8f756e9801877f5d7deea8ad772dce6fac40440d7dc213b2906fcbfeb4112c"
CROSSED_DIGEST = "85bdffa5ea132b1fadfafcfc4175efcd941d653bf960913bac68f92da962a506"
WRITE_DIGESTS = {
    "intact": "2012aa47a7bcab3c1057ea35bf76156bc9ac160ab7d132cf76cc0cfb9d2fb3f5",
    "retained": "1a2505f7e0c88a6ecdb0bf9a8a41c908ebbcc3d61aafee49492e4251959a318f",
}
RELEASE_STARTS = {"coldparent": "parent", "coldmerge": "snowball"}
CONTINUATION_VERSIONS = {
    "renewal": "2027.01.01.81",
    "renewal2": "2027.01.01.82",
    "retractions": "2027.01.02.90",
    "retractions2": "2027.01.02.91",
    "decisions": "2027.01.02.88",
    "decisions2": "2027.01.02.89",
    "coldparent": "2027.01.01.76",
    "coldmerge": "2027.01.01.77",
    "actions": "2026.12.31.37",
    "short": "2026.12.31.41",
    "broad": "2026.12.31.42",
    "permissions": "2027.01.01.44",
    "prompted": "2027.01.01.45",
    "grades": "2027.01.01.46",
    "index": "2027.01.01.48",
    "dropless": "2027.01.01.49",
    "repeat": "2027.01.01.50",
    "variety": "2027.01.01.51",
    "variety2": "2027.01.01.54",
    "variety3": "2027.01.01.55",
    "intact": "2027.01.01.59",
    "retained": "2027.01.01.60",
    "crossed": "2027.01.01.61",
    "linked": "2027.01.01.62",
    "prior": "2027.01.01.63",
    "fields": "2027.01.01.66",
    "fields2": "2027.01.01.67",
    "fields3": "2027.01.01.68",
    "records": "2027.01.01.69",
    "records2": "2027.01.01.70",
    "records3": "2027.01.01.71",
    "clauses": "2027.01.01.73",
    "clauses2": "2027.01.01.74",
    "clauses3": "2027.01.01.75",
}


@dataclass(frozen=True)
class Treatment:
    rate: float
    digest: str
    batch: int
    template: str
    steps: int = 24
    length: int = verify_training.CONTEXT


VARIETY_PARENTS = {"variety": "2026.12.31.30", "variety2": "2027.01.01.52", "variety3": "2027.01.01.53"}
FIELD_PARENTS = {label.replace("variety", "fields"): version for label, version in VARIETY_PARENTS.items()}
RECORD_PARENTS = {label.replace("variety", "records"): version for label, version in VARIETY_PARENTS.items()}
CLAUSE_PARENTS = {label.replace("variety", "clauses"): version for label, version in VARIETY_PARENTS.items()}
RENEWAL_PARENTS = {"renewal": VARIETY_PARENTS["variety"], "renewal2": VARIETY_PARENTS["variety2"]}
RETRACTIONS_PARENTS = {"retractions": VARIETY_PARENTS["variety"], "retractions2": VARIETY_PARENTS["variety2"]}
DECISIONS_PARENTS = {"decisions": VARIETY_PARENTS["variety"], "decisions2": VARIETY_PARENTS["variety2"]}
SHORT_CONTEXT_DIGESTS = {
    **dict.fromkeys(RETRACTIONS_PARENTS, RETRACTIONS_DIGEST),
    **dict.fromkeys(DECISIONS_PARENTS, DECISIONS_DIGEST),
    **dict.fromkeys(RENEWAL_PARENTS, RENEWAL_DIGEST),
    **dict.fromkeys(CLAUSE_PARENTS, CLAUSES_DIGEST),
    **dict.fromkeys(RECORD_PARENTS, RECORDS_DIGEST),
    **dict.fromkeys(RELEASE_STARTS, RECORDS_DIGEST),
    **dict.fromkeys(FIELD_PARENTS, FIELDS_DIGEST),
    "crossed": CROSSED_DIGEST,
    "linked": CROSSED_DIGEST,
    "prior": VARIETY_DIGEST,
}
TREATMENTS = {
    "gentle": Treatment(3e-7, DIGEST, 16, verify_training.TEMPLATE),
    "standard": Treatment(1e-6, DIGEST, 16, verify_training.TEMPLATE),
    "mixed": Treatment(3e-7, MIXED_DIGEST, 32, interleave.TEMPLATE),
    "actions": Treatment(5e-7, ACTION_DIGEST, 32, interleave.TEMPLATE, steps=64, length=1024),
    "short": Treatment(3e-7, SHORT_DIGEST, 32, interleave.TEMPLATE, steps=32, length=1024),
    "broad": Treatment(3e-7, BROAD_DIGEST, 32, interleave.TEMPLATE, steps=32, length=1024),
    "permissions": Treatment(3e-7, PERMISSIONS_DIGEST, 32, interleave.LAST_ONLY, steps=32, length=1024),
    "prompted": Treatment(3e-7, PROMPTED_DIGEST, 32, interleave.LAST_ONLY, steps=32, length=1024),
    "grades": Treatment(3e-7, GRADES_DIGEST, 32, interleave.LAST_ONLY, steps=32, length=1024),
    "index": Treatment(3e-7, INDEX_DIGEST, 32, interleave.LAST_ONLY, steps=32, length=512),
    "dropless": Treatment(3e-7, INDEX_DIGEST, 32, interleave.LAST_ONLY, steps=32, length=512),
    "repeat": Treatment(3e-7, REPEAT_DIGEST, 32, interleave.LAST_ONLY, steps=256, length=512),
    **{
        name: Treatment(3e-7, digest, 32, interleave.LAST_ONLY, steps=256, length=1024)
        for name, digest in WRITE_DIGESTS.items()
    },
    **{
        name: Treatment(3e-7, digest, 32, interleave.LAST_ONLY, steps=256, length=512)
        for name, digest in SHORT_CONTEXT_DIGESTS.items()
    },
    **dict.fromkeys(VARIETY_PARENTS, Treatment(3e-7, VARIETY_DIGEST, 32, interleave.LAST_ONLY, steps=256, length=512)),
}


def stage(*, source: str, digest: str, rows: int, output: str) -> None:
    """Verify the immutable training input before constructing a Levanter cache."""
    data = StoragePath(source).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest or len(data.splitlines()) != rows:
        raise ValueError("Unexpected training rows")
    directory = StoragePath(output)
    directory.mkdirs()
    (directory / "workshop.jsonl").write_bytes(data)


def preset(label: str, prefix: str) -> SFTPreset[SFTSpec]:
    arm = TREATMENTS[label]
    data = apply(
        f"documents/ih233/workshop-{label}",
        stage,
        version=train.VERSION,
        source=f"{prefix}/training/{arm.digest}.jsonl",
        digest=arm.digest,
        rows=arm.batch * arm.steps,
        output=OUT,
    )
    dataset = ArtifactDatasetSpec("workshop", data, "workshop.jsonl", 1.0)
    result = train.snowball(
        label,
        f"workshop-{label}",
        dataset,
        arm.template,
        arm.length,
        arm.batch,
        arm.steps,
        arm.rate,
    )
    recipe = replace(
        result.recipe,
        per_device_parallelism=1,
        token_weighted_accumulation=True,
        hf_save_dtype="bfloat16",
    )
    if label in CONTINUATION_VERSIONS:
        if not isinstance(recipe.model, HFModel):
            raise TypeError("Expected a Hugging Face initializer")
        if label in RELEASE_STARTS:
            checkpoint = collect.MODELS[RELEASE_STARTS[label]]
        else:
            parent = (
                "negotiated/2027.01.01.58"
                if label in ("linked", "prior")
                else "guided/"
                + (
                    VARIETY_PARENTS
                    | FIELD_PARENTS
                    | RECORD_PARENTS
                    | CLAUSE_PARENTS
                    | RENEWAL_PARENTS
                    | RETRACTIONS_PARENTS
                    | DECISIONS_PARENTS
                ).get(label, "2026.12.31.30")
            )
            checkpoint = f"{prefix}/checkpoints/ih233/{parent}/exports/global_step_75/policy"
        model = replace(recipe.model, model_ref=checkpoint, tokenizer_path=None)
        if (
            label in ("dropless", "repeat")
            or label in VARIETY_PARENTS
            or label in WRITE_DIGESTS
            or label in SHORT_CONTEXT_DIGESTS
        ):
            if not isinstance(model.model, SnowballConfig) or model.model.moe_capacity_factor != 1.0:
                raise ValueError("Expected the capacity-limited Snowball control")
            model = replace(model, model=replace(model.model, moe_capacity_factor=None))
        recipe = replace(recipe, model=model, version=CONTINUATION_VERSIONS[label])
    return replace(result, recipe=recipe)


if __name__ == "__main__":
    storage = os.environ["MARIN_PREFIX"].rstrip("/")
    main([preset(label, storage) for label in TREATMENTS])
