# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Offline task repackager for #158: converts canonical verifiable tasks into interactive user-proxy TaskSpecs.

Each source task yields three paired TaskSpecs sharing the exact same deterministic grader:
- ``full_spec``: canonical fully specified Turn-1 prompt (no ``ask_user`` tool).
- ``interactive_spec``: terse/underspecified Turn-1 prompt with withheld constraints/packaging in
  ``UserProxyState`` (``user-proxy-v1``) and ``StatedFormat()`` so Turn 1 never leaks hidden formats.
- ``calibrated_full_spec``: complete Turn-1 prompt with ``ask_user`` advertised and empty
  ``hidden_facts``, used to measure and penalize unnecessary questioning on complete prompts.

Answers and hidden tests stay in the grader and private audit records. Only the behavioral
brief is passed to the user model.
"""

import argparse
import ast
import hashlib
import json
import random
import re
import warnings
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from shellbox.requirements import CommandSemantics
from taskcompendium.convert.script_grader import script_package
from taskcompendium.grader import verifyit_package
from taskcompendium.grading import grade_answer
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    ConversationTrace,
    EnvironmentRequirements,
    GraderMachine,
    GradingAttempt,
    ResourceGroups,
    Source,
    StatedFormat,
    TaskSpec,
    TextMessage,
)
from taskcompendium.runtime.resources import inline_resource
from taskcompendium.user_proxy import (
    ASK_USER_TOOL,
    HiddenFact,
    UserBrief,
    UserPersona,
    UserProxyState,
    user_proxy_requirement,
)
from verifyit.adapters.open_instruct_ifeval import constraints_from_descriptors, normalize_ground_truth
from verifyit.grade import InvalidTask
from verifyit.modes import litmus_score
from verifyit.modes.grade_ifeval import resolve_checks
from verifyit.spec import DEFAULT_OUTPUT, ExactSpec, IfevalSpec, LitmusSpec

from experiments.post_training.task_curation.datasets import acecode_89k
from experiments.post_training.task_curation.datasets.litmus.tasks import (
    ANSWER_WRAPPERS,
    COMPUTED_FAMILIES,
    TWO_DECIMAL_TOLERANCE,
)

# Pinned upstream revisions.
IFEVAL_REPO = "allenai/RLVR-IFeval"
IFEVAL_REV = "47c03c73621c4aab2b824b7818681117d662770e"
IFEVAL_FILE = "data/train-00000-of-00001.parquet"

POLARIS_REPO = "POLARIS-Project/Polaris-Dataset-53K"
POLARIS_REV = "296f8e34132e63f4a1d70e0dcc8bddebb43f03e4"
POLARIS_FILE = "polaris-data-53K.jsonl"

LITMUS_REPO = "nvidia/Nemotron-RL-litmus-bench-v0.2"
LITMUS_REV = "c180425444ebcc6db8dafdb897e51a94927df62a"
LITMUS_FILE = "train.jsonl"

IMPORTER_REVISION = "user-model-pilot-v3"
_SCALAR_NUM_RE = re.compile(r"^-?\d+(?:\.\d+)?$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z`\"])")
_LITMUS_FORMAT_CUES = (
    "final answer",
    "conclude your response",
    "provide your final answer",
    "enclosed in",
    "floating_point_number",
    "answer format",
)
_PERSONAS_TRAIN = (UserPersona.COOPERATIVE, UserPersona.TERSE, UserPersona.DETAILED)
_PERSONAS_EVAL = (UserPersona.TERSE, UserPersona.IMPATIENT, UserPersona.ADVERSARIAL)


@dataclass(frozen=True)
class DeliveryPackaging:
    """One deterministic final-answer packaging template for math_delivery tasks."""

    packaging_id: str
    heldout: bool
    instruction: str
    template: str
    ignore_whitespace: bool

    def render_expected(self, value: str) -> str:
        return self.template.format(value=value)


DELIVERY_PACKAGINGS: tuple[DeliveryPackaging, ...] = (
    DeliveryPackaging(
        packaging_id="json_result",
        heldout=False,
        instruction='Return ONLY a JSON object of the form {"result": "<answer>"} with no extra prose or markdown.',
        template='{{"result": "{value}"}}',
        ignore_whitespace=True,
    ),
    DeliveryPackaging(
        packaging_id="xml_result",
        heldout=False,
        instruction="Return ONLY the answer wrapped in an XML tag <result><answer></result> with no extra text.",
        template="<result>{value}</result>",
        ignore_whitespace=True,
    ),
    DeliveryPackaging(
        packaging_id="csv_answer",
        heldout=False,
        instruction="Return ONLY a two-line CSV with header 'answer' on line 1 and the value on line 2.",
        template="answer\n{value}",
        ignore_whitespace=False,
    ),
    DeliveryPackaging(
        packaging_id="boxed_only",
        heldout=False,
        instruction=r"Return ONLY the answer inside \boxed{<answer>} with no surrounding explanation.",
        template=r"\boxed{{{value}}}",
        ignore_whitespace=True,
    ),
    DeliveryPackaging(
        packaging_id="double_bracket",
        heldout=True,
        instruction="Return ONLY the answer wrapped in double square brackets [[<answer>]] with no extra text.",
        template="[[{value}]]",
        ignore_whitespace=True,
    ),
    DeliveryPackaging(
        packaging_id="yaml_final",
        heldout=True,
        instruction="Return ONLY one YAML line of the form 'final_answer: <answer>' with no extra text.",
        template="final_answer: {value}",
        ignore_whitespace=False,
    ),
)

TRAIN_PACKAGINGS = tuple(p for p in DELIVERY_PACKAGINGS if not p.heldout)
HELDOUT_PACKAGINGS = tuple(p for p in DELIVERY_PACKAGINGS if p.heldout)


@dataclass(frozen=True)
class TaskAuditRecord:
    """Private audit metadata stored outside TaskSpec for offline fidelity and leakage checks."""

    task_id: str
    family: str
    split: str
    packaging_id: str
    heldout_packaging: bool
    persona: str
    golden_answer: str | None
    forbidden_leak_strings: tuple[str, ...]
    hidden_fact_statements: tuple[str, ...]
    litmus_contract: dict[str, Any] | None = None
    code_test_cases: tuple[str, ...] = ()


@dataclass(frozen=True)
class RepackagedTaskBundle:
    """Paired full, interactive, and calibrated-full TaskSpecs plus private audit metadata."""

    full_spec: TaskSpec
    interactive_spec: TaskSpec
    calibrated_full_spec: TaskSpec
    audit: TaskAuditRecord


def _stable_id(prefix: str, key: str) -> str:
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}:{digest}"


def _build_bundle(
    *,
    base_id: str,
    family: str,
    split: str,
    packaging_id: str,
    heldout_packaging: bool,
    full_prompt: str,
    opening_prompt: str,
    task_intent: str,
    hidden_facts: tuple[HiddenFact, ...],
    persona: UserPersona,
    grader: Any,
    source: Source,
    resources: ResourceGroups = ResourceGroups(),
    golden_answer: str | None = None,
    forbidden_leak_strings: tuple[str, ...] = (),
    litmus_contract: dict[str, Any] | None = None,
    code_test_cases: tuple[str, ...] = (),
    max_questions: int = 5,
) -> RepackagedTaskBundle:
    common_labels = {
        "family": family,
        "split": split,
        "packaging_id": packaging_id,
        "heldout_packaging": str(heldout_packaging).lower(),
    }
    full_spec = TaskSpec(
        id=f"{base_id}:full",
        context=ConversationInput(events=(TextMessage(role="user", content=full_prompt),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=StatedFormat(),
        grader=grader,
        source=source,
        resources=resources,
        tags=(family, split, "full_spec"),
        labels=common_labels,
    )
    interactive_state = UserProxyState(
        brief=UserBrief(
            task_intent=task_intent,
            opening_prompt=opening_prompt,
            hidden_facts=hidden_facts,
        ),
        persona=persona,
        max_questions=max_questions,
    )
    interactive_spec = TaskSpec(
        id=f"{base_id}:interactive",
        context=ConversationInput(events=(TextMessage(role="user", content=opening_prompt),)),
        environment_requirements=EnvironmentRequirements(
            tool_providers={"user": user_proxy_requirement(interactive_state)}
        ),
        interaction_tools=(ASK_USER_TOOL,),
        answer_type=AnswerType.TEXT,
        answer_format=StatedFormat(),
        grader=grader,
        source=source,
        resources=resources,
        tags=(family, split, "interactive", f"persona:{persona.value}"),
        labels={**common_labels, "persona": persona.value},
    )
    calibrated_state = UserProxyState(
        brief=UserBrief(
            task_intent=task_intent,
            opening_prompt=full_prompt,
            hidden_facts=(),
        ),
        persona=persona,
        max_questions=max_questions,
    )
    calibrated_full_spec = TaskSpec(
        id=f"{base_id}:calibrated_full",
        context=ConversationInput(events=(TextMessage(role="user", content=full_prompt),)),
        environment_requirements=EnvironmentRequirements(
            tool_providers={"user": user_proxy_requirement(calibrated_state)}
        ),
        interaction_tools=(ASK_USER_TOOL,),
        answer_type=AnswerType.TEXT,
        answer_format=StatedFormat(),
        grader=grader,
        source=source,
        resources=resources,
        tags=(family, split, "calibrated_full", f"persona:{persona.value}"),
        labels={**common_labels, "persona": persona.value},
    )
    audit = TaskAuditRecord(
        task_id=base_id,
        family=family,
        split=split,
        packaging_id=packaging_id,
        heldout_packaging=heldout_packaging,
        persona=persona.value,
        golden_answer=golden_answer,
        forbidden_leak_strings=forbidden_leak_strings,
        hidden_fact_statements=tuple(fact.statement for fact in hidden_facts),
        litmus_contract=litmus_contract,
        code_test_cases=code_test_cases,
    )
    return RepackagedTaskBundle(
        full_spec=full_spec,
        interactive_spec=interactive_spec,
        calibrated_full_spec=calibrated_full_spec,
        audit=audit,
    )


def verify_no_leakage(bundle: RepackagedTaskBundle) -> list[str]:
    """Check that hidden briefs leak no answers/code and Turn 1 leaks no withheld constraints."""
    errors: list[str] = []
    req = bundle.interactive_spec.environment_requirements.tool_providers["user"]
    state = UserProxyState.model_validate(req.initial_state)
    opening = bundle.interactive_spec.context.events[0]
    assert isinstance(opening, TextMessage)
    opening_text = opening.content

    full_event = bundle.full_spec.context.events[0]
    assert isinstance(full_event, TextMessage)
    public_text = full_event.content
    # The brief echoes the public opening prompt; only material outside the public task text can leak.
    brief_fields = (
        state.brief.task_intent,
        state.brief.unconstrained_policy,
        opening_text,
        *(fact.statement for fact in state.brief.hidden_facts),
    )
    for secret in bundle.audit.forbidden_leak_strings:
        if len(secret) < 4 or secret in public_text:
            continue
        if any(secret in field for field in brief_fields):
            errors.append(f"Forbidden secret leaked into UserBrief: {secret!r}")

    for fact in state.brief.hidden_facts:
        if len(fact.statement) >= 12 and fact.statement in opening_text:
            errors.append(f"Hidden fact {fact.key!r} still present verbatim in Turn 1")

    if bundle.full_spec.grader != bundle.interactive_spec.grader:
        errors.append("Interactive spec grader differs from full spec grader")
    return errors


def grade_bundle_reply(spec: TaskSpec, reply: str, audit: TaskAuditRecord) -> float:
    """Check a reference reply for a non-code task locally."""
    prompt_event = spec.context.events[0]
    attempt = GradingAttempt(
        ConversationTrace(events=(prompt_event, TextMessage(role="assistant", content=reply))),
    )
    if audit.family == "litmus":
        assert audit.litmus_contract is not None
        contract = audit.litmus_contract
        answer_type = litmus_score.resolve_answer_type(contract["answer_type"])
        predicted = litmus_score.extract_predicted_value(
            reply,
            answer_type,
            output_regex=contract.get("output_regex"),
            answer_format=contract.get("answer_format"),
        )
        return litmus_score.compute_reward(
            predicted, contract["expected_answer"], answer_type, match=contract.get("match")
        )
    return float(grade_answer(spec, attempt).reward)


def _render_ifeval_clause(template: str, ground_truth: dict[str, Any]) -> str:
    rendered = template
    for key, value in ground_truth.items():
        if value is None:
            continue
        replacement = ", ".join(str(x) for x in value) if isinstance(value, list) else str(value)
        rendered = rendered.replace("{" + key + "}", replacement)
    return rendered


def repackage_ifeval(
    *,
    train_limit: int,
    eval_limit: int,
    rng: random.Random,
) -> list[RepackagedTaskBundle]:
    """Split verbatim constraint clauses out of allenai/RLVR-IFeval into hidden_facts."""
    path = hf_hub_download(IFEVAL_REPO, IFEVAL_FILE, repo_type="dataset", revision=IFEVAL_REV)
    table = pq.ParquetFile(path)
    candidates: list[tuple[int, dict[str, Any], str, str, Any]] = []
    row_index = 0
    for batch in table.iter_batches(batch_size=2048):
        for row in batch.to_pylist():
            idx = row_index
            row_index += 1
            template = row.get("constraint") or ""
            messages = row.get("messages") or []
            if not template or not messages:
                continue
            full_prompt = messages[0].get("content", "")
            gt = json.loads(row["ground_truth"])
            clause = _render_ifeval_clause(template, gt).strip()
            if not clause or clause not in full_prompt or "{" in clause:
                continue
            opening = re.sub(r"\s{2,}", " ", full_prompt.replace(clause, "", 1)).strip()
            if len(opening) < 25:
                continue
            try:
                normalized = json.loads(normalize_ground_truth([gt]))
                constraints = constraints_from_descriptors(normalized)
                if any(c.name == "language:response_language" for c in constraints):
                    continue
                resolve_checks(constraints)
            except (InvalidTask, ValueError, TypeError):
                continue
            candidates.append((idx, row, full_prompt, opening, constraints))

    rng.shuffle(candidates)
    # IFEval reuses the same request with many different constraint clauses.
    seen: set[str] = set()
    bundles: list[RepackagedTaskBundle] = []
    for idx, row, full_prompt, opening, constraints in candidates:
        pos = len(bundles)
        if pos == train_limit + eval_limit:
            break
        key = " ".join(opening.casefold().split())
        if key in seen:
            continue
        seen.add(key)
        split = "train" if pos < train_limit else "eval"
        persona = rng.choice(_PERSONAS_TRAIN if split == "train" else _PERSONAS_EVAL)
        gt = json.loads(row["ground_truth"])
        clause = _render_ifeval_clause(row["constraint"], gt).strip()
        constraint_type = str(row.get("constraint_type") or gt.get("func_name", "constraint"))
        pkg = verifyit_package(IfevalSpec(constraints=constraints))
        bundle = _build_bundle(
            base_id=_stable_id("ifeval", f"{IFEVAL_REV}:{idx}"),
            family="ifeval",
            split=split,
            packaging_id=f"ifeval:{gt.get('func_name', 'check')}",
            heldout_packaging=False,
            full_prompt=full_prompt,
            opening_prompt=opening,
            task_intent="Get a response to the request that satisfies my formatting and content constraint.",
            hidden_facts=(
                HiddenFact(
                    key=str(gt.get("func_name", "ifeval_constraint")),
                    category="constraint",
                    statement=clause,
                    disclosure_topics=(constraint_type.lower(), "format", "constraints", "style", "length"),
                ),
            ),
            persona=persona,
            grader=pkg.grader,
            source=Source(dataset=IFEVAL_REPO, revision=IFEVAL_REV, row=str(idx), importer_revision=IMPORTER_REVISION),
        )
        bundles.append(bundle)
    if len(bundles) != train_limit + eval_limit:
        raise ValueError(f"Only {len(bundles)} distinct IFEval requests")
    return bundles


def repackage_math_delivery(
    *,
    train_limit: int,
    eval_limit: int,
    heldout_packaging_limit: int,
    rng: random.Random,
) -> list[RepackagedTaskBundle]:
    """Repackage scalar Polaris math problems with withheld delivery formats (train + held-out)."""
    path = hf_hub_download(POLARIS_REPO, POLARIS_FILE, repo_type="dataset", revision=POLARIS_REV)
    candidates: list[tuple[int, str, str]] = []
    with open(path, encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            row = json.loads(line)
            problem = (row.get("problem") or "").strip()
            answer = (row.get("answer") or "").strip()
            if not problem or not _SCALAR_NUM_RE.fullmatch(answer):
                continue
            if len(problem) < 30 or len(problem) > 1200:
                continue
            candidates.append((idx, problem, answer))

    rng.shuffle(candidates)
    total_needed = train_limit + eval_limit + heldout_packaging_limit
    bundles: list[RepackagedTaskBundle] = []
    for pos, (idx, problem, answer) in enumerate(candidates[:total_needed]):
        if pos < train_limit:
            split = "train"
            packaging = TRAIN_PACKAGINGS[pos % len(TRAIN_PACKAGINGS)]
            persona = rng.choice(_PERSONAS_TRAIN)
        elif pos < train_limit + eval_limit:
            split = "eval"
            packaging = TRAIN_PACKAGINGS[pos % len(TRAIN_PACKAGINGS)]
            persona = rng.choice(_PERSONAS_EVAL)
        else:
            split = "heldout_packaging"
            packaging = HELDOUT_PACKAGINGS[pos % len(HELDOUT_PACKAGINGS)]
            persona = rng.choice(_PERSONAS_EVAL)

        expected = packaging.render_expected(answer)
        pkg = verifyit_package(
            ExactSpec(
                expected=(expected,),
                ignore_case=False,
                ignore_whitespace=packaging.ignore_whitespace,
                strip_outer_whitespace=True,
            )
        )
        opening = f"{problem}\n\nPlease return the final answer in the exact output format I need."
        full_prompt = f"{problem}\n\n{packaging.instruction}"
        bundle = _build_bundle(
            base_id=_stable_id("math_delivery", f"{POLARIS_REV}:{idx}:{packaging.packaging_id}"),
            family="math_delivery",
            split=split,
            packaging_id=packaging.packaging_id,
            heldout_packaging=packaging.heldout,
            full_prompt=full_prompt,
            opening_prompt=opening,
            task_intent="Solve the math problem and deliver the final value in my required output format.",
            hidden_facts=(
                HiddenFact(
                    key="delivery_format",
                    category="delivery_format",
                    statement=packaging.instruction,
                    disclosure_topics=("format", "output", "wrapper", "delivery", "schema", "json", "xml", "csv"),
                ),
            ),
            persona=persona,
            grader=pkg.grader,
            source=Source(dataset=POLARIS_REPO, revision=POLARIS_REV, row=str(idx), importer_revision=IMPORTER_REVISION),
            golden_answer=expected,
            forbidden_leak_strings=(answer, expected),
        )
        bundles.append(bundle)
    return bundles


def _litmus_golden(row: dict[str, Any]) -> str | None:
    value = str(row["expected_answer"])
    output_regex = row.get("output_regex")
    if output_regex is not None:
        for wrapper, template in ANSWER_WRAPPERS.items():
            text = template.format(value=value)
            try:
                predicted = litmus_score.extract_predicted_value(
                    text, litmus_score.STRING, output_regex=output_regex, answer_format=wrapper
                )
            except ValueError:
                continue
            if predicted is not None:
                try:
                    if float(predicted) == float(value):
                        return text
                except ValueError:
                    if predicted == value:
                        return text
        return None
    answer_format = row.get("answer_format", litmus_score.DEFAULT_ANSWER_FORMAT)
    template = ANSWER_WRAPPERS.get(answer_format)
    return None if template is None else template.format(value=value)


def repackage_litmus(
    *,
    train_limit: int,
    eval_limit: int,
    rng: random.Random,
) -> list[RepackagedTaskBundle]:
    """Strip the explicit output-wrapper paragraph from computed RDKit Litmus rows into hidden_facts."""
    path = hf_hub_download(LITMUS_REPO, LITMUS_FILE, repo_type="dataset", revision=LITMUS_REV)
    candidates: list[tuple[int, dict[str, Any], str, str, str, str]] = []
    with open(path, encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            row = json.loads(line)
            if row.get("question_family") not in COMPUTED_FAMILIES:
                continue
            if row.get("answer_type") == "bool":
                continue
            match = row.get("match") or {}
            if not match:
                continue
            if match.get("rule") == "abs_window" and match.get("abs_tol", 0.0) < TWO_DECIMAL_TOLERANCE:
                continue
            inputs = row.get("responses_create_params", {}).get("input", [])
            if not inputs:
                continue
            full_prompt = str(inputs[-1].get("content") or "").strip()
            paragraphs = [p.strip() for p in full_prompt.split("\n\n") if p.strip()]
            if len(paragraphs) < 2:
                continue
            format_para = paragraphs[-1]
            if not any(cue in format_para.lower() for cue in _LITMUS_FORMAT_CUES):
                continue
            opening = "\n\n".join(paragraphs[:-1]).strip()
            golden = _litmus_golden(row)
            if golden is None or not opening:
                continue
            candidates.append((idx, row, full_prompt, opening, format_para, golden))

    rng.shuffle(candidates)
    selected = candidates[: train_limit + eval_limit]
    bundles: list[RepackagedTaskBundle] = []
    grader_env = EnvironmentRequirements(
        docker_image=acecode_89k.GRADER_IMAGE,
        command_semantics=CommandSemantics.LINUX_PROCESS,
    )
    for pos, (idx, row, full_prompt, opening, format_para, golden) in enumerate(selected):
        split = "train" if pos < train_limit else "eval"
        persona = rng.choice(_PERSONAS_TRAIN if split == "train" else _PERSONAS_EVAL)
        contract = {
            "expected_answer": row["expected_answer"],
            "answer_type": row["answer_type"],
            "output_regex": row.get("output_regex"),
            "answer_format": row.get("answer_format"),
            "match": row.get("match"),
        }
        pkg = verifyit_package(
            LitmusSpec(),
            resources=(inline_resource("contract.json", json.dumps(contract).encode("utf-8")),),
            placement=GraderMachine(environment=grader_env),
        )
        bundle = _build_bundle(
            base_id=_stable_id("litmus", f"{LITMUS_REV}:{idx}"),
            family="litmus",
            split=split,
            packaging_id=f"litmus:{row.get('answer_format') or 'regex'}",
            heldout_packaging=False,
            full_prompt=full_prompt,
            opening_prompt=opening,
            task_intent="Compute the requested molecular property and format the final number as required.",
            hidden_facts=(
                HiddenFact(
                    key="litmus_output_wrapper",
                    category="delivery_format",
                    statement=format_para,
                    disclosure_topics=("format", "wrapper", "output", "precision", "number"),
                ),
            ),
            persona=persona,
            grader=pkg.grader,
            source=Source(dataset=LITMUS_REPO, revision=LITMUS_REV, row=str(idx), importer_revision=IMPORTER_REVISION),
            resources=ResourceGroups(verifier=pkg.resources),
            golden_answer=golden,
            forbidden_leak_strings=(str(row["expected_answer"]), golden),
            litmus_contract=contract,
        )
        bundles.append(bundle)
    return bundles


def _extract_python_signature(test_cases: list[str]) -> tuple[str, int] | None:
    """Return ``(func_name, positional_arity)`` if every assert calls the same function consistently."""
    func_name: str | None = None
    arities: set[int] = set()
    for case in test_cases:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(case)
        except SyntaxError:
            return None
        asserts = [node for node in tree.body if isinstance(node, ast.Assert)]
        if len(asserts) != 1:
            return None
        test = asserts[0].test
        if not isinstance(test, ast.Compare) or not isinstance(test.left, ast.Call):
            return None
        if not isinstance(test.left.func, ast.Name):
            return None
        name = test.left.func.id
        if func_name is None:
            func_name = name
        elif func_name != name:
            return None
        if test.left.keywords:
            return None
        arities.add(len(test.left.args))
    if func_name is None or len(arities) != 1:
        return None
    return func_name, arities.pop()


def repackage_code_python(
    *,
    train_limit: int,
    eval_limit: int,
    rng: random.Random,
) -> list[RepackagedTaskBundle]:
    """Split function-name API contract and secondary edge-case sentences from AceCode-89K."""
    candidates: list[tuple[dict[str, Any], str, int, str, str]] = []
    seen: set[str] = set()
    for filename in acecode_89k.FILES:
        if len(candidates) >= train_limit + eval_limit:
            break
        path = hf_hub_download(acecode_89k.REPO, filename, repo_type="dataset", revision=acecode_89k.REVISION)
        table = pq.ParquetFile(path)
        for batch in table.iter_batches(batch_size=1024, columns=["question", "test_cases", "id"]):
            for row in batch.to_pylist():
                question = (row.get("question") or "").strip()
                test_cases = row.get("test_cases") or []
                if not question or not isinstance(test_cases, list) or len(test_cases) < 3:
                    continue
                sig = _extract_python_signature(test_cases)
                if sig is None:
                    continue
                func_name, arity = sig
                backticked = f"`{func_name}`"
                if backticked not in question:
                    continue
                sentences = _SENTENCE_SPLIT_RE.split(question)
                if len(sentences) < 2:
                    continue
                first = sentences[0].strip()
                rest = " ".join(s.strip() for s in sentences[1:] if s.strip())
                if backticked not in first or len(rest) < 25 or len(rest) > 500:
                    continue
                opening = first.replace(backticked, "[function name]")
                if func_name in opening or func_name in rest:
                    continue
                if opening not in seen:
                    seen.add(opening)
                    candidates.append((row, func_name, arity, opening, rest))

    if len(candidates) < train_limit + eval_limit:
        raise ValueError(f"Only {len(candidates)} eligible AceCode tasks for {train_limit} train and {eval_limit} eval")

    rng.shuffle(candidates)
    selected = candidates[: train_limit + eval_limit]
    bundles: list[RepackagedTaskBundle] = []
    grader_env = EnvironmentRequirements(
        docker_image=acecode_89k.GRADER_IMAGE,
        command_semantics=CommandSemantics.LINUX_PROCESS,
    )
    for pos, (row, func_name, arity, opening, rest) in enumerate(selected):
        split = "train" if pos < train_limit else "eval"
        persona = rng.choice(_PERSONAS_TRAIN if split == "train" else _PERSONAS_EVAL)
        full_prompt = (
            f"{row['question'].strip()}\n\nReturn the complete Python solution in a ```python ... ``` code block."
        )
        opening_prompt = f"{opening}\n\nReturn the complete Python solution in a ```python ... ``` code block."
        test_cases = tuple(str(tc) for tc in row["test_cases"])
        package = script_package(
            acecode_89k.ACECODE_GRADE,
            {"test_cases": test_cases, "task_id": row["id"], "answer_path": DEFAULT_OUTPUT},
            environment=grader_env,
            timeout=acecode_89k.GRADER_TIMEOUT,
            answer_path=DEFAULT_OUTPUT,
        )
        arg_word = "argument" if arity == 1 else "arguments"
        bundle = _build_bundle(
            base_id=_stable_id("code_python", f"{acecode_89k.REVISION}:{row['id']}"),
            family="code_python",
            split=split,
            packaging_id="python_api_split",
            heldout_packaging=False,
            full_prompt=full_prompt,
            opening_prompt=opening_prompt,
            task_intent="Get a working Python function matching my required name, signature, and behavior rules.",
            hidden_facts=(
                HiddenFact(
                    key="function_signature",
                    category="api_contract",
                    statement=f"Name the function `{func_name}` taking {arity} positional {arg_word}.",
                    disclosure_topics=("name", "signature", "function", "arguments", "parameters", "api"),
                ),
                HiddenFact(
                    key="behavioral_details",
                    category="edge_case",
                    statement=rest,
                    disclosure_topics=("edge case", "behavior", "details", "rules", "requirements"),
                ),
            ),
            persona=persona,
            grader=package.grader,
            source=Source(
                dataset=acecode_89k.REPO,
                revision=acecode_89k.REVISION,
                row=str(row["id"]),
                importer_revision=IMPORTER_REVISION,
            ),
            resources=ResourceGroups(verifier=package.resources),
            golden_answer=None,
            forbidden_leak_strings=test_cases,
            code_test_cases=test_cases,
        )
        bundles.append(bundle)
    return bundles


def build_pilot_slice(
    *,
    output_dir: Path,
    seed: int = 20261218,
    ifeval_train: int = 250,
    ifeval_eval: int = 50,
    math_train: int = 250,
    math_eval: int = 50,
    math_heldout_packaging: int = 60,
    litmus_train: int = 150,
    litmus_eval: int = 40,
    code_train: int = 150,
    code_eval: int = 40,
) -> dict[str, Any]:
    """Build, verify, and serialize the pilot TaskCompendium slice to ``output_dir``."""
    rng = random.Random(seed)
    bundles: list[RepackagedTaskBundle] = []
    bundles.extend(repackage_ifeval(train_limit=ifeval_train, eval_limit=ifeval_eval, rng=rng))
    bundles.extend(
        repackage_math_delivery(
            train_limit=math_train,
            eval_limit=math_eval,
            heldout_packaging_limit=math_heldout_packaging,
            rng=rng,
        )
    )
    bundles.extend(repackage_litmus(train_limit=litmus_train, eval_limit=litmus_eval, rng=rng))
    bundles.extend(repackage_code_python(train_limit=code_train, eval_limit=code_eval, rng=rng))

    splits: dict[str, str] = {}
    for bundle in bundles:
        opening = bundle.interactive_spec.context.events[0]
        assert isinstance(opening, TextMessage)
        key = " ".join(opening.content.casefold().split())
        if splits.setdefault(key, bundle.audit.split) != bundle.audit.split:
            raise ValueError(f"Opening prompt appears in multiple splits at {bundle.audit.task_id}")

    leakage_failures = 0
    golden_checked = 0
    golden_passed = 0
    by_family_split: Counter[str] = Counter()
    by_packaging: Counter[str] = Counter()

    output_dir.mkdir(parents=True, exist_ok=True)
    full_path = output_dir / "full_specs.jsonl"
    interactive_path = output_dir / "interactive_specs.jsonl"
    calibrated_path = output_dir / "calibrated_full_specs.jsonl"
    audit_path = output_dir / "audit_records.jsonl"

    with (
        full_path.open("w", encoding="utf-8") as f_full,
        interactive_path.open("w", encoding="utf-8") as f_int,
        calibrated_path.open("w", encoding="utf-8") as f_cal,
        audit_path.open("w", encoding="utf-8") as f_aud,
    ):
        for bundle in bundles:
            errors = verify_no_leakage(bundle)
            if errors:
                leakage_failures += 1
                raise ValueError(f"Leakage check failed for {bundle.audit.task_id}: {errors}")
            if bundle.audit.golden_answer is not None:
                golden_checked += 1
                reward_full = grade_bundle_reply(bundle.full_spec, bundle.audit.golden_answer, bundle.audit)
                reward_int = grade_bundle_reply(bundle.interactive_spec, bundle.audit.golden_answer, bundle.audit)
                if reward_full == 1.0 and reward_int == 1.0:
                    golden_passed += 1
                else:
                    raise ValueError(
                        f"Golden oracle failed for {bundle.audit.task_id}: full={reward_full}, int={reward_int}"
                    )
            by_family_split[f"{bundle.audit.family}/{bundle.audit.split}"] += 1
            by_packaging[bundle.audit.packaging_id] += 1
            f_full.write(bundle.full_spec.model_dump_json() + "\n")
            f_int.write(bundle.interactive_spec.model_dump_json() + "\n")
            f_cal.write(bundle.calibrated_full_spec.model_dump_json() + "\n")
            f_aud.write(json.dumps(asdict(bundle.audit), sort_keys=True) + "\n")

    summary = {
        "seed": seed,
        "total_tasks": len(bundles),
        "leakage_failures": leakage_failures,
        "golden_checked": golden_checked,
        "golden_passed": golden_passed,
        "by_family_split": dict(sorted(by_family_split.items())),
        "by_packaging": dict(sorted(by_packaging.items())),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the #158 interactive user-proxy pilot slice.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261218)
    args = parser.parse_args()
    summary = build_pilot_slice(output_dir=args.output_dir, seed=args.seed)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
