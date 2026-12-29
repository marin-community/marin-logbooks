# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Writer families and scoring contracts for the Taskforge seed pilot."""

from dataclasses import dataclass
from enum import StrEnum


class ScoringKind(StrEnum):
    BINARY = "binary"
    PARTIAL_CREDIT = "partial_credit"
    LLM_JUDGE = "llm_judge"
    LLM_JUDGE_FALLBACK = "llm_judge_fallback"


@dataclass(frozen=True, slots=True)
class FamilySpec:
    name: str
    sources: tuple[str, ...]
    workflow: str
    build: str
    grader: str
    null: str
    knobs: tuple[tuple[str, tuple[str, ...]], ...]
    needs_repository: bool = False
    scoring: ScoringKind = ScoringKind.BINARY


REBENCH = "SWE-rebench:ibragim-bad/SWE-rebench-V2.1@sealed-20261124"
OPENSWE = "TaskTrove:GAIR__OpenSWE__openswe_oss"
FACET = "FACET-Terminal:FACET-Terminal/FACET-Terminal-Tasks-6k"
NL2BASH = "TaskTrove:DCAgent2__nl2bash-tasks-cleaned-oracle-v2"
TERMINAL_HORIZON = "shunzou05:TerminalHorizon-Environment/train"
SWE_KNOBS = (
    ("files", ("1", "2-3", "4-8")),
    ("issue style", ("precise", "symptoms only")),
    ("failing tests", ("one", "two", "three")),
)
FAMILIES = (
    FamilySpec(
        "tb2",
        (TERMINAL_HORIZON, "TaskTrove:smartie-calibforge-rebuilt-v1"),
        "An operator investigates and resolves an offline incident using the shell.",
        "Seeded setup data, an executable oracle, and hidden final-state tests.",
        "VerifyIt workspace_state checks independently computed final state. The oracle passes and "
        "no-op and partial controls fail.",
        "Abandon if setup or grading depends on time, network, or unpinned data.",
        (
            ("subtasks", ("1", "2", "3", "4")),
            ("minutes", ("15", "25", "40", "60")),
            ("hidden state", ("flat", "nested", "cross-file")),
        ),
    ),
    FamilySpec(
        "ot-tblite",
        (NL2BASH, "TaskTrove:smartie-calibforge-rebuilt-v1", TERMINAL_HORIZON),
        "An administrator completes a bounded offline shell task.",
        "Create a small deterministic starting workspace and an executable oracle.",
        "VerifyIt workspace_state checks exact final state. A no-op and a superficially plausible shortcut fail.",
        "Abandon if the image cannot reproduce the required filesystem semantics.",
        (("subtasks", ("1", "2")), ("minutes", ("5", "10", "15", "20"))),
    ),
    FamilySpec(
        "ds-1000",
        ("timodonnell:bixbench-instruction-following-fixes/train",),
        "An analyst completes an offline Python data transformation in solution.py.",
        "Generate fresh inputs and execute the reference on both the original and perturbed datasets.",
        "pytest checks outputs, shapes, and edge cases. A plausible wrong API or edge-case control fails.",
        "Abandon if the pinned image lacks the chosen library or the reference is nondeterministic.",
        (
            ("chained operations", ("1", "2", "3", "4")),
            ("library", ("NumPy", "pandas", "SciPy", "scikit-learn", "Matplotlib")),
            ("input perturbations", ("1", "2", "3")),
        ),
    ),
    FamilySpec(
        "swebench-multilingual",
        (REBENCH,),
        "A maintainer fixes a reproducible issue in the pinned repository using its native tooling.",
        "Inject a deterministic defect and derive the issue from failing tests. Keep the inverse patch as the oracle.",
        "Run the source test command with fail-to-pass and pass-to-pass cases. The inverse patch passes, no-op fails.",
        "Abandon if the pin, test command, or test transitions cannot be reproduced.",
        SWE_KNOBS,
        needs_repository=True,
    ),
    FamilySpec(
        "swebench-pro-hard",
        ("PrimeIntellect:PrimeIntellect/Scale-SWE-Verified", REBENCH),
        "A maintainer resolves an offline ticket that affects several components of a pinned repository.",
        "Remove behavior across the relevant files. Keep the inverse change and record fail-to-pass and pass-to-pass.",
        "Run the source test command. Require the gold patch to pass and an incomplete cross-file patch to fail.",
        "Abandon if tests do not exercise the stated contract across affected files.",
        SWE_KNOBS,
        needs_repository=True,
    ),
    FamilySpec(
        "swebench-science",
        (OPENSWE, REBENCH),
        "A scientific-library maintainer investigates a reproducible analysis or numerical issue.",
        "Inject a numerical or API defect, preserve the fix, and write a deterministic reproducer.",
        "pytest checks the observed failure, corrected results, and pass-to-pass cases with explicit tolerances.",
        "Abandon if the repository is outside scientific software or the failure is flaky.",
        SWE_KNOBS,
        needs_repository=True,
    ),
)

REPAIR_SOURCES = {"tb2": FACET, "ot-tblite": NL2BASH, "swebench-multilingual": REBENCH, "swebench-science": OPENSWE}

CHAT_KNOBS = (
    ("reasoning steps", ("1", "2", "3-4")),
    ("constraints", ("1", "2", "3")),
)

CHAT_PROFILES = (
    (
        "gpqa-diamond",
        "Choose an answer to a science question based on an open excerpt.",
        "mcq",
        "Check that exactly one of four options follows.",
        ScoringKind.BINARY,
    ),
    (
        "arc-agi-2",
        "Infer the transformation from original grids.",
        "structured_exact",
        "Verify the private target grid and test for competing rules, wrong cells and wrong shapes.",
        ScoringKind.BINARY,
    ),
    (
        "simpleqa-verified",
        "Answer a fact question supported by an open source span.",
        "judge labels",
        "Check an alias, a wrong fact, and an abstention.",
        ScoringKind.LLM_JUDGE,
    ),
    (
        "facts-grounding-v2",
        "Answer from the attached document and support each claim.",
        "judge labels",
        "Check grounded, unsupported and off-request replies.",
        ScoringKind.LLM_JUDGE,
    ),
    (
        "imo-answerbench",
        "Find a closed-form answer to an olympiad problem.",
        "math with a judge fallback",
        "Check equivalent forms and an independently derived answer.",
        ScoringKind.LLM_JUDGE_FALLBACK,
    ),
    (
        "imo-proofbench",
        "Prove the stated olympiad claim.",
        "judge labels",
        "Compare a complete proof with a proof missing a necessary step.",
        ScoringKind.LLM_JUDGE,
    ),
    (
        "genomeqa",
        "Read or count bases in a supplied non-pathogenic reference sequence excerpt.",
        "mcq",
        "Run the label computation on the fixed public reference window.",
        ScoringKind.BINARY,
    ),
    (
        "physics-verified",
        "Solve a multi-part physics problem.",
        "judge checklist",
        "Check each reference and grade partial work per part.",
        ScoringKind.LLM_JUDGE,
    ),
    (
        "pdbthink",
        "Report numeric measurements for a supplied structure file.",
        "numeric",
        "Check the reference measurement and rounding tolerance.",
        ScoringKind.BINARY,
    ),
    (
        "frontierscience-olympiad",
        "Calculate an expression or value from open science material.",
        "math or numeric grading with a judge fallback",
        "Check dimensions and execute the reference.",
        ScoringKind.LLM_JUDGE_FALLBACK,
    ),
    (
        "frontierscience-research",
        "Answer a bounded research question from a recent open paper.",
        "judge checklist",
        "Check the evidence for each rubric criterion.",
        ScoringKind.LLM_JUDGE,
    ),
    (
        "ifbench",
        "Write a response obeying machine-checkable constraints.",
        "VerifyIt ifeval with registered constraints",
        "Run each constraint checker on positive and negative controls.",
        ScoringKind.BINARY,
    ),
    (
        "livecodebench",
        "Solve an original programming problem from a standalone statement.",
        "stdio",
        "Compare the reference against brute force on small cases.",
        ScoringKind.BINARY,
    ),
    (
        "mrcr",
        "Resolve a reference in an original long conversation.",
        "VerifyIt exact equality with the required prefix",
        "Record the target when generating the transcript.",
        ScoringKind.PARTIAL_CREDIT,
    ),
    (
        "longbench-v2",
        "Answer an evidence-dependent question about an open document.",
        "mcq",
        "Check that only one choice follows from a quoted span.",
        ScoringKind.BINARY,
    ),
    (
        "multichallenge",
        "Continue a conversation while retaining earlier instructions.",
        "judge labels",
        "Check compliant and forgetful replies.",
        ScoringKind.LLM_JUDGE,
    ),
    (
        "supergpqa-2500",
        "Choose an answer in a sampled academic discipline.",
        "mcq",
        "Check that distractors are distinct and only one choice is correct.",
        ScoringKind.BINARY,
    ),
)
CHAT_FAMILIES = tuple(
    FamilySpec(
        name,
        (),
        workflow,
        "Write the prompt, reference, grader and three controls. Record the seed provenance.",
        f"Use {grader}. {controls}",
        "Abandon if the reference, grading, or seed provenance is ambiguous.",
        CHAT_KNOBS,
        scoring=scoring,
    )
    for name, workflow, grader, controls, scoring in CHAT_PROFILES
)
ALL_FAMILIES = (*FAMILIES, *CHAT_FAMILIES)
ADVERSARY_BYPASS_FAMILIES = frozenset(family.name for family in ALL_FAMILIES if family.scoring is not ScoringKind.BINARY)
