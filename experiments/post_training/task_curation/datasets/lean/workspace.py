# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compiler-interactive Lean 4 workspace tasks graded by kernel replay in a separate clean machine.

Each task starts the solver in an offline shell machine with Lean v4.34.1, Mathlib, one ``bash`` tool
(matching the Goedel-Prover-V3 trace tool shape), and ``/work/Main.lean`` holding the frozen theorem
statement with ``sorry``. The solver edits and compiles ``/work/Main.lean``; when it finishes, only
``/work/Main.lean`` is captured and graded by ``lean_workspace_grade.py`` (reusing ``lean_grade.py``)
in a fresh grader machine. Reference proofs and grader files never reach the solver's machine.
"""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from finestore.rl.status_taxonomy import DataRestriction
from shellbox.machine import NetworkPolicy
from taskcompendium.convert.answers import EVIDENCE_PATH, evidence_resource
from taskcompendium.convert.script_grader import grade_script, script_package
from taskcompendium.convert.tasks import workspace_task
from taskcompendium.models import (
    ConversationInput,
    FunctionDefinition,
    ShellToolBinding,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, ImportRejection, IntendedUse, RawRow, WorkspaceFiles
from taskcompendium.runtime.resources import inline_resource, resource_bytes

from experiments.post_training.task_curation.datasets.lean.lean_grade import LEAN_VERSION, Contract, without_comments
from experiments.post_training.task_curation.datasets.lean.numina import (
    NUMINA_FILE,
    NUMINA_REVISION,
    PRIME_LISTS,
    convert_numina,
    is_human_proof_row,
    prime_list_source,
    replies_source,
)
from experiments.post_training.task_curation.datasets.lean.proofs import (
    LEAN_GRADER_MEMORY_MB,
    LEAN_GRADER_STORAGE_MB,
    LEAN_SCORER_TIMEOUT,
    lean_local_environment,
)
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin

HERE = Path(__file__).resolve().parent
WORK_DIR = "/work"
MAIN_LEAN_PATH = "/work/Main.lean"
MAIN_LEAN_RESOURCE = "work/Main.lean"
LEAN_WORKSPACE_GRADE = grade_script(
    HERE / "lean_workspace_grade.py",
    inline_resource("lean_grade.py", (HERE / "lean_grade.py").read_bytes()),
)

SYSTEM_PROMPT = "You are a helpful Lean 4 theorem-proving assistant that can interact with a computer shell."
INSTRUCTIONS = """Replace the `sorry` in `Main.lean` with a complete Lean 4 proof (Lean v{version}, Mathlib v{version}).

Your working directory is `/work`.
The fixed target file is `/work/Main.lean` (relative path `Main.lean`).
Mathlib source files are installed at `/opt/lean/mathlib` (also linked at `/deps/mathlib`).
The protected declaration is `{target}`. Its statement and all declarations above it must remain unchanged when verified.
{informal_block}
Check your proof with `lean -j1 Main.lean` (you can search Mathlib under `/opt/lean/mathlib` or `/deps/mathlib` and use scratch `.lean` files). Do not use `sorry`, `admit`, `native_decide`, or new axioms. Fix every compiler error and any `sorry` warning before submitting with `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`."""

BASH_TOOL = FunctionDefinition(
    name="bash",
    description="Execute a bash command",
    parameters={
        "type": "object",
        "properties": {"command": {"type": "string", "description": "The bash command to execute"}},
        "required": ["command"],
        "additionalProperties": False,
    },
)


def initial_main_lean(contract: Contract) -> bytes:
    """Initial ``/work/Main.lean`` mounted in the solver's workspace."""
    return f"{contract.prefix.rstrip()}\n\n{contract.statement.rstrip()} by\n  sorry\n".encode()


AGENT_SETUP_COMMANDS = (
    "mkdir -p /work /tmp/lean-shims && "
    "([ -e /deps/mathlib ] || (mkdir -p /deps && ln -s /opt/lean/mathlib /deps/mathlib)) 2>/dev/null || true && "
    "printf '#!/bin/sh\\nexport LEAN_PATH=\"${LEAN_PATH:-$(cat /opt/lean/lean-path)}\"\\n"
    "exec \"$(cat /opt/lean/lean-bin)\" \"$@\"\\n' > /tmp/lean-shims/lean && "
    "chmod 755 /tmp/lean-shims/lean",
)
AGENT_ENV = {"PATH": "/tmp/lean-shims:/opt/elan/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"}


def lean_workspace_task(
    row: RawRow,
    context: ConversionContext,
    contract: Contract,
    informal: str,
    evidence: dict[str, Any],
) -> TaskSpec:
    """A shell workspace task for proving ``contract`` in ``/work/Main.lean`` with kernel-replay grading."""
    grader_env = (context.grader_environment or lean_local_environment()).model_copy(
        update={"network": NetworkPolicy.DENY, "storage_mb": None}
    )
    agent_env = grader_env.model_copy(
        update={
            "working_directory": WORK_DIR,
            "setup_commands": AGENT_SETUP_COMMANDS,
            "environment_variables": {**grader_env.environment_variables, **AGENT_ENV},
        }
    )
    package = script_package(
        LEAN_WORKSPACE_GRADE,
        asdict(contract),
        environment=grader_env,
        timeout=LEAN_SCORER_TIMEOUT,
        answer_path=None,
    )
    informal_clean = informal.strip()
    informal_block = f"\nInformal problem statement:\n{informal_clean}\n" if informal_clean else ""
    instruction = INSTRUCTIONS.format(
        version=LEAN_VERSION, target=contract.target, informal_block=informal_block
    )
    task = workspace_task(
        row,
        instruction=instruction,
        package=package,
        environment=agent_env,
        output_paths=(MAIN_LEAN_PATH,),
        verifier=(evidence_resource(evidence),),
        worker=(inline_resource(MAIN_LEAN_RESOURCE, initial_main_lean(contract)),),
        tags=("lean", "proof", "kernel-replay", "compiler", f"lean-v{LEAN_VERSION}"),
    )
    return task.model_copy(
        update={
            "interaction_tools": (BASH_TOOL,),
            "tool_bindings": {"bash": ShellToolBinding(command_parameter="command")},
        }
    )


def convert_numina_workspace(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    """Convert one NuminaMath-LEAN row into a compiler-interactive workspace task."""
    one_reply = convert_numina(row, context)
    if isinstance(one_reply, ImportRejection):
        return one_reply
    config_resource = next(res for res in one_reply.resources.verifier if res.path == "config.json")
    evidence_res = next(res for res in one_reply.resources.verifier if res.path == EVIDENCE_PATH)
    contract = Contract.from_config(json.loads(resource_bytes(config_resource)))
    evidence = json.loads(resource_bytes(evidence_res))
    task = lean_workspace_task(row, context, contract, row.data["problem"], evidence)
    return task.model_copy(update={"labels": one_reply.labels})


def human_workspace_proof(task: TaskSpec) -> WorkspaceFiles:
    """Golden control: the row's human proof written to ``/work/Main.lean``."""
    resource = next(res for res in task.resources.verifier if res.path == EVIDENCE_PATH)
    proof = without_comments(json.loads(resource_bytes(resource))["proof"]).strip()
    return WorkspaceFiles({MAIN_LEAN_PATH: (proof + "\n").encode()})


NUMINA_COMPILER_CONTROLS = Controls(
    golden=human_workspace_proof,
    memory_mb=LEAN_GRADER_MEMORY_MB,
    storage_mb=LEAN_GRADER_STORAGE_MB,
)


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.PROJECT_NUMINA,
                upstream_dataset="NuminaMath-LEAN",
                upstream_name="NuminaMath-LEAN",
                build_path="Lean kernel replay (compiler)",
                family="math-proof",
                tags=("lean", "theorem-proving", "agentic", "compiler", "license:apache-2.0"),
                notes="Competition problems as compiler-interactive /work/Main.lean workspace tasks.",
            ),
            config=CurationRecipe(
                name="lean-numina-human-compiler",
                source=HfSource(
                    "project-numina/NuminaMath-LEAN",
                    NUMINA_REVISION,
                    (NUMINA_FILE,),
                    SourceFormat.PARQUET,
                    select=is_human_proof_row,
                ),
                convert=convert_numina_workspace,
                version="1",
                intended_use=IntendedUse.TRAIN,
                controls=NUMINA_COMPILER_CONTROLS,
                inputs={**{name: prime_list_source(name) for name in PRIME_LISTS}, "replies": replies_source()},
                grader=None,
            ),
        )
    ]
