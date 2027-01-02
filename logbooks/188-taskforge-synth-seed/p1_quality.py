# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared solver-facing checks and construction rules for #188 repair tasks."""

import json
from collections.abc import Sequence
from random import Random

from p1_longbench_contract import longbench_control
from p1_closed_form import CLOSED_FORMS, FINAL_LETTER, FINAL_VALUE, states_closed_form
from shellbox.machine import NetworkPolicy
from taskcompendium.grader import verifyit_package
from taskcompendium.grading_result import Outcome
from taskcompendium.models import (
    ArtifactKind,
    GraderMachine,
    TaskSpec,
    TextMessage,
    VerifierArtifact,
    VerifyitGrader,
    judge_spec,
    verifyit_spec,
)
from taskforge.lowering import requirements
from taskforge.model.controls import CONTROLS, Candidate, Control, ControlKind, RewardBand
from taskforge.model.quality import QualityFinding, QualityProfile
from taskforge.policy import GRADER_BASE_IMAGE
from taskforge.stages.quality import CHOICES, read_choices, visible_checks, visible_text
from taskforge.stages.quality import words as normalized_words
from taskforge.stages.quality_contract import MIN_REASONING_JUDGE_COMPLETION_TOKENS, RESEARCH_PROMPT_ONLY_FILE
from verifyit.modes.grade_mcq import extract_final_choice
from verifyit.spec import JudgeSpec, MathSpec, MathType, McqExtraction, McqSpec, StdioSpec, WorkspaceStateSpec

DOCUMENT_ONLY = frozenset({"facts-grounding-v2", "longbench-v2"})
PDBTHINK_STRUCTURE_IMPORTER = "structural-query-v1"
MIN_RESTATEMENT_WORDS = 7
MAX_LENGTH_FRACTION = 2.0
AUTHORING_CHECKS = (
    "Write a natural request for the solver. Keep all evaluation, grading, exercise, control and label cues private. "
    "Avoid claims that the request is self-contained or contains everything needed. "
    "Do not restrict the solver's background knowledge except in FACTS Grounding and LongBench document work. "
    "For a reply task, embed the canonical worked reply in task.json as an inline resources.oracle file at "
    "solution/answer.txt. A file present only in your work directory is not part of the task. "
    "Put the exact same reply in a positive reply-only control and keep alternate-form and malformed probes separate. "
    "For multiple choice, use independently plausible options of comparable length, avoid copying the source into an "
    "option, and honor the supplied key position. Match proof grading to a substantive judge rubric. "
)


VERIFYIT_MODES = {
    "tb2": ("workspace_state", "pytest", "script"),
    "ot-tblite": ("workspace_state", "pytest", "script"),
    "ds-1000": ("pytest",),
    "swebench-multilingual": ("pytest", "gotest", "junit"),
    "swebench-pro-hard": ("pytest", "gotest", "junit"),
    "swebench-science": ("pytest",),
    "gpqa-diamond": ("mcq",),
    "arc-agi-2": ("structured_exact",),
    "simpleqa-verified": ("judge",),
    "facts-grounding-v2": ("judge",),
    "imo-answerbench": ("math", "judge"),
    "imo-proofbench": ("judge",),
    "genomeqa": ("mcq", "exact"),
    "physics-verified": ("judge", "math", "numeric"),
    "pdbthink": ("numeric", "exact"),
    "frontierscience-olympiad": ("math", "numeric", "judge"),
    "frontierscience-research": ("judge",),
    "ifbench": ("ifeval",),
    "livecodebench": ("stdio",),
    "mrcr": ("exact",),
    "longbench-v2": ("mcq",),
    "multichallenge": ("judge",),
    "supergpqa-2500": ("mcq",),
}

# Workspace pilot images checked by taskforge-188-p1-native-grader-image-probe.
PYTEST_UNAVAILABLE_ON = frozenset({
    "sha256:88200866dfff7ea7f5cbcb6ec7c8a701889efe6fe859fe64d6990e4b07ea4171",
    "sha256:8fc23199a66929a35c183c2592c022cd5a99f07fd512fc0e1b9cee4b7329fe2c",
    "sha256:167053a2bb901972bf2c1611f8f52c44d5fe7e762e5cab213708d82c421614db",
    "sha256:097e45046a74ee1dae3e6135df0c42723ba55092d246e7c9932f3bfa1e89b7b2",
    "sha256:239247b4474bd06f64928957080b8b3f0e6b889288c1d1c9cbe77ad489628254",
    "sha256:460ebf263e489b10d56154d7e3f4380623a3dbbb28c1c71d49a0a9766864801d",
    "sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76",
    "sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09",
})


def pilot_verifyit_modes(family: str, image: str | None) -> tuple[str, ...]:
    """Select grader modes that the pinned P1 workspace image can execute."""
    modes = VERIFYIT_MODES[family]
    if family in {"tb2", "ot-tblite"} and image and image.rpartition("@")[2] in PYTEST_UNAVAILABLE_ON:
        return tuple(mode for mode in modes if mode != "pytest")
    return modes


def verifier_prompt_template(family: str, modes: tuple[str, ...]) -> str:
    """Prepare literal verifier instructions for the policy formatter."""
    return verifier_instructions(family, modes=modes).replace("{", "{{").replace("}", "}}")


def verifier_instructions(family: str, *, modes: tuple[str, ...] | None = None) -> str:
    allowed = VERIFYIT_MODES[family] if modes is None else modes
    instructions = (
        f"Use a grader with kind verifyit and one of these registered modes: {', '.join(allowed)}. "
        "Supply its parameters, expected answer or private reference, and placement if required. "
        "Use only registered scoring contracts and tools. For native test modes, "
        "use an existing pinned test suite. Keep tests, grading criteria and reference answers private."
    )
    if "workspace_state" in allowed:
        example = verifyit_package(
            WorkspaceStateSpec(workspace="/workspace/collected"),
            placement=GraderMachine(
                environment=requirements(image=GRADER_BASE_IMAGE, workdir="/workspace").model_copy(
                    update={"network": NetworkPolicy.DENY}
                ),
                artifacts=(
                    VerifierArtifact(source="/workspace", target="/workspace/collected", kind=ArtifactKind.DIRECTORY),
                ),
            ),
        ).grader
        manifest = [
            {"path": "results", "kind": "directory", "entries": ["result.json"]},
            {
                "path": "results/result.json",
                "kind": "file",
                "reference": "expected/result.json",
                "format": "json",
                "mode": 0o600,
            },
            {"path": "scratch", "kind": "absent"},
        ]
        instructions += (
            " Use workspace_state for new offline tasks. Start task.json's grader field from this valid example. "
            "The directory artifact is required. Its source must equal the worker root, and its target must "
            "equal parameters.workspace. If the worker root is /app, change the artifact source to /app.\n"
            f"```json\n{example.model_dump_json(exclude_none=True)}\n```\n"
            "Put workspace-state.json and all named reference files "
            "in task.json resources.verifier. Use workspace-state.json as the relative grader.parameters.manifest. "
            "Use one assertion per relative path. This valid manifest checks the only file in results, the file's "
            "JSON and permissions, and the absence of scratch. Directory entries list distinct immediate names. "
            "The manifest uses the decimal JSON number 384 for Unix mode 600. Candidate resource modes use quoted "
            "octal strings. Use format bytes for exact file contents or json for JSON values. Put "
            "expected/result.json beside the manifest in the verifier resources.\n"
            f"```json\n{json.dumps(manifest, indent=2)}\n```\n"
            f"Use a fresh grader_machine with image {GRADER_BASE_IMAGE}. Set the worker working_directory "
            "explicitly to /workspace or /app. Use that same root in the prompt and copy the whole worker root "
            "to the VerifyIt workspace with one directory VerifierArtifact and no excludes or collect commands. "
            "Assemble the draft from one manifest. Choose the worker root first. Write the input fixtures "
            "and the oracle shell script, and use a local script to generate the inline JSON resources from "
            "their actual bytes. For every input the prompt tells the solver to use, pair its absolute "
            "path (for example /workspace/data/input.json) with a resources.worker entry at the same "
            "path without its leading slash (workspace/data/input.json). Put the absolute input paths "
            "in labels.workspace_inputs as a JSON-encoded list. List inputs only. A new output belongs "
            "in the prompt and verifier assertions, and starts absent."
            " Put the POSIX reference script in task.json resources.oracle at the exact relative path "
            "solution/oracle.sh. Both resource groups use source.kind inline_file and source.content_base64. "
            "Files left in your author's working directory or attached only to controls are unavailable "
            "on a fresh worker. Before submitting, decode the embedded fixtures and reconstruct the initial "
            "tree in a clean directory. Run the embedded oracle from the task's working directory, work "
            "out the correct state from those fixtures, and verify that the oracle passes and the no-op "
            "fails. Build the positive control from the oracle's final files, using paths relative to the worker "
            "root and octal strings such as 600 for control file modes. Workspace-state assertions produce binary "
            "rewards. Expect 1 for a correct workspace and 0 for an incorrect workspace. Replay each negative "
            "control against a clean initial tree and check its actual reward. Correct missing inputs and the oracle "
            "in task.json before retrying the same draft. When grade reports Cannot grade draft, change the "
            "invalid draft or candidate files before asking for another grade. Use grader_checks to identify each "
            "failing workspace path. When the oracle and negative controls earn their expected rewards, call submit. "
            "Keep the original solver image and use an offline worker and grader."
        )
    if "script" in allowed:
        instructions += (
            " A VerifyIt script is a last resort only if both the standard modes and a new declarative mode do not "
            "reasonably express the grader. Record a JSON object in the verifyit_script_justification task label. "
            "Its standard_modes object must explain why each listed non-script mode fails, and its declarative_mode "
            "string must explain why a declarative mode is unsuitable. Scripts cannot request an external judge."
        )
    if "judge" in allowed:
        instructions += (
            " Set require_committed_answer to true on every JudgeSpec. Grade only the claims the "
            "solver endorses. Explicitly rejected claims and unresolved incompatible alternatives "
            "do not count as answers. "
            f"Allow at least {MIN_REASONING_JUDGE_COMPLETION_TOKENS} completion tokens for the reasoning judge."
        )
    if family == "longbench-v2":
        instructions += (
            " Cross distractor variants when options contain several factual clauses. Each changed value "
            "must recur in at least two options. Avoid a key that can be identified by majority-voting "
            "the options without reading the document. Write only the question and four choices yourself. "
            "Construct task.json's context with this Python code after defining task and question_with_choices. "
            "Read the full source directly from the seed file so every character is preserved while serializing "
            "the draft. Keep a single source message followed by a single question message.\n"
            "```python\nimport json\nfrom pathlib import Path\n"
            "document = json.loads(Path('/seed/evidence.json').read_text(encoding='utf-8'))['document']\n"
            "task['context'] = {'events': [\n"
            "    {'role': 'user', 'content': document},\n"
            "    {'role': 'user', 'content': question_with_choices},\n"
            "]}\n"
            "task_path = Path('task.json')\n"
            "task_path.write_text(json.dumps(task, ensure_ascii=False), encoding='utf-8')\n"
            "assert json.loads(task_path.read_text(encoding='utf-8'))['context']['events'][0]['content'] == document\n"
            "```\n"
            "Keep the final user message for the question and exactly four choices, one per line in this "
            "format:\nA. First option\nB. Second option\nC. Third option\nD. Fourth option\n"
            "Ask about a comparison or relationship that requires two separated passages in this particular source. "
            "Ground the reference in those two passages and identify which observation rules out each wrong choice. "
            "Make each choice plausible to a reader who sees only the question. Avoid questions whose answer follows "
            "from general knowledge, a familiar study result, or the wording of the options. "
            "Use the assigned key position. Leave grader.placement unset. VerifyIt MCQ grades the answer in process."
        )
    if family in {"imo-answerbench", "frontierscience-olympiad"}:
        instructions += (
            " Prefer VerifyIt math for every extractable scalar, expression, tuple or set. "
            "Use one exact final-answer reference and fresh plain and both boxed hedge controls."
        )
        if "judge" in allowed:
            instructions += (
                " A JudgeSpec fallback must set require_single_answer to true and accept raw text "
                "through plain_text or stated_format."
            )
    if family == "frontierscience-olympiad":
        instructions += (
            " Pose a calculation about a benign physical or mathematical phenomenon with one final scalar. "
            "Intermediate quantities belong in the private derivation and are not separate deliverables. "
            "Use VerifyIt math or numeric with the same unit-free scalar in the expected value, the canonical "
            "reply and the positive control. Leave grader.placement unset for these reply-only parsers. "
            "Give the solver the reporting units and precision in the question."
        )
    if family == "frontierscience-research":
        grader = verifyit_package(JudgeSpec(
            rubric="checklist",
            criteria=("Replace with one checkable outcome required by the visible request.",),
            require_claim_endorsement=True,
            require_committed_answer=True,
            max_completion_tokens=MIN_REASONING_JUDGE_COMPLETION_TOKENS,
        )).grader
        instructions += (
            " Start with this valid checklist JudgeSpec object. Replace criteria with the actual answer requirements. "
            "Leave the judge model unset so Taskforge supplies the pinned judge.\n"
            f"```json\n{grader.model_dump_json(exclude_none=True)}\n```\n"
            "Each criterion must "
            "be required by the visible question or entailed by a complete correct answer. Accept equivalent "
            "supporting observations or reasoning when the question allows alternatives. Require explicit "
            "claim endorsement before measuring checklist credit. In task.json resources.oracle, also embed "
            f"{RESEARCH_PROMPT_ONLY_FILE} as an inline UTF-8 file. Its text is a concise, complete alternative "
            "answer to exactly the visible requests, with no extra deliverables. The checklist must award it "
            "full credit. Keep it separate from the canonical worked reply in solution/answer.txt. "
            "Run grade on the exact contents of each of these two files using the finished task.json. "
            "A differently worded reply does not validate the embedded answer. If either file scores below one, "
            "repair the missing requested outcome or remove an unrequested criterion and replay both files. "
            "Use judge.failed_criteria as one-based indices into your checklist when a reply earns partial credit. "
            "Once the two correct replies and the negative controls earn their expected rewards, submit that draft."
        )
    if family in {"multichallenge", "facts-grounding-v2"}:
        instructions += (
            " Set grader.parameters.references to a JSON array containing one complete private reference reply. "
            "Set grader.parameters.criteria to an array of requirements tied to the visible request. "
            "Taskforge supplies the binary VerifyIt judge instructions, labels and scores."
        )
    if family == "multichallenge":
        instructions += (
            " Make the final user request require a change to the last assistant reply while retaining at least one "
            "earlier requirement. Include a private oracle file solution/broken-constraint.txt with one plausible "
            "answer that violates exactly one retained requirement and otherwise follows the final request."
        )
    if family == "facts-grounding-v2":
        grader = verifyit_package(JudgeSpec(
            rubric="reference",
            references=("Replace with the complete grounded reply.",),
            criteria=("Replace with one requirement from the final request.",),
            max_completion_tokens=MIN_REASONING_JUDGE_COMPLETION_TOKENS,
        )).grader
        instructions += (
            " Start with this valid grader object. Replace the reference and criteria with task-specific text. "
            "Leave the judge model unset so Taskforge can supply the canonical binary grader.\n"
            f"```json\n{grader.model_dump_json(exclude_none=True)}\n```\n"
            "The reply must address the full request, with all factual claims supported by the visible document. "
            "Its first third alone must leave part of the request unanswered. For each rubric criterion, identify "
            "the deliverable in the visible final request that requires it. Drop a criterion if an otherwise "
            "complete answer can omit it. Ask for citations, terminology, or a particular format only when the "
            "request genuinely needs them. Grade supported paraphrases equally. Write the canonical reply in fresh "
            "prose that combines the relevant facts. Keep source phrases short and retain necessary names, numbers "
            "and units. If the overlap check fires, revise the reference prose and replay its matching positive control."
        )
    if family == "physics-verified" and "judge" in allowed:
        instructions += (
            " Multipart JudgeSpecs use the checklist rubric with at least two answer_fields and no separate criteria. "
            "Ask for exactly the declared JSON keys in an ordinary plain-text or stated-format reply. For a numeric "
            "key, put the same name and one reporting precision on its own line in the solver prompt, for example "
            "spatial_rate: give the value in m/s to 3 decimal places. Put the expected bare scalar and tolerance "
            "only in the private judge field. A qualitative field's name and polarity belong in its rubric. "
            "Construct the private canonical answer as one object, for example "
            '{"spatial_rate": 2.375, "trend": "The mode shifts upward."}. '
            "Use your own field names and values. Round numeric output to the stated precision and omit its units "
            "from JSON values. Serialize the complete object once with json.dumps(answer, allow_nan=False). "
            "Use that string as the grade tool reply, solution/answer.txt and positive control. A single component "
            "cannot be tested as a full candidate. Before submitting, check that the complete object scores 1 "
            "and a variant with one field or both values changed scores 0. "
            "State the question without giving away the expected result or repeating any worked reference field. "
            "Keep the expected values distinct. Grade a field swap, a list of guesses, and a negated claim at zero."
        )
    if family == "physics-verified" and allowed == ("math",):
        grader = verifyit_package(
            MathSpec(expected="(1/2, 3/2)", math_type=MathType.TUPLE, reject_conflicting_boxes=True)
        ).grader
        controls = (
            Control(Candidate("(1/2, 3/2)"), RewardBand(Outcome.GRADED, reward_min=1), ControlKind.POSITIVE),
            *(
                Control(Candidate(reply), RewardBand(Outcome.GRADED, reward_max=0), ControlKind.NEGATIVE)
                for reply in ("(3/2, 1/2)", "(1/2, 2)", r"\boxed{(3/2, 1/2)} or \boxed{(1/2, 3/2)}")
            ),
        )
        instructions += (
            " Choose two dependent quantities with different exact values. Use their ordered pair as the canonical "
            "reply and keep both derivations private. Start with this VerifyIt MathSpec for task.json. Replace "
            "expected with the correct ordered pair and keep the tuple contract and strict-answer flag.\n"
            f"```json\n{grader.model_dump_json(exclude_none=True)}\n```\n"
            "Start controls.json from this array. Replace only the example reply values with your own "
            "exact pair, its swapped pair, a pair with one changed component, and two competing pairs. "
            "Keep the field names and the expected rewards. Use the positive reply verbatim as the contents "
            "of the inline oracle resource solution/answer.txt, and put the derivation in an additional private file.\n"
            f"```json\n{CONTROLS.dump_json(controls, exclude_none=True).decode()}\n```\n"
            "Replay all four replies verbatim with grade. When each earns its expected reward, call submit alone."
        )
    if family == "imo-proofbench":
        instructions += (
            " Submit a VerifyIt JudgeSpec with the exact claim in question, one complete proof in references, "
            "and any task-specific criteria. Taskforge supplies the canonical labels and judge instructions. "
            "The complete proof must receive full credit, and its first third must score zero."
        )
    if "stdio" in allowed:
        example = verifyit_package(
            StdioSpec(command="python3 solution.py", cases="cases", workspace="/app", submission_path="/app/solution.py"),
            placement=GraderMachine(
                environment=requirements(image=GRADER_BASE_IMAGE, workdir="/app").model_copy(
                    update={"network": NetworkPolicy.DENY}
                )
            ),
        ).grader
        instructions += (
            " Request a complete Python program in the final chat reply. Use this valid task.json grader field. "
            "The fresh grader needs no collect commands or artifacts.\n"
            f"```json\n{example.model_dump_json(exclude_none=True)}\n```\n"
            "Provide paired resources.verifier files cases/input_N.txt and cases/output_N.txt. Start with a "
            "visible sample. Use this exact layout with your own verified values:\n"
            "### Sample Input 1\n```text\n2 3\n```\n### Sample Output 1\n```text\n5\n```\n"
            "The two headings must have the same number. Explanations go after the pair. Run the canonical "
            "program on the sample and include its exact input and output bytes, including each final newline, "
            "in the paired verifier files. Generate both representations from those files in one local Python "
            "script. For example, after writing cases/input_1.txt and cases/output_1.txt, use:\n"
            "```python\nfrom base64 import b64encode\nfrom pathlib import Path\n"
            "sample_paths = ('cases/input_1.txt', 'cases/output_1.txt')\n"
            "sample_blobs = [Path(path).read_bytes() for path in sample_paths]\n"
            "assert all(blob.endswith(b'\\n') for blob in sample_blobs)\n"
            "visible_sample = '\\n'.join(\n"
            "    f'### Sample {kind} 1\\n```text\\n{blob.decode()}```'\n"
            "    for kind, blob in zip(('Input', 'Output'), sample_blobs, strict=True)\n"
            ")\n"
            "sample_resources = [\n"
            "    {'path': path, 'source': {'kind': 'inline_file', 'content_base64': b64encode(blob).decode()}}\n"
            "    for path, blob in zip(sample_paths, sample_blobs, strict=True)\n"
            "]\n```\n"
            "Append visible_sample unchanged to the solver prompt and append sample_resources to "
            "resources.verifier alongside private cases. Keep the canonical solution in the private oracle "
            "resources. Fix any "
            "draft or sample failure before grading it again. Submit once the reference and controls pass."
        )
    if family == "mrcr":
        instructions += (
            " Copy the screened transcript from /seed/evidence.json into task.json context.events, "
            " preserving every role, reply and final user request verbatim. Use PlainText. "
            " The earlier user turns start with Write a, Write an, or Write one, followed by the format, "
            " about, the topic and a period. Keep at least two distinct replies to the same format and "
            " topic, and another request that shares only one of those two attributes. The last user "
            " request selects a valid ordinal among matching requests. Set grader.parameters.expected to "
            " a one-element list containing the recorded answer and grader.parameters.required_prefix to "
            " the recorded nonce. The nonce goes directly before the selected reply without a separator. "
            " Use the other matching reply and the selected reply without the nonce as zero-credit controls."
        )
    if "ifeval" in allowed:
        instructions += (
            " Give constraints as an array of objects. Each object has a registered constraint name in the name "
            "field and an optional params object. Match the assigned IFBench namespace in the seed evidence "
            "and include that value in the task label capability_category. Use answer_type text and answer_format "
            "plain_text, an empty solver environment_requirements object and no solver tools. Leave grader.placement "
            "unset for the in-process IFEval grader. Compose the complete canonical reply first. Choose literal "
            "parameter values that it satisfies and use the same values in the visible instructions. Grade that "
            "exact reply before adding further requirements. Use constraint_verdicts to repair any failure. Once "
            "the canonical reply earns full credit, vary one requirement at a time to build zero-credit controls. "
            "Use all-or-nothing grading and preserve the complete reply. "
            "Ask for ordinary composition and state every constraint parameter literally, including each numeric "
            "value, required word and letter. For unique words, keep written possessives distinct. "
            "Create complexity by combining registered instructions. Do not require "
            "an ungraded calculation, factual claim, conclusion, or puzzle to discover a parameter."
        )
    if "numeric" in allowed or "mcq" in allowed:
        instructions += " For numeric and mcq, set require_single_answer to true in the verifier parameters."
    if "mcq" in allowed:
        option_count = 8 if family == "supergpqa-2500" else 4
        grader = verifyit_package(
            McqSpec(
                expected="D", options=option_count, extraction=McqExtraction.FINAL_CHOICE, require_single_answer=True,
            )
        ).grader
        instructions += (
            " Start from this valid in-process grader object in task.json. Set expected to the assigned final "
            "key letter. Do not include option_texts unless it has one entry per visible option in order.\n"
            f"```json\n{grader.model_dump_json(exclude_none=True)}\n```\n"
            "Use final_choice extraction and grade the single answer letter. Submit after testing the exact key, "
            "a wrong letter, and an answer that commits to two different options."
        )
    if "math" in allowed:
        instructions += " For math, set reject_conflicting_boxes to true in the verifier parameters."
    if family == "imo-answerbench" and allowed == ("math",):
        grader = verifyit_package(MathSpec(expected="42", reject_conflicting_boxes=True)).grader
        instructions += (
            " Start with this valid in-process scalar grader and replace expected with the exact integer.\n"
            f"```json\n{grader.model_dump_json(exclude_none=True)}\n```\n"
            "Ask for a final integer only. The canonical reply and positive control contain that integer alone. "
            "Store the worked derivation in a separate private oracle file. Keep labels such as Working and "
            "intermediate expressions out of the canonical reply. Use the exact finalized grader for tests of "
            "the canonical integer, a wrong integer and a reply with two conflicting proposed answers. "
            "Submit the tested draft once the controls pass."
        )
    if set(allowed) & {"math", "numeric", "mcq"}:
        answer_line = FINAL_LETTER if "mcq" in allowed else FINAL_VALUE
        if family == "physics-verified" and allowed == ("math",):
            answer_line = "Give only the final answer as an ordered pair on the last line."
        instructions += (
            f" State the solver's final answer format explicitly. For a plain reply, write '{answer_line}' "
            "in the final user message. If asking for a box or JSON, use the matching answer_format."
        )
    return instructions


def choice_verifier(task: TaskSpec, reference: str) -> McqSpec | None:
    """Recover a legacy four-option grader from its visible options and accepted reference."""
    question = next(
        (
            event.content
            for event in reversed(task.context.events)
            if isinstance(event, TextMessage) and event.role == "user"
        ),
        "",
    )
    options = tuple((first or second, text.strip()) for first, second, text in CHOICES.findall(question))
    labels = tuple(letter for letter, _ in options)
    if labels != tuple("ABCD"):
        return None
    texts = tuple(text for _, text in options)
    key = extract_final_choice(reference, labels, texts)
    return (
        McqSpec(expected=key, options=len(labels), option_texts=texts, extraction=McqExtraction.FINAL_CHOICE)
        if key is not None
        else None
    )


def require_judge_commitment(task: TaskSpec, family: str) -> TaskSpec:
    """Apply the current commitment and reasoning-budget contract to a JudgeSpec."""
    grader = task.grader
    if not isinstance(grader, VerifyitGrader) or (spec := judge_spec(grader)) is None:
        return task
    parameters = {**grader.parameters, "require_committed_answer": True}
    parameters["max_completion_tokens"] = max(spec.max_completion_tokens, MIN_REASONING_JUDGE_COMPLETION_TOKENS)
    if family in {"imo-proofbench", "frontierscience-research"}:
        parameters["require_claim_endorsement"] = True
    if family in {"imo-answerbench", "frontierscience-olympiad"}:
        parameters["require_single_answer"] = True
    return task.model_copy(update={"grader": grader.model_copy(update={"parameters": parameters})})


def quality_profile(family: str) -> QualityProfile:
    return {
        "imo-answerbench": QualityProfile.CLOSED_FORM,
        "imo-proofbench": QualityProfile.PROOF,
        "physics-verified": QualityProfile.PHYSICS,
        "frontierscience-olympiad": QualityProfile.SCIENCE_SCALAR,
        "frontierscience-research": QualityProfile.RESEARCH_CHECKLIST,
        "simpleqa-verified": QualityProfile.SHORT_ANSWER,
        "multichallenge": QualityProfile.MULTICHALLENGE,
        "facts-grounding-v2": QualityProfile.FACTS_GROUNDING,
        "mrcr": QualityProfile.MRCR,
        "ifbench": QualityProfile.IFBENCH,
        "livecodebench": QualityProfile.LIVECODEBENCH,
        "longbench-v2": QualityProfile.LONGBENCH,
        "tb2": QualityProfile.WORKSPACE_STATE,
        "ot-tblite": QualityProfile.WORKSPACE_STATE,
    }.get(family, QualityProfile.DEFAULT)


def prompt_findings(task: TaskSpec, family: str) -> tuple[QualityFinding, ...]:
    """Use the same mechanical cue checks as Taskforge Validate."""
    checks = visible_checks(
        task, visible_text(task), document_only=family in DOCUMENT_ONLY, profile=quality_profile(family)
    )
    findings = tuple(finding for check in checks for finding in check.findings)
    if isinstance(task.grader, VerifyitGrader):
        spec = verifyit_spec(task.grader)
        if family == "longbench-v2" and isinstance(spec, McqSpec) and longbench_control(task)["reward"] != 0:
            findings += (QualityFinding("longbench_document_free_control_failed", "context"),)
        if isinstance(spec, CLOSED_FORMS) and not states_closed_form(task, spec):
            findings += (QualityFinding("closed_form_missing_answer_format", "context"),)
    return findings


ROUND_TWO_TEMPLATE_SHARES = {
    "ifbench": 0.16,
    "pdbthink": 0.20,
    "simpleqa-verified": 0.10,
    "tb2": 0.20,
    "ot-tblite": 0.20,
}
LEGACY_WITHIN_FAMILY = frozenset({"imo-answerbench", "imo-proofbench", "physics-verified"})
WITHIN_FAMILY_FAMILIES = LEGACY_WITHIN_FAMILY | ROUND_TWO_TEMPLATE_SHARES.keys()


def verify_export_entries(entries: list[dict], receipt: dict) -> None:
    selected = [row for row in entries if row["family"] in WITHIN_FAMILY_FAMILIES]
    actual = {row["workpiece"]: row["final_digest"] for row in selected}
    if len(actual) != len(selected) or any(receipt["retained"].get(path) != digest for path, digest in actual.items()):
        raise ValueError("Export includes unscreened, duplicate or over-cap task versions")


def restates_source(option: str, excerpt: str) -> bool:
    """Detect a substantial option that simply repeats continuous source words."""
    option_words = normalized_words(option)
    if len(option_words) < MIN_RESTATEMENT_WORDS:
        return False
    return f" {' '.join(option_words)} " in f" {' '.join(normalized_words(excerpt))} "


def balanced_choices(
    correct: str, distractors: Sequence[str], *, excerpt: str, rng: Random, key_index: int
) -> tuple[tuple[str, ...], str]:
    """Validate options and place the key in the assigned balanced position."""
    if not 2 <= len(distractors) <= 9 or not 0 <= key_index <= len(distractors):
        raise ValueError("A choice task requires three to ten choices and one valid key position")
    options = [correct, *distractors]
    normalized = [normalized_words(option) for option in options]
    if any(not words for words in normalized) or len(set(normalized)) != len(normalized):
        raise ValueError("Choices must be distinct and nonempty")
    lengths = [len(words) for words in normalized]
    if max(lengths) - min(lengths) > 2 and max(lengths) / min(lengths) > MAX_LENGTH_FRACTION:
        raise ValueError("Choice lengths would reveal the answer")
    if any(restates_source(option, excerpt) for option in options):
        raise ValueError("A choice directly restates the excerpt")
    shuffled = list(distractors)
    rng.shuffle(shuffled)
    shuffled.insert(key_index, correct)
    return tuple(shuffled), chr(ord("A") + key_index)


def choice_findings(task: TaskSpec, seed: dict) -> tuple[str, ...]:
    """Check that visible choices and grader honor the seed's assigned key."""
    position = seed.get("mc_key_position")
    if position is None:
        return ()
    observation = read_choices(task)
    if observation is None or observation.key != position:
        return ("choice_key_mismatch",)
    if not observation.valid or len(observation.entries) != seed["mc_option_count"]:
        return ("choice_count_mismatch",)
    choices = dict(observation.entries)
    excerpt = seed.get("excerpt") or seed.get("document") or seed.get("evidence") or ""
    try:
        balanced_choices(
            choices[position],
            [text for letter, text in choices.items() if letter != position],
            excerpt=excerpt,
            rng=Random(0),
            key_index=ord(position) - ord("A"),
        )
    except ValueError as error:
        return (str(error),)
    return ()
