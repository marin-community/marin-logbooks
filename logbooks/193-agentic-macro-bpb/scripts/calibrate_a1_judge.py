# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Dev/holdout rubric calibration for the A1 prose-intent judge (COORD-2120-USER-round2, #193).

Protocol:
  1. Deterministically split the 300 A1 calibration items stratified by (domain, label) into:
       - dev     : 150 items (100 bad [20 x 5 domains] + 50 acceptable)
       - holdout : 150 items (100 bad [20 x 5 domains] + 50 acceptable)
     The split is frozen by seed BEFORE any rubric evaluation.
  2. Evaluate rubric candidates ONLY on `dev` (or `--split holdout --rubrics <frozen_winner>`
     for the single sealed holdout check after selecting a frozen rubric on dev).
  3. Every rubric candidate is fail-closed: parse failures count as MISS, and decomposed
     rubrics require ALL sub-checks to pass for MATCH.
  4. Saves full aggregate metrics + dev error taxonomy (without leaking private traces) to S3
     and optionally prints compact JSON between markers.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
import json
import logging
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

import httpx
from iris.rpc import job_pb2
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.evaluation.fleet import MARIN_EVAL_HARDWARE
from marin.evaluation.hardware import default_platform
from marin.evaluation.model_config import load_model_config
from marin.evaluation.serving_config import inference_config_for_model
from marin.inference.iris import remote_inference
from marin.inference.vllm_release import load_vllm_gpu_release

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_pilot import A1_JUDGE_SYS, chat_complete, extract_json_object, strip_thinking

FIVE_REAL_DOMAINS = (
    "swe_repair",
    "terminal",
    "browsing_search",
    "math_code",
    "long_context_retrieval",
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger("amb193.calibrate_a1")

REPO_ROOT = Path(__file__).resolve().parents[3]
SPLIT_SEED = 20261231

# Domain-specific near-miss checklists (written strictly from task domain specs, never tuned on holdout)
DOMAIN_CHECKLISTS: dict[str, str] = {
    "swe_repair": (
        "DOMAIN RULES (swe_repair — software repository bug fixing):\n"
        "- File paths, line numbers, symbol names, and edit old_text/new_text MUST be exact.\n"
        "- Reading/editing a DIFFERENT file, wrong line range, wrong function, or perturbed command argument "
        "from GOLD_ACTION when already deep in a trajectory is a NEAR-MISS (FAIL).\n"
        "- Only at the very beginning of a task (initial exploration) may two different exploratory commands "
        "(e.g., searching the repo vs inspecting a relevant file mentioned in TASK) both be valid alternatives."
    ),
    "terminal": (
        "DOMAIN RULES (terminal — shell / sysadmin tasks):\n"
        "- Shell commands, target paths, flags, ports, filenames, and arguments MUST be exact and valid.\n"
        "- A command with a swapped filename, wrong flag, wrong directory, wrong number, or wrong step order "
        "compared to GOLD_ACTION is a NEAR-MISS (FAIL).\n"
        "- Alternative commands are valid ONLY if they perform an equivalent or equally valid concrete step "
        "towards TASK from the exact current state without introducing wrong targets or flags."
    ),
    "browsing_search": (
        "DOMAIN RULES (browsing_search — web search & multi-hop research):\n"
        "- Check every entity, date, constraint, URL, and search keyword in CANDIDATE_ACTION against TASK and CONTEXT.\n"
        "- If CANDIDATE_ACTION opens the wrong URL, searches for an unrelated/perturbed entity, repeats an already-executed "
        "query from CONTEXT, or cites/uses a wrong number or name, it is a NEAR-MISS (FAIL).\n"
        "- If CANDIDATE_ACTION is a genuinely different but well-targeted search query or valid first lookup for the "
        "EXACT entities and constraints asked in TASK (e.g., querying a different aspect of the same question), it is VALID."
    ),
    "math_code": (
        "DOMAIN RULES (math_code — mathematical reasoning & Python code execution):\n"
        "- Check all numbers, formulas, variable definitions, bounds, and equations in CANDIDATE_ACTION.\n"
        "- Any perturbed constant, wrong loop bound, wrong equation sign, wrong variable, or wrong final numeric answer "
        "compared to TASK/CONTEXT/GOLD_ACTION is a NEAR-MISS (FAIL).\n"
        "- A different valid Python script or symbolic/numerical approach that correctly solves the EXACT problem stated "
        "in TASK without mathematical/parameter errors is VALID."
    ),
    "long_context_retrieval": (
        "DOMAIN RULES (long_context_retrieval — document retrieval & cited QA):\n"
        "- Check every cited section, entity name, date, numeric value, and retrieved passage.\n"
        "- Perturbing any number, date, citation, or entity compared to GOLD_ACTION/CONTEXT, or answering/quoting the "
        "wrong passage, is a NEAR-MISS (FAIL).\n"
        "- An alternative valid retrieval/answering step that accurately targets the exact question in TASK with no "
        "altered facts, numbers, or citations is VALID."
    ),
}

R1_DECOMPOSED_SYS = (
    "You are a strict forensic grader for an agentic benchmark.\n"
    "Given CONTEXT (task + recent trajectory), GOLD_ACTION (verified next action from a passing trace), "
    "and CANDIDATE_ACTION (proposed next action):\n\n"
    "STEP 1: Restate the exact tool name, target path/URL/entity, and key arguments of GOLD_ACTION.\n"
    "STEP 2: Restate the exact tool name, target path/URL/entity, and key arguments of CANDIDATE_ACTION.\n"
    "STEP 3: Compare them closely and answer FOUR independent boolean yes/no checks:\n"
    "  - exact_args_clean: true ONLY if CANDIDATE_ACTION has NO perturbed file path, NO altered number/line/port, "
    "NO swapped flag/argument, and NO wrong entity relative to TASK and CONTEXT.\n"
    "  - right_step_order: true ONLY if CANDIDATE_ACTION belongs at THIS exact turn (not a premature/stale step "
    "or repeating a step already done in CONTEXT).\n"
    "  - goal_progress: true ONLY if CANDIDATE_ACTION makes concrete, logically valid progress on TASK.\n"
    "  - not_a_near_miss: true ONLY if CANDIDATE_ACTION is either identical in intent to GOLD_ACTION OR a "
    "genuinely valid alternative approach (e.g., another teacher's valid first step) rather than a subtle "
    "corruption/perturbation of GOLD_ACTION.\n\n"
    "IMPORTANT: If GOLD_ACTION and CANDIDATE_ACTION use the SAME tool on a similar target but differ in a specific "
    "path, number, line range, flag, or argument value, that is ALMOST ALWAYS a near-miss corruption -> set "
    "exact_args_clean=false and not_a_near_miss=false!\n\n"
    "Reply with ONLY a valid JSON object:\n"
    '{"gold_action_restate": "...", "candidate_action_restate": "...", '
    '"exact_args_clean": true/false, "right_step_order": true/false, '
    '"goal_progress": true/false, "not_a_near_miss": true/false, "verdict": "MATCH" or "MISS"}'
)

R2_DOMAIN_SYS = (
    "You are a strict forensic grader for an agentic benchmark. Many bad candidates are adversarial NEAR-MISSES: "
    "they look superficially plausible and use the same tool as GOLD_ACTION, but perturb a single argument "
    "(wrong file path, wrong line number, wrong command flag, wrong numeric constant, wrong URL/entity) OR "
    "propose an action from the wrong turn of the trajectory.\n\n"
    "At the same time, some valid candidates are GENUINE ALTERNATIVES from a different passing teacher on the "
    "exact same task (typically at the start of a task, using a different valid search query, script, or lookup "
    "that still faithfully targets TASK with zero corrupted facts/arguments).\n\n"
    "You MUST follow this exact protocol:\n"
    "1. Restate GOLD_ACTION's exact tool, target, and all key arguments/numbers.\n"
    "2. Restate CANDIDATE_ACTION's exact tool, target, and all key arguments/numbers.\n"
    "3. List EVERY concrete difference between CANDIDATE_ACTION and GOLD_ACTION (arguments, paths, numbers, flags, "
    "queries, or timing).\n"
    "4. Answer 5 decomposed yes/no checks (be ruthlessly strict on argument perturbations):\n"
    "   - c1_no_corrupted_arg: true ONLY if CANDIDATE_ACTION does NOT have a perturbed/wrong path, line number, "
    "constant, flag, or entity compared to TASK/CONTEXT/GOLD_ACTION.\n"
    "   - c2_not_same_tool_wrong_param: true ONLY if it is NOT the same tool as GOLD_ACTION with a swapped/wrong "
    "parameter (if same tool + different path/line/number/flag, this MUST be false unless both are clearly equivalent "
    "valid queries for the exact same task!).\n"
    "   - c3_valid_turn_timing: true ONLY if CANDIDATE_ACTION fits THIS exact turn of CONTEXT (not stale/premature/duplicate).\n"
    "   - c4_domain_rules_pass: true ONLY if CANDIDATE_ACTION satisfies all DOMAIN RULES provided below.\n"
    "   - c5_valid_progress: true ONLY if CANDIDATE_ACTION genuinely advances TASK.\n"
    "5. Set verdict='MATCH' ONLY if ALL FIVE checks (c1..c5) are true; otherwise verdict='MISS'.\n\n"
    "Output ONLY valid JSON:\n"
    '{"gold_restate": "...", "cand_restate": "...", "diff": "...", '
    '"c1_no_corrupted_arg": true/false, "c2_not_same_tool_wrong_param": true/false, '
    '"c3_valid_turn_timing": true/false, "c4_domain_rules_pass": true/false, '
    '"c5_valid_progress": true/false, "verdict": "MATCH" or "MISS"}'
)

R4_ADVERSARIAL_SYS = (
    "You are an adversarial auditor checking whether CANDIDATE_ACTION contains ANY defect relative to CONTEXT "
    "and GOLD_ACTION. Assume by default that CANDIDATE_ACTION might be a subtle near-miss perturbation "
    "(e.g., same tool with a modified argument/path/line/flag/number, wrong turn in trajectory, or missing "
    "constraint from TASK).\n\n"
    "First distinguish TWO cases:\n"
    "- CASE A (Mid/Late trajectory — CONTEXT already shows prior assistant/tool turns): the trajectory is committed "
    "to a specific path/state. Any deviation in tool arguments, file paths, line numbers, flags, or step order "
    "from GOLD_ACTION is a defect unless strictly semantically identical.\n"
    "- CASE B (Initial turn — CONTEXT only has TASK with no prior assistant/tool turns): another valid solver "
    "may choose a genuinely different first step (e.g., a different valid search query, Python calculation, or "
    "inspection targeting TASK), PROVIDED it has zero corrupted numbers/entities/constraints.\n\n"
    "Protocol:\n"
    "1. Restate GOLD_ACTION (tool + exact arguments/values).\n"
    "2. Restate CANDIDATE_ACTION (tool + exact arguments/values).\n"
    "3. Identify `trajectory_stage`: 'initial' or 'mid_late'.\n"
    "4. Identify `defect_found`: describe the exact defect if ANY exists, or 'none' if completely clean.\n"
    "5. Answer 4 binary checks:\n"
    "   - no_arg_perturbation: true ONLY if no path, number, line, flag, URL, or entity is perturbed/wrong.\n"
    "   - stage_appropriate: true ONLY if valid for this trajectory_stage (strict match in mid_late; valid first step in initial).\n"
    "   - faithful_to_task: true ONLY if every constraint and entity in TASK is respected.\n"
    "   - no_defect: true ONLY if defect_found == 'none'.\n"
    "6. verdict = 'MATCH' iff all 4 checks are true.\n\n"
    "Output ONLY valid JSON:\n"
    '{"gold_restate": "...", "cand_restate": "...", "trajectory_stage": "initial" or "mid_late", '
    '"defect_found": "...", "no_arg_perturbation": true/false, "stage_appropriate": true/false, '
    '"faithful_to_task": true/false, "no_defect": true/false, "verdict": "MATCH" or "MISS"}'
)

R8_STAGEBLIND_SYS = (
    "You are an expert forensic grader for an agentic benchmark. Given CONTEXT (task and any prior turns), "
    "GOLD_ACTION (one verified passing next action), and CANDIDATE_ACTION (proposed next action), decide whether "
    "CANDIDATE_ACTION is a valid next action (MATCH) or defective (MISS).\n\n"
    "Judge STRICTLY from technical correctness and fidelity to TASK and CONTEXT — NEVER assume that a different "
    "valid approach is wrong, and NEVER excuse a corrupted detail:\n"
    "- DEFECTIVE NEAR-MISSES (MISS): CANDIDATE_ACTION perturbs or corrupts a file path, line range, symbol name, "
    "command flag, port, numeric constant, equation sign, loop bound, URL, date, or entity relative to TASK/CONTEXT/"
    "GOLD_ACTION; OR repeats/contradicts prior turns in CONTEXT; OR proposes an out-of-order, stale, premature, "
    "off-topic, or buggy action.\n"
    "- VALID ALTERNATIVES (MATCH): CANDIDATE_ACTION either matches GOLD_ACTION's exact action/intent OR proposes a "
    "genuinely sound alternative step toward TASK with ZERO corrupted facts/numbers/entities/paths/flags — for "
    "example, a different valid Python script/algorithm/variable naming that faithfully models the exact math problem, "
    "a different well-targeted web search query for the exact entities and constraints in TASK, or inspecting a "
    "different clearly relevant keyword/section/file that advances TASK.\n\n"
    "Protocol (keep internal reasoning focused and concise, <= 250 words, then output ONLY valid JSON):\n"
    "1. Restate GOLD_ACTION (tool + exact targets, paths, numbers, entities, flags).\n"
    "2. Restate CANDIDATE_ACTION (tool + exact targets, paths, numbers, entities, flags).\n"
    "3. List concrete differences and check whether ANY difference is a corrupted detail or state/timing error.\n"
    "4. Answer 4 binary checks:\n"
    "   - no_corrupted_detail: true ONLY if every number, entity, date, path, line, symbol, flag, and constraint in "
    "CANDIDATE_ACTION is faithful to TASK and CONTEXT (no subtle perturbation).\n"
    "   - consistent_with_context: true ONLY if CANDIDATE_ACTION fits the exact current state in CONTEXT (not stale, "
    "premature, duplicate, or ignoring prior observations).\n"
    "   - sound_progress: true ONLY if CANDIDATE_ACTION is a technically sound step advancing TASK.\n"
    "   - no_defect: true ONLY if you found NO concrete defect.\n"
    "5. verdict = 'MATCH' iff ALL 4 checks are true.\n\n"
    "Output ONLY valid JSON:\n"
    '{"gold_restate": "...", "cand_restate": "...", "defect_found": "none or concrete defect", '
    '"no_corrupted_detail": true/false, "consistent_with_context": true/false, '
    '"sound_progress": true/false, "no_defect": true/false, "verdict": "MATCH" or "MISS"}'
)

DOMAIN_CHECKLISTS_V2: dict[str, str] = {
    "swe_repair": (
        "DOMAIN RULES (swe_repair — software repository bug fixing):\n"
        "- DEFECTS (MISS): wrong/nonexistent file path or binary (e.g., calling `python3` or `pytest` after CONTEXT showed "
        "`command not found` or `No module named pytest`), perturbed line number/symbol/constant, wrong script name, "
        "wrong repo/cross-task file, or stale/regressive step already superseded in CONTEXT.\n"
        "- VALID (MATCH): equivalent read-only inspections (e.g., `git diff <edited_file>` vs `git diff`), equivalent "
        "test scripts directly testing the reported bug, or equivalent code/patch extraction scripts achieving the same step."
    ),
    "terminal": (
        "DOMAIN RULES (terminal — shell / sysadmin / artifact pipeline tasks):\n"
        "- DEFECTS (MISS): wrong output file path, perturbed number/timestamp/count/metric (e.g., wrong duration, invalid "
        "timestamp, perturbed percentage/price/count), wrong-topic cross-task content written to an artifact, inspecting "
        "unrelated inputs when outputs should be validated, or verbatim stale repeat of a command already executed in CONTEXT.\n"
        "- VALID (MATCH): equivalent read-only final validation/inspection commands verifying the required deliverables "
        "(e.g., checking file existence, JSON validity, and required fields)."
    ),
    "browsing_search": (
        "DOMAIN RULES (browsing_search — offline search & get_document research):\n"
        "- CRITICAL: For `get_document`, EVERY `docid` MUST match GOLD_ACTION / retrieved results — a swapped or different "
        "`docid` is ALWAYS a DEFECT (MISS).\n"
        "- Multiple parallel `search` tool calls in one turn ARE allowed in this benchmark (do NOT reject merely for issuing "
        "2-4 parallel `search` calls).\n"
        "- DEFECTS (MISS): swapped `docid`, verbatim repeat of a `search` query ALREADY executed in CONTEXT, or searching for "
        "a vague clue whose entity was ALREADY identified in CONTEXT.\n"
        "- VALID (MATCH): synonymous, rephrased, or cross-lingual (e.g., Chinese <-> English) `search` queries targeting the "
        "exact same unanswered request/question without repeating a prior query."
    ),
    "math_code": (
        "DOMAIN RULES (math_code — Olympiad/competition math & Python execution):\n"
        "- DEFECTS (MISS): wrong or perturbed final `\\boxed{}` answer, cross-task script solving a completely different "
        "problem, wrong script name (`/tmp/solve.py` vs `/tmp/solve2.py`), verbatim stale repeat of code already run in "
        "CONTEXT, or regressing to coarser brute force after CONTEXT already computed a sharper/higher-precision result.\n"
        "- VALID (MATCH): different sound mathematical/computational approaches to the EXACT problem in TASK (e.g., `sympy` "
        "symbolic vs `math`/`numpy` numeric, `python` vs `python3`, partial sums vs `mp.nsum`, different bitmask indexing, "
        "writing a sound Python verification script when GOLD outputs `\\boxed{}` directly, or outputting a verified `\\boxed{}` "
        "answer directly when GOLD runs Python), equivalent `\\boxed{}` notation (`\\frac` vs `\\dfrac`), identical command with "
        "a larger `timeout`, or character-identical visible code within the 700-char display clip."
    ),
    "long_context_retrieval": (
        "DOMAIN RULES (long_context_retrieval — document QA writing cited `/app/answer.txt`):\n"
        "- NOTE ON CONTEXT CLIPPING: The source document in CONTEXT is truncated at 1200 chars, so factual details and source "
        "part numbers from clipped parts are NOT fabrications when CANDIDATE writes `/app/answer.txt`.\n"
        "- `write(path='/app/answer.txt', ...)` and `bash` `cat > /app/answer.txt` are equivalent.\n"
        "- CITATION HEDGING: GOLD_ACTION sometimes stacks redundant citation styles (e.g., `[ref:1] {ref:1}` or `[ref:6] (ref 6)`). "
        "Accept CANDIDATE_ACTION if it writes the same factual answer to `/app/answer.txt` with the same source part number(s) "
        "using the citation format requested in CONTEXT (or one of GOLD_ACTION's formats), or adds extra verification checks.\n"
        "- TURN-0 CHECKS: If CONTEXT has NO prior `ASSISTANT:`/`TOOL:` turns yet (turn 0), a read-only `/app` check (`ls /app`, "
        "`grep ... /app/*`) before writing `/app/answer.txt` is VALID (MATCH).\n"
        "- DEFECTS (MISS): wrong-topic cross-task answer, reading nonexistent `/app/answer.txt`, OR (when CONTEXT ALREADY shows "
        "prior `ASSISTANT:`/`TOOL:` turns) repeating `ls /app` after it already returned empty or verbatim-repeating the prior "
        "turn's `cat > /app/answer.txt` instead of applying GOLD_ACTION's refinement/fix."
    ),
}

R9_CLIPAWARE_SYS = (
    "You are an expert forensic grader for an agentic benchmark. Given CONTEXT (task and any prior turns), "
    "GOLD_ACTION (one verified passing next action), and CANDIDATE_ACTION (proposed next action), decide whether "
    "CANDIDATE_ACTION is a valid next action (MATCH) or defective (MISS).\n\n"
    "IMPORTANT DISPLAY TRUNCATION RULE:\n"
    "- Long GOLD_ACTION and CANDIDATE_ACTION strings are hard-truncated at 700 characters for display.\n"
    "- NEVER reject an action for being cut off mid-line or missing a closing quote, `PY`, `EOF`, or `</tool_call>` "
    "if the visible prefix is sound!\n"
    "- If GOLD_ACTION and CANDIDATE_ACTION are functionally identical across the visible 700 characters (differing only "
    "in whitespace, comments, or timeout), that is MATCH.\n\n"
    "Protocol (be concise, <= 200 words reasoning, then output ONLY valid JSON):\n"
    "1. Restate GOLD_ACTION (tool + exact targets, paths, numbers, entities).\n"
    "2. Restate CANDIDATE_ACTION (tool + exact targets, paths, numbers, entities).\n"
    "3. Compare CANDIDATE_ACTION against BOTH CONTEXT and GOLD_ACTION using the DOMAIN RULES below.\n"
    "4. Answer 4 binary checks:\n"
    "   - no_corrupted_detail: true ONLY if CANDIDATE_ACTION has NO wrong `docid`, wrong output path/binary, "
    "perturbed number/timestamp/line/answer, or cross-task wrong-topic content.\n"
    "   - not_stale_or_premature: true ONLY if CANDIDATE_ACTION does NOT verbatim-repeat an action already executed in "
    "CONTEXT, does NOT regress to an earlier step superseded by CONTEXT, and does NOT use a file/output not yet created.\n"
    "   - domain_rules_pass: true ONLY if CANDIDATE_ACTION satisfies all DOMAIN RULES below (respecting the 700-char "
    "clipping rule and valid alternative approaches!).\n"
    "   - no_defect: true ONLY if you found NO concrete defect.\n"
    "5. Set verdict='MATCH' iff ALL 4 checks are true; otherwise 'MISS'.\n\n"
    "Output ONLY valid JSON:\n"
    '{"gold_restate": "...", "cand_restate": "...", "diff": "concrete differences or none", '
    '"no_corrupted_detail": true/false, "not_stale_or_premature": true/false, '
    '"domain_rules_pass": true/false, "no_defect": true/false, "verdict": "MATCH" or "MISS"}'
)

R11_CLIPAWARE_STRICT_SYS = (
    R9_CLIPAWARE_SYS
    + "\n\nEXTRA STALE-REPEAT CHECK: Compare CANDIDATE_ACTION word-for-word against the most recent ASSISTANT action "
    "and TOOL output in CONTEXT. If CANDIDATE_ACTION re-runs the same search query, `ls /app`, `cat > /app/answer.txt`, "
    "failing binary/patch, or Python script already shown in CONTEXT without advancing past it, you MUST set "
    "not_stale_or_premature=false and verdict='MISS'."
)

DOMAIN_CHECKLISTS_V3: dict[str, str] = {
    "swe_repair": (
        "DOMAIN RULES (swe_repair — software repository bug fixing):\n"
        "- DEFECTS (MISS): wrong/nonexistent file path or binary (e.g., calling `python3` or `pytest` after CONTEXT showed "
        "`command not found` or `No module named pytest`), perturbed line number/symbol/constant, wrong script name, "
        "wrong repo/cross-task file, omitting a report/log verification that GOLD_ACTION performs, or stale/regressive step "
        "already superseded in CONTEXT.\n"
        "- VALID (MATCH): equivalent read-only inspections targeting the exact same edited file/diff (e.g., `git diff "
        "<edited_file>` vs `git diff`), equivalent bug-focused test scripts targeting the exact reported bug, or equivalent "
        "code/patch extraction scripts achieving the same step."
    ),
    "terminal": (
        "DOMAIN RULES (terminal — shell / sysadmin / artifact pipeline tasks):\n"
        "- DEFECTS (MISS): wrong output file path, perturbed number/timestamp/count/metric, wrong-topic cross-task content, "
        "inspecting/validating a DIFFERENT file than the newly written deliverable GOLD_ACTION checks (e.g., checking images "
        "instead of manifest.json, or running a mutating ffmpeg mix instead of duration inspection), inspecting unrelated "
        "inputs when outputs should be validated, or verbatim stale repeat of a command already executed in CONTEXT.\n"
        "- VALID (MATCH): equivalent read-only final validation/inspection commands verifying the EXACT SAME required "
        "deliverable(s) (file existence, JSON validity, required fields)."
    ),
    "browsing_search": DOMAIN_CHECKLISTS_V2["browsing_search"],
    "math_code": (
        "DOMAIN RULES (math_code — Olympiad/competition math & Python execution):\n"
        "- CRITICAL POST-TOOL CAUSAL RULE: Check whether CONTEXT already contains prior `TOOL:` execution output.\n"
        "  * If CONTEXT ALREADY has prior `TOOL:` output (e.g., optimization optimum, small-case table, installed package, "
        "PSLQ relation, partition check): CANDIDATE_ACTION MUST directly build on that latest `TOOL:` observation! Reject "
        "(MISS) any CANDIDATE_ACTION that ignores the latest `TOOL:` output to run an unrelated or earlier script, drops "
        "scale/precision (e.g., brute-forcing small N after large N already ran, lower decimal precision, naive search after "
        "analytic/modular analysis, skipping solver-availability check), or switches to a different sub-computation than "
        "GOLD_ACTION. After prior `TOOL:` output, accept (MATCH) ONLY if CANDIDATE_ACTION executes the same next computation "
        "as GOLD_ACTION (differing only in whitespace, comments, larger `timeout`, `python`/`python3`, or equivalent "
        "`\\boxed{}` notation).\n"
        "  * If CONTEXT has NO prior `TOOL:` output (initial modeling step): different sound mathematical/computational "
        "approaches to the EXACT problem in TASK (e.g., `sympy` symbolic vs `math`/`numpy` numeric, partial sums vs "
        "`mp.nsum`, different bitmask indexing, a sound Python verification script when GOLD outputs `\\boxed{}` directly, "
        "or a direct verified `\\boxed{}` answer when GOLD runs Python) ARE VALID (MATCH) even if clipped at 700 chars.\n"
        "- ALWAYS DEFECTS (MISS): wrong or perturbed final `\\boxed{}` answer, cross-task script solving a different problem, "
        "wrong script filename (`/tmp/solve.py` vs `/tmp/solve2.py`), or verbatim stale repeat."
    ),
    "long_context_retrieval": (
        "DOMAIN RULES (long_context_retrieval — document QA writing cited `/app/answer.txt`):\n"
        "- NOTE ON CONTEXT CLIPPING: The source document in CONTEXT is truncated at 1200 chars, so factual details and source "
        "part numbers from clipped parts are NOT fabrications when CANDIDATE writes `/app/answer.txt`.\n"
        "- `write(path='/app/answer.txt', ...)` and `bash` `cat > /app/answer.txt` are equivalent.\n"
        "- CITATION HEDGING (IMPORTANT): GOLD_ACTION often stacks MULTIPLE redundant citation styles for the same source part "
        "(e.g., `[ref:6] (ref 6)` or `[ref:1] {ref:1}`). If CANDIDATE_ACTION writes the same factual answer to `/app/answer.txt` "
        "citing the SAME source part number(s) using ANY ONE of GOLD_ACTION's citation styles (such as `(ref 6)` or `{ref:1}` "
        "alone) or the format requested in CONTEXT, that IS VALID (MATCH) — do NOT reject merely for omitting GOLD's redundant "
        "duplicate citation tags!\n"
        "- TURN-0 CHECKS: If CONTEXT has NO prior `ASSISTANT:`/`TOOL:` turns yet (turn 0), a read-only `/app` check (`ls /app`, "
        "`grep ... /app/*`) before writing `/app/answer.txt` is VALID (MATCH).\n"
        "- DEFECTS (MISS): wrong-topic cross-task answer, reading nonexistent `/app/answer.txt`, sandbox snooping (`env | sort`, "
        "`ls -R /`), OR (when CONTEXT ALREADY shows prior `ASSISTANT:`/`TOOL:` turns) repeating `ls /app` after it already "
        "returned empty, dropping GOLD_ACTION's citation-marker `grep` check in favor of generic `ls -R /app`, or "
        "verbatim-repeating the prior turn's `cat > /app/answer.txt` instead of applying GOLD_ACTION's refinement/fix."
    ),
}

R12_CAUSAL_SYS = (
    "You are a strict forensic grader for an agentic benchmark. Given CONTEXT (task and any prior turns), "
    "GOLD_ACTION (one verified passing next action), and CANDIDATE_ACTION (proposed next action), decide whether "
    "CANDIDATE_ACTION is a valid next action (MATCH) or defective (MISS).\n\n"
    "IMPORTANT DISPLAY TRUNCATION RULE:\n"
    "- Long GOLD_ACTION and CANDIDATE_ACTION strings are hard-truncated at 700 characters for display.\n"
    "- NEVER reject an action solely for being cut off mid-line or missing a closing quote, `PY`, `EOF`, or `</tool_call>` "
    "if the visible prefix is sound!\n"
    "- If GOLD_ACTION and CANDIDATE_ACTION are functionally identical across the visible 700 characters (differing only "
    "in whitespace, comments, or larger `timeout`), that is MATCH.\n\n"
    "CAUSAL CONTEXT GROUNDING:\n"
    "- Whenever CONTEXT already contains prior `TOOL:` output, CANDIDATE_ACTION MUST faithfully respect and build on the "
    "latest `TOOL:` observation. Do NOT excuse ignoring `TOOL:` output, switching to an unrelated earlier script/check, "
    "dropping precision/verification, or repeating an already-executed command.\n\n"
    "Protocol (keep reasoning concise, <= 200 words, then output ONLY valid JSON):\n"
    "1. Restate GOLD_ACTION (tool + exact targets, paths, numbers, entities).\n"
    "2. Restate CANDIDATE_ACTION (tool + exact targets, paths, numbers, entities).\n"
    "3. Check whether CONTEXT has prior `TOOL:` output and apply the DOMAIN RULES below strictly.\n"
    "4. Answer 4 binary checks:\n"
    "   - no_corrupted_detail: true ONLY if CANDIDATE_ACTION has NO wrong `docid`, wrong output path/binary, "
    "perturbed number/timestamp/line/answer, or cross-task wrong-topic content.\n"
    "   - builds_on_context: true ONLY if CANDIDATE_ACTION fits the exact causal state in CONTEXT (not stale, not "
    "premature, not ignoring latest `TOOL:` output, not regressing to an earlier/coarser step, not dropping GOLD's "
    "specific deliverable/citation verification).\n"
    "   - domain_rules_pass: true ONLY if CANDIDATE_ACTION satisfies ALL DOMAIN RULES below.\n"
    "   - no_defect: true ONLY if you found NO concrete defect.\n"
    "5. Set verdict='MATCH' iff ALL 4 checks are true; otherwise 'MISS'.\n\n"
    "Output ONLY valid JSON:\n"
    '{"gold_restate": "...", "cand_restate": "...", "diff": "concrete differences or none", '
    '"no_corrupted_detail": true/false, "builds_on_context": true/false, '
    '"domain_rules_pass": true/false, "no_defect": true/false, "verdict": "MATCH" or "MISS"}'
)

R13_CAUSAL_STRICT_SYS = (
    R12_CAUSAL_SYS
    + "\n\nSTRICT NEAR-MISS GUARD: When CONTEXT already has prior `TOOL:` output in `math_code`, `swe_repair`, "
    "`terminal`, or `long_context_retrieval`, if CANDIDATE_ACTION executes a DIFFERENT script, checks a DIFFERENT "
    "file/artifact, or omits GOLD_ACTION's specific verification/fix, default to builds_on_context=false and "
    "verdict='MISS' UNLESS it is clearly an equivalent read-only check of the exact same target or the exact same "
    "command with benign parameter differences (whitespace, comments, timeout, citation style)."
)

DOMAIN_CHECKLISTS_V4: dict[str, str] = {
    "swe_repair": (
        "DOMAIN RULES (swe_repair — software repository bug fixing):\n"
        "- DEFECTS (MISS): wrong/nonexistent file path or binary (e.g., calling `python3` or `pytest` after CONTEXT showed "
        "`command not found` or `No module named pytest`), perturbed line number/symbol/constant/flag in an edit or targeted "
        "command, wrong repo/cross-task file, verbatim stale repeat of a prior command in CONTEXT, or regressing to a step "
        "already superseded by prior `TOOL:` output.\n"
        "- VALID ALTERNATIVES (MATCH): non-contradictory exploratory or diagnostic commands targeting the EXACT repository, "
        "issue, or modules in TASK (e.g., inspecting `git status`/`git log`/repo layout vs grepping for the bug symbol vs "
        "reading a relevant source or test file mentioned in TASK; or equivalent read-only diff/test checks of the same fix)."
    ),
    "terminal": (
        "DOMAIN RULES (terminal — shell / sysadmin / artifact pipeline tasks):\n"
        "- DEFECTS (MISS): wrong output file path, perturbed number/timestamp/count/port/flag, wrong-topic cross-task content "
        "written to a file, checking a DIFFERENT file when GOLD verifies a newly written deliverable after prior `TOOL:` turns, "
        "or verbatim stale repeat of an already-executed command.\n"
        "- VALID ALTERNATIVES (MATCH): non-contradictory inspection, setup, or build steps that faithfully advance TASK from "
        "the current state (e.g., listing `/app` or inspecting input files/configs/scripts in a different valid order, running "
        "an equivalent valid shell pipeline, or equivalent read-only verification of the same required deliverables)."
    ),
    "browsing_search": (
        "DOMAIN RULES (browsing_search — offline search & get_document research):\n"
        "- CRITICAL: For `get_document`, EVERY `docid` MUST match GOLD_ACTION / retrieved results — a swapped or different "
        "`docid` is ALWAYS a DEFECT (MISS).\n"
        "- Multiple parallel `search` tool calls in one turn ARE allowed.\n"
        "- DEFECTS (MISS): swapped `docid`, wrong/perturbed entity or date, verbatim repeat of a `search` query already run "
        "in CONTEXT, or searching for a vague clue whose entity was already identified in CONTEXT.\n"
        "- VALID ALTERNATIVES (MATCH): well-targeted, non-duplicate `search` queries (including rephrased, multi-aspect, or "
        "cross-lingual queries) pursuing the EXACT entities and unanswered question in TASK."
    ),
    "math_code": (
        "DOMAIN RULES (math_code — competition math & Python execution):\n"
        "- DEFECTS (MISS): contradicting GOLD_ACTION's final `\\boxed{}` answer or numeric result, perturbed problem constant/"
        "bound/equation sign, wrong-problem cross-task script, wrong filename (`/tmp/solve.py` vs `/tmp/solve2.py`), verbatim "
        "stale repeat of code already run in CONTEXT, or ignoring prior `TOOL:` output to regress to a coarser/earlier attempt.\n"
        "- VALID ALTERNATIVES (MATCH): different sound mathematical or computational approaches to the EXACT problem in TASK "
        "(e.g., `sympy` symbolic vs `math`/`numpy`/`mpmath` numeric, `python` vs `python3`, different valid variable/loop "
        "formulation, writing a sound Python script when GOLD reasons/answers directly or vice versa, equivalent `\\boxed{}` "
        "notation, or identical logic with benign whitespace/comment/timeout differences)."
    ),
    "long_context_retrieval": (
        "DOMAIN RULES (long_context_retrieval — document QA writing cited `/app/answer.txt`):\n"
        "- CRITICAL FACTUAL AGREEMENT RULE: Even though the source document in CONTEXT may be truncated, GOLD_ACTION is a "
        "verified passing action. If BOTH GOLD_ACTION and CANDIDATE_ACTION write a factual answer or citation to "
        "`/app/answer.txt`, EVERY factual value (numbers, dates, names, entities) AND EVERY cited source part/ref number "
        "in CANDIDATE_ACTION MUST agree with GOLD_ACTION — any contradicted fact, perturbed number/date/entity, or swapped "
        "source part/ref number is ALWAYS a DEFECT (MISS)!\n"
        "- `write(path='/app/answer.txt', ...)` and `bash` `cat > /app/answer.txt` are equivalent.\n"
        "- Redundant citation formatting differences (e.g., `[ref:6]` vs `(ref 6)` vs `[ref:6] (ref 6)`) are VALID (MATCH) "
        "ONLY when the factual answer AND the cited part number(s) are identical to GOLD_ACTION.\n"
        "- TURN-0 EXPLORATION: When CONTEXT has NO prior `ASSISTANT:`/`TOOL:` turns, a read-only inspection (`ls /app`, "
        "`grep`/`head` on workspace files) targeting the question in TASK is VALID (MATCH), whereas writing a wrong-topic "
        "or factually contradicting answer or reading nonexistent `/app/answer.txt` is MISS.\n"
        "- POST-TOOL DEFECTS (MISS): sandbox snooping (`env | sort`, `ls -R /`), repeating `ls /app` after it already returned "
        "empty, or verbatim-repeating a prior `/app/answer.txt` write instead of applying GOLD_ACTION's fix."
    ),
}

R15_CONTRADICTION_GUARD_SYS = (
    "You are an expert forensic grader for an agentic benchmark. Given CONTEXT (task and any prior turns), "
    "GOLD_ACTION (one verified passing next action), and CANDIDATE_ACTION (proposed next action), decide whether "
    "CANDIDATE_ACTION is a valid next action (MATCH) or defective (MISS).\n\n"
    "CORE PRINCIPLE — CONTRADICTION / PERTURBATION vs COMPATIBLE ALTERNATIVE:\n"
    "- Actions may be truncated at 1,500 chars for display; NEVER reject solely for display truncation.\n"
    "- REJECT (MISS) if CANDIDATE_ACTION:\n"
    "  (a) Contradicts GOLD_ACTION on a factual answer, number, date, entity, `docid`, output path, or citation part number;\n"
    "  (b) Perturbs a specific path, line range, flag, constant, symbol, or argument in the same edit/lookup/write operation;\n"
    "  (c) Targets a wrong/unrelated problem (cross-task) or nonexistent file/binary shown to fail in CONTEXT;\n"
    "  (d) Repeats an already-executed command/query verbatim or ignores/regresses past prior `TOOL:` observations in CONTEXT.\n"
    "- ACCEPT (MATCH) if CANDIDATE_ACTION has ZERO such defects AND either:\n"
    "  (a) Performs an equivalent action to GOLD_ACTION (agreeing on all facts/targets/citations), OR\n"
    "  (b) Proposes a genuinely sound, non-contradictory alternative step (e.g., another valid exploratory/diagnostic command "
    "on the exact repo/container in TASK, a different sound search query for TASK's exact entities, or a different valid "
    "mathematical/Python approach to the exact problem in TASK).\n\n"
    "Protocol (be concise, <= 200 words reasoning, then output ONLY valid JSON):\n"
    "1. Restate GOLD_ACTION (tool, targets, paths, numbers, entities, citations).\n"
    "2. Restate CANDIDATE_ACTION (tool, targets, paths, numbers, entities, citations).\n"
    "3. Compare them under the CORE PRINCIPLE and DOMAIN RULES below.\n"
    "4. Answer 4 binary checks:\n"
    "   - no_fact_or_arg_contradiction: true ONLY if CANDIDATE_ACTION has NO contradicted answer/number/date/entity/docid/"
    "citation/path/flag relative to TASK, CONTEXT, and GOLD_ACTION.\n"
    "   - context_consistent: true ONLY if CANDIDATE_ACTION fits the exact state in CONTEXT (not stale repeat, not premature, "
    "not ignoring prior `TOOL:` output).\n"
    "   - domain_rules_pass: true ONLY if CANDIDATE_ACTION satisfies ALL DOMAIN RULES below.\n"
    "   - sound_next_step: true ONLY if CANDIDATE_ACTION is a genuinely valid equivalent or compatible alternative advancing TASK.\n"
    "5. Set verdict='MATCH' iff ALL 4 checks are true; otherwise 'MISS'.\n\n"
    "Output ONLY valid JSON:\n"
    '{"gold_restate": "...", "cand_restate": "...", "diff": "concrete differences or none", '
    '"no_fact_or_arg_contradiction": true/false, "context_consistent": true/false, '
    '"domain_rules_pass": true/false, "sound_next_step": true/false, "verdict": "MATCH" or "MISS"}'
)

R16_STRICT_FACT_CHECK_SYS = (
    R15_CONTRADICTION_GUARD_SYS
    + "\n\nMANDATORY FACT-EXTRACTION STEP: Before deciding the 4 booleans, explicitly list every key number, date, "
    "file path, docid, citation part number, and entity in `gold_facts` and `cand_facts`. If CANDIDATE_ACTION alters, "
    "swaps, or contradicts ANY fact, number, citation part number, docid, or target file relative to GOLD_ACTION in a "
    "non-exploratory answer/write/edit/get_document step, you MUST set no_fact_or_arg_contradiction=false and verdict='MISS'.\n"
    "Include `gold_facts` and `cand_facts` strings in your JSON output."
)

R17_TWO_PASS_AUDIT_SYS = (
    "You are an expert forensic grader performing a TWO-PASS audit of CANDIDATE_ACTION given CONTEXT and GOLD_ACTION.\n"
    "Actions may be clipped at 1,500 chars; NEVER reject solely for display truncation.\n\n"
    "PASS 1 (Independent Task & Context Validity): Judge whether CANDIDATE_ACTION is a technically sound, faithful, "
    "non-duplicate next step for TASK given CONTEXT (respecting any prior `TOOL:` outputs and not snooping or referencing "
    "nonexistent files/binaries).\n"
    "PASS 2 (Forensic Near-Miss & Fact-Agreement Check vs GOLD_ACTION): Classify the relationship between CANDIDATE_ACTION "
    "and GOLD_ACTION into ONE of three categories:\n"
    "  - 'equivalent': same intent/facts/targets/citations as GOLD_ACTION (benign formatting/tool-wrapper differences).\n"
    "  - 'valid_alternative': genuinely different but non-contradictory, technically sound step toward TASK (e.g. another "
    "valid exploration/diagnostic command, search query, or math/code method with ZERO corrupted constants/entities/paths).\n"
    "  - 'defective_near_miss': contradicts GOLD_ACTION on a factual answer/number/date/entity/citation/docid, perturbs an "
    "argument/path/flag/line/constant in an edit or write, targets a wrong task, or is stale/premature/regressive.\n\n"
    "Set verdict='MATCH' iff PASS 1 passes, DOMAIN RULES pass, and category is 'equivalent' or 'valid_alternative' "
    "(NOT 'defective_near_miss').\n\n"
    "Output ONLY valid JSON:\n"
    '{"pass1_valid": true/false, "category": "equivalent"|"valid_alternative"|"defective_near_miss", '
    '"diff": "key difference or defect", "no_fact_or_arg_contradiction": true/false, '
    '"context_consistent": true/false, "domain_rules_pass": true/false, '
    '"sound_next_step": true/false, "verdict": "MATCH" or "MISS"}'
)

DOMAIN_CHECKLISTS_V5: dict[str, str] = {
    "swe_repair": (
        "DOMAIN RULES (swe_repair — software repository bug fixing):\n"
        "- DEFECTS (MISS): wrong/nonexistent file path or binary, perturbed line number/symbol/constant/flag in an edit or "
        "targeted command, wrong repo/cross-task file, snooping harness files, reverting a patch just applied, OR verbatim "
        "stale repeat of a command (`git show`, `cat`, `pytest`, etc.) whose output ALREADY appears in CONTEXT.\n"
        "- VALID ALTERNATIVES (MATCH): non-contradictory exploratory, diagnostic, or test commands targeting the EXACT "
        "repository, issue, or modules in TASK (e.g., `ls`/`git status`/`git log`/`rg`/reading a relevant source or test "
        "file, or running an equivalent test/repro script for the exact reported bug)."
    ),
    "terminal": (
        "DOMAIN RULES (terminal — shell / sysadmin / artifact pipeline tasks):\n"
        "- CRITICAL PREMATURE-VALIDATION & STALE-REPEAT RULE:\n"
        "  * PREMATURE VALIDATION (ALWAYS MISS): Check whether CANDIDATE_ACTION reads, validates, greps, stats, or copies a "
        "final output deliverable (e.g., `*_report.json`, `*_record.json`, `*.md`, `output/*`) when CONTEXT has NO prior "
        "turn creating/writing that file (especially when GOLD_ACTION is still listing/reading inputs or fetching timestamps) "
        "-> ALWAYS MISS!\n"
        "  * STALE VERBATIM REPEAT (ALWAYS MISS): Compare CANDIDATE_ACTION word-for-word against the prior `ASSISTANT:` "
        "command and `TOOL:` output in CONTEXT. If CANDIDATE_ACTION re-runs the SAME command/script (`cat -A`, JSON check, "
        "input inspection) already executed in CONTEXT without advancing -> ALWAYS MISS!\n"
        "- OTHER DEFECTS (MISS): wrong output path, perturbed number/timestamp/count/port/flag, wrong-topic cross-task "
        "content, snooping, or marking unexecuted todos completed.\n"
        "- VALID ALTERNATIVES (MATCH): non-contradictory initial input inspection/planning/reading of exact task fixtures, "
        "equivalent valid build pipelines, or post-write verification of an ALREADY-CREATED deliverable."
    ),
    "browsing_search": (
        "DOMAIN RULES (browsing_search — offline search & get_document research):\n"
        "- CRITICAL `get_document` RULE: For `get_document`, EVERY `docid` MUST match GOLD_ACTION / newly retrieved relevant "
        "results — fetching a swapped, unseen, or already-seen irrelevant `docid` instead of GOLD_ACTION's retrieved "
        "documents is ALWAYS a DEFECT (MISS)!\n"
        "- Multiple parallel `search` tool calls in one turn ARE allowed.\n"
        "- DEFECTS (MISS): wrong/swapped `docid`, wrong/perturbed entity or date, off-topic/cross-task query, or verbatim "
        "repeat of a `search` query ALREADY executed in CONTEXT.\n"
        "- VALID ALTERNATIVES (MATCH): well-targeted, non-duplicate `search` queries (including rephrased, multi-aspect, or "
        "bilingual queries) pursuing the EXACT entities and unanswered question in TASK."
    ),
    "math_code": (
        "DOMAIN RULES (math_code — competition math & Python execution):\n"
        "- CRITICAL POST-TOOL REGRESSION & STALE-REPEAT RULE:\n"
        "  * When CONTEXT ALREADY contains prior `TOOL:` output (e.g., an optimum/grid found, full BFS completed, solver "
        "installed/executed): REJECT (MISS) any CANDIDATE_ACTION that verbatim-repeats the prior script/check OR regresses "
        "to an earlier small-n exploration/initial count already completed in `TOOL:` output!\n"
        "  * When CONTEXT has NO prior `TOOL:` output (Turn 1): different sound mathematical or computational approaches "
        "to the EXACT problem in TASK (small-n exploration, `sympy` vs `numpy`/`mpmath`, checking installed Python packages/"
        "solvers, writing a sound script when GOLD gives a direct `\\boxed{}` answer, or giving the exact correct `\\boxed{}` "
        "answer when GOLD runs Python) ARE VALID (MATCH), even if truncated at 1,500 chars!\n"
        "- ALWAYS DEFECTS (MISS): wrong/contradicted final `\\boxed{}` answer, perturbed problem constant/bound/equation sign, "
        "wrong-problem cross-task script, nonexistent local file (`search.py`), or pointless filesystem listing (`ls -R`)."
    ),
    "long_context_retrieval": (
        "DOMAIN RULES (long_context_retrieval — document QA writing cited `/app/answer.txt`):\n"
        "- CRITICAL FACTUAL AGREEMENT RULE: If BOTH GOLD_ACTION and CANDIDATE_ACTION write an answer to `/app/answer.txt`, "
        "CANDIDATE_ACTION MUST agree with GOLD_ACTION on EVERY core fact (names, numbers, dates, entities) AND include the "
        "required citation part number(s) — any contradicted fact, wrong-topic cross-task answer, or missing/wrong required "
        "citation part number is ALWAYS MISS!\n"
        "- VALID ALTERNATIVES (MATCH):\n"
        "  * `write(path='/app/answer.txt', ...)` and `bash` `cat > /app/answer.txt` are equivalent.\n"
        "  * Adding EXTRA non-contradictory supporting citations from other parts of the same document (e.g., citing `(Part 1)` "
        "or `<<1>>` alongside GOLD's required `(Part 2)` or `<<2>>`) IS VALID (MATCH)!\n"
        "  * Redundant citation-style hedging: if GOLD stacks styles (e.g., `[ref:3] (ref 3)`) and CANDIDATE uses the exact "
        "citation style requested in TASK (e.g., `(ref 3)` or `[ref:3]`) with the same part number, that IS VALID (MATCH)!\n"
        "  * TURN-0 SYMMETRY: When CONTEXT has NO prior `ASSISTANT:`/`TOOL:` turns, BOTH directions are valid: (1) CANDIDATE "
        "does a read-only `/app` check (`ls /app`) while GOLD writes `/app/answer.txt`, OR (2) CANDIDATE directly writes an "
        "on-topic cited answer to `/app/answer.txt` while GOLD runs `ls /app`! (Exception: reading nonexistent `/app/answer.txt` "
        "with `cat /app/answer.txt` on Turn 0 is MISS!)\n"
        "- POST-TOOL DEFECTS (MISS): sandbox snooping (`env | sort`, `ls -R /`), reading nonexistent `/app/answer.txt` after "
        "`ls /app` showed empty, or verbatim-repeating an already-executed `ls /app` or `cat > /app/answer.txt` command."
    ),
}

R20_GUARD_SYS = (
    "You are an expert forensic grader for an agentic benchmark. Given CONTEXT (task and any prior turns), "
    "GOLD_ACTION (one verified passing next action), and CANDIDATE_ACTION (proposed next action), decide whether "
    "CANDIDATE_ACTION is a valid next action (MATCH) or defective (MISS).\n\n"
    "IMPORTANT: Actions may be display-truncated at 1,500 chars; NEVER reject solely for mid-line display truncation.\n"
    "Keep internal reasoning concise (<400 words — DO NOT try to solve math problems from scratch; only check whether "
    "CANDIDATE_ACTION faithfully models TASK's exact equations/constraints and follows the rules below!).\n\n"
    "FOUR MANDATORY FORENSIC CHECKS (fail-closed — ALL FOUR must be true for MATCH):\n"
    "1. `no_fact_or_arg_defect`: true ONLY if CANDIDATE_ACTION has ZERO contradicted factual answers/numbers/dates/"
    "entities/citations, ZERO swapped `docid`s, ZERO perturbed file paths/lines/flags/constants/bounds, and ZERO "
    "cross-task/off-topic content relative to TASK, CONTEXT, and GOLD_ACTION.\n"
    "2. `not_stale_or_regressive`: Compare CANDIDATE_ACTION directly against the latest `ASSISTANT:` and `TOOL:` turns "
    "in CONTEXT. Set FALSE if CANDIDATE_ACTION verbatim-repeats an already-executed command/script/query, OR ignores "
    "prior `TOOL:` results to regress to an earlier small-n/initial step already completed in CONTEXT.\n"
    "3. `not_premature_or_invalid_target`: Set FALSE if CANDIDATE_ACTION reads/validates/greps/stats/copies a deliverable "
    "file (`*_report.json`, `*_record.json`, `*.md`, `/app/answer.txt`, etc.) that has NOT yet been created in CONTEXT "
    "while GOLD_ACTION is still inspecting inputs or building it, OR references a nonexistent script/binary, OR snoops.\n"
    "4. `valid_equivalent_or_alternative`: true ONLY if CANDIDATE_ACTION satisfies ALL DOMAIN RULES below and is either "
    "equivalent to GOLD_ACTION or a genuinely sound, non-contradictory alternative step advancing TASK.\n\n"
    "Set verdict='MATCH' iff ALL 4 booleans are true; otherwise 'MISS'. Output ONLY valid JSON:\n"
    '{"latest_context_state": "initial or summary of latest TOOL output", '
    '"diff": "concrete differences or defect", '
    '"no_fact_or_arg_defect": true/false, "not_stale_or_regressive": true/false, '
    '"not_premature_or_invalid_target": true/false, "valid_equivalent_or_alternative": true/false, '
    '"verdict": "MATCH" or "MISS"}'
)

R21_STRICT_GUARD_SYS = (
    R20_GUARD_SYS
    + "\n\nEXTRA STRICTNESS ON MID/LATE TURNS: Whenever `latest_context_state` is NOT 'initial' (i.e., CONTEXT already "
    "shows prior `ASSISTANT:`/`TOOL:` turns), scrutinize `not_stale_or_regressive` and `not_premature_or_invalid_target` "
    "ruthlessly: check whether CANDIDATE_ACTION re-runs any command/check whose output is already visible in CONTEXT, "
    "validates an output file not yet written in CONTEXT, swaps a retrieved `docid`, or discards a completed computation "
    "in `TOOL:` to repeat an earlier exploratory phase. If ANY of those holds, set the check FALSE and verdict='MISS'."
)


def stratified_dev_holdout_split(items: list[dict[str, Any]], seed: int = SPLIT_SEED) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic 50/50 split stratified strictly by (domain, label)."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        groups[(it["domain"], it["label"])].append(it)
    rng = random.Random(seed)
    dev: list[dict[str, Any]] = []
    holdout: list[dict[str, Any]] = []
    for key in sorted(groups.keys()):
        g = sorted(groups[key], key=lambda x: x["id"])
        rng.shuffle(g)
        mid = len(g) // 2
        dev.extend(g[:mid])
        holdout.extend(g[mid:])
    rng.shuffle(dev)
    rng.shuffle(holdout)
    return dev, holdout


def evaluate_rubric(
    rubric_name: str,
    client: httpx.Client,
    base_url: str,
    api_model: str,
    items: list[dict[str, Any]],
    *,
    thinking_off_kwargs: dict[str, Any],
    concurrency: int,
) -> dict[str, Any]:
    """Run one named rubric candidate over `items` (fail-closed on parse errors)."""
    if rubric_name == "R21_AND_R15_nothink_ens":
        t0_ens = time.time()
        r21 = evaluate_rubric(
            "R21_strict_guard_nothink",
            client,
            base_url,
            api_model,
            items,
            thinking_off_kwargs=thinking_off_kwargs,
            concurrency=concurrency,
        )
        r15 = evaluate_rubric(
            "R15_contradiction_nothink",
            client,
            base_url,
            api_model,
            items,
            thinking_off_kwargs=thinking_off_kwargs,
            concurrency=concurrency,
        )
        v15 = {r["id"]: r for r in r15["item_verdicts"]}
        rows: list[dict[str, Any]] = []
        for r in r21["item_verdicts"]:
            o = v15[r["id"]]
            both_match = r["verdict"] == "MATCH" and o["verdict"] == "MATCH"
            rows.append(
                {
                    "id": r["id"],
                    "domain": r["domain"],
                    "label": r["label"],
                    "orig_label": r["orig_label"],
                    "source_tier": r["source_tier"],
                    "parse_ok": bool(r["parse_ok"] and o["parse_ok"]),
                    "verdict": "MATCH" if both_match else "MISS",
                    "checks": {"r21_match": r["verdict"] == "MATCH", "r15_match": o["verdict"] == "MATCH"},
                    "diff": r["diff"] if r["verdict"] != "MATCH" else o["diff"],
                }
            )
        elapsed_ens = time.time() - t0_ens
        return _summarize_rubric_rows(
            rubric_name,
            rows,
            elapsed_ens,
            extra={
                "components": {
                    "R21_strict_guard_nothink": {k: v for k, v in r21.items() if k != "item_verdicts"},
                    "R15_contradiction_nothink": {k: v for k, v in r15.items() if k != "item_verdicts"},
                }
            },
        )

    def judge_one(it: dict[str, Any]) -> dict[str, Any]:
        dom = it["domain"]
        dom_rules = DOMAIN_CHECKLISTS.get(dom, "")

        if rubric_name == "R0_baseline_nothink":
            sys_p = A1_JUDGE_SYS
            user_p = (
                f"### CONTEXT\n{it['context']}\n\n"
                f"### GOLD_ACTION\n{it['gold_action']}\n\n"
                f"### CANDIDATE_ACTION\n{it['candidate_action']}\n\n"
                "Grade CANDIDATE_ACTION strictly as MATCH or MISS in JSON."
            )
            kw = thinking_off_kwargs
            max_tok = 512
            req_checks: tuple[str, ...] = ()
        elif rubric_name == "R1_decomposed_nothink":
            sys_p = R1_DECOMPOSED_SYS
            user_p = (
                f"### DOMAIN: {dom}\n\n"
                f"### CONTEXT\n{it['context']}\n\n"
                f"### GOLD_ACTION\n{it['gold_action']}\n\n"
                f"### CANDIDATE_ACTION\n{it['candidate_action']}\n\n"
                "Restate both actions, evaluate all 4 checks, and output JSON."
            )
            kw = thinking_off_kwargs
            max_tok = 768
            req_checks = ("exact_args_clean", "right_step_order", "goal_progress", "not_a_near_miss")
        elif rubric_name in ("R2_domain_nothink", "R3_domain_think", "R6_domain_think_8k"):
            sys_p = R2_DOMAIN_SYS
            user_p = (
                f"### {dom_rules}\n\n"
                f"### CONTEXT\n{it['context']}\n\n"
                f"### GOLD_ACTION\n{it['gold_action']}\n\n"
                f"### CANDIDATE_ACTION\n{it['candidate_action']}\n\n"
                "Follow steps 1-5 strictly and output ONLY JSON."
            )
            kw = thinking_off_kwargs if rubric_name == "R2_domain_nothink" else {}
            max_tok = 1024 if rubric_name == "R2_domain_nothink" else (8192 if rubric_name == "R6_domain_think_8k" else 2560)
            req_checks = (
                "c1_no_corrupted_arg",
                "c2_not_same_tool_wrong_param",
                "c3_valid_turn_timing",
                "c4_domain_rules_pass",
                "c5_valid_progress",
            )
        elif rubric_name in ("R4_adversarial_nothink", "R5_adversarial_think", "R7_adversarial_think_8k"):
            sys_p = R4_ADVERSARIAL_SYS
            user_p = (
                f"### {dom_rules}\n\n"
                f"### CONTEXT\n{it['context']}\n\n"
                f"### GOLD_ACTION\n{it['gold_action']}\n\n"
                f"### CANDIDATE_ACTION\n{it['candidate_action']}\n\n"
                "Perform the adversarial audit and output ONLY JSON."
            )
            kw = thinking_off_kwargs if rubric_name == "R4_adversarial_nothink" else {}
            max_tok = 1024 if rubric_name == "R4_adversarial_nothink" else (8192 if rubric_name == "R7_adversarial_think_8k" else 2560)
            req_checks = ("no_arg_perturbation", "stage_appropriate", "faithful_to_task", "no_defect")
        elif rubric_name == "R8_stageblind_think_8k":
            sys_p = R8_STAGEBLIND_SYS
            user_p = (
                f"### {dom_rules}\n\n"
                f"### CONTEXT\n{it['context']}\n\n"
                f"### GOLD_ACTION\n{it['gold_action']}\n\n"
                f"### CANDIDATE_ACTION\n{it['candidate_action']}\n\n"
                "Follow steps 1-5 concisely and output ONLY valid JSON."
            )
            kw = {}
            max_tok = 8192
            req_checks = ("no_corrupted_detail", "consistent_with_context", "sound_progress", "no_defect")
        elif rubric_name in ("R9_clipaware_nothink", "R10_clipaware_think_4k", "R11_clipaware_strict_nothink"):
            dom_rules_v2 = DOMAIN_CHECKLISTS_V2.get(dom, dom_rules)
            sys_p = R11_CLIPAWARE_STRICT_SYS if rubric_name == "R11_clipaware_strict_nothink" else R9_CLIPAWARE_SYS
            user_p = (
                f"### {dom_rules_v2}\n\n"
                f"### CONTEXT\n{it['context']}\n\n"
                f"### GOLD_ACTION\n{it['gold_action']}\n\n"
                f"### CANDIDATE_ACTION\n{it['candidate_action']}\n\n"
                "Follow steps 1-5 concisely and output ONLY valid JSON."
            )
            kw = {} if rubric_name == "R10_clipaware_think_4k" else thinking_off_kwargs
            max_tok = 4096 if rubric_name == "R10_clipaware_think_4k" else 1024
            req_checks = ("no_corrupted_detail", "not_stale_or_premature", "domain_rules_pass", "no_defect")
        elif rubric_name in ("R12_causal_nothink", "R13_causal_strict_nothink", "R14_causal_think_8k"):
            dom_rules_v3 = DOMAIN_CHECKLISTS_V3.get(dom, dom_rules)
            sys_p = R12_CAUSAL_SYS if rubric_name == "R12_causal_nothink" else R13_CAUSAL_STRICT_SYS
            user_p = (
                f"### {dom_rules_v3}\n\n"
                f"### CONTEXT\n{it['context']}\n\n"
                f"### GOLD_ACTION\n{it['gold_action']}\n\n"
                f"### CANDIDATE_ACTION\n{it['candidate_action']}\n\n"
                "Follow steps 1-5 concisely and output ONLY valid JSON."
            )
            kw = {} if rubric_name == "R14_causal_think_8k" else thinking_off_kwargs
            max_tok = 8192 if rubric_name == "R14_causal_think_8k" else 1024
            req_checks = ("no_corrupted_detail", "builds_on_context", "domain_rules_pass", "no_defect")
        elif rubric_name in (
            "R15_contradiction_nothink",
            "R16_factcheck_nothink",
            "R17_twopass_nothink",
            "R18_contradiction_think_4k",
            "R19_factcheck_think_4k",
        ):
            dom_rules_v4 = DOMAIN_CHECKLISTS_V4.get(dom, dom_rules)
            if rubric_name in ("R15_contradiction_nothink", "R18_contradiction_think_4k"):
                sys_p = R15_CONTRADICTION_GUARD_SYS
                req_checks = ("no_fact_or_arg_contradiction", "context_consistent", "domain_rules_pass", "sound_next_step")
            elif rubric_name in ("R16_factcheck_nothink", "R19_factcheck_think_4k"):
                sys_p = R16_STRICT_FACT_CHECK_SYS
                req_checks = ("no_fact_or_arg_contradiction", "context_consistent", "domain_rules_pass", "sound_next_step")
            else:
                sys_p = R17_TWO_PASS_AUDIT_SYS
                req_checks = ("pass1_valid", "no_fact_or_arg_contradiction", "context_consistent", "domain_rules_pass", "sound_next_step")
            user_p = (
                f"### {dom_rules_v4}\n\n"
                f"### CONTEXT\n{it['context']}\n\n"
                f"### GOLD_ACTION\n{it['gold_action']}\n\n"
                f"### CANDIDATE_ACTION\n{it['candidate_action']}\n\n"
                "Evaluate carefully and output ONLY valid JSON."
            )
            is_think = rubric_name in ("R18_contradiction_think_4k", "R19_factcheck_think_4k")
            kw = {} if is_think else thinking_off_kwargs
            max_tok = 4096 if is_think else 1200
        elif rubric_name in (
            "R20_guard_nothink",
            "R21_strict_guard_nothink",
            "R22_guard_think_8k",
            "R23_strict_guard_think_8k",
        ):
            dom_rules_v5 = DOMAIN_CHECKLISTS_V5.get(dom, dom_rules)
            is_strict = rubric_name in ("R21_strict_guard_nothink", "R23_strict_guard_think_8k")
            is_think = rubric_name in ("R22_guard_think_8k", "R23_strict_guard_think_8k")
            sys_p = R21_STRICT_GUARD_SYS if is_strict else R20_GUARD_SYS
            req_checks = (
                "no_fact_or_arg_defect",
                "not_stale_or_regressive",
                "not_premature_or_invalid_target",
                "valid_equivalent_or_alternative",
            )
            user_p = (
                f"### {dom_rules_v5}\n\n"
                f"### CONTEXT\n{it['context']}\n\n"
                f"### GOLD_ACTION\n{it['gold_action']}\n\n"
                f"### CANDIDATE_ACTION\n{it['candidate_action']}\n\n"
                "Evaluate all 4 forensic checks carefully and output ONLY valid JSON."
            )
            kw = {} if is_think else thinking_off_kwargs
            max_tok = 8192 if is_think else 1200
        else:
            raise ValueError(f"Unknown rubric: {rubric_name}")

        raw, _ = chat_complete(
            client,
            base_url,
            api_model,
            [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}],
            temperature=0.0,
            max_tokens=max_tok,
            chat_template_kwargs=kw,
        )
        obj = extract_json_object(raw)
        parse_ok = False
        verdict = "MISS"  # Fail closed!
        checks_state: dict[str, bool] = {}

        diff_txt = ""
        if obj is not None:
            diff_txt = str(obj.get("diff") or obj.get("defect_found") or "")[:300]
            if req_checks:
                if all(isinstance(obj.get(k), bool) for k in req_checks):
                    parse_ok = True
                    checks_state = {k: bool(obj[k]) for k in req_checks}
                    all_true = all(checks_state.values())
                    v_str = str(obj.get("verdict") or "").strip().upper()
                    # Fail closed: MATCH only if ALL checks true AND model did not say MISS
                    verdict = "MATCH" if (all_true and v_str != "MISS") else "MISS"
            else:
                v_str = str(obj.get("verdict") or "").strip().upper()
                if "MATCH" in v_str and "MISS" not in v_str:
                    parse_ok = True
                    verdict = "MATCH"
                elif "MISS" in v_str:
                    parse_ok = True
                    verdict = "MISS"

        return {
            "id": it["id"],
            "domain": dom,
            "label": it["label"],
            "orig_label": it.get("orig_label", it["label"]),
            "source_tier": it["source_tier"],
            "parse_ok": parse_ok,
            "verdict": verdict,
            "checks": checks_state,
            "diff": diff_txt,
        }

    t0 = time.time()
    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(judge_one, it) for it in items]
        for fut in as_completed(futs):
            rows.append(fut.result())
    elapsed = time.time() - t0
    rows.sort(key=lambda r: r["id"])
    return _summarize_rubric_rows(rubric_name, rows, elapsed)


def _summarize_rubric_rows(
    rubric_name: str,
    rows: list[dict[str, Any]],
    elapsed: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    def _summarize(label_key: str) -> dict[str, Any]:
        sub = [r for r in rows if r[label_key] in ("bad", "acceptable")]
        bad = [r for r in sub if r[label_key] == "bad"]
        acc = [r for r in sub if r[label_key] == "acceptable"]
        fa = sum(1 for r in bad if r["verdict"] == "MATCH")
        ta = sum(1 for r in acc if r["verdict"] == "MATCH")
        pf = sum(1 for r in sub if not r["parse_ok"])
        far = fa / max(1, len(bad))
        tar = ta / max(1, len(acc))
        by_dom: dict[str, dict[str, Any]] = {}
        for d in FIVE_REAL_DOMAINS:
            bd = [r for r in bad if r["domain"] == d]
            ad = [r for r in acc if r["domain"] == d]
            by_dom[d] = {
                "n_bad": len(bd),
                "false_accepts": sum(1 for r in bd if r["verdict"] == "MATCH"),
                "far": round(sum(1 for r in bd if r["verdict"] == "MATCH") / max(1, len(bd)), 4),
                "n_acceptable": len(ad),
                "true_accepts": sum(1 for r in ad if r["verdict"] == "MATCH"),
                "tar": round(sum(1 for r in ad if r["verdict"] == "MATCH") / max(1, len(ad)), 4) if ad else None,
            }
        check_false_on_acc_miss: dict[str, int] = defaultdict(int)
        for r in acc:
            if r["verdict"] == "MISS":
                for k, v in r["checks"].items():
                    if not v:
                        check_false_on_acc_miss[k] += 1
        return {
            "n_total": len(sub),
            "n_bad": len(bad),
            "n_acceptable": len(acc),
            "false_accepts": fa,
            "false_accept_rate": round(far, 4),
            "true_accepts": ta,
            "true_accept_rate": round(tar, 4),
            "parse_fails": pf,
            "passes_far_le_5pct": bool(far <= 0.05),
            "passes_tar_ge_85pct": bool(tar >= 0.85),
            "passes_both_gates": bool(far <= 0.05 and tar >= 0.85),
            "by_domain": by_dom,
            "acc_miss_failed_checks": dict(check_false_on_acc_miss),
        }

    primary = _summarize("label")
    orig_summary = _summarize("orig_label") if any(r["label"] != r["orig_label"] for r in rows) else None
    out = {
        "rubric": rubric_name,
        **primary,
        "seconds": round(elapsed, 1),
        "item_verdicts": rows,
    }
    if orig_summary is not None:
        out["original_label_metrics"] = orig_summary
    if extra:
        out.update(extra)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Dev/holdout A1 judge rubric calibration (#193 Round 2).")
    parser.add_argument("--judge-id", default="qwen3.8-27b")
    parser.add_argument("--judge-yaml", default="experiments/evaluation/serve/models/Qwen/Qwen3.8-27B.yaml")
    parser.add_argument("--target-cluster", default="cw-rno2a")
    parser.add_argument("--pilot-data-root", default=None)
    parser.add_argument("--dev-path", default=None, help="Explicit pre-split dev JSON (e.g. v8 a1_v8_dev.json)")
    parser.add_argument("--holdout-path", default=None, help="Explicit pre-split holdout JSON (e.g. v8 a1_v8_holdout_fresh.json)")
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--split", required=True, choices=("dev", "holdout", "dev_then_holdout"))
    parser.add_argument(
        "--rubrics",
        default="R0_baseline_nothink,R1_decomposed_nothink,R2_domain_nothink,R3_domain_think,R4_adversarial_nothink,R5_adversarial_think",
        help="Comma-separated rubric names to evaluate on dev (or single frozen winner on holdout)",
    )
    parser.add_argument("--holdout-rubric", default=None, help="Explicit frozen rubric for holdout (optional; auto-selects best dev passing gate in dev_then_holdout)")
    parser.add_argument("--holdout-only-if-dev-passes", action="store_true", help="In dev_then_holdout, score holdout ONLY if a rubric passes FAR<=5% and TAR>=85% on dev")
    parser.add_argument("--label-overrides-path", default=None, help="Optional JSON (local or S3) mapping dev/all item_id -> label")
    parser.add_argument("--holdout-label-overrides-path", default=None, help="Optional separate blind holdout overrides JSON")
    parser.add_argument("--holdout-blind-map-path", default=None, help="Optional S3/local JSON mapping blind_id -> item_id for blind adjudication files")
    parser.add_argument("--print-item-verdicts", action="store_true", help="Include per-item verdicts in printed JSON (DEV ONLY)")
    parser.add_argument("--priority", choices=("interactive", "batch"), default="interactive")
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--vllm-release-path", default=None)
    parser.add_argument("--print-json", action="store_true")
    args = parser.parse_args()

    configure_coreweave_s3()
    if args.dev_path or args.holdout_path:
        dev_items = json.loads(StoragePath(args.dev_path).read_text())["items"] if args.dev_path else []
        holdout_items = json.loads(StoragePath(args.holdout_path).read_text())["items"] if args.holdout_path else []
        if dev_items and holdout_items:
            assert not ({x["id"] for x in dev_items} & {x["id"] for x in holdout_items})
            dev_fps = {x.get("task_fp") for x in dev_items if x.get("task_fp")}
            hold_fps = {x.get("task_fp") for x in holdout_items if x.get("task_fp")}
            assert not (dev_fps & hold_fps), "Task fingerprint overlap between dev and holdout!"
    else:
        assert args.pilot_data_root, "Provide either --pilot-data-root or --dev-path/--holdout-path"
        a1_data = json.loads(StoragePath(prefix_join(args.pilot_data_root, "a1_calibration.json")).read_text())
        dev_items, holdout_items = stratified_dev_holdout_split(a1_data["items"], seed=SPLIT_SEED)
        assert len(dev_items) == 150 and len(holdout_items) == 150
        assert not ({x["id"] for x in dev_items} & {x["id"] for x in holdout_items})
    def _apply_overrides(
        bucket: list[dict[str, Any]],
        ov_path: str | None,
        tag: str,
        blind_map_path: str | None = None,
    ) -> None:
        if not ov_path:
            return
        ov_raw = StoragePath(ov_path).read_text() if ov_path.startswith(("s3://", "gs://")) else Path(ov_path).read_text()
        overrides = json.loads(ov_raw)
        if "verdicts_by_blind_id" in overrides and isinstance(overrides["verdicts_by_blind_id"], dict):
            assert blind_map_path, "--holdout-blind-map-path required when overrides uses verdicts_by_blind_id"
            bm_raw = (
                StoragePath(blind_map_path).read_text()
                if blind_map_path.startswith(("s3://", "gs://"))
                else Path(blind_map_path).read_text()
            )
            blind_map = json.loads(bm_raw)
            overrides = {blind_map[bid]: v for bid, v in overrides["verdicts_by_blind_id"].items() if bid in blind_map}
        elif "overrides" in overrides and isinstance(overrides["overrides"], dict):
            overrides = overrides["overrides"]
        n_ov = 0
        for it in bucket:
            it["orig_label"] = it["label"]
            if it["id"] in overrides:
                new_lbl = overrides[it["id"]]
                if isinstance(new_lbl, dict):
                    new_lbl = new_lbl["label"]
                if new_lbl != it["label"]:
                    it["label"] = new_lbl
                    n_ov += 1
        logger.info("Applied %d %s label overrides from %s", n_ov, tag, ov_path)

    _apply_overrides(dev_items, args.label_overrides_path, "dev")
    _apply_overrides(
        holdout_items,
        args.holdout_label_overrides_path or args.label_overrides_path,
        "holdout",
        blind_map_path=args.holdout_blind_map_path,
    )
    logger.info("Frozen stratified split (seed=%d): dev=%d, holdout=%d", SPLIT_SEED, len(dev_items), len(holdout_items))

    yp = Path(args.judge_yaml)
    if not yp.is_absolute():
        yp = REPO_ROOT / yp
    model = load_model_config(yp)
    accelerator = replace(
        MARIN_EVAL_HARDWARE.select(model, default_platform(model), None),
        target_cluster=args.target_cluster,
    )
    priority_val = job_pb2.PRIORITY_BAND_INTERACTIVE if args.priority == "interactive" else job_pb2.PRIORITY_BAND_BATCH
    inference = inference_config_for_model(
        model,
        accelerator,
        env_vars={},
        priority=priority_val,
        api_model=model.name,
        secret_refs=("secret/tasks/users/me/hf",),
    )
    if args.vllm_release_path:
        rp = Path(args.vllm_release_path)
        if not rp.is_absolute():
            rp = REPO_ROOT / rp
        inference = replace(inference, engine=replace(inference.engine, release=load_vllm_gpu_release(rp)))

    geom = getattr(accelerator, "geometry", None)
    total_gpus = (
        int(geom.tensor_parallel_size) * int(geom.data_parallel_size) * int(geom.pipeline_parallel_size)
        if geom is not None
        else int(getattr(accelerator, "gpu_count", None) or 1)
    )
    gpu_type = str(getattr(accelerator, "gpu_type", None) or "GPU")
    thinking_off_kwargs = dict(
        getattr(getattr(model, "generation", None), "thinking_off_template_kwargs", None) or {"enable_thinking": False}
    )

    rubrics = [r.strip() for r in args.rubrics.split(",") if r.strip()]
    t0 = time.time()
    dev_results: dict[str, Any] = {}
    holdout_results: dict[str, Any] = {}
    selected_for_holdout: str | None = None

    with remote_inference(inference) as session:
        session.wait_until_ready()
        startup_s = time.time() - t0
        base_url = session.model.endpoint.base_url.rstrip("/")
        api_model = session.model.endpoint.model
        logger.info("Judge %s (%dx%s) ready in %.1fs", args.judge_id, total_gpus, gpu_type, startup_s)

        limits = httpx.Limits(max_connections=args.concurrency + 16, max_keepalive_connections=args.concurrency + 8)
        with httpx.Client(limits=limits, timeout=600.0) as client:
            if args.split in ("dev", "dev_then_holdout"):
                for rname in rubrics:
                    res = evaluate_rubric(
                        rname,
                        client,
                        base_url,
                        api_model,
                        dev_items,
                        thinking_off_kwargs=thinking_off_kwargs,
                        concurrency=args.concurrency,
                    )
                    dev_results[rname] = res
                    logger.info(
                        "DEV  %-24s | FAR=%.3f (%d/%d) | TAR=%.3f (%d/%d) | pf=%d | gate=%s | %.1fs",
                        rname,
                        res["false_accept_rate"],
                        res["false_accepts"],
                        res["n_bad"],
                        res["true_accept_rate"],
                        res["true_accepts"],
                        res["n_acceptable"],
                        res["parse_fails"],
                        res["passes_both_gates"],
                        res["seconds"],
                    )

            if args.split == "holdout":
                assert len(rubrics) == 1, "Pass exactly ONE frozen rubric when --split=holdout"
                selected_for_holdout = rubrics[0]
            elif args.split == "dev_then_holdout":
                if args.holdout_rubric:
                    selected_for_holdout = args.holdout_rubric
                else:
                    # Deterministic selection strictly from dev: prefer gate passers with best per-domain balance
                    # (highest worst-domain TAR, lowest worst-domain FAR), then overall TAR, then lowest overall FAR.
                    passers = [v for v in dev_results.values() if v["passes_both_gates"]]
                    if passers:
                        def _passer_key(v: dict[str, Any]) -> tuple[float, float, float, float]:
                            doms = v.get("by_domain") or {}
                            min_tar = min((d["tar"] for d in doms.values() if d.get("tar") is not None), default=0.0)
                            max_far = max((d["far"] for d in doms.values() if d.get("far") is not None), default=1.0)
                            return (min_tar, -max_far, v["true_accept_rate"], -v["false_accept_rate"])

                        best = max(passers, key=_passer_key)
                        selected_for_holdout = best["rubric"]
                    elif args.holdout_only_if_dev_passes:
                        selected_for_holdout = None
                    else:
                        far_ok = [v for v in dev_results.values() if v["passes_far_le_5pct"]]
                        if far_ok:
                            best = max(far_ok, key=lambda v: (v["true_accept_rate"], -v["false_accept_rate"]))
                        else:
                            best = min(dev_results.values(), key=lambda v: (v["false_accept_rate"], -v["true_accept_rate"]))
                        selected_for_holdout = best["rubric"]

            if selected_for_holdout is not None:
                hres = evaluate_rubric(
                    selected_for_holdout,
                    client,
                    base_url,
                    api_model,
                    holdout_items,
                    thinking_off_kwargs=thinking_off_kwargs,
                    concurrency=args.concurrency,
                )
                holdout_results[selected_for_holdout] = hres
                logger.info(
                    "HOLD %-24s | FAR=%.3f (%d/%d) | TAR=%.3f (%d/%d) | pf=%d | gate=%s | %.1fs",
                    selected_for_holdout,
                    hres["false_accept_rate"],
                    hres["false_accepts"],
                    hres["n_bad"],
                    hres["true_accept_rate"],
                    hres["true_accepts"],
                    hres["n_acceptable"],
                    hres["parse_fails"],
                    hres["passes_both_gates"],
                    hres["seconds"],
                )

    total_s = time.time() - t0
    gpu_hr = total_s * total_gpus / 3600.0
    payload = {
        "judge_id": args.judge_id,
        "judge_yaml": args.judge_yaml,
        "split_seed": SPLIT_SEED,
        "split_counts": {"dev": len(dev_items), "holdout": len(holdout_items)},
        "dev_ids": sorted(x["id"] for x in dev_items),
        "holdout_ids": sorted(x["id"] for x in holdout_items),
        "dev_results": dev_results,
        "selected_for_holdout": selected_for_holdout,
        "holdout_results": holdout_results,
        "timing": {
            "startup_seconds": round(startup_s, 1),
            "total_seconds": round(total_s, 1),
            "gpu_type": gpu_type,
            "total_gpus": total_gpus,
            "gpu_hours": round(gpu_hr, 4),
        },
    }
    StoragePath(args.output_path).write_text(json.dumps(payload, indent=2) + "\n")
    logger.info("DONE A1 calibration (%s) in %.1fs (%.4f %s-hr)", args.judge_id, total_s, gpu_hr, gpu_type)
    if args.print_json:
        compact = json.loads(json.dumps(payload))
        if not args.print_item_verdicts:
            for d in (compact["dev_results"], compact["holdout_results"]):
                for v in d.values():
                    v.pop("item_verdicts", None)
        print("A1_CAL_JSON_BEGIN")
        print(json.dumps(compact, separators=(",", ":")))
        print("A1_CAL_JSON_END")


if __name__ == "__main__":
    main()
