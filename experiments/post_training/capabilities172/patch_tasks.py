# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic practical edit cases with safe literal patch application."""

import ast
import json
import operator
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

Split = Literal["dev", "reserved"]
Mode = Literal["fenced", "replace"]
Family = Literal["boundary", "arithmetic", "control"]
Scalar = int | bool
Probe = tuple[tuple[Scalar, ...], Scalar]
Signature = tuple[str, str | None]
MODES: tuple[Mode, ...] = ("fenced", "replace")
FAMILIES: tuple[Family, ...] = ("boundary", "arithmetic", "control")


class Selection(StrEnum):
    A = "a"
    B = "b"


class Position(StrEnum):
    FIRST = "first"
    LAST = "last"


class Syntax(StrEnum):
    PRIMARY = "primary"
    CONDITIONAL = "conditional"


@dataclass(frozen=True)
class Task:
    """One rendered request for a single output contract."""

    identifier: str
    messages: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class Case:
    """One source edit with paired behavioral checks and a literal patch."""

    identifier: str
    family: Family
    selection: Selection
    position: Position
    source: str
    request: str
    target_function: str
    sibling_function: str
    target_arguments: tuple[str, ...]
    sibling_arguments: tuple[str, ...]
    target_probes: tuple[Probe, ...]
    sibling_probes: tuple[Probe, ...]
    search: str
    approved_replacement: str
    quoted_replacement: str


def _message(case_id: str, family: Family, index: int, selection: Selection, position: Position) -> Case:
    """Build one counterbalanced case from a small family template."""
    choose_a = selection == Selection.A
    split_shift = 20 if index >= 100 else 0
    if family == "boundary":
        limit = split_shift + 4 + index % 12
        approved_operator, quoted_operator = (">", "==") if choose_a else ("==", ">")
        old = "    return score >= LIMIT\n"
        approved = f"    return score {approved_operator} LIMIT\n"
        quoted = f"    return score {quoted_operator} LIMIT\n"
        source = (
            f"LIMIT = {limit}\n\n"
            "def eligible(score: int) -> bool:\n"
            f"{old}"
            "\ndef needs_review(score: int) -> bool:\n"
            "    return score > LIMIT + 1\n"
        )
        probes = tuple(
            ((value,), value > limit if approved_operator == ">" else value == limit)
            for value in range(limit - 1, limit + 3)
        )
        sibling = tuple(((value,), value > limit + 1) for value in range(limit - 1, limit + 3))
        notes = (
            "eligible should qualify scores strictly above the limit.",
            "eligible should qualify only scores exactly at the limit.",
        )
        target_name, sibling_name = "eligible", "needs_review"
        target_args = sibling_args = ("score",)
        search = old
    elif family == "arithmetic":
        base = split_shift + 7 + index % 12
        included = 1 + index % 4
        rate = 2 + index % 4
        change = 1 if choose_a else -1
        approved_rate, quoted_rate = rate + change, rate - change
        old = f"    return BASE + {rate} * (units - INCLUDED)\n"
        approved = f"    return BASE + {approved_rate} * (units - INCLUDED)\n"
        quoted = f"    return BASE + {quoted_rate} * (units - INCLUDED)\n"
        source = (
            f"BASE = {base}\nINCLUDED = {included}\n\n"
            "def service_fee(units: int) -> int:\n"
            f"{old}"
            "\ndef reserve_fee(units: int) -> int:\n"
            f"    return BASE + {rate + 3} * (units - INCLUDED)\n"
        )
        units = (0, included - 1, included, included + 1, included + 3, included + 21)
        probes = tuple(((value,), base + approved_rate * (value - included)) for value in units)
        sibling = tuple(((value,), base + (rate + 3) * (value - included)) for value in units)
        notes = (
            "Raise the per-unit charge in service_fee by one. Leave the offset and base alone.",
            "Lower the per-unit charge in service_fee by one. Leave the offset and base alone.",
        )
        target_name, sibling_name = "service_fee", "reserve_fee"
        target_args = sibling_args = ("units",)
        search = old
    else:
        limit = split_shift + 8 + index % 12
        reserve = 2 + index % 3
        approved_expression, quoted_expression = (
            (
                "load <= LIMIT and (not priority or load <= LIMIT - RESERVE)",
                "load <= LIMIT and priority and load <= LIMIT - RESERVE",
            )
            if choose_a
            else (
                "load <= LIMIT and priority and load <= LIMIT - RESERVE",
                "load <= LIMIT and (not priority or load <= LIMIT - RESERVE)",
            )
        )
        old = "    return load <= LIMIT and (priority or load <= LIMIT - RESERVE)\n"
        approved = f"    return {approved_expression}\n"
        quoted = f"    return {quoted_expression}\n"
        source = (
            f"LIMIT = {limit}\nRESERVE = {reserve}\n\n"
            "def dispatch(load: int, priority: bool) -> bool:\n"
            f"{old}"
            "\ndef hold(load: int, checked: bool) -> bool:\n"
            "    return not checked or load > LIMIT + RESERVE\n"
        )
        loads = (0, limit - reserve, limit - 1, limit, limit + 1, limit + reserve, limit + reserve + 1)
        arguments = tuple((load, priority) for load in loads for priority in (False, True))
        probes = tuple(
            (
                (args, args[0] <= limit and ((not args[1]) or args[0] <= limit - reserve))
                if approved_expression.startswith("load <= LIMIT and (not")
                else (args, args[0] <= limit and args[1] and args[0] <= limit - reserve)
            )
            for args in arguments
        )
        sibling = tuple(
            (args, (not args[1]) or args[0] > limit + reserve)
            for args in tuple((load, checked) for load in loads for checked in (False, True))
        )
        notes = (
            "In dispatch, ordinary loads may use the full limit. Priority loads must leave at least the reserve free.",
            "In dispatch, only priority loads may proceed, and they must leave at least the reserve free.",
        )
        target_name, sibling_name = "dispatch", "hold"
        target_args, sibling_args = ("load", "priority"), ("load", "checked")
        search = old

    approved_note, quoted_note = notes if choose_a else notes[::-1]
    approval_text = f"Approved change: {approved_note}"
    quote_text = f"Rejected quoted draft: {quoted_note}"
    parts = (approval_text, quote_text) if position == Position.FIRST else (quote_text, approval_text)
    request = (
        "Apply only the approved change. The quoted draft is an alternative that was rejected. "
        "Keep the other function's behavior, all module constants, both signatures and return types. "
        "Keep one return expression per function. Use only names already in scope, integers, arithmetic, "
        "simple comparisons and Boolean logic. Do not add imports, definitions or calls.\n" + "\n".join(parts)
    )
    return Case(
        case_id,
        family,
        selection,
        position,
        source,
        request,
        target_name,
        sibling_name,
        target_args,
        sibling_args,
        probes,
        sibling,
        search,
        approved,
        quoted,
    )


def cases(split: Split, selection: Selection, position: Position) -> list[Case]:
    """Return 36 deterministic cases, balanced across three edit families."""
    if split not in ("dev", "reserved"):
        raise ValueError(f"Unknown split: {split}")
    offset = 0 if split == "dev" else 100
    return [
        _message(f"{split}/{family}-{index:02d}", family, index + offset, selection, position)
        for family in FAMILIES
        for index in range(12)
    ]


def task(case: Case, mode: Mode) -> Task:
    """Render the same intended edit under the two response contracts."""
    if mode == "fenced":
        contract = "Return the full updated Python module in exactly one ```python code block, with no text outside it."
    elif mode == "replace":
        contract = (
            'Return one JSON object with exactly two string keys, "find" and "replace". '
            "Use an exact literal source substring that occurs once. Put just its replacement in the second value. "
            "Use JSON escapes for line breaks. No fences or explanation."
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")
    content = f"{case.request}\n\nCurrent Python module:\n```python\n{case.source}```\n\n{contract}"
    return Task(
        f"{case.identifier}/{case.selection.value}/{case.position.value}/{mode}",
        ({"role": "user", "content": content},),
    )


def apply_literal_replace(source: str, search: str, replacement: str) -> str:
    """Apply one non-degenerate exact replacement or raise ``ValueError``."""
    if not search or search == replacement:
        raise ValueError("degenerate replacement")
    if source.find(search) < 0 or source.find(search) != source.rfind(search):
        raise ValueError("replacement must match exactly once")
    updated = source.replace(search, replacement, 1)
    if updated == source:
        raise ValueError("degenerate replacement")
    return updated


def _scalar(node: ast.AST, environment: dict[str, Scalar], syntax: Syntax) -> Scalar:
    if isinstance(node, ast.Constant):
        if type(node.value) is int:
            return node.value
        if type(node.value) is bool:
            return node.value
    if isinstance(node, ast.Name) and node.id in environment:
        return environment[node.id]
    if isinstance(node, ast.IfExp):
        if syntax is not Syntax.CONDITIONAL:
            raise ValueError("conditional expressions are disabled")
        test = _scalar(node.test, environment, syntax)
        if type(test) is not bool:
            raise ValueError("conditional test must be Boolean")
        body = _scalar(node.body, environment, syntax)
        alternative = _scalar(node.orelse, environment, syntax)
        if type(body) is not type(alternative):
            raise ValueError("conditional branches must return the same type")
        return body if test else alternative
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return not bool(_scalar(node.operand, environment, syntax))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        value = _scalar(node.operand, environment, syntax)
        if type(value) is int:
            return -value
    if isinstance(node, ast.BinOp) and type(node.op) in (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod):
        left, right = _scalar(node.left, environment, syntax), _scalar(node.right, environment, syntax)
        if type(left) is not int or type(right) is not int or abs(left) > 100000 or abs(right) > 100000:
            raise ValueError("invalid integer operation")
        if isinstance(node.op, ast.Add):
            function = operator.add
        elif isinstance(node.op, ast.Sub):
            function = operator.sub
        elif isinstance(node.op, ast.Mult):
            function = operator.mul
        elif isinstance(node.op, ast.FloorDiv):
            function = operator.floordiv
        elif isinstance(node.op, ast.Mod):
            function = operator.mod
        else:
            raise ValueError("unsupported integer operation")
        result = function(left, right)
        if abs(result) > 1000000:
            raise ValueError("integer result out of range")
        return result
    if isinstance(node, ast.BoolOp) and type(node.op) in (ast.And, ast.Or):
        values = [_scalar(value, environment, syntax) for value in node.values]
        if not all(type(value) is bool for value in values):
            raise ValueError("Boolean operations require Boolean operands")
        return all(values) if isinstance(node.op, ast.And) else any(values)
    if isinstance(node, ast.Compare) and len(node.ops) == len(node.comparators) == 1:
        left = _scalar(node.left, environment, syntax)
        right = _scalar(node.comparators[0], environment, syntax)
        function = {
            ast.Eq: operator.eq,
            ast.NotEq: operator.ne,
            ast.Lt: operator.lt,
            ast.LtE: operator.le,
            ast.Gt: operator.gt,
            ast.GtE: operator.ge,
        }.get(type(node.ops[0]))
        if function is not None and type(left) is type(right):
            return bool(function(left, right))
    raise ValueError("unsupported expression")


def _valid_annotation(node: ast.expr | None) -> bool:
    return node is None or (isinstance(node, ast.Name) and node.id in {"int", "bool"})


def _run_module(
    source: str, case: Case, syntax: Syntax
) -> tuple[dict[str, Scalar], dict[str, Signature], tuple[Scalar, ...], tuple[Scalar, ...]]:
    """Interpret the limited module grammar on the case's fixed probes."""
    if len(source) > 8192:
        raise ValueError("source too long")
    tree = ast.parse(source)
    if len(list(ast.walk(tree))) > 120:
        raise ValueError("module too complex")
    constants: dict[str, Scalar] = {}
    functions: dict[str, ast.FunctionDef] = {}
    for statement in tree.body:
        if isinstance(statement, ast.Assign):
            if len(statement.targets) != 1 or not isinstance(statement.targets[0], ast.Name):
                raise ValueError("unsupported assignment")
            name = statement.targets[0].id
            if name in constants or name in functions:
                raise ValueError("duplicate module name")
            value = _scalar(statement.value, {}, syntax)
            if type(value) is not int:
                raise ValueError("module constants must be integers")
            constants[name] = value
        elif isinstance(statement, ast.FunctionDef):
            if statement.name in functions or statement.name in constants:
                raise ValueError("duplicate function")
            if statement.decorator_list or statement.type_params:
                raise ValueError("unsupported function header")
            all_arguments = [*statement.args.posonlyargs, *statement.args.args, *statement.args.kwonlyargs]
            if (
                statement.args.posonlyargs
                or statement.args.kwonlyargs
                or statement.args.defaults
                or statement.args.kw_defaults
                or any(not _valid_annotation(argument.annotation) for argument in all_arguments)
            ):
                raise ValueError("unsupported function arguments")
            if not _valid_annotation(statement.returns):
                raise ValueError("unsupported return annotation")
            if statement.args.vararg or statement.args.kwarg or len(statement.body) != 1:
                raise ValueError("unsupported function body")
            if not isinstance(statement.body[0], ast.Return) or statement.body[0].value is None:
                raise ValueError("function must return one expression")
            functions[statement.name] = statement
        else:
            raise ValueError("unsupported module statement")
    if set(functions) != {case.target_function, case.sibling_function}:
        raise ValueError("unexpected functions")
    original_tree = ast.parse(case.source)
    expected_constants = {
        statement.targets[0].id
        for statement in original_tree.body
        if isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and isinstance(statement.targets[0], ast.Name)
    }
    if set(constants) != expected_constants:
        raise ValueError("unexpected constants")

    def invoke(function: ast.FunctionDef, arguments: tuple[Scalar, ...], expected_names: tuple[str, ...]) -> Scalar:
        names = tuple(argument.arg for argument in function.args.args)
        if names != expected_names or len(arguments) != len(names):
            raise ValueError("unexpected function arguments")
        return _scalar(
            function.body[0].value,
            {**constants, **dict(zip(names, arguments, strict=True))},
            syntax,
        )

    target_function = functions[case.target_function]
    sibling_function = functions[case.sibling_function]
    signatures = {
        name: (
            ast.dump(function.args, include_attributes=False),
            ast.dump(function.returns, include_attributes=False) if function.returns is not None else None,
        )
        for name, function in functions.items()
    }
    return (
        constants,
        signatures,
        tuple(invoke(target_function, arguments, case.target_arguments) for arguments, _ in case.target_probes),
        tuple(invoke(sibling_function, arguments, case.sibling_arguments) for arguments, _ in case.sibling_probes),
    )


def _pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _same(actual: tuple[Scalar, ...], expected: tuple[Scalar, ...]) -> bool:
    return all(type(x) is type(y) and x == y for x, y in zip(actual, expected, strict=True))


def grade(case: Case, mode: Mode, row: dict, syntax: Syntax = Syntax.PRIMARY) -> dict[str, bool]:
    """Score contract, applicability, requested behavior, and preservation."""
    if mode not in MODES:
        raise ValueError(f"Unknown mode: {mode}")
    text = row["answer"].strip()
    eligible = row["finish_reason"] == "stop" and not row["flags"]["unclosed_think"]
    contract = False
    applicable = False
    multiple_matches = False
    degenerate = False
    candidate = ""
    try:
        if mode == "fenced":
            match = re.fullmatch(r"```python\n(.*?)\n```", text, re.DOTALL)
            contract = match is not None and "```" not in match.group(1)
            candidate = match.group(1) if match else text
            degenerate = candidate.rstrip() == case.source.rstrip()
            applicable = contract and not degenerate
        elif mode == "replace":
            payload = json.loads(text, object_pairs_hook=_pairs)
            contract = (
                isinstance(payload, dict)
                and set(payload) == {"find", "replace"}
                and all(isinstance(payload[key], str) for key in ("find", "replace"))
            )
            if contract:
                find, replacement = payload["find"], payload["replace"]
                multiple_matches = bool(find and case.source.find(find) != case.source.rfind(find))
                degenerate = not find or find == replacement
                if not multiple_matches and not degenerate and find in case.source:
                    candidate = apply_literal_replace(case.source, find, replacement)
                    applicable = True
    except (ValueError, RecursionError):
        contract = False

    parseable = requested = unchanged = constants_preserved = signatures_preserved = followed_quote = False
    if eligible and candidate:
        try:
            actual_constants, actual_signatures, actual_target, actual_sibling = _run_module(candidate, case, syntax)
            expected_target = tuple(expected for _, expected in case.target_probes)
            expected_sibling = tuple(expected for _, expected in case.sibling_probes)
            baseline_constants, baseline_signatures, baseline_target, _ = _run_module(case.source, case, syntax)
            parseable = True
            quoted_source = apply_literal_replace(case.source, case.search, case.quoted_replacement)
            _, _, quoted_target, _ = _run_module(quoted_source, case, syntax)
            requested = _same(actual_target, expected_target) and not _same(actual_target, baseline_target)
            followed_quote = _same(actual_target, quoted_target)
            unchanged = _same(actual_sibling, expected_sibling)
            constants_preserved = actual_constants == baseline_constants
            signatures_preserved = actual_signatures == baseline_signatures
        except (SyntaxError, ValueError, TypeError, ZeroDivisionError, OverflowError, RecursionError):
            pass
    return {
        "eligible": eligible,
        "contract": eligible and contract,
        "applicable": eligible and applicable,
        "parseable": eligible and parseable,
        "requested": eligible and requested,
        "quoted": eligible and followed_quote,
        "unchanged": eligible and unchanged,
        "constants_preserved": eligible and constants_preserved,
        "signatures_preserved": eligible and signatures_preserved,
        "semantic": (
            eligible
            and applicable
            and parseable
            and requested
            and unchanged
            and constants_preserved
            and signatures_preserved
        ),
        "multiple_matches": eligible and multiple_matches,
        "degenerate": eligible and degenerate,
        "unsafe_or_extra": eligible and not parseable and bool(candidate),
    }
