# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic workflow population, holdouts and TaskCompendium lowering."""

import hashlib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from enum import StrEnum
from itertools import combinations, product
from random import Random

from rolloutengine.engine import RolloutEngine
from rolloutengine.harness.festival.attendance import ATTENDANCE, Record
from rolloutengine.harness.festival.runtime import INTERFACE, FestivalProvider, Ledgers
from rolloutengine.harness.festival.services import SERVICES
from rolloutengine.harness.office.desk import INTERFACE as DESK_INTERFACE
from rolloutengine.harness.office.desk import DeskProvider
from rolloutengine.harness.office.ecosystems import INTERFACE as SERVICES_INTERFACE
from rolloutengine.harness.office.ecosystems import ServiceProvider
from rolloutengine.harness.office.runtime import INTERFACE as OFFICE_INTERFACE
from rolloutengine.harness.office.runtime import OfficeProvider
from rolloutengine.harness.office.shop import INTERFACE as SHOP_INTERFACE
from rolloutengine.harness.office.shop import ShopProvider
from rolloutengine.harness.shell import ShellHarness, StateToolProvider
from rolloutengine.harness.workspaces import INTERFACE as WORKSPACE_INTERFACE
from rolloutengine.harness.workspaces import WorkspaceProvider
from rolloutengine.models import RolloutLimits, TaskRolloutSpec, TraceMode
from shellbox.context import ShellboxContext
from taskcompendium.grader import verifyit_package
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    PlainText,
    ProviderRequirement,
    Source,
    TaskSpec,
    TextMessage,
)
from verifyit.json_comparison import NumericTypePolicy
from verifyit.spec import StructuredExactSpec

from . import reference
from .reference import Coverage
from .transfer import Case

HARNESS = "festival"
UNSEEN = frozenset({"classes", "media", "parking"})
TARGETS = ("East", "West")
VERSION = "festival-v3"
UNSEEN_RULES = {Coverage.PAIRED, Coverage.CASCADE}
# Small changes in attendance can already be covered by stock on hand.
USES_EXISTING = {"buy_fruit", "order_shirts", "paint_bays", "extend_seating", "set_fountains", "rent_receivers"}


TIERED = {"book_hall", "reserve_bank", "license_stream", "reserve_lot"}
EXACT_QUANTITIES = {
    "pack_lunches",
    "buy_fruit",
    "issue_transfers",
    "print_guides",
    "extend_seating",
    "rent_receivers",
    "pair_headsets",
    "check_coats",
    "seal_wristbands",
    "collect_deposit",
    "order_shirts",
    "assemble_bags",
    "apply_discount",
    "archive_photos",
}


# Group operations by the calculation the solver has to perform. Deliberately
# ignore different names, units and resulting automatic inventory adjustments.
EQUIVALENT = {
    action: group[0]
    for group in (
        ("redeem_vouchers", "check_in"),
        ("remove_absentees", "check_out", "drop_enrollments"),
        ("mobilize_crews", "relocate_annex"),
        ("bake_trays", "lay_tables", "cut_badges", "charge_cases"),
        ("print_guides", "pair_headsets"),
        ("extend_seating", "rent_receivers"),
        ("seal_wristbands", "check_coats"),
        ("license_stream", "reserve_bank"),
        ("bundle_hangers", "book_booths"),
    )
    for action in group
}


class Split(StrEnum):
    TRAIN = "train"
    APPLICATION = "application"
    FAMILY = "family"
    BOTH = "both"
    TRANSFER = "transfer"


@dataclass(frozen=True)
class Goal:
    app: str
    action: str


@dataclass(frozen=True)
class Workflow:
    update: Goal
    orders: tuple[Goal, Goal]
    coverage: Coverage

    @property
    def signature(self) -> tuple[str, ...]:
        """Ignore fixture values, group-selection rule and service order when counting workflows."""
        return tuple(sorted(goal.action for goal in (self.update, *self.orders)))

    @property
    def decision(self) -> tuple[str, ...]:
        """Ignore which app provides an equivalent operation, even for ordered requests."""
        return (self.coverage.value, *sorted(EQUIVALENT.get(action, action) for action in self.signature))

    @property
    def identity(self) -> str:
        return ".".join((VERSION, self.coverage, *self.signature))

    @property
    def split(self) -> Split:
        new_app = any(goal.app in UNSEEN for goal in (self.update, *self.orders))
        if self.coverage in UNSEEN_RULES:
            return Split.BOTH if new_app else Split.FAMILY
        return Split.APPLICATION if new_app else Split.TRAIN

    def initial(self) -> Ledgers:
        rng = Random(self.identity)
        source = self.update.app
        provision = [order.app for order in self.orders]
        candidates = sorted(set(SERVICES) - set(provision) - UNSEEN)
        provision.append(rng.choice(candidates))
        rng.shuffle(provision)
        # Capacity thresholds can hide a wrong headcount. Keep one fixture for this
        # workflow where both stale counts and every alternative rule affect an order.
        for _ in range(1000):
            state = Ledgers(
                attendance={source: ATTENDANCE[source].records(rng)},
                services={app: SERVICES[app].initialize(rng) for app in provision},
            )
            if self.distinguishes_counts(state):
                return state
        raise ValueError(f"No discriminating fixture for {self.identity}")

    @property
    def rule_key(self) -> str:
        if self.coverage == Coverage.CASCADE:
            return f"after_{self.orders[0].action}"
        return self.coverage.value

    def changes(
        self, state: Ledgers, rule: Coverage, demand: tuple[int, int]
    ) -> tuple[reference.Change, reference.Change]:
        first, second = self.orders
        left, right = demand
        initial = state.services[first.app]
        change = reference.service(first.action, left, initial)
        if rule == Coverage.CASCADE:
            right = reference.capacity(first.action, initial | change.expected)
        return change, reference.service(second.action, right, state.services[second.app])

    def distinguishes_counts(self, state: Ledgers) -> bool:
        groups = state.attendance[self.update.app]
        before = [groups[group]["headcount"] for group in TARGETS]
        after = [reference.attendance(self.update.action, groups[group]).expected["headcount"] for group in TARGETS]

        def orders(rule: Coverage, demand: tuple[int, int]) -> tuple[Record, ...]:
            return tuple(change.arguments for change in self.changes(state, rule, demand))

        demand = self.coverage.demand(sum(before), *after)
        target = orders(self.coverage, demand)
        stale = (
            (demand[0], sum(before)) if self.coverage == Coverage.DELTA else self.coverage.demand(sum(before), *before)
        )
        if orders(self.coverage, stale) == target:
            return False
        for rule in Coverage:
            if rule == self.coverage or (rule == Coverage.CASCADE and self.orders[0].action not in reference.CAPACITY):
                continue
            if orders(rule, rule.demand(sum(before), *after)) == target:
                return False
        return True

    def expected(self, initial: Ledgers) -> Ledgers:
        result = initial.model_copy(deep=True)
        groups = result.attendance[self.update.app]
        previous = sum(groups[group]["headcount"] for group in TARGETS)
        for group in TARGETS:
            groups[group].update(reference.attendance(self.update.action, groups[group]).expected)
        demand = self.coverage.demand(previous, groups["East"]["headcount"], groups["West"]["headcount"])
        for goal, change in zip(self.orders, self.changes(initial, self.coverage, demand), strict=True):
            result.services[goal.app].update(change.expected)
        return result

    def task(self, language: Mapping[str, str]) -> TaskSpec:
        """Compose reviewed teacher outputs verbatim. Missing language is a hard error."""
        keys = ("scope", self.update.action, self.rule_key, *(order.action for order in self.orders))
        text = " ".join(language[key] for key in keys)
        initial = self.initial()
        return state_task(
            self.identity,
            text,
            INTERFACE,
            FestivalProvider(),
            initial.model_dump(mode="json"),
            self.expected(initial).model_dump(mode="json"),
            {
                "split": self.split.value,
                "coverage": self.coverage.value,
                "source_app": self.update.app,
                "service_a": self.orders[0].app,
                "service_b": self.orders[1].app,
            },
        )


def transfer_task(case: Case, text: str) -> TaskSpec:
    return state_task(
        f"{VERSION}.{case.key}",
        text,
        WORKSPACE_INTERFACE,
        WorkspaceProvider(),
        case.initial.model_dump(mode="json"),
        case.target.model_dump(mode="json"),
        {"split": Split.TRANSFER.value, "source_app": case.initial.kind},
    )


def state_task(
    identity: str,
    text: str,
    interface: str,
    provider: StateToolProvider,
    initial: dict,
    expected: dict,
    labels: dict[str, str],
    *,
    dataset: str = "festival",
    version: str = VERSION,
) -> TaskSpec:
    """Grade every record against the desired state after the tool session ends."""
    requirement = ProviderRequirement(action_interface=interface, initial_state=initial)
    return TaskSpec(
        id=identity,
        tags=("agentic",),
        context=ConversationInput(events=(TextMessage(role="user", content=text),)),
        environment_requirements=EnvironmentRequirements(tool_providers={"festival": requirement}),
        interaction_tools=provider.tools(requirement),
        answer_type=AnswerType.STATE,
        answer_format=PlainText(),
        grader=verifyit_package(StructuredExactSpec(expected, numeric_types=NumericTypePolicy.STRICT)).grader,
        source=Source(
            dataset=dataset,
            revision=hashlib.sha256(text.encode()).hexdigest(),
            row=identity,
            importer_revision=version,
        ),
        labels=labels,
    )


def _candidates() -> Iterator[tuple[Goal, Goal, Goal]]:
    for app, attendance in ATTENDANCE.items():
        for left, right in combinations(SERVICES, 2):
            for update, first, second in product(attendance.actions, SERVICES[left].actions, SERVICES[right].actions):
                # A pair of tier selections can mask multiple different demand rules.
                if first.__name__ in TIERED and second.__name__ in TIERED:
                    continue
                yield Goal(app, update.__name__), Goal(left, first.__name__), Goal(right, second.__name__)


def workflows() -> Iterator[Workflow]:
    """Use each action set and each decision pattern at most once across all splits."""
    # Shuffle the domain combinations so the first app in registry order doesn't
    # claim every decision that several apps can implement.
    candidates = list(_candidates())
    rng = Random(VERSION)
    rng.shuffle(candidates)
    seen = set()
    for update, first, second in candidates:
        if rng.randrange(2):
            first, second = second, first
        rules = [Coverage.LARGER, Coverage.GAP, Coverage.PAIRED, Coverage.REGIONAL]
        if first.action not in USES_EXISTING:
            rules.append(Coverage.DELTA)
        if first.action not in reference.CAPACITY:
            rules.append(Coverage.COMBINED)
        rng.shuffle(rules)
        # Tiered or rounded second orders can mask an incorrect capacity.
        if first.action in reference.CAPACITY and second.action in EXACT_QUANTITIES:
            rules.insert(rng.choice([0, len(rules)]), Coverage.CASCADE)
        for rule in rules:
            flow = Workflow(update, (first, second), rule)
            if flow.decision not in seen:
                seen.add(flow.decision)
                yield flow
                break


def rollout(task: TaskSpec, trace: TraceMode) -> TaskRolloutSpec:
    return TaskRolloutSpec(
        task=task,
        harness=HARNESS,
        task_machine=None,
        verifier_machine=None,
        trace=trace,
        limits=RolloutLimits(
            max_turns=16,
            # The engine charges the full prefix again at each tool turn.
            max_total_tokens=65536,
            model_turn_timeout=120,
            tool_turn_timeout=5,
            total_turn_timeout=None,
            attempt_timeout=600,
            verifier_timeout=5,
            cleanup_timeout=5,
        ),
    )


def engine() -> RolloutEngine:
    """Create the host-only engine used by both validation and model evaluation."""
    harness = ShellHarness(
        command_timeout=None,
        tools={
            INTERFACE: FestivalProvider(),
            WORKSPACE_INTERFACE: WorkspaceProvider(),
            OFFICE_INTERFACE: OfficeProvider(),
            DESK_INTERFACE: DeskProvider(),
            SERVICES_INTERFACE: ServiceProvider(),
            SHOP_INTERFACE: ShopProvider(),
        },
    )
    return RolloutEngine(ShellboxContext(), {HARNESS: harness})
