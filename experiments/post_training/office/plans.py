# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Original named business cases. Sample distinct operation sets before generating language."""

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, timedelta
from hashlib import sha256
from itertools import combinations, product
from random import Random

from rolloutengine.harness.office.contracts import Add, Case, Increase, Input, Office, Record, serial
from rolloutengine.harness.office.registry import OPERATIONS, SUITES, lookup

from experiments.post_training.festival.corpus import Split

VERSION = "office-v1"
UNSEEN = {"registration", "learning", "invoices"}
UNSEEN_FAMILIES = {
    "trip_cancellation",
    "hotel_relocation",
    "cancel_order",
    "delivery_damage",
    "store_collection",
    "project_suspension",
    "contract_signature",
    "client_handoff",
    "goods_receipt",
    "procurement_hold",
    "remote_transition",
    "staff_departure",
    "mentoring",
}
ANCHORS = {
    "hotel_relocation": {"switch_hotel"},
    "delivery_damage": {"pick_replacement"},
    "cancel_order": {"release_stock", "refund_items", "issue_store_credit"},
    "store_collection": {"hold_for_collection"},
    "client_handoff": {"transfer_account"},
    "contract_signature": {"record_signature"},
    "procurement_hold": {
        "hold_invoice",
        "suspend_supplier",
        "flag_supplier_review",
        "void_purchase_order",
        "withdraw_requisition",
    },
    "goods_receipt": {"record_goods_receipt"},
    "remote_transition": {"switch_to_remote_work"},
    "staff_departure": {"record_departure"},
    "mentoring": {"copy_buddy_on_progress"},
    "accessible_travel": {
        "reserve_accessible_room",
        "book_airport_assistance",
        "order_accessible_van",
        "reserve_front_row",
    },
    "gift_order": {"issue_gift_receipt", "add_gift_wrap"},
}
FIRST = (
    "Amara Kenji Celia Owen Mira Rafael Nia Iris Theo Anika Pavel Tomas Sana Jun Bea Nico Mae Lena Ezra Amina "
    "Rohan Priya Felix Rosa Jasper Omar Eli Jae Morgan Leila Nadia Ada Simone Elena Luca Salma Petra Andre "
    "Sora Mina"
).split()
LAST = (
    "Chen Diaz Patel Khan Kim Tan Silva Bell Brooks Shaw Costa Hart Reed Ellis Olsen Tran Yang Lane Das Sato "
    "Shah Cohen Rivera Park Silva Price Singh Weber Okoro Soto Blake Ruiz Cruz Ko Ito Flores Ward Quinn Grant "
    "Moss"
).split()
ROLES = ("coordinator", "manager", "specialist", "finance_contact", "backup")
SUBJECTS = {
    "travel": (
        "Harbor Summit",
        "Open Cities Forum",
        "Bay Design Week",
        "Alpine Workshop",
        "North Star Expo",
        "Lake Tech Days",
    ),
    "orders": ("Alder Market", "River House", "Paper Finch", "Willow Goods", "Mosaic Lane", "Orchard Home"),
    "clients": ("Linden Studio", "Lark Media", "Signal Design", "Atlas Arts", "Ember Works", "Violet Press"),
    "onboarding": ("Orion Team", "Atlas Team", "Vega Team", "Cobalt Team", "Rainier Team", "Nova Team"),
    "procurement": ("Elm Supply", "Arc Office", "Crown Industrial", "Conifer Trading", "Mica Works", "Maple Wholesale"),
}


@dataclass(frozen=True)
class Plan:
    suite: str
    family: str
    steps: tuple[str, ...]

    @property
    def key(self) -> str:
        return VERSION + "." + sha256(" ".join(sorted(self.steps)).encode()).hexdigest()[:16]

    @property
    def apps(self) -> set[str]:
        apps = set()
        for step in self.steps:
            app, op = OPERATIONS[step]
            apps.add(app)
            for inp in op.inputs.values():
                if "." in inp.field and not inp.field.startswith("team."):
                    apps.add(inp.field.split(".")[0])
        return apps

    @property
    def ordered(self) -> bool:
        return any(any(v not in {"booked", "ticketed"} for v in OPERATIONS[s][1].requires.values()) for s in self.steps)

    @property
    def split(self) -> Split:
        withheld = bool(self.apps & UNSEEN)
        if self.family in UNSEEN_FAMILIES:
            return Split.BOTH if withheld else Split.FAMILY
        return Split.APPLICATION if withheld else Split.TRAIN

    @property
    def available(self) -> tuple[str, ...]:
        return tuple(app for app in SUITES[self.suite].APPS if app not in UNSEEN or app in self.apps)

    def fixture(self) -> tuple[Office, str]:
        """Balance both names across both subjects so frequency cannot reveal the requested case."""
        rng = Random(self.key)
        first, other, _, *staff = rng.sample(FIRST, 8)
        surname, _, *team = rng.sample(sorted(set(LAST)), 7)
        names = [f"{first} {surname}", f"{first} {surname}", f"{other} {surname}", f"{other} {surname}"]
        subjects = rng.sample(SUBJECTS[self.suite], 3)
        roles = dict(zip(ROLES, [f"{a} {b}" for a, b in zip(staff, team, strict=True)], strict=True))
        ledger = Office(cases={}, records={})
        order = list(range(len(names)))
        rng.shuffle(order)
        case_ids = rng.sample(range(10000, 99999), len(names))
        selected = ""
        for i in order:
            key = f"C-{case_ids[i]}"
            if i == 0:
                selected = key
            day = date(2027, 1, 11) + timedelta(days=rng.randrange(64))
            case = Case(contact=names[i], subject=subjects[i % 2], date=day.isoformat(), directory=roles, links={})
            records = SUITES[self.suite].records(rng, case)
            for app in self.available:
                rid = serial(rng, app[:3].upper() + key[-5:])
                if rid in ledger.records:
                    raise ValueError("Duplicate record")
                case.links[app] = rid
                ledger.records[rid] = records[app]
            ledger.cases[key] = case
        if len(ledger.cases) != len(names):
            raise ValueError("Duplicate case")
        return ledger, selected


def required(record: Record, case: Case, state: Office, field: str, value: str | int) -> bool:
    target = case.directory[value[5:]] if isinstance(value, str) and value.startswith("team.") else value
    return lookup(field, state, case, record) == target


class MissingPrerequisite(ValueError):
    pass


def outcome(plan: Plan, state: Office, key: str) -> Office:
    """Resolve final facts directly from the order and linked records, without running tools."""
    expected = state.model_copy(deep=True)
    case = expected.cases[key]
    for name in plan.steps:
        app, op = OPERATIONS[name]
        rid = case.links[app]
        record = expected.records[rid]
        if not all(required(record, case, expected, k, v) for k, v in op.requires.items()):
            raise MissingPrerequisite(f"Unsatisfied prerequisites for {name}")
        params = {k: lookup(v.field, expected, case, record) for k, v in op.inputs.items()}
        changes: Record = {}
        for k, v in op.changes.items():
            if isinstance(v, Increase):
                changes[k] = int(record[k]) + v.sign * int(record[v.field])
            elif isinstance(v, Add):
                base = record[k]
                item = params[k] if isinstance(v.value, Input) else v.value
                if not isinstance(base, list) or not isinstance(item, str):
                    raise TypeError(k)
                changes[k] = [*base, item]
            else:
                changes[k] = params[k] if isinstance(v, Input) else v
        if not any(record.get(k) != v for k, v in changes.items()):
            raise ValueError(f"Redundant operation {name}")
        record.update(changes)
    return expected


def candidates() -> Iterator[Plan]:
    """Exclude partial chains with unmet dependencies before considering a request."""
    seen = set()
    for suite, module in SUITES.items():
        for family, menus in module.PLANS.items():
            for width in range(1, len(menus) + 1):
                for subset in combinations(menus, width):
                    for selection in product(*(s.split() for s in subset)):
                        steps = tuple(step for block in selection for step in block.split("+"))
                        if len(steps) < 2 or tuple(sorted(steps)) in seen:
                            continue
                        if family in ANCHORS and ANCHORS[family].isdisjoint(steps):
                            continue
                        writes = set()
                        for name in steps:
                            app, op = OPERATIONS[name]
                            dependencies = {
                                key if "." in key else app + "." + key
                                for key, value in op.requires.items()
                                if value not in {"booked", "ticketed"}
                            }
                            if not dependencies <= writes:
                                break
                            writes.update(app + "." + field for field in op.changes)
                        else:
                            seen.add(tuple(sorted(steps)))
                            yield Plan(suite, family, steps)


def plans() -> list[Plan]:
    result = list(candidates())
    Random(VERSION).shuffle(result)
    # Distribute early batches across domains and prioritize linked decisions.
    counts = Counter(p.family for p in result)
    return sorted(result, key=lambda p: counts[p.family] > 500)
