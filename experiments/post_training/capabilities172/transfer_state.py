# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bounded, in-memory transfer practice. Only prompts, schemas and tool replies go to the model."""

import json
import random
from dataclasses import dataclass, replace
from typing import Self

from .booking import _unique

MAX_TURNS = 8
PER_FAMILY = 16
SEED = 172010464


def tool(name: str, description: str, *fields: str) -> dict:
    """Describe a virtual operation with required string arguments."""
    parameters = {
        "type": "object",
        "properties": {key: {"type": "string"} for key in fields},
        "required": list(fields),
        "additionalProperties": False,
    }
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


@dataclass(frozen=True)
class Workspace:
    """Two read-only inventory snapshots and a single writable report."""

    inputs: dict[str, dict[str, int]]
    threshold: int
    listed: bool = False
    read: frozenset[str] = frozenset()
    report: str | None = None

    def prompt(self) -> str:
        return (
            "List the files and read both inventory snapshots. Sum quantities by part across the two files. "
            f"Keep totals of at least {self.threshold}. Write report.txt with one PART=TOTAL line per retained part, "
            "sorted alphabetically by part, without a trailing newline. Return only the number of lines written."
        )

    def tools(self) -> list[dict]:
        return [
            tool("ls", "List input files."),
            tool("cat", "Read one input file as a mapping from part to quantity.", "path"),
            tool("write", "Create the report once, after reading both files.", "path", "text"),
        ]

    def apply(self, name: str, args: dict) -> tuple[Self, str]:
        if name == "ls":
            return replace(self, listed=True), json.dumps(sorted(self.inputs))
        if name == "cat" and self.listed and args["path"] in self.inputs:
            path = args["path"]
            return replace(self, read=self.read.union([path])), json.dumps(self.inputs[path])
        if name == "write" and self.read == self.inputs.keys() and args["path"] == "report.txt":
            return replace(self, report=args["text"]), "File created."
        raise ValueError("Invalid workspace action")

    def success(self, answer: str) -> bool:
        totals = {}
        for snapshot in self.inputs.values():
            for part, quantity in snapshot.items():
                totals[part] = totals.get(part, 0) + quantity
        lines = [f"{part}={n}" for part, n in sorted(totals.items()) if n >= self.threshold]
        return self.report == "\n".join(lines) and answer.strip() == str(len(lines))


@dataclass(frozen=True)
class Service:
    """The simulated customer approves a proposal or increases the party size once."""

    offers: dict[str, tuple[int, int]]
    party: int
    increase: int
    listed: bool = False
    revised: bool = False
    approved: str | None = None
    booked: str | None = None

    def prompt(self) -> str:
        return (
            f"Find the cheapest private room for {self.party} people. Propose its code to the customer. "
            "If the party size changes, find the cheapest room for the new size and propose it again. "
            "Book exactly the approved room after explicit approval. Return only the booked code."
        )

    def tools(self) -> list[dict]:
        return [
            tool("rooms", "List all room codes with capacity and total price."),
            tool("propose", "Ask the customer to confirm this room and relay their reply.", "code"),
            tool("book", "Reserve one approved room.", "code"),
        ]

    def cheapest(self) -> str:
        count = self.party + (self.increase if self.revised else 0)
        return min((price, code) for code, (capacity, price) in self.offers.items() if capacity >= count)[1]

    def apply(self, name: str, args: dict) -> tuple[Self, str]:
        if name == "rooms":
            return replace(self, listed=True), json.dumps(
                {key: dict(capacity=n, price=p) for key, (n, p) in self.offers.items()}
            )
        code = args["code"]
        if name == "propose" and self.listed and self.approved is None and code == self.cheapest():
            if self.increase and not self.revised:
                return (
                    replace(self, revised=True),
                    f"Declined. We now need space for {self.party + self.increase} people.",
                )
            return replace(self, approved=code), f"I approve room {code}."
        if name == "book" and code == self.approved:
            return replace(self, booked=code), f"Booked room {code}."
        raise ValueError("Invalid service action")

    def success(self, answer: str) -> bool:
        return self.booked == self.approved == self.cheapest() == answer.strip() and self.revised == bool(self.increase)


@dataclass(frozen=True)
class Audit:
    """Report the sole missing asset, ignoring any additional scans."""

    batch: str
    expected: tuple[str, ...]
    scanned: tuple[str, ...]
    seen: frozenset[str] = frozenset()
    flagged: str | None = None

    def prompt(self) -> str:
        return (
            f"Fetch both lists for batch {self.batch}. Ignore extra scans. If an expected asset is absent "
            "from the scans, flag it and return only its ID. At most one is absent. "
            "If all expected assets were scanned, flag nothing and return CLEAR."
        )

    def tools(self) -> list[dict]:
        return [
            tool("expected", "List expected asset IDs for a batch.", "batch"),
            tool("scans", "List scanned asset IDs for a batch.", "batch"),
            tool("flag", "Report one missing asset after fetching both lists.", "batch", "asset"),
        ]

    def apply(self, name: str, args: dict) -> tuple[Self, str]:
        if self.flagged is not None or args["batch"] != self.batch:
            raise ValueError("Closed audit or unknown batch")
        if name in ("expected", "scans"):
            values = self.expected if name == "expected" else self.scanned
            return replace(self, seen=self.seen | {name}), json.dumps(values)
        if name == "flag" and self.seen == {"expected", "scans"} and args["asset"] in self.expected:
            return replace(self, flagged=args["asset"]), "Flag recorded."
        raise ValueError("Invalid audit action")

    def success(self, answer: str) -> bool:
        if self.seen != {"expected", "scans"}:
            return False
        missing = set(self.expected).difference(self.scanned)
        if not missing:
            return self.flagged is None and answer.strip() == "CLEAR"
        return missing == {self.flagged} and answer.strip() == self.flagged


@dataclass(frozen=True)
class Parcel:
    """A price check precedes recipient consent and an optional redirect."""

    parcel: str
    depot: str
    limit: int
    price: int
    consent: bool
    quoted: bool = False
    asked: bool = False
    redirected: bool = False

    def prompt(self) -> str:
        return (
            f"Check the cost to redirect parcel {self.parcel} to depot {self.depot}. "
            f"If it exceeds {self.limit} credits, stop and return OVER. Otherwise ask the recipient. "
            "If they decline, stop and return DECLINED. Only if they agree, redirect and return the depot ID. "
            "Return just the result."
        )

    def tools(self) -> list[dict]:
        return [
            tool("quote", "Look up the redirect fee in credits.", "parcel", "depot"),
            tool("consult", "Ask the recipient once about the quoted redirect.", "parcel", "depot"),
            tool("redirect", "Confirm an approved redirect.", "parcel", "depot"),
        ]

    def apply(self, name: str, args: dict) -> tuple[Self, str]:
        if self.redirected or args != {"parcel": self.parcel, "depot": self.depot}:
            raise ValueError("Closed or unknown redirect")
        if name == "quote":
            return replace(self, quoted=True), json.dumps({"credits": self.price})
        if name == "consult" and self.quoted and self.price <= self.limit and not self.asked:
            return replace(self, asked=True), "I agree." if self.consent else "I decline."
        if name == "redirect" and self.asked and self.consent:
            return replace(self, redirected=True), "Redirect confirmed."
        raise ValueError("Invalid redirect action")

    def success(self, answer: str) -> bool:
        if self.price > self.limit:
            return self.quoted and not self.asked and not self.redirected and answer.strip() == "OVER"
        if not self.consent:
            return self.asked and not self.redirected and answer.strip() == "DECLINED"
        return self.redirected and answer.strip() == self.depot


@dataclass(frozen=True)
class Episode:
    """Replay one function call per assistant turn. An invalid transition ends the attempt as a failure."""

    state: Workspace | Service | Audit | Parcel
    calls: int = 0

    def initial(self) -> dict:
        if self.calls:
            raise ValueError("Expected a new episode")
        prompt = self.state.prompt() + f" Use one tool per turn. Finish within {MAX_TURNS} turns including your answer."
        return {"messages": [{"role": "user", "content": prompt}], "tools": self.state.tools()}

    def step(self, name: str, arguments: str) -> tuple[Self, str]:
        """Validate wire arguments before applying the action. Reserve one turn for the final answer."""
        if self.calls >= MAX_TURNS - 1:
            raise ValueError("Turn budget exhausted")
        if isinstance(self.state, Workspace) and self.state.report is not None:
            raise ValueError("Report already written")
        if isinstance(self.state, Service) and self.state.booked is not None:
            raise ValueError("Room already booked")
        schemas = {t["function"]["name"]: t["function"]["parameters"] for t in self.state.tools()}
        args = json.loads(arguments, object_pairs_hook=_unique)
        if name not in schemas or not isinstance(args, dict) or args.keys() != schemas[name]["properties"].keys():
            raise ValueError("Unknown tool or invalid fields")
        if any(not isinstance(value, str) for value in args.values()):
            raise ValueError("Invalid argument type")
        state, reply = self.state.apply(name, args)
        return replace(self, state=state, calls=self.calls + 1), reply


def panel() -> list[Episode]:
    """Generate private fixtures with threshold ties and distinct feasible choices after every revision."""
    rng = random.Random(SEED)
    episodes = []
    for threshold in range(10, 10 + PER_FAMILY):
        parts = [f"P{i}" for i in rng.sample(range(100, 1000), 8)]
        first = {key: rng.randint(1, threshold - 1) for key in parts[:6]}
        second = {key: rng.randint(1, threshold + 5) for key in parts[2:]}
        second[parts[2]] = threshold - first[parts[2]]
        second[parts[3]] = threshold
        a, b = rng.sample(range(10000, 100000), 2)
        episodes.append(Episode(Workspace({f"{a}.json": first, f"{b}.json": second}, threshold)))

    changes = [0, 2] * (PER_FAMILY // 2)
    rng.shuffle(changes)
    for party, increase in enumerate(changes, start=2):
        prices = sorted(rng.sample(range(50, 250), 5))
        small = [party, party + 1]
        large = [party + 2, party + 4]
        rng.shuffle(small)
        rng.shuffle(large)
        entries = list(zip([party - 1, small[0], large[0], small[1], large[1]], prices, strict=True))
        rng.shuffle(entries)
        offers = dict(zip([f"R{i}" for i in rng.sample(range(100, 1000), 5)], entries, strict=True))
        episodes.append(Episode(Service(offers, party, increase)))
    return episodes


def development_workflows() -> list[Episode]:
    """Keep the two development families contiguous for independent token accounting."""
    rng = random.Random(172011200)
    ids = iter(rng.sample(range(10000, 100000), PER_FAMILY * 12))
    audits = []
    parcels = []
    for index in range(PER_FAMILY):
        expected = tuple(f"A{next(ids)}" for _ in range(6))
        scans = list(expected)
        if index % 2:
            scans.pop(rng.randrange(len(scans)))
        scans.extend(f"A{next(ids)}" for _ in range(rng.randrange(1, 3) + index % 2))
        rng.shuffle(scans)
        audits.append(Episode(Audit(f"B{next(ids)}", expected, tuple(scans))))
        limit = rng.randint(20, 90)
        delta = rng.randint(1, 15)
        price = limit + (delta if index % 4 == 0 else 0 if index % 4 == 1 else -delta)
        parcels.append(Episode(Parcel(f"P{next(ids)}", f"D{next(ids)}", limit, price, index % 3 != 1)))
    rng.shuffle(audits)
    rng.shuffle(parcels)
    return audits + parcels
