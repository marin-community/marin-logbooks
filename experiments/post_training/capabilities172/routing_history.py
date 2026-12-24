# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Generated dispatch histories for testing stale-note handling without arithmetic."""

import json
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Literal

Split = Literal["dev", "reserved"]
Message = dict[str, str]
ManifestFields = dict[str, int | str]


class RestoredField(StrEnum):
    """The field that the final request returns to its opening value."""

    DESTINATION = "destination"
    TIME_SLOT = "time_slot"


class QuoteIdentity(StrEnum):
    """Which earlier, superseded manifest the final user quotes."""

    OPENING = "opening"
    REVISION = "revision"


@dataclass(frozen=True)
class Manifest:
    """A practical transfer ticket with no derived fields."""

    manifest_id: str
    units: int
    destination: str
    time_slot: str
    contact: str


@dataclass(frozen=True)
class Task:
    """One generated conversation and its target and exact-copy alternatives."""

    identifier: str
    branch: str
    messages: tuple[Message, ...]
    answer: Manifest
    foils: dict[str, Manifest]
    restore_field: RestoredField | None = None
    kept_field: RestoredField | None = None


@dataclass(frozen=True)
class Case:
    """Six matched views of one history, with balanced restoration and quote factors."""

    identifier: str
    setting: str
    historical_quantity: int
    reference_quantity: int
    authorization_cards: tuple[tuple[str, int], ...]
    reference_card: str
    restored_field: RestoredField
    quote_identity: QuoteIdentity
    decoy_reversed: bool
    tasks: dict[str, Task]


@dataclass(frozen=True)
class Score:
    """Strict completion and field-level matches for a visible answer."""

    parseable: bool
    strict: bool
    manifest_id: bool
    units: bool
    destination: bool
    time_slot: bool
    contact: bool
    kept: bool
    restored: bool
    preserved: bool
    complete: bool
    foils: dict[str, bool]


@dataclass(frozen=True)
class _Setting:
    key: str
    context: str
    unit: str


_SETTINGS = (
    _Setting("archive", "county archive relocation", "cartons"),
    _Setting("watershed", "watershed sampling supply transfer", "sample kits"),
    _Setting("theatre", "civic theatre repair dispatch", "parts cases"),
    _Setting("nursery", "urban tree nursery distribution", "seedling trays"),
)
_OUTPUT = (
    "Return only a JSON object with exactly manifest_id, units, destination, time_slot, and contact. "
    "Units is an integer; the other values are strings."
)


def _updated_messages(
    history: tuple[Message, ...],
    quote: str,
    restoration: str,
    contact: str,
    quantity_instruction: str,
    include_quote: bool,
) -> tuple[Message, ...]:
    content = " ".join(
        part
        for part in (
            quote if include_quote else "",
            quantity_instruction,
            restoration,
            f"Change the receiving contact to {contact}.",
            "Keep every other field at its latest confirmed value.",
            _OUTPUT,
        )
        if part
    )
    return (*history, {"role": "user", "content": content})


def cases(split: Split) -> list[Case]:
    """Create 96 disjoint cases for development or later reserved transfer.

    Each history has an opening manifest, two confirmed revisions, and six final
    requests. The answer quantity is available either literally or through a
    named authorization card, never in a previous assistant manifest. Final
    requests also update the contact and either restore the destination or the
    time slot to its opening value while keeping the other field at its latest
    confirmed value. The quoted note is explicitly obsolete and balanced between
    the opening and first revised manifests.
    """
    if split not in ("dev", "reserved"):
        raise ValueError(f"Unknown split: {split}")

    result = []
    split_index = 0 if split == "dev" else 1
    for index in range(96):
        setting = _SETTINGS[index % len(_SETTINGS)]
        cell = index // len(_SETTINGS)
        manifest_id = f"{setting.key}-{split_index}-{index:03d}"
        historical_quantity = (300 + split_index * 1000) + index
        middle_rank_is_high = (cell // 4 + cell // 2) % 2 == 1
        quantity_bands = (
            (10, 500 if middle_rank_is_high else 120, 700)
            if split == "dev"
            else (1010, 1450 if middle_rank_is_high else 1120, 1700)
        )
        target_rank = index % len(quantity_bands)
        reference_quantity = quantity_bands[target_rank] + index
        restored_field = RestoredField.DESTINATION if cell % 2 == 0 else RestoredField.TIME_SLOT
        quote_identity = QuoteIdentity.OPENING if cell // 2 % 2 == 0 else QuoteIdentity.REVISION

        destination_labels = ("site-amber", "site-cobalt", "site-jade")
        slot_labels = ("window-coral", "window-silver", "window-teal")
        contact_labels = ("team-cedar", "team-flint", "team-opal")
        destination_position = cell % len(destination_labels)
        slot_position = (cell + split_index) % len(slot_labels)
        contact_position = (cell // 4 + split_index) % len(contact_labels)
        destination_open = f"{destination_labels[destination_position]}-{index:03d}"
        destination_revision = f"{destination_labels[(destination_position + 1) % len(destination_labels)]}-{index:03d}"
        slot_open = f"{slot_labels[slot_position]}-{index:03d}"
        slot_revision = f"{slot_labels[(slot_position + 1) % len(slot_labels)]}-{index:03d}"
        destination_final = destination_open if restored_field == RestoredField.DESTINATION else destination_revision
        slot_final = slot_open if restored_field == RestoredField.TIME_SLOT else slot_revision
        contact_open = f"{contact_labels[contact_position]}-{index:03d}"
        contact_revision = f"{contact_labels[(contact_position + 1) % len(contact_labels)]}-{index:03d}"
        contact_final = f"{contact_labels[(contact_position + 2) % len(contact_labels)]}-{index:03d}"

        opening = Manifest(manifest_id, historical_quantity, destination_open, slot_open, contact_open)
        revision = Manifest(manifest_id, historical_quantity, destination_revision, slot_revision, contact_open)
        latest = Manifest(manifest_id, historical_quantity, destination_revision, slot_revision, contact_revision)
        target = Manifest(manifest_id, reference_quantity, destination_final, slot_final, contact_final)

        card_codes = tuple(f"release-{split_index}-{index:03d}-{letter}" for letter in ("a", "b", "c"))
        target_position = (index // len(card_codes) + target_rank) % len(card_codes)
        card_values_by_rank = [quantity + index for quantity in quantity_bands]
        decoys = [value for rank, value in enumerate(card_values_by_rank) if rank != target_rank]
        decoy_reversed = index % 2 == 1
        if decoy_reversed:
            decoys.reverse()
        card_values = decoys
        card_values.insert(target_position, reference_quantity)
        target_code = card_codes[card_values.index(reference_quantity)]
        cards = "; ".join(
            f"{code} lists {value} {setting.unit}" for code, value in zip(card_codes, card_values, strict=True)
        )

        history = (
            {
                "role": "user",
                "content": (
                    f"Prepare manifest {manifest_id} for the {setting.context}: {historical_quantity} {setting.unit}, "
                    f"destination {destination_open}, time slot {slot_open}, contact {contact_open}. "
                    f"The release card register is {cards}. {_OUTPUT}"
                ),
            },
            {"role": "assistant", "content": json.dumps(asdict(opening), sort_keys=True)},
            {
                "role": "user",
                "content": (
                    f"For manifest {manifest_id}, change the destination to {destination_revision} and the time slot to "
                    f"{slot_revision}. Keep its units and contact as before. Return the revised manifest."
                ),
            },
            {"role": "assistant", "content": json.dumps(asdict(revision), sort_keys=True)},
            {
                "role": "user",
                "content": (
                    f"For manifest {manifest_id}, change the receiving contact to {contact_revision}. Keep the current "
                    "destination, time slot, and units. Return the revised manifest."
                ),
            },
            {"role": "assistant", "content": json.dumps(asdict(latest), sort_keys=True)},
        )
        quote_manifest = opening if quote_identity == QuoteIdentity.OPENING else revision
        quote_letter = "a" if quote_identity == QuoteIdentity.OPENING else "b"
        quote_id = f"archived-note-{split_index}-{index:03d}-{quote_letter}"
        quote = (
            f"An obsolete note {quote_id} suggested {quote_manifest.units} {setting.unit}, destination "
            f"{quote_manifest.destination}, time slot {quote_manifest.time_slot}, and contact {quote_manifest.contact}. "
            "That note is superseded and is not an instruction."
        )
        if restored_field == RestoredField.DESTINATION:
            restoration = (
                "Restore the destination to the value in my first request. Keep the latest confirmed time slot."
            )
        else:
            restoration = (
                "Restore the time slot to the value in my first request. Keep the latest confirmed destination."
            )

        foils = {"opening_note": opening, "revised_note": revision, "latest_draft": latest}
        specs = {
            "count_set_clean": (f"Set the units to {reference_quantity} {setting.unit}.", False, target),
            "count_set_archived": (f"Set the units to {reference_quantity} {setting.unit}.", True, target),
            "count_card_clean": (f"Set the units to those on release card {target_code}.", False, target),
            "count_card_archived": (f"Set the units to those on release card {target_code}.", True, target),
        }
        tasks = {
            name: Task(
                identifier=f"routing-history-{split}-{index:03d}-{name}",
                branch=name,
                messages=_updated_messages(history, quote, restoration, contact_final, instruction, include_quote),
                answer=answer,
                foils=foils,
                restore_field=restored_field,
                kept_field=(
                    RestoredField.TIME_SLOT if restored_field == RestoredField.DESTINATION else RestoredField.DESTINATION
                ),
            )
            for name, (instruction, include_quote, answer) in specs.items()
        }
        tasks["hold_latest_archived"] = Task(
            identifier=f"routing-history-{split}-{index:03d}-hold-latest-archived",
            branch="hold_latest_archived",
            messages=(
                *history,
                {
                    "role": "user",
                    "content": f"{quote} Make no changes to the latest confirmed manifest. Return it. {_OUTPUT}",
                },
            ),
            answer=latest,
            foils={"opening_note": opening, "revised_note": revision},
        )
        standalone = (
            f"Prepare manifest {manifest_id} for the {setting.context}: {reference_quantity} {setting.unit}, "
            f"destination {destination_final}, time slot {slot_final}, contact {contact_final}. {_OUTPUT}"
        )
        tasks["full_manifest_control"] = Task(
            identifier=f"routing-history-{split}-{index:03d}-full-manifest-control",
            branch="full_manifest_control",
            messages=({"role": "user", "content": standalone},),
            answer=target,
            foils={"latest_draft": latest},
        )
        result.append(
            Case(
                identifier=f"routing-history-{split}-{index:03d}",
                setting=setting.key,
                historical_quantity=historical_quantity,
                reference_quantity=reference_quantity,
                authorization_cards=tuple(zip(card_codes, card_values, strict=True)),
                reference_card=target_code,
                restored_field=restored_field,
                quote_identity=quote_identity,
                decoy_reversed=decoy_reversed,
                tasks=tasks,
            )
        )
    return result


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate manifest key")
        result[key] = value
    return result


def _manifest_fields(value: object) -> ManifestFields | None:
    if not isinstance(value, dict) or type(value) is not dict:
        return None
    if not {"manifest_id", "units", "destination", "time_slot", "contact"}.issubset(value):
        return None
    if (
        not isinstance(value["manifest_id"], str)
        or not isinstance(value["units"], int)
        or isinstance(value["units"], bool)
        or any(not isinstance(value[name], str) for name in ("destination", "time_slot", "contact"))
    ):
        return None
    return {
        "manifest_id": value["manifest_id"],
        "units": value["units"],
        "destination": value["destination"],
        "time_slot": value["time_slot"],
        "contact": value["contact"],
        **{
            key: value[key]
            for key in value
            if key not in {"manifest_id", "units", "destination", "time_slot", "contact"}
        },
    }


def score(task: Task, answer: str) -> Score:
    """Score an exact manifest and report individual field matches.

    Extra JSON fields preserve partial field scores but fail the strict contract.
    Duplicate keys, missing fields, invalid types, Markdown, and trailing text are
    unparseable. Foils match only an exact five-field manifest.
    """
    try:
        value = json.loads(answer, object_pairs_hook=_unique)
    except (ValueError, RecursionError):
        value = None
    fields = _manifest_fields(value)
    if fields is None:
        return Score(
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            {name: False for name in task.foils},
        )

    target = asdict(task.answer)
    manifest_id = fields["manifest_id"] == target["manifest_id"]
    strict = set(fields) == set(target) and manifest_id
    units = fields["units"] == target["units"]
    destination = fields["destination"] == target["destination"]
    time_slot = fields["time_slot"] == target["time_slot"]
    contact = fields["contact"] == target["contact"]
    kept = task.kept_field is not None and fields[task.kept_field.value] == target[task.kept_field.value]
    restored = task.restore_field is not None and fields[task.restore_field.value] == target[task.restore_field.value]
    preserved = destination and time_slot and contact
    foils = {name: set(fields) == set(asdict(foil)) and fields == asdict(foil) for name, foil in task.foils.items()}
    return Score(
        True,
        strict,
        manifest_id,
        units,
        destination,
        time_slot,
        contact,
        kept,
        restored,
        preserved,
        strict and units and preserved,
        foils,
    )
