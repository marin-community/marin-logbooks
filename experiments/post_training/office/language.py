# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Have GLM compose complete requests and blind-read them against the entire action catalog."""

import argparse
import asyncio
import json
import logging
import re
from collections import Counter
from hashlib import sha256

from marin.inference.config import ServedModelConfig, VllmEngineConfig, VllmLauncherType, VllmSource
from marin.inference.serve import local_inference
from openai import AsyncOpenAI
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.harness.office.contracts import Case
from rolloutengine.harness.office.registry import OPERATIONS, SUITES

from .plans import Plan, plans

MODEL = "zai-org/GLM-4.7-Flash"
REVISION = "7dd20894a642a0aa287e9827cb1a1f7f91386b67"
BATCH = 192
WRITE = """Write one short workplace message in natural English as if asking a colleague to make these updates.
Use the exact full contact, company/event/team and staff names from the data. All assigned staff are recipients,
never the sender. Be specific about each object and what you need changed. Include all the requested details.
Keep the facts accurate. Use active verbs and a conversational tone. Give no instructions beyond what is asked.
Write a short paragraph. No bullets, numbered steps, headers, greetings, signoff, placeholders or commentary.
Never use software field names or describe automatic effects. Return only the message."""
READ = """Interpret this workplace request using the catalog. Identify ALL and ONLY requested changes.
Check which object is affected, who receives each assignment and what details are requested.
Reject ambiguous, conflicting, missing or unsupported details by returning NONE.
Otherwise copy the relevant action names exactly, comma separated, with no explanations."""
CONTEXT = {
    "travel": "traveler and event",
    "orders": "shopper and store",
    "clients": "client and account",
    "procurement": "vendor representative and supplier",
    "onboarding": "employee and team",
}
STYLES = ("quick internal chat", "concise email", "handoff note to a coworker", "direct request to an assistant")


# Disambiguate field meanings in temporary inference inputs. Only the model's complete response is saved as a prompt.
DETAILS = {
    "change_room": "quiet room",
    "select_seat": "aisle",
    "book_airport_assistance": "wheelchair",
    "reserve_accessible_room": "step-free room",
    "check_bag": "one bag",
    "transfer_pass": "backup",
    "order_accessible_van": "wheelchair lift",
    "register_for_workshop": "Design lab",
    "upgrade_conference_pass": "all sessions",
    "issue_badge": "print",
    "return_deposit": "full hotel deposit",
    "request_meet_and_greet": "arrivals sign",
    "reserve_luggage_space": "extra luggage",
    "redirect_to_new_hotel": "destination follows changed reservation",
    "switch_hotel": "alternate property",
    "convert_fare_to_credit": "flight voucher",
    "add_ride_companion": "additional passenger",
    "bill_stay_to": "billing recipient",
    "route_to_conference_venue": "drop-off",
    "track_inbound_flight": "driver to monitor arriving flight",
    "switch_to_virtual_pass": "online",
    "require_signature": "adult",
    "expedite_delivery": "overnight",
    "switch_to_email": "support channel",
    "attach_tracking": "add tracking to support ticket",
    "seal_replacement": "tamper seal",
    "refund_shipping": "shipping cost back to card",
    "credit_shipping": "shipping cost as store credit",
    "refund_items": "item cost back to card",
    "issue_store_credit": "item cost as store credit",
    "assign_quality_inspection": "inspector",
    "request_invoice_review": "manual review",
    "add_support_watcher": "watch support ticket",
    "assign_support_specialist": "ticket owner",
    "hold_for_collection": "set aside at warehouse for store collection",
    "arrange_store_pickup": "schedule pickup at store",
    "set_contact_preference": "email",
    "schedule_client_followup": "same date as meeting",
    "transfer_account": "new account owner",
    "hand_over_meeting": "new organizer",
    "change_proposal_owner": "new author",
    "set_meeting_reminder": "one hour beforehand",
    "enable_video": "meet remotely",
    "set_high_priority": "project",
    "extend_quote_validity": "30 days",
    "attach_scope": "scope of work",
    "attach_budget": "cost breakdown",
    "require_deposit": "50% upfront",
    "align_deadline_with_meeting": "set project deadline one week after meeting",
    "record_signed_deal": "mark won",
    "convert_to_kickoff": "change meeting to implementation kickoff",
    "set_dispatch_contact": "supplier dispatch email for notifications",
    "charge_to_budget_code": "listed budget code",
    "record_goods_receipt": "order received by",
    "release_purchase_order": "issue order",
    "link_requisition": "attach requisition to purchase order",
    "add_budget_breakdown": "requisition",
    "require_goods_inspection": "inspect upon arrival",
    "assign_purchase_buyer": "purchase order buyer",
    "link_device_profile": "employee work email",
    "tag_for_inventory": "laptop",
    "enroll_in_data_course": "Data fundamentals",
    "enroll_in_writing_course": "Technical writing",
    "attend_online": "online training",
    "assign_training_mentor": "mentor",
    "install_dock": "desk docking station",
    "issue_guest_pass": "guest",
    "copy_buddy_on_progress": "copy onboarding buddy on progress notifications",
    "assign_buddy": "onboarding buddy",
    "join_research_forum": "Research forum",
    "join_design_forum": "Design forum",
}
INDIRECT = {"hand_over_meeting": "manager", "change_proposal_owner": "manager", "copy_buddy_on_progress": "coordinator"}


def recipient(name: str, case: Case) -> str:
    if name in INDIRECT:
        return case.directory[INDIRECT[name]]
    for source in OPERATIONS[name][1].inputs.values():
        if source.field.startswith("team."):
            return case.directory[source.field[5:]]
    return ""


def description(name: str, case: Case) -> str:
    app, _ = OPERATIONS[name]
    return " / ".join(s for s in (app, name.replace("_", " "), DETAILS.get(name), recipient(name, case)) if s)


def catalog(suite: str) -> list[str]:
    return sorted(op.name for ops in SUITES[suite].APPS.values() for op in ops)


def brief(plan: Plan, attempt: int) -> str:
    state, key = plan.fixture()
    case = state.cases[key]
    context = {
        "orders": ("warehouse", "product"),
        "travel": ("hotel", "city"),
        "clients": ("calendar", "title"),
        "procurement": ("requisitions", "item"),
        "onboarding": ("directory", "role"),
    }
    app, field = context[plan.suite]
    item = state.records[case.links[app]][field]
    style = STYLES[(int(plan.key[-2:], 16) + attempt) % len(STYLES)]
    changes = "\n".join(description(step, case) for step in plan.steps)
    return f"{style}. {CONTEXT[plan.suite]}: {case.contact} / {case.subject}. Context: {item}.\nChanges:\n{changes}"


def review(plan: Plan, message: str) -> str:
    state, key = plan.fixture()
    case = state.cases[key]
    options = "\n".join(f"{action}: {description(action,case)}" for action in catalog(plan.suite))
    return f"{options}\n\nIncoming message:\n{message}"


def verdict(plan: Plan, row: dict) -> str:
    state, key = plan.fixture()
    case = state.cases[key]
    message = row["message"]
    if case.contact not in message or case.subject not in message:
        return "identity"
    if not 48 <= len(message) <= 780 or re.search(
        r"[_<>*{}]|\b(first|second) service\b|\b[0-9]+[.)] |\b\w+\.\w+\b|(?:^|\n)[#\-]|(?:subject|changes):",
        message,
        re.I,
    ):
        return "format"
    for name in plan.steps:
        staff = recipient(name, case)
        if staff and (staff not in message or re.search(r"\bfrom\s+" + re.escape(staff), message, re.I)):
            return "recipient"
    if not re.fullmatch(r"[a-z_]+(?:\s*,\s*[a-z_]+)*", row["read"]):
        return "unclear"
    decoded = sorted(s.strip() for s in row["read"].split(","))
    return "pass" if decoded == sorted(plan.steps) else "disagreement"


async def complete(client: AsyncOpenAI, model: str, instruction: str, data: str, temperature: float, limit: int) -> str:
    response = await client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": instruction}, {"role": "user", "content": data}],
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        temperature=temperature,
        max_tokens=limit,
    )
    choice = response.choices[0]
    return (choice.message.content or "").strip() if choice.finish_reason == "stop" else ""


async def compose(client: AsyncOpenAI, model: str, plan: Plan, attempt: int) -> dict:
    facts = brief(plan, attempt)
    message = await complete(client, model, WRITE, facts, 0.65 + attempt * 0.08, 200)
    read = await complete(client, model, READ, review(plan, message), 0, 96) if message else ""
    row = dict(
        key=plan.key,
        model=MODEL,
        revision=REVISION,
        attempt=attempt,
        facts=sha256(facts.encode()).hexdigest(),
        message=message,
        read=read,
    )
    row["verdict"] = verdict(plan, row)
    return row


async def generate(output: StoragePath, base_url: str, model: str, population: list[Plan], attempt: int):
    counts = Counter()
    async with AsyncOpenAI(base_url=base_url, api_key="local", max_retries=2, timeout=360) as client:
        for start in [0, *range(24, len(population), BATCH)]:
            batch = population[start : start + (24 if start == 0 else BATCH)]
            path = output / f"part-{start:05}.jsonl"
            if path.exists():
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                if [r["key"] for r in rows] != [p.key for p in batch]:
                    raise ValueError("Different population at output path")
            else:
                rows = await asyncio.gather(*(compose(client, model, p, attempt) for p in batch))
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            counts.update(row["verdict"] for row in rows)
            print(f"Processed {counts.total()} / {len(population)}: {counts}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=StoragePath, required=True)
    parser.add_argument("--weights", default=MODEL)
    parser.add_argument("--retry", type=StoragePath)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    configure_coreweave_s3()
    population = plans()
    if args.retry:
        keys = set(args.retry.read_text().splitlines())
        population = [p for p in population if p.key in keys]
    config = ServedModelConfig(
        weights=args.weights,
        revision=REVISION if args.weights == MODEL else None,
        api_model="office-glm",
        tensor_parallel_size=2,
        max_model_len=4096,
    )
    engine = VllmEngineConfig(
        launcher=VllmLauncherType.CUDA,
        source=VllmSource.MARIN_FORK,
        max_num_seqs=128,
        max_num_batched_tokens=8192,
        extra_args=("--enable-prefix-caching", "--generation-config", "vllm"),
    )
    with local_inference(config, engine, num_chips=2) as session:
        endpoint = session.model.endpoint
        asyncio.run(generate(args.output, endpoint.base_url, endpoint.model, population, int(bool(args.retry))))


if __name__ == "__main__":
    main()
