# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Agency clients, project milestones, calendar events and commercial proposals."""

from datetime import date, timedelta
from random import Random

from .contracts import Add, Case, Input, Record, assignee, edit, serial


def records(rng: Random, case: Case) -> dict[str, Record]:
    currency = "USD"
    start = rng.choice(["09:00", "11:30", "14:00"])
    venue = rng.choice(["Cedar studio", "Juniper suite", "Sequoia room"])
    owner = case.directory["coordinator"]
    return {
        "crm": dict(
            account=case.subject,
            primary_contact=case.contact,
            owner=owner,
            stage="discovery",
            lead_source=rng.choice(["trade show", "referral", "website"]),
            labels=[],
            follow_up="unassigned",
            contact_method="phone",
            opportunity=serial(rng, "OP"),
        ),
        "calendar": dict(
            title=rng.choice(["Creative review", "Scope review", "Kickoff"]),
            date=case.date,
            date_plus_week=(date.fromisoformat(case.date) + timedelta(days=7)).isoformat(),
            start=start,
            zone="America/New_York",
            minutes=30,
            organizer=owner,
            attendees=[case.contact, owner],
            room=venue,
            video_link="none",
            meeting_link=serial(rng, "CALL"),
            reminders=[],
            status="scheduled",
        ),
        "projects": dict(
            project=case.subject,
            phase="planning",
            owner=owner,
            reviewers=[],
            priority="normal",
            deadline=case.date,
            open_tasks=["Outline", "Draft"],
            prerequisites=[],
            history=["Brief received"],
            milestone=rng.choice(["Pilot", "Walkthrough", "Mockup"]),
        ),
        "proposals": dict(
            reference=serial(rng, "PROP"),
            amount=rng.randrange(10, 40) * 1000,
            currency=currency,
            line_item=rng.choice(["Research", "Design", "Production"]),
            valid_days=14,
            status="draft",
            attachments=[],
            author=owner,
            approver="",
            terms="net 30",
            recipient=case.contact,
        ),
    }


APPS = {
    "crm": (
        edit("qualify_lead", stage="qualified"),
        edit("transfer_account", owner=assignee("manager")),
        edit("set_contact_preference", contact_method="email"),
        edit("flag_strategic_account", labels=Add("strategic")),
        edit("schedule_client_followup", follow_up=Input("calendar.date")),
        edit("link_proposal_to_deal", proposal_id=Input("proposals.reference")),
        edit("record_signed_deal", {"proposals.status": "signed"}, stage="won"),
        edit("suspend_opportunity", stage="on hold"),
        edit("mark_deal_lost", stage="lost"),
    ),
    "calendar": (
        edit("invite_technical_lead", attendees=Add(assignee("specialist"))),
        edit("invite_manager", attendees=Add(assignee("manager"))),
        edit("enable_video", room="remote", video_link=Input("meeting_link")),
        edit("extend_meeting_to_hour", minutes=60),
        edit("set_meeting_reminder", reminders=Add("one hour before")),
        edit("move_meeting_to_noon", start="12:00"),
        edit("cancel_meeting", status="cancelled", room="released"),
        edit("hand_over_meeting", {"crm.owner": "team.manager"}, organizer=Input("crm.owner")),
        edit("convert_to_kickoff", {"crm.stage": "won"}, title="Implementation kickoff"),
    ),
    "projects": (
        edit("set_high_priority", priority="high"),
        edit("add_technical_reviewer", reviewers=Add(assignee("specialist"))),
        edit("assign_project_manager", owner=assignee("manager")),
        edit("require_budget_signoff", prerequisites=Add("Budget approval")),
        edit("align_deadline_with_meeting", deadline=Input("calendar.date_plus_week")),
        edit("add_risk_assessment", open_tasks=Add("Risk assessment")),
        edit("begin_delivery", {"crm.stage": "won"}, phase="delivery", history=Add("Delivery started")),
        edit("pause_project", phase="paused", history=Add("Project paused")),
        edit("archive_project", {"phase": "paused"}, phase="archived", history=Add("Archived")),
    ),
    "proposals": (
        edit("extend_quote_validity", valid_days=30),
        edit("attach_scope", attachments=Add("Scope of work")),
        edit("attach_budget", attachments=Add("Cost breakdown")),
        edit("require_deposit", terms="50% upfront"),
        edit("set_proposal_approver", approver=assignee("finance_contact")),
        edit("send_for_signature", status="sent"),
        edit("record_signature", {"status": "sent"}, status="signed", signer=Input("recipient")),
        edit("withdraw_proposal", status="withdrawn"),
        edit("change_proposal_owner", {"crm.owner": "team.manager"}, author=Input("crm.owner")),
    ),
}

PLANS = {
    "client_review": (
        "qualify_lead set_contact_preference flag_strategic_account schedule_client_followup link_proposal_to_deal",
        (
            "invite_technical_lead invite_manager enable_video extend_meeting_to_hour set_meeting_reminder "
            "move_meeting_to_noon"
        ),
        (
            "set_high_priority add_technical_reviewer assign_project_manager require_budget_signoff "
            "align_deadline_with_meeting add_risk_assessment"
        ),
        "extend_quote_validity attach_scope attach_budget require_deposit set_proposal_approver",
    ),
    "client_handoff": (
        "transfer_account transfer_account+set_contact_preference transfer_account+flag_strategic_account",
        "hand_over_meeting+invite_manager hand_over_meeting+invite_technical_lead hand_over_meeting+enable_video",
        "assign_project_manager assign_project_manager+add_technical_reviewer",
        "change_proposal_owner change_proposal_owner+attach_scope",
    ),
    "contract_signature": (
        "send_for_signature+record_signature send_for_signature+record_signature+link_proposal_to_deal",
        "record_signed_deal record_signed_deal+flag_strategic_account",
        "convert_to_kickoff convert_to_kickoff+enable_video convert_to_kickoff+invite_manager",
        "begin_delivery begin_delivery+set_high_priority begin_delivery+assign_project_manager",
    ),
    "project_suspension": (
        "suspend_opportunity mark_deal_lost",
        "cancel_meeting",
        "pause_project pause_project+archive_project",
        "withdraw_proposal",
    ),
}
