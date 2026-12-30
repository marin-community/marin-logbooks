# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Employees, equipment checkout, office space and training enrollment."""

from random import Random

from .contracts import Add, Case, Input, Record, assignee, edit, serial


def records(rng: Random, case: Case) -> dict[str, Record]:
    floor = rng.choice(["North", "South", "West"])
    return {
        "directory": dict(
            employee=case.contact,
            team=case.subject,
            role=rng.choice(["Analyst", "Designer", "Researcher"]),
            start_date=case.date,
            supervisor="",
            buddy="",
            work_mode="hybrid",
            status="active",
            groups=[],
            work_email=case.contact.lower().replace(" ", ".") + "@" + case.subject.split()[0].lower() + ".example",
        ),
        "equipment": dict(
            assignee=case.contact,
            laptop=serial(rng, "LT"),
            model=rng.choice(["Pine 14", "Elm S", "Maple Air"]),
            accessories=[],
            custody="assigned",
            service_owner="",
            new_laptop=serial(rng, "LT"),
            profile="",
            labels=[],
        ),
        "desks": dict(
            building="Juniper House",
            floor=floor,
            seat=serial(rng, "D"),
            standing_desk=serial(rng, "S"),
            window_desk=serial(rng, "W"),
            reservation="confirmed",
            accessories=[],
            locker="",
            free_locker=serial(rng, "L"),
            guest_pass="",
            occupant=case.contact,
        ),
        "learning": dict(
            learner=case.contact,
            instructor=case.directory["specialist"],
            courses=["Orientation"],
            mode="classroom",
            status="enrolled",
            date=case.date,
            mentor="",
            notifications=[],
            certificate="pending",
        ),
    }


APPS = {
    "directory": (
        edit("set_supervisor", supervisor=assignee("manager")),
        edit("assign_buddy", buddy=assignee("coordinator")),
        edit("join_design_forum", groups=Add("Design forum")),
        edit("join_research_forum", groups=Add("Research forum")),
        edit("mark_onsite", work_mode="onsite"),
        edit("switch_to_remote_work", work_mode="remote"),
        edit("record_departure", status="departed"),
        edit("archive_employee", {"status": "departed"}, status="archived", groups=[]),
    ),
    "equipment": (
        edit("supply_headset", accessories=Add("headset")),
        edit("add_external_display", accessories=Add("monitor")),
        edit("provide_keyboard", accessories=Add("keyboard")),
        edit("assign_device_technician", service_owner=assignee("specialist")),
        edit("link_device_profile", profile=Input("directory.work_email")),
        edit("tag_for_inventory", labels=Add("inventory check")),
        edit("return_laptop", custody="returned", assignee=""),
        edit(
            "assign_replacement_laptop",
            {"custody": "returned"},
            custody="assigned",
            laptop=Input("new_laptop"),
            assignee=Input("directory.employee"),
        ),
        edit("retire_laptop", {"custody": "returned"}, custody="retired"),
    ),
    "desks": (
        edit("move_to_standing_desk", seat=Input("standing_desk", ("standing_desk", "window_desk"))),
        edit("move_to_window_desk", seat=Input("window_desk")),
        edit("reserve_locker", locker=Input("free_locker")),
        edit("provide_footrest", accessories=Add("footrest")),
        edit("install_dock", accessories=Add("docking station")),
        edit("issue_guest_pass", guest_pass=assignee("coordinator")),
        edit("release_desk", reservation="released", occupant="", seat=""),
    ),
    "learning": (
        edit("enroll_in_data_course", courses=Add("Data fundamentals")),
        edit("enroll_in_writing_course", courses=Add("Technical writing")),
        edit("assign_training_mentor", mentor=assignee("manager")),
        edit("attend_online", mode="online"),
        edit("enable_course_reminders", notifications=Add("learner reminders")),
        edit(
            "copy_buddy_on_progress",
            {"directory.buddy": "team.coordinator"},
            notifications=Add(Input("directory.buddy")),
        ),
        edit("withdraw_from_training", status="withdrawn", courses=[]),
        edit("complete_orientation", status="completed"),
        edit("issue_orientation_certificate", {"status": "completed"}, certificate="issued"),
    ),
}
PLANS = {
    "office_onboarding": (
        "set_supervisor assign_buddy join_design_forum join_research_forum mark_onsite",
        (
            "supply_headset add_external_display provide_keyboard assign_device_technician link_device_profile "
            "tag_for_inventory"
        ),
        "move_to_standing_desk move_to_window_desk reserve_locker provide_footrest install_dock issue_guest_pass",
        "enroll_in_data_course enroll_in_writing_course assign_training_mentor attend_online enable_course_reminders",
    ),
    "remote_transition": (
        "switch_to_remote_work switch_to_remote_work+assign_buddy switch_to_remote_work+set_supervisor",
        "supply_headset+add_external_display provide_keyboard+link_device_profile supply_headset+provide_keyboard",
        "release_desk",
        "attend_online attend_online+enable_course_reminders attend_online+assign_training_mentor",
    ),
    "staff_departure": (
        "record_departure record_departure+archive_employee",
        "return_laptop return_laptop+retire_laptop",
        "release_desk",
        "withdraw_from_training complete_orientation+issue_orientation_certificate",
    ),
    "mentoring": (
        "assign_buddy assign_buddy+set_supervisor",
        (
            "copy_buddy_on_progress copy_buddy_on_progress+assign_training_mentor "
            "copy_buddy_on_progress+enroll_in_data_course"
        ),
        "issue_guest_pass reserve_locker",
        "return_laptop+assign_replacement_laptop link_device_profile",
    ),
}
