# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Timed Google Calendar events with replacement arrays and a local free/busy index."""

from datetime import UTC, datetime
from typing import Annotated

from pydantic import Field

from .desk_api import ApiError, Body, Store, retrieve, route


class Guest(Body):
    email: Annotated[str, Field(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")]


class EventTime(Body):
    dateTime: str


class CalendarReference(Body):
    id: str


def instant(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ApiError("invalid_dateTime") from exc
    if parsed.tzinfo is None or "T" not in value:
        raise ApiError("dateTime_requires_offset")
    return parsed.astimezone(UTC)


def span(event: dict) -> tuple[datetime, datetime]:
    return instant(event["start"]["dateTime"]), instant(event["end"]["dateTime"])


@route("GET", "/calendars/{calendarId}/events", "calendar.events.list")
def list_events(
    store: Store, calendarId: str, q: str | None = None, timeMin: str | None = None, timeMax: str | None = None
):
    events = retrieve(store.calendars, calendarId)
    lower = instant(timeMin) if timeMin else None
    upper = instant(timeMax) if timeMax else None
    if lower and upper and upper <= lower:
        raise ApiError("invalid_time_range")
    results = []
    for event in events.values():
        start, end = span(event)
        if (lower and end <= lower) or (upper and start >= upper):
            continue
        fields = [event["summary"], event["location"], *[a["email"] for a in event["attendees"]]]
        if q and q.casefold() not in " ".join(fields).casefold():
            continue
        results.append(event)
    return {"items": sorted(results, key=span)}


@route("GET", "/calendars/{calendarId}/events/{eventId}", "calendar.events.get")
def get_event(store: Store, calendarId: str, eventId: str):
    return retrieve(retrieve(store.calendars, calendarId), eventId)


@route("PATCH", "/calendars/{calendarId}/events/{eventId}", "calendar.events.patch")
def patch_event(
    store: Store,
    calendarId: str,
    eventId: str,
    start: EventTime | None = None,
    end: EventTime | None = None,
    location: str | None = None,
    attendees: list[Guest] | None = None,
    summary: str | None = None,
):
    existing = get_event(store, calendarId, eventId)
    result = existing.copy()
    for name, value in (("location", location), ("summary", summary)):
        if value is not None:
            result[name] = value
    for key, point in (("start", start), ("end", end)):
        if point is not None:
            result[key] = {"dateTime": instant(point.dateTime).isoformat()}
    if attendees is not None:
        emails = [g.email.casefold() for g in attendees]
        if len(set(emails)) != len(emails):
            raise ApiError("duplicate_attendee")
        result["attendees"] = [{"email": email} for email in emails]
    begin, finish = span(result)
    if finish <= begin:
        raise ApiError("end_must_follow_start")
    existing.update(result)
    return existing


@route("POST", "/freeBusy", "calendar.freebusy.query")
def query_free_busy(store: Store, timeMin: str, timeMax: str, items: list[CalendarReference]):
    lower, upper = instant(timeMin), instant(timeMax)
    if lower >= upper or not items:
        raise ApiError("invalid_query")
    calendars = {}
    for item in items:
        if item.id not in store.calendars:
            calendars[item.id] = {"errors": [{"reason": "notFound"}]}
            continue
        periods = []
        for name, events in store.calendars.items():
            for event in events.values():
                members = {a["email"] for a in event["attendees"]}
                if name != item.id and item.id not in members:
                    continue
                start, end = span(event)
                if start < upper and lower < end:
                    periods.append((max(start, lower), min(end, upper)))
        intervals = []
        for start, end in sorted(periods):
            if intervals and start <= intervals[-1][1]:
                intervals[-1][1] = max(end, intervals[-1][1])
            else:
                intervals.append([start, end])
        calendars[item.id] = {"busy": [dict(start=a.isoformat(), end=b.isoformat()) for a, b in intervals]}
    return {"calendars": calendars, "timeMin": timeMin, "timeMax": timeMax}


@route("GET", "/users/me/calendarList", "calendar.calendarList.list")
def list_calendars(store: Store):
    return {
        "items": [
            {"id": key, "summary": name, "primary": key == "primary"} for key, name in store.calendar_names.items()
        ]
    }
