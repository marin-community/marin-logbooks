# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Local service subsets for the API transfer experiment. No network or filesystem access."""

import json
from copy import deepcopy
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Literal

from pydantic import JsonValue, ValidationError
from taskcompendium.models import FunctionDefinition, ProviderRequirement, StateSubmission

from rolloutengine.harness.shell import StateToolProvider, ToolCallResult, ToolContext

from .desk_api import ApiError, Body, Endpoint, retrieve, route

INTERFACE = "ecosystems/v1"
SERVICES = ("github", "woocommerce", "dropbox", "slack", "todoist", "spotify")
TABLE: dict[str, dict[str, Endpoint]] = {app: {} for app in SERVICES}


def api(app: str, method: str, path: str):
    return route(method, path, app, table=TABLE[app])


class Setup(Body):
    service: str
    records: dict[str, dict]
    catalog: dict[str, list[dict]]
    descriptions: dict[str, str]


def check(valid: bool) -> None:
    if not valid:
        raise ApiError("invalid_argument")


def fields(**changes) -> dict:
    data = {k: v for k, v in changes.items() if v is not None}
    check(bool(data))
    return data


def include(names: list[str], available: list[dict], field: str) -> list[dict]:
    entries = {i[field]: i for i in available}
    return [retrieve(entries, key) for key in sorted(set(names))]


@api("github", "GET", "/issues")
def list_issues(store: Setup, state: Literal["open", "closed", "all"] = "all"):
    return [x for x in store.records.values() if state == "all" or x["state"] == state]


@api("github", "GET", "/issues/{issue_number}")
def get_issue(store: Setup, issue_number: int):
    return retrieve(store.records, issue_number)


@api("github", "GET", "/assignees")
def list_assignees(store: Setup):
    return store.catalog["users"]


@api("github", "GET", "/milestones")
def list_milestones(store: Setup):
    return store.catalog["milestones"]


@api("github", "PATCH", "/issues/{issue_number}")
def update_issue(
    store: Setup,
    issue_number: int,
    state: Literal["open", "closed"] | None = None,
    assignees: list[str] | None = None,
    labels: list[str] | None = None,
    milestone: int | None = None,
    title: str | None = None,
):
    obj = get_issue(store, issue_number)
    update = fields(state=state, assignees=assignees, labels=labels, milestone=milestone, title=title)
    if assignees is not None:
        update["assignees"] = include(assignees, list_assignees(store), "login")
    if labels is not None:
        update["labels"] = include(labels, store.catalog["labels"], "name")
    if milestone is not None:
        matches = [m for m in list_milestones(store) if m["number"] == milestone]
        check(len(matches) == 1)
        update["milestone"] = matches[0]
    obj.update(update)
    return obj


@api("github", "POST", "/issues/{issue_number}/labels")
def add_labels(store: Setup, issue_number: int, labels: list[str]):
    current = [l["name"] for l in get_issue(store, issue_number)["labels"]]
    return update_issue(store, issue_number, labels=current + labels)["labels"]


@api("github", "POST", "/issues/{issue_number}/assignees")
def add_assignees(store: Setup, issue_number: int, assignees: list[str]):
    current = [u["login"] for u in get_issue(store, issue_number)["assignees"]]
    return update_issue(store, issue_number, assignees=current + assignees)


@api("github", "DELETE", "/issues/{issue_number}/assignees")
def remove_assignees(store: Setup, issue_number: int, assignees: list[str]):
    current = [u["login"] for u in get_issue(store, issue_number)["assignees"]]
    return update_issue(store, issue_number, assignees=[x for x in current if x not in assignees])


@api("woocommerce", "GET", "/products")
def list_products(store: Setup):
    return list(store.records.values())


@api("woocommerce", "GET", "/products/{id}")
def get_product(store: Setup, id: int):  # noqa: A002 - WooCommerce parameter
    return retrieve(store.records, id)


@api("woocommerce", "PUT", "/products/{id}")
def update_product(
    store: Setup,
    id: int,  # noqa: A002 - WooCommerce parameter
    stock_quantity: int | None = None,
    regular_price: str | None = None,
    sale_price: str | None = None,
    featured: bool | None = None,
    name: str | None = None,
):
    obj = get_product(store, id)
    update = fields(
        stock_quantity=stock_quantity, regular_price=regular_price, sale_price=sale_price, featured=featured, name=name
    )
    if stock_quantity is not None:
        check(0 <= stock_quantity < 10**8)
        update["stock_status"] = "instock" if stock_quantity else "outofstock"
    for field in ("regular_price", "sale_price"):
        if field not in update:
            continue
        try:
            value = Decimal(update[field])
            check(value.is_finite() and 0 <= value < 10**8 and value == value.quantize(Decimal(".01")))
        except InvalidOperation as exc:
            raise ApiError("invalid_price") from exc
        update[field] = f"{value:.2f}"
    obj.update(update)
    return obj


@api("woocommerce", "POST", "/products/batch")
def batch_products(store: Setup, update: list[dict]):
    body = TABLE["woocommerce"]["update_product"].body
    return {"update": [update_product(store, **dict(body.model_validate(row))) for row in update]}


@api("dropbox", "POST", "/files/list_folder")
def files_list_folder(store: Setup, path: str, recursive: bool = False):
    base = path.lower().rstrip("/")
    check(not base or files_get_metadata(store, base)[".tag"] == "folder")
    entries = [
        v for k, v in store.records.items() if k.startswith(base + "/") and (recursive or k.rpartition("/")[0] == base)
    ]
    return dict(entries=entries, has_more=False)


@api("dropbox", "POST", "/files/get_metadata")
def files_get_metadata(store: Setup, path: str):
    return retrieve(store.records, path.lower())


@api("dropbox", "POST", "/files/copy_v2")
def files_copy_v2(store: Setup, from_path: str, to_path: str):
    src = files_get_metadata(store, from_path)
    parent, _, name = to_path.rpartition("/")
    folder = files_get_metadata(store, parent)
    check(src[".tag"] == "file" and folder[".tag"] == "folder" and bool(name) and name not in (".", ".."))
    key = to_path.lower()
    check(key not in store.records)
    obj = dict(src, name=name, path_lower=key, path_display=folder["path_display"] + "/" + name)
    store.records[key] = obj
    return {"metadata": obj}


@api("dropbox", "POST", "/files/delete_v2")
def files_delete_v2(store: Setup, path: str):
    check(files_get_metadata(store, path)[".tag"] == "file")
    return {"metadata": store.records.pop(path.lower())}


@api("dropbox", "POST", "/files/move_v2")
def files_move_v2(store: Setup, from_path: str, to_path: str):
    obj = files_copy_v2(store, from_path, to_path)
    files_delete_v2(store, from_path)
    return obj


@api("slack", "GET", "/conversations.list")
def conversations_list(store: Setup):
    return dict(ok=True, channels=[{k: v for k, v in row.items() if k != "members"} for row in store.records.values()])


@api("slack", "GET", "/users.list")
def users_list(store: Setup):
    return dict(ok=True, members=store.catalog["users"])


@api("slack", "GET", "/conversations.members")
def conversations_members(store: Setup, channel: str):
    return dict(ok=True, members=retrieve(store.records, channel)["members"])


@api("slack", "POST", "/conversations.invite")
def conversations_invite(store: Setup, channel: str, users: str):
    obj = retrieve(store.records, channel)
    ids = {s.strip() for s in users.split(",")}
    check(ids <= {u["id"] for u in store.catalog["users"]} and ids.isdisjoint(obj["members"]))
    obj["members"] = sorted(set(obj["members"]) | ids)
    return dict(ok=True, channel=obj)


@api("slack", "POST", "/conversations.kick")
def conversations_kick(store: Setup, channel: str, user: str):
    members = retrieve(store.records, channel)["members"]
    check(user in members)
    members.remove(user)
    return {"ok": True}


@api("slack", "POST", "/conversations.setTopic")
def conversations_setTopic(store: Setup, channel: str, topic: str):
    retrieve(store.records, channel)["topic"] = {"value": topic}
    return dict(ok=True, topic=topic)


@api("slack", "POST", "/conversations.setPurpose")
def conversations_setPurpose(store: Setup, channel: str, purpose: str):
    retrieve(store.records, channel)["purpose"] = {"value": purpose}
    return dict(ok=True, purpose=purpose)


@api("todoist", "GET", "/tasks")
def get_tasks(store: Setup):
    return dict(results=[r for r in store.records.values() if not r["checked"]], next_cursor=None)


@api("todoist", "GET", "/projects")
def get_projects(store: Setup):
    return dict(results=store.catalog["projects"], next_cursor=None)


@api("todoist", "GET", "/tasks/{task_id}")
def get_task(store: Setup, task_id: str):
    return retrieve(store.records, task_id)


@api("todoist", "POST", "/tasks/{task_id}")
def update_task(
    store: Setup, task_id: str, priority: int | None = None, due_date: str | None = None, content: str | None = None
):
    task = get_task(store, task_id)
    check(not task["checked"])
    update = fields(priority=priority, content=content, due=due_date)
    if priority is not None:
        check(1 <= priority <= 4)
    if due_date is not None:
        try:
            update["due"] = dict(date=date.fromisoformat(due_date).isoformat())
        except ValueError as exc:
            raise ApiError("invalid_date") from exc
    task.update(update)
    return task


@api("todoist", "POST", "/tasks/{task_id}/move")
def move_task(store: Setup, task_id: str, project_id: str):
    task = get_task(store, task_id)
    check(not task["checked"] and any(item["id"] == project_id for item in store.catalog["projects"]))
    task["project_id"] = project_id
    return task


@api("todoist", "POST", "/tasks/{task_id}/close")
def close_task(store: Setup, task_id: str):
    get_task(store, task_id)["checked"] = True
    return {}


@api("todoist", "POST", "/tasks/{task_id}/reopen")
def reopen_task(store: Setup, task_id: str):
    get_task(store, task_id)["checked"] = False
    return {}


@api("spotify", "GET", "/me/playlists")
def get_my_playlists(store: Setup):
    return {"items": [{k: v for k, v in obj.items() if k != "uris"} for obj in store.records.values()], "next": None}


@api("spotify", "GET", "/playlists/{playlist_id}/items")
def get_playlist_items(store: Setup, playlist_id: str):
    tracks = {t["uri"]: t for t in store.catalog["tracks"]}
    return {"items": [{"item": tracks[u]} for u in retrieve(store.records, playlist_id)["uris"]], "next": None}


@api("spotify", "PUT", "/playlists/{playlist_id}")
def change_playlist_details(
    store: Setup, playlist_id: str, description: str | None = None, public: bool | None = None, name: str | None = None
):
    retrieve(store.records, playlist_id).update(fields(description=description, public=public, name=name))
    return {}


@api("spotify", "PUT", "/playlists/{playlist_id}/items")
def update_playlist_items(store: Setup, playlist_id: str, uris: list[str]):
    check(len(uris) <= 100 and set(uris) <= {t["uri"] for t in store.catalog["tracks"]})
    retrieve(store.records, playlist_id)["uris"] = uris
    return {}


@api("spotify", "POST", "/playlists/{playlist_id}/items")
def add_items_to_playlist(store: Setup, playlist_id: str, uris: list[str], position: int | None = None):
    current = retrieve(store.records, playlist_id)["uris"]
    index = len(current) if position is None else position
    check(0 <= index <= len(current))
    return update_playlist_items(store, playlist_id, current[:index] + uris + current[index:])


def changed_fields(before: dict, after: dict) -> set[tuple[str, str]]:
    return {
        (k, f)
        for k in before.keys() | after.keys()
        for f in before.get(k, {}).keys() | after.get(k, {}).keys()
        if before.get(k, {}).get(f) != after.get(k, {}).get(f)
    }


class ServiceSession:
    def __init__(self, setup: Setup):
        self.setup = setup
        self.touched: set[tuple[str, str]] = set()

    async def call(self, name: str, arguments: dict[str, JsonValue]) -> ToolCallResult:
        endpoint = TABLE[self.setup.service].get(name)
        if not endpoint:
            return ToolCallResult(json.dumps({"error": "unknown_tool"}))
        # Commit a whole request together, including batch writes. A rejected request has no effect.
        work = self.setup.model_copy(deep=True)
        try:
            body = endpoint.body.model_validate(arguments)
            result = endpoint.execute(work, **dict(body))
        except ValidationError as exc:
            return ToolCallResult(json.dumps(dict(error="invalid_request", fields=[e["loc"] for e in exc.errors()])))
        except ApiError as exc:
            return ToolCallResult(json.dumps(dict(error=str(exc), status=exc.status)))
        self.touched.update(changed_fields(self.setup.records, work.records))
        self.setup = work
        return ToolCallResult(json.dumps(result))

    def snapshot(self) -> StateSubmission:
        return StateSubmission(
            {"records": deepcopy(self.setup.records), "changed": [list(pair) for pair in sorted(self.touched)]}
        )

    async def close(self) -> None:
        self.setup.records.clear()
        self.setup.catalog.clear()
        self.touched.clear()


class ServiceProvider(StateToolProvider):
    """Expose only the tools belonging to the current simulated account."""

    def tools(self, requirement: ProviderRequirement) -> tuple[FunctionDefinition, ...]:
        setup = Setup.model_validate(requirement.initial_state)
        routes = TABLE[setup.service]
        if routes.keys() != setup.descriptions.keys() or not all(setup.descriptions.values()):
            raise ValueError("Missing service documentation")
        return tuple(
            ep.definition.model_copy(update={"description": setup.descriptions[name]}) for name, ep in routes.items()
        )

    async def open(self, context: ToolContext) -> ServiceSession:
        return ServiceSession(Setup.model_validate(context.requirement.initial_state).model_copy(deep=True))
