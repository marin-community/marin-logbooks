# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Local browser for validated Office and Festival releases."""

import argparse
import io
import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import pyarrow.parquet as pq
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, JsonValue
from rolloutengine.harness.festival.attendance import ATTENDANCE
from rolloutengine.harness.office.desk import ROUTES, SERVICES
from rolloutengine.harness.office.registry import OPERATIONS, SUITES
from rolloutengine.models import ModelRequest, ModelTurn, TokenUsage, TraceMode
from starlette.middleware.trustedhost import TrustedHostMiddleware
from taskcompendium.grading_result import Outcome
from taskcompendium.models import TaskSpec, TextMessage

from experiments.post_training.office.plans import plans

from .corpus import Split, engine, rollout
from .measure import ARCHIVE_SHA256, SETTINGS
from .panel import Observation, compare

DEFAULT_ARCHIVE = Path("outputs/office/office-v1.zip")
OFFICE_DIGEST = "61d26f6da993baa8ff6c4e8ead3f133b1f50263b68e6a24933c17ca987d3db51"
DESK_DIGEST = "4b2c8904f110e29d5dc87f058dab4e15eb339f2618eb1d77602422bb5e05368d"
GUIDED_DIGEST = "c018a7340961b34a0a4120c4103e7835cbd13b7cea4c963fa28517d0675a0b24"
REVIEWED_DIGEST = "bba1cc8d0b5648e294e63a31b28357da0dc33f93bec051a5403f37ff8139fcc9"
REVIEWED_GUIDED_DIGEST = "a6d98572d21fb96a098d258b566c6a4d45064577db9cc4d9f7696733dc0bdf91"
DESK_PAIRS = {DESK_DIGEST: GUIDED_DIGEST, REVIEWED_DIGEST: REVIEWED_GUIDED_DIGEST}
BRIEF_DIGEST = "7f15533797ca9a4624221dca62c41ec9e6129ed09c91af5ea172dc6f9daf83e9"
FRESH_DIGEST = "0403a6d21e2377e89d03e594dc7862298ef79db8807326edf0b3fdfa9ed4b31e"
ATOMIC_DIGEST = "f5633f9ef652fd506ad3050af0584c277908d08edbdaa13ebebdab728ccdbcdc"
SCALE_DIGEST = "7a4c4b3d6458e0e872397c012d862a3104570f25deb0c5f213e64a38d56f33f4"
FRESH_RELEASES = {FRESH_DIGEST, ATOMIC_DIGEST, SCALE_DIGEST}
WEB = Path(__file__).with_name("web")


@dataclass(frozen=True)
class Catalog:
    rows: dict[str, str]
    entries: list[dict]
    search: dict[str, str]
    scores: dict[str, list[dict]]
    coverage: dict | None = None


def paired_scores(directory: Path, groups: dict[str, list[TaskSpec]]) -> dict[str, list[dict]]:
    """Accept scores only for the exact panel and matching decoding settings."""
    paths = (directory / "matched.json", directory / "candidate.json")
    if not all(path.is_file() for path in paths):
        return {}
    observations: list[list[Observation]] = []
    for path in paths:
        report = json.loads(path.read_text())
        if any(report[key] != value for key, value in SETTINGS.items()):
            raise ValueError(f"Unexpected scoring settings in {path}")
        observations.append([Observation(**row) for row in report["observations"]])
    compare(groups, observations[0], observations[1])
    scores = {task.id: [] for tasks in groups.values() for task in tasks}
    for run in observations:
        for row in run:
            scores[row.task_id].append({"pass": row.reward == 1, "stop": row.stop_reason})
    return scores


def office_catalog(data: bytes) -> Catalog:
    rows, entries, search = {}, {}, {}
    ordered = {p.key: p.ordered for p in plans()}
    with ZipFile(io.BytesIO(data)) as release:
        summary = json.loads(release.read("validated.json"))
        for split in (Split.FAMILY, Split.BOTH, Split.TRAIN, Split.APPLICATION):
            path = f"{split}.parquet"
            if path not in summary["files"]:
                continue
            table = pq.read_table(io.BytesIO(release.read(path)), columns=["task_spec"])
            for raw in table["task_spec"].to_pylist():
                row = json.loads(raw)
                key, labels = row["id"], row["labels"]
                text = row["context"]["events"][0]["content"]
                cases = row["environment_requirements"]["tool_providers"]["festival"]["initial_state"]["cases"]
                (target,) = [c for c in cases.values() if c["contact"] in text and c["subject"] in text]
                apps = labels["apps"].split(",")
                rows[key] = raw
                entries[key] = dict(
                    id=key,
                    apps=apps,
                    split=split,
                    rule=labels["family"],
                    action=target["contact"],
                    subject=target["subject"],
                    suite=labels["suite"],
                    ordered=ordered[key],
                )
                search[key] = " ".join((key, *apps, labels["family"], labels["suite"], text)).lower().replace("_", " ")
    if sum(e["ordered"] for e in entries.values()) != summary["dependent"]:
        raise ValueError("Prerequisites differ from the pinned release")
    coverage = dict(
        families=summary["families"],
        ordered=summary["dependent"],
        rollouts=summary["rollouts"],
        controls=summary["controls"],
        suites={k: list(v.APPS) for k, v in SUITES.items()},
    )
    return Catalog(rows, list(entries.values()), search, {}, coverage)


def catalog(path: Path) -> Catalog:
    """Index searchable metadata and keep the original private TaskSpecs on the server."""
    data = path.read_bytes()
    if sha256(data).hexdigest() == OFFICE_DIGEST:
        return office_catalog(data)
    if sha256(data).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Expected the pinned Office v1 or Festival v3 archive")
    rows = {}
    entries = []
    search = {}
    with ZipFile(io.BytesIO(data)) as release:
        panel = json.loads(release.read("v3/panel.json"))
        groups = {key: group for group, keys in panel.items() for key in keys}
        for split in Split:
            table = pq.read_table(io.BytesIO(release.read(f"v3/parquet/{split}.parquet")), columns=["task_spec"])
            for raw in table["task_spec"].to_pylist():
                row = json.loads(raw)
                key, labels = row["id"], row["labels"]
                rows[key] = raw
                apps = [labels[k] for k in ("source_app", "service_a", "service_b") if k in labels]
                action = key.split(".")[-1]
                if apps[0] in ATTENDANCE:
                    names = {fn.__name__ for fn in ATTENDANCE[apps[0]].actions}
                    (action,) = names.intersection(key.split("."))
                entries.append(
                    dict(
                        id=key, apps=apps, split=split, action=action, rule=labels.get("coverage"), group=groups.get(key)
                    )
                )
                text = row["context"]["events"][0]["content"]
                search[key] = " ".join((key, *apps, text)).lower().replace("_", " ")
    tasks = {group: [TaskSpec.model_validate_json(rows[key]) for key in keys] for group, keys in panel.items()}
    return Catalog(rows, entries, search, paired_scores(path.parent, tasks))


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: str = Field(max_length=70)
    arguments: dict[str, JsonValue] = Field(max_length=8)


class Attempt(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    actions: list[Action]
    check: bool = False


def action_limit(task: TaskSpec) -> int:
    # Reserve a final assistant turn to finish the rollout.
    limit = rollout(task, TraceMode.MESSAGES).limits.max_turns
    assert limit is not None
    return limit - 1


def inspections(task: TaskSpec) -> list[Action]:
    """Use only inspection operations and group names advertised in the schema."""
    calls = []
    for tool in task.interaction_tools:
        if tool.name.startswith("inspect_"):
            props = tool.parameters["properties"]
            groups = props.get("group", {}).get("enum", [])
            calls.extend(Action(name=tool.name, arguments={"group": group}) for group in groups)
            if not groups:
                calls.append(Action(name=tool.name, arguments={}))
    return calls


def desk_digest(path: Path) -> str:
    digest = sha256(path.read_bytes()).hexdigest()
    if digest not in {BRIEF_DIGEST, *FRESH_RELEASES, *DESK_PAIRS, *DESK_PAIRS.values()}:
        raise ValueError("Unexpected service desk release")
    return digest


def fresh_digest(path: Path) -> str:
    digest = desk_digest(path)
    if digest not in FRESH_RELEASES:
        raise ValueError("Expected a fresh desk release")
    return digest


def desk_catalog(path: Path, digest: str = DESK_DIGEST) -> dict[str, TaskSpec]:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("Unexpected service desk release")
    table = pq.read_table(io.BytesIO(raw), columns=["task_spec"])
    tasks = [TaskSpec.model_validate_json(row) for row in table["task_spec"].to_pylist()]
    return {task.id: task for task in tasks}


def desk_results(path: Path, tasks: dict[str, TaskSpec], digest: str) -> dict[str, dict]:
    artifact = json.loads(path.read_text())
    results = artifact["results"]
    if artifact["archive"] != digest or set(results) != set(tasks):
        raise ValueError("Desk results do not match the release")
    return results


def browser(
    index: Catalog,
    desk: dict[str, TaskSpec] | None = None,
    results: dict[str, dict] | None = None,
    *,
    inherited: dict[str, list[list[Action]]] | None = None,
    prior_results: dict[str, list[dict]] | None = None,
) -> FastAPI:
    """Expose the catalog and stateless tool replays on loopback only."""
    app = FastAPI(openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    runtime = engine()
    prefixes = inherited or {}

    @app.middleware("http")
    async def private(request: Request, call_next):
        if request.url.path.startswith("/api/") and request.headers.get("sec-fetch-site") in {"cross-site", "same-site"}:
            return JSONResponse({}, status_code=403)
        if request.method == "POST" and request.headers.get("origin") != str(request.base_url).rstrip("/"):
            return JSONResponse({}, status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'; form-action 'none'"
        )
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.get("/api/catalog")
    async def listing():
        return {"workflows": index.entries, "scores": index.scores, "coverage": index.coverage, "desk": bool(desk)}

    @app.get("/api/search")
    async def search(q: str):
        terms = q.lower().replace("_", " ").split()
        return [key for key, text in index.search.items() if all(term in text for term in terms)]

    def task_for(key: str) -> TaskSpec:
        if key not in index.rows:
            raise HTTPException(404, "Unknown workflow")
        return TaskSpec.model_validate_json(index.rows[key])

    async def replay(task: TaskSpec, batches: list[list[Action]]) -> tuple[list[dict], bool]:
        turns = iter(enumerate(batches))

        async def respond(request: ModelRequest) -> ModelTurn:
            message: dict = {"role": "assistant", "content": ""}
            if batch := next(turns, None):
                step, actions = batch
                message["tool_calls"] = [
                    {
                        "id": f"{step}-{i}",
                        "type": "function",
                        "function": {"name": action.name, "arguments": json.dumps(action.arguments)},
                    }
                    for i, action in enumerate(actions)
                ]
            return ModelTurn(message, (), (), None, "stop", usage=TokenUsage(0, 0))

        result = await runtime.run_task(rollout(task, TraceMode.MESSAGES), respond)
        if result.grade.status != Outcome.GRADED:
            raise HTTPException(500, "Could not grade the attempt")
        messages = result.rollout.conversations[0].messages
        outputs = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        if len(outputs) != sum(map(len, batches)):
            raise HTTPException(422, "The engine stopped before completing these actions")
        return outputs, result.grade.reward == 1

    @app.get("/api/desk")
    async def service_desk():
        tasks = []
        descriptions = {t.name: t.description for t in next(iter(desk.values())).interaction_tools} if desk else {}
        for task in (desk or {}).values():
            event = task.context.events[0]
            assert isinstance(event, TextMessage)
            tasks.append(
                dict(
                    id=task.id,
                    message=event.content,
                    apps=task.labels["apps"],
                    business=task.labels.get("business"),
                    result=results.get(task.id) if results else None,
                )
            )
        return {
            "tasks": tasks,
            "tools": [
                dict(
                    name=name,
                    method=ep.method,
                    path=ep.path,
                    service=SERVICES[ep.execute.__module__],
                    description=descriptions.get(name),
                    parameters=ep.definition.parameters,
                )
                for name, ep in ROUTES.items()
            ],
        }

    @app.post("/api/desk/{key}")
    async def service_attempt(key: str, body: Attempt):
        if not desk or key not in desk:
            raise HTTPException(404, "Unknown service workflow")
        task = desk[key]
        limit = action_limit(task) - 1
        if len(body.actions) > limit or any(a.name not in ROUTES for a in body.actions):
            raise HTTPException(422, "Invalid action or limit exceeded")
        reads = [
            Action(name=name, arguments={})
            for name in (
                "list_tickets",
                "list_users",
                "list_invoices",
                "list_refunds",
                "list_credit_notes",
                "list_calendars",
            )
        ]
        reads.append(Action(name="list_events", arguments={"calendarId": "primary"}))
        # Discover IDs with public reads. Inspect balances after the user's changes.
        (directory, bills), _ = await replay(task, [[reads[0], reads[2]]])
        comments = [Action(name="list_ticket_comments", arguments={"ticket_id": t["id"]}) for t in directory["tickets"]]
        accounts = [Action(name="retrieve_customer", arguments={"customer": i["customer"]}) for i in bills["data"]]
        base = len(reads)
        reads.extend(comments + accounts)
        outputs, passed = await replay(task, [[a] for a in body.actions] + [reads])
        final = outputs[-len(reads) :]
        tickets, users, invoices, refunds, notes, calendars, events = final[:base]
        messages = final[base : base + len(comments)]
        return dict(
            comments={t["id"]: c["comments"] for t, c in zip(tickets["tickets"], messages, strict=True)},
            balances={c["id"]: c["balance"] for c in final[base + len(comments) :]},
            results=outputs[: -len(reads)],
            limit=limit,
            passed=passed if body.check else None,
            tickets=tickets["tickets"],
            users=users["users"],
            invoices=invoices["data"],
            refunds=refunds["data"],
            notes=notes["data"],
            calendars=calendars["items"],
            events=events["items"],
        )

    @app.get("/api/tasks/{key}")
    async def describe(key: str):
        task = task_for(key)
        event = task.context.events[0]
        assert isinstance(event, TextMessage)
        reads = inspections(task)
        prefix = prefixes.get(key, [])
        if prefix:
            reads = [action for batch in prefix for action in batch]
            if prior_results is None:
                records, _ = await replay(task, prefix)
            else:
                # Historical lookups predate the external event that changed the live records.
                records = prior_results[key]
                assert len(records) == len(reads)
        elif task.source.dataset == "office":
            reads = [Action(name="search_cases", arguments={"query": ""})]
            summaries, _ = await replay(task, [reads])
            opens = [Action(name="open_case", arguments={"case_id": k}) for k in summaries[0]]
            cases, _ = await replay(task, [opens])
            lookups = [
                Action(name="read_record", arguments={"record_id": rid}) for c in cases for rid in c["links"].values()
            ]
            records, _ = await replay(task, [lookups])
            reads += opens + lookups
            records = summaries + cases + records
        else:
            records, _ = await replay(task, [reads])
        return {
            "instruction": event.content,
            "tools": [
                {
                    "name": tool.name,
                    "parameters": tool.parameters,
                    "description": tool.description,
                    **(
                        {"app": OPERATIONS[tool.name][0]}
                        if tool.name in OPERATIONS and task.source.dataset == "office"
                        else {}
                    ),
                }
                for tool in task.interaction_tools
            ],
            "reads": reads,
            "records": records,
            "limit": action_limit(task) - len(prefix),
            **({"prior_turn_sizes": [len(batch) for batch in prefix]} if prefix else {}),
        }

    @app.post("/api/tasks/{key}")
    async def attempt(key: str, body: Attempt):
        task = task_for(key)
        allowed = {tool.name for tool in task.interaction_tools}
        prefix = prefixes.get(key, [])
        if len(prefix) + len(body.actions) > action_limit(task):
            raise HTTPException(422, "Undo an action or reset to continue")
        if any(action.name not in allowed for action in body.actions):
            raise HTTPException(422, "Unknown tool")
        outputs, passed = await replay(task, [*prefix, *([action] for action in body.actions)])
        return {"results": outputs[sum(map(len, prefix)) :], "passed": passed if body.check else None}

    app.mount("/", StaticFiles(directory=WEB, html=True))
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--desk", type=Path)
    parser.add_argument("--desk-results", type=Path)
    parser.add_argument("--desk-control", type=Path)
    parser.add_argument("--desk-full", type=Path)
    parser.add_argument("--desk-fresh", type=Path)
    parser.add_argument("--desk-fresh-results", type=Path)
    args = parser.parse_args()
    digest = desk_digest(args.desk) if args.desk else None
    desk = desk_catalog(args.desk, digest) if digest else None
    results = None
    if args.desk_results:
        if not desk or not digest:
            parser.error("--desk-results requires --desk")
        results = desk_results(args.desk_results, desk, digest)
    if args.desk_control:
        control = json.loads(args.desk_control.read_text())
        matching = REVIEWED_GUIDED_DIGEST if digest == BRIEF_DIGEST else digest
        if not results or DESK_PAIRS.get(control["archive"]) != matching or set(control["results"]) != set(results):
            raise ValueError("A comparison needs matched guided and original results")
        for key, result in results.items():
            result["control"] = control["results"][key]
    if args.desk_full:
        full = json.loads(args.desk_full.read_text())
        if (
            not results
            or not args.desk_control
            or digest != BRIEF_DIGEST
            or full["archive"] != REVIEWED_GUIDED_DIGEST
            or set(full["results"]) != set(results)
        ):
            raise ValueError("Expected matching schema, brief and full results")
        for key, result in results.items():
            result["full"] = full["results"][key]
    if args.desk_fresh_results and not args.desk_fresh:
        parser.error("--desk-fresh-results requires --desk-fresh")
    if args.desk_fresh:
        if digest != BRIEF_DIGEST or not desk:
            parser.error("Combine fresh cases only with the brief desk release")
        release = fresh_digest(args.desk_fresh)
        fresh = desk_catalog(args.desk_fresh, release)
        if any(t.interaction_tools != next(iter(desk.values())).interaction_tools for t in fresh.values()):
            raise ValueError("Incompatible desk tool descriptions")
        if args.desk_fresh_results:
            results = desk_results(args.desk_fresh_results, fresh, release) | (results or {})
        desk = fresh | desk
    uvicorn.run(
        browser(catalog(args.archive), desk, results),
        host="127.0.0.1",
        port=args.port,
        access_log=False,
        proxy_headers=False,
    )


if __name__ == "__main__":
    main()
