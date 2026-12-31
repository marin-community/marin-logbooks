# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Serve only interactive requests, tool schemas and replies, never a score or stored transcript."""

import argparse
import json
import secrets
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from rolloutengine.harness.office.desk import DeskSession, DeskSetup
from starlette.middleware.trustedhost import TrustedHostMiddleware
from taskcompendium.models import TextMessage

from experiments.post_training.festival.browser import FRESH_DIGEST, desk_catalog

ARMS = ("a", "b", "c")


def serve(archive: Path, out: Path, port: int):
    tasks = list(desk_catalog(archive, FRESH_DIGEST).values())
    schemas = [t.model_dump(mode="json") for t in tasks[0].interaction_tools]
    assert all(task.interaction_tools == tasks[0].interaction_tools for task in tasks)
    app = FastAPI(openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1"])
    out.mkdir(mode=0o700)
    tokens = {secrets.token_hex(16): arm for arm in ARMS}
    print(json.dumps(tokens), flush=True)
    sessions = {}
    turns = {}
    prompts = {}
    for i, task in enumerate(tasks, 1):
        msg = task.context.events[0]
        assert isinstance(msg, TextMessage)
        prompts[str(i)] = msg.content
        for arm in ARMS:
            setup = DeskSetup.model_validate(task.environment_requirements.tool_providers["festival"].initial_state)
            sessions[arm, str(i)] = DeskSession(setup.model_copy(deep=True))
            turns[arm, str(i)] = 0

    @app.post("/{key}")
    async def dispatch(key: str, request: Request):
        if (
            key not in tokens
            or request.headers.get("origin")
            or request.headers.get("content-type") != "application/json"
        ):
            raise HTTPException(403)
        arm = tokens[key]
        body = await request.json()
        if body == "tools":
            return schemas
        if body == "prompts":
            return prompts
        if not isinstance(body, dict) or any(i not in prompts for i in body):
            raise HTTPException(400)
        for i, batch in body.items():
            if not isinstance(batch, list) or not 1 <= len(batch) <= 20 or turns[arm, i] >= 16:
                raise HTTPException(400)
            for entry in batch:
                if (
                    not isinstance(entry, list)
                    or len(entry) != 2
                    or not isinstance(entry[0], str)
                    or not isinstance(entry[1], dict)
                ):
                    raise HTTPException(400)
        answers = {}
        for i, batch in body.items():
            session = sessions[arm, i]
            replies = []
            for name, args in batch:
                reply = await session.call(name, args)
                replies.append(json.loads(reply.content))
            turns[arm, i] += 1
            with (out / f"{arm}.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(i=i, calls=batch, replies=replies)) + "\n")
            answers[i] = replies
        return answers

    uvicorn.run(app, host="127.0.0.1", port=port, access_log=False, proxy_headers=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("port", type=int)
    args = parser.parse_args()
    serve(args.archive, args.out, args.port)
