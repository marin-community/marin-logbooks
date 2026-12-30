# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check the local service desk request subset against externally downloaded specifications."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import yaml
from rolloutengine.harness.office.desk import ROUTES, SERVICES

DIGESTS = {
    "stripe.json": "7cff4cc46d0654101a36a3302f7544640f5f73e4f3cad6f264f0e23c19fa1776",
    "zendesk.yaml": "7bea5ecf0a62caf7d6bb67e283de68b1bcfddb701d05d5f567acca7ecc80b99d",
    "calendar.json": "6fa4f0aa8a6758948226f7f6a2c6fe81fa11ac345e1c22d7c4c285665eb64de5",
}


def resolve(doc: dict, node: dict) -> dict:
    if "$ref" not in node:
        return node
    name = node["$ref"]
    if not name.startswith("#/"):
        return doc["schemas"][name]
    for key in name[2:].split("/"):
        doc = doc[key]
    return doc


def check_shape(local: dict, doc: dict, node: dict, remote: dict):
    """Reject invented input fields or type mismatches, including nested patch fields."""
    node = resolve(local, node.get("anyOf", [node])[0])
    remote = resolve(doc, remote)
    if "oneOf" in remote:
        (remote,) = [branch for branch in remote["oneOf"] if branch.get("type") == node.get("type")]
    if node.get("type") != remote.get("type"):
        raise ValueError((node.get("title"), node.get("type"), remote.get("type")))
    if "enum" in node and "enum" in remote and not set(node["enum"]) <= set(remote["enum"]):
        raise ValueError(node["enum"])
    if node["type"] == "array":
        check_shape(local, doc, node["items"], remote["items"])
    for name, field in node.get("properties", {}).items():
        check_shape(local, doc, field, remote["properties"][name])


def check(directory: Path):
    docs = {}
    for name, digest in DIGESTS.items():
        raw = (directory / name).read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"Review changed upstream schema before updating {name}")
        docs[name] = json.loads(raw) if name.endswith(".json") else yaml.load(raw, Loader=yaml.CBaseLoader)
    for name, endpoint in ROUTES.items():
        service = SERVICES[endpoint.execute.__module__]
        if service == "Google Calendar":
            doc = docs["calendar.json"]
            _, resource, method = endpoint.operation.split(".")
            operation = doc["resources"][resource]["methods"][method]
            if (operation["httpMethod"], "/" + operation["path"], operation["id"]) != (
                endpoint.method,
                endpoint.path,
                endpoint.operation,
            ):
                raise ValueError(name)
            params = operation.get("parameters", {}).copy()
            request = resolve(doc, operation.get("request", {}))
        else:
            doc = docs["stripe.json" if service == "Stripe" else "zendesk.yaml"]
            path = doc["paths"][endpoint.path]
            operation = path[endpoint.method.lower()]
            if operation["operationId"] != endpoint.operation:
                raise ValueError(name)
            params = {}
            for part in (path, operation):
                for item in part.get("parameters", []):
                    p = resolve(doc, item)
                    params[p["name"]] = p["schema"]
            request = {}
            if "requestBody" in operation:
                content = resolve(doc, operation["requestBody"])["content"]
                request = resolve(doc, next(iter(content.values()))["schema"])
        params.update(request.get("properties", {}))
        local = endpoint.body.model_json_schema()
        if not set(request.get("required", [])) <= set(local.get("required", [])):
            raise ValueError(name)
        check_shape(local, doc, local, dict(type="object", properties=params))
        print(f"{service} {endpoint.method} {endpoint.path} -> {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    check(parser.parse_args().directory)
