# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Regression checks for the isolated API transfer panel."""

import json

import pytest
from rolloutengine.harness.office.ecosystems import ServiceSession, Setup


@pytest.mark.asyncio
async def test_failed_batch_does_not_apply_earlier_valid_adjustments():
    product = dict(id=71, stock_quantity=3, stock_status="instock", regular_price="19.50")
    session = ServiceSession(Setup(service="woocommerce", records={"71": product}, catalog={}, descriptions={}))
    initial = session.snapshot()
    mixed = [dict(id=71, stock_quantity=0), dict(id=72, stock_quantity=4)]
    response = await session.call("batch_products", dict(update=mixed))
    assert json.loads(response.content)["status"] == 404
    assert session.snapshot() == initial
    await session.call("batch_products", dict(update=mixed[:1]))
    result = json.loads((await session.call("get_product", dict(id=71))).content)
    assert result == dict(product, stock_status="outofstock", stock_quantity=0)


@pytest.mark.asyncio
async def test_undo_cannot_hide_edits_to_unrelated_fields_and_services_are_isolated():
    original = dict(id="p", description="a", public=True, uris=[])
    session = ServiceSession(Setup(service="spotify", records={"p": original}, catalog={}, descriptions={}))
    request = await session.call("get_task", {"task_id": "p"})
    assert "error" in json.loads(request.content)
    for value in (False, True):
        await session.call("change_playlist_details", dict(playlist_id="p", public=value))
    snapshot = session.snapshot()
    await session.close()
    assert snapshot.value == {"records": {"p": original}, "changed": [["p", "public"]]}


@pytest.mark.asyncio
async def test_case_insensitive_paths_cannot_overwrite_a_different_document():
    records = {
        "/a": {".tag": "folder", "path_display": "/A"},
        "/a/x": {".tag": "file", "content_hash": "1"},
        "/a/y": {".tag": "file", "content_hash": "2"},
    }
    session = ServiceSession(Setup(service="dropbox", records=records, catalog={}, descriptions={}))
    result = await session.call("files_move_v2", dict(from_path="/A/x", to_path="/a/Y"))
    assert "error" in json.loads(result.content)
    assert session.snapshot().value == {"records": records, "changed": []}
