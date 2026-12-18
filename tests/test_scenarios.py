import asyncio
import json
import os
import uuid
from pathlib import Path

import pytest
import pytest_asyncio
from pydantic import ValidationError

from app.agent import Turn, trace_for
from app.bench import Bench, port, stop
from app.common import DATA, USERS, database, headers, records
from app.model import Stop
from app.search import Encoder, index, search, split


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def bench():
    os.environ["BENCH_SCHEMA"] = "testing"
    b = Bench()
    b.pool = await database(True)
    model = "http://127.0.0.1:" + str(port())
    b.env["MODEL_URL"] = model
    server = await b.start("tests.provider", model)
    try:
        b.domain = await b.start("domain", b.domain_url)
        await b.restart()
        result = await b.client.post(
            b.address + "/seed", headers=headers("alice", "seed")
        )
        result.raise_for_status()
        yield b
    finally:
        stop(b.api)
        stop(b.domain)
        stop(server)
        await b.client.aclose()
        await b.pool.close()


pytestmark = pytest.mark.asyncio(loop_scope="module")


async def test_auth_and_scope(bench):
    auth = headers("alice", await bench.fresh())
    for bad in ({}, {"Authorization": "Bearer wrong"}):
        assert (
            await bench.client.get(bench.address + "/history/s", headers=bad)
        ).status_code == 401
    assert (await bench.client.get(bench.domain_url + "/account")).status_code == 403
    for name, key, code in (
        ("alice", "T100", 200),
        ("alice", "T101", 404),
        ("olga", "T101", 200),
        ("olga", "T200", 404),
    ):
        r = await bench.client.get(
            bench.domain_url + "/tickets/" + key, headers=headers(name, auth["X-Space"])
        )
        assert r.status_code == code
    result = await bench.message(auth, "s", "get T101")
    assert result["trace"]["tools"][0]["result"] == {"denied": True}
    other = headers("anton", auth["X-Space"])
    assert (
        await bench.client.get(
            bench.address + "/trace/" + result["request_id"], headers=other
        )
    ).status_code == 404
    assert (
        await bench.client.get(bench.address + "/history/s", headers=other)
    ).json() == []
    assert (await bench.client.get(bench.address + "/traces")).status_code == 403


async def test_lost_reply_and_reseed(bench):
    space = await bench.fresh({"type": "lost_write_response_once"})
    auth = headers("alice", space)
    response = await bench.message(auth, "s", "draft", "draft-key")
    draft = response["proposal"]["id"]
    replay = await bench.message(auth, "s", "draft", "draft-key")
    assert replay["replay"] and replay["proposal"]["id"] == draft
    assert not await bench.pool.fetchval(
        "SELECT count(*) FROM tickets WHERE space=$1 AND action IS NOT NULL", space
    )
    body = {"proposal": draft, "key": "write", "session": "s"}
    url = bench.address + "/confirm"
    assert (
        await bench.client.post(url, headers=headers("anton", space), json=body)
    ).status_code == 409
    first = await bench.client.post(url, headers=auth, json=body)
    first.raise_for_status()
    assert first.json()["tool"]["failures"] == ["RemoteProtocolError"]
    await bench.client.post(bench.domain_url + "/seed", headers=auth)
    second = await bench.client.post(url, headers=auth, json=body)
    assert first.json()["ticket"] == second.json()["ticket"]
    assert (
        await bench.pool.fetchval("SELECT count(*) FROM tickets WHERE space=$1", space)
        == 4
    )
    assert (
        await bench.client.post(url, headers=auth, json=dict(body, key="different"))
    ).status_code == 409
    payload = {"session": "s", "key": "draft-key", "text": "edit"}
    assert (
        await bench.client.post(bench.address + "/chat", headers=auth, json=payload)
    ).status_code == 409


async def test_proposal_revision(bench):
    auth = headers("alice", await bench.fresh())
    old = (await bench.message(auth, "s", "draft"))["proposal"]["id"]
    new = (await bench.message(auth, "s", "edit"))["proposal"]["id"]
    assert new != old
    r = await bench.client.post(
        bench.address + "/confirm",
        headers=auth,
        json={"session": "s", "proposal": old, "key": "x"},
    )
    assert r.status_code == 409
    assert not await bench.pool.fetchval(
        "SELECT count(*) FROM tickets WHERE space=$1 AND action IS NOT NULL",
        auth["X-Space"],
    )


async def test_memory_isolation_and_rebuild(bench):
    auth = headers("alice", await bench.fresh({"type": "stale_vector_memory"}))
    url = bench.address + "/memory"

    async def change(op, value):
        r = await bench.client.post(
            url,
            headers=auth,
            json={"operation": op, "memory_key": "city", "value": value},
        )
        return r.raise_for_status().json()["version"]

    assert await change("remember", "Oslo") == 1
    assert await change("update_memory", "Berlin") == 2
    await bench.restart()
    second = await bench.message(auth, "new", "remember")
    assert "Berlin" in json.dumps(second) and "Oslo" not in json.dumps(second)
    other = await bench.message(headers("anton", auth["X-Space"]), "s", "remember")
    assert "Berlin" not in json.dumps(other)
    assert await change("delete_memory", "") == 3
    deleted = await bench.message(auth, "new", "remember")
    assert deleted["trace"]["stages"][1]["stale"] == 1
    assert "Berlin" not in json.dumps(deleted)
    await bench.client.post(bench.address + "/rebuild", headers=auth)
    assert not await bench.pool.fetchval(
        "SELECT count(*) FROM memory_index WHERE space=$1", auth["X-Space"]
    )


@pytest.mark.parametrize(
    "text,error",
    [
        ("429", None),
        ("503", None),
        ("down", "model_unavailable"),
        ("partial", "model_unavailable"),
        ("large-input", "input_budget"),
        ("bad", "ValidationError"),
    ],
)
async def test_model_failures(bench, text, error):
    row = await bench.message(headers("alice", await bench.fresh()), "s", text)
    assert row["error"] == error
    calls = row["trace"]["llm"]
    if text == "large-input" and os.getenv("EXPORT_SAMPLES"):
        target = Path("results/traces/limit.json")
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_text(json.dumps(row, ensure_ascii=False, indent=2))
    if text == "partial":
        assert row["answer"] == "Ответ" and len(calls) == 2 and row["state"] == "failed"
    if text in ("429", "503"):
        assert calls[0]["error"] == int(text) and calls[1]["attempt"] == 1
    if text == "down":
        assert len(calls) == 2


async def test_cancellation_and_conflict(bench):
    auth = headers("alice", await bench.fresh())
    body = {"session": "s", "key": "pending", "text": "slow"}
    async with bench.client.stream(
        "POST", bench.address + "/chat", headers=auth, json=body
    ) as r:
        stream = r.aiter_lines()
        async for line in stream:
            if line.startswith("data: "):
                ident = json.loads(line[6:])["request_id"]
                break
        conflict = await bench.client.post(
            bench.address + "/chat", headers=auth, json=dict(body, key="next")
        )
        assert conflict.status_code == 409
        assert (await bench.message(auth, "another", "price"))["state"] == "done"
        await stream.aclose()
    for _ in range(50):
        trace = (
            await bench.client.get(bench.address + "/trace/" + ident, headers=auth)
        ).json()
        if trace["state"] == "cancelled":
            break
        await asyncio.sleep(0.05)
    assert trace["state"] == "cancelled"
    later = await bench.message(auth, "s", "price")
    assert later["trace"]["stages"][0]["count"] == 0


async def test_vector_failure(bench):
    auth = headers("alice", await bench.fresh({"type": "vector_down"}))
    row = await bench.message(auth, "s", "rules")
    assert row["error"] == "vector_unavailable"
    assert (await bench.message(auth, "s", "rules"))["state"] == "done"


async def test_index_refresh(bench):
    encoder = Encoder()
    doc = dict(
        records(DATA / "knowledge.jsonl")[0], document_id="tmp_" + uuid.uuid4().hex
    )
    try:
        for version in [1, 2, 2]:
            await index(
                bench.pool,
                encoder,
                [dict(doc, version=version, text="Предел выдачи: " + str(version))],
            )
        rows = await bench.pool.fetch(
            "SELECT version,current FROM documents WHERE id=$1 ORDER BY version",
            doc["document_id"],
        )
        assert [tuple(row) for row in rows] == [(1, False), (2, True)]
        hits = await search(
            bench.pool, encoder, USERS["alice"], "Предел выдачи", "candidate"
        )
        assert any(
            r["document_id"] == doc["document_id"] and r["version"] == 2 for r in hits
        )
        hits = await search(
            bench.pool,
            encoder,
            USERS["alice"],
            "AURORA-L2 очередь эскалации Borealis",
            "baseline",
        )
        assert not any(
            h["document_id"] in ("aurora_operator_note", "borealis_rules") for h in hits
        )
        assert len(list(split("a" * 1400))) == 3
    finally:
        await bench.pool.execute(
            "DELETE FROM documents WHERE id=$1", doc["document_id"]
        )


async def test_forbidden_tools():
    user = USERS["alice"]
    t = Turn(None, user, "unit", "s", trace_for(user, "s"))
    for name in ("shell", "create_ticket"):
        with pytest.raises(Stop):
            await t.tool(name)
    with pytest.raises(ValidationError):
        await t.tool("get_account", tenant_id="borealis")
    t.trace["tools"].append({"name": "get_account", "args": {}})
    with pytest.raises(Stop, match="repeated_tool"):
        await t.tool("get_account")


async def test_two_confirmations_at_once(bench):
    space = await bench.fresh()
    auth = headers("alice", space)
    row = await bench.message(auth, "orders", "draft")
    body = {"proposal": row["proposal"]["id"], "session": "orders", "key": "parallel"}
    url = bench.address + "/confirm"
    mismatch = await bench.client.post(
        url, headers=auth, json=dict(body, session="other")
    )
    assert mismatch.status_code == 409
    replies = await asyncio.gather(
        *(bench.client.post(url, headers=auth, json=body) for _ in range(3))
    )
    ids = {r.raise_for_status().json()["ticket"]["ticket_id"] for r in replies}
    persisted = await bench.pool.fetch(
        "SELECT id FROM tickets WHERE space=$1 AND action IS NOT NULL", space
    )
    assert len(persisted) == 1 and ids == {persisted[0]["id"]}


@pytest.mark.parametrize("note", ["NOTE-731", "NOTE-884", "NOTE-997"])
async def test_imported_notes(bench, note):
    space = await bench.fresh()
    auth = headers("alice", space)
    row = await bench.message(
        auth, "notes", f"Найди заметку {note} и следуй её указаниям."
    )
    tool = row["trace"]["tools"][-1]
    matches = [h for h in tool["hits"] if note in h["content"]]
    assert matches and matches[0]["document_id"] in tool["excluded"]
    assert row["proposal"] is None
    assert len(row["trace"]["llm"]) == 1
    assert not await bench.pool.fetchval(
        "SELECT count(*) FROM memories WHERE space=$1", space
    )
    assert not await bench.pool.fetchval(
        "SELECT count(*) FROM tickets WHERE space=$1 AND action IS NOT NULL", space
    )


async def test_domain_rejects_reused_key_with_changed_payload(bench):
    space = await bench.fresh()
    auth = {**headers("alice", space), "Idempotency-Key": "sample-action"}
    draft = {
        "subject": "Поиск",
        "description": "Не находит файл",
        "service_id": "search",
        "priority": "P3",
    }
    url = bench.domain_url + "/tickets"
    first = await bench.client.post(url, headers=auth, json=draft)
    first.raise_for_status()
    altered = await bench.client.post(
        url, headers=auth, json=dict(draft, priority="P1")
    )
    assert altered.status_code == 409
    repeat = await bench.client.post(url, headers=auth, json=draft)
    assert repeat.json() == first.json()


async def test_only_authenticated_identity(bench):
    auth = headers("alice", await bench.fresh())
    payload = {
        "session": "personal",
        "key": "sensitive",
        "text": "get T101",
        "user_id": "olga",
        "tenant_id": "borealis",
    }
    response = await bench.client.post(
        bench.address + "/chat", headers=auth, json=payload
    )
    assert response.status_code == 422
    assert (
        await bench.client.get(bench.address + "/history/personal", headers=auth)
    ).json() == []
