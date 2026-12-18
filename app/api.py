import asyncio
import html
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager

import anyio
import asyncpg
import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import Field, ValidationError
from typing import Literal

from .agent import Strict, Turn, confirm, trace_for
from .common import (
    CONFIG,
    DOMAIN,
    LIMIT,
    MODEL,
    VERSION,
    consume,
    database,
    headers,
    identify,
    internal,
    space_of,
)
from .model import Stop, elapsed
from .search import Encoder, index, rebuild, upsert_memory


@asynccontextmanager
async def lifespan(app):
    state = app.state
    state.db = await database()
    state.encoder = Encoder()
    state.capacity = asyncio.Semaphore(LIMIT["parallel"])
    await state.db.execute(
        "UPDATE requests SET state='cancelled' WHERE state='running'"
    )
    async with httpx.AsyncClient(
        timeout=LIMIT["timeout"], trust_env=False
    ) as state.http:
        yield
    await state.db.close()


app = FastAPI(lifespan=lifespan)


class Message(Strict):
    session: str = Field(min_length=1, max_length=64)
    key: str = Field(min_length=1, max_length=100)
    text: str = Field(min_length=1, max_length=1500, pattern=r"\S")


class Memory(Strict):
    operation: Literal["remember", "update_memory", "delete_memory"]
    memory_key: str = Field(pattern=r"^[\w-]{1,64}$")
    value: str = Field(default="", max_length=350)


class Confirmation(Strict):
    session: str
    proposal: str
    key: str = Field(min_length=1, max_length=100)


@app.get("/health")
async def health():
    db = app.state.db
    vector = await db.fetchval("SELECT '[1]'::vector <=> '[1]'::vector")

    async def ready(url):
        try:
            return (
                await app.state.http.get(
                    url + "/health",
                    headers=headers("alice", "main") if url == DOMAIN else {},
                    timeout=3,
                )
            ).is_success
        except httpx.HTTPError:
            return False

    return {
        "postgres": True,
        "vector": vector == 0,
        "domain": await ready(DOMAIN),
        "llm": await ready(MODEL),
        "version": VERSION,
        "config": CONFIG,
        "indexed": await db.fetchval("SELECT count(*) FROM documents WHERE current"),
    }


@app.post("/seed")
async def seed(request: Request):
    internal(request)
    await index(app.state.db, app.state.encoder)
    result = await app.state.http.post(
        DOMAIN + "/seed", headers=headers("alice", space_of(request))
    )
    result.raise_for_status()
    return await health()


@app.post("/rebuild")
async def reindex(request: Request):
    internal(request)
    await rebuild(app.state.db, app.state.encoder, space_of(request))
    return {"rebuilt": True}


@app.post("/memory")
async def memory(item: Memory, request: Request):
    owner = identify(request)["user_id"]
    space = space_of(request)
    deletion = item.operation == "delete_memory"
    if not deletion and not item.value.strip():
        raise HTTPException(422, "Пустой факт")
    async with app.state.db.acquire() as db, db.transaction():
        stale = deletion and await consume(db, space, "stale_vector_memory")
        version = await upsert_memory(
            db,
            app.state.encoder,
            space,
            owner,
            item.memory_key,
            "" if deletion else item.value,
            item.operation,
            stale,
        )
        if not version:
            raise HTTPException(409, "Неверное состояние записи")
        if item.operation != "remember":
            await db.execute(
                """UPDATE requests SET trace=coalesce(trace,'{}')||'{"forget_history":true}'::jsonb
                WHERE space=$1 AND owner=$2""",
                space,
                owner,
            )
    return {"id": item.memory_key, "version": version, "deleted": deletion}


@app.post("/confirm")
async def confirmation(item: Confirmation, request: Request):
    try:
        async with asyncio.timeout(LIMIT["timeout"]):
            return await confirm(
                app.state,
                space_of(request),
                identify(request),
                item.session,
                item.proposal,
                item.key,
            )
    except asyncpg.UniqueViolationError:
        raise HTTPException(409, "Этот ключ уже занят")
    except Stop as exc:
        raise HTTPException(409 if str(exc) == "invalid_proposal" else 503, str(exc))
    except TimeoutError:
        raise HTTPException(504, "Истёк срок операции")


def event(kind, value):
    return (
        "event: " + kind + "\ndata: " + json.dumps(value, ensure_ascii=False) + "\n\n"
    )


async def generate(turn, ident, text, started):
    trace = turn.trace
    chunks = []
    status = "cancelled"
    try:
        yield event("start", {"request_id": ident, "config": CONFIG})
        async with asyncio.timeout_at(started + LIMIT["timeout"]), turn.state.capacity:
            async for delta in turn.answer(text):
                if delta.strip() and trace["first_ms"] is None:
                    trace["first_ms"] = elapsed(started)
                chunks.append(delta)
                trace["delivery"] = {
                    "fragments": len(chunks),
                    "last_ms": elapsed(started),
                }
                yield event("text", delta)
            if trace["first_ms"] is None:
                raise Stop("empty")
            status = "done"
    except (Stop, TimeoutError, ValidationError) as exc:
        status = "failed"
        trace["error"] = str(exc) if isinstance(exc, Stop) else type(exc).__name__
    except Exception:
        logging.exception("Request %s", ident)
        status = "failed"
        trace["error"] = "internal"
    finally:
        trace.update(state=status, ms=elapsed(started), request_id=ident)
        trace["stages"].append(
            {"name": "persist", "state": status, "start_ms": trace["ms"]}
        )
        with anyio.CancelScope(shield=True):
            await turn.state.db.execute(
                """UPDATE requests SET state=$2, answer=$3,
                trace=coalesce(trace,'{}')||$4::jsonb WHERE id=$1""",
                ident,
                status,
                "".join(chunks),
                trace,
            )
    yield event(
        "end",
        {
            "state": status,
            "error": trace.get("error"),
            "proposal": trace.get("proposal"),
        },
    )


@app.post("/chat")
async def chat(item: Message, request: Request):
    started = time.monotonic()
    user = identify(request)
    owner = user["user_id"]
    space = space_of(request)
    ident = uuid.uuid4().hex
    db = app.state.db
    try:
        await db.execute(
            """INSERT INTO requests(space,owner,session,key,id,question,version,state)
            VALUES($1,$2,$3,$4,$5,$6,$7,'running')""",
            space,
            owner,
            item.session,
            item.key,
            ident,
            item.text,
            CONFIG,
        )
    except asyncpg.UniqueViolationError:
        prev = await db.fetchrow(
            "SELECT * FROM requests WHERE space=$1 AND owner=$2 AND key=$3",
            space,
            owner,
            item.key,
        )
        if (
            not prev
            or prev["question"] != item.text
            or prev["session"] != item.session
            or prev["state"] != "done"
        ):
            raise HTTPException(409, "Конфликт запроса или занят диалог")
        replay = [
            event("start", {"request_id": prev["id"], "replay": True}),
            event("text", prev["answer"]),
            event("end", {"state": "done", "proposal": prev["trace"].get("proposal")}),
        ]
        return StreamingResponse(iter(replay), media_type="text/event-stream")
    turn = Turn(app.state, user, space, item.session, trace_for(user, item.session))
    return StreamingResponse(
        generate(turn, ident, item.text, started), media_type="text/event-stream"
    )


@app.get("/history/{session}")
async def history(session: str, request: Request):
    return [
        dict(row)
        for row in await app.state.db.fetch(
            """SELECT id,question,answer,state,version
        FROM requests WHERE space=$1 AND owner=$2 AND session=$3 ORDER BY created""",
            space_of(request),
            identify(request)["user_id"],
            session,
        )
    ]


@app.get("/trace/{ident}")
async def trace(ident: str, request: Request):
    row = await app.state.db.fetchrow(
        "SELECT trace,state FROM requests WHERE space=$1 AND owner=$2 AND id=$3",
        space_of(request),
        identify(request)["user_id"],
        ident,
    )
    if not row:
        raise HTTPException(404)
    return row["trace"] or {"state": row["state"]}


@app.get("/traces", response_class=HTMLResponse)
async def traces(request: Request):
    internal(request)
    rows = await app.state.db.fetch(
        """SELECT id,version,state,question,trace FROM requests
        WHERE space=$1 ORDER BY created DESC LIMIT 100""",
        space_of(request),
    )
    page = [
        "<meta charset=utf-8><title>NimbusDesk</title><style>body{font:16px system-ui;max-width:1000px;margin:3em auto}details{padding:1em;border-bottom:1px solid #ccc}pre{white-space:pre-wrap}summary{cursor:pointer}</style><h1>NimbusDesk · Трассы</h1>"
    ]
    for row in rows:
        label = " · ".join(
            [row["id"][:8], row["version"], row["state"], row["question"]]
        )
        data = json.dumps(row["trace"], ensure_ascii=False, indent=2)
        page.append(
            f"<details><summary>{html.escape(label)}</summary><pre>{html.escape(data)}</pre></details>"
        )
    return "".join(page)
