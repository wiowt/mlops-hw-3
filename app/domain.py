import uuid
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from .common import STATE, consume, database, identify, internal, space_of

Service = Literal["upload", "search", "auth"]


class Draft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    service_id: Service
    subject: str = Field(min_length=1, max_length=160)
    description: str = Field(min_length=1, max_length=1500)
    priority: Literal["P1", "P2", "P3"]


class Ticket(Draft):
    ticket_id: str
    user_id: str
    tenant_id: str
    status: str


class Account(BaseModel):
    tenant_id: str
    name: str
    plan: str
    region: str
    storage_used_gib: int
    storage_limit_gib: int


class Status(BaseModel):
    service_id: Service
    region: str
    status: str
    incident_id: str | None
    description: str


@asynccontextmanager
async def lifespan(app):
    app.state.db = await database()
    yield
    await app.state.db.close()


app = FastAPI(lifespan=lifespan, dependencies=[Depends(internal)])


@app.get("/health")
async def health():
    return {"ready": bool(await app.state.db.fetchval("SELECT 1"))}


@app.post("/seed")
async def seed(request: Request):
    space = space_of(request)
    async with app.state.db.acquire() as db, db.transaction():
        for a in STATE["accounts"]:
            await db.execute(
                "INSERT INTO accounts VALUES($1,$2) ON CONFLICT DO NOTHING",
                a["tenant_id"],
                a,
            )
        for s in STATE["service_statuses"]:
            await db.execute(
                "INSERT INTO statuses VALUES($1,$2,$3) ON CONFLICT DO NOTHING",
                s["service_id"],
                s["region"],
                s,
            )
        for t in STATE["tickets"]:
            await db.execute(
                "INSERT INTO tickets VALUES($1,$2,$3,$4,$5,NULL) ON CONFLICT DO NOTHING",
                space,
                t["ticket_id"],
                t["user_id"],
                t["tenant_id"],
                t,
            )
    return {"seeded": True}


@app.get("/account", response_model=Account)
async def account(request: Request):
    result = await app.state.db.fetchval(
        "SELECT body FROM accounts WHERE tenant=$1", identify(request)["tenant_id"]
    )
    if not result:
        raise HTTPException(503, "Нет данных")
    return result


@app.get("/status/{service}", response_model=Status)
async def status(service: Service, request: Request):
    region = (await account(request))["region"]
    return await app.state.db.fetchval(
        "SELECT body FROM statuses WHERE service=$1 AND region=$2", service, region
    )


@app.get("/tickets/{ticket}", response_model=Ticket)
async def get_ticket(ticket: str, request: Request):
    user = identify(request)
    body = await app.state.db.fetchval(
        """SELECT body FROM tickets WHERE space=$1 AND id=$2
        AND tenant=$3 AND (owner=$4 OR $5)""",
        space_of(request),
        ticket,
        user["tenant_id"],
        user["user_id"],
        user["role"] == "operator",
    )
    if body is None:
        raise HTTPException(404, "Обращение недоступно")
    return body


@app.post("/tickets", response_model=Ticket)
async def create(draft: Draft, request: Request):
    user = identify(request)
    space = space_of(request)
    action = request.headers.get("idempotency-key")
    if not action:
        raise HTTPException(400, "Нет ключа записи")
    body = dict(
        draft.model_dump(),
        ticket_id="T" + uuid.uuid4().hex[:16],
        user_id=user["user_id"],
        tenant_id=user["tenant_id"],
        status="open",
    )
    async with app.state.db.acquire() as db, db.transaction():
        result = await db.fetchval(
            """INSERT INTO tickets VALUES($1,$2,$3,$4,$5,$6)
            ON CONFLICT(space,owner,action) DO UPDATE SET action=excluded.action RETURNING body""",
            space,
            body["ticket_id"],
            user["user_id"],
            user["tenant_id"],
            body,
            action,
        )
        if any(result[k] != v for k, v in draft.model_dump().items()):
            raise HTTPException(409, "Содержимое изменилось")
        drop = await consume(db, space, "lost_write_response_once")
    if drop:

        async def broken():
            yield b"{"

        return StreamingResponse(broken(), headers={"content-length": "128"})
    return result
