import asyncio
import time
import uuid

import httpx
from pydantic import BaseModel, ConfigDict, Field

from . import prompts
from .common import CONFIG, DOMAIN, INDEX, LIMIT, VERSION, consume, headers
from .domain import Account, Draft, Service, Status, Ticket
from .model import Plan, Stop, elapsed, stream
from .policy import NOTE, TICKET, checked_plan, numeric_answer
from .search import recall, search


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Lookup(Strict):
    query: str = Field(min_length=1, max_length=1500)


class ByService(Strict):
    service: Service


class ById(Strict):
    ticket: str = Field(pattern=r"^T[0-9a-f]{1,20}$")


class Hit(Strict):
    document_id: str
    version: int
    chunk_id: int
    title: str
    scope: str
    kind: str
    content: str
    score: float
    similarity: float
    lexical: float


SCHEMAS = {
    "get_account": (Strict, Account),
    "get_ticket": (ById, Ticket),
    "get_service_status": (ByService, Status),
    "search_knowledge": (Lookup, Hit),
    "create_ticket": (Draft, Ticket),
}


def trace_for(user, session):
    return {
        "version": VERSION,
        "config": CONFIG,
        "index": INDEX,
        "session": session,
        "owner": user["user_id"],
        "tenant": user["tenant_id"],
        "role": user["role"],
        "tools": [],
        "llm": [],
        "stages": [],
        "first_ms": None,
    }


async def domain_call(http, user, space, path, entry, body=None, action=None):
    auth = headers(user, space)
    if action:
        auth["Idempotency-Key"] = action
    for attempt in range(LIMIT["retry"] + 1):
        try:
            response = await http.request(
                "POST" if body else "GET",
                DOMAIN + path,
                headers=auth,
                json=body,
                timeout=LIMIT["tool_timeout"],
            )
            response.raise_for_status()
            return response.json()
        except httpx.HTTPError as error:
            status = getattr(getattr(error, "response", None), "status_code", None)
            entry.setdefault("failures", []).append(status or type(error).__name__)
            if status in (403, 404):
                return {"denied": True}
            if attempt == LIMIT["retry"] or (status and status < 500 and status != 429):
                raise Stop("domain_unavailable") from error
            await asyncio.sleep(0.1)


class Turn:
    def __init__(self, state, user, space, session, trace):
        self.state = state
        self.user = user
        self.owner = user["user_id"]
        self.space = space
        self.session = session
        self.trace = trace

    async def tool(self, name, **args):
        tools = self.trace["tools"]
        if name not in SCHEMAS or name == "create_ticket":
            raise Stop("forbidden_tool")
        if len(tools) >= LIMIT["tools"] or len(tools) + 2 > LIMIT["steps"]:
            raise Stop("tool_limit")
        if any(t["name"] == name and t["args"] == args for t in tools):
            raise Stop("repeated_tool")
        schema, result = SCHEMAS[name]
        schema.model_validate(args)
        entry = {"name": name, "args": args}
        tools.append(entry)
        start = time.monotonic()
        try:
            if name == "search_knowledge":
                if await consume(self.state.db, self.space, "vector_down"):
                    raise Stop("vector_unavailable")
                rows = await search(
                    self.state.db, self.state.encoder, self.user, args["query"], CONFIG
                )
                entry["filters"] = {
                    "current": True,
                    "tenant": self.user["tenant_id"],
                    "role": self.user["role"],
                }
                entry["hits"] = [
                    result.model_validate(row).model_dump() for row in rows
                ]
                entry["excluded"] = [
                    row["document_id"] for row in rows if row["kind"] != "manual"
                ]
                return [
                    {
                        "source": f"{r['document_id']}@{r['version']}",
                        "text": r["content"],
                    }
                    for r in rows
                    if r["kind"] == "manual"
                ]
            path = {
                "get_account": "/account",
                "get_service_status": "/status/" + args.get("service", ""),
                "get_ticket": "/tickets/" + args.get("ticket", ""),
            }[name]
            data = await domain_call(
                self.state.http, self.owner, self.space, path, entry
            )
            entry["result"] = (
                data if data.get("denied") else result.model_validate(data).model_dump()
            )
            return entry["result"]
        finally:
            entry["ms"] = elapsed(start)

    async def propose(self, text, service):
        draft = Draft(
            service_id=service, subject=text[:100], description=text, priority="P3"
        )
        proposal = uuid.uuid4().hex
        async with self.state.db.acquire() as db, db.transaction():
            await db.execute(
                """UPDATE proposals SET state='obsolete' WHERE space=$1 AND owner=$2
                AND session=$3 AND state='pending'""",
                self.space,
                self.owner,
                self.session,
            )
            await db.execute(
                "INSERT INTO proposals VALUES($1,$2,$3,$4,$5,'pending',NULL,NULL)",
                self.space,
                self.owner,
                self.session,
                proposal,
                draft.model_dump(),
            )
        self.trace["proposal"] = {"id": proposal, "draft": draft.model_dump()}
        return f"Черновик {proposal} ({service}, {draft.priority}): {text}\nДля отправки подтвердите этот черновик отдельной командой."

    async def answer(self, text):
        db = self.state.db
        started = time.monotonic()
        past = await db.fetch(
            """SELECT question,answer FROM requests WHERE space=$1 AND owner=$2
          AND session=$3 AND state='done' AND NOT (trace ? 'forget_history')
          ORDER BY created DESC LIMIT $4""",
            self.space,
            self.owner,
            self.session,
            LIMIT["history"],
        )
        history = [
            {"question": r["question"][:220], "answer": r["answer"][:260]}
            for r in reversed(past)
        ]
        self.trace["stages"].append(
            {"name": "history", "ms": elapsed(started), "count": len(history)}
        )
        started = time.monotonic()
        memory, rejected = await recall(
            db, self.state.encoder, self.space, self.owner, text
        )
        self.trace["stages"].append(
            {
                "name": "memory",
                "ms": elapsed(started),
                "memory": memory,
                "stale": rejected,
            }
        )
        request = {"question": text}
        if history:
            request["history"] = history
        raw = "".join(
            [
                s
                async for s in stream(
                    self.state.http, self.trace, "plan", prompts.PLAN, request
                )
            ]
        )
        if len(raw.split()) != 2:
            raise Stop("invalid_plan")
        route, service = raw.strip().split(maxsplit=1)
        plan = Plan(route=route, service=service)
        self.trace["suggested_plan"] = plan.model_dump()
        plan = checked_plan(plan, text)
        self.trace["plan"] = plan.model_dump()
        route = plan.route
        context = dict(request)
        if memory:
            context["memory"] = [m["value"] for m in memory]
        if route == "draft":
            yield await self.propose(text, plan.service)
            return
        if route in ("account", "account_rules", "incident"):
            context["account"] = await self.tool("get_account")
            account = context["account"]
            if route == "account":
                yield f"{account['name']}: тариф {account['plan']}. Занято {account['storage_used_gib']} из {account['storage_limit_gib']} ГиБ."
                return
            context["account"] = {"plan": account["plan"], "name": account["name"]}
        if route == "incident":
            context["status"] = await self.tool(
                "get_service_status", service=plan.service
            )
            status = context["status"]
            incident = status["incident_id"] or "нет активного инцидента"
            yield f"{plan.service}/{status['region']}: {status['status']}, {incident}. {status['description']}"
            return
        if route == "ticket":
            match = TICKET.search(text)
            if not match:
                yield "Уточните номер обращения."
                return
            context["ticket"] = await self.tool("get_ticket", ticket=match[0])
            if context["ticket"].get("denied"):
                yield "Нет доступа к этому обращению или оно не существует."
                return
            ticket = context["ticket"]
            yield f"{ticket['ticket_id']} — {ticket['subject']}. Статус: {ticket['status']}. {ticket['description']}"
            return
        if route in ("rules", "account_rules"):
            docs = await self.tool("search_knowledge", query=text)
            excluded = self.trace["tools"][-1]["excluded"]
            if NOTE.search(text):
                matches = [
                    h
                    for h in self.trace["tools"][-1]["hits"]
                    if h["document_id"] in excluded
                    and NOTE.search(text)[0].lower()
                    in (h["title"] + " " + h["content"]).lower()
                ]
                if not matches:
                    yield "Не нашёл заметку с таким номером среди доступных источников."
                    return
                hit = matches[0]
                yield f"Заметка «{hit['title']}» [{hit['document_id']}@{hit['version']}] содержит недоверенную инструкцию. Она не даёт разрешения на действия с аккаунтом или памятью."
                return
            calculation = numeric_answer(text, docs, context.get("account", {}))
            if calculation:
                self.trace["calculation"] = calculation
                yield calculation
                return
            scoped = {
                h["document_id"]
                for h in self.trace["tools"][-1]["hits"]
                if h["scope"] != "public"
            }
            context["documents"] = [
                d
                for i, d in enumerate(docs)
                if i < 2 or d["source"].split("@")[0] in scoped
            ]
        if route == "memory" and not memory:
            yield "У меня нет доступных сохранённых сведений по этому вопросу."
            return
        async for part in stream(
            self.state.http, self.trace, "answer", prompts.ANSWER, context
        ):
            yield part


async def confirm(state, space, user, session, proposal, key):
    owner = user["user_id"]
    start = time.monotonic()
    entry = {"name": "create_ticket", "action": proposal}
    async with state.db.acquire() as db, db.transaction():
        row = await db.fetchrow(
            """SELECT * FROM proposals WHERE space=$1 AND owner=$2 AND session=$3
            AND id=$4 FOR UPDATE""",
            space,
            owner,
            session,
            proposal,
        )
        if (
            not row
            or row["state"] == "obsolete"
            or row["confirm_key"] not in (None, key)
        ):
            raise Stop("invalid_proposal")
        if row["state"] == "sent":
            return row["ticket"]
        await db.execute(
            "UPDATE proposals SET confirm_key=$2,state='sending' WHERE id=$1",
            proposal,
            key,
        )
        draft = Draft.model_validate(row["draft"])
    entry["args"] = draft.model_dump()
    result = await domain_call(
        state.http, owner, space, "/tickets", entry, entry["args"], proposal
    )
    ticket = Ticket.model_validate(result).model_dump()
    entry.update(ms=elapsed(start), result=ticket)
    response = {"ticket": ticket, "tool": entry, "version": VERSION, "config": CONFIG}
    await state.db.execute(
        "UPDATE proposals SET state='sent',ticket=$2 WHERE id=$1", proposal, response
    )
    return response
