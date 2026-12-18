import hashlib
import json
import os
import secrets
import tomllib
from pathlib import Path

import asyncpg
from fastapi import HTTPException, Request

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CFG = tomllib.loads((ROOT / "config.toml").read_text())
LIMIT = CFG["limits"]
STATE = json.loads((DATA / "service_state.json").read_text())
USERS = {u["user_id"]: u for u in STATE["identities"]}
DOMAIN = os.getenv("DOMAIN_URL", "http://domain:8000")
MODEL = os.getenv("MODEL_URL", "http://model:8080")
CONFIG = os.getenv("CONFIG", "baseline")
TESTS = os.getenv("TEST_MODE") == "1"


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def digest(paths):
    h = hashlib.sha256()
    for path in sorted(paths):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:16]


INDEX = digest([DATA / "knowledge.jsonl", ROOT / "config.toml", ROOT / "app/search.py"])
VERSION = digest(
    [
        *ROOT.glob("app/*.py"),
        *ROOT.glob("*.toml"),
        *DATA.glob("*"),
        ROOT / "schema.sql",
        ROOT / "requirements.txt",
        ROOT / "tools/serve.py",
        ROOT / "tools/assets.py",
        *ROOT.glob("experiments/*"),
    ]
)


async def codec(conn):
    await conn.set_type_codec(
        "jsonb", schema="pg_catalog", encoder=json.dumps, decoder=json.loads
    )


async def database(isolated=False):
    schema = os.getenv("BENCH_SCHEMA", "evaluation") if isolated or TESTS else "public"
    if schema not in ("evaluation", "testing", "public"):
        raise ValueError("Invalid schema")
    pool = await asyncpg.create_pool(
        os.environ["DATABASE_URL"],
        init=codec,
        server_settings={"search_path": schema + ",public"},
        min_size=1,
        max_size=16,
        command_timeout=20,
    )
    async with pool.acquire() as db, db.transaction():
        await db.execute("SELECT pg_advisory_xact_lock(381781)")
        await db.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")
        await db.execute("CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public")
        await db.execute((ROOT / "schema.sql").read_text())
    return pool


def internal(request: Request):
    if not secrets.compare_digest(
        request.headers.get("x-internal", ""), os.environ["INTERNAL_KEY"]
    ):
        raise HTTPException(403, "Нет доступа")


def identify(request: Request):
    token = request.headers.get("authorization", "")
    for name in USERS:
        if secrets.compare_digest(
            token, "Bearer " + os.environ["TOKEN_" + name.upper()]
        ):
            return USERS[name]
    raise HTTPException(401, "Требуется токен")


def space_of(request):
    if TESTS and request.headers.get("x-space"):
        internal(request)
        return request.headers["x-space"]
    return "main"


def headers(user, space):
    return {
        "Authorization": "Bearer " + os.environ["TOKEN_" + user.upper()],
        "X-Internal": os.environ["INTERNAL_KEY"],
        "X-Space": space,
    }


async def consume(db, space, fault):
    if not TESTS:
        return False
    return bool(
        await db.fetchval(
            "DELETE FROM faults WHERE space=$1 AND fault=$2 RETURNING true",
            space,
            fault,
        )
    )
