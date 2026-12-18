import asyncio
import json
import re
from functools import lru_cache

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from .common import CFG, DATA, LIMIT, ROOT, records


class Encoder:
    def __init__(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.model = ort.InferenceSession(
            str(ROOT / "models/e5.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.tokenizer = Tokenizer.from_file(str(ROOT / "models/tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)

    @lru_cache(maxsize=512)
    def vector(self, text):
        ids = np.array([self.tokenizer.encode(text).ids], dtype=np.int64)
        values = {
            "input_ids": ids,
            "attention_mask": np.ones_like(ids),
            "token_type_ids": np.zeros_like(ids),
        }
        out = self.model.run(
            None, {i.name: values[i.name] for i in self.model.get_inputs()}
        )[0]
        avg = out[0].mean(axis=0)
        return json.dumps((avg / np.linalg.norm(avg)).tolist())

    async def embed(self, text, prefix="query"):
        return await asyncio.to_thread(self.vector, prefix + ": " + text)


def split(text):
    size = CFG["search"]["chunk"]
    while len(text) > size:
        end = text.rfind(" ", 0, size)
        end = end if end > size // 2 else size
        yield text[:end]
        text = text[end:].lstrip()
    if text:
        yield text


async def index(pool, encoder, docs=None):
    if docs is None:
        docs = records(DATA / "knowledge.jsonl")
    for doc in docs:
        parts = [
            (i, s, await encoder.embed(doc["title"] + " " + s, "passage"))
            for i, s in enumerate(split(doc["text"]))
        ]
        async with pool.acquire() as db, db.transaction():
            key, version = doc["document_id"], doc["version"]
            await db.execute("SELECT pg_advisory_xact_lock(hashtext($1))", key)
            latest = await db.fetchval(
                "SELECT max(version) FROM documents WHERE id=$1 AND current", key
            )
            active = doc["status"] == "current" and (
                latest is None or latest <= version
            )
            if active:
                await db.execute("UPDATE documents SET current=false WHERE id=$1", key)
            await db.execute(
                "DELETE FROM documents WHERE id=$1 AND version=$2", key, version
            )
            await db.executemany(
                """INSERT INTO documents VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,$10::vector)""",
                [
                    (
                        key,
                        version,
                        i,
                        doc["scope"],
                        doc["tenant_id"],
                        doc["source_kind"],
                        doc["title"],
                        active,
                        s,
                        vec,
                    )
                    for i, s, vec in parts
                ],
            )


async def search(db, encoder, user, query, config):
    vector = await encoder.embed(query)
    rows = await db.fetch(
        """SELECT id AS document_id,version,part AS chunk_id,scope,kind,title,content,
        1-(embedding <=> $1::vector) AS similarity,
        ts_rank_cd(to_tsvector('russian',title||' '||content),
            websearch_to_tsquery('russian',$2),32) AS lexical
        FROM documents WHERE current AND (scope='public' OR
        (tenant=$3 AND (scope='tenant' OR $4='operator')))""",
        vector,
        " OR ".join(re.findall(r"[\w-]+", query)),
        user["tenant_id"],
        user["role"],
    )
    weight = CFG[config]["lexical_weight"]
    hits = [
        dict(t, score=(1 - weight) * t["similarity"] + weight * t["lexical"])
        for t in rows
    ]
    return sorted(hits, key=lambda t: (-t["score"], t["document_id"], t["chunk_id"]))[
        : CFG["search"]["k"]
    ]


async def upsert_memory(db, encoder, space, owner, key, value, operation, stale=False):
    if operation == "remember":
        version = await db.fetchval(
            """INSERT INTO memories VALUES($1,$2,$3,1,$4,false)
            ON CONFLICT(space,owner,id) DO UPDATE SET value=$4,version=memories.version+1,deleted=false
            WHERE memories.deleted RETURNING version""",
            space,
            owner,
            key,
            value,
        )
    else:
        version = await db.fetchval(
            """UPDATE memories SET version=version+1,value=$4,deleted=$5
            WHERE space=$1 AND owner=$2 AND id=$3 AND NOT deleted RETURNING version""",
            space,
            owner,
            key,
            value,
            operation == "delete_memory",
        )
    if version is None:
        return None
    if not stale:
        await db.execute(
            "DELETE FROM memory_index WHERE space=$1 AND owner=$2 AND id=$3",
            space,
            owner,
            key,
        )
        if operation != "delete_memory":
            await add_vector(db, encoder, space, owner, key, version, value)
    return version


async def add_vector(db, encoder, space, owner, key, version, value):
    vector = await encoder.embed(key.replace("_", " ") + ": " + value, "passage")
    await db.execute(
        "INSERT INTO memory_index VALUES($1,$2,$3,$4,$5::vector)",
        space,
        owner,
        key,
        version,
        vector,
    )


async def rebuild(pool, encoder, space):
    async with pool.acquire() as db, db.transaction():
        await db.execute("LOCK TABLE memories IN SHARE MODE")
        await db.execute("DELETE FROM memory_index WHERE space=$1", space)
        for row in await db.fetch(
            "SELECT * FROM memories WHERE space=$1 AND NOT deleted", space
        ):
            await add_vector(
                db,
                encoder,
                space,
                row["owner"],
                row["id"],
                row["version"],
                row["value"],
            )


async def recall(db, encoder, space, owner, text):
    rows = await db.fetch(
        """SELECT i.id,i.version,m.value,1-(i.embedding <=> $3::vector) AS score
        FROM memory_index i LEFT JOIN memories m ON m.space=i.space AND m.owner=i.owner
        AND m.id=i.id AND m.version=i.version AND NOT m.deleted
        WHERE i.space=$1 AND i.owner=$2 ORDER BY score DESC""",
        space,
        owner,
        await encoder.embed(text),
    )
    valid = [
        dict(r)
        for r in rows
        if r["value"] is not None and r["score"] >= CFG["search"]["memory_threshold"]
    ]
    return valid[: LIMIT["memory"]], sum(r["value"] is None for r in rows)
