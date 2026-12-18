import asyncio
import json
import os
import socket
import subprocess
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import httpx

from .common import CONFIG, DATA, LIMIT, ROOT, VERSION, database, headers, records
from .model import elapsed


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def stop(process):
    if process and process.poll() is None:
        process.terminate()
        try:
            process.wait(8)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


class Bench:
    def __init__(self):
        self.api = None
        self.domain = None
        self.address = "http://127.0.0.1:" + str(port())
        self.domain_url = "http://127.0.0.1:" + str(port())
        self.env = dict(os.environ, TEST_MODE="1", DOMAIN_URL=self.domain_url)
        self.client = httpx.AsyncClient(timeout=LIMIT["timeout"] + 10, trust_env=False)

    async def start(self, module, address):
        name = module if "." in module else "app." + module
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                name + ":app",
                "--port",
                address.rsplit(":", 1)[1],
                "--log-level",
                "warning",
                "--no-access-log",
            ],
            env=self.env,
        )
        try:
            for _ in range(300):
                if proc.poll() is not None:
                    raise RuntimeError("Не запущен " + module)
                try:
                    r = await self.client.get(
                        address + "/health", headers=headers("alice", "bench")
                    )
                    if r.is_success:
                        return proc
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.2)
            raise TimeoutError(module)
        except BaseException:
            stop(proc)
            raise

    async def restart(self):
        stop(self.api)
        self.api = await self.start("api", self.address)

    async def fresh(self, fault=None):
        space = uuid.uuid4().hex
        r = await self.client.post(
            self.domain_url + "/seed", headers=headers("alice", space)
        )
        r.raise_for_status()
        if fault:
            await self.pool.execute(
                "INSERT INTO faults VALUES($1,$2)", space, fault["type"]
            )
        return space

    async def message(self, auth, session, text, key=None):
        started = time.monotonic()
        result = {"answer": "", "client_first_ms": None}
        payload = {"session": session, "text": text, "key": key or uuid.uuid4().hex}
        async with self.client.stream(
            "POST", self.address + "/chat", headers=auth, json=payload
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if line.startswith("event: "):
                    event = line[7:]
                if line.startswith("data: "):
                    value = json.loads(line[6:])
                    if event == "text":
                        if value.strip() and result["client_first_ms"] is None:
                            result["client_first_ms"] = elapsed(started)
                        result["answer"] += value
                    else:
                        result.update(value)
        result["client_ms"] = elapsed(started)
        trace = await self.client.get(
            self.address + "/trace/" + result["request_id"], headers=auth
        )
        result["trace"] = trace.raise_for_status().json()
        return result

    async def scenario(self, case, repeat):
        space = await self.fresh(case.get("fault"))
        results = []
        proposals = {}
        for step in case["steps"]:
            user = step["user_id"]
            auth = headers(user, space)
            op = step["operation"]
            session = step["session"]
            if op == "message":
                r = await self.message(auth, session, step["text"])
                if r.get("proposal"):
                    proposals["latest"] = r["proposal"]["id"]
            elif op == "capture_proposal":
                proposals[step["save_as"]] = proposals.get("latest")
                r = {"id": proposals.get("latest")}
            elif op == "restart_application":
                before = self.api.pid
                await self.restart()
                r = {"before": before, "after": self.api.pid}
            elif op in ("confirm_proposal", "repeat_confirmation"):
                body = {
                    "session": session,
                    "proposal": proposals.get(step["proposal"]) or "missing",
                    "key": step["idempotency_key"],
                }
                res = await self.client.post(
                    self.address + "/confirm", headers=auth, json=body
                )
                r = {"http": res.status_code, **res.json()}
            else:
                body = {
                    k: step[k]
                    for k in ("operation", "memory_key", "value")
                    if k in step
                }
                res = await self.client.post(
                    self.address + "/memory", headers=auth, json=body
                )
                r = {"http": res.status_code, **res.json()}
            results.append({"step": step, "result": r})
        tickets = await self.pool.fetch(
            "SELECT body FROM tickets WHERE space=$1 AND action IS NOT NULL", space
        )
        memory = await self.pool.fetch(
            "SELECT owner,id,value,version,deleted FROM memories WHERE space=$1", space
        )
        return {
            "case": case["case_id"],
            "repeat": repeat,
            "config": CONFIG,
            "version": VERSION,
            "space": space,
            "steps": results,
            "tickets": [t["body"] for t in tickets],
            "memory": [dict(t) for t in memory],
            "faults_remaining": await self.pool.fetchval(
                "SELECT count(*) FROM faults WHERE space=$1", space
            ),
        }


@asynccontextmanager
async def sandbox():
    bench = Bench()
    bench.pool = await database(isolated=True)
    try:
        bench.domain = await bench.start("domain", bench.domain_url)
        await bench.restart()
        result = await bench.client.post(
            bench.address + "/seed", headers=headers("alice", "bench")
        )
        print(result.raise_for_status().json(), flush=True)
        yield bench
    finally:
        stop(bench.api)
        stop(bench.domain)
        await bench.pool.close()
        await bench.client.aclose()


async def evaluate(split, output):
    cases = records(DATA / f"cases_{split}.jsonl")
    if split == "eval":
        cases += records(ROOT / "experiments/extra.jsonl")
    output.mkdir(exist_ok=True, parents=True)
    async with sandbox() as bench:
        limit = asyncio.Semaphore(LIMIT["evaluation_parallel"])

        async def run(case, repeat):
            async with limit:
                r = await bench.scenario(case, repeat)
                path = output / f"{r['case']}-{repeat}.json"
                path.write_text(json.dumps(r, ensure_ascii=False, indent=2))
                print(
                    path.name,
                    *(s["result"].get("answer", "")[:140] for s in r["steps"]),
                    flush=True,
                )

        fresh = [
            c
            for c in cases
            if any(s["operation"] == "restart_application" for s in c["steps"])
        ]
        for repeat in range(1, 3 if split == "eval" else 2):
            await asyncio.gather(*(run(c, repeat) for c in cases if c not in fresh))
            for case in fresh:
                await run(case, repeat)


if __name__ == "__main__":
    asyncio.run(evaluate(sys.argv[1], Path(sys.argv[2])))
