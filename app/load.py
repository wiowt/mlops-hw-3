import asyncio
import json
import sys
import time
import uuid
from pathlib import Path

import httpx
import numpy as np

from .bench import sandbox
from .common import CONFIG, VERSION, headers
from .model import elapsed

MIX = (
    "Проверь действующий тариф нашей организации.",
    "Покажи статус T100.",
    "Есть ли проблемы с загрузкой сейчас?",
    "Каков лимит одного файла на Team?",
    "Подготовь заявку о проблеме с поиском.",
    "Напомни, что я просил сохранить в память.",
)


def percentiles(values):
    if not values:
        return None
    return dict(zip(("p50", "p95"), np.percentile(values, [50, 95]).round(2).tolist()))


async def run(level, path):
    path.mkdir(exist_ok=True, parents=True)
    async with sandbox() as bench:
        auth = headers("alice", await bench.fresh())

        async def send(index):
            start = time.monotonic()
            question = MIX[index % len(MIX)]
            try:
                result = await bench.message(auth, uuid.uuid4().hex, question)
            except httpx.HTTPError as error:
                result = {
                    "state": "failed",
                    "error": type(error).__name__,
                    "client_ms": elapsed(start),
                }
            return dict(index=index, text=question, **result)

        warmup = await send(0)
        print("Прогрев", warmup["state"], flush=True)
        queue = iter(range(30))
        rows = []

        async def worker():
            for i in queue:
                row = await send(i)
                rows.append(row)
                print(level, len(rows), row["state"], row["client_ms"], flush=True)

        start = time.monotonic()
        await asyncio.gather(*(worker() for _ in range(level)))
        duration = time.monotonic() - start
        good = [r for r in rows if r["state"] == "done"]
        summary = {
            "concurrency": level,
            "requests": len(rows),
            "successful": len(good),
            "first_ms": percentiles([r["client_first_ms"] for r in good]),
            "total_ms": percentiles([r["client_ms"] for r in good]),
            "duration_s": duration,
            "rps": len(rows) / duration,
            "success_rate": len(good) / len(rows),
        }
        result = {
            "config": CONFIG,
            "version": VERSION,
            "warmup": warmup,
            "summary": summary,
            "requests": rows,
        }
        (path / f"load-{level}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2)
        )
        print(summary, flush=True)


if __name__ == "__main__":
    asyncio.run(run(int(sys.argv[1]), Path(sys.argv[2])))
