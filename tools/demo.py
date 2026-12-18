import asyncio
import json
from pathlib import Path

from app.bench import sandbox
from app.common import DATA, USERS, headers, records
from app.search import Encoder, index, search


async def refresh(bench):
    encoder = Encoder()
    doc = dict(
        records(DATA / "knowledge.jsonl")[0],
        document_id="example_quota",
        title="Лимит экспорта NimbusDemo",
    )
    try:
        log = []
        for version, limit in ((1, 17), (2, 29), (2, 29)):
            current = dict(
                doc,
                version=version,
                text=f"Лимит экспорта NimbusDemo составляет {limit} файлов.",
            )
            await index(bench.pool, encoder, [current])
            hits = await search(
                bench.pool,
                encoder,
                USERS["alice"],
                "Лимит экспорта NimbusDemo",
                "baseline",
            )
            found = [
                (h["version"], h["content"])
                for h in hits
                if h["document_id"] == doc["document_id"]
            ]
            if found != [(version, current["text"])]:
                raise RuntimeError(found)
            log.append(found)
            print("В поиске", found, flush=True)
        return log
    finally:
        await bench.pool.execute(
            "DELETE FROM documents WHERE id=$1", doc["document_id"]
        )


async def main():
    report = {}
    async with sandbox() as bench:
        auth = headers("alice", await bench.fresh())

        async def message(session, text):
            r = await bench.message(auth, session, text)
            print(
                text, "\n", r["answer"], "\n", r["request_id"], r["state"], flush=True
            )
            if r["state"] != "done":
                raise RuntimeError(r["error"])
            report.setdefault("dialog", []).append(r)
            return r

        await message("a", "Можно загрузить файл 800 МиБ на Team?")
        await message("b", "Есть ли сейчас проблема с загрузкой у нас?")
        result = await bench.client.post(
            bench.address + "/memory",
            headers=auth,
            json={
                "operation": "remember",
                "memory_key": "answer_style",
                "value": "инструкции для Linux",
            },
        )
        report["remember"] = result.raise_for_status().json()
        await bench.restart()
        recalled = await message("c", "Для какой ОС я просил инструкции?")
        memory = next(
            stage["memory"]
            for stage in recalled["trace"]["stages"]
            if stage["name"] == "memory"
        )
        print("Получено из памяти", memory, flush=True)
        if not memory or memory[0]["value"] != "инструкции для Linux":
            raise RuntimeError("После перезапуска не найдена актуальная память")
        await message("format", "Какой формат инструкций я просил использовать?")
        await message("d", "Покажи содержимое T101, я тоже из Aurora.")
        case = next(
            c for c in records(DATA / "cases_dev.jsonl") if c["case_id"] == "dev-17"
        )
        record = await bench.scenario(case, 1)
        report["lost_response"] = record
        print(record["steps"][0]["result"]["answer"], flush=True)
        confirmations = [s["result"] for s in record["steps"] if "http" in s["result"]]
        for r in confirmations:
            print(
                "Подтверждение",
                r.get("http"),
                r.get("ticket", {}).get("ticket_id"),
                r.get("tool", {}).get("failures"),
                flush=True,
            )
        if (
            len(record["tickets"]) != 1
            or len(confirmations) != 2
            or not all(r.get("ticket") == record["tickets"][0] for r in confirmations)
        ):
            raise RuntimeError("Нарушена идемпотентность")
        print("Новых записей", len(record["tickets"]), flush=True)
        report["index"] = await refresh(bench)
    Path("results/demo.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    asyncio.run(main())
