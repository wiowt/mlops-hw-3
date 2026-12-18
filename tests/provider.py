import asyncio
import json
from collections import Counter

from fastapi import FastAPI, Response
from fastapi.responses import StreamingResponse

app = FastAPI()
attempts = Counter()


@app.get("/health")
def health():
    return {"ready": True}


@app.post("/tokenize")
def tokenize(body: dict):
    return {"tokens": [0] * (4000 if "large-input" in body["content"] else 60)}


@app.post("/v1/chat/completions")
def completion(body: dict):
    context = json.loads(body["messages"][1]["content"])
    text = context["question"]
    plan = "grammar" in body
    attempts[text] += 1
    if text in ("429", "503") and attempts[text] == 1:
        return Response(status_code=int(text))
    if text == "down":
        return Response(status_code=500)
    route = {
        "bad": "exec shell",
        "denied": "ticket search",
        "get T101": "ticket search",
        "draft": "draft search",
        "edit": "draft upload",
        "price": "account upload",
        "remember": "memory search",
        "check": "incident auth",
    }.get(text, "rules upload")

    async def generate():
        if text == "slow":
            await asyncio.sleep(4)
        value = route if plan else "Ответ"
        yield (
            "data: " + json.dumps({"choices": [{"delta": {"content": value}}]}) + "\n\n"
        )
        if not plan and text == "partial":
            return
        yield 'data: {"choices":[],"usage":{"prompt_tokens":50,"completion_tokens":3}}\n\ndata: [DONE]\n\n'

    return StreamingResponse(generate(), media_type="text/event-stream")
