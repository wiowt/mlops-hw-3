import asyncio
import json
import time
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict

from .common import CFG, LIMIT, MODEL
from .domain import Service


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    route: Literal[
        "rules", "account", "account_rules", "incident", "ticket", "draft", "memory"
    ]
    service: Service


class Stop(Exception):
    pass


def elapsed(start):
    return round((time.monotonic() - start) * 1000, 2)


async def stream(http, trace, kind, system, context):
    messages = [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": json.dumps(context, ensure_ascii=False, separators=(",", ":")),
        },
    ]
    payload = {
        "model": CFG["model"]["name"],
        "messages": messages,
        "stream": True,
        "temperature": CFG["model"]["temperature"],
        "seed": CFG["model"]["seed"],
        "stream_options": {"include_usage": True},
        "max_tokens": 64 if kind == "plan" else 144,
    }
    if kind == "plan":
        payload["grammar"] = (
            'root ::= ("rules" | "account" | "account_rules" | "incident" | "ticket" | "draft" | "memory") " " ("upload" | "auth" | "search")'
        )
    for attempt in range(LIMIT["retry"] + 1):
        calls = trace["llm"]
        remaining = LIMIT["output_tokens"] - sum(c.get("output", 0) for c in calls)
        if len(calls) >= LIMIT["calls"] or remaining < 1:
            raise Stop("llm_budget")
        payload["max_tokens"] = min(remaining, payload["max_tokens"])
        start = time.monotonic()
        entry = {
            "kind": kind,
            "context": context,
            "attempt": attempt,
            "first_ms": None,
            "state": "running",
            "model": CFG["model"]["weights"],
            "prompt": trace["version"],
            "max_tokens": payload["max_tokens"],
            "temperature": payload["temperature"],
            "seed": payload["seed"],
            "cost": None,
            "cost_reason": "self-hosted",
        }
        calls.append(entry)
        chunks = []
        try:
            tokenized = await http.post(
                MODEL + "/tokenize", json={"content": system + messages[1]["content"]}
            )
            tokenized.raise_for_status()
            estimate = len(tokenized.json()["tokens"]) + 64
            entry["input_bound"] = estimate
            if (
                estimate
                + sum(c.get("input", c.get("input_bound", 0)) for c in calls[:-1])
                > LIMIT["input_tokens"]
            ):
                raise Stop("input_budget")
            async with http.stream(
                "POST", MODEL + "/v1/chat/completions", json=payload
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        entry["state"] = "done"
                        return
                    event = json.loads(data)
                    if event.get("usage"):
                        usage = event["usage"]
                        entry.update(
                            input=usage["prompt_tokens"],
                            output=usage["completion_tokens"],
                        )
                    for choice in event.get("choices", []):
                        if choice.get("finish_reason") == "length":
                            raise Stop("output_limit")
                        delta = choice["delta"].get("content")
                        if delta:
                            if entry["first_ms"] is None and delta.strip():
                                entry["first_ms"] = elapsed(start)
                            chunks.append(delta)
                            yield delta
                raise httpx.ReadError("incomplete stream")
        except httpx.HTTPError as error:
            status = getattr(getattr(error, "response", None), "status_code", None)
            entry.update(state="failed", error=status or type(error).__name__)
            if (
                chunks
                or attempt >= LIMIT["retry"]
                or (status and status < 500 and status != 429)
            ):
                raise Stop("model_unavailable") from error
            await asyncio.sleep(0.2)
        finally:
            if entry["state"] == "running":
                entry["state"] = "interrupted"
            entry["ms"] = elapsed(start)
            entry["text"] = "".join(chunks)
