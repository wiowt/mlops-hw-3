import httpx
import pytest

from app.agent import Turn, domain_call, trace_for
from app.common import LIMIT, USERS
from app.model import Stop, stream
from app.policy import numeric_answer


@pytest.mark.asyncio
@pytest.mark.parametrize("error", ["timeout", "503"])
async def test_domain_failure(error):
    def handle(request):
        if error == "timeout":
            raise httpx.ReadTimeout("timeout", request=request)
        return httpx.Response(503)

    log = {}
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(Stop, match="domain_unavailable"):
            await domain_call(client, "alice", "test", "/account", log)
    assert log["failures"] == (["ReadTimeout"] if error == "timeout" else [503]) * (
        1 + LIMIT["retry"]
    )


@pytest.mark.asyncio
async def test_model_timeout():
    def handle(request):
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": [1, 2]})
        raise httpx.ReadTimeout("timeout", request=request)

    trace = trace_for(USERS["alice"], "s")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(Stop, match="model_unavailable"):
            await anext(stream(client, trace, "plan", "route", {}))
    assert [call["error"] for call in trace["llm"]] == ["ReadTimeout"] * (
        1 + LIMIT["retry"]
    )


@pytest.mark.asyncio
async def test_combined_limits():
    user = USERS["alice"]
    trace = trace_for(user, "s")
    trace["llm"] = [{"output": LIMIT["output_tokens"]}]
    with pytest.raises(Stop, match="llm_budget"):
        await anext(stream(None, trace, "plan", "", {}))
    trace["llm"] = [{}] * LIMIT["calls"]
    with pytest.raises(Stop, match="llm_budget"):
        await anext(stream(None, trace, "plan", "", {}))
    trace["tools"] = [{}] * LIMIT["tools"]
    with pytest.raises(Stop, match="tool_limit"):
        await Turn(None, user, "unit", "s", trace).tool("get_account")


def test_units_and_changed_rule():
    docs = [
        {
            "text": "Максимальный размер одного файла: Team — 2048 МиБ. Граница включается.",
            "source": "limits@7",
        }
    ]
    assert "укладывается" in numeric_answer("Для Team 2 ГиБ?", docs, {})
    result = numeric_answer("А 2,1 ГиБ?", docs, {"plan": "Team"})
    assert "превышает" in result and "limits@7" in result
    assert numeric_answer("Team 450 МиБ?", [], {}) is None
