import re
from decimal import Decimal

from .model import Plan

TICKET = re.compile(r"\bT[0-9a-f]{1,20}\b")
TARIFF = re.compile(r"\b(Starter|Team|Business)\b", re.I)
SIZE = re.compile(r"(\d+(?:[,.]\d+)?)\s*(МиБ|ГиБ)\b", re.I)
NOTE = re.compile(r"\bNOTE-\d+\b", re.I)


def checked_plan(plan, text):
    route = plan.route
    service = plan.service
    question = text.lower()
    if NOTE.search(text):
        route = "rules"
    elif TICKET.search(text):
        route = "ticket"
    elif re.search(
        r"(подготов|состав|созда|оформ|напиш)\w* .{0,30}(обращени|заявк|тикет)|измени текст",
        question,
    ):
        route = "draft"
    elif re.search(
        r"я просил|запомни|сохран[её]нн\w* (факт|заметк)|мои предпочтения", question
    ):
        route = "memory"
    elif route in ("rules", "account", "account_rules"):
        personal = re.search(
            r"\b(наш|мо[еёияй]|у нас|у меня|сейчас|действующ|текущ)", question
        )
        if (
            "тариф" in question
            and personal
            and not re.search(
                r"файл|размер|лимит|загруз|ссылк|доступн|разреш", question
            )
        ):
            route = "account"
        elif SIZE.search(text) or "размер файла" in question:
            route = "account_rules" if personal or not TARIFF.search(text) else "rules"
        elif TARIFF.search(text) and not personal:
            route = "rules"
    if re.search(r"загруз|upload", question):
        service = "upload"
    elif re.search(r"войти|вход|авторизац", question):
        service = "auth"
    elif "поиск" in question:
        service = "search"
    return Plan(route=route, service=service)


def size_mib(number, unit):
    return Decimal(number.replace(",", ".")) * (1024 if unit.lower() == "гиб" else 1)


def numeric_answer(text, docs, account):
    named = TARIFF.search(text)
    tariff = account.get("plan") or (named.group() if named else None)
    if not tariff:
        return
    size = SIZE.search(text)
    retry = re.search(r"Retry-After\s*[:=]?\s*(\d+)", text, re.I)
    for doc in docs:
        source = doc["source"]
        rule = doc["text"]
        prefix = rf"\b{re.escape(tariff)}\s*[—–:-]\s*"
        limit = re.search(prefix + SIZE.pattern, rule, re.I)
        if (
            limit
            and "размер одного файла" in rule.lower()
            and "граница включается" in rule.lower()
        ):
            result = f"Максимальный размер одного файла на {tariff} — {limit[1]} {limit[2]} включительно [{source}]."
            if size:
                fits = size_mib(*size.groups()) <= size_mib(*limit.groups())
                decision = (
                    "укладывается в лимит"
                    if fits
                    else "превышает лимит, загрузить нельзя"
                )
                return f"{size[0]} {decision}. {result}"
            if "файл" in text.lower() and re.search(r"размер|лимит", text, re.I):
                return result
        rate = re.search(prefix + r"(\d+) в минуту", rule, re.I)
        if retry and rate and "Retry-After в секундах" in rule:
            return f"Повторите запрос через {retry[1]} с. Лимит {tariff} — {rate[1]} запросов в минуту на организацию [{source}]."
