import argparse
import json
import os
import uuid
from pathlib import Path

import httpx

from .common import LIMIT, USERS, headers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=[
            "health",
            "seed",
            "rebuild",
            "traces",
            "chat",
            "remember",
            "update_memory",
            "delete_memory",
            "history",
            "confirm",
            "demo",
        ],
    )
    parser.add_argument("text", nargs="?", default="")
    parser.add_argument("--user", choices=list(USERS), default="alice")
    parser.add_argument("--session", default="s1")
    parser.add_argument("--key", default=uuid.uuid4().hex)
    args = parser.parse_args()
    command = args.command
    with httpx.Client(
        base_url=os.getenv("AGENT_URL", "http://127.0.0.1:8000"),
        headers=headers(args.user, "main"),
        timeout=LIMIT["timeout"] + 10,
        trust_env=False,
    ) as http:
        if command == "traces":
            result = http.get("/traces").raise_for_status()
            Path("results/traces.html").write_text(result.text)
            print("results/traces.html")
            return
        if command in ("chat", "demo"):
            payload = {
                "session": args.session,
                "key": args.key,
                "text": args.text or "Какой размер файла разрешён на нашем тарифе?",
            }
            with http.stream("POST", "/chat", json=payload) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if line.startswith("event: "):
                        event = line[7:]
                    if line.startswith("data: "):
                        data = json.loads(line[6:])
                        if event == "text":
                            print(data, end="", flush=True)
                        else:
                            print("\n", data, flush=True)
            return
        if command in ("health", "history"):
            response = http.get(
                "/health" if command == "health" else "/history/" + args.session
            )
        elif command in ("seed", "rebuild"):
            response = http.post("/" + command)
        elif command == "confirm":
            response = http.post(
                "/confirm",
                json={"proposal": args.text, "session": args.session, "key": args.key},
            )
        else:
            response = http.post(
                "/memory",
                json={"operation": command, "memory_key": args.key, "value": args.text},
            )
        print(json.dumps(response.json(), ensure_ascii=False, indent=2))
        response.raise_for_status()
        if command == "health" and not all(
            response.json()[k] for k in ("postgres", "vector", "domain")
        ):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
