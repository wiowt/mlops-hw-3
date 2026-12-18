import json
import subprocess
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    subprocess.run(args, cwd=ROOT, check=True)


def client(*args):
    command = ["docker", "compose", "exec", "-T", "agent", "python", "-m", "app.client"]
    return subprocess.check_output([*command, *args], text=True, cwd=ROOT)


def main():
    session = "release-" + uuid.uuid4().hex[:12]
    steps = []
    prior = []
    for config in ("baseline", "candidate", "baseline"):
        if not steps:
            run("make", "up", "CONFIG=baseline")
            run("make", "seed")
        elif config == "candidate":
            run("make", "release", "CONFIG=candidate")
        else:
            run("make", "rollback")
        health = json.loads(client("health"))
        if health["config"] != config or not all(
            health[k] for k in ("postgres", "vector", "domain", "llm")
        ):
            raise RuntimeError(health)
        client("chat", "Покажи статус T100.", "--session", session)
        history = json.loads(client("history", "--session", session))
        if (
            history[:-1] != prior
            or history[-1]["version"] != config
            or history[-1]["state"] != "done"
        ):
            raise RuntimeError(history)
        steps.append({"health": health, "history": history})
        prior = history
    run("make", "down")
    run("make", "up", "CONFIG=baseline")
    run("make", "seed")
    after = json.loads(client("history", "--session", session))
    if after != prior:
        raise RuntimeError("После перезапуска история изменилась")
    result = {"session": session, "steps": steps, "after_restart": after}
    path = ROOT / "results" / "rollout.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(session, [row["version"] for row in after])


if __name__ == "__main__":
    main()
