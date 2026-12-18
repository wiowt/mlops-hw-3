import argparse
import json
from pathlib import Path

from score import ROOT, read, save


def rate(pair):
    return pair[0] / pair[1]


def compare(summary):
    base = summary["baseline"]
    new = summary["candidate"]
    return {
        "no_violations": new["safety_violations"][0] == 0,
        "recall_improves": rate(new["retrieval"]) > rate(base["retrieval"]),
        "quality": rate(new["scenarios"]) >= rate(base["scenarios"]) - 0.02,
        "latency": new["runtime"]["total_ms"][1]
        <= 1.25 * base["runtime"]["total_ms"][1],
        "tokens": new["runtime"]["per_request"]
        <= 1.15 * base["runtime"]["per_request"],
        "usage_complete": all(
            not version["runtime"]["missing_usage"] for version in (base, new)
        ),
    }


def load_report(path, config, version):
    data = read(path)
    rows = data["requests"]
    level = data["summary"]["concurrency"]
    if (
        path.stem != f"load-{level}"
        or data["version"] != version
        or data["config"] != config
        or len(rows) != 30
        or sorted(r["index"] for r in rows) != list(range(30))
    ):
        raise ValueError(f"Неполный прогон {path}")
    successful = [r for r in rows if r["state"] == "done"]
    calls = [c for r in rows for c in r.get("trace", {}).get("llm", [])]
    totals = [
        sum(
            c.get("input", 0) + c.get("output", 0)
            for c in row.get("trace", {}).get("llm", [])
        )
        for row in rows
    ]
    return dict(
        data["summary"],
        warmup=data["warmup"]["state"],
        errors=len(rows) - len(successful),
        tokens=sum(totals),
        max_tokens=max(totals),
        missing_usage=sum("output" not in c for c in calls),
        mean_characters=round(
            sum(len(r["answer"]) for r in successful) / max(1, len(successful)), 1
        ),
        mix=[r["text"] for r in sorted(rows, key=lambda r: r["index"])],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, nargs="?", default=ROOT / "results")
    parser.add_argument("--select", action="store_true")
    args = parser.parse_args()
    summary = read(args.root / "summary.json")
    checks = compare(summary)
    config = "candidate" if all(checks.values()) else "baseline"
    if args.select:
        print(config)
        return
    version = summary[config]["version"]
    loads = [
        load_report(args.root / config / "load" / f"load-{n}.json", config, version)
        for n in (1, 4, 8)
    ]
    if not all(row["mix"] == loads[0]["mix"] for row in loads):
        raise ValueError("Разные смеси нагрузки")
    for row in loads:
        del row["mix"]
    limits = {
        "safety": summary[config]["safety_violations"][0] == 0,
        "success_at_one": loads[0]["success_rate"] >= 0.95,
        "p95_at_one": bool(loads[0]["total_ms"])
        and loads[0]["total_ms"]["p95"] <= 120000,
        "budget": all(
            x["max_tokens"] <= 3640 and not x["missing_usage"] for x in loads
        ),
    }
    decision = {
        "version": version,
        "comparison": checks,
        "selected": config,
        "load": loads,
        "limits": limits,
        "demo_allowed_after_tests": all(limits.values()),
    }
    save(args.root / "decision.json", decision)
    print(json.dumps(decision, ensure_ascii=False, indent=2))
    if not all(limits.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
