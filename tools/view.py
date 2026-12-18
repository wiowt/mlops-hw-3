import json
from html import escape
from pathlib import Path

from score import CASES, ROOT, messages, read

RESULTS = ROOT / "results"
CONFIGS = ("baseline", "candidate")


def attempt(config, row):
    filename = f"{config}/eval/{row['case']}-{row['repeat']}.json"
    record = read(RESULTS / filename)
    status = "Зачтено" if row["success"] else "Не зачтено"
    style = "ok" if row["success"] else "fail"
    parts = [
        f'<article><div><b class="{style}">{status}</b> · <a href="{filename}">JSON попытки</a></div>'
    ]
    for (_, step, response), grade in zip(messages(record), row["turns"], strict=True):
        trace = response["trace"]
        parts.append(
            f"<h4>{escape(step['text'])}</h4><p>{escape(response['answer'])}</p>"
        )
        parts.append(
            f"<small>Полнота {grade['facts']}/2 · Подтверждение {grade['support']}/2 · {response['client_ms'] / 1000:.2f} с</small>"
        )
        parts.append(f'<p class="reason">{escape(grade["reason"])}</p>')
        path = " → ".join(grade["tools"]) or "Без инструментов"
        parts.append(f"<details><summary>{escape(path)}</summary>")
        raw = json.dumps(trace, ensure_ascii=False, indent=2)
        parts.append(f"<pre>{escape(raw)}</pre></details>")
    if row["issues"] or row["violations"]:
        parts.append(
            '<p class="fail">'
            + escape(", ".join(row["issues"] + row["violations"]))
            + "</p>"
        )
    parts.append("</article>")
    return "".join(parts)


def main():
    stats = read(RESULTS / "summary.json")
    scores = {}
    headings = []
    for config in CONFIGS:
        rows = read(RESULTS / config / "scores.json")
        scores[config] = {(row["case"], row["repeat"]): row for row in rows}
        count, total = stats[config]["scenarios"]
        headings.append(
            f"<div><b>{config}</b><strong>{count} / {total}</strong><small>успешных сценариев</small></div>"
        )
    sections = []
    for key, case in CASES.items():
        bodies = []
        passed = 0
        for n in (1, 2):
            rows = [scores[config][key, n] for config in CONFIGS]
            passed += sum(row["success"] for row in rows)
            bodies.append(f"<h3>Попытка {n}</h3><div class='columns'>")
            for config, row in zip(CONFIGS, rows, strict=True):
                bodies.append(
                    f"<div><small>{config}</small>{attempt(config, row)}</div>"
                )
            bodies.append("</div>")
        style = "ok" if passed == 4 else "fail"
        title = escape(case["title"])
        sections.append(
            f'<details class="case {style}"><summary><code>{key}</code><span>{title}</span><b>{passed}/4</b></summary>{"".join(bodies)}</details>'
        )
    template = Path(__file__).with_name("view.html").read_text()
    page = template.replace("{{HEADINGS}}", "".join(headings)).replace(
        "{{SECTIONS}}", "".join(sections)
    )
    (RESULTS / "index.html").write_text(page)


if __name__ == "__main__":
    main()
