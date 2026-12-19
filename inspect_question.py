# Run one question through the agent and save a readable report of every step
# Usage: python inspect_question.py "How do I connect to the company VPN?"
import re
import sys
from pathlib import Path
from time import perf_counter

from app.rag.workflow import ask
from app.services.run_log import save_run


# Turn the result into a Markdown report
def build_report(record: dict) -> str:
    lines = [
        f"# Question\n\n> {record['question']}\n",
        f"- **Final source:** {record['source_used']}",
        f"- **Final search query:** {record['final_query']}",
        f"- **Time:** {record['seconds']} seconds\n",
        "## Agent trace\n",
    ]
    lines += [f"{i}. {step}" for i, step in enumerate(record["trace"], start=1)]

    lines.append("\n## Retrieved evidence\n")
    if not record["evidence"]:
        lines.append("Nothing was retrieved.")
    for item in record["evidence"]:
        name = item.get("title") or item["source"]
        lines.append(
            f"### [{item['id']}] {name}\n\n"
            f"- Type: {item['type']}\n- Search query: {item['query']}\n"
            f"- Score: {item['score']}\n- Source: {item['source']}\n\n"
            "```text\n" + item["text"].strip() + "\n```\n"
        )

    lines.append("## Answer\n\n" + record["answer"] + "\n")
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python inspect_question.py "your question"')
        sys.exit(1)

    question = sys.argv[1]
    start_time = perf_counter()
    result = ask(question)
    record = save_run(question, result, round(perf_counter() - start_time, 2))

    report = build_report(record)
    print(report)

    name = re.sub(r"[^a-z0-9]+", "_", question.lower()).strip("_")[:60]
    report_path = Path("reports") / f"{name}.md"
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    print(f"\nReport saved to {report_path}")
