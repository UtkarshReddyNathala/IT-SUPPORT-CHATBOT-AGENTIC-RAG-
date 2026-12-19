import json
from datetime import datetime, timezone
from pathlib import Path

from app.core.config import get_settings
from app.rag.guardrails import mask_secrets

settings = get_settings()


# Save one full run (question, steps, evidence and answer) as one line in a JSONL file
def save_run(question: str, result: dict, seconds: float):
    log_path = Path(settings.run_log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    record = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "question": mask_secrets(question),
        "final_query": mask_secrets(result.get("current_query", question)),
        "source_used": result.get("source_used", ""),
        "seconds": seconds,
        "trace": result.get("trace", []),
        "evidence": result.get("evidence", []),
        "answer": mask_secrets(result.get("answer", "")),
        "citations": result.get("citations", [])
    }

    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return record
