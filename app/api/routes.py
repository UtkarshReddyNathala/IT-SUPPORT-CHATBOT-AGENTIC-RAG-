from pathlib import Path
from fastapi import APIRouter, UploadFile, File, HTTPException, Header
from groq import RateLimitError
from pydantic import BaseModel, Field
from app.core.config import get_settings
from app.rag.workflow import ask
from app.rag.vectorstore import add_documents
from app.services.ingestion import load_file, SUPPORTED
from app.services.audit import write_audit
from time import perf_counter
from app.rag.guardrails import mask_secrets
from app.services.run_log import save_run

router = APIRouter(prefix="/api")
settings = get_settings()

class ChatRequest(BaseModel):
    question: str = Field(min_length=2, max_length=3000)


@router.get("/health")
def health():
    return {"status": "ok", "service": settings.app_name}


@router.post("/chat")
def chat(payload: ChatRequest):
    try:
        start_time = perf_counter()
        result = ask(payload.question)
        seconds = round(perf_counter() - start_time, 2)

        write_audit(mask_secrets(payload.question), result["source_used"], result.get("trace", []))
        save_run(payload.question, result, seconds)

        return {
            "answer": result["answer"],
            "source_used": result["source_used"],
            "trace": result.get("trace", []),
            "citations": result.get("citations", []),
            "evidence": result.get("evidence", []),
            "rewritten_query": result.get("current_query", payload.question),
            "seconds": seconds
        }

    except RateLimitError as exc:
        raise HTTPException(status_code=429, detail="The Groq usage limit is reached. Please try again later.") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc



@router.post("/ingest")
async def ingest(file: UploadFile = File(...), x_admin_key: str = Header(default="")):
    if x_admin_key != settings.admin_api_key:
        raise HTTPException(status_code=401, detail="Invalid admin key")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED:
        raise HTTPException(status_code=400, detail=f"Supported: {', '.join(sorted(SUPPORTED))}")
    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / Path(file.filename).name
    dest.write_bytes(await file.read())
    docs = load_file(dest)
    if not docs:
        raise HTTPException(status_code=400, detail="No readable text was found in this file")
    parent_docs, ids = add_documents(docs)
    return {"message": "Document indexed", "file": dest.name, "chunks": len(parent_docs), "ids_created": len(ids)}
