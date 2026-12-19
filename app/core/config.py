from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    app_name: str = "IT Support Chatbot"
    app_env: str = "development"

    # API keys
    groq_api_key: str = ""
    tavily_api_key: str = ""

    # Models
    groq_model: str = "openai/gpt-oss-120b"
    safety_model: str = "openai/gpt-oss-safeguard-20b"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Chroma vector database (saved in a local folder)
    chroma_dir: str = str(BASE_DIR / "data" / "chroma")
    chroma_collection: str = "it_support_chatbot_chunks"

    # Retrieval
    search_k: int = 12
    candidate_k: int = 30
    final_parent_k: int = 4
    max_retries: int = 1

    admin_api_key: str = "change-me"
    audit_db_path: str = str(BASE_DIR / "data" / "audit.db")
    run_log_path: str = str(BASE_DIR / "data" / "logs" / "runs.jsonl")
    upload_dir: str = str(BASE_DIR / "uploads")
    sample_kb_dir: str = str(BASE_DIR / "data" / "sample_kb")

    model_config = SettingsConfigDict(env_file=str(BASE_DIR / ".env"), extra="ignore")


@lru_cache
def get_settings() -> Settings:
    return Settings()
