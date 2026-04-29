"""Application configuration using pydantic-settings."""
from functools import lru_cache
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # OpenAI (optional — only needed when provider="openai")
    openai_api_key: Optional[str] = None

    # Ollama
    ollama_base_url: str = "http://localhost:11434"

    # Provider: "ollama" or "openai"
    provider: str = "ollama"

    # Qdrant
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection: str = "rag_documents"

    # Redis (used for persistent chunk deduplication)
    redis_url: str = "redis://localhost:6379"

    # Models
    embed_model: str = "nomic-embed-text"
    llm_model: str = "llama3.2"

    # Retrieval
    top_k: int = 5


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
