from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    provider: Literal["gemini", "openai", "ollama_hf", "ollama"] = "gemini"

    # Gemini settings (default - has a free tier for students/freshers)
    google_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    gemini_embedding_model: str = "gemini-embedding-001"

    # OpenAI settings (optional alternative)
    openai_api_key: str = ""
    openai_model: str = "gpt-6-luna"
    openai_embedding_model: str = "text-embedding-3-small"

    # Ollama (local LLM & optional local embeddings) + Hugging Face (remote embeddings)
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "smollm2:135m"
    ollama_embedding_model: str = "all-minilm"
    huggingfacehub_api_token: str = ""
    hf_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # RAG & ingestion settings
    data_dir: Path = Path("data")
    max_files: int = 150
    max_file_bytes: int = 100_000
    chunk_size: int = 1200
    chunk_overlap: int = 200
    top_k: int = 6

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def trees_dir(self) -> Path:
        return self.data_dir / "trees"

    @property
    def registry_path(self) -> Path:
        return self.data_dir / "repos.json"

    @property
    def collection_name(self) -> str:
        # Separate collections avoid vector dimension mismatch when switching providers
        return f"repo_rag_{self.provider}"


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    settings.trees_dir.mkdir(parents=True, exist_ok=True)
    return settings


def get_llm():
    """Return the configured chat model (Gemini, OpenAI, or Ollama)."""
    settings = get_settings()

    if settings.provider == "gemini":
        if not settings.google_api_key:
            raise ValueError(
                "GOOGLE_API_KEY is missing. Add it to your .env file "
                "(or set PROVIDER=openai / PROVIDER=ollama_hf)."
            )
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.google_api_key,
            temperature=0.2,
        )

    if settings.provider in {"ollama_hf", "ollama"}:
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            temperature=0.2,
        )

    if not settings.openai_api_key:
        raise ValueError(
            "OPENAI_API_KEY is missing. Add it to your .env file "
            "(or set PROVIDER=gemini / PROVIDER=ollama_hf)."
        )
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        temperature=0.2,
    )


def get_embeddings():
    """Return the configured embedding model (Gemini, OpenAI, Ollama, or Hugging Face)."""
    settings = get_settings()

    if settings.provider == "gemini":
        if not settings.google_api_key:
            raise ValueError(
                "GOOGLE_API_KEY is missing. Add it to your .env file "
                "(or set PROVIDER=openai / PROVIDER=ollama / PROVIDER=ollama_hf)."
            )
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(
            model=settings.gemini_embedding_model,
            google_api_key=settings.google_api_key,
        )

    if settings.provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(
            model=settings.ollama_embedding_model,
            base_url=settings.ollama_base_url,
        )

    if settings.provider == "ollama_hf":
        if not settings.huggingfacehub_api_token:
            raise ValueError(
                "HUGGINGFACEHUB_API_TOKEN is missing. Add it to your .env file."
            )
        from langchain_huggingface import HuggingFaceEndpointEmbeddings

        return HuggingFaceEndpointEmbeddings(
            model=settings.hf_embedding_model,
            task="feature-extraction",
            huggingfacehub_api_token=settings.huggingfacehub_api_token,
        )

    if not settings.openai_api_key:
        raise ValueError(
            "OPENAI_API_KEY is missing. Add it to your .env file "
            "(or set PROVIDER=gemini / PROVIDER=ollama_hf)."
        )
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        model=settings.openai_embedding_model,
        api_key=settings.openai_api_key,
    )
