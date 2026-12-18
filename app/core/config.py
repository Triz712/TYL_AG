"""Centralized configuration and logging setup for Company-Smart Mock Interview Coach."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROMPTS_DIR = PROJECT_ROOT / "app" / "prompts"


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Orchestration & LLM configuration
    orchestration_engine: str = Field(
        default="crewai",
        description="Multi-agent orchestration framework: crewai | langchain",
    )
    llm_provider: str = Field(default="groq", description="Primary LLM provider: groq | gemini | mock")
    groq_api_key: str = Field(default="", description="Groq API key")
    groq_model: str = Field(default="llama-3.3-70b-versatile", description="Groq chat model")
    gemini_api_key: str = Field(default="", description="Google Gemini API key")
    gemini_model: str = Field(default="gemini-3.5-flash-lite", description="Google Gemini chat model")
    gemini_fallback_models: str = Field(
        default="gemini-3.5-flash,gemini-3.1-flash-lite,gemini-3.6-flash",
        description="Comma-separated fallback Gemini models on 503/429 spikes",
    )
    llm_temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    llm_timeout_seconds: int = Field(default=45, ge=5, le=180)

    # Storage & vector DB
    database_url: str = Field(default="sqlite:///./data/interview_coach.db")
    chroma_persist_dir: str = Field(default="./data/chroma_db")
    chroma_collection_name: str = Field(default="interview_archive")
    archive_data_dir: str = Field(default="./data/archive")
    analytics_output_path: str = Field(default="./data/analytics/company_analytics.json")
    embedding_model_name: str = Field(default="all-MiniLM-L6-v2")

    # Service endpoints
    backend_host: str = Field(default="127.0.0.1")
    backend_port: int = Field(default=8000)
    api_base_url: str = Field(default="http://127.0.0.1:8000")

    # Logging
    log_level: str = Field(default="INFO")

    def resolve_path(self, raw_path: str) -> Path:
        """Resolve a relative path against the project root."""
        p = Path(raw_path)
        return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()

    @property
    def resolved_database_url(self) -> str:
        """Ensure relative SQLite URLs resolve consistently to the project root."""
        if self.database_url.startswith("sqlite:///./"):
            rel = self.database_url.replace("sqlite:///./", "", 1)
            abs_path = (PROJECT_ROOT / rel).resolve()
            abs_path.parent.mkdir(parents=True, exist_ok=True)
            return f"sqlite:///{abs_path.as_posix()}"
        return self.database_url

    @property
    def resolved_chroma_dir(self) -> Path:
        path = self.resolve_path(self.chroma_persist_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def resolved_archive_dir(self) -> Path:
        path = self.resolve_path(self.archive_data_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def resolved_analytics_path(self) -> Path:
        path = self.resolve_path(self.analytics_output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()


def configure_logging(level: str | None = None) -> None:
    """Configure consistent application-wide logging."""
    log_level = (level or get_settings().log_level).upper()
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )


def load_prompt(filename: str) -> str:
    """Read a prompt template file from `app/prompts/`."""
    prompt_path = PROMPTS_DIR / filename
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt template not found: {prompt_path}")
    return prompt_path.read_text(encoding="utf-8")
