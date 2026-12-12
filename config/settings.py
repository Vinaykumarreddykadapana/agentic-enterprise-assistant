from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    POSTGRES_DB: str = "enterprise_db"
    POSTGRES_USER: str = "enterprise_user"
    POSTGRES_PASSWORD: str = ""
    AGENT_DB_PASSWORD: str = ""
    AGENT_DATABASE_URL: str = ""
    RESEARCH_DATABASE_URL: str = ""

    APP_NAME: str = "Agentic Enterprise Assistant"
    APP_ENV: str = "development"

    LLM_PROVIDER: str = "ollama"

    OLLAMA_MODEL: str = "qwen2.5:7b"
    OLLAMA_BASE_URL: str = "http://localhost:11434"

    AZURE_OPENAI_API_KEY: str = ""
    AZURE_OPENAI_ENDPOINT: str = ""
    AZURE_OPENAI_DEPLOYMENT: str = ""
    AZURE_OPENAI_API_VERSION: str = ""

    DATABASE_URL: str = ""

    # MCP. Only the local stdio transport is supported.
    MCP_TRANSPORT: Literal["stdio"] = "stdio"
    MCP_STARTUP_TIMEOUT: float = Field(default=60, gt=0, le=300)
    # The first document search also loads the embedding model.
    MCP_CALL_TIMEOUT: float = Field(default=60, gt=0, le=300)
    MCP_MAX_RETRIES: int = Field(default=1, ge=0, le=3)
    MCP_MAX_ROWS: int = Field(default=500, ge=1, le=500)
    # Comma-separated document names. Empty allows every
    # ingested document (single-user local demo).
    MCP_ALLOWED_DOCUMENTS: str = ""

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore"
    )


settings = Settings()