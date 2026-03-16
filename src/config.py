from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536
    llm_model: str = "gpt-4o"

    # Storage
    database_url: str = "postgresql://user:pass@localhost:5432/knowledge_agent"
    redis_url: str = "redis://localhost:6379"

    # Slack
    slack_bot_token: str = ""
    slack_app_token: str = ""
    slack_channels: str = "general"

    # GitHub
    github_token: str = ""
    github_repos: str = ""

    # Figma
    figma_access_token: str = ""

    # Chunking
    chunk_size: int = 512
    chunk_overlap: int = 50

    # Redis session
    session_ttl: int = 86400  # 24h

    # Logging
    log_level: str = "INFO"

    @property
    def slack_channel_list(self) -> list[str]:
        return [c.strip() for c in self.slack_channels.split(",") if c.strip()]

    @property
    def github_repo_list(self) -> list[str]:
        return [r.strip() for r in self.github_repos.split(",") if r.strip()]


settings = Settings()
