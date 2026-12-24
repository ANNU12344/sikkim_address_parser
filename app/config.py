"""Application settings, loaded from environment variables and an optional .env file."""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- App ---
    app_name: str = "sikkim-address-parser"
    environment: Literal["dev", "staging", "prod"] = "dev"
    log_level: str = "INFO"
    log_json: bool = True
    # Addresses are personal data: keep them out of logs unless explicitly enabled.
    log_addresses: bool = False
    docs_enabled: bool = True

    # --- Security ---
    # Comma-separated list. Empty = no auth (refused in prod, see validate_for_env).
    api_keys: str = ""
    # Comma-separated list of allowed CORS origins. Empty = CORS disabled.
    cors_origins: str = ""

    # --- Limits ---
    max_address_length: int = Field(1000, ge=10, le=10_000)
    max_batch_size: int = Field(50, ge=1, le=1000)

    # --- Ollama / model ---
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"
    ollama_think: bool = False
    ollama_temperature: float = Field(0.0, ge=0.0, le=2.0)
    ollama_num_ctx: int = Field(4096, ge=512)
    ollama_keep_alive: str = "30m"
    ollama_timeout_s: float = Field(120.0, gt=0)
    # Keep this <= OLLAMA_NUM_PARALLEL on the Ollama server (per API worker).
    ollama_max_concurrency: int = Field(4, ge=1)
    ollama_max_retries: int = Field(2, ge=0, le=5)
    warmup_on_startup: bool = True

    # --- Output checks ---
    # If true, values that cannot be found in the input text are set to null.
    drop_ungrounded: bool = False

    @field_validator("ollama_host")
    @classmethod
    def _strip_slash(cls, v: str) -> str:
        return v.rstrip("/")

    @property
    def api_key_set(self) -> frozenset[str]:
        return frozenset(k.strip() for k in self.api_keys.split(",") if k.strip())

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def validate_for_env(self) -> None:
        """Fail fast on unsafe production configuration."""
        if self.environment == "prod" and not self.api_key_set:
            raise RuntimeError("API_KEYS must be set when ENVIRONMENT=prod")


@lru_cache
def get_settings() -> Settings:
    return Settings()
