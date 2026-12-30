"""
Agent service settings, read from the environment (and .env).

AGENT_DATABASE_URL is deliberately separate from DATABASE_URL, which config.py uses for the
business database: conversation checkpoints live in their own database.
"""
from __future__ import annotations

from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class AgentSettings(BaseSettings):
    # env_ignore_empty: docker compose passes unset variables as "" (FOO=${FOO:-}); treat them as unset.
    model_config = SettingsConfigDict(env_prefix="AGENT_", env_file=".env", extra="ignore", env_ignore_empty=True)

    # Required, no default: "dev" trusts the X-Customer-Email header (development only); "jwt" verifies
    # a bearer token (agent/auth.py).
    auth_mode: Literal["dev", "jwt"] | None = None
    jwt_secret: SecretStr | None = None      # AGENT_JWT_SECRET, at least 32 bytes
    jwt_issuer: str | None = None
    jwt_audience: str | None = None
    jwt_leeway_s: int = 30
    metrics_enabled: bool = True             # GET /metrics (Prometheus)

    # Postgres URL for conversation checkpoints. Unset = in-memory (lost on restart; dev and tests only).
    database_url: str | None = None
    business_api_url: str = "http://localhost:5000/api"
    business_api_timeout_s: float = 5.0

    # provider:model spec (rag/models.py), or "keyword" for the offline dev router.
    router_model: str = Field("openai:gpt-5.4-mini", validation_alias=AliasChoices("ROUTER_MODEL", "AGENT_ROUTER_MODEL"))
    router_fallback_model: str | None = Field(None, validation_alias=AliasChoices("ROUTER_FALLBACK_MODEL",
                                                                                 "AGENT_ROUTER_FALLBACK_MODEL"))
    router_min_confidence: float = 0.6
    router_history_messages: int = 6

    # corrective (default) | legacy (Phase 0 controller) | offline (keyless development)
    knowledge_backend: Literal["corrective", "legacy", "offline"] = "corrective"
    kb_dir: str = "data/kb"

    rate_limit_per_minute: int = 30   # per customer (or client IP when anonymous); 0 disables
    daily_turn_limit: int = 0         # all customers together, per UTC day; bounds model spend. 0 disables
    thread_lock_timeout_s: float = 10.0  # wait for a busy conversation before answering 409

    max_message_chars: int = 2000
    max_slot_attempts: int = 2   # times the bot asks for the same missing detail before giving up
    max_failed_turns: int = 2    # unclear turns in a row before offering a human
