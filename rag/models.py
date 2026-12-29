"""
Model factory: chat models are configuration, not code (decision D2).

A model spec is "provider:model", for example:

    openai:gpt-5.4-mini
    anthropic:claude-haiku-5-5          (needs the langchain-anthropic package)
    deepseek-compat:deepseek-flash      (DeepSeek through its OpenAI-compatible API)

Settings are read from the environment at call time, so tests and the eval
harness can override them per run.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

DEEPSEEK_BASE_URL = "https://api.deepseek.com"

# Environment variable that must hold the API key for each provider.
PROVIDER_KEY_ENV = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "deepseek-compat": "DEEPSEEK_API_KEY",
    "google_genai": "GOOGLE_API_KEY",
}


class ModelConfigError(RuntimeError):
    """A model cannot be built: bad spec, missing API key or missing provider package."""


@dataclass(frozen=True)
class ModelSettings:
    generator: str
    hyde: str
    embeddings: str
    temperature: float | None
    max_tokens: int | None


def get_settings() -> ModelSettings:
    temperature = os.getenv("LLM_TEMPERATURE")
    max_tokens = os.getenv("LLM_MAX_TOKENS")
    return ModelSettings(
        generator=os.getenv("GENERATOR_MODEL", "deepseek-compat:deepseek-flash"),
        hyde=os.getenv("HYDE_MODEL", "openai:gpt-5.4-mini"),
        embeddings=os.getenv("EMBEDDING_MODEL", "text-embedding-3-large"),
        # Unset by default: several current reasoning models reject a custom temperature.
        temperature=float(temperature) if temperature else None,
        max_tokens=int(max_tokens) if max_tokens else None,
    )


def parse_spec(spec: str) -> tuple[str, str]:
    provider, sep, model = spec.partition(":")
    if not sep or not provider.strip() or not model.strip():
        raise ModelConfigError(f"Model spec {spec!r} must look like 'provider:model'")
    return provider.strip(), model.strip()


# LangChain integration package each provider needs.
PROVIDER_PACKAGE = {
    "openai": "langchain_openai",
    "deepseek-compat": "langchain_openai",
    "anthropic": "langchain_anthropic",
    "deepseek": "langchain_deepseek",
    "google_genai": "langchain_google_genai",
}


def missing_package_for(spec: str) -> str | None:
    """Name of the uninstalled integration package this spec needs, or None."""
    import importlib.util

    provider, _ = parse_spec(spec)
    module = PROVIDER_PACKAGE.get(provider)
    if module and importlib.util.find_spec(module) is None:
        return module.replace("_", "-")
    return None


def missing_env_for(spec: str) -> str | None:
    """Name of the unset API-key variable this spec needs, or None if it is ready."""
    provider, _ = parse_spec(spec)
    key_env = PROVIDER_KEY_ENV.get(provider)
    if key_env and not os.getenv(key_env):
        return key_env
    return None


def generation_kwargs() -> dict[str, Any]:
    s = get_settings()
    kwargs: dict[str, Any] = {}
    if s.temperature is not None:
        kwargs["temperature"] = s.temperature
    if s.max_tokens is not None:
        kwargs["max_tokens"] = s.max_tokens
    return kwargs


def build_chat_model(spec: str, **kwargs: Any) -> BaseChatModel:
    provider, model = parse_spec(spec)
    missing = missing_env_for(spec)
    if missing:
        raise ModelConfigError(f"{spec}: environment variable {missing} is not set")

    if provider == "deepseek-compat":
        # DeepSeek turns thinking mode on by default. With tools, thinking mode needs
        # reasoning_content sent back on every later turn (else HTTP 400), which the
        # OpenAI client does not do, so thinking is switched off on this path.
        return init_chat_model(
            model,
            model_provider="openai",
            base_url=os.getenv("DEEPSEEK_BASE_URL", DEEPSEEK_BASE_URL),
            api_key=os.environ[PROVIDER_KEY_ENV[provider]],
            extra_body={"thinking": {"type": "disabled"}},
            **kwargs,
        )
    try:
        return init_chat_model(model, model_provider=provider, **kwargs)
    except ImportError as exc:
        raise ModelConfigError(f"{spec}: provider package is not installed ({exc})") from exc


def structured_output_method(spec: str) -> str | None:
    """Structured-output method to request for a spec (None = the provider default).

    DeepSeek's OpenAI-compatible endpoint does not accept OpenAI's json_schema
    response format, so it goes through tool calling instead.
    """
    provider, _ = parse_spec(spec)
    return "function_calling" if provider == "deepseek-compat" else None
