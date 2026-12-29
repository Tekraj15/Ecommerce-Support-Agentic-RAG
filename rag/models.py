"""
Model factory: chat models are configuration, not code (decision D2).

A model spec is "provider:model", for example:

    openai:gpt-5.4-mini
    anthropic:claude-haiku-5-5
    deepseek-compat:deepseek-flash      DeepSeek via its OpenAI-compatible API, thinking mode off
    deepseek:deepseek-v4-pro            DeepSeek via langchain-deepseek, thinking mode on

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
    grader: str
    embeddings: str
    generator_fallback: str | None
    grader_fallback: str | None
    temperature: float | None
    max_tokens: int | None


def get_settings() -> ModelSettings:
    temperature = os.getenv("LLM_TEMPERATURE")
    max_tokens = os.getenv("LLM_MAX_TOKENS")
    return ModelSettings(
        generator=os.getenv("GENERATOR_MODEL", "deepseek-compat:deepseek-flash"),
        hyde=os.getenv("HYDE_MODEL", "openai:gpt-5.4-mini"),
        grader=os.getenv("GRADER_MODEL", "openai:gpt-5.4-mini"),   # corrective-RAG judges (fast tier)
        embeddings=os.getenv("EMBEDDING_MODEL", "text-embedding-3-large"),
        # Optional second providers, used when the primary call raises (outage, rate limit, ...).
        generator_fallback=os.getenv("GENERATOR_FALLBACK_MODEL") or None,
        grader_fallback=os.getenv("GRADER_FALLBACK_MODEL") or None,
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

    if provider == "deepseek":
        # Native integration, thinking mode on (DeepSeek's default), reasoning passed back.
        return _chat_deepseek_with_reasoning()(
            model=model,
            api_key=os.environ[PROVIDER_KEY_ENV[provider]],
            api_base=os.getenv("DEEPSEEK_BASE_URL", DEEPSEEK_BASE_URL),
            **kwargs,
        )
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


_DEEPSEEK_REASONING_CLS = None


def _chat_deepseek_with_reasoning():
    """ChatDeepSeek subclass that sends reasoning_content back on earlier assistant turns.

    DeepSeek's thinking mode rejects (HTTP 400) any request that carries tools unless every
    earlier assistant turn includes its reasoning_content. langchain-deepseek 1.2.1 stores the
    reasoning in additional_kwargs but leaves it out of the request. Built lazily so this module
    imports without the package.
    """
    global _DEEPSEEK_REASONING_CLS
    if _DEEPSEEK_REASONING_CLS is None:
        from langchain_core.messages import AIMessage
        from langchain_deepseek import ChatDeepSeek

        class ChatDeepSeekWithReasoning(ChatDeepSeek):
            def _get_request_payload(self, input_: Any, *, stop: list[str] | None = None, **kwargs: Any) -> dict:
                payload = super()._get_request_payload(input_, stop=stop, **kwargs)
                messages = self._convert_input(input_).to_messages()
                sent = payload.get("messages", [])
                if len(messages) == len(sent):  # chat-completions payloads map 1:1 to the input
                    for original, out in zip(messages, sent):
                        reasoning = (original.additional_kwargs.get("reasoning_content")
                                     if isinstance(original, AIMessage) else None)
                        if reasoning is not None and out.get("role") == "assistant":
                            out["reasoning_content"] = reasoning
                return payload

        _DEEPSEEK_REASONING_CLS = ChatDeepSeekWithReasoning
    return _DEEPSEEK_REASONING_CLS


def structured_output_method(spec: str) -> str | None:
    """Structured-output method to request for a spec (None = the provider default).

    DeepSeek's OpenAI-compatible endpoint does not accept OpenAI's json_schema
    response format, so it goes through tool calling instead.
    """
    provider, _ = parse_spec(spec)
    return "function_calling" if provider == "deepseek-compat" else None


def structured_model(spec: str, schema: Any, fallback_spec: str | None = None, include_raw: bool = False,
                     model: BaseChatModel | None = None):
    """A structured-output runnable for `spec`, failing over to `fallback_spec` when the call raises."""
    def build(model_spec: str, prebuilt: BaseChatModel | None = None):
        chat = prebuilt if prebuilt is not None else build_chat_model(model_spec)
        method = structured_output_method(model_spec)
        kwargs: dict[str, Any] = {"include_raw": include_raw} | ({"method": method} if method else {})
        return chat.with_structured_output(schema, **kwargs)

    primary = build(spec, model)
    return primary.with_fallbacks([build(fallback_spec)]) if fallback_spec else primary

