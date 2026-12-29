"""
Tracing (decision D3: Langfuse, OpenTelemetry-based).

One trace per conversation turn, with the session set to the thread and the user set to a hash
of the customer's email. Every exported span passes `mask_otel_spans` (emails, card and phone
numbers masked); if masking fails, Langfuse drops the batch instead of exporting raw data.

Enabled when LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set (LANGFUSE_BASE_URL defaults to
Langfuse Cloud; point it at a self-hosted instance later). Otherwise tracing is a no-op.
"""
from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from agent.memory import customer_key
from agent.safety import mask_otel_spans, mask_pii

logger = logging.getLogger(__name__)


@dataclass
class TurnTrace:
    callbacks: list[Any] = field(default_factory=list)
    trace_id: str | None = None
    finish: Callable[[str, dict[str, Any]], None] = lambda output, metadata: None


class NoTracing:
    enabled = False

    @contextmanager
    def turn(self, thread_id: str, customer: str | None, message: str) -> Iterator[TurnTrace]:
        yield TurnTrace()

    def score(self, trace_id: str, name: str, value: float, comment: str | None = None) -> None:
        pass

    def shutdown(self) -> None:
        pass


class LangfuseTracing:
    enabled = True

    def __init__(self, public_key: str, secret_key: str, base_url: str | None = None,
                 environment: str | None = None, span_exporter: Any = None):
        from langfuse import Langfuse

        self.public_key = public_key
        self.client = Langfuse(public_key=public_key, secret_key=secret_key, base_url=base_url,
                               environment=environment, mask_otel_spans=mask_otel_spans, span_exporter=span_exporter)

    @contextmanager
    def turn(self, thread_id: str, customer: str | None, message: str) -> Iterator[TurnTrace]:
        from langfuse import propagate_attributes
        from langfuse.langchain import CallbackHandler

        user = customer_key(customer) if customer else "anonymous"
        with self.client.start_as_current_observation(name="chat-turn", as_type="span", input=message) as span, \
                propagate_attributes(user_id=user, session_id=thread_id):
            yield TurnTrace(
                callbacks=[CallbackHandler(public_key=self.public_key)],
                trace_id=span.trace_id,
                finish=lambda output, metadata: span.update(output=output, metadata=metadata),
            )

    def score(self, trace_id: str, name: str, value: float, comment: str | None = None) -> None:
        try:
            self.client.create_score(name=name, value=value, trace_id=trace_id, data_type="NUMERIC",
                                     comment=mask_pii(comment) if comment else None)
        except Exception:
            logger.exception("Could not send a score to Langfuse")

    def shutdown(self) -> None:
        try:
            self.client.flush()
            self.client.shutdown()
        except Exception:
            logger.exception("Langfuse shutdown failed")


def build_tracing() -> NoTracing | LangfuseTracing:
    public_key, secret_key = os.getenv("LANGFUSE_PUBLIC_KEY"), os.getenv("LANGFUSE_SECRET_KEY")
    if not (public_key and secret_key):
        logger.info("Langfuse keys not set: tracing disabled")
        return NoTracing()
    base_url = os.getenv("LANGFUSE_BASE_URL") or os.getenv("LANGFUSE_HOST")
    return LangfuseTracing(public_key, secret_key, base_url, os.getenv("LANGFUSE_ENVIRONMENT"))
