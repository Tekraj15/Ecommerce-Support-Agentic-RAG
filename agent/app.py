"""
Agent service HTTP API.

    POST /v1/chat                      {"message": "...", "thread_id": optional}
    POST /v1/threads/{thread_id}/resume {"value": ...}   structured answer to a pending interrupt
    GET  /v1/threads/{thread_id}        history and pending interrupt
    POST /v1/feedback                   {"thread_id", "rating": "up"|"down", "comment": optional}
    GET  /metrics                       Prometheus metrics (keep it on the internal network)
    GET  /health

Chat and resume are rate limited per customer (or client IP when anonymous), and AGENT_DAILY_TURN_LIMIT
caps turns per day for the whole service: 429 with Retry-After.
A second request on a conversation that is still running waits briefly, then gets 409.

Responses are Server-Sent Events when the request has `Accept: text/event-stream`, otherwise
JSON ({"thread_id", "reply", "interrupt", "routes", "citations", "events"}). Event names are
listed in agent/service.py.

Run:  uvicorn agent.app:app --port 8000
"""
from __future__ import annotations

import json
import logging
import re
import uuid
from contextlib import asynccontextmanager
from typing import Annotated, Any, Iterator, Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from agent.ratelimit import DailyTurnBudget, SlidingWindowLimiter
from agent.service import ChatService, NoPendingInterrupt, ThreadBusy, ThreadNotFound, build_service
from agent.settings import AgentSettings

logger = logging.getLogger(__name__)

THREAD_ID = r"^[A-Za-z0-9_-]{1,64}$"
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    thread_id: str | None = Field(default=None, pattern=THREAD_ID)


class ResumeRequest(BaseModel):
    value: Any


class FeedbackRequest(BaseModel):
    thread_id: str = Field(pattern=THREAD_ID)
    rating: Literal["up", "down"]
    comment: str | None = Field(default=None, max_length=1000)


def chat_service(request: Request) -> ChatService:
    return request.app.state.chat


def current_customer(request: Request) -> str | None:
    """The only place identity is resolved.

    jwt: `Authorization: Bearer <token>` (agent/auth.py). No token = anonymous; a bad token = 401.
    dev: the X-Customer-Email header (spoofable; development only).
    """
    settings = request.app.state.settings
    if settings.auth_mode == "jwt":
        from agent.auth import InvalidToken, verify_token

        header = request.headers.get("Authorization", "")
        if not header:
            return None
        scheme, _, token = header.partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            raise HTTPException(status_code=401, detail="Use Authorization: Bearer <token>",
                                headers={"WWW-Authenticate": "Bearer"})
        try:
            return verify_token(token.strip(), settings.jwt_secret.get_secret_value() if settings.jwt_secret else "",
                                settings.jwt_issuer, settings.jwt_audience, settings.jwt_leeway_s)
        except InvalidToken:
            raise HTTPException(status_code=401, detail="Invalid or expired token",
                                headers={"WWW-Authenticate": 'Bearer error="invalid_token"'})
    if settings.auth_mode != "dev":
        return None
    raw = request.headers.get("X-Customer-Email")
    if raw is None or not raw.strip():
        return None
    email = raw.strip().lower()
    if not _EMAIL.match(email):
        raise HTTPException(status_code=400, detail="Invalid X-Customer-Email header")
    return email


def rate_limit(request: Request, customer: Annotated[str | None, Depends(current_customer)]) -> None:
    key = customer or f"ip:{request.client.host if request.client else 'unknown'}"
    allowed, retry_after = request.app.state.limiter.allow(key)
    detail = "Too many messages; please slow down"
    if allowed:  # only turns that will run use up the daily budget
        allowed, retry_after = request.app.state.daily_budget.allow()
        detail = "The assistant has reached today's message limit; please come back tomorrow"
    if not allowed:
        request.app.state.chat.metrics.rate_limited()
        raise HTTPException(status_code=429, detail=detail,
                            headers={"Retry-After": str(max(1, int(retry_after + 0.999)))})


# Module level on purpose: with `from __future__ import annotations`, FastAPI resolves these by name.
ChatDep = Annotated[ChatService, Depends(chat_service)]
CustomerDep = Annotated[str | None, Depends(current_customer)]
RateLimited = Depends(rate_limit)


def create_app(service: ChatService | None = None, settings: AgentSettings | None = None) -> FastAPI:
    """With `service`, the app uses it as is (tests). Otherwise it builds the production service at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings or AgentSettings()
        app.state.limiter = SlidingWindowLimiter(app.state.settings.rate_limit_per_minute)
        app.state.daily_budget = DailyTurnBudget(app.state.settings.daily_turn_limit)
        close = None
        if service is None:
            # Production path only (tests pass a service). No-op if logging is already configured.
            logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
            from agent.safety import PIIMaskingFilter

            for handler in logging.getLogger().handlers:  # mask personal data in every log line
                handler.addFilter(PIIMaskingFilter())
            app.state.chat, close = build_service(app.state.settings)
        else:
            app.state.chat = service
        try:
            yield
        finally:
            if close:
                close()

    app = FastAPI(title="E-commerce Support Agent", version="0.1.0", lifespan=lifespan)

    @app.middleware("http")
    async def record_http(request: Request, call_next):
        import time

        started = time.perf_counter()
        response = await call_next(request)
        route = request.scope.get("route")
        path = getattr(route, "path", "unmatched")  # the template, e.g. /v1/threads/{thread_id}
        chat = getattr(request.app.state, "chat", None)
        if chat is not None:
            chat.metrics.http(request.method, path, response.status_code, time.perf_counter() - started)
        return response

    def respond(request: Request, thread_id: str, events: Iterator[dict[str, Any]]):
        if "text/event-stream" in request.headers.get("accept", ""):
            def sse() -> Iterator[str]:
                for event in events:
                    yield f"event: {event['event']}\ndata: {json.dumps(event['data'])}\n\n"
            return StreamingResponse(sse(), media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        collected = list(events)
        done = next((e["data"] for e in collected if e["event"] == "done"), {})
        error = next((e["data"] for e in collected if e["event"] == "error"), None)
        body = {
            "thread_id": thread_id,
            "reply": "\n\n".join(e["data"]["content"] for e in collected if e["event"] == "message"),
            "interrupt": next((e["data"] for e in collected if e["event"] == "interrupt"), None),
            "routes": done.get("routes", []),
            "citations": done.get("citations", []),
            "handoff": done.get("handoff", False),
            "events": collected,
        }
        if error:
            body["error"] = error["message"]
        return JSONResponse(body, status_code=500 if error else 200)

    @app.get("/metrics")
    def metrics(request: Request):
        exporter = getattr(request.app.state.chat.metrics, "exposition", None)
        if not request.app.state.settings.metrics_enabled or exporter is None:
            raise HTTPException(status_code=404, detail="Metrics are disabled")
        body, content_type = exporter()
        return Response(body, media_type=content_type)

    @app.get("/health")
    def health(request: Request):
        chat = request.app.state.chat
        return {"status": "ok", "checkpointer": chat.checkpointer_kind}

    @app.post("/v1/chat", dependencies=[RateLimited])
    def chat(body: ChatRequest, request: Request, chat: ChatDep, customer: CustomerDep):
        limit = request.app.state.settings.max_message_chars
        message = body.message.strip()
        if not message:
            raise HTTPException(status_code=422, detail="message is empty")
        if len(message) > limit:
            raise HTTPException(status_code=422, detail=f"message is longer than {limit} characters")
        thread_id = body.thread_id or uuid.uuid4().hex
        try:
            events = chat.send(thread_id, message, customer)
            first = next(events)  # surface ownership and busy errors before the response starts
        except ThreadNotFound:
            raise HTTPException(status_code=404, detail="Thread not found")
        except ThreadBusy:
            raise HTTPException(status_code=409, detail="This conversation is busy; try again in a moment")
        return respond(request, thread_id, _prepend(first, events))

    @app.post("/v1/threads/{thread_id}/resume", dependencies=[RateLimited])
    def resume(thread_id: str, body: ResumeRequest, request: Request, chat: ChatDep, customer: CustomerDep):
        _check_thread_id(thread_id)
        try:
            events = chat.resume(thread_id, body.value, customer)
            first = next(events)
        except ThreadNotFound:
            raise HTTPException(status_code=404, detail="Thread not found")
        except NoPendingInterrupt:
            raise HTTPException(status_code=409, detail="This conversation is not waiting for input")
        except ThreadBusy:
            raise HTTPException(status_code=409, detail="This conversation is busy; try again in a moment")
        return respond(request, thread_id, _prepend(first, events))

    @app.get("/v1/threads/{thread_id}")
    def get_thread(thread_id: str, chat: ChatDep, customer: CustomerDep):
        _check_thread_id(thread_id)
        try:
            return chat.get_thread(thread_id, customer)
        except ThreadNotFound:
            raise HTTPException(status_code=404, detail="Thread not found")

    @app.post("/v1/feedback")
    def feedback(body: FeedbackRequest, chat: ChatDep, customer: CustomerDep):
        try:
            return chat.record_feedback(body.thread_id, customer, body.rating, body.comment)
        except ThreadNotFound:
            raise HTTPException(status_code=404, detail="Thread not found")

    return app


def _check_thread_id(thread_id: str) -> None:
    if not re.match(THREAD_ID, thread_id):
        raise HTTPException(status_code=422, detail="Invalid thread id")


def _prepend(first: dict[str, Any], rest: Iterator[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    yield first
    yield from rest


app = create_app()
