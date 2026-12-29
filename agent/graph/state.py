"""Conversation state, persisted by the checkpointer after every step."""
from __future__ import annotations

from typing import NotRequired, TypedDict

from langgraph.graph import MessagesState


class PendingAsk(TypedDict):
    slot: str      # "order_id" | "product_name"
    flow: str      # the route node that asked, resumed once the slot is filled
    prompt: str
    options: list[dict]   # optional choices for the UI: [{"label", "value"}]


class PendingConfirm(TypedDict):
    action: str    # "create_return" | "subscribe_restock" | "handoff" (see nodes.CONFIRM_ACTIONS)
    prompt: str
    payload: dict


class SupportState(MessagesState):
    owner: NotRequired[str | None]             # customer who started the thread (None = anonymous)
    pending_routes: NotRequired[list[str]]     # routes still to run this turn (multi-intent)
    turn_routes: NotRequired[list[str]]        # routes chosen for the latest customer message
    slots: NotRequired[dict[str, str]]         # order_id, product_name; carried across turns
    slot_attempts: NotRequired[dict[str, int]]
    pending_ask: NotRequired[PendingAsk | None]
    pending_confirm: NotRequired[PendingConfirm | None]
    replies: NotRequired[list[str]]            # reply parts of this turn, sent as one message
    citations: NotRequired[list[dict]]
    failed_turns: NotRequired[int]
    handoff_requested: NotRequired[bool]
    handoff_reason: NotRequired[str | None]
    ticket_id: NotRequired[str | None]
