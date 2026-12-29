"""
Graph nodes. Control nodes (router, dispatch, ask, human_input, respond) move the conversation;
route nodes (one per Route) produce replies. Route nodes always return Command(goto=...) and have
no static out-edges, so exactly one next step is scheduled.

Slot filling: a flow missing a detail returns ask_for(...). The "ask" node sends the question,
"human_input" pauses on interrupt(), and the customer's reply goes back through the router,
which either fills the slot (resuming the flow) or notices a change of subject.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command, interrupt

from agent.business_api import BusinessAPI, BusinessAPIError
from agent.graph.entities import extract_order_id, normalize_order_id
from agent.graph.routing import RouteDecision, Router, latest_customer_text, router_history
from agent.graph.state import SupportState
from agent.knowledge import KnowledgeSource, KnowledgeUnavailable
from agent.settings import AgentSettings
from agent.templates import render

logger = logging.getLogger(__name__)

_GREETING = re.compile(r"^\s*(hi|hello|hey|hiya|hola|yo|howdy|greetings|good (morning|afternoon|evening))\b", re.I)
_THANKS = re.compile(r"\b(thanks|thank you|thx|cheers|appreciate)\b", re.I)
_BYE = re.compile(r"\b(bye|goodbye|see you|that's all|that is all)\b", re.I)


@dataclass
class AgentDeps:
    router: Router
    business: BusinessAPI
    knowledge: KnowledgeSource
    settings: AgentSettings


def _replies(state: SupportState, *texts: str) -> list[str]:
    return [*(state.get("replies") or []), *texts]


def _done(state: SupportState, reply: str, **update: Any) -> Command:
    return Command(goto="dispatch", update={"replies": _replies(state, reply), **update})


class SupportNodes:
    def __init__(self, deps: AgentDeps):
        self.deps = deps
        self.settings = deps.settings

    # ---- control nodes -------------------------------------------------------------------

    def router(self, state: SupportState) -> dict[str, Any]:
        messages = state["messages"]
        text = latest_customer_text(messages)
        pending = state.get("pending_ask")
        slots = dict(state.get("slots") or {})
        attempts = dict(state.get("slot_attempts") or {})

        decision: RouteDecision | None = None
        try:
            decision, _usage = self.deps.router.route(
                router_history(messages, self.settings.router_history_messages),
                pending["slot"] if pending else None,
            )
        except Exception:  # a router failure becomes a clarifying question, not a crash
            logger.exception("Router failed")
        confident = decision is not None and decision.confidence >= self.settings.router_min_confidence
        if decision is not None:
            if decision.order_id:
                slots["order_id"] = normalize_order_id(decision.order_id)
            if decision.product_name:
                slots["product_name"] = decision.product_name.strip()

        if pending:
            slot, flow = pending["slot"], pending["flow"]
            value = self._slot_value(slot, text, decision, confident)
            if value:
                slots[slot] = value
                extra = [r for r in (decision.routes if confident else []) if r not in (flow, "clarify", "smalltalk")]
                routes = [flow, *extra]
            elif confident and decision.routes != ["clarify"] and flow not in decision.routes:
                attempts.pop(slot, None)  # the customer changed the subject
                routes = list(decision.routes)
            else:
                routes = [flow]  # ask again; the flow counts attempts
        elif confident:
            routes = list(decision.routes)
        else:
            routes = ["clarify"]

        routes = list(dict.fromkeys(routes))
        failed = (state.get("failed_turns") or 0) + 1 if routes == ["clarify"] else 0
        handoff_reason = None
        if failed >= self.settings.max_failed_turns:
            routes, failed, handoff_reason = ["handoff"], 0, "failures"
        return {"pending_routes": routes, "turn_routes": routes, "slots": slots, "slot_attempts": attempts,
                "pending_ask": None, "failed_turns": failed, "citations": [], "handoff_reason": handoff_reason}

    @staticmethod
    def _slot_value(slot: str, text: str, decision: RouteDecision | None, confident: bool) -> str | None:
        if slot == "order_id":
            if decision is not None and decision.order_id:
                return normalize_order_id(decision.order_id)
            return extract_order_id(text)
        if slot == "product_name":
            if decision is not None and decision.product_name:
                return decision.product_name.strip()
            # A short bare answer ("the galaxy one") to "which product?" is the product name,
            # unless the router confidently recognised a different request.
            other_request = confident and decision.routes not in (["clarify"], ["product_stock"], ["smalltalk"])
            if len(text.split()) <= 6 and not other_request:
                return text.strip(" ?.!")
        return None

    def dispatch(self, state: SupportState) -> Command:
        pending = list(state.get("pending_routes") or [])
        if not pending:
            return Command(goto="respond")
        route = pending.pop(0)
        return Command(goto=route, update={"pending_routes": pending})

    def ask_for(self, state: SupportState, slot: str, flow: str) -> Command:
        attempts = dict(state.get("slot_attempts") or {})
        asked = attempts.get(slot, 0)
        if asked >= self.settings.max_slot_attempts:
            attempts.pop(slot, None)
            return _done(state, render(f"give_up_{slot}"), slot_attempts=attempts)
        attempts[slot] = asked + 1
        prompt = render(f"ask_{slot}" if asked == 0 else f"ask_{slot}_again")
        return Command(goto="ask", update={"pending_ask": {"slot": slot, "flow": flow, "prompt": prompt},
                                           "slot_attempts": attempts})

    def ask(self, state: SupportState) -> dict[str, Any]:
        """Send this turn's replies plus the question, then hand over to human_input."""
        text = "\n\n".join(_replies(state, state["pending_ask"]["prompt"]))
        return {"messages": [AIMessage(text)], "replies": []}

    def human_input(self, state: SupportState) -> Command:
        ask = state["pending_ask"]
        value = interrupt({"type": "input", "slot": ask["slot"], "prompt": ask["prompt"]})
        return Command(goto="router", update={"messages": [HumanMessage(str(value))]})

    def respond(self, state: SupportState) -> dict[str, Any]:
        replies = state.get("replies") or []
        if not replies:
            return {}
        return {"messages": [AIMessage("\n\n".join(replies))], "replies": []}

    # ---- conversational routes -----------------------------------------------------------

    def smalltalk(self, state: SupportState) -> Command:
        text = latest_customer_text(state["messages"])
        key = "bye" if _BYE.search(text) else "thanks" if _THANKS.search(text) else \
            "greet" if _GREETING.search(text) else "smalltalk"
        return _done(state, render(key))

    def out_of_scope(self, state: SupportState) -> Command:
        return _done(state, render("out_of_scope"))

    def clarify(self, state: SupportState) -> Command:
        return _done(state, render("clarify"))

    def handoff(self, state: SupportState) -> Command:
        key = "handoff_after_failures" if state.get("handoff_reason") == "failures" else "handoff"
        return _done(state, render(key), handoff_requested=True)

    # ---- transactional routes ------------------------------------------------------------

    def order_status(self, state: SupportState, config: RunnableConfig) -> Command:
        customer = (config.get("configurable") or {}).get("customer")
        if not customer:  # identity comes from the request (auth), never from the model
            return _done(state, render("sign_in_required"))
        slots = dict(state.get("slots") or {})
        attempts = dict(state.get("slot_attempts") or {})
        order_id = slots.get("order_id")
        if not order_id:
            return self.ask_for(state, "order_id", "order_status")
        attempts.pop("order_id", None)
        try:
            order = self.deps.business.get_order(order_id, customer)
            if not order.found and order_id.isdigit():  # "order 1003" usually means ORD-1003
                alt = self.deps.business.get_order(f"ORD-{order_id}", customer)
                order = alt if alt.found else order
        except BusinessAPIError:
            logger.exception("Order lookup failed")
            return _done(state, render("service_unavailable"), slot_attempts=attempts)
        if not order.found:
            slots.pop("order_id", None)  # don't carry a wrong number into later turns
            return _done(state, render("order_not_found", order_id=order_id), slots=slots, slot_attempts=attempts)
        slots["order_id"] = order.order_id
        return _done(state, self._order_reply(order.order_id, order.status, order.eta), slots=slots,
                     slot_attempts=attempts)

    @staticmethod
    def _order_reply(order_id: str, status: str | None, eta: str | None) -> str:
        kind = (status or "").lower()
        if kind == "shipped":
            return render("order_shipped", order_id=order_id, eta=eta) if eta else \
                render("order_shipped_no_eta", order_id=order_id)
        if kind == "processing":
            return render("order_processing", order_id=order_id)
        if kind == "delivered":
            return render("order_delivered", order_id=order_id, eta=eta) if eta else \
                render("order_delivered_no_date", order_id=order_id)
        return render("order_other", order_id=order_id, status=status)

    def product_stock(self, state: SupportState) -> Command:
        slots = dict(state.get("slots") or {})
        attempts = dict(state.get("slot_attempts") or {})
        name = slots.get("product_name")
        # Without an extracted name, let the catalogue find a product named anywhere in the message.
        query = name or latest_customer_text(state["messages"])
        try:
            info = self.deps.business.get_stock(query)
        except BusinessAPIError:
            logger.exception("Stock lookup failed")
            return _done(state, render("service_unavailable"))
        if not info.found:
            if not name:
                return self.ask_for(state, "product_name", "product_stock")
            slots.pop("product_name", None)
            attempts.pop("product_name", None)
            return _done(state, render("stock_unknown_product", product=name), slots=slots, slot_attempts=attempts)
        slots["product_name"] = info.product_name
        attempts.pop("product_name", None)
        if info.stock and info.stock > 0:
            reply = render("stock_available", product=info.product_name, stock=info.stock,
                           units="unit" if info.stock == 1 else "units")
        elif info.restock_date:
            reply = render("stock_out", product=info.product_name, restock_date=info.restock_date)
        else:
            reply = render("stock_out_no_date", product=info.product_name)
        return _done(state, reply, slots=slots, slot_attempts=attempts)

    def return_refund(self, state: SupportState) -> Command:
        """Interim: return instructions (Rasa parity). Phase 2 replaces this with the guided returns flow."""
        try:
            policy = self.deps.business.get_return_policy()
        except BusinessAPIError:
            logger.exception("Return policy lookup failed")
            return _done(state, render("service_unavailable"))
        return _done(state, render("return_instructions", form_url=policy.form_url, days=policy.days,
                                   condition=f", {policy.condition}" if policy.condition else ""))

    def knowledge(self, state: SupportState) -> Command:
        question = latest_customer_text(state["messages"])
        try:
            result = self.deps.knowledge.answer(question)
        except KnowledgeUnavailable as exc:
            logger.warning("Knowledge unavailable: %s", exc)
            return _done(state, render("knowledge_unavailable"))
        except Exception:
            logger.exception("Knowledge answer failed")
            return _done(state, render("knowledge_unavailable"))
        citations = [*(state.get("citations") or []), *result.get("sources", [])]
        return _done(state, result.get("answer") or render("knowledge_unavailable"), citations=citations)
