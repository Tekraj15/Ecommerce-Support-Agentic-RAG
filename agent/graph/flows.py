"""
Business flows: orders, stock (with the restock offer), returns, knowledge and handoff.

Writes happen only in the do_* nodes and handoff, after the customer confirms (or asks for a
person). Every write carries an idempotency key derived from the thread, so a retry or a re-run
after a crash cannot create a second return, subscription or ticket.
"""
from __future__ import annotations

import logging

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from langgraph.types import Command

from agent.business_api import BusinessAPIError
from agent.graph.nodes import ControlNodes, _done
from agent.graph.routing import latest_customer_text
from agent.graph.state import SupportState
from agent.knowledge import KnowledgeUnavailable
from agent.memory import recent_issues, record_kb_gap, remember_issue
from agent.templates import render

logger = logging.getLogger(__name__)

_CONDITION_PHRASES = {"sealed box": "in its sealed box ", "unopened": "unopened ", "with receipt": "with the receipt "}


def _customer(config: RunnableConfig) -> str | None:
    return (config.get("configurable") or {}).get("customer")


def _thread(config: RunnableConfig) -> str:
    return (config.get("configurable") or {}).get("thread_id", "")


def _transcript(state: SupportState, limit: int = 12) -> list[dict[str, str]]:
    return [{"role": "assistant" if isinstance(m, AIMessage) else "customer", "content": m.text}
            for m in state["messages"][-limit:] if isinstance(m, (AIMessage, HumanMessage))]


class FlowNodes(ControlNodes):
    # ---- orders ------------------------------------------------------------------------------

    def order_status(self, state: SupportState, config: RunnableConfig) -> Command:
        customer = _customer(config)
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

    # ---- stock -------------------------------------------------------------------------------

    def product_stock(self, state: SupportState, config: RunnableConfig) -> Command:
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
            return _done(state, reply, slots=slots, slot_attempts=attempts)
        reply = render("stock_out", product=info.product_name, restock_date=info.restock_date) if info.restock_date \
            else render("stock_out_no_date", product=info.product_name)
        if not _customer(config):
            return _done(state, reply, slots=slots, slot_attempts=attempts)
        return self.confirm(state, "subscribe_restock", render("offer_restock"),
                            {"product_name": info.product_name}, reply=reply, slots=slots, slot_attempts=attempts)

    def do_subscribe_restock(self, state: SupportState, config: RunnableConfig, runtime: Runtime) -> Command:
        customer = _customer(config)
        product = state["pending_confirm"]["payload"]["product_name"]
        cleared = {"pending_confirm": None}
        try:
            result = self.deps.business.subscribe_restock(product, customer, f"{_thread(config)}:restock:{product}")
        except BusinessAPIError:
            logger.exception("Restock subscription failed")
            return _done(state, render("service_unavailable"), **cleared)
        self.deps.metrics.write("subscribe_restock", result.status)
        if result.status not in ("created", "replayed"):
            return _done(state, render("stock_unknown_product", product=product), **cleared)
        remember_issue(runtime.store, customer, "restock_subscription", result.data["subscription_id"], product=product)
        return _done(state, render("restock_subscribed", email=customer, product=product), **cleared)

    # ---- returns -----------------------------------------------------------------------------

    def return_refund(self, state: SupportState, config: RunnableConfig) -> Command:
        customer = _customer(config)
        if not customer:
            return _done(state, render("sign_in_required_returns"))
        slots = dict(state.get("slots") or {})
        attempts = dict(state.get("slot_attempts") or {})
        order_id = slots.get("order_id")
        api = self.deps.business
        try:
            if not order_id:
                orders = api.list_orders(customer)
                if not orders:
                    return _done(state, render("no_orders"))
                if len(orders) > 1:
                    options = [{"label": f"{o.order_id} · {o.product_name} ({o.status.lower()})", "value": o.order_id}
                               for o in orders]
                    listing = "\n".join(f"- {o['label']}" for o in options)
                    return self.ask_for(state, "order_id", "return_refund", prompt_key="ask_return_order",
                                        options=options, orders=listing)
                order_id = orders[0].order_id  # a single order: the confirmation step shows it
            eligibility = api.check_return_eligibility(order_id, customer)
        except BusinessAPIError:
            logger.exception("Return lookup failed")
            return _done(state, render("service_unavailable"))
        attempts.pop("order_id", None)
        if not eligibility.found:
            slots.pop("order_id", None)
            return _done(state, render("order_not_found", order_id=order_id), slots=slots, slot_attempts=attempts)
        slots["order_id"] = order_id
        if not eligibility.eligible:
            return _done(state, self._ineligible_reply(eligibility), slots=slots, slot_attempts=attempts)
        prompt = render("confirm_return", order_id=order_id, product=eligibility.product_name,
                        condition=_CONDITION_PHRASES.get(eligibility.condition or "", ""),
                        return_by=eligibility.return_by)
        return self.confirm(state, "create_return", prompt, {"order_id": order_id, "product": eligibility.product_name},
                            slots=slots, slot_attempts=attempts)

    @staticmethod
    def _ineligible_reply(e) -> str:
        if e.reason == "already_returned":
            return render("return_already_exists", order_id=e.order_id, return_id=e.return_id)
        if e.reason == "window_expired":
            return render("return_window_expired", order_id=e.order_id, product=e.product_name, return_by=e.return_by)
        return render("return_not_delivered", order_id=e.order_id, days=e.days)

    def do_create_return(self, state: SupportState, config: RunnableConfig, runtime: Runtime) -> Command:
        customer = _customer(config)
        payload = state["pending_confirm"]["payload"]
        order_id = payload["order_id"]
        cleared = {"pending_confirm": None}
        try:
            result = self.deps.business.create_return(order_id, customer, f"{_thread(config)}:return:{order_id}")
        except BusinessAPIError:
            logger.exception("Return creation failed")
            return _done(state, render("service_unavailable"), **cleared)
        self.deps.metrics.write("create_return", result.status)
        if result.status == "not_found":
            return _done(state, render("order_not_found", order_id=order_id), **cleared)
        if result.status == "rejected":
            reason = result.data.get("reason")
            reply = render("return_already_exists", order_id=order_id, return_id=result.data.get("return_id")) \
                if reason == "already_returned" else render("return_not_possible", order_id=order_id)
            return _done(state, reply, **cleared)
        data = result.data
        remember_issue(runtime.store, customer, "return", data["return_id"], order_id=order_id, product=data.get("product_name"))
        return _done(state, render("return_created", return_id=data["return_id"], order_id=order_id, email=customer,
                                   refund_time=data.get("refund_processing_time", "a few business days")), **cleared)

    # ---- knowledge ---------------------------------------------------------------------------

    def knowledge(self, state: SupportState, config: RunnableConfig, runtime: Runtime) -> Command:
        question = latest_customer_text(state["messages"])
        history = [f"{t['role']}: {t['content']}" for t in _transcript(state, limit=6)[:-1]]
        try:
            result = self.deps.knowledge.answer(question, history)
        except KnowledgeUnavailable as exc:
            logger.warning("Knowledge unavailable: %s", exc)
            return _done(state, render("knowledge_unavailable"))
        except Exception:
            logger.exception("Knowledge answer failed")
            return _done(state, render("knowledge_unavailable"))
        if result.get("kb_gap"):
            record_kb_gap(runtime.store, question)
            self.deps.metrics.kb_gap()
        if result.get("abstained"):
            if state.get("handoff_requested"):
                return _done(state, render("kb_gap"))
            return self.confirm(state, "handoff", render("kb_gap_offer_handoff"), {}, handoff_reason="kb_gap")
        citations = [*(state.get("citations") or []), *result.get("sources", [])]
        return _done(state, result.get("answer") or render("knowledge_unavailable"), citations=citations)

    # ---- handoff -----------------------------------------------------------------------------

    def handoff(self, state: SupportState, config: RunnableConfig, runtime: Runtime) -> Command:
        customer = _customer(config)
        reason = state.get("handoff_reason") or "requested"
        cleared = {"pending_confirm": None, "handoff_requested": True}
        slots = state.get("slots") or {}
        issues = recent_issues(runtime.store, customer) if customer else []
        summary = "; ".join(filter(None, [
            f"Reason: {reason}",
            f"Customer: {customer or 'not signed in'}",
            f"Known details: {', '.join(f'{k}={v}' for k, v in slots.items())}" if slots else None,
            "Recent issues: " + ", ".join(f"{i['kind']} {i['ref']}" for i in issues) if issues else None,
            f"Last message: {latest_customer_text(state['messages'])[:200]}",
        ]))
        ticket_id = None
        try:
            result = self.deps.business.create_ticket(summary, _transcript(state), reason, f"{_thread(config)}:handoff",
                                                      customer)
            ticket_id = result.data.get("ticket_id")
        except BusinessAPIError:
            logger.exception("Could not create a handoff ticket")
        self.deps.metrics.handoff(reason)
        if ticket_id and customer:
            remember_issue(runtime.store, customer, "handoff", ticket_id, reason=reason)
        if ticket_id:
            reply = render("handoff_ticket", ticket_id=ticket_id)
        else:
            reply = render("handoff_after_failures" if reason == "failures" else "handoff")
        return _done(state, reply, ticket_id=ticket_id, **cleared)


class SupportNodes(FlowNodes):
    """Every node of the conversation graph."""
