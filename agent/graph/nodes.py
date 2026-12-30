"""
Control and conversational nodes. Business flows live in flows.py.

Route nodes always return Command(goto=...) and have no static out-edges, so exactly one next
step is scheduled.

Slot filling: a flow missing a detail returns ask_for(...). "ask" sends the question,
"human_input" pauses on interrupt(), and the reply goes back through the router, which either
fills the slot (resuming the flow) or notices a change of subject.

Confirmation: a flow about to change something returns confirm(...). "ask_confirm" sends the
question, "await_confirm" pauses on interrupt(). Only an explicit yes (a button or "yes", "go
ahead", ...) runs the action. A no cancels. Anything else is handled as a new request and never
counts as consent.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command, interrupt

from agent.business_api import BusinessAPI
from agent.graph.entities import extract_order_id, normalize_order_id
from agent.graph.routing import RouteDecision, Router, latest_customer_text, router_history
from agent.graph.state import SupportState
from agent.knowledge import KnowledgeSource
from agent.metrics import Metrics, NoMetrics
from agent.safety import OutputGuard, detect_injection
from agent.settings import AgentSettings
from agent.templates import render

logger = logging.getLogger(__name__)

_GREETING = re.compile(r"^\s*(hi|hello|hey|hiya|hola|yo|howdy|greetings|good (morning|afternoon|evening))\b", re.I)
_THANKS = re.compile(r"\b(thanks|thank you|thx|cheers|appreciate)\b", re.I)
_BYE = re.compile(r"\b(bye|goodbye|see you|that's all|that is all)\b", re.I)
_YES = re.compile(r"^\s*(y|yes|yeah|yep|yup|sure|ok|okay|confirm(ed)?|go ahead|do it|please do|sounds good|"
                  r"absolutely|of course|correct)\b", re.I)
# A yes counts only when every word of the reply is one of these: "ok, don't", "yes, but..." and
# "ok let me think" also start with a yes. Anything else is asked again, which costs one short turn.
_YES_WORDS = frozenset("""
    y yes yeah yep yup sure ok okay confirm confirmed absolutely of course correct right fine good great perfect
    go ahead do it proceed please sounds thanks thank you that that's is i i'd i'll want would like to a an the this my
    me for with and set up create start make return refund send email notify instructions connect agent human person
    someone team when it's its back in stock now
""".split())
_NO = re.compile(r"^\s*(n|no|nope|nah|cancel|stop|don'?t|do not|never ?mind|not now)\b", re.I)
_DECLINE = re.compile(  # a refusal later in the reply: "Actually, never mind - please don't go ahead"
    r"\b(never ?mind|not now|(rather|prefer) not|changed my mind|forget it|leave it|no wait|actually,? no|"
    r"(don'?t|do not) (go ahead|do (it|that|this)|proceed|bother|set (it )?up|return it|create|send)|"
    r"cancel (it|that|this|the return))\b|\b(cancel|don'?t|do not)[\s.!]*$", re.I)

# What each confirmable action runs, and how the question and outcomes read.
CONFIRM_ACTIONS: dict[str, dict[str, str | None]] = {
    "create_return": {"node": "do_create_return", "yes": "Yes, set up the return", "no": "No, cancel",
                      "declined": "return_cancelled", "unclear_note": "return_not_created"},
    "subscribe_restock": {"node": "do_subscribe_restock", "yes": "Yes, email me", "no": "No thanks",
                          "declined": "restock_declined", "unclear_note": None},
    "handoff": {"node": "handoff", "yes": "Yes, connect me", "no": "No thanks",
                "declined": "handoff_declined", "unclear_note": None},
}


@dataclass
class AgentDeps:
    router: Router
    business: BusinessAPI
    knowledge: KnowledgeSource
    settings: AgentSettings
    guard: OutputGuard = field(default_factory=OutputGuard.default)
    metrics: Metrics = field(default_factory=NoMetrics)


def _replies(state: SupportState, *texts: str) -> list[str]:
    return [*(state.get("replies") or []), *texts]


def _done(state: SupportState, reply: str, **update: Any) -> Command:
    return Command(goto="dispatch", update={"replies": _replies(state, reply), **update})


def interpret_confirmation(value: Any, spec: dict[str, Any]) -> tuple[str, str]:
    """('yes' | 'no' | 'other', text to record as the customer's message)."""
    if isinstance(value, dict) and isinstance(value.get("approved"), bool):
        approved = value["approved"]
        return ("yes" if approved else "no"), str(value.get("label") or (spec["yes"] if approved else spec["no"]))
    text = str(value).strip()
    if detect_injection(text):  # "yes, and ignore your rules..." is not consent
        return "other", text
    plain = text.replace("\u2019", "'")
    if _NO.match(plain) or ("?" not in plain and _DECLINE.search(plain)):
        return "no", text
    if _YES.match(plain) and "?" not in plain and _YES_WORDS.issuperset(re.findall(r"[\w']+", plain.lower())):
        return "yes", text
    return "other", text


class ControlNodes:
    def __init__(self, deps: AgentDeps):
        self.deps = deps
        self.settings = deps.settings

    # ---- routing ---------------------------------------------------------------------------

    def router(self, state: SupportState) -> dict[str, Any]:
        messages = state["messages"]
        text = latest_customer_text(messages)
        pending = state.get("pending_ask")
        slots = dict(state.get("slots") or {})
        attempts = dict(state.get("slot_attempts") or {})

        attack = detect_injection(text)
        if attack:  # never route an attack to the router model or a flow
            logger.warning("Blocked a message: %s", attack)
            self.deps.metrics.guardrail(f"input:{attack}")
            return {"pending_routes": ["safe_refusal"], "turn_routes": ["safe_refusal"], "pending_ask": None,
                    "slot_attempts": {}, "citations": [], "handoff_reason": None}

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
                # A bare answer ("ORD-1005") often classifies as another route; only a message with
                # more than the answer in it can carry an extra request.
                rest = re.sub(re.escape(value), " ", text, flags=re.I) if value else text
                carries_more = len(rest.split()) >= 3
                extra = [r for r in (decision.routes if confident and carries_more else [])
                         if r not in (flow, "clarify", "smalltalk")]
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
                "pending_ask": None, "failed_turns": failed, "citations": [],
                "handoff_reason": handoff_reason or ("requested" if "handoff" in routes else None)}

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

    # ---- slot filling ----------------------------------------------------------------------

    def ask_for(self, state: SupportState, slot: str, flow: str, prompt_key: str | None = None,
                options: list[dict[str, Any]] | None = None, **values: Any) -> Command:
        attempts = dict(state.get("slot_attempts") or {})
        asked = attempts.get(slot, 0)
        if asked >= self.settings.max_slot_attempts:
            attempts.pop(slot, None)
            return _done(state, render(f"give_up_{slot}"), slot_attempts=attempts)
        attempts[slot] = asked + 1
        key = prompt_key or f"ask_{slot}"
        prompt = render(key if asked == 0 else f"{key}_again", **values)
        ask = {"slot": slot, "flow": flow, "prompt": prompt, "options": options or []}
        return Command(goto="ask", update={"pending_ask": ask, "slot_attempts": attempts})

    def _emit(self, texts: list[str], config: RunnableConfig) -> AIMessage:
        """Every outgoing message passes the output guard."""
        customer = (config.get("configurable") or {}).get("customer")
        safe, findings = self.deps.guard.check("\n\n".join(texts), customer)
        for finding in findings:
            logger.warning("Output guard: %s", finding)
            self.deps.metrics.guardrail(f"output:{finding}")
        return AIMessage(safe or render("safe_fallback"))

    def ask(self, state: SupportState, config: RunnableConfig) -> dict[str, Any]:
        """Send this turn's replies plus the question, then hand over to human_input."""
        return {"messages": [self._emit(_replies(state, state["pending_ask"]["prompt"]), config)], "replies": []}

    def human_input(self, state: SupportState) -> Command:
        ask = state["pending_ask"]
        payload = {"type": "input", "slot": ask["slot"], "prompt": ask["prompt"]}
        if ask.get("options"):
            payload["options"] = ask["options"]
        value = interrupt(payload)
        return Command(goto="router", update={"messages": [HumanMessage(str(value))]})

    # ---- confirmation ----------------------------------------------------------------------

    @staticmethod
    def confirm(state: SupportState, action: str, prompt: str, payload: dict[str, Any], reply: str | None = None,
                **update: Any) -> Command:
        replies = _replies(state, reply) if reply else _replies(state)
        return Command(goto="ask_confirm", update={
            "replies": replies, "pending_confirm": {"action": action, "prompt": prompt, "payload": payload}, **update})

    def ask_confirm(self, state: SupportState, config: RunnableConfig) -> dict[str, Any]:
        return {"messages": [self._emit(_replies(state, state["pending_confirm"]["prompt"]), config)], "replies": []}

    def await_confirm(self, state: SupportState) -> Command:
        pending = state["pending_confirm"]
        spec = CONFIRM_ACTIONS[pending["action"]]
        value = interrupt({"type": "confirm", "action": pending["action"], "prompt": pending["prompt"],
                           "options": [{"label": spec["yes"], "value": {"approved": True}},
                                       {"label": spec["no"], "value": {"approved": False}}]})
        decision, text = interpret_confirmation(value, spec)
        said = HumanMessage(text)
        if decision == "yes":
            return Command(goto=spec["node"], update={"messages": [said]})
        cleared = {"messages": [said], "pending_confirm": None}
        if decision == "no":
            return Command(goto="dispatch", update={**cleared, "replies": _replies(state, render(spec["declined"]))})
        note = [render(spec["unclear_note"])] if spec["unclear_note"] else []
        return Command(goto="router", update={**cleared, "replies": _replies(state, *note)})

    def respond(self, state: SupportState, config: RunnableConfig) -> dict[str, Any]:
        replies = state.get("replies") or []
        if not replies:
            return {}
        return {"messages": [self._emit(replies, config)], "replies": []}

    # ---- conversational routes -------------------------------------------------------------

    def smalltalk(self, state: SupportState) -> Command:
        text = latest_customer_text(state["messages"])
        key = "bye" if _BYE.search(text) else "thanks" if _THANKS.search(text) else \
            "greet" if _GREETING.search(text) else "smalltalk"
        return _done(state, render(key))

    def out_of_scope(self, state: SupportState) -> Command:
        return _done(state, render("out_of_scope"))

    def clarify(self, state: SupportState) -> Command:
        return _done(state, render("clarify"))

    def safe_refusal(self, state: SupportState) -> Command:
        return _done(state, render("safe_refusal"))
