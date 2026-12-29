"""
Graph wiring only; behaviour lives in nodes.py (control) and flows.py (business flows).

    START -> router -> dispatch -> <route node> -> dispatch -> ... -> respond -> END
        a missing detail:   <route> -> ask -> human_input (interrupt) -> router
        a change:           <route> -> ask_confirm -> await_confirm (interrupt) -> do_<action> -> dispatch
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from agent.graph.flows import SupportNodes
from agent.graph.nodes import CONFIRM_ACTIONS, AgentDeps
from agent.graph.routing import ROUTES
from agent.graph.state import SupportState

ACTION_NODES = ("do_create_return", "do_subscribe_restock")


def build_graph(deps: AgentDeps, checkpointer=None, store=None):
    nodes = SupportNodes(deps)
    graph = StateGraph(SupportState)
    graph.add_node("router", nodes.router)
    graph.add_node("dispatch", nodes.dispatch, destinations=(*ROUTES, "safe_refusal", "respond"))
    graph.add_node("safe_refusal", nodes.safe_refusal, destinations=("dispatch",))
    for route in ROUTES:
        graph.add_node(route, getattr(nodes, route), destinations=("dispatch", "ask", "ask_confirm"))
    for action in ACTION_NODES:
        graph.add_node(action, getattr(nodes, action), destinations=("dispatch",))
    graph.add_node("ask", nodes.ask)
    graph.add_node("human_input", nodes.human_input, destinations=("router",))
    graph.add_node("ask_confirm", nodes.ask_confirm)
    graph.add_node("await_confirm", nodes.await_confirm,
                   destinations=tuple(dict.fromkeys([*(a["node"] for a in CONFIRM_ACTIONS.values()), "dispatch", "router"])))
    graph.add_node("respond", nodes.respond)

    graph.add_edge(START, "router")
    graph.add_edge("router", "dispatch")
    graph.add_edge("ask", "human_input")
    graph.add_edge("ask_confirm", "await_confirm")
    graph.add_edge("respond", END)
    return graph.compile(checkpointer=checkpointer, store=store)
