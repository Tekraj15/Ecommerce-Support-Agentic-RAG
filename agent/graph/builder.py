"""
Graph wiring only; behaviour lives in nodes.py.

    START -> router -> dispatch -> <route node> -> dispatch -> ... -> respond -> END
                                         \\-> ask -> human_input (interrupt) -> router
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from agent.graph.nodes import AgentDeps, SupportNodes
from agent.graph.routing import ROUTES
from agent.graph.state import SupportState


def build_graph(deps: AgentDeps, checkpointer=None):
    nodes = SupportNodes(deps)
    graph = StateGraph(SupportState)
    graph.add_node("router", nodes.router)
    graph.add_node("dispatch", nodes.dispatch, destinations=(*ROUTES, "respond"))
    for route in ROUTES:
        graph.add_node(route, getattr(nodes, route), destinations=("dispatch", "ask"))
    graph.add_node("ask", nodes.ask)
    graph.add_node("human_input", nodes.human_input, destinations=("router",))
    graph.add_node("respond", nodes.respond)

    graph.add_edge(START, "router")
    graph.add_edge("router", "dispatch")
    graph.add_edge("ask", "human_input")
    graph.add_edge("respond", END)
    return graph.compile(checkpointer=checkpointer)
