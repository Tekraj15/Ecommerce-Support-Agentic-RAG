"""
Generator: produces the final answer from the augmented prompt, calling tools when needed.

The chat model comes from rag.models (any provider: OpenAI, DeepSeek, Anthropic, ...),
so the D2 model comparison can swap it without code changes.
"""
from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from rag.agents.tools.tool_registry import TOOL_REGISTRY, Tool
from rag.models import build_chat_model, generation_kwargs, get_settings

logger = logging.getLogger(__name__)

FALLBACK_RESPONSE = "Sorry, I'm having trouble answering right now. Please try again shortly."

_ROLE_TO_MESSAGE = {"system": SystemMessage, "user": HumanMessage, "assistant": AIMessage}


def _to_langchain(messages: list[dict[str, Any] | BaseMessage]) -> list[BaseMessage]:
    converted: list[BaseMessage] = []
    for m in messages:
        if isinstance(m, BaseMessage):
            converted.append(m)
        else:
            converted.append(_ROLE_TO_MESSAGE[m["role"]](content=m["content"]))
    return converted


class RAGGenerator:
    def __init__(
        self,
        llm: BaseChatModel | None = None,
        tools: dict[str, Tool] | None = None,
        max_tool_rounds: int = 2,
    ):
        self.llm = llm if llm is not None else build_chat_model(get_settings().generator, **generation_kwargs())
        self.tools = TOOL_REGISTRY if tools is None else tools
        self.max_tool_rounds = max_tool_rounds
        self._llm_with_tools = (
            self.llm.bind_tools([t.to_schema() for t in self.tools.values()]) if self.tools else self.llm
        )

    def _run_tool(self, name: str, args: dict[str, Any]) -> Any:
        tool = self.tools.get(name)
        if tool is None:
            return {"error": f"Unknown tool: {name}"}
        try:
            return tool.execute(args)
        except Exception as exc:  # a failing tool should not end the conversation
            logger.warning("Tool %s failed: %s", name, exc)
            return {"error": f"{type(exc).__name__}: {exc}"}

    def generate(self, messages: list[dict[str, Any] | BaseMessage], use_tools: bool = True) -> dict[str, Any]:
        history = _to_langchain(messages)
        model = self._llm_with_tools if use_tools else self.llm
        tool_results: list[dict[str, Any]] = []
        rounds = 0
        try:
            ai = model.invoke(history)
            while use_tools and ai.tool_calls and rounds < self.max_tool_rounds:
                history.append(ai)  # the assistant turn goes in once, before its tool results
                for call in ai.tool_calls:
                    args = call.get("args") or {}
                    output = self._run_tool(call["name"], args)
                    tool_results.append({"tool": call["name"], "input": args, "output": output})
                    history.append(ToolMessage(content=json.dumps(output, default=str), tool_call_id=call["id"]))
                rounds += 1
                ai = model.invoke(history)

            text = ai.text.strip()
            if ai.tool_calls and not text:
                logger.warning("Tool budget (%d rounds) exhausted without a final answer", self.max_tool_rounds)
                return {"response": FALLBACK_RESPONSE, "tool_calls": tool_results, "tool_rounds": rounds,
                        "error": "tool budget exhausted"}
            return {"response": text or FALLBACK_RESPONSE, "tool_calls": tool_results, "tool_rounds": rounds}
        except Exception as exc:
            logger.exception("Generation failed")
            return {"response": FALLBACK_RESPONSE, "tool_calls": tool_results, "tool_rounds": rounds,
                    "error": f"{type(exc).__name__}: {exc}"}
