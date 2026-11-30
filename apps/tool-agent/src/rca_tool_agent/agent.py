"""The LangGraph agent: ``agent`` node (model turn) <-> ``tools`` node, until an answer.

Span tree of one question::

    invoke_agent tool-agent
    ├─ tool_agent.agent_step ── chat mock-model            (one span per attempt)
    ├─ tool_agent.run_tools ─── execute_tool lookup_order ── SELECT tool_agent.orders
    ├─ tool_agent.agent_step ── chat mock-model
    └─ ...
"""

from __future__ import annotations

import logging
import operator
from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from opentelemetry import trace

from rca_tool_agent.config import Settings
from rca_tool_agent.llm import ChatClient
from rca_tool_agent.telemetry import code_attributes, traced, tracer
from rca_tool_agent.tools import Toolbox

log = logging.getLogger(__name__)

AGENT_NAME = "tool-agent"
SYSTEM_PROMPT = (
    "You are the order desk assistant of Lumen Robotics. Use the tools to look up orders, "
    "customers, exchange rates and the shipping, returns and warranty policies. Never guess "
    "a number: compute it with the calculator. If a tool fails, say so instead of guessing. "
    "Answer in one or two sentences."
)


class StepLimitError(RuntimeError):
    """The model still wanted tools after ``max_steps`` turns."""


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    steps: int  # model turns so far
    tool_calls: Annotated[list[str], operator.add]
    tool_errors: Annotated[int, operator.add]
    input_tokens: Annotated[int, operator.add]
    output_tokens: Annotated[int, operator.add]


@dataclass(frozen=True)
class AgentResult:
    answer: str
    steps: int
    tool_calls: tuple[str, ...]
    tool_errors: int
    input_tokens: int
    output_tokens: int


def _wants_tools(message: AnyMessage) -> bool:
    return isinstance(message, AIMessage) and bool(message.tool_calls or message.invalid_tool_calls)


class Agent:
    def __init__(self, settings: Settings, chat: ChatClient, toolbox: Toolbox) -> None:
        self.settings = settings
        self.chat = chat
        self.toolbox = toolbox
        graph = StateGraph(AgentState)
        graph.add_node("agent", self._agent_step)
        graph.add_node("tools", self._run_tools)
        graph.add_edge(START, "agent")
        graph.add_conditional_edges("agent", self._route, ["tools", END])
        graph.add_edge("tools", "agent")
        self._graph = graph.compile()

    def run(self, question: str) -> AgentResult:
        question = question.strip()
        if not question:
            raise ValueError("question must not be empty")
        attributes = {
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": AGENT_NAME,
            "gen_ai.provider.name": self.settings.llm_provider,
            "gen_ai.request.model": self.settings.chat_model,
            "tool_agent.max_steps": self.settings.max_steps,
            **code_attributes(self.run),
        }
        with tracer.start_as_current_span(
            f"invoke_agent {AGENT_NAME}", attributes=attributes
        ) as span:
            if self.settings.capture_content:
                span.set_attribute("tool_agent.question", question[:500])
            initial: AgentState = {
                "messages": [HumanMessage(question)],
                "steps": 0,
                "tool_calls": [],
                "tool_errors": 0,
                "input_tokens": 0,
                "output_tokens": 0,
            }
            state: dict[str, Any] = dict(initial)
            try:
                # stream the state after every node, so a failed run still reports how far
                # it got (steps, tool calls) — the evidence for e.g. a runaway tool loop
                for snapshot in self._graph.stream(
                    initial,
                    config={"recursion_limit": 2 * self.settings.max_steps + 2},
                    stream_mode="values",
                ):
                    state = snapshot
            finally:
                result = _result(state)
                span.set_attribute("tool_agent.steps", result.steps)
                span.set_attribute("tool_agent.tool_calls", list(result.tool_calls))
                span.set_attribute("tool_agent.tool_errors", result.tool_errors)
                # run totals under the app's namespace: gen_ai.usage.* stays on the chat
                # spans only, so summing gen_ai.usage over a trace does not double count
                span.set_attribute("tool_agent.usage.input_tokens", result.input_tokens)
                span.set_attribute("tool_agent.usage.output_tokens", result.output_tokens)
            if result.tool_errors:
                # Not a span error: the agent still answers (possibly wrongly).
                log.warning("answered after %d failed tool call(s)", result.tool_errors)
            if not result.answer.strip():
                log.warning("the model returned an empty answer")
            return result

    @traced("tool_agent.agent_step")
    def _agent_step(self, state: AgentState) -> dict[str, Any]:
        steps = state["steps"] + 1
        span = trace.get_current_span()
        span.set_attribute("tool_agent.step", steps)
        reply = self.chat.invoke([SystemMessage(SYSTEM_PROMPT), *state["messages"]])
        if _wants_tools(reply) and steps >= self.settings.max_steps:
            raise StepLimitError(
                f"model still requested tools after {steps} steps (TOOL_AGENT_MAX_STEPS)"
            )
        usage = reply.usage_metadata
        return {
            "messages": [reply],
            "steps": steps,
            "input_tokens": usage["input_tokens"] if usage else 0,
            "output_tokens": usage["output_tokens"] if usage else 0,
        }

    @traced("tool_agent.run_tools")
    def _run_tools(self, state: AgentState) -> dict[str, Any]:
        last = state["messages"][-1]
        if not isinstance(last, AIMessage):  # pragma: no cover - routing guarantees it
            raise TypeError("run_tools expects the model's tool calls as the last message")
        results = [self.toolbox.execute(c) for c in last.tool_calls]
        results += [self.toolbox.reject(c) for c in last.invalid_tool_calls]
        errors = sum(1 for r in results if r.status == "error")
        span = trace.get_current_span()
        span.set_attribute("tool_agent.tool_count", len(results))
        span.set_attribute("tool_agent.tool_errors", errors)
        names = [c["name"] for c in last.tool_calls]
        names += [c.get("name") or "unknown" for c in last.invalid_tool_calls]
        return {"messages": results, "tool_calls": names, "tool_errors": errors}

    @staticmethod
    def _route(state: AgentState) -> Literal["tools", "__end__"]:
        return "tools" if _wants_tools(state["messages"][-1]) else "__end__"


def _result(state: dict[str, Any]) -> AgentResult:
    last = state["messages"][-1]
    answer = last.content if isinstance(last.content, str) else str(last.content)
    return AgentResult(
        answer=answer,
        steps=state["steps"],
        tool_calls=tuple(state["tool_calls"]),
        tool_errors=state["tool_errors"],
        input_tokens=state["input_tokens"],
        output_tokens=state["output_tokens"],
    )
