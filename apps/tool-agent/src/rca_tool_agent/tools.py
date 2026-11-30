"""The agent's tools and their execution, one ``execute_tool <name>`` span per call.

A failing tool does not fail the run: its error goes back to the model as the
tool result (``Tool error: <Type>: <message>``), like LangGraph's ToolNode with
``handle_tool_errors``. The span is still marked as an error.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Any

from langchain_core.messages import InvalidToolCall, ToolCall, ToolMessage
from langchain_core.tools import StructuredTool
from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode
from pydantic import BaseModel, Field

from rca_tool_agent import calculator, kb
from rca_tool_agent.config import Settings
from rca_tool_agent.db import LazyStore
from rca_tool_agent.http_api import get_json
from rca_tool_agent.telemetry import code_attributes, tracer

log = logging.getLogger(__name__)

TOOL_ERROR_PREFIX = "Tool error:"
MAX_CAPTURE_CHARS = 4000


class LookupOrderArgs(BaseModel):
    order_id: str = Field(description="Order id, for example A-1001", min_length=1, max_length=32)


class LookupCustomerArgs(BaseModel):
    customer_id: str = Field(
        description="Customer id, for example C-100", min_length=1, max_length=32
    )


class ExchangeRateArgs(BaseModel):
    currency: str = Field(
        description="ISO 4217 code to convert EUR into, e.g. USD", min_length=3, max_length=3
    )


class CalculatorArgs(BaseModel):
    expression: str = Field(description="Arithmetic expression, e.g. 1299.00 * 1.08")


class SearchDocsArgs(BaseModel):
    query: str = Field(description="What to look for in the shipping/returns/warranty policies")


def _capped(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return text if len(text) <= MAX_CAPTURE_CHARS else text[:MAX_CAPTURE_CHARS] + "…"


class Toolbox:
    def __init__(self, settings: Settings, store: LazyStore) -> None:
        self.settings = settings
        self._store = store
        self._sections: list[kb.Section] | None = None
        self.tools: dict[str, StructuredTool] = {
            t.name: t
            for t in (
                _tool(self.lookup_order, LookupOrderArgs),
                _tool(self.lookup_customer, LookupCustomerArgs),
                _tool(self.get_exchange_rate, ExchangeRateArgs),
                _tool(self.calculator, CalculatorArgs),
                _tool(self.search_docs, SearchDocsArgs),
            )
        }

    # --- the tools (docstrings are the descriptions the model sees) -------------------

    def lookup_order(self, order_id: str) -> dict[str, Any]:
        """Look up an order by id: product, total in EUR, status, dates and customer id."""
        return self._store.store().get_order(order_id.strip().upper())

    def lookup_customer(self, customer_id: str) -> dict[str, Any]:
        """Look up a customer by id: name, email and country."""
        return self._store.store().get_customer(customer_id.strip().upper())

    def get_exchange_rate(self, currency: str) -> dict[str, Any]:
        """Today's exchange rate from EUR to the given currency."""
        code = currency.strip().upper()
        data = get_json(self.settings.fx_url, self.settings.http_timeout_s)
        rates = data.get("rates") if isinstance(data, dict) else None
        if not isinstance(rates, dict):
            raise ValueError("exchange-rate API response has no 'rates' object")
        rate = rates.get(code)
        if not isinstance(rate, int | float) or isinstance(rate, bool):
            raise LookupError(f"no exchange rate for {code!r}")
        return {
            "base": data.get("base", "EUR"),
            "currency": code,
            "rate": rate,
            "date": data.get("date"),
        }

    def calculator(self, expression: str) -> dict[str, Any]:
        """Evaluate an arithmetic expression (+ - * / // % ** and parentheses)."""
        return {"expression": expression, "result": calculator.evaluate(expression)}

    def search_docs(self, query: str) -> dict[str, Any]:
        """Search the shipping, returns and warranty policies; returns matching sections."""
        if self._sections is None:
            self._sections = kb.load_sections(self.settings.kb_dir)
        hits = kb.search(self._sections, query, self.settings.kb_top_k)
        span = trace.get_current_span()
        span.set_attribute("tool_agent.kb.sections", len(self._sections))
        span.set_attribute("tool_agent.kb.hits", len(hits))
        if not hits:
            # Deliberately not an error: the model gets an empty result (silent failure).
            log.warning("search_docs found nothing for %r", query[:200])
        return {
            "results": [
                {"id": h.section.section_id, "title": h.section.title, "text": h.section.text}
                for h in hits
            ]
        }

    # --- execution --------------------------------------------------------------------

    def execute(self, call: ToolCall) -> ToolMessage:
        name, call_id = call["name"], call.get("id") or ""
        tool = self.tools.get(name)
        target: Callable[..., Any] = tool.func if tool and tool.func else self.execute
        with self._span(name, call_id, target) as span:
            if self.settings.capture_content:
                span.set_attribute("gen_ai.tool.call.arguments", _capped(call["args"]))
            try:
                if tool is None:
                    raise LookupError(f"no tool named {name!r}")
                result = tool.invoke(call["args"])
            except Exception as err:
                return self._failed(span, err, name, call_id)
            content = json.dumps(result, ensure_ascii=False)
            if self.settings.capture_content:
                span.set_attribute("gen_ai.tool.call.result", _capped(content))
            return ToolMessage(content=content, tool_call_id=call_id, name=name)

    def reject(self, call: InvalidToolCall) -> ToolMessage:
        """A tool call whose arguments could not be parsed (not valid JSON)."""
        name, call_id = call.get("name") or "unknown", call.get("id") or ""
        tool = self.tools.get(name)
        target: Callable[..., Any] = tool.func if tool and tool.func else self.reject
        with self._span(name, call_id, target) as span:
            if self.settings.capture_content and call.get("args"):
                span.set_attribute("gen_ai.tool.call.arguments", _capped(call.get("args") or ""))
            err = ValueError(f"arguments are not valid JSON: {(call.get('args') or '')[:200]!r}")
            return self._failed(span, err, name, call_id, error_type="invalid_tool_arguments")

    def _span(self, name: str, call_id: str, target: Callable[..., Any]) -> Any:
        return tracer.start_as_current_span(
            f"execute_tool {name}",
            attributes={
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": name,
                "gen_ai.tool.call.id": call_id,
                "gen_ai.tool.type": "function",
                **code_attributes(target),
            },
            record_exception=False,
            set_status_on_exception=False,
        )

    def _failed(
        self, span: Span, err: Exception, name: str, call_id: str, error_type: str | None = None
    ) -> ToolMessage:
        """Record the failure on the span and turn it into an error result for the model."""
        span.set_attribute("error.type", error_type or type(err).__qualname__)
        span.record_exception(err, escaped=False)  # handled: the model gets the error
        span.set_status(Status(StatusCode.ERROR, f"{type(err).__name__}: {err}"[:500]))
        log.warning("tool %s failed: %s: %s", name, type(err).__name__, str(err)[:300])
        content = f"{TOOL_ERROR_PREFIX} {type(err).__name__}: {err}"[:1000]
        if self.settings.capture_content:
            span.set_attribute("gen_ai.tool.call.result", content)
        return ToolMessage(content=content, tool_call_id=call_id, name=name, status="error")


def _tool(fn: Callable[..., Any], schema: type[BaseModel]) -> StructuredTool:
    return StructuredTool.from_function(
        fn, name=fn.__name__, description=fn.__doc__ or fn.__name__, args_schema=schema
    )
