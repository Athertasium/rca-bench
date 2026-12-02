"""The investigation loop: a hand-written tool-calling loop around one LLM conversation.

    first message: the span tree of the trace (get_trace, run before the first step)
    each step:     one model call -> run its tool calls -> feed results back
    ends when:     a valid report is submitted        -> "reported"
                   the report fails validation N times -> "invalid_report"
                   the step/token/cost budget runs out -> "budget_exhausted"
                   the LLM fails after its retries     -> "llm_error"
                   anything unexpected                 -> "internal_error"

Budget guard: before the last `final_steps` steps, or once `final_fraction` of the
token (or cost) budget is spent, the model is told to report and every tool but the
report is refused. Hard limits: tokens are checked before each call against what has
been spent plus the projected size of the next call (input grows with the history, so
the last call is the biggest); cost is checked after each call. A cost budget needs a
priced model (unpriced calls would count as $0). A rejected report
comes back as a tool error listing every problem, so the model can repair it.
Tools run sequentially, off the event loop (they block on HTTP and git).
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import traceback
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

from opentelemetry.trace import SpanKind

from rca_agent import telemetry
from rca_agent.context import TraceContext
from rca_agent.prompts import (
    CALL_CUT_OFF,
    FINAL_ONLY,
    FIRST_MESSAGE,
    NUDGE_FINAL,
    NUDGE_NO_TOOL,
    REPORT_CUT_OFF,
    REPORT_INVALID,
    SYSTEM_PROMPT,
)
from rca_agent.report import (
    REPORT_TOOL_NAME,
    RcaReport,
    ReportError,
    parse_report,
    report_tool_schema,
)
from rca_agent.tools import ToolBox
from rca_llm import (
    Completion,
    CompletionRequest,
    CostSummary,
    LLMClient,
    LLMError,
    Message,
    TextBlock,
    ToolResultBlock,
    ToolSpec,
    ToolUseBlock,
    summarize,
)

Status = Literal["reported", "invalid_report", "budget_exhausted", "llm_error", "internal_error"]
CHARS_PER_TOKEN = 3  # conservative, for projecting the next call's input
if TYPE_CHECKING:
    from opentelemetry.trace import TracerProvider

log = logging.getLogger(__name__)
REPORT_SPEC_DESCRIPTION = (
    "Submit the root-cause analysis (once, when done). Rejected reports come back with "
    "the problems to fix."
)


@dataclass(frozen=True)
class Budget:
    max_steps: int = 20  # model calls
    max_tokens: int = 400_000  # input + output, summed over all calls
    max_cost_usd: float | None = None
    max_report_attempts: int = 3
    max_output_tokens: int = 4096  # per call
    final_steps: int = 2  # the last N steps only accept the report
    final_fraction: float = 0.85  # ... as do steps after this share of tokens/cost

    def __post_init__(self) -> None:
        if self.max_steps < 1 or self.max_tokens < 1 or self.max_output_tokens < 1:
            raise ValueError("max_steps, max_tokens and max_output_tokens must be positive")
        if self.max_report_attempts < 1:
            raise ValueError("max_report_attempts must be positive")
        if self.max_cost_usd is not None and self.max_cost_usd <= 0:
            raise ValueError("max_cost_usd must be positive")
        if not 0 <= self.final_steps < self.max_steps:
            raise ValueError("final_steps must be in [0, max_steps)")
        if not 0 < self.final_fraction <= 1:
            raise ValueError("final_fraction must be in (0, 1]")


@dataclass(frozen=True)
class ToolCallRecord:
    step: int  # 0 = the overview fetched before the first model call
    name: str
    arguments: Mapping[str, Any]
    is_error: bool
    result_chars: int
    duration_s: float


@dataclass(frozen=True)
class Investigation:
    trace_id: str
    model: str
    status: Status
    report: RcaReport | None
    steps: int
    report_attempts: int
    tool_calls: tuple[ToolCallRecord, ...]
    cost: CostSummary
    duration_s: float
    problems: tuple[str, ...] = ()  # of the last rejected report
    error: str | None = None
    models: Mapping[str, int] = field(default_factory=dict)  # calls per answering model
    agent_trace_id: str | None = None  # the agent's own trace (self-instrumentation)

    def to_dict(self) -> dict[str, Any]:
        cost = asdict(self.cost)
        return {
            "trace_id": self.trace_id,
            "model": self.model,
            "models": dict(self.models),
            "status": self.status,
            "report": None if self.report is None else self.report.model_dump(mode="json"),
            "steps": self.steps,
            "report_attempts": self.report_attempts,
            "tool_calls": [asdict(c) for c in self.tool_calls],
            "cost": cost,
            "duration_s": round(self.duration_s, 3),
            "problems": list(self.problems),
            "error": self.error,
            "agent_trace_id": self.agent_trace_id,
        }


def _assistant_turn(completion: Completion) -> Message:
    """The model's turn for the history; an empty turn (possible on end_turn) can't be
    sent back as is."""
    if not completion.content:
        return Message.assistant("(no output)")
    return completion.as_message()


def _tokens(usage: Any) -> int:
    return int(usage.total_input_tokens + usage.output_tokens)


@dataclass
class _State:
    """Mutable bookkeeping of one run (never exposed)."""

    messages: list[Message]
    completions: list[Completion] = field(default_factory=list)
    records: list[ToolCallRecord] = field(default_factory=list)
    attempts: int = 0
    problems: tuple[str, ...] = ()
    final: bool = False
    pending_chars: int = 0  # size of what the next call adds to the history


class Investigator:
    def __init__(
        self,
        client: LLMClient,
        model: str,
        toolbox: ToolBox,
        context: TraceContext,
        budget: Budget | None = None,
        *,
        temperature: float | None = None,
        clock: Callable[[], float] = time.perf_counter,
        tracer_provider: TracerProvider | None = None,
    ) -> None:
        if REPORT_TOOL_NAME in toolbox.names:
            raise ValueError(f"{REPORT_TOOL_NAME} is reserved for the report")
        if budget is not None and budget.max_cost_usd is not None and not client.has_price(model):
            raise ValueError(f"a cost budget needs a priced model; no price for {model!r}")
        self.client = client
        self.model = model
        self.toolbox = toolbox
        self.context = context
        self.budget = budget or Budget()
        self.temperature = temperature
        self._clock = clock
        self._tracer = telemetry.get_tracer(tracer_provider)
        self._state = _State(messages=[])
        report_spec = ToolSpec(REPORT_TOOL_NAME, REPORT_SPEC_DESCRIPTION, report_tool_schema())
        self.tools: tuple[ToolSpec, ...] = (*toolbox.specs(), report_spec)

    # --- steps --------------------------------------------------------------------------

    async def _execute(
        self, step: int, name: str, args: Any, call_id: str = ""
    ) -> tuple[str, bool]:
        started = self._clock()
        attributes = telemetry.tool_attributes(step, name, call_id)
        with self._tracer.start_as_current_span(
            f"execute_tool {name}", attributes=attributes
        ) as span:
            result = await asyncio.to_thread(self.toolbox.execute, name, args)
            telemetry.record_tool_result(span, result.content, result.is_error)
        recorded = dict(args) if isinstance(args, Mapping) else {"_invalid": repr(args)[:200]}
        self._state.records.append(
            ToolCallRecord(step, name, recorded, result.is_error, len(result.content),
                           round(self._clock() - started, 3))
        )  # fmt: skip
        return result.content, result.is_error

    async def _first_message(self) -> Message:
        overview, is_error = await self._execute(0, "get_trace", {})
        if is_error:
            raise RuntimeError(f"cannot read the trace: {overview}")
        revision = self.context.revision or "unknown (HEAD of the clone)"
        text = FIRST_MESSAGE.format(
            trace_id=self.context.trace_id, revision=revision, overview=overview
        )
        return Message.user(text)

    def _submit(self, call: ToolUseBlock, cut_off: bool) -> tuple[RcaReport | None, str]:
        """(report, "") if valid, else (None, the error to send back). A report in a
        cut-off turn is used when it is complete and valid; otherwise the model is asked
        for a shorter one (not counted as an attempt)."""
        data = dict(call.input) if isinstance(call.input, Mapping) else call.input
        if isinstance(data, dict):
            data.setdefault("trace_id", self.context.trace_id)
        try:
            report = parse_report(data, trace_id=self.context.trace_id, spans=self.context.spans)
        except ReportError as err:
            if cut_off:
                return None, REPORT_CUT_OFF
            self._state.attempts += 1
            self._state.problems = tuple(err.problems)
            return None, REPORT_INVALID.format(problems="\n".join(err.problems))
        self._state.attempts += 1
        return report, ""

    async def _tool_results(
        self, step: int, completion: Completion
    ) -> tuple[RcaReport | None, list[ToolResultBlock]]:
        results: list[ToolResultBlock] = []
        cut_off = completion.stop_reason == "max_tokens"
        for call in completion.tool_calls:
            if call.name == REPORT_TOOL_NAME:
                attributes = telemetry.tool_attributes(step, call.name, call.id)
                with self._tracer.start_as_current_span(
                    f"execute_tool {call.name}", attributes=attributes
                ) as span:
                    report, error = self._submit(call, cut_off)
                    telemetry.set_attribute(span, "rca.report.valid", report is not None)
                    if report is None:
                        telemetry.record_tool_result(span, error, is_error=True)
                if report is not None:
                    return report, results
                results.append(ToolResultBlock(call.id, error, is_error=True))
            elif self._state.final:
                results.append(ToolResultBlock(call.id, FINAL_ONLY, is_error=True))
            elif cut_off:  # arguments may be truncated
                results.append(ToolResultBlock(call.id, CALL_CUT_OFF, is_error=True))
            else:
                content, is_error = await self._execute(step, call.name, call.input, call.id)
                results.append(ToolResultBlock(call.id, content, is_error=is_error))
        return None, results

    def _spent(self) -> tuple[int, float]:
        cost = summarize(self._state.completions)
        return _tokens(cost.usage), cost.cost_usd

    def _projected_next(self) -> int:
        """Tokens the next call will take: the last call's input and output (now history)
        plus what was added since (tool results, nudges)."""
        if not self._state.completions:
            return 0
        last = self._state.completions[-1].usage
        return _tokens(last) + self._state.pending_chars // CHARS_PER_TOKEN

    def _over(self, fraction: float) -> bool:
        tokens, cost = self._spent()
        budget = self.budget
        if tokens + self._projected_next() >= budget.max_tokens * fraction:
            return True
        return budget.max_cost_usd is not None and cost >= budget.max_cost_usd * fraction

    # --- run ----------------------------------------------------------------------------

    async def run(self) -> Investigation:
        """Investigate, inside the agent's own root span (see `telemetry`)."""
        with self._tracer.start_as_current_span(
            telemetry.AGENT_SPAN,
            attributes=telemetry.agent_attributes(self.context, self.model),
            links=telemetry.investigated_link(self.context),
        ) as span:
            result = await self._run()
            span_context = span.get_span_context()
            if span_context.is_valid:
                result = replace(result, agent_trace_id=f"{span_context.trace_id:032x}")
            telemetry.record_outcome(span, result)
            return result

    async def _run(self) -> Investigation:
        started = self._clock()
        self._state = _State(messages=[])
        try:
            self._state.messages.append(await self._first_message())
            return await self._loop(started)
        except LLMError as err:
            return self._finish(started, "llm_error", None, error=f"{type(err).__name__}: {err}")
        except RuntimeError:
            if not self._state.completions:  # the trace could not be read: a setup error
                raise
            return self._internal_error(started)
        except Exception:  # keep what was spent: the benchmark needs the cost
            return self._internal_error(started)

    def _internal_error(self, started: float) -> Investigation:
        log.exception("investigation of %s crashed", self.context.trace_id)
        error = traceback.format_exc(limit=3).strip().splitlines()[-1]
        return self._finish(started, "internal_error", None, error=error)

    async def _loop(self, started: float) -> Investigation:
        state, budget = self._state, self.budget
        step = 0
        while step < budget.max_steps:
            step += 1
            completion = await self._complete(step)
            state.completions.append(completion)
            state.messages.append(_assistant_turn(completion))
            report, results = await self._tool_results(step, completion)
            if report is not None:
                return self._finish(started, "reported", report)
            if state.attempts >= budget.max_report_attempts:
                return self._finish(started, "invalid_report", None)
            entering_final = not state.final and (
                budget.max_steps - step <= budget.final_steps or self._over(budget.final_fraction)
            )
            state.final = state.final or entering_final
            message = self._next_user_message(results, entering_final, state.final)
            state.messages.append(message)
            state.pending_chars = sum(
                len(b.content) if isinstance(b, ToolResultBlock) else len(getattr(b, "text", ""))
                for b in message.content
            )
            if self._over(1.0):  # spent + the projected next call
                return self._finish(started, "budget_exhausted", None, error="token/cost budget")
        return self._finish(started, "budget_exhausted", None, error="step budget")

    async def _complete(self, step: int) -> Completion:
        attributes = telemetry.chat_attributes(self.model, step, self.budget.max_output_tokens)
        with self._tracer.start_as_current_span(
            f"chat {self.model}", kind=SpanKind.CLIENT, attributes=attributes
        ) as span:
            completion = await self.client.complete(self._request())
            telemetry.record_completion(span, completion)
            return completion

    def _request(self) -> CompletionRequest:
        return CompletionRequest(
            model=self.model,
            messages=tuple(self._state.messages),
            system=SYSTEM_PROMPT,
            tools=self.tools,
            max_tokens=self.budget.max_output_tokens,
            temperature=self.temperature,
        )

    @staticmethod
    def _next_user_message(
        results: list[ToolResultBlock], entering_final: bool, final: bool
    ) -> Message:
        blocks: list[ToolResultBlock | TextBlock] = list(results)
        if entering_final or (final and not results):
            blocks.append(TextBlock(NUDGE_FINAL))
        elif not results:
            blocks.append(TextBlock(NUDGE_NO_TOOL))
        return Message(role="user", content=tuple(blocks))

    def _finish(
        self, started: float, status: Status, report: RcaReport | None, error: str | None = None
    ) -> Investigation:
        state = self._state
        return Investigation(
            trace_id=self.context.trace_id,
            model=self.model,
            models=Counter(c.model for c in state.completions),
            status=status,
            report=report,
            steps=len(state.completions),
            report_attempts=state.attempts,
            tool_calls=tuple(state.records),
            cost=summarize(state.completions),
            duration_s=self._clock() - started,
            problems=() if report is not None else state.problems,
            error=error,
        )


def dumps(investigation: Investigation) -> str:
    return json.dumps(investigation.to_dict(), indent=2, ensure_ascii=False, default=str)
