"""What the loop needs to know about the investigated trace before it starts.

`spans` ({span_id: name}) is what reports are validated against; `revision` is the git
revision the trace's service ran (resource `vcs.ref.head.revision` / `git.commit.sha` of
the root span) - the repo tools are pinned to it, so source and blame match the code
that produced the trace.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from rca_agent.tools.traces import QueryClient, TraceTools

_HEX_ID = re.compile(r"[0-9a-f]{32}")
_REVISION = re.compile(r"[0-9a-f]{7,40}")


@dataclass(frozen=True)
class TraceContext:
    trace_id: str
    spans: Mapping[str, str] = field(default_factory=dict)  # span_id -> name
    revision: str | None = None
    service: str | None = None
    omitted_spans: int = 0  # spans the query API left out (cannot be cited)
    root_span_id: str | None = None


def load_trace_context(client: QueryClient, trace_id: str) -> TraceContext:
    """Raises ToolError when the trace cannot be read."""
    tid = trace_id.strip().lower()
    if not _HEX_ID.fullmatch(tid):
        raise ValueError(f"trace id must be 32 hex digits: {trace_id!r}")
    tree = client.get(f"/api/v1/traces/{tid}")
    trace = tree["trace"]
    spans = {s["span_id"]: s["name"] for s in tree["spans"]}
    deployment = TraceTools(client, tid).deployment(tid, trace.get("root_span_id"))
    revision = str(deployment.get("vcs.revision") or "").strip().lower() or None
    if revision is not None and not _REVISION.fullmatch(revision):
        revision = None  # not a SHA we can pin git to
    return TraceContext(
        trace_id=tid,
        spans=spans,
        revision=revision,
        service=trace.get("service_name"),
        omitted_spans=int(tree.get("omitted_spans") or 0),
        root_span_id=trace.get("root_span_id"),
    )
