"""Order a trace's spans as a tree: depth-first, children by start time.

The result is a flat pre-order list with a depth per span, not nested JSON, so a
deep (or malicious) parent chain cannot hit recursion limits while building or
serializing it. Robust to bad data:

- a span whose parent is missing (not ingested yet, or truncated away) or is
  itself becomes an extra root marked ``is_orphan``;
- spans caught in a parent cycle are never reachable from a root; each such
  group is entered at its earliest span, which is marked ``is_orphan``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


class TreeNode(Protocol):
    @property
    def span_id(self) -> str: ...
    @property
    def parent_span_id(self) -> str | None: ...
    @property
    def start_ns(self) -> int: ...
    @property
    def end_ns(self) -> int: ...


@dataclass(frozen=True)
class TreePosition:
    index: int  # into the input sequence
    depth: int
    child_count: int
    is_orphan: bool


def _sort_key(spans: Sequence[TreeNode], i: int) -> tuple[int, int, str]:
    # Equal start times are common with coarse clocks (Windows): the one that ended
    # first most likely ran first. span_id (random) only makes the order stable.
    return spans[i].start_ns, spans[i].end_ns, spans[i].span_id


def order_tree(spans: Sequence[TreeNode]) -> list[TreePosition]:
    by_id = {s.span_id: i for i, s in enumerate(spans)}
    children: dict[int, list[int]] = {}
    roots: list[tuple[int, bool]] = []  # (index, is_orphan)
    for i, s in enumerate(spans):
        parent = by_id.get(s.parent_span_id) if s.parent_span_id else None
        if s.parent_span_id is None:
            roots.append((i, False))
        elif parent is None or parent == i:
            roots.append((i, True))
        else:
            children.setdefault(parent, []).append(i)
    for kids in children.values():
        kids.sort(key=lambda i: _sort_key(spans, i))
    roots.sort(key=lambda r: _sort_key(spans, r[0]))

    out: list[TreePosition] = []
    visited: set[int] = set()
    for root, orphan in roots:
        _walk(root, orphan, children, visited, out)
    if len(visited) < len(spans):  # parent cycles: nothing above them is a root
        for i in sorted(set(range(len(spans))) - visited, key=lambda i: _sort_key(spans, i)):
            if i not in visited:
                _walk(i, True, children, visited, out)
    return out


def _walk(
    root: int,
    orphan: bool,
    children: dict[int, list[int]],
    visited: set[int],
    out: list[TreePosition],
) -> None:
    stack = [(root, 0, orphan)]
    while stack:
        i, depth, is_orphan = stack.pop()
        if i in visited:
            continue
        visited.add(i)
        kids = [k for k in children.get(i, ()) if k not in visited]
        out.append(TreePosition(i, depth, len(kids), is_orphan))
        stack.extend((k, depth + 1, False) for k in reversed(kids))
