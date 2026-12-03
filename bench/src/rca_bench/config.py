"""What a benchmark run is: frozen when it starts, checked whenever it is resumed.

Results collected under different settings (or a different agent) must never end up in
one table, so `run.json` records everything that can change an answer, including a hash
of the source of the agent, the LLM client and the trace store.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import rca_agent
import rca_collector
import rca_llm
from rca_bench.errors import BenchError
from rca_faults.catalog import Catalog
from rca_llm import LLMSettings

RUN_FILE = "run.json"
_RUN_ID = re.compile(r"[0-9a-f]{8}")


@dataclass(frozen=True)
class AgentConfig:
    """Everything that decides how the agent answers; part of the frozen configuration."""

    provider: str
    model: str
    fallbacks: tuple[str, ...]
    timeout_s: float
    max_attempts: int
    total_timeout_s: float
    max_steps: int
    max_tokens: int
    max_output_tokens: int
    temperature: float | None
    code_sha256: str


@dataclass(frozen=True)
class RunConfig:
    run_id: str
    created_at: str
    fault_ids: tuple[str, ...]
    repeats: int
    agent: AgentConfig

    @property
    def database(self) -> str:
        return f"rca_bench_{self.run_id}"


def source_hash(directories: Sequence[Path]) -> str:
    """Hash of the .py/.toml sources below each directory (line endings ignored)."""
    digest = hashlib.sha256()
    for directory in directories:
        for path in sorted(p for p in directory.rglob("*") if p.suffix in {".py", ".toml"}):
            data = path.read_bytes().replace(b"\r\n", b"\n")
            name = f"{directory.name}/{path.relative_to(directory).as_posix()}"
            digest.update(f"{name}:{len(data)}:".encode())
            digest.update(data)
    return digest.hexdigest()


def agent_code_hash() -> str:
    """The prompt, loop, tools and LLM client, and the trace store the tools read."""
    files = (rca_agent.__file__, rca_llm.__file__, rca_collector.__file__)
    return source_hash([Path(f).parent for f in files if f])


def agent_config(
    settings: LLMSettings,
    *,
    model: str | None,
    max_steps: int,
    max_tokens: int,
    max_output_tokens: int,
    temperature: float | None,
) -> AgentConfig:
    return AgentConfig(
        provider=settings.provider,
        model=model or settings.model,
        fallbacks=settings.fallbacks,
        timeout_s=settings.timeout_s,
        max_attempts=settings.max_attempts,
        total_timeout_s=settings.total_timeout_s,
        max_steps=max_steps,
        max_tokens=max_tokens,
        max_output_tokens=max_output_tokens,
        temperature=temperature,
        code_sha256=agent_code_hash(),
    )


def select_faults(catalog: Catalog, apps: Sequence[str], fault_ids: Sequence[str]) -> list[str]:
    """Catalog order. `apps` empty or ["all"] = every app; `fault_ids` narrows further."""
    known_apps = {f.app for f in catalog.faults}
    wanted_apps: set[str] = set(known_apps)
    if apps and list(apps) != ["all"]:
        unknown = sorted(set(apps) - known_apps)
        if unknown:
            raise BenchError(f"unknown app(s): {', '.join(unknown)}; known: {sorted(known_apps)}")
        wanted_apps = set(apps)
    unknown = sorted(set(fault_ids) - set(catalog.by_id()))
    if unknown:
        raise BenchError(f"unknown fault id(s): {', '.join(unknown)}")
    chosen = [
        f.id
        for f in catalog.faults
        if f.app in wanted_apps and (not fault_ids or f.id in fault_ids)
    ]
    if not chosen:
        raise BenchError("no fault matches --apps / --faults")
    return chosen


def new_run(fault_ids: Sequence[str], repeats: int, agent: AgentConfig) -> RunConfig:
    if repeats < 1:
        raise BenchError("repeats must be >= 1")
    return RunConfig(
        run_id=uuid.uuid4().hex[:8],
        created_at=datetime.now(UTC).isoformat(),
        fault_ids=tuple(fault_ids),
        repeats=repeats,
        agent=agent,
    )


def write_json(path: Path, data: Any) -> None:
    """Atomic: a crash leaves the old file or the new one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    tmp.write_text(text, encoding="utf-8", newline="\n")
    tmp.replace(path)


def save_run(out: Path, run: RunConfig) -> None:
    write_json(out / RUN_FILE, {"version": 1, **asdict(run)})


def load_run(out: Path) -> RunConfig | None:
    """None when `out` holds no run."""
    path = out / RUN_FILE
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.pop("version") != 1:
            raise ValueError("unknown version")
        agent = data.pop("agent")
        agent["fallbacks"] = tuple(agent["fallbacks"])
        data["fault_ids"] = tuple(data["fault_ids"])
        run = RunConfig(agent=AgentConfig(**agent), **data)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as err:
        raise BenchError(f"unreadable {path}: {err}") from err
    if not _RUN_ID.fullmatch(str(run.run_id)):  # it names databases that get dropped
        raise BenchError(f"bad run_id in {path}")
    return run


def _differences(old: Mapping[str, Any], new: Mapping[str, Any]) -> list[str]:
    return [f"{k}: {old[k]!r} -> {new[k]!r}" for k in old if old[k] != new[k]]


def check_resumable(
    existing: RunConfig, fault_ids: Sequence[str], repeats: int, agent: AgentConfig
) -> None:
    diffs = _differences(asdict(existing.agent), asdict(agent))
    if set(existing.fault_ids) != set(fault_ids):
        diffs.append("the selected faults")
    if existing.repeats != repeats:
        diffs.append(f"repeats: {existing.repeats} -> {repeats}")
    if diffs:
        raise BenchError(
            "this run was started with other settings; use a new --out. Changed: "
            + "; ".join(diffs)
        )
