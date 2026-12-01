"""The fault catalog (faults/catalog.yaml): every seeded fault and its ground truth.

Each fault runs one healthy scenario of one target app (apps/<app>/scenarios.json)
with something broken, and says what the RCA agent must find. The app's setup
scenarios always run healthy first (fixture main, no fault env or mock faults), and
`run_env` applies to every run of an app:

  mechanism   how the fault is injected (any combination, at least one):
                commit       a real code/config change: faults/commits/<id>.patch, applied
                             as branch `fault/<id>` of the fixture repo (fixture.py), so
                             git blame / log find it
                env          environment overrides for the app process
                mock_faults  mock-llm fault specs (validated by mock-llm itself)
  outcome     `failed` (the command exits non-zero / the root span errors) or
              `wrong_output` (exit 0, but the scenario expectation is not met)
  silent      the fault causes no span with status ERROR (only possible with wrong_output);
              a handled_error decoy may still add its own (handled, retried) error span
  culprit     the canonical root cause: span / file / symbol / config key, and
              `commit: fault` when the fault commit itself is the answer
  accepted    what the scorer accepts: categories (the fault's own first) and
              alternative culprits. A report matches a culprit when it names
              everything that culprit sets (the canonical culprit always counts)
  decoys      red herrings present in the trace (e.g. a slow but harmless span);
              naming one is a miss, so a decoy span may not be an accepted culprit
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from rca_mock_llm.config import ConfigError as MockConfigError
from rca_mock_llm.config import Fault as MockFault
from rca_mock_llm.config import parse_faults

REPO_ROOT = Path(__file__).resolve().parents[3]
CATALOG_FILE = REPO_ROOT / "faults" / "catalog.yaml"
COMMITS_DIR = "faults/commits"  # <id>.patch per commit fault (git format-patch mbox)
APPS = ("rag-qa", "tool-agent", "notes-pipeline")

_ID = r"^[a-z0-9][a-z0-9-]{2,62}$"
_ENV_KEY = re.compile(r"^[A-Z][A-Z0-9_]*$")


class CatalogError(ValueError):
    """The catalog file is unreadable or invalid."""


class Category(StrEnum):
    BROKEN_TOOL_SCHEMA = "broken_tool_schema"  # tool args/schema mismatch, bad tool-call JSON
    EMPTY_RETRIEVAL = "empty_retrieval"  # retriever returns nothing / the wrong context
    TIMEOUT = "timeout"  # a call exceeds its deadline
    PROMPT_REGRESSION = "prompt_regression"  # a prompt change degrades the output
    RATE_LIMIT = "rate_limit"  # 429 from the LLM or an upstream API
    MISCONFIGURATION = "misconfiguration"  # wrong env var, model name, URL, threshold
    BAD_DEPLOY = "bad_deploy"  # a new version ships a code bug
    DEPENDENCY_OUTAGE = "dependency_outage"  # DB / webhook / upstream API down or erroring


class Outcome(StrEnum):
    FAILED = "failed"
    WRONG_OUTPUT = "wrong_output"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Culprit(_Frozen):
    span: str | None = Field(default=None, min_length=1)  # span name
    file: str | None = Field(default=None, min_length=1)  # repo-relative, forward slashes
    symbol: str | None = Field(default=None, min_length=1)  # function / qualified name
    config_key: str | None = Field(default=None, min_length=1)  # env var name
    commit: Literal["fault"] | None = None  # the fault branch's commit (resolved at injection)

    @field_validator("file")
    @classmethod
    def _repo_relative(cls, value: str | None) -> str | None:
        if value is None:
            return None
        path = PurePosixPath(value)
        if "\\" in value or path.is_absolute() or ".." in path.parts or str(path) != value:
            raise ValueError(f"file must be a normalized repo-relative POSIX path: {value!r}")
        return value

    @field_validator("config_key")
    @classmethod
    def _env_name(cls, value: str | None) -> str | None:
        if value is not None and not _ENV_KEY.match(value):
            raise ValueError(f"config_key must look like an env var: {value!r}")
        return value

    @model_validator(mode="after")
    def _locates_something(self) -> Self:
        if not any((self.span, self.file, self.config_key, self.commit)):
            raise ValueError("culprit needs at least one of span, file, config_key, commit")
        if self.symbol and not self.file:
            raise ValueError("culprit symbol needs a file")
        return self


class Mechanism(_Frozen):
    commit: bool = False
    env: dict[str, str] = Field(default_factory=dict)
    mock_faults: tuple[MockFault, ...] = ()

    @field_validator("env")
    @classmethod
    def _env_keys(cls, value: dict[str, str]) -> dict[str, str]:
        bad = sorted(k for k in value if not _ENV_KEY.match(k))
        if bad:
            raise ValueError(f"env keys must look like env vars: {bad}")
        return value

    @field_validator("mock_faults", mode="before")
    @classmethod
    def _mock_faults(cls, value: Any) -> Any:
        try:  # mock-llm's own validation, including duplicate fault ids
            return parse_faults(value if value is not None else [])
        except MockConfigError as err:
            raise ValueError(f"invalid mock_faults: {err}") from err

    @model_validator(mode="after")
    def _does_something(self) -> Self:
        if not (self.commit or self.env or self.mock_faults):
            raise ValueError("mechanism needs commit, env or mock_faults")
        return self


class Accepted(_Frozen):
    categories: tuple[Category, ...] = Field(min_length=1)
    culprits: tuple[Culprit, ...] = ()


class Decoy(_Frozen):
    span: str = Field(min_length=1)
    kind: Literal["slow", "handled_error", "warning"]
    note: str = Field(min_length=1)


class FaultSpec(_Frozen):
    id: str = Field(pattern=_ID)
    app: Literal["rag-qa", "tool-agent", "notes-pipeline"]
    scenario: str = Field(min_length=1)
    category: Category
    title: str = Field(min_length=1, max_length=120)
    root_cause: str = Field(min_length=1)  # one or two sentences: the answer, in words
    mechanism: Mechanism
    outcome: Outcome
    silent: bool = False
    culprit: Culprit
    accepted: Accepted
    decoys: tuple[Decoy, ...] = ()

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.accepted.categories[0] != self.category:
            raise ValueError("accepted.categories must start with the fault's category")
        if len(set(self.accepted.categories)) != len(self.accepted.categories):
            raise ValueError("accepted.categories has duplicates")
        if self.silent and self.outcome is not Outcome.WRONG_OUTPUT:
            raise ValueError("a silent fault must have outcome wrong_output")
        culprits = (self.culprit, *self.accepted.culprits)
        if any(c.commit == "fault" for c in culprits) and not self.mechanism.commit:
            raise ValueError("culprit commit 'fault' needs mechanism.commit")
        if len(set(culprits)) != len(culprits):
            raise ValueError("accepted.culprits repeats a culprit")
        decoy_spans = {d.span for d in self.decoys}
        clash = sorted(decoy_spans & {c.span for c in culprits if c.span})
        if clash:
            raise ValueError(f"decoy span(s) {clash} are also accepted culprits")
        return self

    @property
    def culprits(self) -> tuple[Culprit, ...]:
        """Every culprit the scorer accepts, canonical first."""
        return (self.culprit, *self.accepted.culprits)


AppName = Literal["rag-qa", "tool-agent", "notes-pipeline"]


class Catalog(_Frozen):
    version: Literal[1]
    # env for EVERY run of an app (healthy, setup and fault runs), applied before a
    # fault's own env: short timeouts keep timeout faults fast, deployment metadata
    run_env: dict[AppName, dict[str, str]] = Field(default_factory=dict)
    faults: tuple[FaultSpec, ...]

    @field_validator("run_env")
    @classmethod
    def _run_env_keys(cls, value: dict[str, dict[str, str]]) -> dict[str, dict[str, str]]:
        bad = sorted(k for env in value.values() for k in env if not _ENV_KEY.match(k))
        if bad:
            raise ValueError(f"run_env keys must look like env vars: {bad}")
        return value

    def app_env(self, app: str) -> dict[str, str]:
        """The run_env of `app` ({} if it has none)."""
        return next((dict(env) for name, env in self.run_env.items() if name == app), {})

    def env_for(self, fault: FaultSpec) -> dict[str, str]:
        """The environment overrides of a fault run: the app's run_env, then the fault's."""
        return {**self.app_env(fault.app), **fault.mechanism.env}

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        ids = [f.id for f in self.faults]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"duplicate fault id(s): {', '.join(dupes)}")
        return self

    def by_id(self) -> dict[str, FaultSpec]:
        return {f.id: f for f in self.faults}


def _format(err: ValidationError) -> str:
    lines = []
    for e in err.errors():
        loc = ".".join(str(p) for p in e["loc"])
        lines.append(f"  {loc}: {e['msg']}")
    return "\n".join(lines)


def parse_catalog(data: Any) -> Catalog:
    try:
        return Catalog.model_validate(data)
    except ValidationError as err:
        raise CatalogError(f"invalid catalog:\n{_format(err)}") from err


def _healthy_scenarios(root: Path, app: str) -> set[str]:
    """Scenario ids of an app, minus its setup scenarios (those are not fault targets)."""
    path = root / "apps" / app / "scenarios.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        ids = {s["id"] for s in data["scenarios"]}
        return ids - set(data.get("setup", []))
    except (OSError, ValueError, KeyError, TypeError) as err:
        raise CatalogError(f"cannot read scenarios of {app} ({path}): {err}") from err


def check_against_repo(catalog: Catalog, root: Path = REPO_ROOT) -> list[str]:
    """Problems that need the repo: unknown scenarios, missing culprit files or patches."""
    problems: list[str] = []
    scenarios: Mapping[str, set[str]] = {app: _healthy_scenarios(root, app) for app in APPS}
    for fault in catalog.faults:
        if fault.scenario not in scenarios[fault.app]:
            known = ", ".join(sorted(scenarios[fault.app]))
            problems.append(
                f"{fault.id}: scenario {fault.scenario!r} is not a healthy {fault.app} "
                f"scenario (known: {known})"
            )
        for culprit in fault.culprits:
            if culprit.file and not (root / culprit.file).is_file():
                problems.append(f"{fault.id}: culprit file {culprit.file} does not exist")
        if fault.mechanism.commit and not (root / COMMITS_DIR / f"{fault.id}.patch").is_file():
            problems.append(f"{fault.id}: commit fault has no {COMMITS_DIR}/{fault.id}.patch")
    commit_ids = {f.id for f in catalog.faults if f.mechanism.commit}
    for patch in sorted((root / COMMITS_DIR).glob("*.patch")):
        if patch.stem not in commit_ids:
            problems.append(f"{COMMITS_DIR}/{patch.name}: no commit fault with id {patch.stem!r}")
    return problems


def load_catalog(path: Path = CATALOG_FILE, root: Path = REPO_ROOT) -> Catalog:
    """Parse, validate and cross-check the catalog against the repo."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as err:
        raise CatalogError(f"cannot read catalog {path}: {err}") from err
    catalog = parse_catalog(data)
    problems = check_against_repo(catalog, root)
    if problems:
        raise CatalogError(
            "catalog does not match the repo:\n" + "\n".join(f"  {p}" for p in problems)
        )
    return catalog
