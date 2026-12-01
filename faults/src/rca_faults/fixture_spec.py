"""The fixture repo's spec (faults/fixture.yaml): what goes in, and the history of main."""

from __future__ import annotations

import itertools
import re
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from rca_faults.catalog import REPO_ROOT

SPEC_FILE = REPO_ROOT / "faults" / "fixture.yaml"

_PERSON = re.compile(r"^(?P<name>[^<>]+?) <(?P<email>[^<>\s]+@[^<>\s]+)>$")


class FixtureError(RuntimeError):
    """The fixture repo cannot be built or checked out."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


def _rel_path(value: str) -> str:
    path = PurePosixPath(value)
    if "\\" in value or path.is_absolute() or ".." in path.parts or str(path) != value:
        raise ValueError(f"must be a normalized relative POSIX path: {value!r}")
    return value


class Person(_Frozen):
    name: str = Field(min_length=1)
    email: str = Field(pattern=r"^[^<>\s]+@[^<>\s]+$")


class HistoryCommit(_Frozen):
    message: str = Field(min_length=1)
    author: str
    date: datetime
    paths: tuple[str, ...] = Field(min_length=1)

    @field_validator("author")
    @classmethod
    def _author(cls, value: str) -> str:
        if not _PERSON.match(value):
            raise ValueError(f"author must be 'Name <email>': {value!r}")
        return value

    @field_validator("date")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("date needs a UTC offset")
        return value

    @field_validator("paths")
    @classmethod
    def _paths(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(_rel_path(p) for p in value)

    def owns(self, path: str) -> bool:
        return any(path == p or path.startswith(p + "/") for p in self.paths)

    def git_env(self) -> dict[str, str]:
        match = _PERSON.match(self.author)
        if match is None:  # pragma: no cover - rejected by the validator
            raise FixtureError(f"bad author {self.author!r}")
        stamp = self.date.isoformat()
        return {
            "GIT_AUTHOR_NAME": match["name"],
            "GIT_AUTHOR_EMAIL": match["email"],
            "GIT_AUTHOR_DATE": stamp,
            "GIT_COMMITTER_DATE": stamp,
        }


class FixtureSpec(_Frozen):
    version: Literal[1]
    include: tuple[str, ...] = Field(min_length=1)
    exclude: tuple[str, ...] = ()  # fnmatch patterns ('*' crosses '/')
    forbidden: tuple[str, ...] = ()  # case-insensitive regexes no snapshot line may match
    committer: Person
    root_files: dict[str, str] = Field(default_factory=dict)
    history: tuple[HistoryCommit, ...] = Field(min_length=1)

    @field_validator("include")
    @classmethod
    def _include(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(_rel_path(p) for p in value)

    @field_validator("forbidden")
    @classmethod
    def _regexes(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for pattern in value:
            try:
                re.compile(pattern)
            except re.error as err:
                raise ValueError(f"bad forbidden regex {pattern!r}: {err}") from err
        return value

    @field_validator("root_files")
    @classmethod
    def _root_files(cls, value: dict[str, str]) -> dict[str, str]:
        for name in value:
            if "/" in _rel_path(name):
                raise ValueError(f"root_files are top-level names: {name!r}")
        return value

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        dates = [c.date for c in self.history]
        if any(a >= b for a, b in itertools.pairwise(dates)):
            raise ValueError("history dates must strictly increase")
        clash = set(self.root_files) & {PurePosixPath(p).parts[0] for p in self.include}
        if clash:
            raise ValueError(f"root_files clash with include: {sorted(clash)}")
        return self

    def leaks(self, files: dict[str, bytes]) -> list[str]:
        """`path:line: text` for every line matching a forbidden pattern."""
        if not self.forbidden:
            return []
        pattern = re.compile("|".join(f"(?:{p})" for p in self.forbidden), re.IGNORECASE)
        hits = []
        for rel, data in sorted(files.items()):
            for no, line in enumerate(data.decode("utf-8", "replace").splitlines(), 1):
                if pattern.search(line):
                    hits.append(f"{rel}:{no}: {line.strip()[:120]}")
        return hits


def load_spec(path: Path = SPEC_FILE) -> FixtureSpec:
    try:
        return FixtureSpec.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (OSError, yaml.YAMLError, ValidationError) as err:
        raise FixtureError(f"invalid fixture spec {path}: {err}") from err
