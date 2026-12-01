"""The fault injector: run every fault's scenario broken, record traces + ground truth.

Per app (one mock-llm each):
  1. setup scenarios, healthy, from fixture main             (must pass)
  2. one healthy baseline per scenario the faults use           (must pass; it also
     creates state some faults need and gives a comparison trace)
  3. for each repeat, each fault: checkout (fault branch or main), env = run_env +
     fault env (${VAR} expanded), mock faults installed, run, fetch the trace, check it.

Writes <out>/ground_truth.json (rewritten after every run, so a crash keeps what ran) and
mock-llm logs under <out>/logs/. Collector, worker and query API must already be running.
A fault run that cannot be completed (app printed no result, trace never arrived) is
recorded as invalid and the injection goes on; a failing *healthy* run stops it, since
then the environment, not a fault, is broken. The database URL is never written out.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rca_faults import apps, traces
from rca_faults.catalog import Catalog, FaultSpec
from rca_faults.fixture import Manifest, checkout, load_manifest
from rca_faults.mockllm import MockLLM

GROUND_TRUTH = "ground_truth.json"


class InjectorError(RuntimeError):
    """The injection cannot run or the environment is broken (not: a fault misbehaved)."""


@dataclass(frozen=True)
class InjectorConfig:
    collector_url: str  # OTLP/HTTP endpoint the apps export to
    query_url: str  # query API base URL (to fetch traces)
    database_url: str  # postgresql:// URL for all apps (node-postgres only parses URLs)
    out_dir: Path
    repeats: int = 1
    fixture_dir: Path | None = None  # default: $RCA_FIXTURE_DIR / faults/.work
    # The collector's Redis stream: with both set, a trace is fetched only after the worker
    # drained it (exact); otherwise the trace must stay quiet for a while (heuristic).
    redis_url: str | None = None
    stream: str | None = None


@dataclass
class _Report:
    manifest: Manifest
    repeats: int
    setup: list[dict[str, Any]] = field(default_factory=list)
    baselines: list[dict[str, Any]] = field(default_factory=list)
    runs: list[dict[str, Any]] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_json(self) -> dict[str, Any]:
        per_fault: dict[str, list[bool]] = {}
        for run in self.runs:
            per_fault.setdefault(run["fault_id"], []).append(run["valid"])
        return {
            "version": 1,
            "created_at": self.created_at,
            "fixture": {
                "main": self.manifest.main,
                "source_head": self.manifest.source_head,
                "source_dirty": self.manifest.source_dirty,
            },
            "repeats": self.repeats,
            "summary": {
                "faults": len(per_fault),
                "runs": len(self.runs),
                "valid_runs": sum(r["valid"] for r in self.runs),
                "reproducible_faults": sum(all(v) for v in per_fault.values()),
                "invalid_faults": sorted(f for f, v in per_fault.items() if not all(v)),
            },
            "setup": self.setup,
            "baselines": self.baselines,
            "runs": self.runs,
        }


def _check_fixture(manifest: Manifest, faults: Iterable[FaultSpec]) -> None:
    missing = sorted(f.id for f in faults if f.mechanism.commit and f.id not in manifest.faults)
    if missing:
        raise InjectorError(
            f"fixture has no branch for {', '.join(missing)}; run `rca-faults fixture build`"
        )


def _select(catalog: Catalog, fault_ids: Sequence[str] | None) -> list[FaultSpec]:
    if not fault_ids:
        return list(catalog.faults)
    by_id = catalog.by_id()
    unknown = sorted(set(fault_ids) - set(by_id))
    if unknown:
        raise InjectorError(f"unknown fault id(s): {', '.join(unknown)}")
    return [by_id[i] for i in dict.fromkeys(fault_ids)]


def _culprits(fault: FaultSpec, fault_commit: str | None) -> list[dict[str, Any]]:
    """Culprits as JSON, `commit: fault` resolved to the fault commit's SHA."""
    out = []
    for culprit in fault.culprits:
        data = culprit.model_dump(mode="json", exclude_none=True)
        if data.get("commit") == "fault":
            data["commit"] = fault_commit
        out.append(data)
    return out


def _observed(result: apps.RunResult, tree: dict[str, Any]) -> dict[str, Any]:
    return {
        "exit_code": result.exit_code,
        "expectation_met": result.expectation_met,
        "expectation_failures": result.output.get("expectation_failures"),
        "duration_s": result.duration_s,
        "span_count": len(tree["spans"]),
        "error_spans": traces.error_span_names(tree),
    }


class Injector:
    def __init__(
        self, catalog: Catalog, config: InjectorConfig, progress: Callable[[str], None] = print
    ) -> None:
        if config.repeats < 1:
            raise InjectorError("repeats must be >= 1")
        self.catalog = catalog
        self.config = config
        self.progress = progress

    def run(self, fault_ids: Sequence[str] | None = None) -> dict[str, Any]:
        faults = _select(self.catalog, fault_ids)
        manifest = load_manifest(self.config.fixture_dir)
        _check_fixture(manifest, faults)
        self.config.out_dir.mkdir(parents=True, exist_ok=True)
        report = _Report(manifest, self.config.repeats)
        try:
            for app in apps.APP_NAMES:
                app_faults = [f for f in faults if f.app == app]
                if app_faults:
                    self._run_app(app, app_faults, manifest, report)
        finally:
            data = self._write(report)
        return data

    def _write(self, report: _Report) -> dict[str, Any]:
        data = report.to_json()
        path = self.config.out_dir / GROUND_TRUTH
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
        tmp.replace(path)
        return data

    def _base_env(self, mock_url: str) -> dict[str, str]:
        return {
            "DATABASE_URL": self.config.database_url,
            "MOCK_LLM_URL": mock_url,
            "OTEL_EXPORTER_OTLP_ENDPOINT": self.config.collector_url,
            "PYTHONUNBUFFERED": "1",
        }

    def _trace(self, trace_id: str) -> dict[str, Any]:
        drained = bool(self.config.redis_url and self.config.stream)
        if self.config.redis_url and self.config.stream:
            traces.wait_for_drain(self.config.redis_url, self.config.stream)
        return traces.fetch_trace(self.config.query_url, trace_id, drained=drained)

    def _healthy(
        self, mock: MockLLM, app: str, checkout_dir: Path, scenario: str
    ) -> dict[str, Any]:
        mock.prepare([])
        env = apps.child_env(os.environ, self._base_env(mock.url), self.catalog.app_env(app))
        result = apps.run_scenario(app, checkout_dir, scenario, env)
        problems = traces.check_baseline(result, self._trace(result.trace_id))
        self.progress(f"  {'ok ' if not problems else 'BAD'} healthy {app}/{scenario}")
        if problems:
            raise InjectorError(f"healthy run {app}/{scenario} failed: {problems}")
        return {"app": app, "scenario": scenario, "trace_id": result.trace_id,
                "duration_s": result.duration_s}  # fmt: skip

    def _run_app(
        self, app: str, faults: list[FaultSpec], manifest: Manifest, report: _Report
    ) -> None:
        log = self.config.out_dir / "logs" / f"mock-llm-{app}.log"
        with MockLLM(app, log) as mock:
            main = checkout(None, work=self.config.fixture_dir)
            for scenario in apps.scenario_setup(main, app):
                report.setup.append(self._healthy(mock, app, main, scenario))
            baseline: dict[str, str] = {}
            for scenario in sorted({f.scenario for f in faults}):
                run = self._healthy(mock, app, main, scenario)
                report.baselines.append(run)
                baseline[scenario] = run["trace_id"]
            for repeat in range(1, self.config.repeats + 1):
                for fault in faults:
                    run = self._fault(mock, fault, repeat, manifest, main, baseline)
                    report.runs.append(run)
                    self._write(report)

    def _fault(
        self,
        mock: MockLLM,
        fault: FaultSpec,
        repeat: int,
        manifest: Manifest,
        main: Path,
        baseline: dict[str, str],
    ) -> dict[str, Any]:
        branch = manifest.faults.get(fault.id)
        entry: dict[str, Any] = {
            "fault_id": fault.id,
            "repeat": repeat,
            "app": fault.app,
            "scenario": fault.scenario,
            "category": str(fault.category),
            "accepted_categories": [str(c) for c in fault.accepted.categories],
            "title": fault.title,
            "root_cause": fault.root_cause,
            "outcome": str(fault.outcome),
            "silent": fault.silent,
            "trace_id": None,
            "baseline_trace_id": baseline[fault.scenario],
            "repo": {
                "ref": branch.branch if branch else "main",
                "head": branch.head if branch else manifest.main,
                "fault_commit": branch.fault_commit if branch else None,
            },
            "culprits": _culprits(fault, branch.fault_commit if branch else None),
            "decoys": [d.model_dump(mode="json") for d in fault.decoys],
            "env": {},
            "mock_faults": [m.id for m in fault.mechanism.mock_faults],
            "observed": None,
        }
        try:
            checkout_dir = checkout(fault.id, work=self.config.fixture_dir) if branch else main
            overrides = self.catalog.env_for(fault)  # run_env, then the fault's env
            env = apps.child_env(os.environ, self._base_env(mock.url), overrides)
            entry["env"] = {k: env[k] for k in sorted(fault.mechanism.env)}
            mock.prepare(fault.mechanism.mock_faults)
            result = apps.run_scenario(fault.app, checkout_dir, fault.scenario, env)
            entry["trace_id"] = result.trace_id
            tree = self._trace(result.trace_id)
        except (apps.AppRunError, traces.TraceError) as err:
            problems = [f"run not completed: {err}"]
            self._report_run(fault, repeat, "no result", problems)
            return entry | {"valid": False, "problems": problems}
        problems = traces.check_fault(fault, result, tree)
        detail = f"exit={result.exit_code} met={result.expectation_met} {result.duration_s:.1f}s"
        self._report_run(fault, repeat, detail, problems)
        return entry | {"observed": _observed(result, tree), "valid": not problems,
                        "problems": problems}  # fmt: skip

    def _report_run(self, fault: FaultSpec, repeat: int, detail: str, problems: list[str]) -> None:
        status = "ok " if not problems else "BAD"
        self.progress(f"  {status} [{repeat}] {fault.id:<36} {detail}")
        for problem in problems:
            self.progress(f"        {problem}")
