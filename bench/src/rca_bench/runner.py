"""A benchmark run: inject every fault once per repeat, then investigate each trace.

    <out>/run.json                  frozen configuration
    <out>/inject/ground_truth.json  from `rca-faults inject` (harness only)
    <out>/reports/, reports.json    see `results`
    <out>/logs/                     service logs

Injection is free and all-or-nothing: if it was interrupted it starts over in a fresh
database. Investigations cost money or quota and are kept one by one, so the same command
continues where it stopped.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import redis

from rca_bench import results, stack, stores
from rca_bench.config import RunConfig, write_json
from rca_bench.errors import BenchError
from rca_bench.investigate import AgentTimeoutError, Investigate, Job
from rca_bench.results import Slot
from rca_faults import fixture
from rca_faults.catalog import REPO_ROOT, Catalog
from rca_faults.injector import GROUND_TRUTH

INJECT = "inject"
INJECTED = "complete"  # marker file in <out>/inject
Progress = Callable[[str], None]
Outcome = Literal["complete", "paused"]


@dataclass(frozen=True)
class Limits:
    """When to stop early (the run can be resumed)."""

    max_llm_errors: int = 3  # investigations in a row that did not finish
    max_cost_usd: float | None = None  # whole run, incl. unfinished investigations
    batch: int | None = None  # investigations in this session


@dataclass(frozen=True)
class Infra:
    admin_url: str
    redis_url: str
    env: Mapping[str, str]  # environment of the services (no LLM keys)


# --- fixture ------------------------------------------------------------------------------


def _writable(func: Any, path: str, _exc: BaseException) -> None:
    os.chmod(path, stat.S_IRWXU)  # git objects are read-only on Windows
    func(path)


@contextmanager
def fixture_dir(catalog: Catalog) -> Iterator[Path]:
    """The fixture repo, built outside this repo under a neutral path (stack traces show
    it). It is deterministic, so it is rebuilt each time instead of kept."""
    work = Path(tempfile.mkdtemp(prefix="lumen-"))
    try:
        fixture.build(catalog, work=work)
        yield work
    finally:
        # a file still held open must not hide the real error; leftovers are only temp files
        with suppress(OSError, fixture.FixtureError):
            fixture.discard_checkouts(work)  # unlinks node_modules before deleting
            shutil.rmtree(work, onexc=_writable)


def check_fixture(work: Path, truth: Mapping[str, Any]) -> None:
    """The rebuilt fixture must be the one the traces were produced with."""
    manifest = fixture.load_manifest(work)
    if manifest.main != truth["fixture"]["main"]:
        raise BenchError("the apps changed since the faults were injected; start a new run")
    for run in truth["runs"]:
        branch = manifest.faults.get(run["fault_id"])
        head = branch.head if branch else manifest.main
        if head != run["repo"]["head"]:
            raise BenchError(f"{run['fault_id']}: its commit changed since it was injected")


# --- injection ----------------------------------------------------------------------------


def load_truth(out: Path) -> dict[str, Any]:
    path = out / INJECT / GROUND_TRUTH
    try:
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise BenchError(f"unreadable ground truth {path}: {err}") from err
    return data


def check_truth(run: RunConfig, truth: Mapping[str, Any]) -> None:
    """Every fault x repeat was run (a run may be invalid, but it must be there)."""
    expected = {(f, r) for f in run.fault_ids for r in range(1, run.repeats + 1)}
    got = [(r["fault_id"], r["repeat"]) for r in truth["runs"]]
    if len(got) != len(expected) or set(got) != expected:
        raise BenchError(f"injection incomplete: {len(set(got) & expected)}/{len(expected)} runs")


def is_injected(out: Path) -> bool:
    return (out / INJECT / INJECTED).exists()


def _run_injector(
    run: RunConfig, infra: Infra, dsn: str, stream: str, work: Path, out: Path
) -> None:
    logs = out / "logs"
    with (
        stack.ingest(infra.env, dsn, infra.redis_url, stream, logs) as collector,
        stack.query_api(infra.env, dsn, logs / "query-inject.log") as query,
    ):
        command = [
            *(sys.executable, "-m", "rca_faults.cli", "inject", *run.fault_ids),
            *("--repeats", str(run.repeats), "--out", str(out / INJECT)),
            *("--collector", collector, "--query", query),
            *("--redis-url", infra.redis_url, "--stream", stream),
        ]
        env = {**infra.env, "RCA_FIXTURE_DIR": str(work), "DATABASE_URL": dsn}
        # exit 1 may just mean "some run invalid": judged by the ground truth instead
        subprocess.run(command, env=env, cwd=REPO_ROOT, check=False)  # noqa: S603


def inject(
    run: RunConfig, out: Path, infra: Infra, work: Path, progress: Progress
) -> dict[str, Any]:
    if (out / results.REPORTS).exists():
        raise BenchError(f"{out} has reports but no finished injection; use a new --out")
    if (out / INJECT).exists():  # interrupted: its traces go away with the database below
        shutil.rmtree(out / INJECT)
    dsn = stores.create(infra.admin_url, run.database)
    stream = f"rca:bench:{run.run_id}:{uuid.uuid4().hex[:8]}"
    client = redis.Redis.from_url(infra.redis_url)
    progress(f"injecting {len(run.fault_ids)} faults x {run.repeats}")
    try:
        _run_injector(run, infra, dsn, stream, work, out)
        dead = client.xlen(f"{stream}:dead")
    finally:
        client.delete(stream, f"{stream}:dead")
        client.close()
    if dead:
        raise BenchError(f"{dead} trace batches were dead-lettered; see {out / 'logs'}")
    truth = load_truth(out)
    check_truth(run, truth)
    (out / INJECT / INJECTED).write_text("", encoding="utf-8")
    return truth


# --- investigation ------------------------------------------------------------------------


def healthy_traces(truth: Mapping[str, Any], app: str) -> list[str]:
    runs = [*truth["setup"], *truth["baselines"]]
    return [r["trace_id"] for r in runs if r["app"] == app]


def repo_for(slot: Slot, work: Path) -> Path:
    committed = slot.truth["repo"]["fault_commit"] is not None
    return fixture.checkout(slot.fault_id if committed else None, work=work)


@dataclass(frozen=True)
class _Desk:
    """Where the agent works: the view database, its query API and the fixture."""

    store_url: str
    view_url: str
    query_url: str
    work: Path | None  # None: no repository (baselines)
    investigate: Investigate

    def run(self, slot: Slot, visible: list[str]) -> tuple[dict[str, Any] | None, str]:
        """(result, "") - which may be one to retry - or (None, what went wrong)."""
        started, timed_out = time.monotonic(), False
        try:
            problem = self._attempt(slot, visible)
            result = slot.commit()
        except AgentTimeoutError as err:
            problem, result, timed_out = str(err), None, True
        except (BenchError, fixture.FixtureError) as err:  # this slot only: go on
            problem, result = str(err), None
        if result is not None:
            return result, ""
        problem = problem or "the agent wrote no usable result"
        slot.record_no_result(problem, time.monotonic() - started, timed_out=timed_out)
        return None, problem

    def _attempt(self, slot: Slot, visible: list[str]) -> str | None:
        """Run the agent; its output ends up in `slot.partial`."""
        trace_id = str(slot.truth["trace_id"])
        stores.expose(self.store_url, self.view_url, [*visible, trace_id])
        slot.partial.parent.mkdir(parents=True, exist_ok=True)
        slot.partial.unlink(missing_ok=True)
        # the agent writes outside <out>, whose paths name the fault
        with tempfile.TemporaryDirectory(prefix="lumen-") as tmp:
            answer = Path(tmp) / "result.json"
            repo = repo_for(slot, self.work) if self.work else Path(tmp)  # empty
            job = Job(trace_id, self.query_url, repo)
            problem = self.investigate(job, answer)
            if answer.exists():
                shutil.copyfile(answer, slot.partial)
        return problem


def _line(result: Mapping[str, Any]) -> str:
    error = f" ({str(result['error'])[:200]})" if result.get("error") else ""
    return (
        f"{result['status']}{error}, {result.get('steps')} steps, "
        f"{result.get('duration_s')}s, ${results.cost_usd(result):.4f}"
    )


def _work_through(
    desk: _Desk,
    todo: list[Slot],
    planned: list[Slot],
    visible: Callable[[Slot], list[str]],
    out: Path,
    limits: Limits,
    progress: Progress,
) -> None:
    """Investigate until done or a limit is hit; every result is on disk right away."""
    errors = 0
    for done, slot in enumerate(todo):
        if limits.batch is not None and done >= limits.batch:
            progress(f"stopping: batch of {limits.batch} done")
            return
        spent = results.spent_usd(planned)
        if limits.max_cost_usd is not None and spent >= limits.max_cost_usd:
            progress(f"stopping: ${spent:.2f} spent (limit ${limits.max_cost_usd:.2f})")
            return
        result, problem = desk.run(slot, visible(slot))
        progress(f"  {slot.label}: {_line(result) if result else problem}")
        write_json(out / results.INDEX, results.index(planned))
        failed = result is None or result["status"] in results.RETRY_STATUSES
        errors = errors + 1 if failed else 0
        if errors >= limits.max_llm_errors:
            progress(f"stopping: {errors} investigations in a row did not finish")
            return


def investigate_all(
    run: RunConfig,
    out: Path,
    infra: Infra,
    work: Path | None,
    truth: Mapping[str, Any],
    investigate: Investigate,
    limits: Limits,
    progress: Progress,
) -> Outcome:
    """Results go to `out`. Without a fixture (`work`) only the trace itself is visible."""

    def visible(slot: Slot) -> list[str]:
        return healthy_traces(truth, slot.truth["app"]) if work else []

    planned = results.slots(out, truth)
    todo = results.unfinished(planned)
    write_json(out / results.INDEX, results.index(planned))
    progress(f"{len(todo)} of {len(planned)} investigations to do")
    if not todo:
        return "complete"
    view = f"{run.database}_view"
    view_url = stores.create(infra.admin_url, view)
    try:
        with stack.query_api(infra.env, view_url, out / "logs" / "query.log") as query_url:
            store_url = stores.database_url(infra.admin_url, run.database)
            desk = _Desk(store_url, view_url, query_url, work, investigate)
            _work_through(desk, todo, planned, visible, out, limits, progress)
    finally:
        stores.drop(infra.admin_url, view)
    return "paused" if results.unfinished(planned) else "complete"


# --- the run ------------------------------------------------------------------------------


def execute(
    run: RunConfig,
    out: Path,
    catalog: Catalog,
    infra: Infra,
    investigate: Investigate,
    limits: Limits,
    progress: Progress = print,
) -> Outcome:
    """Start or continue the run in `out` (run.json is already there)."""
    with stores.exclusive(infra.admin_url, run.database), fixture_dir(catalog) as work:
        if is_injected(out):
            truth = load_truth(out)
            check_truth(run, truth)
            check_fixture(work, truth)
            if not stores.exists(infra.admin_url, run.database):
                raise BenchError(f"the traces of this run are gone (no database {run.database})")
        else:
            truth = inject(run, out, infra, work, progress)
        invalid = [f"{r['fault_id']}#{r['repeat']}" for r in truth["runs"] if not r["valid"]]
        if invalid:
            progress(f"not investigated (injection invalid): {', '.join(invalid)}")
        return investigate_all(run, out, infra, work, truth, investigate, limits, progress)


def execute_baseline(
    run: RunConfig,
    out: Path,
    home: Path,
    infra: Infra,
    investigate: Investigate,
    limits: Limits,
    progress: Progress = print,
) -> Outcome:
    """Answer the injected traces of the run in `out` with a baseline, into `home`."""
    with stores.exclusive(infra.admin_url, run.database):
        if not is_injected(out):
            raise BenchError("no traces yet: start the run first (rca-bench run)")
        truth = load_truth(out)
        check_truth(run, truth)
        if not stores.exists(infra.admin_url, run.database):
            raise BenchError(f"the traces of this run are gone (no database {run.database})")
        return investigate_all(run, home, infra, None, truth, investigate, limits, progress)


def clean(run: RunConfig, admin_url: str) -> tuple[str, ...]:
    """Drop the run's databases (result files stay; it can no longer be resumed)."""
    names = (run.database, f"{run.database}_view")
    with stores.exclusive(admin_url, run.database):
        for name in names:
            stores.drop(admin_url, name)
    return names
