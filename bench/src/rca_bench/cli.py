"""Command line of the benchmark harness.

rca-bench run [--apps all|APP,APP] [--faults ID,ID] [--model M] [--repeats 3] [--out DIR]
    inject the faults, investigate every trace, collect the reports. The same command with
    the same --out continues an unfinished run. Exit 0 = complete, 3 = paused (resume it),
    2 = cannot run.
rca-bench score DIR [--judge] [--price-as MODEL]
    accuracy, citations, cost and time of the answers so far -> DIR/score.json. --judge also
    asks an LLM about half-right hypotheses (reported apart). --price-as adds what the tokens
    would have cost at another model's prices (for free routes).
rca-bench baseline DIR heuristic|single-call
    answer the same traces without the agent (see `baselines`); resumable like `run`, same
    exit codes. `score` then compares them with the agent.
rca-bench publish DIR NAME [--results-dir bench/results]
    results of a complete, scored run -> <results-dir>/NAME.json + NAME.md (the generated
    block of an existing NAME.md is replaced; text around it is kept)
rca-bench status DIR     progress of a run
rca-bench clean DIR      drop the run's databases (the results stay)

Needs Postgres and Redis ($DATABASE_URL, $REDIS_URL; `docker compose up -d`) and the LLM
settings of rca_llm (LLM_PROVIDER, keys, ...).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psycopg
import redis

from rca_agent.loop import Budget
from rca_bench import baselines, config, publish, results, runner, scoring, stack, stores
from rca_bench.errors import BenchError
from rca_bench.investigate import Investigate, agent_process
from rca_bench.judge import cached_judge
from rca_faults.catalog import REPO_ROOT, CatalogError, load_catalog
from rca_faults.fixture import FixtureError
from rca_llm import LLMSettings, ModelPrice, PriceTable, UnknownModelPriceError, build_client

# 127.0.0.1, not localhost: Windows tries ::1 first (+2 s per connection)
DEFAULT_DATABASE_URL = "postgresql://rca:rca@127.0.0.1:5432/rca"  # docker-compose dev stack
DEFAULT_REDIS_URL = "redis://127.0.0.1:6379/0"
EXIT_PAUSED = 3
_ERRORS = (
    *(BenchError, CatalogError, FixtureError),
    UnknownModelPriceError,
    *(ValueError, OSError, psycopg.Error, redis.RedisError),
)


def _csv(text: str) -> list[str]:
    return [part.strip() for part in text.split(",") if part.strip()]


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return value


_RESERVED = re.compile(r"(con|prn|aux|nul|com\d|lpt\d)(\..*)?", re.IGNORECASE)  # Windows


def _result_name(text: str) -> str:
    """A plain file stem: no separators, no '..', no trailing dot, no Windows device name."""
    if (
        not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", text)
        or ".." in text
        or text.endswith(".")
        or _RESERVED.fullmatch(text)
    ):
        raise argparse.ArgumentTypeError("letters, digits, '.', '_' and '-' only")
    return text


def _positive_usd(text: str) -> float:
    value = float(text)
    if not value > 0:
        raise argparse.ArgumentTypeError("must be > 0")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rca-bench", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run or resume a benchmark")
    run.add_argument("--apps", type=_csv, default=["all"], help="all, or app names")
    run.add_argument("--faults", type=_csv, default=[], help="only these fault ids")
    run.add_argument("--model", help="default: $LLM_MODEL or rca_llm's default")
    run.add_argument("--repeats", type=_positive, default=3)
    run.add_argument("--out", type=Path, help="default bench/results/raw/bench-<utc>")
    run.add_argument("--max-steps", type=_positive, default=Budget.max_steps)
    run.add_argument("--max-tokens", type=_positive, default=Budget.max_tokens)
    run.add_argument("--max-output-tokens", type=_positive, default=8192)
    run.add_argument("--temperature", type=float, default=None)
    run.add_argument(
        "--max-cost", type=_positive_usd, metavar="USD", help="pause once the run has cost this"
    )
    run.add_argument("--batch", type=_positive, metavar="N", help="pause after N investigations")
    run.add_argument(
        "--max-llm-errors", type=_positive, default=runner.Limits.max_llm_errors,
        help="pause after this many unfinished investigations in a row",
    )  # fmt: skip
    score = sub.add_parser("score", help="score the answers of a run")
    score.add_argument("out", type=Path)
    score.add_argument("--judge", action="store_true", help="LLM tie-break, reported apart")
    score.add_argument("--judge-model", metavar="M", help="default: $LLM_MODEL (the agent's own!)")
    score.add_argument("--price-as", metavar="MODEL", help="also price the tokens as MODEL")
    baseline = sub.add_parser("baseline", help="answer the run's traces without the agent")
    baseline.add_argument("out", type=Path)
    baseline.add_argument("name", choices=baselines.NAMES)
    baseline.add_argument("--batch", type=_positive, metavar="N", help="pause after N of them")
    baseline.add_argument("--max-cost", type=_positive_usd, metavar="USD")
    baseline.add_argument("--max-llm-errors", type=_positive, default=runner.Limits.max_llm_errors)
    publish_ = sub.add_parser("publish", help="write the results of a scored run")
    publish_.add_argument("out", type=Path)
    publish_.add_argument("name", type=_result_name, help="e.g. 2026-12-04")
    publish_.add_argument("--results-dir", type=Path, default=REPO_ROOT / "bench" / "results")
    for name, text in (("status", "progress of a run"), ("clean", "drop a run's databases")):
        sub.add_parser(name, help=text).add_argument("out", type=Path)
    return parser


def _say(message: str) -> None:
    print(message, flush=True)


def _admin_url() -> str:
    return os.environ.get("DATABASE_URL") or DEFAULT_DATABASE_URL


def _prepare(args: argparse.Namespace, out: Path, fault_ids: list[str]) -> config.RunConfig:
    """The run in `out`: a new one, or the existing one if the settings are the same."""
    agent = config.agent_config(
        LLMSettings.from_env(),
        model=args.model,
        max_steps=args.max_steps,
        max_tokens=args.max_tokens,
        max_output_tokens=args.max_output_tokens,
        temperature=args.temperature,
    )
    run = config.load_run(out)
    if run is not None:
        config.check_resumable(run, fault_ids, args.repeats, agent)
        return run
    if out.exists() and any(out.iterdir()):
        raise BenchError(f"{out} is not empty and holds no run")
    run = config.new_run(fault_ids, args.repeats, agent)
    config.save_run(out, run)
    return run


def _run(args: argparse.Namespace) -> int:
    catalog = load_catalog()
    fault_ids = config.select_faults(catalog, args.apps, args.faults)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out: Path = (args.out or REPO_ROOT / "bench" / "results" / "raw" / f"bench-{stamp}").resolve()
    run = _prepare(args, out, fault_ids)
    _say(f"run {run.run_id}: {run.agent.model} ({run.agent.provider}) -> {out}")
    infra = _infra()
    investigate = agent_process(run.agent, stack.agent_env(os.environ))
    limits = runner.Limits(args.max_llm_errors, args.max_cost, args.batch)
    outcome = runner.execute(run, out, catalog, infra, investigate, limits, _say)
    _say(f"{outcome}: {summary(out)}")
    if outcome == "complete":
        return 0
    _say(f"to continue, run the same command with --out {out}")
    return EXIT_PAUSED


def summary(out: Path) -> str:
    try:
        rows = json.loads((out / results.INDEX).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return "nothing investigated yet"
    counts = Counter(str(r["status"]) for r in rows)
    cost = sum(r["cost"].get("cost_usd") or 0.0 for r in rows if "cost" in r)
    cost += sum(r["failed_tries_cost_usd"] for r in rows)
    parts = ", ".join(f"{n} {status}" for status, n in sorted(counts.items()))
    return f"{len(rows)} investigations: {parts}; ${cost:.4f}"


def _existing(out: Path) -> config.RunConfig:
    run = config.load_run(out)
    if run is None:
        raise BenchError(f"no run in {out}")
    return run


def _price(model: str | None) -> ModelPrice | None:
    if model is None:
        return None
    price = PriceTable.default().lookup(model)
    if price.long_context_threshold is not None:  # results only hold totals of many calls
        raise BenchError(f"--price-as {model}: its price depends on the size of each call")
    return price


def _read_spans(run: config.RunConfig) -> Callable[[Sequence[str]], scoring.TraceSpans]:
    def read(trace_ids: Sequence[str]) -> scoring.TraceSpans:
        try:
            if not stores.exists(_admin_url(), run.database):
                return {}
            url = stores.database_url(_admin_url(), run.database)
            return stores.read_spans(url, trace_ids)
        except psycopg.Error as err:  # can still score; citations are marked unverified
            print(f"rca-bench: cannot read the traces: {err}", file=sys.stderr)
            return {}

    return read


def _score(args: argparse.Namespace, run: config.RunConfig) -> None:
    out: Path = args.out
    if not runner.is_injected(out):
        raise BenchError("nothing to score: the faults were not injected yet")
    truth = runner.load_truth(out)
    runner.check_truth(run, truth)
    planned = results.slots(out, truth)
    price = _price(args.price_as)
    judge, judge_model = None, None
    if args.judge:
        settings = LLMSettings.from_env()
        judge_model = args.judge_model or settings.model
        judge = cached_judge(out, judge_model, lambda: build_client(settings))
    traces = [str(s.truth["trace_id"]) for s in planned if s.truth["valid"]]
    spans = scoring.load_spans(out, traces, _read_spans(run))
    about = {"run_id": run.run_id, "model": run.agent.model, "judge_model": judge_model,
             "price_as": args.price_as}  # fmt: skip
    scores: dict[str, dict[str, Any]] = {}
    for method, home in {"agent": out, **_baseline_dirs(out)}.items():
        answers = results.slots(home, truth)
        score = scoring.score_run(answers, spans, judge=judge, price=price)
        scores[method] = {**about, "method": method, **score}
        config.write_json(home / scoring.SCORE, scores[method])
        _say(f"--- {method}\n{scoring.text(scores[method])}")
    if len(scores) > 1:
        comparison = scoring.compare(scores)
        config.write_json(out / "comparison.json", {**about, **comparison})
        _say(scoring.comparison_text(comparison))


def _baseline_dirs(out: Path) -> dict[str, Path]:
    homes = {name: baselines.directory(out, name) for name in baselines.NAMES}
    return {n: h for n, h in homes.items() if (h / baselines.BASELINE_FILE).exists()}


def _baseline(args: argparse.Namespace, run: config.RunConfig) -> int:
    if not runner.is_injected(args.out):
        raise BenchError("no traces yet: start the run first (rca-bench run)")
    home = baselines.freeze(args.out, run, args.name)
    investigate: Investigate = baselines.heuristic
    if args.name == baselines.SINGLE_CALL:
        settings = baselines.llm_settings(run.agent)
        investigate = baselines.single_call(run.agent, lambda: build_client(settings))
    infra = _infra()
    limits = runner.Limits(args.max_llm_errors, args.max_cost, args.batch)
    outcome = runner.execute_baseline(run, args.out, home, infra, investigate, limits, _say)
    _say(f"{args.name} {outcome}: {summary(home)}")
    return 0 if outcome == "complete" else EXIT_PAUSED


def _infra() -> runner.Infra:
    return runner.Infra(
        _admin_url(),
        os.environ.get("REDIS_URL") or DEFAULT_REDIS_URL,
        stack.service_env(os.environ),
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "run":
            return _run(args)
        run = _existing(args.out)
        if args.command == "baseline":
            return _baseline(args, run)
        if args.command == "score":
            _score(args, run)
        elif args.command == "publish":
            paths = publish.publish(args.out, args.results_dir, args.name)
            _say("wrote " + ", ".join(str(p) for p in paths))
        elif args.command == "status":
            _say(f"run {run.run_id} ({run.agent.model}): {summary(args.out)}")
        else:
            _say(f"dropped {', '.join(runner.clean(run, _admin_url()))}")
    except _ERRORS as err:
        print(f"rca-bench: {err}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
