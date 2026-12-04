"""Reproduce the published benchmark in one command.

    uv run --env-file .env.local python smoke/repro.py --batch 5

Steps, each skipped when already done, so the same command resumes:
  1. prerequisites: Docker services up and healthy (starts them), Node >= 22.18,
     notes-pipeline dependencies (`npm ci` when missing)
  2. rca-bench run        the agent on every fault (default: the 33 held-out ones, 1 repeat)
  3. rca-bench baseline   heuristic, then single-call
  4. rca-bench score      (--price-as for free routes)
  5. rca-bench publish    -> bench/results/<name>.md + .json

LLM settings come from the environment like for `rca-bench run` (LLM_PROVIDER, keys, ...;
`uv run --env-file` loads a file). Exit 0 = published, 3 = paused (run the same command
again), 2 = cannot run. `uv run` syncs the Python workspace itself.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTES = ROOT / "apps" / "notes-pipeline"
RESULTS = ROOT / "bench" / "results"
DEFAULT_OUT = RESULTS / "raw" / "repro"
STATE = "repro.json"  # in the run directory: the results name chosen on the first call
EXIT_PAUSED = 3
MIN_NODE = (22, 18)
SERVICES = ("postgres", "redis")

Call = Callable[[Sequence[str]], int]
Output = Callable[[Sequence[str]], str]


class ReproError(Exception):
    pass


@dataclass(frozen=True)
class Options:
    faults: tuple[str, ...]
    repeats: int
    out: Path
    name: str
    batch: int | None
    price_as: str | None
    skip_single_call: bool


def held_out_faults() -> tuple[str, ...]:
    """Every catalog fault except the ones the agent prompt was tuned on, catalog order."""
    from rca_bench.scoring import TUNED_ON
    from rca_faults.catalog import load_catalog

    return tuple(f.id for f in load_catalog().faults if f.id not in TUNED_ON)


def node_version(text: str) -> tuple[int, int]:
    match = re.match(r"v?(\d+)\.(\d+)", text.strip())
    if match is None:
        raise ReproError(f"cannot read the Node version from {text!r}")
    return int(match[1]), int(match[2])


def tool(name: str, why: str) -> str:
    """The resolved path (on Windows e.g. npm.cmd, which a bare "npm" would not start)."""
    path = shutil.which(name)
    if path is None:
        raise ReproError(f"{name} is not on PATH ({why})")
    return path


def check_node(output: Output) -> None:
    node = tool("node", "needed by notes-pipeline; >= 22.18")
    found = node_version(output([node, "--version"]))
    if found < MIN_NODE:
        raise ReproError(f"Node {found[0]}.{found[1]} found; notes-pipeline needs >= 22.18")


def services_healthy(ps_output: str) -> bool:
    """`docker compose ps --format {{.Service}} {{.Health}}` lists every service healthy."""
    health = {}
    for line in ps_output.splitlines():
        parts = line.split()
        if parts:
            health[parts[0]] = parts[1] if len(parts) > 1 else ""
    return all(health.get(name) == "healthy" for name in SERVICES)


def ensure_services(call: Call, output: Output) -> None:
    docker = tool("docker", "Postgres and Redis run in docker compose")
    if services_healthy(output([docker, "compose", "ps", "--format", "{{.Service}} {{.Health}}"])):
        return
    if call([docker, "compose", "up", "-d", "--wait", *SERVICES]) != 0:
        raise ReproError("`docker compose up` failed: is Docker running?")


def ensure_node_modules(call: Call) -> None:
    if (NOTES / "node_modules" / ".package-lock.json").is_file():  # written when npm ci ends
        return
    npm = tool("npm", "installs notes-pipeline's dependencies")
    if call([npm, "ci", "--prefix", str(NOTES)]) != 0:
        raise ReproError("`npm ci` for notes-pipeline failed")


def bench(*args: str) -> list[str]:
    return [sys.executable, "-m", "rca_bench.cli", *args]


def steps(opts: Options) -> list[tuple[str, list[str]]]:
    batch = ["--batch", str(opts.batch)] if opts.batch else []
    out = str(opts.out)
    run = ["run", "--faults", ",".join(opts.faults), "--repeats", str(opts.repeats)]
    plan = [("agent", bench(*run, "--out", out, *batch))]
    plan.append(("heuristic", bench("baseline", out, "heuristic")))  # no LLM: never batched
    if not opts.skip_single_call:
        plan.append(("single-call", bench("baseline", out, "single-call", *batch)))
    price = ["--price-as", opts.price_as] if opts.price_as else []
    plan.append(("score", bench("score", out, *price)))
    plan.append(("publish", bench("publish", out, opts.name)))
    return plan


def resolve_name(out: Path, requested: str | None, today: str) -> str:
    """The results name is fixed on the first call and kept in the run directory, so a run
    resumed on another day still publishes under the same name."""
    state = out / STATE
    saved = json.loads(state.read_text(encoding="utf-8"))["name"] if state.exists() else None
    if saved is not None and requested not in (None, saved):
        raise ReproError(f"{out} publishes as {saved!r}; drop --name or use another --out")
    name = str(saved or requested or today)
    if saved is None:
        out.mkdir(parents=True, exist_ok=True)
        state.write_text(json.dumps({"name": name}) + "\n", encoding="utf-8")
    return name


def check_not_overwriting(out: Path, name: str) -> None:
    """Refuse to replace published results of a different run."""
    published = RESULTS / f"{name}.json"
    if not published.exists():
        return
    theirs = json.loads(published.read_text(encoding="utf-8"))["run"]["run_id"]
    ours = json.loads((out / "run.json").read_text(encoding="utf-8"))["run_id"]
    if theirs != ours:
        raise ReproError(f"{published} holds run {theirs}, not {ours}: use another --name")


def _failed(label: str, code: int, opts: Options) -> ReproError:
    hint = ""
    if label == "agent" and code == 2:
        hint = f" (if {opts.out} holds a run with other faults or settings, use another --out)"
    return ReproError(f"{label} failed (exit {code}){hint}")


def reproduce(opts: Options, call: Call, output: Output, say: Callable[[str], None]) -> int:
    check_node(output)
    ensure_services(call, output)
    ensure_node_modules(call)
    for label, argv in steps(opts):
        if label == "publish":
            check_not_overwriting(opts.out, opts.name)
        say(f"== {label}")
        code = call(argv)
        if code == EXIT_PAUSED:
            say(f"paused at {label}: run the same command again to continue")
            return EXIT_PAUSED
        if code != 0:
            raise _failed(label, code, opts)
    say(f"published bench/results/{opts.name}.md")
    return 0


def _call(argv: Sequence[str]) -> int:
    return subprocess.run(list(argv), cwd=ROOT, check=False).returncode  # noqa: S603


def _output(argv: Sequence[str]) -> str:
    proc = subprocess.run(  # noqa: S603 - fixed argv
        list(argv), cwd=ROOT, capture_output=True, text=True, check=False
    )
    return proc.stdout


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return value


def parse(argv: Sequence[str] | None, default_faults: Callable[[], tuple[str, ...]]) -> Options:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--faults", help="comma-separated ids (default: the held-out faults)")
    parser.add_argument("--repeats", type=_positive, default=1)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="run directory (resume)")
    parser.add_argument("--name", help="results file name (default: the first run's UTC date)")
    parser.add_argument("--batch", type=_positive, help="pause after N investigations")
    parser.add_argument("--price-as", metavar="MODEL", help="price free-route tokens as MODEL")
    parser.add_argument("--skip-single-call", action="store_true", help="no LLM baseline")
    args = parser.parse_args(argv)
    faults = tuple(f.strip() for f in args.faults.split(",") if f.strip()) if args.faults else ()
    out = args.out.resolve()
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    return Options(
        faults=faults or default_faults(),
        repeats=args.repeats,
        out=out,
        name=resolve_name(out, args.name, today),
        batch=args.batch,
        price_as=args.price_as,
        skip_single_call=args.skip_single_call,
    )


def main(argv: Sequence[str] | None = None) -> int:
    try:
        opts = parse(argv, held_out_faults)
        return reproduce(opts, _call, _output, lambda m: print(m, flush=True))
    except (ReproError, OSError, ValueError) as err:  # ValueError: invalid catalog
        print(f"repro: {err}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("repro: interrupted; run the same command again to continue", file=sys.stderr)
        return 130


if __name__ == "__main__":
    os.chdir(ROOT)
    sys.exit(main())
