"""Command line for the fault catalog, the fixture repo and the injector.

rca-faults [--catalog PATH] validate           check the catalog against the repo; exit 1 if invalid
rca-faults [--catalog PATH] list [--json]      one line per fault
rca-faults fixture build                       (re)build the fixture repo + fault branches
rca-faults fixture checkout [FAULT_ID]         print a clean checkout to run from (main if no id)
rca-faults inject [FAULT_ID ...] [--repeats N] [--out DIR]
    run faults against a running collector + query API, write ground_truth.json;
    exit 1 if any run is invalid
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rca_faults import fixture
from rca_faults.apps import AppRunError
from rca_faults.catalog import CATALOG_FILE, REPO_ROOT, Catalog, CatalogError, load_catalog
from rca_faults.injector import GROUND_TRUTH, Injector, InjectorConfig, InjectorError
from rca_faults.mockllm import MockError
from rca_faults.traces import TraceError

_ERRORS = (CatalogError, fixture.FixtureError, InjectorError, AppRunError, MockError, TraceError)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rca-faults", description=__doc__.splitlines()[0])
    parser.add_argument("--catalog", type=Path, default=CATALOG_FILE, help="catalog YAML")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("validate", help="validate the catalog")
    listing = sub.add_parser("list", help="list the faults")
    listing.add_argument("--json", action="store_true", help="machine-readable output")
    fx = sub.add_parser("fixture", help="the generated fixture git repo")
    fx_sub = fx.add_subparsers(dest="fixture_command", required=True)
    fx_sub.add_parser("build", help="rebuild the fixture repo and fault branches")
    co = fx_sub.add_parser("checkout", help="print the path of a clean checkout")
    co.add_argument("fault_id", nargs="?", help="commit fault id (default: main)")
    inj = sub.add_parser("inject", help="run faults and write ground_truth.json")
    inj.add_argument("fault_ids", nargs="*", metavar="FAULT_ID", help="default: all faults")
    inj.add_argument("--repeats", type=int, default=1, help="runs per fault (default 1)")
    inj.add_argument("--out", type=Path, help="output dir (default bench/results/raw/inject-<utc>)")
    inj.add_argument(
        "--collector",
        default=os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:4318"),
        help="OTLP/HTTP endpoint the apps export to ($OTEL_EXPORTER_OTLP_ENDPOINT)",
    )
    inj.add_argument(
        "--query",
        default=os.environ.get("RCA_QUERY_URL", "http://127.0.0.1:8001"),
        help="query API base URL ($RCA_QUERY_URL)",
    )
    inj.add_argument(
        "--database-url",
        default=os.environ.get("DATABASE_URL"),
        help="postgresql:// URL the apps use ($DATABASE_URL)",
    )
    inj.add_argument(
        "--redis-url",
        default=os.environ.get("REDIS_URL"),
        help="the collector's Redis ($REDIS_URL): wait until the worker drained each trace",
    )
    inj.add_argument(
        "--stream",
        default=os.environ.get("OTLP_STREAM", "rca:otlp"),
        help="the collector's stream ($OTLP_STREAM, default rca:otlp)",
    )
    return parser


def _summary(catalog: Catalog) -> str:
    faults = catalog.faults
    by_app = Counter(f.app for f in faults)
    apps = ", ".join(f"{app} {n}" for app, n in sorted(by_app.items()))
    silent = sum(f.silent for f in faults)
    decoys = sum(bool(f.decoys) for f in faults)
    return f"{len(faults)} faults ({apps}); {silent} silent, {decoys} with decoys"


def _list(catalog: Catalog, as_json: bool) -> str:
    if as_json:
        rows = [f.model_dump(mode="json", exclude_defaults=True) for f in catalog.faults]
        return json.dumps(rows, indent=2, ensure_ascii=False)
    lines = []
    for f in catalog.faults:
        flags = "".join(("S" if f.silent else "-", "D" if f.decoys else "-"))
        lines.append(f"{f.id:<36} {f.app:<15} {f.category:<20} {f.outcome:<13} {flags}  {f.title}")
    return "\n".join(lines)


def _build_summary(manifest: fixture.Manifest) -> str:
    note = "  (snapshot had uncommitted changes)" if manifest.source_dirty else ""
    lines = [f"main  {manifest.main}{note}"]
    for _, entry in sorted(manifest.faults.items()):
        lines.append(f"{entry.branch}  fault commit {entry.fault_commit}")
    return "\n".join(lines)


def _fixture(args: argparse.Namespace, catalog: Catalog) -> str:
    if args.fixture_command == "build":
        return _build_summary(fixture.build(catalog))
    return str(fixture.checkout(args.fault_id))


def _inject(args: argparse.Namespace, catalog: Catalog) -> tuple[str, bool]:
    if not args.database_url:
        raise InjectorError("set DATABASE_URL or pass --database-url (a postgresql:// URL)")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = args.out or REPO_ROOT / "bench" / "results" / "raw" / f"inject-{stamp}"
    config = InjectorConfig(
        collector_url=args.collector,
        query_url=args.query,
        database_url=args.database_url,
        out_dir=out,
        repeats=args.repeats,
        redis_url=args.redis_url,
        stream=args.stream if args.redis_url else None,
    )
    data: dict[str, Any] = Injector(catalog, config).run(args.fault_ids or None)
    s = data["summary"]
    text = (
        f"{s['faults']} faults, {s['runs']} runs: {s['valid_runs']} valid, "
        f"{s['reproducible_faults']} faults valid in every repeat\n{out / GROUND_TRUTH}"
    )
    if s["invalid_faults"]:
        text += f"\ninvalid: {', '.join(s['invalid_faults'])}"
    return text, not s["invalid_faults"]


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    ok = True
    try:
        catalog = load_catalog(args.catalog)
        if args.command == "validate":
            out = f"OK: {_summary(catalog)}"
        elif args.command == "list":
            out = _list(catalog, args.json)
        elif args.command == "fixture":
            out = _fixture(args, catalog)
        else:
            out, ok = _inject(args, catalog)
    except _ERRORS as err:
        print(f"rca-faults: {err}", file=sys.stderr)
        sys.exit(1)
    print(out)
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
