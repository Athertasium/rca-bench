"""Command line for the fault catalog and the fixture repo.

rca-faults [--catalog PATH] validate           check the catalog against the repo; exit 1 if invalid
rca-faults [--catalog PATH] list [--json]      one line per fault
rca-faults fixture build                       (re)build faults/.work/fixture + fault branches
rca-faults fixture checkout [FAULT_ID]         print a clean checkout to run from (main if no id)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from rca_faults import fixture
from rca_faults.catalog import CATALOG_FILE, Catalog, CatalogError, load_catalog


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


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    try:
        catalog = load_catalog(args.catalog)
        if args.command == "validate":
            out = f"OK: {_summary(catalog)}"
        elif args.command == "list":
            out = _list(catalog, args.json)
        else:
            out = _fixture(args, catalog)
    except (CatalogError, fixture.FixtureError) as err:
        print(f"rca-faults: {err}", file=sys.stderr)
        sys.exit(1)
    print(out)


if __name__ == "__main__":
    main()
