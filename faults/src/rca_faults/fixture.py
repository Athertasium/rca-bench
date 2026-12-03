"""The fixture repo: a generated git repo holding only the target apps (faults/fixture.yaml).

    build()     snapshot the apps into a private origin repo: `main` = the spec's history,
                plus one `fault/<id>` branch per commit fault (faults/commits/<id>.patch
                via `git am`). Writes a manifest with every fault commit's SHA.
    checkout()  a fresh, standalone clone to run an app from: main (healthy runs and
                env/mock faults) or one fault branch, renamed to `main`. The clone has no
                remote, no reflog, no other branches and a neutral directory name, so the
                RCA agent's git tools see one linear history and nothing about other faults.
                node_modules are linked in from this repo.

Apps compute `code.file.path` and `vcs.ref.head.revision` from where their source files
sit, so running from a checkout makes spans point into it. Python apps need
`PYTHONPATH=<checkout>/apps/<app>/src` (it shadows the editable install).

Everything lives in the work dir ($RCA_FIXTURE_DIR, default faults/.work, gitignored).
Benchmarks should set it outside this repo: absolute paths show up in stack traces.
Git runs with global/system config and excludes ignored, so SHAs are stable. Not safe
for concurrent use: build/checkout from one process at a time.
"""

from __future__ import annotations

import contextlib
import fnmatch
import hashlib
import json
import os
import shutil
import subprocess
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rca_faults.catalog import COMMITS_DIR, REPO_ROOT, Catalog, FaultSpec
from rca_faults.fixture_spec import FixtureError, FixtureSpec, load_spec

__all__ = [
    "FixtureError",
    "Manifest",
    "build",
    "checkout",
    "discard_checkouts",
    "load_manifest",
    "work_dir",
]

FIXTURE = "fixture"  # the private origin (never handed to an app or the agent)
CHECKOUTS = "checkouts"
MANIFEST = "fixture.json"


def work_dir() -> Path:
    return Path(os.environ.get("RCA_FIXTURE_DIR") or REPO_ROOT / "faults" / ".work")


# --- manifest ----------------------------------------------------------------------------


@dataclass(frozen=True)
class FaultBranch:
    branch: str
    fault_commit: str  # the commit that injects the fault (first commit of the patch)
    head: str  # branch tip (== fault_commit unless the patch adds noise commits after it)


@dataclass(frozen=True)
class Manifest:
    source_head: str  # this repo's HEAD when the snapshot was taken
    source_dirty: bool  # included paths had uncommitted changes (SHAs not reproducible)
    main: str
    faults: Mapping[str, FaultBranch]

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True) + "\n"

    @classmethod
    def from_json(cls, text: str) -> Manifest:
        data: dict[str, Any] = json.loads(text)
        faults = {k: FaultBranch(**v) for k, v in data.pop("faults").items()}
        return cls(faults=faults, **data)


def load_manifest(work: Path | None = None) -> Manifest:
    path = (work or work_dir()) / MANIFEST
    try:
        return Manifest.from_json(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FixtureError(f"no fixture in {path.parent}; run `rca-faults fixture build`") from None
    except (OSError, ValueError, TypeError, KeyError) as err:
        raise FixtureError(f"unreadable fixture manifest {path}: {err}") from err


# --- git ---------------------------------------------------------------------------------


def _isolated_env(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """No user/system config or global excludes, no inherited repo: same result anywhere."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env |= {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", "GIT_TERMINAL_PROMPT": "0"}
    config = {
        "core.excludesFile": os.devnull,
        "core.autocrlf": "false",
        "core.hooksPath": os.devnull,
    }
    env["GIT_CONFIG_COUNT"] = str(len(config))
    for i, (key, value) in enumerate(config.items()):
        env |= {f"GIT_CONFIG_KEY_{i}": key, f"GIT_CONFIG_VALUE_{i}": value}
    return env | dict(extra or {})


def git(cwd: Path, *args: str, env: Mapping[str, str] | None = None) -> str:
    """Run git with isolated config; return stdout; FixtureError on failure."""
    try:
        out = subprocess.run(  # noqa: S603 - argv list, no shell
            ["git", *args],  # noqa: S607 - fixed argv, git from PATH
            cwd=cwd,
            env=env if env is not None else _isolated_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
            check=True,
        )
    except subprocess.CalledProcessError as err:
        detail = (err.stderr or err.stdout or "").strip()
        raise FixtureError(f"git {' '.join(args)} failed in {cwd}: {detail}") from err
    except (OSError, subprocess.SubprocessError) as err:
        raise FixtureError(f"git {' '.join(args)} failed in {cwd}: {err}") from err
    return out.stdout


# --- build -------------------------------------------------------------------------------


def _normalized(data: bytes) -> bytes:
    """Text files with LF endings, as git stores them here (`* text=auto eol=lf`): an
    editor may leave CRLF in the working tree, which must not change the fixture SHAs."""
    return data if b"\0" in data[:8000] else data.replace(b"\r\n", b"\n")


def snapshot(spec: FixtureSpec, root: Path = REPO_ROOT) -> dict[str, bytes]:
    """Repo-relative path -> content, for every included file git would track."""
    listed = git(root, "ls-files", "-z", "-co", "--exclude-standard", "--", *spec.include)
    files: dict[str, bytes] = {}
    for rel in sorted(set(filter(None, listed.split("\0")))):
        if any(fnmatch.fnmatchcase(rel, pattern) for pattern in spec.exclude):
            continue
        source = root / rel
        if source.is_file() and not source.is_symlink():  # tracked-but-deleted files drop out
            files[rel] = _normalized(source.read_bytes())
    if not files:
        raise FixtureError(f"nothing to snapshot under {', '.join(spec.include)}")
    leaks = spec.leaks(files)
    if leaks:
        shown = "\n".join(f"  {hit}" for hit in leaks[:20])
        more = f"\n  … {len(leaks) - 20} more" if len(leaks) > 20 else ""
        raise FixtureError(f"forbidden text in the fixture snapshot:\n{shown}{more}")
    return files


def _assign(spec: FixtureSpec, paths: Sequence[str]) -> list[list[str]]:
    """Files per history commit: each goes to the first commit whose paths own it."""
    groups: list[list[str]] = [[] for _ in spec.history]
    for path in paths:
        owner = next((i for i, c in enumerate(spec.history) if c.owns(path)), None)
        if owner is None:
            raise FixtureError(f"no history commit owns {path}")
        groups[owner].append(path)
    for commit, group in zip(spec.history, groups, strict=True):
        if not group:
            raise FixtureError(f"history commit {commit.message!r} has no files")
    return groups


def _commit_faults(catalog: Catalog) -> list[FaultSpec]:
    return sorted((f for f in catalog.faults if f.mechanism.commit), key=lambda f: f.id)


def _check_fault_commit(repo: Path, fault: FaultSpec, sha: str) -> None:
    fault_time = int(git(repo, "log", "-1", "--format=%at", sha))
    if fault_time <= int(git(repo, "log", "-1", "--format=%at", "main")):
        raise FixtureError(f"{fault.id}: fault commit must be dated after fixture main")
    diff = git(repo, "diff-tree", "-z", "--no-commit-id", "--name-only", "-r", sha)
    touched = set(filter(None, diff.split("\0")))
    for culprit in fault.culprits:
        if culprit.commit == "fault" and culprit.file and culprit.file not in touched:
            raise FixtureError(f"{fault.id}: fault commit does not touch culprit {culprit.file}")


def _apply_fault(
    repo: Path, fault: FaultSpec, patch: Path, committer: dict[str, str]
) -> FaultBranch:
    branch = f"fault/{fault.id}"
    if not patch.is_file():
        raise FixtureError(f"{fault.id}: missing patch {patch}")
    git(repo, "checkout", "-q", "-b", branch, "main")
    am = ("am", "-q", "--3way", "--committer-date-is-author-date", str(patch))
    try:
        git(repo, *am, env=_isolated_env(committer))
    except FixtureError as err:  # no `am --abort`: build() discards the half-built repo
        raise FixtureError(f"{fault.id}: patch does not apply to fixture main: {err}") from err
    commits = git(repo, "rev-list", "--reverse", f"main..{branch}").split()
    if not commits:
        raise FixtureError(f"{fault.id}: patch adds no commits")
    _check_fault_commit(repo, fault, commits[0])
    git(repo, "checkout", "-q", "main")
    return FaultBranch(branch=branch, fault_commit=commits[0], head=commits[-1])


def _create(
    tmp: Path, spec: FixtureSpec, catalog: Catalog, root: Path
) -> tuple[str, dict[str, FaultBranch]]:
    contents = {k: v.encode("utf-8") for k, v in spec.root_files.items()} | snapshot(spec, root)
    committer = {
        "GIT_COMMITTER_NAME": spec.committer.name,
        "GIT_COMMITTER_EMAIL": spec.committer.email,
    }
    git(root, "init", "-q", "-b", "main", str(tmp))
    for commit, group in zip(spec.history, _assign(spec, sorted(contents)), strict=True):
        for rel in group:
            dest = tmp / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(contents[rel])
        git(tmp, "add", "-A")
        env = _isolated_env(committer | commit.git_env())
        git(tmp, "commit", "-q", "-m", commit.message, env=env)
    main = git(tmp, "rev-parse", "HEAD").strip()
    branches = {
        f.id: _apply_fault(tmp, f, root / COMMITS_DIR / f"{f.id}.patch", committer)
        for f in _commit_faults(catalog)
    }
    return main, branches


def build(
    catalog: Catalog,
    spec: FixtureSpec | None = None,
    root: Path = REPO_ROOT,
    work: Path | None = None,
) -> Manifest:
    """(Re)build the fixture under `work`; replaces any previous fixture and checkouts."""
    spec = spec or load_spec()
    work = work or work_dir()
    work.mkdir(parents=True, exist_ok=True)
    tmp = work / f"{FIXTURE}.tmp-{uuid.uuid4().hex[:8]}"
    try:
        main, branches = _create(tmp, spec, catalog, root)
        (work / MANIFEST).unlink(missing_ok=True)  # no manifest while the old tree goes away
        _discard(work / CHECKOUTS, work)
        _discard(work / FIXTURE, work)
        tmp.rename(work / FIXTURE)
    finally:
        with contextlib.suppress(OSError, FixtureError):  # never mask the real error
            _discard(tmp, work)
    dirty = git(root, "status", "--porcelain", "--", *spec.include)
    manifest = Manifest(
        source_head=git(root, "rev-parse", "HEAD").strip(),
        source_dirty=bool(dirty.strip()),
        main=main,
        faults=branches,
    )
    (work / MANIFEST).write_text(manifest.to_json(), encoding="utf-8", newline="\n")
    return manifest


# --- deleting trees that contain links ----------------------------------------------------


def _is_link(path: str | Path) -> bool:
    return os.path.islink(path) or os.path.isjunction(path)


def _unlink_links(directory: Path) -> None:
    """Remove every symlink/junction below `directory` (the links, never their targets)."""
    with os.scandir(directory) as entries:
        for entry in entries:
            if _is_link(entry.path):
                if os.path.isjunction(entry.path):
                    os.rmdir(entry.path)
                else:
                    os.unlink(entry.path)
            elif entry.is_dir(follow_symlinks=False):
                _unlink_links(Path(entry.path))


def _discard(path: Path, work: Path) -> None:
    """Delete a tree inside `work`, unlinking all links first so nothing outside is touched."""
    if not path.exists() and not _is_link(path):
        return
    resolved_work = work.resolve()
    if _is_link(path) or not path.resolve().is_relative_to(resolved_work):
        raise FixtureError(f"refusing to delete {path}: not a directory inside {work}")
    if path.resolve() == resolved_work:
        raise FixtureError(f"refusing to delete the work dir {work}")
    _unlink_links(path)

    def _writable(func: Any, target: str, _exc: BaseException) -> None:
        os.chmod(target, 0o700)  # git objects are read-only on Windows
        func(target)

    shutil.rmtree(path, onexc=_writable)


def discard_checkouts(work: Path) -> None:
    """Delete every checkout under `work` (links are removed, never followed)."""
    _discard(work / CHECKOUTS, work)


# --- checkout ----------------------------------------------------------------------------


def _link_node_modules(tree: Path, spec: FixtureSpec, root: Path) -> None:
    for app in spec.include:
        source, link = root / app / "node_modules", tree / app / "node_modules"
        if not source.is_dir() or not link.parent.is_dir():
            continue
        try:
            if os.name == "nt":
                import _winapi  # junctions need no admin rights, unlike symlinks

                _winapi.CreateJunction(str(source), str(link))
            else:
                link.symlink_to(source, target_is_directory=True)
        except OSError as err:
            raise FixtureError(f"cannot link {link} -> {source}: {err}") from err


def _standalone_clone(origin: Path, ref: str, dest: Path, expected: str) -> None:
    """A one-branch clone of `ref` named main, with no trace of the origin or its refs."""
    git(origin, "clone", "-q", "--no-local", "--single-branch", "--no-tags",
        "--branch", ref, str(origin), str(dest))  # fmt: skip
    if ref != "main":
        git(dest, "branch", "-q", "-m", "main")
    git(dest, "remote", "remove", "origin")
    git(dest, "reflog", "expire", "--expire=now", "--expire-unreachable=now", "--all")
    refs = git(dest, "for-each-ref", "--format=%(refname)").split()
    head = git(dest, "rev-parse", "HEAD").strip()
    if refs != ["refs/heads/main"] or head != expected:
        raise FixtureError(f"unexpected clone of {ref}: refs {refs}, HEAD {head}")


def checkout(
    fault_id: str | None = None,
    spec: FixtureSpec | None = None,
    root: Path = REPO_ROOT,
    work: Path | None = None,
) -> Path:
    """A fresh standalone checkout of main, or of a commit fault's branch (always recreated)."""
    spec = spec or load_spec()
    work = work or work_dir()
    manifest = load_manifest(work)
    if fault_id is None:
        ref, expected = "main", manifest.main
    elif fault_id in manifest.faults:
        entry = manifest.faults[fault_id]
        ref, expected = entry.branch, entry.head
    else:
        raise FixtureError(f"{fault_id!r} has no fault branch (only commit faults do); use main")
    name = hashlib.sha256(ref.encode()).hexdigest()[:12]  # neutral: no fault id in paths
    dest = work / CHECKOUTS / name / "lumen-services"
    _discard(dest.parent, work)
    dest.parent.mkdir(parents=True)
    _standalone_clone(work / FIXTURE, ref, dest, expected)
    _link_node_modules(dest, spec, root)
    return dest
