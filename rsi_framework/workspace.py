"""Private candidate workspace shared by the worker's development tools."""

from __future__ import annotations

import base64
import os
import stat
import subprocess
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from .environment import environment_path

_ROOT = Path("/tmp/rsi-workspace")
_PATCH_LIMIT = 96 * 1024


@dataclass(slots=True)
class _Workspace:
    root: Path
    base_tree: str
    edits: deque[tuple[Path, bytes | None, bytes | None]] = field(default_factory=lambda: deque(maxlen=16))


_active: ContextVar[_Workspace | None] = ContextVar("rsi_workspace", default=None)


def _workspace() -> _Workspace:
    active = _active.get()
    if active is None:
        raise RuntimeError("This improvement has no candidate workspace.")
    return active


def workspace_root() -> Path:
    return _workspace().root


def workspace_path(path: str) -> Path:
    root = workspace_root()
    if path == ".":
        return root
    current = root
    for part in environment_path(path):
        current /= part
        if current.is_symlink():
            raise ValueError("Editor paths cannot contain symbolic links.")
    return current


def remember_edit(path: Path, before: bytes | None, after: bytes | None) -> None:
    _workspace().edits.append((path, before, after))


def undo_edit(path: Path) -> None:
    edits = _workspace().edits
    for index in range(len(edits) - 1, -1, -1):
        changed_path, before, after = edits[index]
        if changed_path == path:
            break
    else:
        raise ValueError("No editor change to undo for this path.")
    if not path.is_file() or after is None or path.stat().st_size != len(after) or path.read_bytes() != after:
        raise ValueError("The file has changed since the last editor operation.")
    if before is None:
        path.unlink()
    else:
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            try:
                handle.write(before)
                handle.close()
                temporary.chmod(stat.S_IMODE(path.stat().st_mode))
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
    del edits[index]


def _git(root: Path, *args: str, index: Path | None = None) -> bytes:
    env = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1",
               GIT_AUTHOR_NAME="RSI", GIT_COMMITTER_NAME="RSI",
               GIT_AUTHOR_EMAIL="rsi@localhost", GIT_COMMITTER_EMAIL="rsi@localhost",
               GIT_AUTHOR_DATE="2000-01-01T00:00:00Z", GIT_COMMITTER_DATE="2000-01-01T00:00:00Z")
    if index is not None:
        env["GIT_INDEX_FILE"] = str(index)
    result = subprocess.run(
        ["git", "-c", "core.quotepath=false", "-c", "core.autocrlf=false", *args],
        cwd=root, env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=5,
    )
    if result.returncode:
        detail = result.stderr[:4096].decode("utf-8", errors="replace").strip()
        raise ValueError(f"Workspace Git command failed: {detail}")
    return result.stdout


def workspace_patch() -> str:
    """Export changes to the candidate files as the existing Git proposal format."""
    state = _workspace()
    root = state.root
    # Top-level scratch files are outside the archived version, even if created by Bash.
    paths = [name for name in ("task.py", "improvement.py", "tools.json", "tools", "environment")
             if (root / name).exists() or (root / name).is_symlink()]
    tracked = set(_git(root, "ls-tree", "--name-only", state.base_tree).decode("utf-8").splitlines())
    paths = sorted(tracked.union(paths))
    with TemporaryDirectory(prefix="rsi-export-") as temporary:
        index = Path(temporary) / "index"
        _git(root, "read-tree", state.base_tree, index=index)
        _git(root, "add", "--all", "--force", "--", *paths, index=index)
        patch = _git(root, "diff", "--cached", "--binary", "--no-renames", "--no-ext-diff", "--no-textconv",
                     state.base_tree, "--", *paths, index=index)
    if len(patch) > _PATCH_LIMIT:
        raise ValueError("Workspace patch exceeds the worker response size limit.")
    return patch.decode("utf-8")


@contextmanager
def _install_workspace(files: dict[str, tuple[bool, str]] | None) -> Iterator[None]:
    if files is None:
        yield
        return
    _ROOT.mkdir(mode=0o700)
    for name, (executable, encoded) in files.items():
        path = _ROOT.joinpath(*environment_path(name))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(encoded, validate=True))
        if executable:
            path.chmod(0o755)
    _git(_ROOT, "init", "--quiet", "--initial-branch=workspace", "--template=")
    # The archive stores exact bytes, independently of a repository's checkout filters.
    info = _ROOT / ".git" / "info"
    info.mkdir(exist_ok=True)
    (info / "attributes").write_text("* -text -eol -filter -ident -working-tree-encoding\n", encoding="ascii")
    _git(_ROOT, "add", "--all", "--force")
    _git(_ROOT, "commit", "--quiet", "-m", "Parent version")
    tree = _git(_ROOT, "rev-parse", "HEAD^{tree}").decode("ascii").strip()
    token = _active.set(_Workspace(_ROOT, tree))
    try:
        yield
    finally:
        _active.reset(token)
