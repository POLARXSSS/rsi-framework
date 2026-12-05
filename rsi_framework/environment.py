"""Snapshot and explicitly start the files of an archived host environment.

For a host change, edit the versioned files under `environment/` in the
candidate workspace. A host change takes effect when the caller launches
the archived candidate with `launch_environment`.
"""

from __future__ import annotations

import os
import stat
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, IO
from unicodedata import normalize

if TYPE_CHECKING:
    from .git_store import ArchivedVersion

_DEVICE_NAMES = frozenset({
    "CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$",
    *(f"{prefix}{digit}" for prefix in ("COM", "LPT") for digit in "123456789¹²³"),
})
_INVALID_NAME_CHARS = frozenset('<>:"\\|?*')
_PYTHON_PATH_VARIABLES = ("PYTHONPATH", "PYTHONHOME", "PYTHONSAFEPATH")


def environment_path(path: str) -> tuple[str, ...]:
    """Validate a repository-relative path that can be materialized on any host."""
    if not isinstance(path, str) or not path:
        raise ValueError("Environment paths must be nonempty strings.")
    try:
        path.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"Environment path is not valid UTF-8: {path!r}.") from exc
    parts = tuple(path.split("/"))
    for part in parts:
        if (
            not part or part in (".", "..") or part.casefold() == ".git"
            or part.endswith((" ", "."))
            or part.split(".", 1)[0].rstrip(" ").upper() in _DEVICE_NAMES
            or any(character in _INVALID_NAME_CHARS or ord(character) < 32 for character in part)
        ):
            raise ValueError(f"Invalid environment path: {path!r}.")
    return parts


def _check_paths(paths: Sequence[str]) -> dict[str, tuple[str, ...]]:
    files: dict[str, tuple[str, ...]] = {}
    used: dict[tuple[str, ...], tuple[tuple[str, ...], bool]] = {}
    for path in paths:
        parts = environment_path(path)
        folded = tuple(normalize("NFC", part).casefold() for part in parts)
        for end in range(1, len(parts) + 1):
            entry = (parts[:end], end == len(parts))
            if used.setdefault(folded[:end], entry) != entry:
                raise ValueError(f"Environment paths collide at: {'/'.join(parts[:end])!r}.")
        files[path] = parts
    return files


def _is_link(info: os.stat_result) -> bool:
    reparse_point = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & reparse_point)


def read_environment(directory: str | Path) -> dict[str, bytes]:
    """Read regular files from the caller's explicit import directory."""
    root = Path(directory)
    root_info = root.lstat()
    if _is_link(root_info) or not stat.S_ISDIR(root_info.st_mode):
        raise ValueError("The environment source must be an ordinary directory.")
    files: dict[str, bytes] = {}

    def read_directory(current: Path) -> None:
        for child in sorted(current.iterdir()):
            if child.name.casefold() == ".git":
                continue
            relative = child.relative_to(root).as_posix()
            environment_path(relative)
            info = child.lstat()
            if _is_link(info):
                raise ValueError(f"Environment source contains a link: {relative!r}.")
            if stat.S_ISDIR(info.st_mode):
                read_directory(child)
            elif stat.S_ISREG(info.st_mode):
                files[relative] = child.read_bytes()
            else:
                raise ValueError(f"Environment source must contain regular files: {relative!r}.")

    read_directory(root)
    _check_paths(tuple(files))
    return files


def materialize_environment(version: ArchivedVersion, destination: str | Path) -> Path:
    """Write exactly the archived files to a new or empty directory."""
    files = dict(version.environment)
    paths = _check_paths(tuple(files))
    executables = set(version.environment_executable)
    if not executables <= files.keys():
        raise ValueError("Executable paths must belong to the archived environment.")
    if any(not isinstance(content, bytes) for content in files.values()):
        raise ValueError("Archived environment files must contain bytes.")

    destination = Path(destination).absolute()
    created_directories: list[Path] = []
    created_files: list[Path] = []
    prepared_directories: set[Path] = set()
    try:
        try:
            info = destination.lstat()
        except FileNotFoundError:
            destination.mkdir(mode=0o700)
            created_directories.append(destination)
        else:
            if _is_link(info) or not stat.S_ISDIR(info.st_mode) or any(destination.iterdir()):
                raise ValueError("The materialization directory must be new or empty.")

        for name, parts in paths.items():
            parent = destination
            for part in parts[:-1]:
                parent /= part
                if parent not in prepared_directories:
                    parent.mkdir(mode=0o700)
                    created_directories.append(parent)
                    prepared_directories.add(parent)
            output = parent / parts[-1]
            with output.open("xb") as handle:
                created_files.append(output)
                handle.write(files[name])
                if name in executables and os.name != "nt":
                    mode = stat.S_IMODE(os.fstat(handle.fileno()).st_mode)
                    os.fchmod(handle.fileno(), mode | 0o111)
    except (OSError, ValueError):
        for file in reversed(created_files):
            file.unlink()
        for directory in reversed(created_directories):
            directory.rmdir()
        raise
    return destination


def launch_environment(
    version: ArchivedVersion,
    destination: str | Path,
    command: Sequence[str | Path],
    *,
    env: Mapping[str, str] | None = None,
    stdin: int | IO[bytes] | None = None,
    stdout: int | IO[bytes] | None = None,
    stderr: int | IO[bytes] | None = None,
) -> subprocess.Popen[bytes]:
    """Start a caller-chosen process from a freshly materialized candidate."""
    if isinstance(command, (str, bytes)) or not command:
        raise ValueError("Provide the program and arguments as a nonempty sequence.")
    args = [os.fspath(part) for part in command]
    if not args[0] or any(not isinstance(arg, str) or "\0" in arg for arg in args):
        raise ValueError("The program name and arguments must be valid process arguments.")
    program = Path(args[0])
    if not program.is_absolute() and (program.drive or ".." in program.parts):
        raise ValueError("Use an executable on PATH, an absolute path, or a path inside the candidate.")

    root = materialize_environment(version, destination)
    if not program.is_absolute() and (isinstance(command[0], Path) or "/" in args[0] or "\\" in args[0]):
        args[0] = str(root / program)
    child_environment = {
        name: value for name, value in (os.environ if env is None else env).items()
        if name.upper() not in _PYTHON_PATH_VARIABLES
    }
    child_environment["RSI_HOST_COMMIT"] = version.commit
    return subprocess.Popen(
        args, cwd=root, env=child_environment, stdin=stdin, stdout=stdout, stderr=stderr,
    )
