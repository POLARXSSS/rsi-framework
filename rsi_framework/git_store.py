"""Persist and restore agent strategy revisions in a dedicated Git archive."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType
from unicodedata import normalize

from .core import AgentVersion, PatchProposal, Proposal, StrategyProposal, StrategyRef
from .environment import environment_path
from .tools import ToolRegistry

_REF_PREFIX = "refs/heads/rsi/"
_VERSION_ID = re.compile(r"[0-9a-f]{64}")
_STRATEGY_PATHS = frozenset({b"task.py", b"improvement.py"})
_TOOL_MANIFEST = b"tools.json"
_TOOL_PATH = re.compile(rb"tools/([a-z][a-z0-9_]{0,63})\.py")
_ENVIRONMENT_PREFIX = b"environment/"
_REGULAR_MODE = b"100644"
_EXECUTABLE_MODE = b"100755"
_REPOSITORY_ENV = (
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_COMMON_DIR",
    "GIT_DIR",
    "GIT_INDEX_FILE",
    "GIT_NAMESPACE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_QUARANTINE_PATH",
    "GIT_WORK_TREE",
)


class GitVersionError(RuntimeError):
    """A Git command failed or the persisted version is inconsistent."""


class PatchRejectedError(ValueError):
    """The proposed diff cannot be applied within the candidate's editable files."""


@dataclass(frozen=True, slots=True)
class StrategySource:
    name: str
    source: str

    @property
    def reference(self) -> StrategyRef:
        revision = hashlib.sha256(self.source.encode("utf-8")).hexdigest()
        return StrategyRef(self.name, revision)


@dataclass(frozen=True, slots=True)
class ArchivedVersion:
    version: AgentVersion
    commit: str
    task_source: StrategySource
    improvement_source: StrategySource
    rationale: str | None
    tools: ToolRegistry = field(default_factory=ToolRegistry)
    environment: Mapping[str, bytes] = field(default_factory=lambda: MappingProxyType({}))
    environment_executable: frozenset[str] = frozenset()


def _run_git(*args: str, data: bytes | None = None) -> subprocess.CompletedProcess[bytes]:
    env = os.environ.copy()
    for name in _REPOSITORY_ENV:
        env.pop(name, None)
    env.update(
        LC_ALL="C",
        GIT_AUTHOR_NAME="RSI Framework",
        GIT_AUTHOR_EMAIL="rsi-framework@localhost",
        GIT_COMMITTER_NAME="RSI Framework",
        GIT_COMMITTER_EMAIL="rsi-framework@localhost",
    )
    try:
        return subprocess.run(
            ["git", "--no-replace-objects", *args],
            input=data,
            capture_output=True,
            env=env,
            check=False,
        )
    except FileNotFoundError as exc:
        raise GitVersionError("Git was not found on PATH.") from exc


def _git_output(result: subprocess.CompletedProcess[bytes]) -> bytes:
    if result.returncode:
        message = result.stderr.decode("utf-8", errors="replace").strip()
        raise GitVersionError(message or f"Git exited with code {result.returncode}.")
    return result.stdout


class GitVersionStore:
    """Store one reachable Git commit per framework version without a checkout."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory).resolve()
        if self._git("rev-parse", "--is-bare-repository").strip() != b"true":
            raise GitVersionError("The version store must be a bare Git repository.")

    @classmethod
    def initialize(cls, directory: str | Path) -> GitVersionStore:
        path = Path(directory).resolve()
        if path.exists() and (not path.is_dir() or any(path.iterdir())):
            raise ValueError("Initialize the version store in a new or empty directory.")
        _git_output(_run_git("init", "--bare", "--template=", "--", str(path)))
        return cls(path)

    def create_root(
        self,
        task_source: StrategySource,
        improvement_source: StrategySource,
        *,
        tools: ToolRegistry | None = None,
        environment: Mapping[str, bytes] | None = None,
        environment_executable: Iterable[str] = (),
    ) -> ArchivedVersion:
        registry = None
        if tools is not None:
            if not isinstance(tools, ToolRegistry):
                raise TypeError("Root tools must be a ToolRegistry.")
            registry = ToolRegistry.from_files(tools.manifest_text, tools.sources)
            if registry.revision != tools.revision:
                raise ValueError("Root tool registry does not match its declared revision.")
        files = dict(environment) if environment is not None else {}
        executable = frozenset(environment_executable)
        version = AgentVersion(
            task_source.reference, improvement_source.reference,
            tools_revision=registry.revision if registry is not None else None,
            environment_revision=_environment_revision(files, executable),
        )
        return self._save(
            version, task_source, improvement_source, None, None,
            tools=registry, environment=files, environment_executable=executable,
        )

    def create_child(
        self,
        proposal: StrategyProposal,
        *,
        task_source: StrategySource | None = None,
        improvement_source: StrategySource | None = None,
        on_prepared: Callable[[AgentVersion], None] | None = None,
    ) -> ArchivedVersion:
        parent = self.load(proposal.parent_id)
        tools = parent.tools
        environment = parent.environment
        executable = parent.environment_executable
        if isinstance(proposal, PatchProposal):
            if task_source is not None or improvement_source is not None:
                raise ValueError("Supply a patch or replacement sources, not both.")
            task_source, improvement_source, tools, environment, executable = _apply_strategy_patch(parent, proposal)
            child = AgentVersion(
                task_source.reference, improvement_source.reference, proposal.parent_id, tools.revision,
                _environment_revision(environment, executable),
            )
        else:
            child = parent.version.derive(proposal)
        task = parent.task_source if task_source is None else task_source
        improvement = parent.improvement_source if improvement_source is None else improvement_source
        _check_strategy_syntax(task, improvement)
        return self._save(
            child,
            task,
            improvement,
            proposal.rationale,
            parent.commit,
            tools=tools,
            environment=environment,
            environment_executable=executable,
            on_prepared=on_prepared,
        )

    def check_patch(self, proposal: PatchProposal) -> None:
        """Apply a patch to a temporary index without creating a version."""
        task, improvement, _, _, _ = _apply_strategy_patch(self.load(proposal.parent_id), proposal)
        _check_strategy_syntax(task, improvement)

    def load(self, version_id: str) -> ArchivedVersion:
        commit = self._find_commit(version_id)
        if commit is None:
            raise KeyError(f"Unknown agent version: {version_id}")
        return self._read(version_id, commit)

    def list_version_ids(self) -> tuple[str, ...]:
        refs = self._git("for-each-ref", "--format=%(refname)", _REF_PREFIX).decode("utf-8")
        names = (ref.removeprefix(_REF_PREFIX) for ref in refs.splitlines())
        return tuple(name for name in names if _VERSION_ID.fullmatch(name))

    def _save(
        self,
        version: AgentVersion,
        task_source: StrategySource,
        improvement_source: StrategySource,
        rationale: str | None,
        parent_commit: str | None,
        *,
        tools: ToolRegistry | None = None,
        environment: Mapping[str, bytes],
        environment_executable: frozenset[str],
        on_prepared: Callable[[AgentVersion], None] | None = None,
    ) -> ArchivedVersion:
        if task_source.reference != version.task_strategy:
            raise ValueError("Task strategy source does not match the proposed revision.")
        if improvement_source.reference != version.improvement_strategy:
            raise ValueError("Improvement strategy source does not match the proposed revision.")
        registry = ToolRegistry() if tools is None else tools
        if registry.revision != version.tools_revision:
            raise ValueError("Tool registry does not match the proposed revision.")
        if _environment_revision(environment, environment_executable) != version.environment_revision:
            raise ValueError("Environment files do not match the proposed revision.")

        if on_prepared is not None:
            on_prepared(version)
        with self._write_lock():
            return self._write_version(
                version, task_source, improvement_source, rationale, parent_commit, registry,
                environment, environment_executable,
            )

    @contextmanager
    def _write_lock(self) -> Iterator[None]:
        if os.name != "nt":
            yield
            return

        # Git for Windows can reject simultaneous writes to the same loose object.
        import msvcrt

        with (self.directory / "rsi-write.lock").open("a+b") as lock:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)

    def _write_version(
        self,
        version: AgentVersion,
        task_source: StrategySource,
        improvement_source: StrategySource,
        rationale: str | None,
        parent_commit: str | None,
        tools: ToolRegistry,
        environment: Mapping[str, bytes],
        environment_executable: frozenset[str],
    ) -> ArchivedVersion:
        version_id = version.version_id
        existing = self._find_commit(version_id)
        if existing is not None:
            return self._read(version_id, existing)

        version_data = asdict(version)
        if version.tools_revision is None:
            version_data.pop("tools_revision")
        if version.environment_revision is None:
            version_data.pop("environment_revision")
        manifest = {
            "schema": 1,
            "version_id": version_id,
            "version": version_data,
            "proposal_rationale": rationale,
        }
        manifest_json = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
        files = _editable_files(task_source, improvement_source, tools, environment, environment_executable)
        files["version.json"] = (_REGULAR_MODE, manifest_json.encode("utf-8"))
        tree = self._write_tree(files)

        args = ["commit-tree", "--no-gpg-sign", tree, "-m", f"RSI version {version_id}"]
        if parent_commit is not None:
            args.extend(("-p", parent_commit))
        commit = self._git(*args).decode("ascii").strip()
        try:
            self._git("update-ref", self._ref(version_id), commit, "")
        except GitVersionError:
            existing = self._find_commit(version_id)
            if existing is None:
                raise
            return self._read(version_id, existing)
        return ArchivedVersion(
            version, commit, task_source, improvement_source, rationale, tools,
            MappingProxyType(dict(environment)), environment_executable,
        )

    def _write_tree(self, files: dict[str, tuple[bytes, bytes]]) -> str:
        entries = []
        directories: dict[str, dict[str, tuple[bytes, bytes]]] = {}
        for path, (mode, content) in files.items():
            name, separator, remaining = path.partition("/")
            if separator:
                directories.setdefault(name, {})[remaining] = (mode, content)
            else:
                blob = self._git("hash-object", "-w", "--stdin", data=content).strip()
                entries.append(mode + b" blob " + blob + b"\t" + name.encode("utf-8") + b"\0")
        for name, subtree in directories.items():
            tree = self._write_tree(subtree).encode("ascii")
            entries.append(b"040000 tree " + tree + b"\t" + name.encode("utf-8") + b"\0")
        return self._git("mktree", "-z", data=b"".join(entries)).decode("ascii").strip()

    def _read(self, version_id: str, commit: str) -> ArchivedVersion:
        manifest_bytes = self._git("cat-file", "blob", f"{commit}:version.json")
        try:
            manifest = json.loads(manifest_bytes)
            if manifest["schema"] != 1 or manifest["version_id"] != version_id:
                raise ValueError("Unexpected manifest schema or version ID.")
            values = manifest["version"]
            version = AgentVersion(
                StrategyRef(**values["task_strategy"]),
                StrategyRef(**values["improvement_strategy"]),
                values["parent_id"],
                values.get("tools_revision"),
                values.get("environment_revision"),
            )
            rationale = manifest["proposal_rationale"]
            if version.parent_id is not None:
                self._ref(version.parent_id)
            if rationale is not None and not isinstance(rationale, str):
                raise ValueError("Invalid proposal rationale.")
            if version.version_id != version_id:
                raise ValueError("The version ID does not match the manifest.")
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise GitVersionError(f"Invalid version manifest in commit {commit}.") from exc

        headers = self._git("cat-file", "commit", commit).partition(b"\n\n")[0].splitlines()
        parents = [line[7:].decode("ascii") for line in headers if line.startswith(b"parent ")]
        expected_parents = []
        if version.parent_id is not None:
            parent_commit = self._find_commit(version.parent_id)
            if parent_commit is None:
                raise GitVersionError(f"Missing parent version: {version.parent_id}.")
            expected_parents.append(parent_commit)
        if parents != expected_parents:
            raise GitVersionError(f"Git ancestry does not match version {version_id}.")

        task = self._read_source(commit, "task.py", version.task_strategy)
        improvement = self._read_source(commit, "improvement.py", version.improvement_strategy)
        tools = self._read_tools(commit)
        if tools.revision != version.tools_revision:
            raise GitVersionError(f"Tool registry checksum does not match commit {commit}.")
        environment, executable = self._read_environment(commit, version.environment_revision)
        return ArchivedVersion(version, commit, task, improvement, rationale, tools, environment, executable)

    def _read_environment(
        self, commit: str, revision: str | None,
    ) -> tuple[Mapping[str, bytes], frozenset[str]]:
        environment = {}
        executable = set()
        entries = self._git("ls-tree", "-r", "-z", commit, "--", "environment")
        try:
            for entry in entries.split(b"\0")[:-1]:
                metadata, path = entry.split(b"\t", 1)
                mode, kind, oid = metadata.split()
                name = _environment_name(path)
                if kind != b"blob" or mode not in (_REGULAR_MODE, _EXECUTABLE_MODE) or name in environment:
                    raise ValueError("Environment entries must be ordinary files at distinct paths.")
                environment[name] = self._git("cat-file", "blob", oid.decode("ascii"))
                if mode == _EXECUTABLE_MODE:
                    executable.add(name)
            modes = frozenset(executable)
            if _environment_revision(environment, modes) != revision:
                raise ValueError("Environment checksum does not match the recorded revision.")
            return MappingProxyType(environment), modes
        except ValueError as exc:
            raise GitVersionError(f"Invalid environment in commit {commit}: {exc}") from exc

    def _read_tools(self, commit: str) -> ToolRegistry:
        files = {}
        entries = self._git("ls-tree", "-r", "-z", commit, "--", "tools.json", "tools")
        try:
            for entry in entries.split(b"\0")[:-1]:
                metadata, path = entry.split(b"\t", 1)
                mode, kind, oid = metadata.split()
                if not _is_tool_path(path) or mode != b"100644" or kind != b"blob" or path in files:
                    raise ValueError("Tool files must use their registered paths and regular file mode.")
                content = self._git("cat-file", "blob", oid.decode("ascii"))
                files[path] = content.decode("utf-8")
            return _tool_registry(files)
        except ValueError as exc:
            raise GitVersionError(f"Invalid tools in commit {commit}: {exc}") from exc

    def _read_source(self, commit: str, name: str, reference: StrategyRef) -> StrategySource:
        content = self._git("cat-file", "blob", f"{commit}:{name}")
        if hashlib.sha256(content).hexdigest() != reference.revision:
            raise GitVersionError(f"Source checksum does not match {name} in commit {commit}.")
        try:
            return StrategySource(reference.name, content.decode("utf-8"))
        except UnicodeDecodeError as exc:
            raise GitVersionError(f"Source file {name} in commit {commit} is not UTF-8.") from exc

    def _find_commit(self, version_id: str) -> str | None:
        result = _run_git(
            f"--git-dir={self.directory}", "rev-parse", "--verify", "--quiet", self._ref(version_id)
        )
        if result.returncode == 1:
            return None
        return _git_output(result).decode("ascii").strip()

    @staticmethod
    def _ref(version_id: str) -> str:
        if not _VERSION_ID.fullmatch(version_id):
            raise ValueError("An agent version ID must be 64 lowercase hexadecimal digits.")
        return _REF_PREFIX + version_id

    def _git(self, *args: str, data: bytes | None = None) -> bytes:
        return _git_output(_run_git(f"--git-dir={self.directory}", *args, data=data))


def _check_strategy_syntax(task: StrategySource, improvement: StrategySource) -> None:
    for path, strategy in (("task.py", task), ("improvement.py", improvement)):
        try:
            compile(strategy.source, path, "exec", dont_inherit=True)
        except SyntaxError as error:
            raise PatchRejectedError(f"{type(error).__name__}: {error}") from error


def _apply_strategy_patch(
    parent: ArchivedVersion,
    proposal: PatchProposal,
) -> tuple[StrategySource, StrategySource, ToolRegistry, Mapping[str, bytes], frozenset[str]]:
    proposal.check_parent(parent.version)
    patch = proposal.patch.encode("utf-8")
    # Use a separate object store and index so rejected patches cannot mutate the archive.
    with TemporaryDirectory(prefix="rsi-patch-") as temporary:
        _git_output(_run_git("init", "--bare", "--template=", "--", temporary))
        git_dir = f"--git-dir={temporary}"
        original = _editable_files(
            parent.task_source, parent.improvement_source, parent.tools,
            parent.environment, parent.environment_executable,
        )
        for path, (mode, content) in original.items():
            oid = _git_output(_run_git(git_dir, "hash-object", "-w", "--stdin", data=content))
            blob = oid.decode("ascii").strip()
            _git_output(_run_git(git_dir, "update-index", "--add", "--cacheinfo", f"{mode.decode()},{blob},{path}"))

        apply_args = (git_dir, "-c", "apply.ignoreWhitespace=no", "-c", "core.quotePath=false",
                      "apply", "--cached", "--binary", "--whitespace=nowarn")

        def apply(*flags: str) -> bytes:
            try:
                return _git_output(_run_git(*apply_args, *flags, "-", data=patch))
            except GitVersionError as exc:
                raise PatchRejectedError(f"Git rejected the patch: {exc}") from exc

        stats = apply("--numstat", "-z").split(b"\0")
        if stats == [b""]:
            raise PatchRejectedError("The patch must contain at least one text change.")
        for record in stats[:-1]:
            fields = record.split(b"\t", 2)
            if len(fields) != 3 or not _editable_path(fields[2]):
                raise PatchRejectedError("The patch may change only task.py, improvement.py, tool files and environment files.")
            if fields[:2] == [b"-", b"-"] and fields[2].startswith(_ENVIRONMENT_PREFIX):
                continue
            if not fields[0].isdigit() or not fields[1].isdigit():
                raise PatchRejectedError("Binary patches are only supported for environment files.")
        for entry in apply("--summary").splitlines():
            if not _supported_patch_change(entry.strip()):
                raise PatchRejectedError("Only ordinary tool and environment files may be added or removed.")
        apply()

        entries = _git_output(_run_git(git_dir, "ls-files", "--stage", "-z")).split(b"\0")
        files = {}
        environment = {}
        executable = set()
        try:
            for entry in entries[:-1]:
                metadata, path = entry.split(b"\t", 1)
                mode, oid, stage = metadata.split()
                if not _editable_path(path):
                    raise PatchRejectedError("The patch produced a file outside the editable paths.")
                is_environment = path.startswith(_ENVIRONMENT_PREFIX)
                if stage != b"0" or not (mode == _REGULAR_MODE or is_environment and mode == _EXECUTABLE_MODE):
                    raise PatchRejectedError("The patched files must remain ordinary files.")
                content = _git_output(_run_git(git_dir, "cat-file", "blob", oid.decode("ascii")))
                if is_environment:
                    name = _environment_name(path)
                    environment[name] = content
                    if mode == _EXECUTABLE_MODE:
                        executable.add(name)
                else:
                    files[path] = content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise PatchRejectedError("Patched strategy and tool files must be UTF-8 text.") from exc
        if not _STRATEGY_PATHS <= files.keys():
            raise PatchRejectedError("Both strategy files must remain in the child version.")
        if any("\0" in content for content in files.values()):
            raise PatchRejectedError("The patched files must be text.")
        try:
            tools = _tool_registry(files)
        except ValueError as exc:
            raise PatchRejectedError(f"Invalid tool registration: {exc}") from exc
        modes = frozenset(executable)
        try:
            environment_revision = _environment_revision(environment, modes)
        except ValueError as exc:
            raise PatchRejectedError(f"Invalid environment: {exc}") from exc
        task = StrategySource(parent.task_source.name, files[b"task.py"])
        improvement = StrategySource(parent.improvement_source.name, files[b"improvement.py"])
        if (task == parent.task_source and improvement == parent.improvement_source
                and tools.revision == parent.tools.revision
                and environment_revision == parent.version.environment_revision):
            raise PatchRejectedError("The patch does not change either strategy, the tools or the environment.")
        return task, improvement, tools, environment, modes


def _editable_files(
    task: StrategySource,
    improvement: StrategySource,
    tools: ToolRegistry,
    environment: Mapping[str, bytes],
    executable: frozenset[str],
) -> dict[str, tuple[bytes, bytes]]:
    files = {
        "task.py": (_REGULAR_MODE, task.source.encode("utf-8")),
        "improvement.py": (_REGULAR_MODE, improvement.source.encode("utf-8")),
    }
    if tools.revision is not None:
        files["tools.json"] = (_REGULAR_MODE, tools.manifest_text.encode("utf-8"))
        files.update({f"tools/{name}.py": (_REGULAR_MODE, source.encode("utf-8"))
                      for name, source in tools.sources.items()})
    files.update({f"environment/{name}": (_EXECUTABLE_MODE if name in executable else _REGULAR_MODE, content)
                  for name, content in environment.items()})
    return files


def _environment_name(path: bytes) -> str:
    if not path.startswith(_ENVIRONMENT_PREFIX):
        raise ValueError("The path must be under environment/.")
    name = path.removeprefix(_ENVIRONMENT_PREFIX).decode("utf-8")
    environment_path(name)
    return name


def _environment_revision(files: Mapping[str, bytes], executable: frozenset[str]) -> str | None:
    if not executable <= files.keys():
        raise ValueError("Executable paths must identify environment files.")
    if not files:
        return None
    known_names: dict[tuple[str, ...], tuple[str, ...]] = {}
    entries = []
    for name, content in files.items():
        parts = environment_path(name)
        if not isinstance(content, bytes):
            raise ValueError("Environment file contents must be bytes.")
        for depth in range(1, len(parts) + 1):
            prefix = parts[:depth]
            key = tuple(normalize("NFC", part).casefold() for part in prefix)
            if known_names.setdefault(key, prefix) != prefix:
                raise ValueError("Environment paths must have distinct portable names.")
            if depth < len(parts) and "/".join(prefix) in files:
                raise ValueError("An environment path cannot be both a file and a directory.")
        entries.append((name, name in executable, hashlib.sha256(content).hexdigest()))
    encoded = json.dumps(sorted(entries), ensure_ascii=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def _editable_path(path: bytes) -> bool:
    if path in _STRATEGY_PATHS or _is_tool_path(path):
        return True
    try:
        _environment_name(path)
    except ValueError:
        return False
    return True


def _supported_patch_change(entry: bytes) -> bool:
    action, _, path = entry.partition(b" ")
    if action in (b"create", b"delete"):
        if _is_tool_path(path.removeprefix(b"mode 100644 ")):
            return True
        path = path.removeprefix(b"mode 100644 ").removeprefix(b"mode 100755 ")
    elif re.match(rb"mode change 100(?:644|755) => 100(?:644|755) ", entry) is not None:
        path = entry.split(b" ", 5)[5]
    else:
        return False
    return path.startswith(_ENVIRONMENT_PREFIX) and _editable_path(path)


def _is_tool_path(path: bytes) -> bool:
    return path == _TOOL_MANIFEST or _TOOL_PATH.fullmatch(path) is not None


def _tool_registry(files: dict[bytes, str]) -> ToolRegistry:
    sources = {}
    for path, source in files.items():
        match = _TOOL_PATH.fullmatch(path)
        if match is not None:
            sources[match[1].decode("ascii")] = source
    manifest = files.get(_TOOL_MANIFEST)
    if manifest is None:
        if sources:
            raise ValueError("Tool source files require a tools.json manifest.")
        return ToolRegistry()
    return ToolRegistry.from_files(manifest, sources)
