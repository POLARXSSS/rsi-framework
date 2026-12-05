"""Schedule successive expansions of a Git version tree within one search."""

from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from .git_store import GitVersionStore


@dataclass(frozen=True, slots=True)
class SearchPolicy:
    exploration_weight: float = 0.2
    exploration_interval: int = 4
    root_attempts: int = 2

    def __post_init__(self) -> None:
        weight = self.exploration_weight
        if type(weight) not in (int, float) or not 0 < weight < math.inf:
            raise ValueError("exploration_weight must be positive and finite.")
        try:
            object.__setattr__(self, "exploration_weight", float(weight))
        except OverflowError as exc:
            raise ValueError("exploration_weight must fit in a finite float.") from exc
        for name in ("exploration_interval", "root_attempts"):
            value = getattr(self, name)
            if type(value) is not int or not 2 <= value < 2**63:
                raise ValueError(f"{name} must be an integer between 2 and 2**63 - 1.")


class SearchPhase(StrEnum):
    ROOT = "root"
    UCT = "uct"
    REBRANCH = "rebranch"


@dataclass(frozen=True, slots=True)
class SearchStep:
    step_id: int
    parent_version_id: str
    path: tuple[str, ...]
    phase: SearchPhase


@dataclass(frozen=True, slots=True)
class SearchResult:
    step: SearchStep
    child_version_id: str | None = None
    duplicate_version_id: str | None = None
    reward: float | None = None
    fatal_parent: bool = False


@dataclass(frozen=True, slots=True)
class SearchStats:
    version_id: str
    visits: int
    samples: int
    mean_reward: float | None
    reward: float | None
    children: tuple[str, ...]


@dataclass(slots=True)
class _Node:
    path: tuple[str, ...]
    reward: float | None = None
    visits: int = 0
    samples: int = 0
    total_reward: float = 0.0
    last_expanded: int = 0
    children: list[str] = field(default_factory=list)
    disabled: bool = False

    @property
    def mean_reward(self) -> float | None:
        return self.total_reward / self.samples if self.samples else None

    def snapshot(self) -> SearchStats:
        return SearchStats(self.path[-1], self.visits, self.samples, self.mean_reward,
                           self.reward, tuple(self.children))


class VersionTreeSearch:
    """Persist one search independently of the Git archive and execution evidence.

    A coordinator takes a step, archives a proposal using its selected parent, and
    reports the resulting Git version and optional comparable reward. Reopening the
    search returns the same pending step until the coordinator completes it.
    """

    def __init__(self, store: GitVersionStore, path: str | Path) -> None:
        self._store = store
        self.path = Path(path).resolve()
        with self._connection() as conn:
            config = conn.execute("SELECT * FROM search_config WHERE singleton = 1").fetchone()
        if config is None:
            raise ValueError("Search database has no configuration.")
        self.root_version_id = config["root_version_id"]
        if self._store.load(self.root_version_id).commit != config["root_commit"]:
            raise ValueError("Search root commit does not match the Git archive.")
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(search_steps)")}
            if "fatal_parent" not in columns:
                conn.execute("ALTER TABLE search_steps ADD COLUMN fatal_parent INTEGER NOT NULL DEFAULT 0")
        self._root_reward = config["root_reward"]
        self.policy = SearchPolicy(config["exploration_weight"], config["exploration_interval"],
                                   config["root_attempts"])

    @classmethod
    def create(
        cls, store: GitVersionStore, path: str | Path, root_version_id: str, *,
        policy: SearchPolicy = SearchPolicy(), root_reward: float | None = None,
    ) -> VersionTreeSearch:
        root = store.load(root_version_id)
        _validate_reward(root_reward)
        path = Path(path).resolve()
        path.touch(exist_ok=False)
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("""
                CREATE TABLE search_config (
                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                    root_version_id TEXT NOT NULL,
                    root_commit TEXT NOT NULL,
                    root_reward REAL,
                    exploration_weight REAL NOT NULL,
                    exploration_interval INTEGER NOT NULL,
                    root_attempts INTEGER NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE search_steps (
                    step_id INTEGER PRIMARY KEY,
                    path_json TEXT NOT NULL,
                    phase TEXT NOT NULL,
                    finished INTEGER NOT NULL DEFAULT 0 CHECK (finished IN (0, 1)),
                    child_version_id TEXT UNIQUE,
                    duplicate_version_id TEXT,
                    reward REAL,
                    fatal_parent INTEGER NOT NULL DEFAULT 0 CHECK (fatal_parent IN (0, 1)),
                    CHECK (child_version_id IS NULL OR duplicate_version_id IS NULL),
                    CHECK (reward IS NULL OR child_version_id IS NOT NULL)
                )
            """)
            conn.execute("INSERT INTO search_config VALUES (1, ?, ?, ?, ?, ?, ?)",
                         (root_version_id, root.commit, root_reward, policy.exploration_weight,
                          policy.exploration_interval, policy.root_attempts))
        return cls(store, path)

    def next_step(self) -> SearchStep:
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            return self._reserve_step(conn)

    def _reserve_step(self, conn: sqlite3.Connection) -> SearchStep:
        last = conn.execute("SELECT * FROM search_steps ORDER BY step_id DESC LIMIT 1").fetchone()
        if last is not None and not last["finished"]:
            return _read_step(last)

        step_id = last["step_id"] + 1 if last is not None else 1
        nodes = self._tree(self._history(conn))
        parent, phase = self._select(step_id, nodes)
        self._store.load(parent.path[-1])
        conn.execute("INSERT INTO search_steps (step_id, path_json, phase) VALUES (?, ?, ?)",
                     (step_id, json.dumps(parent.path), phase.value))
        return SearchStep(step_id, parent.path[-1], parent.path, phase)

    def finish_step(
        self, step_id: int, *, child_version_id: str | None = None, reward: float | None = None,
        fatal_parent: bool = False,
    ) -> SearchResult:
        _validate_reward(reward)
        if reward is not None and child_version_id is None:
            raise ValueError("A reward requires an archived child version.")
        if fatal_parent and child_version_id is not None:
            raise ValueError("A fatal parent failure cannot produce a child.")
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = self._get_step(conn, step_id)
            if row["finished"]:
                previous = _read_result(row)
                same_child = (previous.child_version_id or previous.duplicate_version_id) == child_version_id
                same_reward = (reward is None or previous.duplicate_version_id is not None
                               or previous.reward == reward)
                if not (same_child and same_reward and previous.fatal_parent == fatal_parent):
                    raise ValueError("Step already finished with a different result.")
                return previous

            step = _read_step(row)
            if fatal_parent and step.parent_version_id == self.root_version_id:
                raise ValueError("Only archived child versions can be removed from parent selection.")
            duplicate = None
            if child_version_id is not None:
                child = self._store.load(child_version_id)
                if child.version.parent_id != step.parent_version_id:
                    raise ValueError("Child version does not belong to the selected parent.")
                known = conn.execute("SELECT 1 FROM search_steps WHERE child_version_id = ?",
                                     (child_version_id,)).fetchone()
                if known is not None:
                    duplicate, child_version_id, reward = child_version_id, None, None
            conn.execute("""
                UPDATE search_steps SET finished = 1, child_version_id = ?, duplicate_version_id = ?, reward = ?,
                                        fatal_parent = ?
                WHERE step_id = ?
            """, (child_version_id, duplicate, reward, fatal_parent, step_id))
            return SearchResult(step, child_version_id, duplicate, reward, fatal_parent)

    def record_reward(self, step_id: int, reward: float) -> SearchResult:
        """Attach a late assessment once to a step that admitted a new child."""
        _validate_reward(reward)
        if reward is None:
            raise ValueError("A completed assessment must supply a reward.")
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = self._get_step(conn, step_id)
            if not row["finished"] or row["child_version_id"] is None:
                raise ValueError("Step has no newly archived child to assess.")
            if row["reward"] is not None and row["reward"] != reward:
                raise ValueError("Step already has a different reward.")
            if row["reward"] is None:
                conn.execute("UPDATE search_steps SET reward = ? WHERE step_id = ?", (reward, step_id))
            return SearchResult(_read_step(row), row["child_version_id"], reward=reward)

    def history(self) -> tuple[SearchResult, ...]:
        with self._connection() as conn:
            return self._history(conn)

    def stats(self, version_id: str) -> SearchStats:
        return self._tree(self.history())[version_id].snapshot()

    def best_version(self) -> SearchStats | None:
        measured = (node for node in self._tree(self.history()).values() if not node.disabled and node.reward is not None)
        best = max(measured, key=lambda node: node.reward, default=None)
        return best.snapshot() if best is not None else None

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True, timeout=15)) as conn, conn:
            conn.row_factory = sqlite3.Row
            yield conn

    @staticmethod
    def _get_step(conn: sqlite3.Connection, step_id: int) -> sqlite3.Row:
        if type(step_id) is not int or not 1 <= step_id < 2**63:
            raise ValueError("step_id must be a positive SQLite integer.")
        row = conn.execute("SELECT * FROM search_steps WHERE step_id = ?", (step_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown search step: {step_id}")
        return row

    @staticmethod
    def _history(conn: sqlite3.Connection) -> tuple[SearchResult, ...]:
        rows = conn.execute("SELECT * FROM search_steps WHERE finished = 1 ORDER BY step_id")
        return tuple(_read_result(row) for row in rows)

    def _tree(self, results: tuple[SearchResult, ...]) -> dict[str, _Node]:
        root = self.root_version_id
        nodes = {root: _Node((root,), self._root_reward)}
        for result in results:
            path = result.step.path
            parent = nodes[result.step.parent_version_id]
            parent.last_expanded = result.step.step_id
            parent.disabled |= result.fatal_parent
            if result.child_version_id is not None:
                child = result.child_version_id
                path = (*path, child)
                nodes[child] = _Node(path, result.reward)
                parent.children.append(child)
            for version_id in path:
                node = nodes[version_id]
                node.visits += 1
                if result.reward is not None:
                    node.samples += 1
                    node.total_reward += result.reward
        # Expand through a removed node to reach any healthy children it produced earlier.
        for node in reversed(nodes.values()):
            node.children = [
                eligible for child in node.children
                for eligible in (nodes[child].children if nodes[child].disabled else (child,))
            ]
        return nodes

    def _select(self, step_id: int, nodes: dict[str, _Node]) -> tuple[_Node, SearchPhase]:
        root = nodes[self.root_version_id]
        if step_id <= self.policy.root_attempts:
            return root, SearchPhase.ROOT
        if step_id % self.policy.exploration_interval == 0:
            eligible = (node for node in nodes.values()
                        if not node.disabled and 0 < len(node.children) < max(2, math.isqrt(1 + node.visits)))
            oldest = min(eligible, key=lambda node: node.last_expanded, default=None)
            if oldest is not None:
                return oldest, SearchPhase.REBRANCH

        parent = root
        weight = self.policy.exploration_weight
        scale = max(1.0, weight)
        while parent.children:
            bonus = (weight / scale) * math.sqrt(math.log1p(parent.visits))
            parent = max((nodes[child] for child in parent.children),
                         key=lambda child: _uct_priority(child, bonus, scale))
        return parent, SearchPhase.UCT


def _uct_priority(node: _Node, bonus: float, scale: float) -> tuple[float, float]:
    mean = node.mean_reward
    # Pending scores stay unknown; use the midpoint solely to schedule these branches.
    value = 0.5 if mean is None else mean
    # Scaling both terms preserves their ordering and avoids overflowing with a large weight.
    return value / scale + bonus / math.sqrt(node.visits), value


def _read_step(row: sqlite3.Row) -> SearchStep:
    path = tuple(json.loads(row["path_json"]))
    return SearchStep(row["step_id"], path[-1], path, SearchPhase(row["phase"]))


def _read_result(row: sqlite3.Row) -> SearchResult:
    return SearchResult(_read_step(row), row["child_version_id"], row["duplicate_version_id"], row["reward"],
                        bool(row["fatal_parent"]))


def _validate_reward(value: float | None) -> None:
    if value is not None and (type(value) not in (int, float) or not 0.0 <= value <= 1.0):
        raise ValueError("A reward must be a finite number between 0 and 1.")
