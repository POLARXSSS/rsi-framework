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
    whole_case_reward: float | None = None


@dataclass(frozen=True, slots=True)
class SearchStats:
    version_id: str
    visits: int
    samples: int
    mean_reward: float | None
    reward: float | None
    children: tuple[str, ...]
    whole_case_reward: float | None = None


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
    whole_case_reward: float | None = None
    pending_visits: int = 0
    pending_expansions: int = 0

    @property
    def mean_reward(self) -> float | None:
        return self.total_reward / self.samples if self.samples else None

    def snapshot(self) -> SearchStats:
        return SearchStats(self.path[-1], self.visits, self.samples, self.mean_reward,
                           self.reward, tuple(self.children), self.whole_case_reward)


class VersionTreeSearch:
    """Persist one search independently of the Git archive and execution evidence.

    A coordinator takes a step, archives a proposal using its selected parent, and
    reports the resulting Git version and optional comparable reward. Reservations
    survive reopening and the coordinator settles them in their reservation order.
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
            config_columns = {row["name"] for row in conn.execute("PRAGMA table_info(search_config)")}
            if "root_whole_case_reward" not in config_columns:
                conn.execute("ALTER TABLE search_config ADD COLUMN root_whole_case_reward REAL")
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(search_steps)")}
            if "fatal_parent" not in columns:
                conn.execute("ALTER TABLE search_steps ADD COLUMN fatal_parent INTEGER NOT NULL DEFAULT 0")
            if "whole_case_reward" not in columns:
                conn.execute("ALTER TABLE search_steps ADD COLUMN whole_case_reward REAL"
                             " CHECK (whole_case_reward IS NULL OR child_version_id IS NOT NULL)")
        self._root_reward = config["root_reward"]
        self._root_whole_case_reward = (
            config["root_whole_case_reward"] if "root_whole_case_reward" in config.keys() else None
        )
        self.policy = SearchPolicy(config["exploration_weight"], config["exploration_interval"],
                                   config["root_attempts"])

    @classmethod
    def create(
        cls, store: GitVersionStore, path: str | Path, root_version_id: str, *,
        policy: SearchPolicy = SearchPolicy(), root_reward: float | None = None,
        root_whole_case_reward: float | None = None,
    ) -> VersionTreeSearch:
        root = store.load(root_version_id)
        _validate_reward(root_reward)
        _validate_reward(root_whole_case_reward)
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
                    root_whole_case_reward REAL,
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
                    whole_case_reward REAL CHECK (whole_case_reward IS NULL OR child_version_id IS NOT NULL),
                    fatal_parent INTEGER NOT NULL DEFAULT 0 CHECK (fatal_parent IN (0, 1)),
                    CHECK (child_version_id IS NULL OR duplicate_version_id IS NULL),
                    CHECK (reward IS NULL OR child_version_id IS NOT NULL)
                )
            """)
            conn.execute("INSERT INTO search_config VALUES (1, ?, ?, ?, ?, ?, ?, ?)",
                         (root_version_id, root.commit, root_reward, root_whole_case_reward, policy.exploration_weight,
                          policy.exploration_interval, policy.root_attempts))
        return cls(store, path)

    def next_step(self) -> SearchStep:
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            return self._reserve_step(conn)

    def _reserve_step(self, conn: sqlite3.Connection) -> SearchStep:
        return self._reserve_batch(conn, 1, 2**63 - 1)[0]

    def reserve_for_batch(self, count: int, max_steps: int) -> tuple[SearchStep, ...]:
        """Resume the open batch, or reserve new steps through the given step limit."""
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            return self._reserve_batch(conn, count, max_steps)

    def pending_steps(self) -> tuple[SearchStep, ...]:
        with self._connection() as conn:
            return self._pending_steps(conn)

    @staticmethod
    def _pending_steps(conn: sqlite3.Connection) -> tuple[SearchStep, ...]:
        rows = conn.execute("SELECT * FROM search_steps WHERE finished = 0 ORDER BY step_id")
        return tuple(_read_step(row) for row in rows)

    def _reserve_batch(self, conn: sqlite3.Connection, count: int, max_steps: int) -> tuple[SearchStep, ...]:
        if type(count) is not int or count < 1:
            raise ValueError("A batch requires a positive step count.")
        if type(max_steps) is not int or not 0 <= max_steps < 2**63:
            raise ValueError("The step limit must be a nonnegative SQLite integer.")
        pending = self._pending_steps(conn)
        if pending:
            return pending

        first = conn.execute("SELECT COALESCE(MAX(step_id), 0) FROM search_steps").fetchone()[0] + 1
        last = min(first + count - 1, max_steps)
        if last < first:
            return ()
        nodes = self._tree(self._history(conn))
        steps = []
        for step_id in range(first, last + 1):
            parent, phase = self._select(step_id, nodes, spread=bool(steps))
            self._store.load(parent.path[-1])
            conn.execute("INSERT INTO search_steps (step_id, path_json, phase) VALUES (?, ?, ?)",
                         (step_id, json.dumps(parent.path), phase.value))
            steps.append(SearchStep(step_id, parent.path[-1], parent.path, phase))
            parent.pending_expansions += 1
            for version_id in parent.path:
                nodes[version_id].pending_visits += 1
        return tuple(steps)

    def finish_step(
        self, step_id: int, *, child_version_id: str | None = None, reward: float | None = None,
        fatal_parent: bool = False, whole_case_reward: float | None = None,
    ) -> SearchResult:
        _validate_reward(reward)
        _validate_reward(whole_case_reward)
        if (reward is not None or whole_case_reward is not None) and child_version_id is None:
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
                same_whole_case = (whole_case_reward is None or previous.duplicate_version_id is not None
                                   or previous.whole_case_reward == whole_case_reward)
                if not (same_child and same_reward and same_whole_case and previous.fatal_parent == fatal_parent):
                    raise ValueError("Step already finished with a different result.")
                return previous

            if conn.execute("SELECT 1 FROM search_steps WHERE finished = 0 AND step_id < ? LIMIT 1",
                            (step_id,)).fetchone() is not None:
                raise ValueError("Finish search steps in reservation order.")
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
                    duplicate, child_version_id, reward, whole_case_reward = child_version_id, None, None, None
            conn.execute("""
                UPDATE search_steps SET finished = 1, child_version_id = ?, duplicate_version_id = ?, reward = ?,
                                        fatal_parent = ?, whole_case_reward = ?
                WHERE step_id = ?
            """, (child_version_id, duplicate, reward, fatal_parent, whole_case_reward, step_id))
            return SearchResult(step, child_version_id, duplicate, reward, fatal_parent, whole_case_reward)

    def record_reward(
        self, step_id: int, reward: float, *, whole_case_reward: float | None = None,
    ) -> SearchResult:
        """Attach a late assessment once to a step that admitted a new child."""
        _validate_reward(reward)
        _validate_reward(whole_case_reward)
        if reward is None:
            raise ValueError("A completed assessment must supply a reward.")
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = self._get_step(conn, step_id)
            if not row["finished"] or row["child_version_id"] is None:
                raise ValueError("Step has no newly archived child to assess.")
            if row["reward"] is not None and row["reward"] != reward:
                raise ValueError("Step already has a different reward.")
            previous_whole_case = row["whole_case_reward"]
            if whole_case_reward is not None and previous_whole_case not in (None, whole_case_reward):
                raise ValueError("Step already has a different whole-case reward.")
            if whole_case_reward is None:
                whole_case_reward = previous_whole_case
            if row["reward"] is None or whole_case_reward != previous_whole_case:
                conn.execute("UPDATE search_steps SET reward = ?, whole_case_reward = ? WHERE step_id = ?",
                             (reward, whole_case_reward, step_id))
            return SearchResult(_read_step(row), row["child_version_id"], reward=reward,
                                whole_case_reward=whole_case_reward)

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
        nodes = {root: _Node((root,), self._root_reward, whole_case_reward=self._root_whole_case_reward)}
        for result in results:
            path = result.step.path
            parent = nodes[result.step.parent_version_id]
            parent.last_expanded = result.step.step_id
            parent.disabled |= result.fatal_parent
            if result.child_version_id is not None:
                child = result.child_version_id
                path = (*path, child)
                nodes[child] = _Node(path, result.reward, whole_case_reward=result.whole_case_reward)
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

    def _select(self, step_id: int, nodes: dict[str, _Node], *, spread: bool = False) -> tuple[_Node, SearchPhase]:
        root = nodes[self.root_version_id]
        if step_id <= self.policy.root_attempts:
            return root, SearchPhase.ROOT
        if step_id % self.policy.exploration_interval == 0:
            eligible = (node for node in nodes.values()
                        if not node.disabled and 0 < len(node.children) < max(2, math.isqrt(1 + node.visits)))
            oldest = min(eligible, key=lambda node: (node.pending_expansions, node.last_expanded), default=None)
            if oldest is not None:
                return oldest, SearchPhase.REBRANCH

        parent = root
        weight = self.policy.exploration_weight
        scale = max(1.0, weight)
        available: set[str] = set()
        if spread:
            # Prefer another leaf whenever a branch still has an unreserved expansion.
            for version_id, node in reversed(nodes.items()):
                if (not node.children and not node.pending_expansions) or available.intersection(node.children):
                    available.add(version_id)
        while parent.children:
            bonus = (weight / scale) * math.sqrt(math.log1p(parent.visits + parent.pending_visits))
            prefer_available = parent.path[-1] in available
            candidates = (nodes[child] for child in parent.children if not prefer_available or child in available)
            parent = _select_uct(candidates, bonus, scale)
        return parent, SearchPhase.UCT


def _select_uct(candidates: Iterator[_Node], bonus: float, scale: float) -> _Node:
    ranked = [(node, *_uct_priority(node, bonus, scale)) for node in candidates]
    best = max(priority for _, priority, _ in ranked)
    tied = [(node, value) for node, priority, value in ranked if priority == best]
    # Old or incomplete assessments keep the original mean-reward and insertion-order tie.
    if all(node.whole_case_reward is not None for node, _ in tied):
        return max(tied, key=lambda item: (item[0].whole_case_reward, item[1]))[0]
    return max(tied, key=lambda item: item[1])[0]


def _uct_priority(node: _Node, bonus: float, scale: float) -> tuple[float, float]:
    mean = node.mean_reward
    # Pending scores stay unknown; use the midpoint solely to schedule these branches.
    value = 0.5 if mean is None else mean
    # Scaling both terms preserves their ordering and avoids overflowing with a large weight.
    return value / scale + bonus / math.sqrt(node.visits + node.pending_visits), value


def _read_step(row: sqlite3.Row) -> SearchStep:
    path = tuple(json.loads(row["path_json"]))
    return SearchStep(row["step_id"], path[-1], path, SearchPhase(row["phase"]))


def _read_result(row: sqlite3.Row) -> SearchResult:
    return SearchResult(_read_step(row), row["child_version_id"], row["duplicate_version_id"], row["reward"],
                        bool(row["fatal_parent"]), row["whole_case_reward"])


def _validate_reward(value: float | None) -> None:
    if value is not None and (type(value) not in (int, float) or not 0.0 <= value <= 1.0):
        raise ValueError("A reward must be a finite number between 0 and 1.")
