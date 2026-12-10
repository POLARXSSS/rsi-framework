import sqlite3
import unittest
from difflib import unified_diff
from pathlib import Path
from tempfile import TemporaryDirectory

from rsi_framework.core import PatchProposal
from rsi_framework.git_store import GitVersionStore, PatchRejectedError, StrategySource
from rsi_framework.search import SearchPhase, SearchPolicy, VersionTreeSearch


class VersionTreeSearchTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.store = GitVersionStore.initialize(self.directory / "versions.git")
        root = self.store.create_root(
            StrategySource("task", "def solve(data): return 'root'\n"),
            StrategySource("improver", "def propose(context): return None\n"),
        )
        self.root_id = root.version.version_id

    def make_search(self, *, root_reward=None, root_whole_case_reward=None, filename="search.sqlite", **policy):
        return VersionTreeSearch.create(
            self.store, self.directory / filename, self.root_id,
            policy=SearchPolicy(**policy), root_reward=root_reward, root_whole_case_reward=root_whole_case_reward,
        )

    def archive_proposal(self, parent_id, label):
        parent = self.store.load(parent_id)
        previous = parent.task_source.source
        updated = f"def solve(data): return {label!r}\n"
        patch = "".join(unified_diff(
            previous.splitlines(keepends=True), updated.splitlines(keepends=True),
            fromfile="a/task.py", tofile="b/task.py",
        ))
        child = self.store.create_child(PatchProposal(parent_id, f"Preset candidate {label}", patch))
        return child.version.version_id

    def finish_preset(self, search, step, label, reward, *, whole_case_reward=None):
        child_id = self.archive_proposal(step.parent_version_id, label)
        result = search.finish_step(step.step_id, child_version_id=child_id, reward=reward,
                                    whole_case_reward=whole_case_reward)
        self.assertEqual(result.child_version_id, child_id)
        return child_id

    def test_uct_revisits_low_score_branch_and_keeps_direct_score(self):
        # Keep reserved rebranch steps out of this fixture so the low-scoring
        # branch can receive a descendant only through UCT.
        search = self.make_search(exploration_weight=0.2, exploration_interval=100)
        first = search.next_step()
        self.assertEqual((first.phase, first.path), (SearchPhase.ROOT, (self.root_id,)))
        high = self.finish_preset(search, first, "A", 0.65)
        second = search.next_step()
        self.assertEqual((second.phase, second.path), (SearchPhase.ROOT, (self.root_id,)))
        low = self.finish_preset(search, second, "B", 0.48)

        for _ in range(12):
            step = search.next_step()
            self.assertEqual(step.phase, SearchPhase.UCT)
            if step.path == (self.root_id, low):
                better = self.finish_preset(search, step, "B1", 0.82)
                break
            self.assertEqual(step.path[1], high)
            self.finish_preset(search, step, f"A-{step.step_id}", 0.65)
        else:
            self.fail("UCT did not return to the underexplored branch within the proposal budget")

        stats = search.stats(low)
        self.assertEqual(stats.reward, 0.48)
        self.assertEqual(stats.samples, 2)
        self.assertAlmostEqual(stats.mean_reward, 0.65)
        self.assertEqual(stats.children, (better,))
        self.assertEqual(search.stats(better).reward, 0.82)
        self.assertEqual(self.store.load(better).version.parent_id, low)

    def test_reserved_rounds_rebranch_from_internal_version_and_root(self):
        search = self.make_search()
        first = self.finish_preset(search, search.next_step(), "A", 0.65)
        second = self.finish_preset(search, search.next_step(), "B", 0.48)
        internal_rebranch = False
        deep_selection = False

        for _ in range(18):
            step = search.next_step()
            if step.phase == SearchPhase.UCT and len(step.path) >= 3:
                deep_selection = True
            if step.phase == SearchPhase.REBRANCH:
                self.assertEqual(step.step_id % 4, 0)
                before = search.stats(step.parent_version_id).children
                self.assertTrue(before)
                if step.parent_version_id == self.root_id:
                    self.assertCountEqual(before, (first, second))
                    self.assertGreaterEqual(step.step_id, 9)
                    self.assertTrue(deep_selection)
                    new_branch = self.finish_preset(search, step, "C", 0.70)
                    self.assertCountEqual(search.stats(self.root_id).children, (first, second, new_branch))
                    self.assertEqual(self.store.load(new_branch).version.parent_id, self.root_id)
                    break
                internal_rebranch = True
            self.finish_preset(search, step, f"candidate-{step.step_id}", 0.65)
        else:
            self.fail("No reserved round opened a new root child after the tree had deepened")

        self.assertTrue(internal_rebranch)

    def test_reopen_rejects_invalid_result_and_counts_once(self):
        search = self.make_search()
        step = search.next_step()
        child_id = self.archive_proposal(self.root_id, "child")
        wrong_parent_id = self.archive_proposal(child_id, "grandchild")
        search = VersionTreeSearch(self.store, self.directory / "search.sqlite")
        self.assertEqual(search.next_step(), step)

        with self.assertRaises(ValueError):
            search.finish_step(step.step_id, child_version_id=wrong_parent_id, reward=0.75)
        for invalid in (float("nan"), float("inf"), -0.1, 1.1, True):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                search.finish_step(step.step_id, child_version_id=child_id, reward=invalid)
        self.assertEqual(search.next_step(), step)
        self.assertEqual(search.history(), ())

        result = search.finish_step(step.step_id, child_version_id=child_id, reward=0.75)
        self.assertEqual(search.finish_step(step.step_id, child_version_id=child_id, reward=0.75), result)
        duplicate_step = search.next_step()
        duplicate = search.finish_step(duplicate_step.step_id, child_version_id=child_id, whole_case_reward=0.75)
        self.assertIsNone(duplicate.child_version_id)
        self.assertEqual(duplicate.duplicate_version_id, child_id)
        self.assertIsNone(duplicate.whole_case_reward)
        self.assertEqual(search.stats(self.root_id).children, (child_id,))
        self.assertEqual(search.stats(child_id).samples, 1)
        self.assertEqual(search.stats(child_id).reward, 0.75)
        self.assertEqual(search.history(), (result, duplicate))

    def test_late_reward_updates_best_without_counting_no_proposal(self):
        search = self.make_search(root_reward=0.50)
        self.assertEqual(search.best_version().version_id, self.root_id)
        empty = search.finish_step(search.next_step().step_id)
        self.assertEqual((search.stats(self.root_id).visits, search.stats(self.root_id).samples), (1, 0))
        with self.assertRaises(ValueError):
            search.record_reward(empty.step.step_id, 0.20)

        step = search.next_step()
        child_id = self.finish_preset(search, step, "awaiting-assessment", None)
        self.assertIsNone(search.stats(child_id).reward)
        self.assertEqual(search.stats(child_id).samples, 0)
        self.assertEqual(search.best_version().reward, 0.50)

        scored = search.record_reward(step.step_id, 0.82, whole_case_reward=0.75)
        self.assertEqual(search.record_reward(step.step_id, 0.82), scored)
        with self.assertRaises(ValueError):
            search.record_reward(step.step_id, 0.81)
        with self.assertRaises(ValueError):
            search.record_reward(step.step_id, 0.82, whole_case_reward=0.74)
        self.assertEqual(search.history(), (empty, scored))
        self.assertEqual(search.stats(self.root_id).samples, 1)
        self.assertEqual(search.stats(child_id).whole_case_reward, 0.75)
        self.assertEqual(search.best_version().version_id, child_id)

    def test_batch_reservations_survive_reopen_and_settle_in_order(self):
        search = self.make_search(exploration_interval=100)
        initial = search.reserve_for_batch(3, 2)
        self.assertEqual([(step.step_id, step.path, step.phase) for step in initial], [
            (1, (self.root_id,), SearchPhase.ROOT), (2, (self.root_id,), SearchPhase.ROOT),
        ])
        # The second worker can finish first, but its result cannot enter the tree first.
        second_child = self.archive_proposal(self.root_id, "second")
        with self.assertRaisesRegex(ValueError, "reservation order"):
            search.finish_step(2, child_version_id=second_child, reward=0.5)
        self.assertEqual(search.history(), ())
        self.assertEqual(search.stats(self.root_id).visits, 0)
        search = VersionTreeSearch(self.store, search.path)
        self.assertEqual(search.pending_steps(), initial)
        self.assertEqual(search.reserve_for_batch(1, 5), initial)
        self.assertEqual(search.next_step(), initial[0])

        first_child = self.finish_preset(search, initial[0], "first", 0.9)
        search = VersionTreeSearch(self.store, search.path)
        self.assertEqual(search.reserve_for_batch(3, 5), initial[1:])
        search.finish_step(2, child_version_id=second_child, reward=0.5)
        self.assertEqual(search.reserve_for_batch(3, 2), ())

        followup = search.reserve_for_batch(3, 4)
        self.assertEqual([(step.step_id, step.parent_version_id) for step in followup],
                         [(3, first_child), (4, second_child)])
        self.assertEqual(search.pending_steps(), followup)
        self.assertEqual(search.stats(self.root_id).visits, 2)
        self.assertEqual(search.stats(first_child).visits, 1)
        self.assertEqual(search.stats(second_child).visits, 1)

    def test_whole_case_reward_breaks_only_measured_uct_ties(self):
        fixtures = (
            ("equal", 0.5, 0.5, 0.1, 0.4, "second"),
            ("primary-wins", 0.51, 0.5, 0.1, 0.4, "first"),
            ("missing", 0.5, 0.5, None, 0.4, "first"),
        )
        for name, first_score, second_score, first_strict, second_strict, selected in fixtures:
            with self.subTest(name=name):
                search = self.make_search(root_reward=0.5, root_whole_case_reward=0.25, filename=f"{name}.sqlite",
                                          exploration_interval=100)
                children = {
                    "first": self.finish_preset(search, search.next_step(), "first", first_score,
                                                whole_case_reward=first_strict),
                    "second": self.finish_preset(search, search.next_step(), "second", second_score,
                                                 whole_case_reward=second_strict),
                }
                search = VersionTreeSearch(self.store, search.path)
                self.assertEqual(search.stats(self.root_id).whole_case_reward, 0.25)
                self.assertEqual(search.stats(children["first"]).whole_case_reward, first_strict)
                self.assertEqual(search.history()[-1].whole_case_reward, second_strict)
                self.assertEqual(search.stats(self.root_id).mean_reward, (first_score + second_score) / 2)
                self.assertEqual(search.next_step().parent_version_id, children[selected])

    def test_reopen_pre_whole_case_search_preserves_legacy_order(self):
        search = self.make_search(exploration_interval=100)
        first = self.finish_preset(search, search.next_step(), "first", 0.5)
        self.finish_preset(search, search.next_step(), "second", 0.5)
        with sqlite3.connect(search.path) as conn:
            conn.execute("ALTER TABLE search_config DROP COLUMN root_whole_case_reward")
            conn.execute("ALTER TABLE search_steps DROP COLUMN whole_case_reward")

        search = VersionTreeSearch(self.store, search.path)
        self.assertIsNone(search.stats(self.root_id).whole_case_reward)
        self.assertEqual(search.next_step().parent_version_id, first)

    def test_malformed_strategy_patch_cannot_create_a_child(self):
        parent = self.store.load(self.root_id)
        patch = "".join(unified_diff(
            parent.improvement_source.source.splitlines(keepends=True),
            ["def propose(context):\n", "    return None\n", "        return None\n"],
            fromfile="a/improvement.py", tofile="b/improvement.py",
        ))
        proposal = PatchProposal(self.root_id, "Malformed improver.", patch)
        for validate in (self.store.check_patch, self.store.create_child):
            with self.assertRaisesRegex(PatchRejectedError, r"IndentationError: .*improvement\.py"):
                validate(proposal)
        self.assertEqual(self.store.list_version_ids(), (self.root_id,))


if __name__ == "__main__":
    unittest.main()
