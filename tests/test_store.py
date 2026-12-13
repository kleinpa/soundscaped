from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from soundscaped.store import Store


class TestStore(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.store = Store(Path(self._td.name) / "test.db")

    def tearDown(self) -> None:
        self.store.close()
        self._td.cleanup()

    def test_rev_monotonic_and_cursor(self) -> None:
        id1 = self.store.insert_episode(
            model="birdnet", label="American Robin", sci_name="Turdus migratorius",
            start_ts=10.0, end_ts=13.0, peak_score=0.7, hits=1, status="open", new_label=True,
        )
        id2 = self.store.insert_episode(
            model="yamnet", label="car", sci_name=None,
            start_ts=12.0, end_ts=15.0, peak_score=0.6, hits=1, status="open", new_label=True,
        )
        eps, next_rev, max_rev = self.store.list_episodes(after_rev=0)
        self.assertEqual([e["id"] for e in eps], [id1, id2])
        self.assertEqual([e["rev"] for e in eps], [1, 2])
        self.assertEqual(next_rev, 2)
        self.assertEqual(max_rev, 2)

        self.store.update_episode(id1, end_ts=16.0, peak_score=0.9, hits=2, status="closed", clip="1.wav", clip_bytes=100)
        delta, next_rev2, max_rev2 = self.store.list_episodes(after_rev=next_rev)
        self.assertEqual(len(delta), 1)
        self.assertEqual(delta[0]["id"], id1)
        self.assertEqual(delta[0]["rev"], 3)
        self.assertTrue(delta[0]["has_clip"])
        self.assertEqual(next_rev2, 3)
        self.assertEqual(max_rev2, 3)

        empty, same_rev, max_rev3 = self.store.list_episodes(after_rev=next_rev2)
        self.assertEqual(empty, [])
        self.assertEqual(same_rev, 3)
        self.assertEqual(max_rev3, 3)

        # order=desc sorts by end_ts DESC (not rev), so pruning an old clip never pulls it to the top
        self.store.clear_clip(id1)
        desc, _, _ = self.store.list_episodes(order="desc", limit=1)
        self.assertEqual([e["id"] for e in desc], [id1])  # id1 has end_ts=16.0 > id2 end_ts=15.0

        # Explicit 5-episode prune regression check: oldest episode pruned still stays last in order=desc
        ep_ids = []
        for i in range(5):
            eid = self.store.insert_episode(
                model="birdnet", label=f"Bird{i}", sci_name=None,
                start_ts=100.0 + i * 10, end_ts=103.0 + i * 10,
                peak_score=0.8, hits=1, status="closed", new_label=True,
            )
            ep_ids.append(eid)
        self.store.clear_clip(ep_ids[0])  # bumps rev of oldest episode above all others
        latest3, _, _ = self.store.list_episodes(order="desc", limit=3, status="closed")
        self.assertEqual([e["id"] for e in latest3], [ep_ids[4], ep_ids[3], ep_ids[2]])

        recent, _, _ = self.store.list_episodes(since=15.5)
        self.assertIn(id1, [e["id"] for e in recent])

    def test_labels_aggregation_and_best_episode_id(self) -> None:
        id1 = self.store.insert_episode(
            model="birdnet", label="Robin", sci_name="Turdus migratorius",
            start_ts=10.0, end_ts=13.0, peak_score=0.95, hits=1, status="closed", new_label=True,
        )
        # id1 has higher score but no clip
        id2 = self.store.insert_episode(
            model="birdnet", label="Robin", sci_name="Turdus migratorius",
            start_ts=20.0, end_ts=23.0, peak_score=0.80, hits=1, status="closed", new_label=False,
        )
        self.store.update_episode(id2, end_ts=23.0, peak_score=0.80, hits=1, status="closed", clip="2.wav", clip_bytes=50)
        id3 = self.store.insert_episode(
            model="birdnet", label="Robin", sci_name="Turdus migratorius",
            start_ts=30.0, end_ts=33.0, peak_score=0.85, hits=1, status="closed", new_label=False,
        )
        self.store.update_episode(id3, end_ts=33.0, peak_score=0.85, hits=1, status="closed", clip="3.wav", clip_bytes=50)

        labels = self.store.list_labels()
        self.assertEqual(len(labels), 1)
        lbl = labels[0]
        self.assertEqual(lbl["episodes"], 3)
        self.assertEqual(lbl["first_seen"], 10.0)
        self.assertEqual(lbl["last_seen"], 33.0)
        self.assertAlmostEqual(lbl["peak_score"], 0.95)
        self.assertEqual(lbl["last_episode_id"], id3)
        self.assertNotEqual(id1, id3)

        # since / limit / model filters on list_labels
        self.assertEqual(len(self.store.list_labels(since=25.0)), 1)
        self.assertEqual(self.store.list_labels(since=25.0)[0]["episodes"], 1)
        self.assertEqual(self.store.list_labels(model="yamnet"), [])

    def test_recover_open_episodes(self) -> None:
        id1 = self.store.insert_episode(
            model="yamnet", label="car", sci_name=None,
            start_ts=1.0, end_ts=4.0, peak_score=0.5, hits=1, status="open", new_label=True,
        )
        n = self.store.recover_open_episodes()
        self.assertEqual(n, 1)
        eps, _, _ = self.store.list_episodes(after_rev=0)
        self.assertEqual(eps[0]["id"], id1)
        self.assertEqual(eps[0]["status"], "closed")
        self.assertGreater(eps[0]["rev"], 1)
