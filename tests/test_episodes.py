from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from soundscaped.analyzers import Detection
from soundscaped.audio import Window
from soundscaped.clips import ClipManager
from soundscaped.config import ClipsConfig
from soundscaped.episodes import EpisodeEngine
from soundscaped.store import Store


def _win(end_ts: float, val: int = 100, rate: int = 16000, secs: float = 3.0, end_mono: float | None = None) -> Window:
    return Window(np.full(int(rate * secs), val, dtype=np.int16), rate, end_ts, end_mono=end_mono)


class TestEpisodeEngine(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        root = Path(self._td.name)
        self.store = Store(root / "ep.db")
        self.clips = ClipManager(
            ClipsConfig(
                enabled=True,
                dir=root / "clips",
                max_bytes=10_000_000,
                min_free_bytes=0,
                skip_labels=frozenset({"Speech"}),
            )
        )
        self.engine = EpisodeEngine(
            self.store,
            self.clips,
            max_duration_seconds=20.0,
            write_interval_seconds=10.0,
        )

    def tearDown(self) -> None:
        self.store.close()
        self._td.cleanup()

    def test_lifecycle_peak_throttling_and_gap_close(self) -> None:
        det = lambda s: [Detection("birdnet", "Robin", "Turdus migratorius", s, gap_seconds=5.0)]

        # Create (rev 1)
        self.engine.process(_win(10.0, val=1), det(0.6))
        eps, rev, _ = self.store.list_episodes(after_rev=0)
        self.assertEqual(len(eps), 1)
        self.assertTrue(eps[0]["new_label"])
        self.assertEqual(eps[0]["status"], "open")
        self.assertEqual(rev, 1)

        # Lower score within write_interval -> throttled (no DB write!)
        self.engine.process(_win(13.0, val=2), det(0.55))
        eps, rev2, _ = self.store.list_episodes(after_rev=rev)
        self.assertEqual(eps, [])
        self.assertEqual(rev2, 1)

        # Higher score -> immediate DB write + peak samples replaced
        self.engine.process(_win(16.0, val=3), det(0.9))
        eps, rev3, _ = self.store.list_episodes(after_rev=rev2)
        self.assertEqual(len(eps), 1)
        self.assertAlmostEqual(eps[0]["peak_score"], 0.9)
        self.assertEqual(eps[0]["hits"], 3)

        # Gap exceeded (22.0 - 16.0 = 6.0 > 5.0) -> closes with end_ts = 16.0 and writes clip
        self.engine.process(_win(22.0, val=4), [])
        eps, _, _ = self.store.list_episodes(after_rev=rev3)
        self.assertEqual(len(eps), 1)
        self.assertEqual(eps[0]["status"], "closed")
        self.assertEqual(eps[0]["end_ts"], 16.0)
        self.assertTrue(eps[0]["has_clip"])

        # Second episode of same label has new_label = False
        self.engine.process(_win(30.0, val=5), det(0.7))
        all_eps, _, _ = self.store.list_episodes(after_rev=0)
        self.assertEqual(len(all_eps), 2)
        self.assertFalse(all_eps[1]["new_label"])

    def test_max_duration_close(self) -> None:
        det = [Detection("yamnet", "car", None, 0.7, gap_seconds=5.0)]
        for ts in (10.0, 15.0, 20.0, 25.0, 28.0):
            self.engine.process(_win(ts), det)
        self.assertEqual(self.engine.open_count, 0)
        eps, _, _ = self.store.list_episodes(after_rev=0)
        self.assertEqual(eps[0]["status"], "closed")

    def test_tick_closes_during_audio_outage_and_ignores_wall_clock_step(self) -> None:
        # Wall clock jumps by +3600s (NTP step), but monotonic only advances 2s -> stays open
        det = [Detection("birdnet", "Robin", "Turdus migratorius", 0.8, gap_seconds=5.0)]
        self.engine.process(_win(1000.0, end_mono=10.0), det)
        self.engine.process(_win(4602.0, end_mono=12.0), [])
        self.assertEqual(self.engine.open_count, 1)

        # During an audio outage, tick() closes it once windows are overdue (> overdue_after)
        self.engine.tick(15.5, overdue_after=4.0)  # 15.5 - 12.0 = 3.5 <= 4.0 -> not overdue yet
        self.assertEqual(self.engine.open_count, 1)
        self.engine.tick(16.5, overdue_after=4.0)  # 16.5 - 12.0 = 4.5 > 4.0 and 16.5 - 10.0 > 5.0 -> closes
        self.assertEqual(self.engine.open_count, 0)
        eps, _, _ = self.store.list_episodes(after_rev=0)
        self.assertEqual(eps[0]["status"], "closed")

    def test_idle_tick_does_not_split_episode_after_silent_window(self) -> None:
        # gap=3, hop=3: hit@100, non-hit window@103, idle tick@106.1, late hit@106.15 -> stays 1 episode
        det = [Detection("birdnet", "Robin", "Turdus migratorius", 0.8, gap_seconds=3.0)]
        self.engine.process(_win(100.0, end_mono=100.0), det)
        self.engine.process(_win(103.0, end_mono=103.0), [])
        self.engine.tick(106.1, overdue_after=4.0)  # 106.1 - 103.0 = 3.1 <= 4.0 -> no-op
        self.assertEqual(self.engine.open_count, 1)
        self.engine.process(_win(106.15, end_mono=106.15), det)
        self.assertEqual(self.engine.open_count, 1)
        eps, _, _ = self.store.list_episodes(after_rev=0)
        self.assertEqual(len(eps), 1)
        self.assertEqual(eps[0]["status"], "open")

    def test_close_all_on_shutdown(self) -> None:
        self.engine.process(_win(10.0), [Detection("yamnet", "car", None, 0.8, gap_seconds=5.0)])
        self.assertEqual(self.engine.open_count, 1)
        self.engine.close_all()
        self.assertEqual(self.engine.open_count, 0)
        eps, _, _ = self.store.list_episodes(after_rev=0)
        self.assertEqual(eps[0]["status"], "closed")
        self.assertTrue(eps[0]["has_clip"])

    def test_clip_pad_windows(self) -> None:
        import wave

        engine = EpisodeEngine(
            self.store,
            self.clips,
            max_duration_seconds=20.0,
            write_interval_seconds=10.0,
            pad_windows=1,
        )
        # Pre-window (val=10), peak window (val=20), post-window (val=30), then gap close
        engine.process(_win(3.0, val=10, rate=16000, secs=3.0), [])
        engine.process(_win(6.0, val=20, rate=16000, secs=3.0), [Detection("birdnet", "Robin", None, 0.9, gap_seconds=5.0)])
        engine.process(_win(9.0, val=30, rate=16000, secs=3.0), [])
        engine.process(_win(12.0, val=40, rate=16000, secs=3.0), [])
        self.assertEqual(engine.open_count, 0)

        fname = self.store.get_clip_filename(1)
        assert fname is not None
        with wave.open(str(self.clips.directory / fname), "rb") as wf:
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")
        self.assertEqual(len(pcm), 16000 * 9)
        self.assertEqual(int(pcm[0]), 10)
        self.assertEqual(int(pcm[16000 * 3]), 20)
        self.assertEqual(int(pcm[16000 * 6]), 30)
