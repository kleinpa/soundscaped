from __future__ import annotations

from pathlib import Path
import stat
import tempfile
import unittest
import wave

import numpy as np

from soundscaped.clips import ClipManager
from soundscaped.config import ClipsConfig
from soundscaped.store import Store


class TestClipsAndPruning(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.store = Store(self.root / "clips.db")

    def tearDown(self) -> None:
        self.store.close()
        self._td.cleanup()

    def test_save_skip_groups_and_permissions(self) -> None:
        clips_dir = self.root / "clips"
        clips_dir.mkdir(parents=True, exist_ok=True)
        orphan = clips_dir / "99.wav.tmp"
        orphan.write_bytes(b"leftover")

        mgr = ClipManager(
            ClipsConfig(
                enabled=True,
                dir=clips_dir,
                max_bytes=10_000_000,
                min_free_bytes=0,
                skip_labels=frozenset({"Speech"}),
            )
        )
        self.assertFalse(orphan.exists())
        mode = stat.S_IMODE(clips_dir.stat().st_mode)
        self.assertEqual(mode, 0o700)

        samples = np.arange(1600, dtype=np.int16)
        self.assertIsNone(mgr.save(1, "Speech", samples, 16000))

        saved = mgr.save(2, "Helicopter", samples, 16000)
        assert saved is not None
        fname, size = saved
        self.assertEqual(fname, "2.wav")
        self.assertGreater(size, 3200)
        with wave.open(str(clips_dir / fname), "rb") as wf:
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getsampwidth(), 2)
            self.assertEqual(wf.getframerate(), 16000)
            self.assertEqual(wf.getnframes(), 1600)

    def test_pruning_fifo_enforces_cap(self) -> None:
        clips_dir = self.root / "clips"
        samples = np.zeros(4000, dtype=np.int16)  # ~8044 bytes WAV
        mgr = ClipManager(
            ClipsConfig(
                enabled=True,
                dir=clips_dir,
                max_bytes=17000,  # allows ~2 clips
                min_free_bytes=0,
                skip_labels=frozenset(),
            )
        )
        ids = []
        for score in (0.95, 0.60, 0.70):
            ep_id = self.store.insert_episode(
                model="birdnet", label="Robin", sci_name="Turdus migratorius",
                start_ts=1.0, end_ts=4.0, peak_score=score, hits=1, status="closed", new_label=(score == 0.95),
            )
            saved = mgr.save(ep_id, "Robin", samples, 16000)
            assert saved is not None
            self.store.update_episode(ep_id, end_ts=4.0, peak_score=score, hits=1, status="closed", clip=saved[0], clip_bytes=saved[1])
            ids.append(ep_id)

        pruned = mgr.prune(self.store)
        self.assertEqual(pruned, 1)
        # Pure FIFO: oldest clip (ids[0]) is deleted first to stay under max_bytes
        self.assertIsNone(self.store.get_clip_filename(ids[0]))
        self.assertFalse((clips_dir / f"{ids[0]}.wav").exists())
        self.assertIsNotNone(self.store.get_clip_filename(ids[1]))
        self.assertIsNotNone(self.store.get_clip_filename(ids[2]))
