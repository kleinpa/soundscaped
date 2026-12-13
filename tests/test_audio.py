from __future__ import annotations

import unittest

import numpy as np

from soundscaped.audio import BoundedWindowQueue, RollingBuffer, Window, _redact_url, build_ffmpeg_cmd


class TestRollingBuffer(unittest.TestCase):
    def test_no_overlap(self) -> None:
        rb = RollingBuffer(window_samples=4, hop_samples=4)
        a = np.array([1, 2, 3, 4], dtype=np.int16)
        b = np.array([5, 6, 7, 8], dtype=np.int16)
        w1 = rb.push(a)
        w2 = rb.push(b)
        assert w1 is not None and w2 is not None
        np.testing.assert_array_equal(w1, a)
        np.testing.assert_array_equal(w2, b)
        # Returned windows must be independent copies
        a[0] = 99
        self.assertEqual(w1[0], 1)

    def test_overlap(self) -> None:
        rb = RollingBuffer(window_samples=6, hop_samples=2)
        self.assertIsNone(rb.push(np.array([1, 2], dtype=np.int16)))
        self.assertIsNone(rb.push(np.array([3, 4], dtype=np.int16)))
        w1 = rb.push(np.array([5, 6], dtype=np.int16))
        w2 = rb.push(np.array([7, 8], dtype=np.int16))
        assert w1 is not None and w2 is not None
        np.testing.assert_array_equal(w1, [1, 2, 3, 4, 5, 6])
        np.testing.assert_array_equal(w2, [3, 4, 5, 6, 7, 8])

    def test_reset_prevents_splice(self) -> None:
        rb = RollingBuffer(window_samples=4, hop_samples=2)
        self.assertIsNone(rb.push(np.array([1, 2], dtype=np.int16)))
        rb.reset()
        self.assertIsNone(rb.push(np.array([10, 20], dtype=np.int16)))
        w = rb.push(np.array([30, 40], dtype=np.int16))
        assert w is not None
        np.testing.assert_array_equal(w, [10, 20, 30, 40])


class TestBoundedWindowQueue(unittest.TestCase):
    def test_drop_oldest_and_counter(self) -> None:
        drops = 0

        def on_drop() -> None:
            nonlocal drops
            drops += 1

        q = BoundedWindowQueue(maxsize=2, on_drop=on_drop)
        for i in range(4):
            q.put_drop_oldest(Window(np.full(4, i, dtype=np.int16), 16000, float(i)))
        self.assertEqual(drops, 2)
        self.assertEqual(q.qsize(), 2)
        self.assertEqual(q.get_nowait().samples[0], 2)
        self.assertEqual(q.get_nowait().samples[0], 3)


class TestWindowAndFfmpeg(unittest.TestCase):
    def test_window_float32_and_resample_cache(self) -> None:
        t = np.arange(48000, dtype=np.float32) / 48000.0
        sig = (np.sin(2 * np.pi * 440.0 * t) * 16384).astype(np.int16)
        w = Window(sig, 48000, 100.0)
        self.assertAlmostEqual(w.start_ts, 99.0)
        f48 = w.float32(48000)
        self.assertIs(f48, w.float32(48000))
        self.assertEqual(f48.dtype, np.float32)
        f16 = w.float32(16000)
        self.assertIs(f16, w.float32(16000))
        self.assertEqual(len(f16), 16000)
        self.assertEqual(f16.dtype, np.float32)

    def test_ffmpeg_commands(self) -> None:
        rtsp = build_ffmpeg_cmd("rtsp://host:8554/test", 48000)
        self.assertIn("-rtsp_transport", rtsp)
        self.assertIn("rtsp://host:8554/test", rtsp)
        alsa = build_ffmpeg_cmd("alsa:hw:1,0", 48000)
        self.assertIn("alsa", alsa)
        self.assertIn("hw:1,0", alsa)
        fifo = build_ffmpeg_cmd("fifo:/tmp/audio.pcm", 48000)
        self.assertIn("s16le", fifo)
        self.assertIn("/tmp/audio.pcm", fifo)
        self.assertEqual(_redact_url("ffmpeg -i rtsp://admin:secret@cam:8554/mic"), "ffmpeg -i rtsp://***@cam:8554/mic")
