from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from soundscaped.config import ConfigError, load_config

VALID_TOML = """
[audio]
source = "rtsp://host:8554/test"
sample_rate = 48000
window_seconds = 3.0
hop_seconds = 3.0
queue_size = 4
stall_seconds = 15

[location]
lat = 42.45
lon = -76.47

[birdnet]
enabled = true
model_path = "/opt/soundscaped/models/birdnet.tflite"
labels_path = "/opt/soundscaped/models/birdnet_labels.txt"
meta_model_path = "/opt/soundscaped/models/birdnet_meta.tflite"
threads = 2
min_confidence = 0.5
range_filter = true
range_threshold = 0.03
gap_seconds = 10

[yamnet]
enabled = true
model_path = "/opt/soundscaped/models/yamnet.tflite"
class_map_path = "/opt/soundscaped/models/yamnet_class_map.csv"
threads = 1

[yamnet.groups.person]
classes = ["Speech"]
min_score = 0.5
gap_seconds = 10

[episodes]
max_duration_seconds = 600
write_interval_seconds = 10

[clips]
enabled = true
dir = "/var/lib/soundscaped/clips"
max_bytes = 1073741824
min_free_bytes = 536870912
skip_labels = ["person"]

[store]
db_path = "/var/lib/soundscaped/soundscaped.db"

[api]
bind = "127.0.0.1:8080"
serve_clips = true
health_stale_seconds = 30

[log]
level = "info"
"""


class TestConfig(unittest.TestCase):
    def _load(self, text: str):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "config.toml"
            p.write_text(text, encoding="utf-8")
            return load_config(p)

    def test_valid_config(self) -> None:
        cfg = self._load(VALID_TOML)
        self.assertEqual(cfg.audio.sample_rate, 48000)
        self.assertEqual(cfg.api.host_port, ("127.0.0.1", 8080))
        self.assertEqual(cfg.clips.skip_labels, frozenset({"person"}))
        self.assertEqual(cfg.yamnet.groups["person"].classes, ("Speech",))

    def test_alsa_source_valid(self) -> None:
        cfg = self._load(VALID_TOML.replace("rtsp://host:8554/test", "alsa:hw:1,0"))
        self.assertEqual(cfg.audio.source, "alsa:hw:1,0")

    def test_fifo_source_valid(self) -> None:
        cfg = self._load(VALID_TOML.replace("rtsp://host:8554/test", "fifo:/tmp/audio.pcm"))
        self.assertEqual(cfg.audio.source, "fifo:/tmp/audio.pcm")

    def test_bad_sample_rate_rejected(self) -> None:
        with self.assertRaises(ConfigError):
            self._load(VALID_TOML.replace("sample_rate = 48000", "sample_rate = 44100"))

    def test_hop_gt_window_rejected(self) -> None:
        with self.assertRaises(ConfigError):
            self._load(VALID_TOML.replace("hop_seconds = 3.0", "hop_seconds = 4.0"))

    def test_bad_source_rejected(self) -> None:
        with self.assertRaises(ConfigError):
            self._load(VALID_TOML.replace("rtsp://host:8554/test", "http://example.com"))

    def test_unknown_key_rejected(self) -> None:
        with self.assertRaises(ConfigError):
            self._load(VALID_TOML + '\n[log]\nextra = 1\n')

    def test_missing_key_rejected(self) -> None:
        with self.assertRaises(ConfigError):
            self._load(VALID_TOML.replace('level = "info"\n', ""))

    def test_birdnet_requires_3s_window(self) -> None:
        with self.assertRaises(ConfigError):
            self._load(VALID_TOML.replace("window_seconds = 3.0", "window_seconds = 4.0"))
