from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
from prometheus_client.parser import text_string_to_metric_families

from soundscaped.api import SoundscapedHTTPServer
from soundscaped.clips import ClipManager
from soundscaped.config import ApiConfig, ClipsConfig
from soundscaped.health import Health
from soundscaped.store import Store


class TestApi(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.store = Store(self.root / "api.db")
        self.clips_dir = self.root / "clips"
        self.clips = ClipManager(
            ClipsConfig(enabled=True, dir=self.clips_dir, max_bytes=10_000_000, min_free_bytes=0, skip_labels=frozenset())
        )
        self.health = Health()
        self.health.mark_audio()
        self.health.mark_processed(50.0)
        self.server = SoundscapedHTTPServer(
            ApiConfig(
                bind="127.0.0.1:0",
                serve_clips=True,
                health_stale_seconds=5.0,
                cors_origins=("http://localhost:5173",),
            ),
            self.store,
            self.health,
            self.clips_dir,
        )
        self.port = self.server.server_address[1]
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.store.close()
        self._td.cleanup()

    def _get(self, path: str, *, origin: str | None = None) -> tuple[int, dict[str, str], bytes]:
        req = Request(f"http://127.0.0.1:{self.port}{path}")
        if origin is not None:
            req.add_header("Origin", origin)
        try:
            with urlopen(req) as resp:
                return resp.status, dict(resp.headers.items()), resp.read()
        except HTTPError as err:
            with err:
                return err.code, dict(err.headers.items()), err.read()

    def test_root_episodes_labels_clips_cors_and_traversal(self) -> None:
        code, headers, body = self._get("/", origin="http://localhost:5173")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)["api_version"], 1)
        self.assertEqual(headers.get("Access-Control-Allow-Origin"), "http://localhost:5173")

        # Unlisted origin gets no CORS header
        _, headers_other, _ = self._get("/", origin="http://evil.example")
        self.assertIsNone(headers_other.get("Access-Control-Allow-Origin"))

        ep1 = self.store.insert_episode(
            model="birdnet", label="Robin", sci_name="Turdus migratorius",
            start_ts=10.0, end_ts=13.0, peak_score=0.88, hits=2, status="closed", new_label=True,
        )
        saved = self.clips.save(ep1, "Robin", np.zeros(1600, dtype=np.int16), 16000)
        assert saved is not None
        self.store.update_episode(ep1, end_ts=13.0, peak_score=0.88, hits=2, status="closed", clip=saved[0], clip_bytes=saved[1])
        ep2 = self.store.insert_episode(
            model="yamnet", label="aircraft", sci_name=None,
            start_ts=50.0, end_ts=53.0, peak_score=0.70, hits=1, status="closed", new_label=True,
        )

        # order=desc + since + max_rev
        code, _, body = self._get("/episodes?order=desc&limit=1")
        self.assertEqual(code, 200)
        data = json.loads(body)
        self.assertEqual([e["id"] for e in data["episodes"]], [ep2])
        self.assertEqual(data["max_rev"], 3)

        # order=desc + after_rev is rejected (400)
        code, _, _ = self._get("/episodes?order=desc&after_rev=1")
        self.assertEqual(code, 400)

        # DB-reset detection: after_rev > max_rev exposes max_rev < after_rev
        code, _, body = self._get("/episodes?after_rev=999")
        data = json.loads(body)
        self.assertEqual(data["episodes"], [])
        self.assertEqual(data["max_rev"], 3)

        # /labels filters
        code, _, body = self._get("/labels?since=40&limit=5&model=yamnet")
        self.assertEqual(code, 200)
        labels = json.loads(body)["labels"]
        self.assertEqual(len(labels), 1)
        self.assertEqual(labels[0]["label"], "aircraft")
        self.assertEqual(labels[0]["last_episode_id"], ep2)

        # Clip with immutable Cache-Control and CORS
        code, headers, wav = self._get(f"/clips/{ep1}", origin="http://localhost:5173")
        self.assertEqual(code, 200)
        self.assertEqual(headers.get("Content-Type"), "audio/wav")
        self.assertIn("immutable", headers.get("Cache-Control", ""))
        self.assertEqual(headers.get("Access-Control-Allow-Origin"), "http://localhost:5173")
        self.assertTrue(wav.startswith(b"RIFF"))

        # Missing clip & path traversal attempts -> 404
        for bad in ("/clips/999", "/clips/..%2Fapi.db", "/clips/../api.db", "/clips/abc"):
            code, _, _ = self._get(bad)
            self.assertEqual(code, 404, f"Expected 404 for {bad}")

        # Prometheus /metrics endpoint (parsed via prometheus_client, independent of formatting)
        code, headers, raw = self._get("/metrics")
        self.assertEqual(code, 200)
        self.assertIn("text/plain", headers.get("Content-Type", ""))
        samples = {
            (s.name, frozenset(s.labels.items())): s.value
            for fam in text_string_to_metric_families(raw.decode("utf-8"))
            for s in fam.samples
        }
        self.assertEqual(samples[("soundscaped_episodes_total", frozenset({("model", "birdnet"), ("label", "Robin")}))], 1.0)
        self.assertEqual(samples[("soundscaped_episodes_total", frozenset({("model", "yamnet"), ("label", "aircraft")}))], 1.0)
        self.assertEqual(samples[("soundscaped_inference_seconds_count", frozenset())], 1.0)
        self.assertAlmostEqual(samples[("soundscaped_inference_seconds_sum", frozenset())], 0.05)
        self.assertAlmostEqual(samples[("soundscaped_last_inference_seconds", frozenset())], 0.05)
        self.assertIn(("soundscaped_audio_age_seconds", frozenset()), samples)
        self.assertIn(("soundscaped_clips_bytes", frozenset()), samples)
        self.assertIn(("process_resident_memory_bytes", frozenset()), samples)

    def test_healthz_200_503_and_livez(self) -> None:
        code, _, body = self._get("/livez")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body), {"ok": True})

        code, _, body = self._get("/healthz")
        self.assertEqual(code, 200)
        snap = json.loads(body)
        self.assertIn("audio_age_seconds", snap)
        self.assertIn("inference_age_seconds", snap)

        self.health.mark_processed(50.0, now=time.monotonic() - 100.0)
        code, _, _ = self._get("/healthz")
        self.assertEqual(code, 503)

        self.health.mark_processed(50.0)
        self.health.mark_audio(time.monotonic() - 100.0)
        code, _, _ = self._get("/healthz")
        self.assertEqual(code, 503)
        code, _, _ = self._get("/livez")
        self.assertEqual(code, 200)
