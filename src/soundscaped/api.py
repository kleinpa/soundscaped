from __future__ import annotations

from collections.abc import Iterator
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
import re
from typing import Any
from urllib.parse import parse_qs, urlparse

from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily
from prometheus_client.registry import Collector

from soundscaped.config import ApiConfig
from soundscaped.health import Health
from soundscaped.store import Store

log = logging.getLogger(__name__)
_CLIP_RE = re.compile(r"^/clips/([0-9]+)$")


class _SoundscapedCollector(Collector):
    def __init__(self, health: Health, store: Store) -> None:
        self._health = health
        self._store = store

    def collect(self) -> Iterator[Any]:
        snap = self._health.snapshot()
        yield GaugeMetricFamily("soundscaped_audio_age_seconds", "Seconds since last audio bytes", value=snap["audio_age_seconds"])
        yield GaugeMetricFamily("soundscaped_inference_age_seconds", "Seconds since last processed window", value=snap["inference_age_seconds"])
        yield GaugeMetricFamily("soundscaped_queue_depth", "Buffered audio windows waiting for inference", value=snap["queue_depth"])
        yield GaugeMetricFamily("soundscaped_last_inference_seconds", "Duration of the most recent window inference", value=snap["last_inference_ms"] / 1000.0)
        yield GaugeMetricFamily("soundscaped_clips_bytes", "Total WAV clip bytes stored", value=self._store.total_clip_bytes())
        yield CounterMetricFamily("soundscaped_dropped_windows", "Audio windows dropped due to full queue", value=snap["dropped_windows"])
        yield CounterMetricFamily("soundscaped_ffmpeg_restarts", "Number of ffmpeg restarts", value=snap["ffmpeg_restarts"])

        episodes = CounterMetricFamily("soundscaped_episodes", "Detected episodes per label", labels=["model", "label"])
        last_seen = GaugeMetricFamily("soundscaped_label_last_seen_timestamp_seconds", "Last sighting UTC epoch seconds", labels=["model", "label"])
        for lbl in self._store.list_labels():
            key = [lbl["model"], lbl["label"]]
            episodes.add_metric(key, lbl["episodes"])
            last_seen.add_metric(key, lbl["last_seen"])
        yield episodes
        yield last_seen


class SoundscapedHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, cfg: ApiConfig, store: Store, health: Health, clips_dir: Path) -> None:
        self.store = store
        self.health = health
        self.clips_dir = clips_dir.resolve()
        self.serve_clips = cfg.serve_clips
        self.health_stale_seconds = cfg.health_stale_seconds
        self.cors_origins = frozenset(cfg.cors_origins)
        self._collector = _SoundscapedCollector(health, store)
        health.registry.register(self._collector)
        super().__init__(cfg.host_port, _Handler)

    def server_close(self) -> None:
        try:
            self.health.registry.unregister(self._collector)
        except KeyError:
            pass
        super().server_close()


class _Handler(BaseHTTPRequestHandler):
    server: SoundscapedHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        log.debug("%s - " + format, self.address_string(), *args)

    def _send_cors_headers(self) -> None:
        origins = self.server.cors_origins
        if not origins:
            return
        req_origin = self.headers.get("Origin")
        if "*" in origins:
            self.send_header("Access-Control-Allow-Origin", "*")
        elif req_origin and req_origin in origins:
            self.send_header("Access-Control-Allow-Origin", req_origin)
            self.send_header("Vary", "Origin")

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self._send_cors_headers()
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/":
            self._send_json(HTTPStatus.OK, {
                "api_version": 1,
                "endpoints": ["/episodes", "/labels", "/clips/<id>", "/healthz", "/livez", "/metrics"],
            })
            return

        if path == "/metrics":
            body = generate_latest(self.server.health.registry)
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", CONTENT_TYPE_LATEST)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/livez":
            self._send_json(HTTPStatus.OK, {"ok": True})
            return

        if path == "/healthz":
            snap = self.server.health.snapshot()
            stale = self.server.health_stale_seconds
            ok = snap["audio_age_seconds"] <= stale and snap["inference_age_seconds"] <= stale
            self._send_json(int(HTTPStatus.OK if ok else HTTPStatus.SERVICE_UNAVAILABLE), snap)
            return

        if path == "/episodes":
            qs = parse_qs(parsed.query)
            try:
                after_rev = int(qs.get("after_rev", ["0"])[0])
                limit = max(1, min(1000, int(qs.get("limit", ["100"])[0])))
                since = float(qs["since"][0]) if "since" in qs else None
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid query parameter"})
                return
            status = qs["status"][0] if "status" in qs else None
            if status is not None and status not in ("open", "closed"):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "status must be 'open' or 'closed'"})
                return
            order = qs.get("order", ["asc"])[0]
            if order not in ("asc", "desc"):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "order must be 'asc' or 'desc'"})
                return
            if order == "desc" and "after_rev" in qs:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "after_rev cannot be combined with order=desc"})
                return
            episodes, next_rev, max_rev = self.server.store.list_episodes(
                after_rev=after_rev, limit=limit, status=status, order=order, since=since,
            )
            self._send_json(HTTPStatus.OK, {"episodes": episodes, "next_rev": next_rev, "max_rev": max_rev})
            return

        if path == "/labels":
            qs = parse_qs(parsed.query)
            try:
                limit = max(1, min(1000, int(qs["limit"][0]))) if "limit" in qs else None
                since = float(qs["since"][0]) if "since" in qs else None
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid query parameter"})
                return
            model = qs["model"][0] if "model" in qs else None
            self._send_json(HTTPStatus.OK, {"labels": self.server.store.list_labels(limit=limit, since=since, model=model)})
            return

        m = _CLIP_RE.match(path)
        if m:
            self._serve_clip(int(m.group(1)))
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def _serve_clip(self, episode_id: int) -> None:
        if not self.server.serve_clips:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "clips disabled"})
            return
        filename = self.server.store.get_clip_filename(episode_id)
        if not filename:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "clip not found"})
            return
        clip_path = (self.server.clips_dir / filename).resolve()
        if not clip_path.is_relative_to(self.server.clips_dir) or not clip_path.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "clip file missing"})
            return
        data = clip_path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "public, max-age=31536000, immutable")
        self._send_cors_headers()
        self.end_headers()
        self.wfile.write(data)
